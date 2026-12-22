from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from virtues.data.xe_rna_rasterizer import rasterize_rna_batch
from virtues.modules.multiplex_virtues import MultiplexVirtues
from virtues.modules.xe_tokenizer import build_gene_prior_embeddings
from virtues.utils.utils import to_device


@dataclass
class XeniumPretrainingOutput:
    reconstruction: Tensor
    target: Tensor
    mask: Tensor


class XeniumPretrainingModel(nn.Module):
    """RNA-only masked autoencoder using the VirTues multiplex backbone."""

    def __init__(
        self,
        *,
        num_genes: int,
        tile_size_px: int = 128,
        patch_size_px: int = 32,
        model_dim: int = 256,
        feedforward_dim: int = 512,
        num_heads: int = 8,
        encoder_pattern: str = "hvhvhv",
        decoder_pattern: str = "hv",
        num_decoder_hidden_layers: int = 0,
        positional_embedding_type: str = "rope",
        dropout: float = 0.0,
        norm_after_encoder_decoder: bool = True,
        masking_ratio: tuple[float, float] = (0.5, 0.9),
        qv_min: float | None = None,
        qv_scale: float = 40.0,
    ) -> None:
        super().__init__()
        assert tile_size_px % patch_size_px == 0
        assert 0.0 <= masking_ratio[0] <= masking_ratio[1] <= 1.0
        self.num_genes = int(num_genes)
        self.tile_size_px = int(tile_size_px)
        self.patch_size_px = int(patch_size_px)
        self.masking_ratio = tuple(float(v) for v in masking_ratio)
        self.qv_min = qv_min
        self.qv_scale = float(qv_scale)

        self.virtues = MultiplexVirtues(
            prior_bias_embeddings=build_gene_prior_embeddings(num_genes, model_dim),
            prior_bias_embedding_type="learnable",
            prior_bias_embedding_fusion_type="add",
            patch_size=1,
            model_dim=model_dim,
            feedforward_dim=feedforward_dim,
            encoder_pattern=encoder_pattern,
            num_encoder_heads=num_heads,
            decoder_pattern=decoder_pattern,
            num_decoder_heads=num_heads,
            num_hidden_layers=num_decoder_hidden_layers,
            positional_embedding_type=positional_embedding_type,
            dropout=dropout,
            group_layers=False,
            norm_after_encoder_decoder=norm_after_encoder_decoder,
            verbose=False,
        )

    def _sample_mask(
        self,
        batch_size: int,
        grid: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        low, high = self.masking_ratio
        if high <= 0.0:
            return torch.zeros(
                batch_size, self.num_genes, grid, grid, dtype=torch.bool, device=device
            )
        if generator is None:
            ratios = torch.empty(batch_size, self.num_genes, device=device).uniform_(low, high)
            noise = torch.rand(
                batch_size, self.num_genes, grid, grid, device=device
            )
        else:
            ratios = (
                torch.rand(
                    batch_size, self.num_genes, device=device, generator=generator
                )
                * (high - low)
                + low
            )
            noise = torch.rand(
                batch_size,
                self.num_genes,
                grid,
                grid,
                device=device,
                generator=generator,
            )
        return noise < ratios[..., None, None]

    def forward(
        self,
        batch: dict[str, Any],
        *,
        mask_generator: torch.Generator | None = None,
    ) -> XeniumPretrainingOutput:
        maps = rasterize_rna_batch(
            batch,
            tile_size_px=self.tile_size_px,
            patch_size_px=self.patch_size_px,
            num_genes=self.num_genes,
            qv_scale=self.qv_scale,
            qv_min=self.qv_min,
        )
        batch_size, num_genes, grid, _ = maps.shape
        device = maps.device
        mask = self._sample_mask(batch_size, grid, device, generator=mask_generator)
        channel_ids = torch.arange(num_genes, device=device)
        output = self.virtues(
            multiplex=[maps[b] for b in range(batch_size)],
            channel_ids=[channel_ids for _ in range(batch_size)],
            multiplex_mask=[mask[b] for b in range(batch_size)],
        )
        reconstruction = torch.stack(list(output.decoded_multiplex), dim=0)
        return XeniumPretrainingOutput(
            reconstruction=reconstruction, target=maps, mask=mask
        )


class XeniumMaskedReconstructionLoss(nn.Module):
    """Masked MSE reconstruction loss."""

    def forward(
        self, output: XeniumPretrainingOutput
    ) -> tuple[Tensor, dict[str, Tensor]]:
        count = int(output.mask.sum().item())
        if count > 0:
            loss = F.mse_loss(
                output.reconstruction[output.mask], output.target[output.mask]
            )
        else:
            loss = output.reconstruction.sum() * 0.0
        return loss, {
            "loss": loss.detach(),
            "masked": torch.tensor(count, device=loss.device),
        }


def evaluate_xenium_model(
    model: nn.Module,
    loader: Any,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    mask_seed: int,
) -> dict[str, float]:
    """Deterministic-mask validation reconstruction MSE."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(int(mask_seed))
    sq_sum = 0.0
    elem_count = 0.0
    tiles = 0

    with torch.no_grad():
        for raw_batch in loader:
            batch = to_device(raw_batch, device)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    output = model(batch, mask_generator=generator)
            else:
                output = model(batch, mask_generator=generator)
            diff = (output.reconstruction.float() - output.target.float()) ** 2
            if output.mask.any():
                sq_sum += float(diff[output.mask].sum().item())
                elem_count += float(output.mask.sum().item())
            tiles += int(output.target.shape[0])
    return {
        "val_loss": sq_sum / elem_count if elem_count > 0 else 0.0,
        "val_tiles": float(tiles),
    }
