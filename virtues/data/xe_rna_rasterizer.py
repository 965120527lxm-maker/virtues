from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def rasterize_rna_batch(
    batch: dict[str, Any],
    *,
    patch_size_px: int,
    tile_size_px: int,
    num_genes: int,
    qv_scale: float = 40.0,
    qv_min: float | None = None,
) -> Tensor:
    """Rasterize sparse transcripts into gene-channel macro-patch maps.

    Returns float32 tensor ``[B, G, grid_h, grid_w]``. Each gene is treated as
    a channel and each macro-patch (``patch_size_px`` pixels) as a spatial bin.
    """
    assert tile_size_px % patch_size_px == 0
    grid = tile_size_px // patch_size_px
    device = batch["transcripts_xy_um"].device
    counts = [int(v) for v in batch["transcripts_counts"].tolist()]
    tensors = (
        batch["transcripts_xy_um"],
        batch["transcripts_gene_indices"],
        batch["transcripts_qv"],
    )
    if sum(counts) == 0:
        splits = [tuple(t[:0] for t in tensors) for _ in counts]
    else:
        split_tensors = [torch.split(t, counts, dim=0) for t in tensors]
        splits = list(zip(*split_tensors))

    maps = []
    for b, (xy, gene, qv) in enumerate(splits):
        tile_span_um = float(tile_size_px) * float(batch["mpp"][b].item())
        bin_um = tile_span_um / grid
        x, y = xy[:, 0], xy[:, 1]
        valid = (
            (gene >= 0)
            & (gene < num_genes)
            & torch.isfinite(x)
            & torch.isfinite(y)
            & (x >= 0)
            & (y >= 0)
            & (x < tile_span_um)
            & (y < tile_span_um)
        )
        if qv_min is not None:
            valid = valid & (qv >= float(qv_min))
        flat = torch.zeros(num_genes * grid * grid, dtype=torch.float32, device=device)
        if valid.any():
            x_bin = torch.floor(x[valid] / bin_um).long()
            y_bin = torch.floor(y[valid] / bin_um).long()
            gene_v = gene[valid].long()
            idx = (gene_v * grid + y_bin) * grid + x_bin
            weights = qv[valid].clamp_min(0.0).float() / qv_scale
            flat.index_add_(0, idx, weights)
        maps.append(flat.reshape(num_genes, grid, grid))
    return torch.stack(maps, dim=0)
