"""Typed in-memory samples for paired Xenium and H&E tiles.

Images are channel-first model tensors. Transcript events remain sparse and use
tile-local physical coordinates (micrometres). The VirTues reconstruction mask
is intentionally not part of the sample: the training dataset creates it per
sample, separately from cell and nucleus label masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class TranscriptEvents:
    """Sparse transcript detections belonging to one tile."""

    xy_local_um: Tensor
    feature_names: tuple[str, ...]
    is_gene: Tensor
    qv: Tensor | None = None
    cell_ids: tuple[str | None, ...] | None = None
    gene_ids: Tensor | None = None

    def __post_init__(self) -> None:
        if self.xy_local_um.ndim != 2 or self.xy_local_um.shape[1] != 2:
            raise ValueError("xy_local_um must have shape (N, 2), ordered as x, y.")
        n_events = self.xy_local_um.shape[0]
        if not self.xy_local_um.is_floating_point():
            raise TypeError("xy_local_um must be a floating-point tensor.")
        if len(self.feature_names) != n_events:
            raise ValueError("feature_names must contain one name per transcript.")
        if self.is_gene.shape != (n_events,) or self.is_gene.dtype != torch.bool:
            raise ValueError("is_gene must be a bool tensor with shape (N,).")
        if self.qv is not None:
            if self.qv.shape != (n_events,) or not self.qv.is_floating_point():
                raise ValueError("qv must be a floating-point tensor with shape (N,).")
        if self.cell_ids is not None and len(self.cell_ids) != n_events:
            raise ValueError("cell_ids must contain one value per transcript.")
        if self.gene_ids is not None:
            if self.gene_ids.shape != (n_events,):
                raise ValueError("gene_ids must have shape (N,).")
            if self.gene_ids.dtype != torch.long:
                raise TypeError("gene_ids must use torch.long; use -1 for unmapped features.")


@dataclass(frozen=True, slots=True)
class XeniumTileMetadata:
    """Coordinates and physical scale for one aligned tile."""

    tissue_id: str
    tile_id: str
    row: int
    col: int
    xenium_origin_px: tuple[float, float]
    origin_um: tuple[float, float]
    output_mpp_um: float
    xenium_mpp_um: float

    def __post_init__(self) -> None:
        if self.output_mpp_um <= 0 or self.xenium_mpp_um <= 0:
            raise ValueError("Pixel sizes must be positive micrometre values.")
        if len(self.xenium_origin_px) != 2 or len(self.origin_um) != 2:
            raise ValueError("Tile origins must be (x, y) pairs.")


@dataclass(frozen=True, slots=True)
class XeniumTileSample:
    """One in-memory, spatially aligned multimodal training sample.

    he_image: float tensor [3, H, W], RGB.
    xenium_channels: float tensor [C, H, W], in channel_names order.
    marker_indices: optional long tensor [C]; -1 marks channels without an
        ESM-2/UniProt embedding. Keep non-protein Xenium channels in the sample;
        the VirTues adapter can select only mapped protein channels.
    cell_instance_mask/nucleus_mask: integer label maps [H, W].
    transcripts: variable-length sparse detections with tile-local micron
        coordinates. feature_names preserves the Xenium source labels.
    """

    he_image: Tensor
    xenium_channels: Tensor
    channel_names: tuple[str, ...]
    channel_uniprot_ids: tuple[str | None, ...]
    transcripts: TranscriptEvents
    metadata: XeniumTileMetadata
    marker_indices: Tensor | None = None
    cell_instance_mask: Tensor | None = None
    nucleus_mask: Tensor | None = None

    def __post_init__(self) -> None:
        if self.he_image.ndim != 3 or self.he_image.shape[0] != 3:
            raise ValueError("he_image must have shape (3, H, W), RGB channel-first.")
        if self.xenium_channels.ndim != 3:
            raise ValueError("xenium_channels must have shape (C, H, W).")
        if not self.he_image.is_floating_point() or not self.xenium_channels.is_floating_point():
            raise TypeError("Image tensors must be converted to floating point before batching.")
        if self.he_image.shape[-2:] != self.xenium_channels.shape[-2:]:
            raise ValueError("H&E and Xenium channels must share the same tile grid.")

        n_channels = self.xenium_channels.shape[0]
        if len(self.channel_names) != n_channels:
            raise ValueError("channel_names must match the Xenium channel dimension.")
        if len(self.channel_uniprot_ids) != n_channels:
            raise ValueError("channel_uniprot_ids must match the Xenium channel dimension.")
        if self.marker_indices is not None:
            if self.marker_indices.shape != (n_channels,):
                raise ValueError("marker_indices must have one entry per Xenium channel.")
            if self.marker_indices.dtype != torch.long:
                raise TypeError("marker_indices must use torch.long.")

        height, width = self.he_image.shape[-2:]
        for name, mask in (
            ("cell_instance_mask", self.cell_instance_mask),
            ("nucleus_mask", self.nucleus_mask),
        ):
            if mask is not None:
                if mask.shape != (height, width):
                    raise ValueError(f"{name} must have shape (H, W) matching the images.")
                if mask.is_floating_point() or mask.dtype == torch.bool:
                    raise TypeError(f"{name} must be an integer label map.")

    def to_virtues_multiplex(self) -> tuple[Tensor, Tensor]:
        """Return mapped protein channels in the tuple format VirTues consumes.

        H&E, non-protein Xenium channels, masks, and transcripts stay attached
        to this sample. VirTues' pretraining mask is generated separately.
        """
        if self.marker_indices is None:
            raise ValueError("marker_indices are required to map channels to ESM-2 embeddings.")
        keep = self.marker_indices >= 0
        if not bool(keep.any()):
            raise ValueError("No Xenium channels have a mapped protein embedding.")
        return self.xenium_channels[keep], self.marker_indices[keep]


@dataclass(frozen=True, slots=True)
class XeniumTileBatch:
    """A batch of same-panel, same-shape XeniumTileSample objects."""

    he_image: Tensor
    xenium_channels: Tensor
    channel_names: tuple[str, ...]
    channel_uniprot_ids: tuple[str | None, ...]
    marker_indices: Tensor | None
    cell_instance_mask: Tensor | None
    nucleus_mask: Tensor | None
    transcripts: tuple[TranscriptEvents, ...]
    metadata: tuple[XeniumTileMetadata, ...]

    def to_virtues_multiplex(self) -> tuple[Tensor, Tensor]:
        """Return batched mapped protein channels and marker indices."""
        if self.marker_indices is None:
            raise ValueError("marker_indices are required to map channels to ESM-2 embeddings.")
        keep = self.marker_indices[0] >= 0
        if not bool(keep.any()):
            raise ValueError("No Xenium channels have a mapped protein embedding.")
        expected = self.marker_indices[0].expand_as(self.marker_indices)
        if not torch.equal(self.marker_indices, expected):
            raise ValueError("Batched tiles must use the same marker mapping.")
        return self.xenium_channels[:, keep], self.marker_indices[:, keep]


def _stack_optional_masks(
    samples: Sequence[XeniumTileSample],
    field_name: str,
) -> Tensor | None:
    masks = [getattr(sample, field_name) for sample in samples]
    present = [mask for mask in masks if mask is not None]
    if not present:
        return None
    if len(present) != len(samples):
        raise ValueError(f"{field_name} must be present for every sample in a batch.")
    return torch.stack(present, dim=0)


def collate_xenium_tiles(samples: Sequence[XeniumTileSample]) -> XeniumTileBatch:
    """Stack fixed-size image tensors and retain variable-length transcripts.

    A batch must use one Xenium panel in a consistent channel order. Transcript
    events stay as one object per tile; this avoids padding sparse detections.
    """

    if not samples:
        raise ValueError("Cannot collate an empty Xenium tile batch.")

    first = samples[0]
    expected_hw = first.he_image.shape[-2:]
    for sample in samples:
        if sample.he_image.shape[-2:] != expected_hw:
            raise ValueError("All tiles in a batch must have the same image size.")
        if sample.channel_names != first.channel_names:
            raise ValueError("All tiles in a batch must use the same channel order.")
        if sample.channel_uniprot_ids != first.channel_uniprot_ids:
            raise ValueError("All tiles in a batch must use the same UniProt mapping.")
        if (sample.marker_indices is None) != (first.marker_indices is None):
            raise ValueError("marker_indices must be present for every sample or none.")
        if first.marker_indices is not None and not torch.equal(
            sample.marker_indices, first.marker_indices
        ):
            raise ValueError("All tiles in a batch must use the same marker indices.")

    marker_indices = (
        None
        if first.marker_indices is None
        else torch.stack([sample.marker_indices for sample in samples], dim=0)
    )

    return XeniumTileBatch(
        he_image=torch.stack([sample.he_image for sample in samples], dim=0),
        xenium_channels=torch.stack(
            [sample.xenium_channels for sample in samples], dim=0
        ),
        channel_names=first.channel_names,
        channel_uniprot_ids=first.channel_uniprot_ids,
        marker_indices=marker_indices,
        cell_instance_mask=_stack_optional_masks(samples, "cell_instance_mask"),
        nucleus_mask=_stack_optional_masks(samples, "nucleus_mask"),
        transcripts=tuple(sample.transcripts for sample in samples),
        metadata=tuple(sample.metadata for sample in samples),
    )


__all__ = [
    "TranscriptEvents",
    "XeniumTileMetadata",
    "XeniumTileSample",
    "XeniumTileBatch",
    "collate_xenium_tiles",
]
