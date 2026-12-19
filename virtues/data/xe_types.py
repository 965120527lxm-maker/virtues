from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class Transcripts:
    xy_um: Tensor
    gene_indices: Tensor
    qv: Tensor
    is_gene: Tensor

@dataclass
class XeniumTileMetadata:
    """Spatial metadata for one tile.

    Coordinate tuples are ordered as (x, y).
    """

    tissue_id: str
    tile_idx: int
    tile_id: str
    row: int
    col: int
    xenium_origin_px: tuple[float, float]
    origin_um: tuple[float, float]
    output_mpp_um: float
    xenium_mpp_um: float


@dataclass
class XeniumTile:
    """Aligned multimodal data for one Xenium tile.

    he_rgb: uint8 [3, H, W].
    dapi: uint16 [1, H, W].
    
    protein: uint16 [P, H, W], or None when protein channels are unavailable.
    protein_marker_ids: marker name per protein channel.
    protein_marker_indices: int64 [P], fixed protein embedding indices; -1 if unmapped.
    
    transcripts: tile-local transcript events.
    
    valid_pixel_mask: bool [H, W], True for pixels inside the unpadded image area.
    
    cell_instance_mask: integer [H, W] cell instance labels, or None.
    nucleus_mask: integer [H, W] nucleus labels, or None.
    """

    he_rgb: Tensor
    dapi: Tensor
    
    protein: Tensor | None
    protein_marker_ids: tuple[str, ...]
    protein_marker_indices: Tensor
    
    transcripts: Transcripts
    
    valid_pixel_mask: Tensor
    
    metadata: XeniumTileMetadata
    
    cell_instance_mask: Tensor | None = None
    nucleus_mask: Tensor | None = None


