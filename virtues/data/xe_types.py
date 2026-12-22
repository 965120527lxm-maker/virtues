from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class Transcripts:
    """Tile-local transcript events; xy_um is ordered as (x, y) micrometres."""

    xy_um: Tensor          # [N, 2], float32
    gene_indices: Tensor   # [N], int64, -1 if unmapped/non-gene
    qv: Tensor             # [N], float32


@dataclass
class XeniumTile:
    """Sparse transcript tile."""

    transcripts: Transcripts
    tile_idx: int
    mpp: float
