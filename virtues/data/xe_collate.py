from __future__ import annotations

from typing import Any

import torch

from virtues.data.xe_types import XeniumTile


def xenium_collate(samples: list[XeniumTile]) -> dict[str, Any]:
    """Concatenate variable-length transcripts across samples."""
    if not samples:
        raise ValueError("xenium_collate requires at least one sample.")

    xy_parts = []
    gene_parts = []
    qv_parts = []
    counts = []
    for sample in samples:
        tr = sample.transcripts
        counts.append(tr.xy_um.shape[0])
        xy_parts.append(tr.xy_um)
        gene_parts.append(tr.gene_indices)
        qv_parts.append(tr.qv)

    return {
        "transcripts_xy_um": torch.cat(xy_parts, dim=0),
        "transcripts_gene_indices": torch.cat(gene_parts, dim=0),
        "transcripts_qv": torch.cat(qv_parts, dim=0),
        "transcripts_counts": torch.tensor(counts, dtype=torch.long),
        "mpp": torch.tensor(
            [s.mpp for s in samples], dtype=torch.float32
        ),
    }
