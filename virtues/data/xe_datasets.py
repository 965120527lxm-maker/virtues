from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .xe_types import Transcripts, XeniumTile


class XeniumDataset(Dataset[XeniumTile]):
    """Read one sparse transcript tile from partitioned Parquet."""

    def __init__(
        self,
        index_dir: str | Path,
        transcript_dir: str | Path,
        gene_vocab: Mapping[str, int],
    ) -> None:
        
        index_dir = Path(index_dir)
        self.transcript_dir = Path(transcript_dir)
        
        self.tiles = pd.read_csv(
            index_dir / "tiles.csv",
            usecols=["tile_idx", "row", "col", "mpp"],
        )
        meta_path = self.transcript_dir.with_name(
            f"{self.transcript_dir.name}_metadata.json"
        )
        meta = json.loads(meta_path.read_text())
        self.gene_vocab = dict(gene_vocab)
        self.block_tiles = int(meta["block_tiles"])
        self.n_block_cols = int(meta["spatial_block_grid"][1])
        self.transcripts_complete = bool(meta.get("complete", False))

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> XeniumTile:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        row = self.tiles.iloc[index]
        tile_idx = int(row["tile_idx"])
        return XeniumTile(
            transcripts=self._read_transcripts(row, tile_idx),
            tile_idx=tile_idx,
            mpp=float(row["mpp"]),
        )

    def _read_transcripts(self, tile: pd.Series, tile_idx: int) -> Transcripts:
        block_id = (
            (int(tile["row"]) // self.block_tiles) * self.n_block_cols
            + int(tile["col"]) // self.block_tiles
        )
        parquet_path = (
            self.transcript_dir / f"block_id={block_id:04d}" / "events.parquet"
        )
        if not parquet_path.exists():
            if self.transcripts_complete:
                return self._empty_transcripts()
            raise FileNotFoundError(parquet_path)

        frame = pq.read_table(
            parquet_path,
            columns=[
                "tile_idx",
                "x_local_um",
                "y_local_um",
                "feature_name",
                "qv",
                "is_gene",
            ],
            filters=[("tile_idx", "=", tile_idx)],
        ).to_pandas()
        xy_um = frame[["x_local_um", "y_local_um"]].to_numpy(
            dtype=np.float32, copy=True
        )
        qv = frame["qv"].to_numpy(dtype=np.float32, copy=True)
        is_gene = frame["is_gene"].to_numpy(dtype=np.bool_, copy=True)
        names = frame["feature_name"].fillna("").astype(str)
        gene_indices = np.asarray(
            [
                self.gene_vocab.get(name, -1) if gene else -1
                for name, gene in zip(names, is_gene)
            ],
            dtype=np.int64,
        )
        return Transcripts(
            xy_um=torch.from_numpy(xy_um),
            gene_indices=torch.from_numpy(gene_indices),
            qv=torch.from_numpy(qv),
        )

    @staticmethod
    def _empty_transcripts() -> Transcripts:
        return Transcripts(
            xy_um=torch.empty((0, 2), dtype=torch.float32),
            gene_indices=torch.empty((0,), dtype=torch.long),
            qv=torch.empty((0,), dtype=torch.float32),
        )
