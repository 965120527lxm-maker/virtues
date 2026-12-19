from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import zarr
from torch.utils.data import Dataset

from .xe_types import Transcripts, XeniumTile, XeniumTileMetadata


class XeniumDataset(Dataset[XeniumTile]):
    """Read one prepared Xenium tile from Zarr and transcript Parquet."""

    def __init__(
        self,
        index_dir: str | Path,
        tile_store: str | Path,
        transcript_dir: str | Path,
        gene_vocab: Mapping[str, int],
        protein_id_by_channel: Mapping[str, str] | None = None,
        protein_embedding_indices: Mapping[str, int] | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.tile_store = Path(tile_store)
        self.transcript_dir = Path(transcript_dir)

        self.tiles = pd.read_csv(self.index_dir / "tiles.csv")
        self.slide = json.loads(
            (self.index_dir / "slide_metadata.json").read_text()
        )
        transcript_meta_path = self.transcript_dir.with_name(
            f"{self.transcript_dir.name}_metadata.json"
        )
        self.transcript_meta = json.loads(transcript_meta_path.read_text())

        self.gene_vocab = dict(gene_vocab)
        self.protein_id_by_channel = dict(protein_id_by_channel or {})
        self.protein_embedding_indices = dict(
            protein_embedding_indices or {}
        )

        self.arrays = zarr.open_group(str(self.tile_store), mode="r")
        self.channel_names = tuple(
            str(name)
            for name in self.arrays.attrs["xenium_channel_names"]
        )

        self.block_tiles = int(self.transcript_meta["block_tiles"])
        self.n_block_cols = math.ceil(
            int(self.slide["tile_grid"][1]) / self.block_tiles
        )

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> XeniumTile:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        row = self.tiles.iloc[index]
        tile_idx = int(row["tile_idx"])

        if not bool(self.arrays["processed_tiles"][tile_idx]):
            raise RuntimeError(f"Tile {tile_idx} has not been preprocessed.")

        # Image arrays are stored as [tile, channel, y, x].
        he_rgb = torch.from_numpy(
            np.asarray(self.arrays["he_rgb"][tile_idx]).copy()
        )
        xenium_channels = np.asarray(
            self.arrays["xenium_channels"][tile_idx]
        )

        # The prepared Xenium array stores DAPI first, followed by proteins.
        dapi = torch.from_numpy(xenium_channels[0:1].copy())
        protein_np = xenium_channels[1:]
        if protein_np.shape[0] == 0:
            protein = None
            marker_ids: tuple[str, ...] = ()
            marker_indices = torch.empty((0,), dtype=torch.long)
        else:
            protein = torch.from_numpy(protein_np.copy())
            channel_names = self.channel_names[1:]
            marker_ids = tuple(
                self.protein_id_by_channel.get(name, name)
                for name in channel_names
            )
            marker_indices = torch.tensor(
                [
                    self.protein_embedding_indices.get(marker_id, -1)
                    for marker_id in marker_ids
                ],
                dtype=torch.long,
            )

        cell_instance_mask = torch.from_numpy(
            np.asarray(self.arrays["cell_instance_mask"][tile_idx])
            .astype(np.int64, copy=True)
        )
        nucleus_mask = torch.from_numpy(
            np.asarray(self.arrays["nucleus_mask"][tile_idx])
            .astype(np.int64, copy=True)
        )

        tile_size = int(row["tile_size_px"])
        valid_h = int(row["valid_h_px"])
        valid_w = int(row["valid_w_px"])
        valid_pixel_mask = torch.zeros(
            (tile_size, tile_size), dtype=torch.bool
        )
        valid_pixel_mask[:valid_h, :valid_w] = True

        transcripts = self._read_transcripts(row, tile_idx)
        
        metadata = XeniumTileMetadata(
            tissue_id=str(self.slide.get("dataset", "xenium")),
            tile_idx=tile_idx,
            tile_id=str(row["tile_id"]),
            row=int(row["row"]),
            col=int(row["col"]),
            xenium_origin_px=(
                float(row["x_origin_xenium_px"]),
                float(row["y_origin_xenium_px"]),
            ),
            origin_um=(float(row["x_min_um"]), float(row["y_min_um"])),
            output_mpp_um=float(row["target_mpp"]),
            xenium_mpp_um=float(self.slide["xenium_mpp_um"]),
        )

        return XeniumTile(
            he_rgb=he_rgb,
            dapi=dapi,
            protein=protein,
            protein_marker_ids=marker_ids,
            protein_marker_indices=marker_indices,
            transcripts=transcripts,
            valid_pixel_mask=valid_pixel_mask,
            metadata=metadata,
            cell_instance_mask=cell_instance_mask,
            nucleus_mask=nucleus_mask,
        )

    def _read_transcripts(
        self,
        tile: pd.Series,
        tile_idx: int,
    ) -> Transcripts:
        tile_row = int(tile["row"])
        tile_col = int(tile["col"])
        block_id = (
            (tile_row // self.block_tiles) * self.n_block_cols
            + tile_col // self.block_tiles
        )
        parquet_path = (
            self.transcript_dir
            / f"block_id={block_id:04d}"
            / "events.parquet"
        )

        if not parquet_path.exists():
            if self.transcript_meta.get("complete", False):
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
            dtype=np.float32,
            copy=True,
        )
        qv = frame["qv"].to_numpy(dtype=np.float32, copy=True)
        is_gene = frame["is_gene"].to_numpy(dtype=np.bool_, copy=True)
        feature_names = frame["feature_name"].fillna("").astype(str)
        gene_indices = np.asarray(
            [
                self.gene_vocab.get(name, -1) if gene else -1
                for name, gene in zip(feature_names, is_gene)
            ],
            dtype=np.int64,
        )

        return Transcripts(
            xy_um=torch.from_numpy(xy_um),
            gene_indices=torch.from_numpy(gene_indices),
            qv=torch.from_numpy(qv),
            is_gene=torch.from_numpy(is_gene),
        )

    @staticmethod
    def _empty_transcripts() -> Transcripts:
        return Transcripts(
            xy_um=torch.empty((0, 2), dtype=torch.float32),
            gene_indices=torch.empty((0,), dtype=torch.long),
            qv=torch.empty((0,), dtype=torch.float32),
            is_gene=torch.empty((0,), dtype=torch.bool),
        )
