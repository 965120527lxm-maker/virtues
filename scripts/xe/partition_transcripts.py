#!/usr/bin/env python3
"""Partition raw Xenium transcript events into coarse spatial Parquet shards."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


INPUT_COLUMNS = [
    "transcript_id",
    "cell_id",
    "feature_name",
    "x_location",
    "y_location",
    "qv",
    "is_gene",
    "codeword_index",
    "codeword_category",
]
OUTPUT_COLUMNS = [
    "tile_idx",
    "tile_row",
    "tile_col",
    "x_local_um",
    "y_local_um",
    "transcript_id",
    "cell_id",
    "feature_name",
    "codeword_index",
    "qv",
    "is_gene",
    "codeword_category",
]
OUTPUT_SCHEMA = pa.schema([
    pa.field("tile_idx", pa.int32(), nullable=False),
    pa.field("tile_row", pa.int16(), nullable=False),
    pa.field("tile_col", pa.int16(), nullable=False),
    pa.field("x_local_um", pa.float32(), nullable=False),
    pa.field("y_local_um", pa.float32(), nullable=False),
    pa.field("transcript_id", pa.uint64(), nullable=False),
    pa.field("cell_id", pa.string()),
    pa.field("feature_name", pa.string(), nullable=False),
    pa.field("codeword_index", pa.int32(), nullable=False),
    pa.field("qv", pa.float32(), nullable=False),
    pa.field("is_gene", pa.bool_(), nullable=False),
    pa.field("codeword_category", pa.string()),
])


def partition_transcripts(
    data_root: Path,
    index_dir: Path,
    output_dir: Path,
    block_tiles: int = 32,
    batch_size: int = 250_000,
    max_batches: int | None = None,
) -> None:
    source_path = data_root / "raw/transcripts/transcripts.parquet"
    index_metadata_path = index_dir / "slide_metadata.json"
    for path in (source_path, index_metadata_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if block_tiles <= 0 or batch_size <= 0:
        raise ValueError("block_tiles and batch_size must be positive.")
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max_batches must be positive when provided.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Transcript output is not empty: {output_dir}. "
            "Choose a new directory so existing partitions are preserved."
        )

    metadata = json.loads(index_metadata_path.read_text(encoding="utf-8"))
    height_px = int(metadata["source_height_px"])
    width_px = int(metadata["source_width_px"])
    xenium_mpp = float(metadata["xenium_mpp_um"])
    tile_size_px = int(metadata["tile_size_px"])
    n_rows, n_cols = (int(value) for value in metadata["tile_grid"])
    tile_span_um = tile_size_px * xenium_mpp
    width_um = width_px * xenium_mpp
    height_um = height_px * xenium_mpp
    n_block_cols = math.ceil(n_cols / block_tiles)

    output_dir.mkdir(parents=True, exist_ok=True)
    source = ds.dataset(source_path, format="parquet")
    scanner = source.scanner(columns=INPUT_COLUMNS, batch_size=batch_size)
    writers: dict[int, pq.ParquetWriter] = {}
    batch_count = 0
    event_count = 0
    skipped_count = 0

    try:
        for batch in scanner.to_batches():
            frame = batch.to_pandas()
            x = frame["x_location"].to_numpy(dtype=np.float64)
            y = frame["y_location"].to_numpy(dtype=np.float64)
            inside = (
                np.isfinite(x)
                & np.isfinite(y)
                & (x >= 0.0)
                & (x < width_um)
                & (y >= 0.0)
                & (y < height_um)
            )
            skipped_count += int((~inside).sum())
            if not inside.any():
                batch_count += 1
                if max_batches is not None and batch_count >= max_batches:
                    break
                continue

            frame = frame.loc[inside].copy()
            x = x[inside]
            y = y[inside]
            frame["tile_col"] = np.floor(x / tile_span_um).astype(np.int32)
            frame["tile_row"] = np.floor(y / tile_span_um).astype(np.int32)
            valid_tile = (
                (frame["tile_col"] < n_cols)
                & (frame["tile_row"] < n_rows)
            )
            skipped_count += int((~valid_tile).sum())
            frame = frame.loc[valid_tile].copy()
            if frame.empty:
                batch_count += 1
                if max_batches is not None and batch_count >= max_batches:
                    break
                continue

            frame["tile_idx"] = (
                frame["tile_row"] * n_cols + frame["tile_col"]
            ).astype(np.int32)
            frame["x_local_um"] = (
                x[valid_tile] - frame["tile_col"].to_numpy() * tile_span_um
            ).astype(np.float32)
            frame["y_local_um"] = (
                y[valid_tile] - frame["tile_row"].to_numpy() * tile_span_um
            ).astype(np.float32)
            frame["block_id"] = (
                (frame["tile_row"] // block_tiles) * n_block_cols
                + frame["tile_col"] // block_tiles
            ).astype(np.int32)

            for block_id, block in frame.groupby("block_id", sort=False):
                block = block.sort_values("tile_idx", kind="stable")
                block_dir = output_dir / f"block_id={int(block_id):04d}"
                block_dir.mkdir(parents=True, exist_ok=True)
                writer = writers.get(int(block_id))
                if writer is None:
                    writer = pq.ParquetWriter(
                        block_dir / "events.parquet",
                        OUTPUT_SCHEMA,
                        compression="zstd",
                        use_dictionary=["cell_id", "feature_name", "codeword_category"],
                    )
                    writers[int(block_id)] = writer

                table = pa.Table.from_pandas(
                    block[OUTPUT_COLUMNS],
                    schema=OUTPUT_SCHEMA,
                    preserve_index=False,
                    safe=True,
                )
                writer.write_table(table, row_group_size=2048)
                event_count += len(block)

            batch_count += 1
            if batch_count % 10 == 0:
                print(
                    f"Scanned {batch_count} batches; routed {event_count:,} "
                    f"events; outside-slide events: {skipped_count:,}.",
                    flush=True,
                )
            if max_batches is not None and batch_count >= max_batches:
                break
    finally:
        for writer in writers.values():
            writer.close()

    result: dict[str, Any] = {
        "source": str(source_path),
        "tile_index": str(index_dir / "tiles.csv"),
        "xenium_mpp_um": xenium_mpp,
        "tile_size_px": tile_size_px,
        "tile_span_um": tile_span_um,
        "tile_grid": [n_rows, n_cols],
        "block_tiles": block_tiles,
        "spatial_block_grid": [
            math.ceil(n_rows / block_tiles),
            n_block_cols,
        ],
        "batch_size": batch_size,
        "batches_scanned": batch_count,
        "events_written": event_count,
        "events_outside_slide": skipped_count,
        "complete": max_batches is None,
    }
    metadata_path = output_dir.with_name(f"{output_dir.name}_metadata.json")
    metadata_path.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    data_root = repository_root / "xe_human_kidney_data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=data_root / "prepared/full_slide_native_128",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_root
        / "prepared/full_slide_native_128/offline/transcripts_by_block",
    )
    parser.add_argument("--block-tiles", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=250_000)
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()

    partition_transcripts(
        data_root=args.data_root,
        index_dir=args.index_dir,
        output_dir=args.output_dir,
        block_tiles=args.block_tiles,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
