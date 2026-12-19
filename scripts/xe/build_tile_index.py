from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import tifffile


def _tile_count(length_px: int, tile_size_px: int, stride_px: int) -> int:
    return max(1, math.ceil((length_px - tile_size_px) / stride_px) + 1)


def build_tile_index(
    data_root: Path,
    output_dir: Path,
    tile_size_px: int = 128,
    stride_px: int = 128,
    patch_size_px: int = 8,
    expected_mpp_um: float = 0.2125,
) -> tuple[Path, Path]:
    
    experiment_path = data_root / "raw/experiment_info/experiment.xenium"
    focus_path = data_root / "raw/morphology_focus/ch0000_dapi.ome.tif"

    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    xenium_mpp_um = float(experiment["pixel_size"])
    
    with tifffile.TiffFile(focus_path) as tif:
        if not tif.series:
            raise ValueError(f"No image series found in {focus_path}.")
        series = tif.series[0]
        channels, height_px, width_px = (int(value) for value in series.shape)

    n_rows = _tile_count(height_px, tile_size_px, stride_px)
    n_cols = _tile_count(width_px, tile_size_px, stride_px)
    tile_count = n_rows * n_cols

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "tiles.csv"
    metadata_path = output_dir / "slide_metadata.json"

    if index_path.exists() or metadata_path.exists():
        raise FileExistsError(
            f"Tile index output already exists under {output_dir}; "
            "choose another output directory to preserve it."
        )

    fields = [
        "tile_idx",
        "tile_id",
        "row",
        "col",
        "x_origin_xenium_px",
        "y_origin_xenium_px",
        "x_min_um",
        "y_min_um",
        "tile_size_px",
        "stride_px",
        "target_mpp",
        "valid_h_px",
        "valid_w_px",
        "valid_fraction",
    ]
    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        tile_idx = 0
        for row in range(n_rows):
            y_origin_px = row * stride_px
            valid_h_px = min(tile_size_px, height_px - y_origin_px)
            for col in range(n_cols):
                x_origin_px = col * stride_px
                valid_w_px = min(tile_size_px, width_px - x_origin_px)
                writer.writerow({
                    "tile_idx": tile_idx,
                    "tile_id": f"r{row:03d}_c{col:03d}",
                    "row": row,
                    "col": col,
                    "x_origin_xenium_px": x_origin_px,
                    "y_origin_xenium_px": y_origin_px,
                    "x_min_um": x_origin_px * xenium_mpp_um,
                    "y_min_um": y_origin_px * xenium_mpp_um,
                    "tile_size_px": tile_size_px,
                    "stride_px": stride_px,
                    "target_mpp": xenium_mpp_um,
                    "valid_h_px": valid_h_px,
                    "valid_w_px": valid_w_px,
                    "valid_fraction": (
                        valid_h_px * valid_w_px / (tile_size_px * tile_size_px)
                    ),
                })
                tile_idx += 1

    metadata: dict[str, Any] = {
        "dataset": experiment.get("run_name", data_root.name),
        "source_image": str(focus_path),
        "source_axes": "CYX",
        "source_channels": channels,
        "source_height_px": height_px,
        "source_width_px": width_px,
        "xenium_mpp_um": xenium_mpp_um,
        "tile_size_px": tile_size_px,
        "stride_px": stride_px,
        "patch_size_px": patch_size_px,
        "tile_grid": [n_rows, n_cols],
        "tile_count": tile_count,
        "edge_policy": (
            "Tiles are padded to tile_size_px; valid_h_px and valid_w_px "
            "describe the unpadded image area."
        ),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return index_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    repository_root = Path(__file__).resolve() # must be ran in code root
    parser.add_argument(
        "--data-root",
        type=Path,
        default=repository_root / "xe_human_kidney_data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root
        / "xe_human_kidney_data/prepared/full_slide_native_128",
    )
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--expected-mpp", type=float, default=0.2125)
    args = parser.parse_args()

    index_path, metadata_path = build_tile_index(
        data_root=args.data_root,
        output_dir=args.output_dir,
        tile_size_px=args.tile_size,
        stride_px=args.stride,
        patch_size_px=args.patch_size,
        expected_mpp_um=args.expected_mpp,
    )
    print(f"Wrote tile index: {index_path}")
    print(f"Wrote slide metadata: {metadata_path}")


if __name__ == "__main__":
    main()
