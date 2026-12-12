#!/usr/bin/env python3
"""Read, align, and crop a small Xenium region for the VirTues pilot.

The output is a set of common-coordinate tiles containing H&E, Xenium focus
channels, cell/nucleus label masks, and transcript/cell sidecar tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import tifffile
import zarr
from scipy.ndimage import map_coordinates


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _ome_pixels(ome_xml: str) -> ET.Element:
    root = ET.fromstring(ome_xml)
    for node in root.iter():
        if _local_name(node.tag) == "Pixels":
            return node
    raise ValueError("OME-TIFF has no Pixels metadata element")


def _unit_to_um(value: float, unit: str | None) -> float:
    normalized = (unit or "µm").replace("μ", "µ").lower()
    if normalized in {"µm", "um", "micrometer", "micrometers", "micron", "microns"}:
        return value
    if normalized in {"nm", "nanometer", "nanometers"}:
        return value / 1000.0
    if normalized in {"mm", "millimeter", "millimeters"}:
        return value * 1000.0
    raise ValueError(f"Unsupported OME pixel-size unit: {unit!r}")


def _physical_pixel_size(tif: tifffile.TiffFile) -> tuple[float, float]:
    pixels = _ome_pixels(tif.ome_metadata or "")
    sx = _unit_to_um(
        float(pixels.attrib["PhysicalSizeX"]),
        pixels.attrib.get("PhysicalSizeXUnit"),
    )
    sy = _unit_to_um(
        float(pixels.attrib["PhysicalSizeY"]),
        pixels.attrib.get("PhysicalSizeYUnit"),
    )
    return sx, sy


def _spatial_shape(shape: tuple[int, ...], axes: str) -> tuple[int, int]:
    x_axis = axes.index("X")
    y_axis = axes.index("Y")
    return int(shape[y_axis]), int(shape[x_axis])


def _choose_level(series: tifffile.TiffPageSeries,
                  base_mpp_x: float,
                  base_mpp_y: float,
                  target_mpp: float) -> tuple[int, float, float]:
    base_h, base_w = _spatial_shape(series.levels[0].shape, series.levels[0].axes)
    best: tuple[float, int, float, float] | None = None
    for i, level in enumerate(series.levels):
        h, w = _spatial_shape(level.shape, level.axes)
        fx, fy = base_w / w, base_h / h
        mpp_x, mpp_y = base_mpp_x * fx, base_mpp_y * fy
        effective = math.sqrt(mpp_x * mpp_y)
        score = abs(math.log(effective / target_mpp))
        if best is None or score < best[0]:
            best = (score, i, fx, fy)
    assert best is not None
    return best[1], best[2], best[3]


class OMEImage:
    """Lazy view of one OME-TIFF series at the pyramid level nearest target MPP."""

    def __init__(self, path: Path, target_mpp: float,
                 mpp_override: tuple[float, float] | None = None):
        self.path = path
        self.tif = tifffile.TiffFile(path)
        if not self.tif.series:
            raise ValueError(f"No image series in {path}")
        self.series = self.tif.series[0]
        self.axes = self.series.axes
        self.base_shape = tuple(self.series.shape)
        self.base_h, self.base_w = _spatial_shape(self.series.shape, self.axes)

        if mpp_override is None:
            self.base_mpp_x, self.base_mpp_y = _physical_pixel_size(self.tif)
        else:
            self.base_mpp_x, self.base_mpp_y = mpp_override

        self.level_index, self.factor_x, self.factor_y = _choose_level(
            self.series, self.base_mpp_x, self.base_mpp_y, target_mpp
        )
        self.level = self.series.levels[self.level_index]
        self.store = self.level.aszarr()
        self.array = zarr.open(self.store, mode="r")
        self.level_h, self.level_w = _spatial_shape(self.level.shape, self.level.axes)
        self.level_mpp_x = self.base_mpp_x * self.factor_x
        self.level_mpp_y = self.base_mpp_y * self.factor_y

    def close(self) -> None:
        try:
            self.store.close()
        finally:
            self.tif.close()

    def __enter__(self) -> "OMEImage":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _channel_metadata(tif: tifffile.TiffFile,
                      series: tifffile.TiffPageSeries) -> list[dict[str, str | int]]:
    pixels = _ome_pixels(tif.ome_metadata or "")
    names = [
        node.attrib.get("Name", f"channel_{i:02d}")
        for i, node in enumerate(child for child in pixels if _local_name(child.tag) == "Channel")
    ]
    pages = series.pages
    if len(names) != len(pages):
        raise ValueError(
            f"OME channel metadata has {len(names)} names but series has {len(pages)} pages"
        )

    channels: list[dict[str, str | int]] = []
    for i, (name, page) in enumerate(zip(names, pages)):
        source = Path(page.parent.filehandle.name).name
        if i == 0:
            category = "nuclear_stain"
        elif 1 <= i <= 3:
            category = "segmentation_stain"
        elif 4 <= i <= 7:
            category = "autofluorescence_background"
        else:
            category = "protein_marker"
        channels.append({
            "channel_index": i,
            "channel_name": name,
            "category": category,
            "source_file": source,
        })
    return channels


def _sample_cyx(image: OMEImage, x_base: np.ndarray, y_base: np.ndarray,
                order: int = 1) -> np.ndarray:
    """Sample a CYX array at base-level pixel coordinates."""
    x = np.asarray(x_base, dtype=np.float64) / image.factor_x
    y = np.asarray(y_base, dtype=np.float64) / image.factor_y
    x0 = max(0, int(math.floor(float(np.nanmin(x)))) - 2)
    y0 = max(0, int(math.floor(float(np.nanmin(y)))) - 2)
    x1 = min(image.level_w, int(math.ceil(float(np.nanmax(x)))) + 3)
    y1 = min(image.level_h, int(math.ceil(float(np.nanmax(y)))) + 3)
    out_h, out_w = x.shape
    if x1 <= x0 or y1 <= y0:
        return np.zeros((image.array.shape[0], out_h, out_w), dtype=np.uint16)

    block = np.asarray(image.array[:, y0:y1, x0:x1])
    coords = np.vstack([(y - y0).ravel(), (x - x0).ravel()])
    output = np.empty((block.shape[0], out_h, out_w), dtype=np.uint16)
    for c in range(block.shape[0]):
        sampled = map_coordinates(
            block[c].astype(np.float32, copy=False),
            coords,
            order=order,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ).reshape(out_h, out_w)
        output[c] = np.clip(np.rint(sampled), 0, 65535).astype(np.uint16)
    return output


def _sample_yxc(image: OMEImage, x_base: np.ndarray, y_base: np.ndarray,
                order: int = 1) -> np.ndarray:
    """Sample a YXC array at base-level pixel coordinates."""
    x = np.asarray(x_base, dtype=np.float64) / image.factor_x
    y = np.asarray(y_base, dtype=np.float64) / image.factor_y
    x0 = max(0, int(math.floor(float(np.nanmin(x)))) - 2)
    y0 = max(0, int(math.floor(float(np.nanmin(y)))) - 2)
    x1 = min(image.level_w, int(math.ceil(float(np.nanmax(x)))) + 3)
    y1 = min(image.level_h, int(math.ceil(float(np.nanmax(y)))) + 3)
    out_h, out_w = x.shape
    if x1 <= x0 or y1 <= y0:
        return np.zeros((3, out_h, out_w), dtype=np.uint8)

    block = np.asarray(image.array[y0:y1, x0:x1, :])
    coords = np.vstack([(y - y0).ravel(), (x - x0).ravel()])
    channels = []
    for c in range(block.shape[-1]):
        sampled = map_coordinates(
            block[:, :, c].astype(np.float32, copy=False),
            coords,
            order=order,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ).reshape(out_h, out_w)
        channels.append(np.clip(np.rint(sampled), 0, 255).astype(np.uint8))
    return np.stack(channels, axis=0)


def _sample_yx(array: zarr.Array, x_base: np.ndarray, y_base: np.ndarray,
               factor_x: float = 1.0, factor_y: float = 1.0) -> np.ndarray:
    """Nearest-neighbor sampling for integer-valued segmentation masks."""
    x = np.asarray(x_base, dtype=np.float64) / factor_x
    y = np.asarray(y_base, dtype=np.float64) / factor_y
    height, width = array.shape[-2:]
    x0 = max(0, int(math.floor(float(np.nanmin(x)))) - 2)
    y0 = max(0, int(math.floor(float(np.nanmin(y)))) - 2)
    x1 = min(width, int(math.ceil(float(np.nanmax(x)))) + 3)
    y1 = min(height, int(math.ceil(float(np.nanmax(y)))) + 3)
    out_h, out_w = x.shape
    if x1 <= x0 or y1 <= y0:
        return np.zeros((out_h, out_w), dtype=np.uint32)

    block = np.asarray(array[y0:y1, x0:x1])
    sampled = map_coordinates(
        block.astype(np.float32, copy=False),
        np.vstack([(y - y0).ravel(), (x - x0).ravel()]),
        order=0,
        mode="constant",
        cval=0.0,
        prefilter=False,
    ).reshape(out_h, out_w)
    return np.rint(sampled).astype(np.uint32)


def _reference_grid(x_origin_ref_px: float, y_origin_ref_px: float,
                    tile_size: int, target_mpp: float,
                    xenium_mpp: float) -> tuple[np.ndarray, np.ndarray]:
    step = target_mpp / xenium_mpp
    offsets = (np.arange(tile_size, dtype=np.float64) + 0.5) * step
    x = x_origin_ref_px + offsets[None, :]
    y = y_origin_ref_px + offsets[:, None]
    return np.broadcast_to(x, (tile_size, tile_size)), np.broadcast_to(y, (tile_size, tile_size))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_filtered_parquet(path: Path, columns: list[str],
                           xmin: float, ymin: float, xmax: float, ymax: float):
    dataset = ds.dataset(path, format="parquet")
    expression = (
        (ds.field("x_location") >= xmin)
        & (ds.field("x_location") < xmax)
        & (ds.field("y_location") >= ymin)
        & (ds.field("y_location") < ymax)
    )
    return dataset.to_table(columns=columns, filter=expression)


def _save_overlay(path: Path, he_chw: np.ndarray, dapi: np.ndarray) -> None:
    try:
        from PIL import Image
    except ImportError:
        print("Pillow is unavailable; skipped PNG overlay.")
        return

    he = np.moveaxis(he_chw, 0, -1).astype(np.float32)
    lo, hi = np.percentile(dapi, [1.0, 99.8])
    dapi8 = np.clip((dapi.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255)
    overlay = he * 0.65
    overlay[:, :, 0] += dapi8 * 0.35
    overlay[:, :, 2] += dapi8 * 0.35
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(path)


def _write_transcript_tiles(data_root: Path, out_dir: Path,
                            xmin_um: float, ymin_um: float,
                            n_rows: int, n_cols: int,
                            tile_size: int, stride: int,
                            target_mpp: float) -> int:
    path = data_root / "raw/transcripts/transcripts.parquet"
    columns = [
        "transcript_id", "cell_id", "feature_name", "x_location",
        "y_location", "z_location", "qv", "is_gene", "codeword_category",
    ]
    used_x_um = xmin_um + ((n_cols - 1) * stride + tile_size) * target_mpp
    used_y_um = ymin_um + ((n_rows - 1) * stride + tile_size) * target_mpp
    table = _load_filtered_parquet(path, columns, xmin_um, ymin_um, used_x_um, used_y_um)
    if table.num_rows == 0:
        pq.write_table(table, out_dir / "transcripts.parquet")
        return 0

    frame = table.to_pandas()
    frame["tile_col"] = np.floor((frame["x_location"] - xmin_um) / (stride * target_mpp)).astype("int32")
    frame["tile_row"] = np.floor((frame["y_location"] - ymin_um) / (stride * target_mpp)).astype("int32")
    valid = (
        (frame["tile_col"] >= 0) & (frame["tile_col"] < n_cols)
        & (frame["tile_row"] >= 0) & (frame["tile_row"] < n_rows)
    )
    frame = frame.loc[valid].copy()
    tile_xmin = xmin_um + frame["tile_col"] * stride * target_mpp
    tile_ymin = ymin_um + frame["tile_row"] * stride * target_mpp
    frame["x_local_px"] = ((frame["x_location"] - tile_xmin) / target_mpp).astype("float32")
    frame["y_local_px"] = ((frame["y_location"] - tile_ymin) / target_mpp).astype("float32")
    inside = (frame["x_local_px"] < tile_size) & (frame["y_local_px"] < tile_size)
    frame = frame.loc[inside].copy()
    frame["tile_id"] = [
        f"r{row:02d}_c{col:02d}"
        for row, col in zip(frame["tile_row"], frame["tile_col"])
    ]
    frame.to_parquet(out_dir / "transcripts.parquet", index=False)
    return len(frame)


def _write_cell_tiles(data_root: Path, out_dir: Path,
                      xmin_um: float, ymin_um: float,
                      n_rows: int, n_cols: int,
                      tile_size: int, stride: int,
                      target_mpp: float) -> int:
    path = data_root / "raw/cells/cells.parquet"
    if not path.exists():
        return 0
    columns = [
        "cell_id", "x_centroid", "y_centroid", "transcript_counts",
        "cell_area", "nucleus_area", "segmentation_method",
    ]
    used_x_um = xmin_um + ((n_cols - 1) * stride + tile_size) * target_mpp
    used_y_um = ymin_um + ((n_rows - 1) * stride + tile_size) * target_mpp
    dataset = ds.dataset(path, format="parquet")
    expression = (
        (ds.field("x_centroid") >= xmin_um)
        & (ds.field("x_centroid") < used_x_um)
        & (ds.field("y_centroid") >= ymin_um)
        & (ds.field("y_centroid") < used_y_um)
    )
    table = dataset.to_table(columns=columns, filter=expression)
    if table.num_rows == 0:
        pq.write_table(table, out_dir / "cells.parquet")
        return 0

    frame = table.to_pandas()
    frame["tile_col"] = np.floor((frame["x_centroid"] - xmin_um) / (stride * target_mpp)).astype("int32")
    frame["tile_row"] = np.floor((frame["y_centroid"] - ymin_um) / (stride * target_mpp)).astype("int32")
    valid = (
        (frame["tile_col"] >= 0) & (frame["tile_col"] < n_cols)
        & (frame["tile_row"] >= 0) & (frame["tile_row"] < n_rows)
    )
    frame = frame.loc[valid].copy()
    tile_xmin = xmin_um + frame["tile_col"] * stride * target_mpp
    tile_ymin = ymin_um + frame["tile_row"] * stride * target_mpp
    frame["x_local_px"] = ((frame["x_centroid"] - tile_xmin) / target_mpp).astype("float32")
    frame["y_local_px"] = ((frame["y_centroid"] - tile_ymin) / target_mpp).astype("float32")
    inside = (frame["x_local_px"] < tile_size) & (frame["y_local_px"] < tile_size)
    frame = frame.loc[inside].copy()
    frame["tile_id"] = [
        f"r{row:02d}_c{col:02d}"
        for row, col in zip(frame["tile_row"], frame["tile_col"])
    ]
    frame.to_parquet(out_dir / "cells.parquet", index=False)
    return len(frame)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/home1/liximing/lxm/virtues/xe_human_kidney_data"),
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--roi-name", type=str, default="pilot_tumor_immune")
    parser.add_argument("--alignment-matrix", type=Path, default=None,
                        help="H&E-pixel to Xenium-pixel 3x3 matrix; defaults to the official matrix.")
    parser.add_argument("--center-he-x", type=float, default=18840.0,
                        help="Pilot center in H&E source-image pixel coordinates.")
    parser.add_argument("--center-he-y", type=float, default=12335.0,
                        help="Pilot center in H&E source-image pixel coordinates.")
    parser.add_argument("--region-size-um", type=float, default=280.0)
    parser.add_argument("--target-mpp", type=float, default=1.0)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    out_dir = (args.out_dir or data_root / "prepared" / args.roi_name).resolve()
    alignment_path = args.alignment_matrix or (
        data_root / "raw/morphology_focus/he/Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_imagealignment.csv"
    )
    alignment_path = alignment_path.resolve()

    required = [
        data_root / "raw/experiment_info/experiment.xenium",
        data_root / "raw/morphology_focus/ch0000_dapi.ome.tif",
        data_root / "raw/morphology_focus/he/he.tif",
        alignment_path,
        data_root / "raw/cells/cells.zarr.zip",
        data_root / "raw/transcripts/transcripts.parquet",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n  " + "\n  ".join(missing))
    if args.stride != args.tile_size:
        raise ValueError("This pilot currently requires non-overlapping crops: --stride must equal --tile-size.")
    if args.region_size_um <= 0 or args.target_mpp <= 0:
        raise ValueError("region-size-um and target-mpp must be positive.")
    if args.tile_size <= 0:
        raise ValueError("tile-size must be positive.")
    if out_dir.exists() and any(item.is_file() for item in out_dir.rglob("*")):
        raise FileExistsError(
            f"Output directory is not empty: {out_dir}\n"
            "Choose a new --out-dir so existing crops are preserved."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tiles").mkdir(exist_ok=True)
    (out_dir / "qc").mkdir(exist_ok=True)

    try:
        import imagecodecs  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "These Xenium OME-TIFFs use JPEG2000 compression. Install the decoder with:\n"
            "  conda run -n virtues python -m pip install imagecodecs"
        ) from exc

    experiment_path = data_root / "raw/experiment_info/experiment.xenium"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    xenium_mpp = float(experiment["pixel_size"])

    affine = np.loadtxt(alignment_path, delimiter=",", dtype=np.float64)
    if affine.shape != (3, 3) or not np.allclose(affine[2], [0, 0, 1], atol=1e-8):
        raise ValueError(f"Expected a 3x3 affine matrix with last row [0, 0, 1]: {alignment_path}")
    if abs(np.linalg.det(affine[:2, :2])) < 1e-10:
        raise ValueError("H&E alignment matrix is singular.")
    inverse_affine = np.linalg.inv(affine)
    affine_scale = math.sqrt(abs(float(np.linalg.det(affine[:2, :2]))))

    he_path = data_root / "raw/morphology_focus/he/he.tif"
    focus_path = data_root / "raw/morphology_focus/ch0000_dapi.ome.tif"
    mask_path = data_root / "raw/cells/cells.zarr.zip"

    center_he = np.array([args.center_he_x, args.center_he_y, 1.0], dtype=np.float64)
    center_ref = affine @ center_he
    center_ref_x, center_ref_y = float(center_ref[0]), float(center_ref[1])

    region_px = int(round(args.region_size_um / args.target_mpp))
    n_cols = (region_px - args.tile_size) // args.stride + 1
    n_rows = (region_px - args.tile_size) // args.stride + 1
    if n_cols < 1 or n_rows < 1:
        raise ValueError("The selected region is smaller than one tile.")
    step_ref_px = args.target_mpp / xenium_mpp
    roi_left_ref_px = center_ref_x - region_px * step_ref_px / 2
    roi_top_ref_px = center_ref_y - region_px * step_ref_px / 2
    roi_left_um = roi_left_ref_px * xenium_mpp
    roi_top_um = roi_top_ref_px * xenium_mpp

    channel_manifest: list[dict[str, str | int]]
    with tifffile.TiffFile(focus_path) as focus_tif:
        focus_series = focus_tif.series[0]
        channel_manifest = _channel_metadata(focus_tif, focus_series)
    channel_path_by_index = {
        int(item["channel_index"]): str(item["source_file"])
        for item in channel_manifest
    }

    tile_rows: list[dict[str, Any]] = []
    with OMEImage(focus_path, args.target_mpp) as focus, OMEImage(
        he_path, args.target_mpp
    ) as he:
        he_scale_physical = affine_scale * xenium_mpp
        relative_scale_error = abs(he_scale_physical - he.base_mpp_x) / he.base_mpp_x
        if relative_scale_error > 0.05:
            print(
                "WARNING: H&E physical pixel size and alignment scale differ by "
                f"{relative_scale_error:.1%}; review the alignment overlay.",
                file=sys.stderr,
            )

        with zarr.storage.ZipStore(str(mask_path), mode="r") as mask_store:
            mask_group = zarr.open_group(store=mask_store, mode="r")
            # Xenium mask array order follows polygon_set_names: nucleus, then cell.
            nucleus_mask = mask_group["masks/0"]
            cell_mask = mask_group["masks/1"]

            tile_index = 0
            for row in range(n_rows):
                for col in range(n_cols):
                    tile_id = f"r{row:02d}_c{col:02d}"
                    x_origin_ref = roi_left_ref_px + col * args.stride * step_ref_px
                    y_origin_ref = roi_top_ref_px + row * args.stride * step_ref_px
                    x_ref, y_ref = _reference_grid(
                        x_origin_ref, y_origin_ref, args.tile_size,
                        args.target_mpp, xenium_mpp,
                    )

                    inverse_points = inverse_affine @ np.vstack([
                        x_ref.ravel(),
                        y_ref.ravel(),
                        np.ones(x_ref.size, dtype=np.float64),
                    ])
                    x_he_base = inverse_points[0].reshape(x_ref.shape)
                    y_he_base = inverse_points[1].reshape(y_ref.shape)

                    focus_crop = _sample_cyx(focus, x_ref, y_ref, order=1)
                    he_crop = _sample_yxc(he, x_he_base, y_he_base, order=1)
                    cell_crop = _sample_yx(cell_mask, x_ref, y_ref)
                    nucleus_crop = _sample_yx(nucleus_mask, x_ref, y_ref)

                    crop_path = out_dir / "tiles" / f"{tile_id}.npz"
                    np.savez_compressed(
                        crop_path,
                        he=he_crop,
                        xenium_channels=focus_crop,
                        channel_names=np.asarray(
                            [item["channel_name"] for item in channel_manifest],
                            dtype=np.str_,
                        ),
                        cell_mask=cell_crop,
                        nucleus_mask=nucleus_crop,
                    )

                    tile_xmin_um = x_origin_ref * xenium_mpp
                    tile_ymin_um = y_origin_ref * xenium_mpp
                    tile_rows.append({
                        "tile_id": tile_id,
                        "row": row,
                        "col": col,
                        "x_origin_xenium_px": x_origin_ref,
                        "y_origin_xenium_px": y_origin_ref,
                        "x_min_um": tile_xmin_um,
                        "y_min_um": tile_ymin_um,
                        "tile_size_px": args.tile_size,
                        "target_mpp": args.target_mpp,
                        "crop_file": str(crop_path),
                    })
                    if tile_index == 0:
                        _save_overlay(out_dir / "qc" / "first_tile_he_dapi_overlay.png",
                                      he_crop, focus_crop[0])
                    tile_index += 1

    _write_csv(
        out_dir / "tiles.csv",
        tile_rows,
        [
            "tile_id", "row", "col", "x_origin_xenium_px", "y_origin_xenium_px",
            "x_min_um", "y_min_um", "tile_size_px", "target_mpp", "crop_file",
        ],
    )
    _write_csv(
        out_dir / "channels.csv",
        channel_manifest,
        ["channel_index", "channel_name", "category", "source_file"],
    )

    transcript_count = _write_transcript_tiles(
        data_root, out_dir, roi_left_um, roi_top_um,
        n_rows, n_cols, args.tile_size, args.stride, args.target_mpp,
    )
    cell_count = _write_cell_tiles(
        data_root, out_dir, roi_left_um, roi_top_um,
        n_rows, n_cols, args.tile_size, args.stride, args.target_mpp,
    )

    metadata = {
        "dataset": "Xenium_V1_Human_Kidney_FFPE_Protein_updated",
        "roi_name": args.roi_name,
        "alignment_matrix_path": str(alignment_path),
        "roi_center_he_px": [args.center_he_x, args.center_he_y],
        "roi_center_xenium_px": [center_ref_x, center_ref_y],
        "region_size_um": args.region_size_um,
        "target_mpp": args.target_mpp,
        "xenium_native_mpp": xenium_mpp,
        "tile_size_px": args.tile_size,
        "stride_px": args.stride,
        "tile_grid": [n_rows, n_cols],
        "alignment_matrix_he_px_to_xenium_px": affine.tolist(),
        "alignment_scale": affine_scale,
        "he_pixel_size_um": [he.base_mpp_x, he.base_mpp_y],
        "focus_pixel_size_um": [focus.base_mpp_x, focus.base_mpp_y],
        "he_pyramid_level": he.level_index,
        "focus_pyramid_level": focus.level_index,
        "focus_axes": focus.axes,
        "focus_shape_cyx": list(focus.base_shape),
        "focus_channels": len(channel_manifest),
        "transcript_points_in_tiles": transcript_count,
        "cell_centroids_in_tiles": cell_count,
        "transcript_source": str(data_root / "raw/transcripts/transcripts.parquet"),
        "cell_mask_source": str(mask_path),
        "note": (
            "All image tiles share Xenium coordinates. H&E was sampled through the "
            "inverse of the supplied HE-to-Xenium affine matrix. Transcript and cell "
            "coordinates are written in local tile pixels."
        ),
    }
    (out_dir / "roi.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(tile_rows)} tiles in {out_dir}")
    print(f"Transcript points: {transcript_count}; cell centroids: {cell_count}")


if __name__ == "__main__":
    main()

