#!/usr/bin/env python3
"""Preprocess Xenium full-slide image and segmentation tiles into Zarr."""

from __future__ import annotations

import argparse
import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import zarr
from scipy.ndimage import map_coordinates


def _ome_pixels(ome_xml: str) -> ET.Element:
    root = ET.fromstring(ome_xml)
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] == "Pixels":
            return node
    raise ValueError("OME-TIFF has no Pixels metadata.")


def _unit_to_um(value: float, unit: str | None) -> float:
    normalized = (unit or "µm").replace("μ", "µ").lower()
    if normalized in {"µm", "um", "micrometer", "micrometers", "micron", "microns"}:
        return value
    if normalized in {"nm", "nanometer", "nanometers"}:
        return value / 1000.0
    if normalized in {"mm", "millimeter", "millimeters"}:
        return value * 1000.0
    raise ValueError(f"Unsupported OME pixel-size unit: {unit!r}")


def _spatial_shape(shape: tuple[int, ...], axes: str) -> tuple[int, int]:
    return int(shape[axes.index("Y")]), int(shape[axes.index("X")])


def _choose_level(
    series: tifffile.TiffPageSeries,
    base_mpp_x: float,
    base_mpp_y: float,
    target_mpp: float,
) -> tuple[int, float, float]:
    base_h, base_w = _spatial_shape(series.levels[0].shape, series.levels[0].axes)
    best: tuple[float, int, float, float] | None = None
    for index, level in enumerate(series.levels):
        height, width = _spatial_shape(level.shape, level.axes)
        factor_x, factor_y = base_w / width, base_h / height
        level_mpp = math.sqrt(
            (base_mpp_x * factor_x) * (base_mpp_y * factor_y)
        )
        score = abs(math.log(level_mpp / target_mpp))
        if best is None or score < best[0]:
            best = (score, index, factor_x, factor_y)
    if best is None:
        raise ValueError("OME-TIFF has no pyramid levels.")
    return best[1], best[2], best[3]


class OMEImage:
    def __init__(self, path: Path, target_mpp: float) -> None:
        self.tif = tifffile.TiffFile(path)
        if not self.tif.series:
            self.tif.close()
            raise ValueError(f"No image series found in {path}.")
        self.series = self.tif.series[0]
        self.axes = self.series.axes
        self.base_shape = tuple(int(value) for value in self.series.shape)
        self.channel_names: tuple[str, ...] = ()
        if self.axes == "CYX":
            pixels = _ome_pixels(self.tif.ome_metadata or "")
            self.channel_names = tuple(
                node.attrib.get("Name", f"channel_{index:02d}")
                for index, node in enumerate(
                    child for child in pixels
                    if child.tag.rsplit("}", 1)[-1] == "Channel"
                )
            )
            if len(self.channel_names) != self.base_shape[0]:
                self.tif.close()
                raise ValueError(
                    "OME channel metadata does not match the focus channel count."
                )
        self.base_height, self.base_width = _spatial_shape(
            self.series.shape, self.axes
        )
        pixels = _ome_pixels(self.tif.ome_metadata or "")
        self.base_mpp_x = _unit_to_um(
            float(pixels.attrib["PhysicalSizeX"]),
            pixels.attrib.get("PhysicalSizeXUnit"),
        )
        self.base_mpp_y = _unit_to_um(
            float(pixels.attrib["PhysicalSizeY"]),
            pixels.attrib.get("PhysicalSizeYUnit"),
        )
        self.level_index, self.factor_x, self.factor_y = _choose_level(
            self.series, self.base_mpp_x, self.base_mpp_y, target_mpp
        )
        self.level = self.series.levels[self.level_index]
        self.store = self.level.aszarr()
        array = zarr.open(self.store, mode="r")
        if isinstance(array, zarr.Group):
            level_key = str(self.level_index)
            if level_key not in array:
                self.store.close()
                self.tif.close()
                raise ValueError(f"OME pyramid store has no level {level_key}.")
            array = array[level_key]
        self.array = array
        self.level_height, self.level_width = _spatial_shape(
            self.level.shape, self.level.axes
        )

    def close(self) -> None:
        try:
            self.store.close()
        finally:
            self.tif.close()


def _sampling_window(
    image_width: int,
    image_height: int,
    x_base: np.ndarray,
    y_base: np.ndarray,
    factor_x: float,
    factor_y: float,
) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    x = np.asarray(x_base, dtype=np.float64) / factor_x
    y = np.asarray(y_base, dtype=np.float64) / factor_y
    x0 = max(0, int(math.floor(float(np.nanmin(x)))) - 2)
    y0 = max(0, int(math.floor(float(np.nanmin(y)))) - 2)
    x1 = min(image_width, int(math.ceil(float(np.nanmax(x)))) + 3)
    y1 = min(image_height, int(math.ceil(float(np.nanmax(y)))) + 3)
    return x, y, x0, y0, x1, y1


def _sample_cyx(
    image: OMEImage,
    channel_indices: list[int],
    x_base: np.ndarray,
    y_base: np.ndarray,
) -> np.ndarray:
    if image.axes != "CYX":
        raise ValueError(f"Expected CYX focus image, got {image.axes!r}.")
    x, y, x0, y0, x1, y1 = _sampling_window(
        image.level_width,
        image.level_height,
        x_base,
        y_base,
        image.factor_x,
        image.factor_y,
    )
    height, width = x.shape
    if x1 <= x0 or y1 <= y0:
        return np.zeros((len(channel_indices), height, width), dtype=np.uint16)

    coordinates = np.vstack([(y - y0).ravel(), (x - x0).ravel()])
    output = np.empty((len(channel_indices), height, width), dtype=np.uint16)
    for output_index, channel_index in enumerate(channel_indices):
        block = np.asarray(image.array[channel_index, y0:y1, x0:x1])
        sampled = map_coordinates(
            block.astype(np.float32, copy=False),
            coordinates,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ).reshape(height, width)
        output[output_index] = np.clip(
            np.rint(sampled), 0, np.iinfo(np.uint16).max
        ).astype(np.uint16)
    return output


def _sample_yxc(
    image: OMEImage,
    x_base: np.ndarray,
    y_base: np.ndarray,
) -> np.ndarray:
    if image.axes != "YXS":
        raise ValueError(f"Expected YXS H&E image, got {image.axes!r}.")
    x, y, x0, y0, x1, y1 = _sampling_window(
        image.level_width,
        image.level_height,
        x_base,
        y_base,
        image.factor_x,
        image.factor_y,
    )
    height, width = x.shape
    if x1 <= x0 or y1 <= y0:
        return np.zeros((3, height, width), dtype=np.uint8)

    block = np.asarray(image.array[y0:y1, x0:x1, :])
    coordinates = np.vstack([(y - y0).ravel(), (x - x0).ravel()])
    channels: list[np.ndarray] = []
    for channel_index in range(block.shape[-1]):
        sampled = map_coordinates(
            block[:, :, channel_index].astype(np.float32, copy=False),
            coordinates,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ).reshape(height, width)
        channels.append(
            np.clip(np.rint(sampled), 0, 255).astype(np.uint8)
        )
    return np.stack(channels, axis=0)


def _sample_label(
    array: zarr.Array,
    x_base: np.ndarray,
    y_base: np.ndarray,
) -> np.ndarray:
    height, width = array.shape[-2:]
    x, y, x0, y0, x1, y1 = _sampling_window(
        width, height, x_base, y_base, 1.0, 1.0
    )
    out_height, out_width = x.shape
    if x1 <= x0 or y1 <= y0:
        return np.zeros((out_height, out_width), dtype=np.uint32)

    block = np.asarray(array[y0:y1, x0:x1])
    sampled = map_coordinates(
        block.astype(np.float32, copy=False),
        np.vstack([(y - y0).ravel(), (x - x0).ravel()]),
        order=0,
        mode="constant",
        cval=0.0,
        prefilter=False,
    ).reshape(out_height, out_width)
    return np.rint(sampled).astype(np.uint32)


def _crop_native_channels(
    array: zarr.Array,
    x_origin_px: int,
    y_origin_px: int,
    valid_h_px: int,
    valid_w_px: int,
    tile_size_px: int,
) -> np.ndarray:
    output = np.zeros((28, tile_size_px, tile_size_px), dtype=np.uint16)
    y_end = y_origin_px + valid_h_px
    x_end = x_origin_px + valid_w_px
    output[0, :valid_h_px, :valid_w_px] = np.asarray(
        array[0, y_origin_px:y_end, x_origin_px:x_end]
    )
    output[1:, :valid_h_px, :valid_w_px] = np.asarray(
        array[8:35, y_origin_px:y_end, x_origin_px:x_end]
    )
    return output


def _crop_native_labels(
    array: zarr.Array,
    x_origin_px: int,
    y_origin_px: int,
    valid_h_px: int,
    valid_w_px: int,
    tile_size_px: int,
) -> np.ndarray:
    output = np.zeros((tile_size_px, tile_size_px), dtype=np.uint32)
    y_end = y_origin_px + valid_h_px
    x_end = x_origin_px + valid_w_px
    output[:valid_h_px, :valid_w_px] = np.asarray(
        array[y_origin_px:y_end, x_origin_px:x_end]
    )
    return output


def _reference_grid(
    x_origin_px: float,
    y_origin_px: float,
    tile_size_px: int,
    target_mpp: float,
    xenium_mpp: float,
) -> tuple[np.ndarray, np.ndarray]:
    offsets = (np.arange(tile_size_px, dtype=np.float64) + 0.5)
    offsets *= target_mpp / xenium_mpp
    x = x_origin_px + offsets[None, :]
    y = y_origin_px + offsets[:, None]
    return (
        np.broadcast_to(x, (tile_size_px, tile_size_px)),
        np.broadcast_to(y, (tile_size_px, tile_size_px)),
    )


def _create_or_check_array(
    group: zarr.Group,
    name: str,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    shards: tuple[int, ...] | None,
    dtype: np.dtype[Any],
) -> zarr.Array:
    if name in group:
        array = group[name]
        if array.shape != shape or np.dtype(array.dtype) != dtype:
            raise ValueError(
                f"Existing {name} has shape/dtype {array.shape}/{array.dtype}; "
                f"expected {shape}/{dtype}."
            )
        return array
    return group.create_array(
        name,
        shape=shape,
        chunks=chunks,
        shards=shards,
        dtype=dtype,
    )


def preprocess_tiles(
    data_root: Path,
    index_dir: Path,
    output_dir: Path,
    alignment_matrix: Path,
    start_index: int = 0,
    limit: int | None = None,
    shard_tiles: int = 4,
) -> None:
    index_path = index_dir / "tiles.csv"
    metadata_path = index_dir / "slide_metadata.json"
    focus_path = data_root / "raw/morphology_focus/ch0000_dapi.ome.tif"
    he_path = data_root / "raw/morphology_focus/he/he.tif"
    mask_path = data_root / "raw/cells/cells.zarr.zip"
    for path in (index_path, metadata_path, focus_path, he_path, mask_path,
                 alignment_matrix):
        if not path.is_file():
            raise FileNotFoundError(path)
    if shard_tiles <= 0:
        raise ValueError("shard_tiles must be positive.")

    slide_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    tiles = list(csv.DictReader(index_path.open(newline="", encoding="utf-8")))
    tile_count = len(tiles)
    tile_size = int(slide_metadata["tile_size_px"])
    target_mpp = float(slide_metadata["xenium_mpp_um"])
    xenium_mpp = float(slide_metadata["xenium_mpp_um"])
    if not math.isclose(target_mpp, xenium_mpp, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("This native-resolution preprocessing requires matching MPP.")

    with tifffile.TiffFile(focus_path) as focus_tif:
        if not focus_tif.series or focus_tif.series[0].axes != "CYX":
            raise ValueError("Expected a CYX Xenium focus image.")
        channel_count = int(focus_tif.series[0].shape[0])
        focus_pixels = _ome_pixels(focus_tif.ome_metadata or "")
        focus_channel_names = tuple(
            node.attrib.get("Name", f"channel_{index:02d}")
            for index, node in enumerate(
                child for child in focus_pixels
                if child.tag.rsplit("}", 1)[-1] == "Channel"
            )
        )
    if len(focus_channel_names) != channel_count or channel_count != 35:
        raise ValueError(
            "Expected 35 focus channels with matching OME channel metadata."
        )
    xenium_indices = [0, *range(8, channel_count)]

    affine = np.loadtxt(alignment_matrix, delimiter=",", dtype=np.float64)
    if affine.shape != (3, 3) or not np.allclose(
        affine[2], [0.0, 0.0, 1.0], atol=1e-8
    ):
        raise ValueError("Alignment matrix must be a 3x3 affine matrix.")
    if abs(float(np.linalg.det(affine[:2, :2]))) < 1e-10:
        raise ValueError("Alignment matrix is singular.")
    inverse_affine = np.linalg.inv(affine)

    output_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = output_dir / "tile_arrays.zarr"
    group = zarr.open_group(str(zarr_path), mode="a", zarr_format=3)
    group.attrs.update({
        "tile_index": str(index_path),
        "tile_count": tile_count,
        "tile_size_px": tile_size,
        "target_mpp_um": target_mpp,
        "alignment_matrix_he_px_to_xenium_px": affine.tolist(),
        "xenium_channel_names": [
            focus_channel_names[index] for index in xenium_indices
        ],
        "xenium_channel_indices": xenium_indices,
    })

    he = _create_or_check_array(
        group, "he_rgb",
        (tile_count, 3, tile_size, tile_size),
        (1, 3, tile_size, tile_size),
        (shard_tiles, 3, tile_size, tile_size),
        np.dtype(np.uint8),
    )
    xenium = _create_or_check_array(
        group, "xenium_channels",
        (tile_count, len(xenium_indices), tile_size, tile_size),
        (1, len(xenium_indices), tile_size, tile_size),
        (shard_tiles, len(xenium_indices), tile_size, tile_size),
        np.dtype(np.uint16),
    )
    cell_masks = _create_or_check_array(
        group, "cell_instance_mask",
        (tile_count, tile_size, tile_size),
        (1, tile_size, tile_size),
        (shard_tiles, tile_size, tile_size),
        np.dtype(np.uint32),
    )
    nucleus_masks = _create_or_check_array(
        group, "nucleus_mask",
        (tile_count, tile_size, tile_size),
        (1, tile_size, tile_size),
        (shard_tiles, tile_size, tile_size),
        np.dtype(np.uint32),
    )
    processed = _create_or_check_array(
        group, "processed_tiles",
        (tile_count,),
        (min(4096, tile_count),),
        None,
        np.dtype(np.bool_),
    )

    start = max(0, start_index)
    stop = tile_count if limit is None else min(tile_count, start + limit)
    if start >= tile_count or stop <= start:
        raise ValueError(f"Requested empty tile range [{start}, {stop}).")

    focus = OMEImage(focus_path, target_mpp)
    he_image = OMEImage(he_path, target_mpp)
    mask_store = zarr.storage.ZipStore(str(mask_path), mode="r")
    try:
        mask_group = zarr.open_group(store=mask_store, mode="r")
        nucleus_source = mask_group["masks/0"]
        cell_source = mask_group["masks/1"]
        if focus.axes != "CYX":
            raise ValueError(f"Expected focus axes CYX, got {focus.axes!r}.")
        if he_image.axes != "YXS":
            raise ValueError(f"Expected H&E axes YXS, got {he_image.axes!r}.")

        for batch_start in range(start, stop, shard_tiles):
            batch_stop = min(batch_start + shard_tiles, stop)
            if bool(np.all(np.asarray(processed[batch_start:batch_stop]))):
                continue

            he_batch: list[np.ndarray] = []
            xenium_batch: list[np.ndarray] = []
            cell_batch: list[np.ndarray] = []
            nucleus_batch: list[np.ndarray] = []

            for tile_index in range(batch_start, batch_stop):
                tile = tiles[tile_index]
                x_origin = int(tile["x_origin_xenium_px"])
                y_origin = int(tile["y_origin_xenium_px"])
                valid_h_px = int(tile["valid_h_px"])
                valid_w_px = int(tile["valid_w_px"])
                x_ref, y_ref = _reference_grid(
                    x_origin, y_origin, tile_size, target_mpp, xenium_mpp
                )
                he_points = inverse_affine @ np.vstack([
                    x_ref.ravel(),
                    y_ref.ravel(),
                    np.ones(x_ref.size, dtype=np.float64),
                ])
                x_he = he_points[0].reshape(x_ref.shape)
                y_he = he_points[1].reshape(y_ref.shape)

                he_tile = _sample_yxc(he_image, x_he, y_he)
                he_tile[:, valid_h_px:, :] = 0
                he_tile[:, :, valid_w_px:] = 0
                he_batch.append(he_tile)
                xenium_batch.append(
                    _crop_native_channels(
                        focus.array,
                        x_origin,
                        y_origin,
                        valid_h_px,
                        valid_w_px,
                        tile_size,
                    )
                )
                cell_batch.append(
                    _crop_native_labels(
                        cell_source,
                        x_origin,
                        y_origin,
                        valid_h_px,
                        valid_w_px,
                        tile_size,
                    )
                )
                nucleus_batch.append(
                    _crop_native_labels(
                        nucleus_source,
                        x_origin,
                        y_origin,
                        valid_h_px,
                        valid_w_px,
                        tile_size,
                    )
                )

            he[batch_start:batch_stop] = np.stack(he_batch)
            xenium[batch_start:batch_stop] = np.stack(xenium_batch)
            cell_masks[batch_start:batch_stop] = np.stack(cell_batch)
            nucleus_masks[batch_start:batch_stop] = np.stack(nucleus_batch)
            processed[batch_start:batch_stop] = True
            if batch_stop % 1024 == 0 or batch_stop == stop:
                complete = int(np.asarray(processed[:]).sum())
                print(
                    f"Processed {complete}/{tile_count} tiles "
                    f"(latest range {batch_start}:{batch_stop}).",
                    flush=True,
                )
    finally:
        mask_store.close()
        focus.close()
        he_image.close()


def main() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    default_data_root = repository_root / "xe_human_kidney_data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_data_root)
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=default_data_root / "prepared/full_slide_native_128",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_data_root / "prepared/full_slide_native_128/offline",
    )
    parser.add_argument(
        "--alignment-matrix",
        type=Path,
        default=default_data_root
        / "raw/morphology_focus/he/"
        "Xenium_V1_Human_Kidney_FFPE_Protein_updated_he_imagealignment.csv",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-tiles", type=int, default=4)
    args = parser.parse_args()

    preprocess_tiles(
        data_root=args.data_root,
        index_dir=args.index_dir,
        output_dir=args.output_dir,
        alignment_matrix=args.alignment_matrix,
        start_index=args.start_index,
        limit=args.limit,
        shard_tiles=args.shard_tiles,
    )


if __name__ == "__main__":
    main()
