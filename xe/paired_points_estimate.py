"""Estimate an affine transform from paired H&E and Xenium image landmarks."""

import argparse
import csv
from pathlib import Path

import numpy as np


def estimate_affine_transform(src, tgt):
    """Map source points to target points using least squares.

    src and tgt have shape (2, N), with one [x, y] point per column.
    The returned 3x3 matrix maps homogeneous source coordinates to target
    coordinates: tgt ~= M[:2, :2] @ src + M[:2, 2, None].
    """
    src = np.asarray(src, dtype=float)
    tgt = np.asarray(tgt, dtype=float)

    if src.ndim != 2 or src.shape[0] != 2:
        raise ValueError("src must have shape (2, N), with one [x, y] point per column.")
    if tgt.shape != src.shape:
        raise ValueError("tgt must have the same shape as src: (2, N).")
    if src.shape[1] < 3:
        raise ValueError("At least three point pairs are required for an affine transform.")
    if not np.isfinite(src).all() or not np.isfinite(tgt).all():
        raise ValueError("src and tgt coordinates must be finite.")

    x_aug = np.vstack([src, np.ones(src.shape[1])])
    if np.linalg.matrix_rank(x_aug) < 3:
        raise ValueError("Source points must include at least three non-collinear locations.")
    y_aug = np.vstack([tgt, np.ones(tgt.shape[1])])

    trans, _, _, _ = np.linalg.lstsq(x_aug.T, y_aug.T, rcond=None)
    trans = trans.T
    y_pred = (x_aug.T @ trans.T).T[:-1, :]
    residuals = np.linalg.norm(tgt - y_pred, axis=0)
    rms = float(np.sqrt(np.mean(residuals**2)))
    return trans, y_pred, rms


def read_points_csv(csv_path):
    """Read the point-picker CSV and return rows with complete point pairs."""
    required = {"he_x", "he_y", "dapi_x", "dapi_y"}
    rows = []
    skipped = []

    with Path(csv_path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row.")
        reader.fieldnames = [name.strip() if name else "" for name in reader.fieldnames]
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "CSV is missing required columns: " + ", ".join(sorted(missing))
                + ". Expected he_x, he_y, dapi_x, dapi_y."
            )

        for row in reader:
            point_id = (row.get("id") or f"row_{reader.line_num}").strip()
            values = [row.get(name, "").strip() for name in ("he_x", "he_y", "dapi_x", "dapi_y")]
            if not any(values):
                skipped.append(point_id)
                continue
            if not all(values):
                raise ValueError(f"Point {point_id} has an incomplete H&E/DAPI coordinate pair.")
            try:
                coords = [float(value) for value in values]
            except ValueError as exc:
                raise ValueError(f"Point {point_id} contains a non-numeric coordinate.") from exc
            if not np.isfinite(coords).all():
                raise ValueError(f"Point {point_id} contains a non-finite coordinate.")

            role = (row.get("role") or "fit").strip().lower() or "fit"
            if role not in {"fit", "holdout"}:
                raise ValueError(f"Point {point_id} has unknown role {role!r}; use fit or holdout.")
            rows.append({"id": point_id, "role": role, "he_x": coords[0], "he_y": coords[1],
                         "dapi_x": coords[2], "dapi_y": coords[3]})

    return rows, skipped


def points_array(rows, prefix):
    return np.array([[row[f"{prefix}_x"] for row in rows],
                     [row[f"{prefix}_y"] for row in rows]], dtype=float)


def apply_affine(matrix, points):
    return matrix[:2, :2] @ points + matrix[:2, 2, None]


def load_affine_matrix(path):
    matrix = np.loadtxt(path, delimiter=",")
    if matrix.shape != (3, 3):
        raise ValueError(f"Official affine matrix must be 3x3; got {matrix.shape}.")
    return matrix


def render_alignment_preview(matrix, he_path, dapi_path, preview_level, output_dir, prefix):
    """Warp H&E onto a DAPI pyramid level and save aligned and overlay PNGs."""
    import tifffile
    import zarr
    from PIL import Image

    with tifffile.TiffFile(he_path) as he_tiff:
        he_series = he_tiff.series[0]
        if he_series.axes != "YXS":
            raise ValueError(f"H&E TIFF must have YXS axes; found {he_series.axes}.")
        if preview_level >= len(he_series.levels):
            raise ValueError(f"H&E TIFF has no pyramid level {preview_level}.")
        he_level = he_series.levels[preview_level]
        he_full_h, he_full_w = he_series.shape[:2]
        he_h, he_w = he_level.shape[:2]
        he_pixels = np.asarray(zarr.open(he_level.aszarr(), mode="r")[:, :, :3], dtype=np.uint8)

    with tifffile.TiffFile(dapi_path) as dapi_tiff:
        dapi_series = dapi_tiff.series[0]
        if dapi_series.axes != "CYX":
            raise ValueError(f"DAPI OME-TIFF must have CYX axes; found {dapi_series.axes}.")
        if preview_level >= len(dapi_series.levels):
            raise ValueError(f"DAPI TIFF has no pyramid level {preview_level}.")
        dapi_level = dapi_series.levels[preview_level]
        _, dapi_full_h, dapi_full_w = dapi_series.shape
        dapi_h, dapi_w = dapi_level.shape[1:]
        dapi_pixels = np.asarray(zarr.open(dapi_level.aszarr(), mode="r")[0, :, :])

    # Convert the full-resolution H&E->DAPI transform to the two selected
    # pyramid coordinate systems, accounting for each level's exact dimensions.
    he_scale = np.diag([he_full_w / he_w, he_full_h / he_h, 1.0])
    dapi_scale = np.diag([dapi_full_w / dapi_w, dapi_full_h / dapi_h, 1.0])
    level_matrix = np.linalg.inv(dapi_scale) @ matrix @ he_scale
    inverse = np.linalg.inv(level_matrix)

    he_image = Image.fromarray(he_pixels, mode="RGB")
    aligned = he_image.transform(
        (dapi_w, dapi_h),
        Image.Transform.AFFINE,
        tuple(inverse[:2, :].reshape(-1)),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(255, 255, 255),
    )

    nonzero = dapi_pixels[dapi_pixels > 0]
    low, high = np.percentile(nonzero, [2, 99.5]) if nonzero.size else (0, 1)
    if high <= low:
        high = low + 1
    dapi_gray = np.clip((dapi_pixels.astype(np.float32) - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
    dapi_rgb = np.zeros((dapi_h, dapi_w, 3), dtype=np.uint8)
    dapi_rgb[:, :, 1] = (dapi_gray * 0.72).astype(np.uint8)
    dapi_rgb[:, :, 2] = dapi_gray
    aligned_rgb = np.asarray(aligned, dtype=np.float32)
    overlay = np.clip(aligned_rgb * 0.78 + dapi_rgb.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_path = output_dir / f"{prefix}_he_aligned_level{preview_level}.png"
    dapi_path_out = output_dir / f"{prefix}_dapi_level{preview_level}.png"
    overlay_path = output_dir / f"{prefix}_overlay_level{preview_level}.png"
    aligned.save(aligned_path)
    Image.fromarray(dapi_gray, mode="L").save(dapi_path_out)
    Image.fromarray(overlay, mode="RGB").save(overlay_path)

    print(f"Saved aligned H&E: {aligned_path} ({dapi_w} x {dapi_h} DAPI-level pixels)")
    print(f"Saved DAPI preview: {dapi_path_out}")
    print(f"Saved H&E/DAPI overlay: {overlay_path}")


def run_csv(args):
    rows, skipped = read_points_csv(args.csv)
    if args.fit_role == "all":
        fit_rows = rows
        holdout_rows = []
    else:
        fit_rows = [row for row in rows if row["role"] == "fit"]
        holdout_rows = [row for row in rows if row["role"] == "holdout"]

    if len(fit_rows) < 3:
        raise ValueError(f"Need at least 3 Fit rows; found {len(fit_rows)}.")

    src_fit = points_array(fit_rows, "he")
    tgt_fit = points_array(fit_rows, "dapi")
    matrix, _, fit_rms = estimate_affine_transform(src_fit, tgt_fit)

    print(f"CSV: {args.csv}")
    print(f"Complete pairs: {len(rows)} | fit: {len(fit_rows)} | holdout: {len(holdout_rows)}")
    if skipped:
        print("Skipped empty rows: " + ", ".join(skipped))
    print("Estimated H&E-to-DAPI affine matrix:")
    with np.printoptions(precision=8, suppress=True):
        print(matrix)
    print(f"Fit RMS: {fit_rms:.3f} DAPI pixels")

    if holdout_rows:
        src_holdout = points_array(holdout_rows, "he")
        tgt_holdout = points_array(holdout_rows, "dapi")
        holdout_errors = np.linalg.norm(apply_affine(matrix, src_holdout) - tgt_holdout, axis=0)
        holdout_rms = float(np.sqrt(np.mean(holdout_errors**2)))
        print(f"Holdout RMS: {holdout_rms:.3f} DAPI pixels")
    else:
        holdout_errors = np.array([])
        if args.fit_role == "fit":
            print("Holdout RMS: not available (CSV has no Holdout rows).")

    official = load_affine_matrix(args.official_matrix) if args.official_matrix else None
    print("\nPer-point errors (DAPI pixels):")
    print("id\trole\tfitted_error" + ("\tofficial_error" if official is not None else ""))
    for row in rows:
        src = np.array([[row["he_x"]], [row["he_y"]]])
        tgt = np.array([[row["dapi_x"]], [row["dapi_y"]]])
        fitted_error = float(np.linalg.norm(apply_affine(matrix, src)[:, 0] - tgt[:, 0]))
        line = f"{row['id']}\t{row['role']}\t{fitted_error:.2f}"
        if official is not None:
            official_error = float(np.linalg.norm(apply_affine(official, src)[:, 0] - tgt[:, 0]))
            line += f"\t{official_error:.2f}"
        print(line)

    if official is not None:
        official_fit_errors = np.linalg.norm(apply_affine(official, src_fit) - tgt_fit, axis=0)
        print(f"Official matrix RMS on Fit rows: {np.sqrt(np.mean(official_fit_errors**2)):.3f} DAPI pixels")
        if holdout_rows:
            official_holdout_errors = np.linalg.norm(apply_affine(official, src_holdout) - tgt_holdout, axis=0)
            print(f"Official matrix RMS on Holdout rows: {np.sqrt(np.mean(official_holdout_errors**2)):.3f} DAPI pixels")
        print("Estimated minus official matrix:")
        with np.printoptions(precision=8, suppress=True):
            print(matrix - official)

    if args.output_matrix:
        np.savetxt(args.output_matrix, matrix, delimiter=",", fmt="%.12g")
        print(f"Saved matrix to: {args.output_matrix}")
    return matrix, official


def run_demo():
    src = np.array([[0, 1, 0, 2, -1], [0, 0, 1, 1, 2]], dtype=float)
    tgt = np.array([[3, 4.2, 3.2, 5.6, 2.2], [-2, -2.1, -1.1, -1.3, -0.1]], dtype=float)
    matrix, prediction, rms = estimate_affine_transform(src, tgt)
    print("Demo estimated affine matrix:")
    with np.printoptions(precision=3, suppress=True):
        print(matrix)
        print("Predicted target points:")
        print(prediction)
    print(f"RMS error: {rms:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Point-picker CSV with he_x/he_y and dapi_x/dapi_y columns")
    parser.add_argument("--fit-role", choices=["fit", "all"], default="fit",
                        help="Use only rows marked Fit (default), or use every complete row")
    parser.add_argument("--official-matrix", type=Path,
                        help="Optional Xenium affine matrix CSV for direct comparison")
    parser.add_argument("--output-matrix", type=Path,
                        help="Optional path to save the estimated 3x3 matrix")
    parser.add_argument("--render-preview", action="store_true",
                        help="Warp H&E to the DAPI grid and save aligned and overlay PNG previews")
    parser.add_argument("--he-image", type=Path,
                        default=Path(__file__).resolve().parents[1] / "xe_human_kidney_data/raw/morphology_focus/he/he.tif",
                        help="Pyramidal H&E TIFF used with --render-preview")
    parser.add_argument("--dapi-image", type=Path,
                        default=Path(__file__).resolve().parents[1] / "xe_human_kidney_data/raw/morphology_focus/ch0000_dapi.ome.tif",
                        help="Pyramidal Xenium OME-TIFF used with --render-preview")
    parser.add_argument("--preview-level", type=int, default=4,
                        help="TIFF pyramid level for manageable preview images (default: 4)")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "alignment_preview",
                        help="Directory for aligned preview PNGs")
    args = parser.parse_args()
    if args.csv:
        matrix, official = run_csv(args)
        if args.render_preview:
            if args.preview_level < 0:
                parser.error("--preview-level must be non-negative")
            render_alignment_preview(matrix, args.he_image, args.dapi_image,
                                     args.preview_level, args.output_dir, "estimated")
            if official is not None:
                render_alignment_preview(official, args.he_image, args.dapi_image,
                                         args.preview_level, args.output_dir, "official")
    elif args.official_matrix or args.output_matrix or args.render_preview:
        parser.error("--official-matrix, --output-matrix, and --render-preview require --csv")
    else:
        run_demo()


if __name__ == "__main__":
    main()
