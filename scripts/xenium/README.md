# Xenium pilot-region preparation

This script reads the small, annotated tumor/immune region from xe_human_kidney_data/raw, aligns the external H&E image to Xenium coordinates, and writes non-overlapping VirTues-sized crops.

The pilot defaults are centered at H&E source pixel (18840, 12335), with a 280 µm × 280 µm region. At 1.0 µm/pixel, this gives a 280-pixel field and four complete 128 × 128 tiles. The affine matrix is read from raw/morphology_focus/he/*imagealignment.csv.

Each tile NPZ contains:

- he: RGB H&E, channel-first (3, H, W), uint8
- xenium_channels: the 35-channel 2D morphology-focus stack, (C, H, W), uint16
- channel_names: names from the OME metadata
- cell_mask and nucleus_mask: label images sampled with nearest-neighbor interpolation

The output also contains tiles.csv, channels.csv, per-tile transcript points in transcripts.parquet, per-tile cell centroids in cells.parquet, and a H&E/DAPI overlay in qc/.

The script reads the tiled TIFF pyramids lazily. It does not load the full-slide images into memory. The 3D morphology.ome.tif is not used in this first 2D pilot; morphology_focus supplies the DAPI, segmentation-stain, background, and protein channels.

## Run on yy4

Install the JPEG2000 decoder in the existing environment:

    conda run -n virtues python -m pip install -r scripts/xenium/requirements.txt

Then run from the VirTues repository root:

    conda run -n virtues python scripts/xenium/prepare_pilot_region.py \
      --data-root /home1/liximing/lxm/virtues/xe_human_kidney_data \
      --out-dir /home1/liximing/lxm/virtues/xe_human_kidney_data/prepared/pilot_tumor_immune

The script refuses to overwrite a non-empty output directory. Use a new output directory for a second region or parameter set.

The tile mask arrays retain the Xenium cells.zarr.zip label values. The cell table provides centroids and cell IDs; label-to-cell joins should use the provided Xenium cell/boundary metadata when constructing a downstream target.

