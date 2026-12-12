# Paired landmark picker for the kidney Xenium data

This small browser app lets you inspect the raw H&E and DAPI pyramidal TIFFs side by side, click corresponding landmarks, and download their full-resolution image pixel coordinates as a CSV. It reads the TIFF pyramids on demand, so it does not make full copies of the images.

## Run on YY4

In the YY4 terminal:

```bash
cd ~/lxm/virtues/xe/point_picker
/home1/liximing/miniconda3/envs/virtues/bin/python server.py
```

The server binds to `127.0.0.1:8789` and reads the current raw paths by default:

- `~/lxm/virtues/xe_human_kidney_data/raw/morphology_focus/he/he.tif`
- `~/lxm/virtues/xe_human_kidney_data/raw/morphology_focus/ch0000_dapi.ome.tif`, channel 0

If your terminal is an SSH remote session, open the **Ports** panel in VS Code, forward port `8789`, then open the forwarded local address. Or create an SSH tunnel from your laptop with `ssh -N -L 8789:127.0.0.1:8789 yy4` and visit <http://127.0.0.1:8789/>.

Stop the server with `Ctrl+C`.

## Pick points

Select or create a pair in the right panel. Click the landmark in H&E, then click the matching landmark in DAPI. Wheel zooms, dragging pans, and **Fit** returns to the whole image. Use several well-spaced landmarks; mark the points used for fitting as **Fit** and reserve a few as **Holdout** to check the fitted transform.

**Download paired_points.csv** exports `id`, `role`, `he_x`, `he_y`, `dapi_x`, and `dapi_y`. Coordinates are pixels in each full-resolution TIFF, with the origin at the top-left. Point rows also save in the browser's local storage until cleared.
