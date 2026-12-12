#!/usr/bin/env python3
"""Browse paired H&E / Xenium images and export landmark coordinates."""

from __future__ import annotations

import argparse
import io
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import tifffile
import zarr
from PIL import Image


TILE_SIZE = 512
STATIC_DIR = Path(__file__).resolve().parent


class PyramidImage:
    def __init__(self, path: Path, layer: str, channel: int = 0):
        self.path = path
        self.layer = layer
        self.channel = channel
        self.tiff = tifffile.TiffFile(path)
        self.series = self.tiff.series[0]
        self.axes = self.series.axes
        self.levels = []
        self.arrays = []

        for level in self.series.levels:
            shape = tuple(int(x) for x in level.shape)
            if self.axes == "CYX":
                _, height, width = shape
            elif self.axes == "YXS":
                height, width, _ = shape
            else:
                raise ValueError(f"Unsupported axes {self.axes!r} for {path}")
            self.levels.append({"width": width, "height": height})
            self.arrays.append(zarr.open(level.aszarr(), mode="r"))

        self.width = self.levels[0]["width"]
        self.height = self.levels[0]["height"]
        self.contrast = (0, 1)
        if self.axes == "CYX":
            # Use the coarsest pyramid to choose a stable display window without
            # scanning the full-resolution 35-channel source image.
            coarse = np.asarray(self.arrays[-1][channel, :, :], dtype=np.float32)
            nonzero = coarse[coarse > 0]
            if nonzero.size:
                low, high = np.percentile(nonzero, [2, 99.5]).tolist()
            else:
                low, high = 0.0, 1.0
            if high <= low:
                high = low + 1.0
            self.contrast = (float(low), float(high))

    def metadata(self):
        return {
            "layer": self.layer,
            "width": self.width,
            "height": self.height,
            "axes": self.axes,
            "channel": self.channel if self.axes == "CYX" else None,
            "levels": self.levels,
            "contrast": self.contrast,
        }

    def tile_jpeg(self, level_index: int, tile_x: int, tile_y: int) -> bytes:
        if not (0 <= level_index < len(self.levels)):
            raise ValueError("Pyramid level is out of range")
        level = self.levels[level_index]
        x0, y0 = tile_x * TILE_SIZE, tile_y * TILE_SIZE
        if x0 >= level["width"] or y0 >= level["height"]:
            raise ValueError("Tile is outside the image")
        x1 = min(x0 + TILE_SIZE, level["width"])
        y1 = min(y0 + TILE_SIZE, level["height"])
        arr = self.arrays[level_index]
        if self.axes == "CYX":
            pixels = np.asarray(arr[self.channel, y0:y1, x0:x1])
            low, high = self.contrast
            pixels = np.clip((pixels.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255)
            image = Image.fromarray(pixels.astype(np.uint8), mode="L").convert("RGB")
        else:
            pixels = np.asarray(arr[y0:y1, x0:x1, :3])
            image = Image.fromarray(pixels.astype(np.uint8), mode="RGB")
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=90, optimize=True)
        return output.getvalue()


def make_handler(images):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[{self.log_date_time_string()}] {fmt % args}")

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/meta":
                payload = {name: image.metadata() for name, image in images.items()}
                payload["tileSize"] = TILE_SIZE
                payload["sample"] = "Xenium human kidney FFPE"
                return self.send_json(payload)
            if parsed.path == "/api/tile":
                query = parse_qs(parsed.query)
                try:
                    layer = query["layer"][0]
                    image = images[layer]
                    level = int(query["level"][0])
                    x = int(query["x"][0])
                    y = int(query["y"][0])
                    data = image.tile_jpeg(level, x, y)
                except (KeyError, IndexError, ValueError) as exc:
                    self.send_error(400, str(exc))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=600")
                self.end_headers()
                self.wfile.write(data)
                return
            if parsed.path == "/" or parsed.path == "/index.html":
                return self.send_file(STATIC_DIR / "index.html")
            if parsed.path.startswith("/static/"):
                name = parsed.path.removeprefix("/static/")
                candidate = (STATIC_DIR / name).resolve()
                if STATIC_DIR not in candidate.parents: return output.getvalue()


def make_handler(images):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[{self.log_date_time_string()}] {fmt % args}")

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/meta":
                payload = {name: image.metadata() for name, image in images.items()}
                payload["tileSize"] = TILE_SIZE
                payload["sample"] = "Xenium human kidney FFPE"
                return self.send_json(payload)
            if parsed.path == "/api/tile":
                query = parse_qs(parsed.query)
                try:
                    layer = query["layer"][0]
                    image = images[layer]
                    level = int(query["level"][0])
                    x = int(query["x"][0])
                    y = int(query["y"][0])
                    data = image.tile_jpeg(level, x, y)
                except (KeyError, IndexError, ValueError) as exc:
                    self.send_error(400, str(exc))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=600")
                self.end_headers()
                self.wfile.write(data)
                    self.send_error(403)
                    return
                return self.send_file(candidate)
            self.send_error(404)

        def send_json(self, payload):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def send_file(self, path):
            if not path.is_file():
                self.send_error(404)
                return
            data = path.read_bytes()
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main():
    default_root = Path.home() / "lxm/virtues/xe_human_kidney_data/raw/morphology_focus"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--he-tif", type=Path, default=default_root / "he/he.tif")
    parser.add_argument("--dapi-tif", type=Path, default=default_root / "ch0000_dapi.ome.tif")
    parser.add_argument("--dapi-channel", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1", help="Bind locally; use SSH port forwarding to reach it")
    parser.add_argument("--port", type=int, default=8789)
    args = parser.parse_args()

    missing = [str(path) for path in (args.he_tif, args.dapi_tif) if not path.is_file()]
    if missing:
        parser.error("Image not found: " + ", ".join(missing))

    print("Opening pyramidal TIFFs. This may take a few seconds…", flush=True)
    images = {
        "he": PyramidImage(args.he_tif, "he"),
        "dapi": PyramidImage(args.dapi_tif, "dapi", channel=args.dapi_channel),
    }
    server = ThreadingHTTPServer((args.host, args.port), make_handler(images))
    print(f"Point picker ready at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping point picker.", flush=True)
    finally:
        server.server_close()
        for image in images.values():
            image.tiff.close()


if __name__ == "__main__":
    main()
