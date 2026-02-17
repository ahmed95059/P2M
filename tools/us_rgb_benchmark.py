import argparse
import csv
import io
import os
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import opensr_model
import planetary_computer as pc
from PIL import Image
from omegaconf import OmegaConf
from pystac_client import Client
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds, transform as window_transform
import requests
import torch
import torch.nn.functional as F
from tqdm import tqdm


@dataclass(frozen=True)
class Zone:
    name: str
    bbox: tuple[float, float, float, float]


ZONES_US = [
    Zone("la", (-118.40, 33.98, -118.28, 34.08)),
    Zone("sf", (-122.48, 37.74, -122.36, 37.82)),
    Zone("nyc", (-74.05, 40.70, -73.93, 40.78)),
    Zone("chicago", (-87.70, 41.86, -87.58, 41.94)),
    Zone("houston", (-95.42, 29.72, -95.30, 29.80)),
    Zone("phoenix", (-112.12, 33.42, -112.00, 33.50)),
    Zone("seattle", (-122.38, 47.58, -122.26, 47.66)),
    Zone("denver", (-105.04, 39.71, -104.92, 39.79)),
    Zone("miami", (-80.23, 25.74, -80.11, 25.82)),
    Zone("boston", (-71.10, 42.33, -70.98, 42.41)),
]


def _load_opensr_cfg(url: str):
    text = requests.get(url, timeout=30).text
    return OmegaConf.load(io.StringIO(text))


def _load_pretrained(model, ckpt_version: str | None):
    if ckpt_version:
        return model.load_pretrained(ckpt_version)
    try:
        return model.load_pretrained()
    except TypeError:
        return model.load_pretrained(ckpt_version)


def _parse_bbox(s: str):
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be minx,miny,maxx,maxy")
    return tuple(parts)


def _pick_item(items):
    items = list(items)
    if not items:
        raise RuntimeError("No items found")
    items.sort(key=lambda it: float(it.properties.get("eo:cloud_cover", 100.0)))
    return items[0]


def _fetch_rgbnir(item, bbox):
    band_keys = ["B04", "B03", "B02", "B08"]  # R,G,B,NIR
    arrays = []
    profile = None
    out_transform = None
    for key in band_keys:
        href = item.assets[key].href
        with rio.open(href) as src:
            b = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
            win = from_bounds(*b, transform=src.transform)
            win = win.round_offsets().round_lengths()
            data = src.read(1, window=win, boundless=True, fill_value=0)
            arrays.append(data)
            if profile is None:
                profile = src.profile.copy()
                out_transform = window_transform(win, src.transform)
    arr = np.stack(arrays, axis=0)
    profile.update(
        {
            "height": arr.shape[1],
            "width": arr.shape[2],
            "count": 4,
            "driver": "GTiff",
            "transform": out_transform,
        }
    )
    return arr, profile


def _sr_infer_single(
    src_path: str,
    dst_path: str,
    srdiff,
    sampling_steps: int,
    normalize_lr: float,
    scale: int,
    lr_tile: int,
    lr_overlap: int,
    device: str,
):
    with rio.open(src_path) as src:
        height = src.height
        width = src.width
        profile = src.profile.copy()

        sr_tile = lr_tile * scale
        sr_overlap = lr_overlap * scale

        if height < lr_tile or width < lr_tile:
            raise ValueError(f"{src_path} is smaller than tile size")

        ys = list(range(0, max(1, height - lr_tile + 1), max(1, lr_tile - lr_overlap)))
        xs = list(range(0, max(1, width - lr_tile + 1), max(1, lr_tile - lr_overlap)))
        if ys[-1] != height - lr_tile:
            ys.append(height - lr_tile)
        if xs[-1] != width - lr_tile:
            xs.append(width - lr_tile)
        tiles = [(y, x) for y in ys for x in xs]

        # Raised-cosine blend to remove seams.
        wy = np.hanning(sr_tile) if sr_overlap > 0 else np.ones(sr_tile, dtype=np.float32)
        wx = np.hanning(sr_tile) if sr_overlap > 0 else np.ones(sr_tile, dtype=np.float32)
        w = np.outer(wy, wx).astype(np.float32)
        w /= max(1e-6, w.max())
        if sr_overlap <= 0:
            w.fill(1.0)

        out_h = height * scale
        out_w = width * scale
        out = np.zeros((4, out_h, out_w), dtype=np.float32)
        acc = np.zeros((out_h, out_w), dtype=np.float32)

        for y, x in tiles:
            lr = src.read(indexes=[1, 2, 3, 4], window=Window(x, y, lr_tile, lr_tile), boundless=True, fill_value=0)
            lr = (lr.astype(np.float32) / normalize_lr).clip(0.0, 1.0)
            lr_t = torch.from_numpy(lr).unsqueeze(0).to(device)
            with torch.no_grad():
                sr = srdiff.forward(lr_t, sampling_steps=sampling_steps).clamp(0, 1)
            sr_np = sr.squeeze(0).cpu().numpy().astype(np.float32)
            yy = y * scale
            xx = x * scale
            out[:, yy : yy + sr_tile, xx : xx + sr_tile] += sr_np * w[None, :, :]
            acc[yy : yy + sr_tile, xx : xx + sr_tile] += w

        acc[acc == 0] = 1.0
        out /= acc[None, :, :]
        out = np.clip(out * 10000.0, 0, 10000).astype(np.uint16)

        out_transform = profile["transform"] * Affine.scale(1.0 / scale)
        profile.update(
            {
                "height": out_h,
                "width": out_w,
                "count": 4,
                "dtype": "uint16",
                "transform": out_transform,
            }
        )
        with rio.open(dst_path, "w", **profile) as dst:
            dst.write(out)


def _to_u8(arr: np.ndarray, scale: float) -> np.ndarray:
    arr = np.clip(arr / scale, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8).transpose(1, 2, 0)


def _export_rgb_compare(lr_tif: str, sr_tif: str, out_png: str):
    with rio.open(sr_tif) as sds:
        sh, sw = sds.height, sds.width
        sr_rgb = sds.read([1, 2, 3]).astype(np.float32)
    with rio.open(lr_tif) as lds:
        lr_rgb_up = lds.read([1, 2, 3], out_shape=(3, sh, sw), resampling=Resampling.bilinear).astype(np.float32)

    lr_img = _to_u8(lr_rgb_up, 10000.0)
    sr_img = _to_u8(sr_rgb, 10000.0)
    split = np.concatenate([lr_img, sr_img], axis=1)
    m = lr_img.shape[1]
    split[:, m - 1 : m + 1, :] = 255
    Image.fromarray(split).save(out_png)

    white_frac = float(((sr_rgb[0] >= 9900) & (sr_rgb[1] >= 9900) & (sr_rgb[2] >= 9900)).mean())
    return white_frac


def main():
    parser = argparse.ArgumentParser(description="US 10-zone RGB visual benchmark (LR vs SR).")
    parser.add_argument("--out_dir", default="outputs/us_rgb_benchmark")
    parser.add_argument("--datetime", default="2024-01-01/2024-12-31")
    parser.add_argument("--cloud_lt", type=float, default=5.0)
    parser.add_argument("--opensr_cfg_url", default="https://raw.githubusercontent.com/ESAOpenSR/opensr-model/refs/heads/main/opensr_model/configs/config_10m.yaml")
    parser.add_argument("--sampling_steps", type=int, default=10)
    parser.add_argument("--normalize_lr", type=float, default=10000.0)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=10, help="Number of zones from preset list.")
    parser.add_argument("--zones", default="", help="Optional custom zones: name:minx,miny,maxx,maxy;...")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lr_dir = os.path.join(args.out_dir, "lr")
    sr_dir = os.path.join(args.out_dir, "sr")
    cmp_dir = os.path.join(args.out_dir, "compare")
    os.makedirs(lr_dir, exist_ok=True)
    os.makedirs(sr_dir, exist_ok=True)
    os.makedirs(cmp_dir, exist_ok=True)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    zones = []
    if args.zones.strip():
        for part in args.zones.split(";"):
            if not part.strip():
                continue
            name, bbox_s = part.split(":", 1)
            zones.append(Zone(name.strip(), _parse_bbox(bbox_s)))
    else:
        zones = ZONES_US[: max(1, args.limit)]

    cfg = _load_opensr_cfg(args.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg, device=device)
    _load_pretrained(srdiff, getattr(cfg, "ckpt_version", None))
    srdiff.eval()

    catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)

    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "zone",
                "item_id",
                "datetime",
                "cloud_cover",
                "lr_tif",
                "sr_tif",
                "compare_png",
                "sr_white_frac_ge_9900",
            ]
        )

        for zone in tqdm(zones, desc="Zones"):
            search = catalog.search(
                collections=["sentinel-2-l2a"],
                bbox=list(zone.bbox),
                datetime=args.datetime,
                query={"eo:cloud_cover": {"lt": args.cloud_lt}},
            )
            item = _pick_item(search.items())
            arr, profile = _fetch_rgbnir(item, zone.bbox)

            lr_path = os.path.join(lr_dir, f"{zone.name}_lr.tif")
            sr_path = os.path.join(sr_dir, f"{zone.name}_sr_x4.tif")
            cmp_path = os.path.join(cmp_dir, f"{zone.name}_compare_lr_sr_rgb.png")

            with rio.open(lr_path, "w", **profile) as dst:
                dst.write(arr)

            _sr_infer_single(
                src_path=lr_path,
                dst_path=sr_path,
                srdiff=srdiff,
                sampling_steps=args.sampling_steps,
                normalize_lr=args.normalize_lr,
                scale=args.scale,
                lr_tile=args.tile,
                lr_overlap=args.overlap,
                device=device,
            )

            white_frac = _export_rgb_compare(lr_path, sr_path, cmp_path)
            w.writerow(
                [
                    zone.name,
                    item.id,
                    item.properties.get("datetime", ""),
                    item.properties.get("eo:cloud_cover", ""),
                    lr_path,
                    sr_path,
                    cmp_path,
                    f"{white_frac:.6f}",
                ]
            )

    report_path = os.path.join(args.out_dir, "README_check.txt")
    with open(report_path, "w", newline="") as f:
        f.write("US RGB visual benchmark completed.\n")
        f.write(f"Generated on: {datetime.utcnow().isoformat()}Z\n")
        f.write("Model: OpenSR diffusion only (adapter disabled for stability on current US scenes).\n")
        f.write("Unseen strictness note: SEN2NAIP TACO reader exposes only pair binaries, not scene IDs/timestamps.\n")
        f.write("This run uses 2024 Sentinel-2 L2A STAC scenes from Planetary Computer, likely unseen but not provable as strict no-overlap.\n")
        f.write("See manifest.csv for zone item IDs and outputs.\n")

    print(f"Done. Outputs in: {args.out_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
