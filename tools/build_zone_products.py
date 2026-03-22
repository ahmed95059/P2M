import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tools.export_rgb_compare import (  # noqa: E402
    _app_ready,
    _app_premium,
    _app_wow,
    _detail_overlay,
    _display_ready,
    _gamma_earth_clean,
    _gamma_earth_style,
    _shared_stretch,
    _sr_luma_lr_chroma,
    _to_float01,
)
from opensr_pro.models.display_refiner_rgb import apply_display_refiner, load_display_refiner  # noqa: E402
from tools.generate_tiles import generate_tiles_from_geotiff  # noqa: E402


def parse_zoom(s: str):
    if "-" in s:
        zmin, zmax = s.split("-", 1)
        return int(zmin), int(zmax)
    z = int(s)
    return z, z


def _resolve_resampling(name: str):
    return {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }[name]


def _write_rgb_geotiff(path: Path, rgb: np.ndarray, profile: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    out_profile = profile.copy()
    out_profile.update(
        {
            "driver": "GTiff",
            "count": 3,
            "dtype": "uint8",
            "compress": "deflate",
            "interleave": "pixel",
        }
    )
    with rio.open(path, "w", **out_profile) as dst:
        dst.write(out.transpose(2, 0, 1))


def _apply_vis_mode(args, lr_img: np.ndarray, sr_img: np.ndarray):
    if args.vis_mode == "linear":
        return np.clip(lr_img, 0.0, 1.0), np.clip(sr_img, 0.0, 1.0)
    if args.vis_mode == "shared_percentile":
        return _shared_stretch(lr_img, sr_img, args.p_low, args.p_high, args.gamma)
    if args.vis_mode == "display_ready":
        return _display_ready(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "sr_luma_lr_chroma":
        return _sr_luma_lr_chroma(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
        )
    if args.vis_mode == "detail_overlay":
        return _detail_overlay(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
        )
    if args.vis_mode == "gamma_earth_style":
        return _gamma_earth_style(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "gamma_earth_clean":
        return _gamma_earth_clean(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "app_ready":
        return _app_ready(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "app_premium":
        return _app_premium(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "app_wow":
        return _app_wow(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    raise ValueError(f"Unsupported vis_mode: {args.vis_mode}")


def _load_zones(path: Path):
    if not path.exists():
        return {"tileRoot": "../tiles", "locations": []}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {"tileRoot": "../tiles", "locations": data}
    if "locations" not in data:
        data["locations"] = []
    if "tileRoot" not in data:
        data["tileRoot"] = "../tiles"
    return data


def _save_zones(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def _upsert_zone(path: Path, zone: dict):
    data = _load_zones(path)
    locations = [loc for loc in data["locations"] if loc.get("id") != zone["id"]]
    locations.append(zone)
    locations.sort(key=lambda loc: loc.get("label", loc.get("id", "")))
    data["locations"] = locations
    _save_zones(path, data)


def _build_zone_entry(args, sr_path: Path):
    zmin, zmax = parse_zoom(args.zoom)
    default_zoom = args.default_zoom if args.default_zoom is not None else min(zmax, max(zmin, zmin + 1))
    with rio.open(sr_path) as src:
        minx, miny, maxx, maxy = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)

    center_lat = (miny + maxy) * 0.5
    center_lon = (minx + maxx) * 0.5
    return {
        "id": args.zone_id,
        "label": args.label or args.zone_id.upper(),
        "center": [round(center_lat, 6), round(center_lon, 6)],
        "zoom": int(default_zoom),
        "minZoom": int(zmin),
        "maxZoom": int(zmax),
        "bounds": [[round(miny, 6), round(minx, 6)], [round(maxy, 6), round(maxx, 6)]],
        "available": True,
    }


def main():
    parser = argparse.ArgumentParser(description="Build display-ready zone products and web tiles.")
    parser.add_argument("--zone_id", required=True, help="Short zone id used in tile folders, e.g. la")
    parser.add_argument("--label", default=None, help="Viewer label, e.g. US/LA")
    parser.add_argument("--lr", required=True, help="Input Sentinel-2 RGB+NIR GeoTIFF")
    parser.add_argument("--sr", required=True, help="SR output GeoTIFF (RGB+NIR)")
    parser.add_argument("--out_root", default="outputs/app", help="Output root for display-ready GeoTIFFs")
    parser.add_argument("--tiles_root", default="tiles", help="Tile root folder")
    parser.add_argument("--zones_path", default="webapp/zones.json", help="Viewer zones JSON")
    parser.add_argument("--zoom", default="12-17", help="Tile zoom range, e.g. 12-17")
    parser.add_argument("--default_zoom", type=int, default=None, help="Initial viewer zoom for this zone")
    parser.add_argument("--scale_lr", type=float, default=10000.0)
    parser.add_argument("--scale_sr", type=float, default=10000.0)
    parser.add_argument("--resampling", default="bilinear", choices=["nearest", "bilinear", "cubic"])
    parser.add_argument(
        "--vis_mode",
        default="app_ready",
        choices=[
            "linear",
            "shared_percentile",
            "display_ready",
            "sr_luma_lr_chroma",
            "detail_overlay",
            "gamma_earth_style",
            "gamma_earth_clean",
            "app_ready",
            "app_premium",
            "app_wow",
        ],
    )
    parser.add_argument("--p_low", type=float, default=0.5)
    parser.add_argument("--p_high", type=float, default=99.5)
    parser.add_argument("--gamma", type=float, default=1.22)
    parser.add_argument("--match_strength", type=float, default=0.97)
    parser.add_argument("--luma_strength", type=float, default=0.97)
    parser.add_argument("--detail_strength", type=float, default=0.78)
    parser.add_argument("--display_refiner_path", default=None, help="Optional trained RGB display refiner checkpoint.")
    parser.add_argument("--display_device", default=None, help="Device for display refiner inference (default: auto).")
    parser.add_argument("--display_tile", type=int, default=512, help="Tile size for display refiner inference.")
    parser.add_argument("--display_overlap", type=int, default=48, help="Overlap for display refiner inference.")
    args = parser.parse_args()

    out_dir = Path(args.out_root) / args.zone_id
    out_dir.mkdir(parents=True, exist_ok=True)

    lr_path = Path(args.lr)
    sr_path = Path(args.sr)
    lr_display_path = out_dir / "lr_display.tif"
    sr_display_path = out_dir / "sr_display.tif"
    meta_path = out_dir / "zone_meta.json"

    resampling = _resolve_resampling(args.resampling)

    with rio.open(sr_path) as sr_ds:
        sr_profile = sr_ds.profile.copy()
        sr_rgb = sr_ds.read(indexes=[1, 2, 3]).astype(np.float32)
        sr_h = sr_ds.height
        sr_w = sr_ds.width

    with rio.open(lr_path) as lr_ds:
        lr_rgb = lr_ds.read(
            indexes=[1, 2, 3],
            out_shape=(3, sr_h, sr_w),
            resampling=resampling,
        ).astype(np.float32)

    lr_img = _to_float01(lr_rgb, args.scale_lr)
    sr_img = _to_float01(sr_rgb, args.scale_sr)

    if args.display_refiner_path:
        model, residual_scale, refiner_device = load_display_refiner(args.display_refiner_path, device=args.display_device)
        sr_img = apply_display_refiner(
            model,
            sr_img,
            lr_img,
            device=refiner_device,
            residual_scale=residual_scale,
            tile_size=args.display_tile,
            overlap=args.display_overlap,
        )

    lr_vis, sr_vis = _apply_vis_mode(args, lr_img, sr_img)

    _write_rgb_geotiff(lr_display_path, lr_vis, sr_profile)
    _write_rgb_geotiff(sr_display_path, sr_vis, sr_profile)

    lr_tiles = Path(args.tiles_root) / f"{args.zone_id}_lr"
    sr_tiles = Path(args.tiles_root) / f"{args.zone_id}_sr"
    generate_tiles_from_geotiff(str(lr_display_path), str(lr_tiles), zoom=args.zoom, scale=0.0)
    generate_tiles_from_geotiff(str(sr_display_path), str(sr_tiles), zoom=args.zoom, scale=0.0)

    zone_entry = _build_zone_entry(args, sr_display_path)
    _upsert_zone(Path(args.zones_path), zone_entry)

    meta = {
        "zone": zone_entry,
        "inputs": {"lr": str(lr_path), "sr": str(sr_path)},
        "outputs": {
            "lr_display": str(lr_display_path),
            "sr_display": str(sr_display_path),
            "lr_tiles": str(lr_tiles),
            "sr_tiles": str(sr_tiles),
            "zones_path": str(args.zones_path),
        },
        "display": {
            "vis_mode": args.vis_mode,
            "p_low": args.p_low,
            "p_high": args.p_high,
            "gamma": args.gamma,
            "match_strength": args.match_strength,
            "luma_strength": args.luma_strength,
            "detail_strength": args.detail_strength,
        },
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"Built zone products for {args.zone_id}")
    print(f" - LR display GeoTIFF: {lr_display_path}")
    print(f" - SR display GeoTIFF: {sr_display_path}")
    print(f" - LR tiles: {lr_tiles}")
    print(f" - SR tiles: {sr_tiles}")
    print(f" - Viewer zone entry updated in: {args.zones_path}")


if __name__ == "__main__":
    main()
