#!/usr/bin/env python3
"""Run the SR pipeline on a Sentinel-2 GeoTIFF, then export RGB visuals.

This wrapper is meant for quick testing on arbitrary Sentinel-2 10 m zones.
It can:
1. run super-resolution from the LR GeoTIFF, unless an SR GeoTIFF is provided
2. export LR/SR RGB PNGs with a named visual preset
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PRESETS = {
    "paris_premium": {
        "vis_mode": "app_premium",
        "p_low": 0.5,
        "p_high": 99.5,
        "gamma": 1.18,
        "match_strength": 0.99,
        "luma_strength": 0.99,
        "detail_strength": 0.78,
        "display_refiner_path": "runs/display_refiner_worldstrat/display_best.pt",
    },
    "paris_final_clean": {
        "vis_mode": "app_ready",
        "p_low": 0.5,
        "p_high": 99.5,
        "gamma": 1.18,
        "match_strength": 0.99,
        "luma_strength": 0.99,
        "detail_strength": 0.60,
        "display_refiner_path": "runs/display_refiner_worldstrat/display_best.pt",
    },
}


def _slugify(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in ("-", "_", "."):
            out.append("_")
    slug = "".join(out).strip("_")
    return slug or "zone"


def _run(cmd: list[str]) -> None:
    print("$", shlex.join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def _resolve_existing_path(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.exists():
        return path
    if not path.is_absolute():
        candidate = ROOT / path
        if candidate.exists():
            return candidate
    return None


def _known_data_geotiffs() -> list[Path]:
    data_dir = ROOT / "data"
    if not data_dir.exists():
        return []
    out = []
    for pattern in ("*.tif", "*.tiff"):
        out.extend(sorted(data_dir.glob(pattern)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Sentinel-2 -> SR -> RGB compare pipeline with a visual preset."
    )
    parser.add_argument("--input", required=True, help="Sentinel-2 10 m RGB+NIR GeoTIFF.")
    parser.add_argument("--sr", default=None, help="Optional existing SR GeoTIFF. If omitted, SR is generated.")
    parser.add_argument("--zone_id", default=None, help="Optional output slug. Defaults to the input filename.")
    parser.add_argument("--preset", default="paris_premium", choices=sorted(PRESETS))
    parser.add_argument("--infer_config", default="config/infer_geotiff_v2.yaml")
    parser.add_argument("--out_root", default="outputs/s2_rgb_tests")
    parser.add_argument("--tmp_root", default="cache")
    parser.add_argument("--scale_lr", type=float, default=10000.0)
    parser.add_argument("--scale_sr", type=float, default=10000.0)
    parser.add_argument("--crop", type=int, default=1024)
    parser.add_argument("--x", type=int, default=None, help="Optional crop center X on SR grid.")
    parser.add_argument("--y", type=int, default=None, help="Optional crop center Y on SR grid.")
    parser.add_argument("--resampling", default="bilinear", choices=["nearest", "bilinear", "cubic"])
    parser.add_argument("--vis_mode", default=None)
    parser.add_argument("--p_low", type=float, default=None)
    parser.add_argument("--p_high", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--match_strength", type=float, default=None)
    parser.add_argument("--luma_strength", type=float, default=None)
    parser.add_argument("--detail_strength", type=float, default=None)
    parser.add_argument("--display_refiner_path", default=None)
    parser.add_argument("--no_display_refiner", action="store_true")
    parser.add_argument("--display_device", default=None)
    parser.add_argument("--display_tile", type=int, default=512)
    parser.add_argument("--display_overlap", type=int, default=48)
    args = parser.parse_args()

    input_path = _resolve_existing_path(args.input)
    if input_path is None:
        known = _known_data_geotiffs()
        hint = ""
        if known:
            hint = "\nAvailable GeoTIFFs in data/:\n" + "\n".join(f" - {p.relative_to(ROOT)}" for p in known)
        raise FileNotFoundError(
            f"Input GeoTIFF not found: {args.input}\n"
            "Use a real Sentinel-2 GeoTIFF path, not the placeholder example."
            f"{hint}"
        )

    zone_id = args.zone_id or _slugify(input_path.stem)
    base_out = ROOT / args.out_root / zone_id
    base_out.mkdir(parents=True, exist_ok=True)

    sr_path = _resolve_existing_path(args.sr) if args.sr else base_out / f"{zone_id}_sr_x4.tif"
    compare_out = base_out / f"{args.preset}_compare"
    tmp_dir = ROOT / args.tmp_root / f"tiling_{zone_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    preset = dict(PRESETS[args.preset])
    overrides = {
        "vis_mode": args.vis_mode,
        "p_low": args.p_low,
        "p_high": args.p_high,
        "gamma": args.gamma,
        "match_strength": args.match_strength,
        "luma_strength": args.luma_strength,
        "detail_strength": args.detail_strength,
    }
    for key, value in overrides.items():
        if value is not None:
            preset[key] = value

    if args.no_display_refiner:
        preset["display_refiner_path"] = None
    elif args.display_refiner_path is not None:
        preset["display_refiner_path"] = args.display_refiner_path

    if args.sr is None:
        infer_cmd = [
            sys.executable,
            str(ROOT / "infer_geotiff.py"),
            "--config",
            args.infer_config,
            "--input",
            str(input_path),
            "--output",
            str(sr_path),
            "--tmp_dir",
            str(tmp_dir),
        ]
        _run(infer_cmd)
    elif sr_path is None:
        raise FileNotFoundError(f"Provided SR GeoTIFF not found: {args.sr}")

    compare_cmd = [
        sys.executable,
        str(ROOT / "tools" / "export_rgb_compare.py"),
        "--lr",
        str(input_path),
        "--sr",
        str(sr_path),
        "--out_dir",
        str(compare_out),
        "--scale_lr",
        str(args.scale_lr),
        "--scale_sr",
        str(args.scale_sr),
        "--crop",
        str(args.crop),
        "--resampling",
        args.resampling,
        "--vis_mode",
        str(preset["vis_mode"]),
        "--p_low",
        str(preset["p_low"]),
        "--p_high",
        str(preset["p_high"]),
        "--gamma",
        str(preset["gamma"]),
        "--match_strength",
        str(preset["match_strength"]),
        "--luma_strength",
        str(preset["luma_strength"]),
        "--detail_strength",
        str(preset["detail_strength"]),
        "--display_tile",
        str(args.display_tile),
        "--display_overlap",
        str(args.display_overlap),
    ]
    if args.x is not None:
        compare_cmd.extend(["--x", str(args.x)])
    if args.y is not None:
        compare_cmd.extend(["--y", str(args.y)])
    if preset.get("display_refiner_path"):
        compare_cmd.extend(["--display_refiner_path", str(ROOT / preset["display_refiner_path"])])
    if args.display_device:
        compare_cmd.extend(["--display_device", args.display_device])

    _run(compare_cmd)

    print("")
    print("Preset pipeline completed")
    print(f" - zone_id: {zone_id}")
    print(f" - preset: {args.preset}")
    print(f" - SR GeoTIFF: {sr_path}")
    print(f" - RGB compare folder: {compare_out}")
    print(f" - compare image: {compare_out / 'compare_lr_sr_rgb.png'}")


if __name__ == "__main__":
    main()
