import argparse
import csv
import subprocess
import sys
from pathlib import Path


def _parse_indices(spec: str | None) -> list[int]:
    if not spec:
        return []
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _load_top_indices(per_image_csv: Path, top_k: int) -> list[dict]:
    rows = []
    with per_image_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("method") != "adapter":
                continue
            rows.append(
                {
                    "index": int(row["index"]),
                    "psnr": float(row["psnr"]),
                    "ssim": float(row["ssim"]),
                    "sam": float(row["sam"]),
                    "ergas": float(row["ergas"]),
                }
            )
    rows.sort(key=lambda r: (-r["psnr"], -r["ssim"], r["sam"], r["ergas"]))
    return rows[:top_k]


def main():
    parser = argparse.ArgumentParser(description="Render multiple WorldStrat LR/SR/HR RGB comparisons.")
    parser.add_argument("--manifest_path", default="data/worldstrat_manifest.csv")
    parser.add_argument("--per_image_csv", default="runs/eval_worldstrat/per_image.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--indices", default=None, help="Comma-separated sample indices to render.")
    parser.add_argument("--top_k", type=int, default=6, help="Used only when --indices is omitted.")
    parser.add_argument("--out_dir", default="outputs/worldstrat_multi")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--stretch_mode", default="shared", choices=["panel", "shared"])
    parser.add_argument("--p_low", type=float, default=2.0)
    parser.add_argument("--p_high", type=float, default=98.0)
    parser.add_argument("--gamma", type=float, default=1.20)
    parser.add_argument("--lr_rgb_order", default="0,1,2")
    parser.add_argument("--pred_rgb_order", default="0,1,2")
    parser.add_argument("--hr_rgb_order", default="0,1,2")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    requested = _parse_indices(args.indices)
    if requested:
        selected = [{"index": idx, "psnr": None, "ssim": None, "sam": None, "ergas": None} for idx in requested]
    else:
        selected = _load_top_indices(Path(args.per_image_csv), args.top_k)

    vis_script = Path(__file__).with_name("visualize_worldstrat_sample.py")
    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "psnr", "ssim", "sam", "ergas"])
        for item in selected:
            writer.writerow([item["index"], item["psnr"], item["ssim"], item["sam"], item["ergas"]])

    for item in selected:
        cmd = [
            sys.executable,
            str(vis_script),
            "--manifest_path",
            args.manifest_path,
            "--split",
            args.split,
            "--index",
            str(item["index"]),
            "--out_dir",
            str(out_dir),
            "--steps",
            str(args.steps),
            "--stretch_mode",
            args.stretch_mode,
            "--p_low",
            str(args.p_low),
            "--p_high",
            str(args.p_high),
            "--gamma",
            str(args.gamma),
            "--lr_rgb_order",
            args.lr_rgb_order,
            "--pred_rgb_order",
            args.pred_rgb_order,
            "--hr_rgb_order",
            args.hr_rgb_order,
        ]
        print(f"Rendering index {item['index']}...")
        subprocess.run(cmd, check=True)

    print(f"Rendered {len(selected)} sample(s) to {out_dir}")
    print(f"Summary file: {summary_path}")


if __name__ == "__main__":
    main()
