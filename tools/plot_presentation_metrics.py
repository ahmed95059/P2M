#!/usr/bin/env python3
"""Generate presentation-ready SVG charts from training/evaluation CSV logs.

This script uses only Python standard library to avoid external dependencies.
"""

import argparse
import csv
import os
from collections import defaultdict


COLORS = {
    "loss": "#d62828",
    "val_loss": "#d62828",
    "l1": "#003049",
    "sam": "#f77f00",
    "ergas": "#2a9d8f",
    "psnr": "#1d3557",
    "ssim": "#6a4c93",
    "bicubic": "#577590",
    "diffusion": "#43aa8b",
    "adapter": "#f94144",
}


def _read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_float_list(rows, key):
    out = []
    for row in rows:
        value = row.get(key, "")
        out.append(float(value))
    return out


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _fmt_tick(value):
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _line_chart(path, title, x, series, y_label, x_label="Epoch"):
    width = 1200
    height = 700
    ml = 92
    mr = 28
    mt = 70
    mb = 90
    pw = width - ml - mr
    ph = height - mt - mb

    all_values = []
    for _, y, _ in series:
        all_values.extend(y)
    y_min = min(all_values)
    y_max = max(all_values)
    if y_max == y_min:
        y_max = y_min + 1.0
    pad = (y_max - y_min) * 0.08
    y0 = y_min - pad
    y1 = y_max + pad

    x_min = min(x)
    x_max = max(x)
    if x_max == x_min:
        x_max = x_min + 1

    def sx(v):
        return ml + (v - x_min) / (x_max - x_min) * pw

    def sy(v):
        return mt + (y1 - v) / (y1 - y0) * ph

    parts = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>')
    parts.append(f'<text x="{width / 2:.1f}" y="40" font-size="28" text-anchor="middle" fill="#111">{title}</text>')

    # Horizontal grid + y ticks
    n_ticks = 6
    for i in range(n_ticks + 1):
        yy = mt + i * ph / n_ticks
        val = y1 - i * (y1 - y0) / n_ticks
        parts.append(f'<line x1="{ml}" y1="{yy:.2f}" x2="{width - mr}" y2="{yy:.2f}" stroke="#e6e6e6" stroke-width="1"/>')
        parts.append(
            f'<text x="{ml - 10}" y="{yy + 5:.2f}" font-size="15" text-anchor="end" fill="#444">{_fmt_tick(val)}</text>'
        )

    # Vertical ticks
    x_ticks = min(8, len(x))
    for i in range(x_ticks):
        xv = x_min + i * (x_max - x_min) / max(1, x_ticks - 1)
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.2f}" y1="{mt}" x2="{xx:.2f}" y2="{height - mb}" stroke="#f0f0f0" stroke-width="1"/>')
        parts.append(
            f'<text x="{xx:.2f}" y="{height - mb + 28}" font-size="15" text-anchor="middle" fill="#444">{int(round(xv))}</text>'
        )

    # Axes
    parts.append(f'<line x1="{ml}" y1="{height - mb}" x2="{width - mr}" y2="{height - mb}" stroke="#111" stroke-width="2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height - mb}" stroke="#111" stroke-width="2"/>')

    # Series
    for name, y, color in series:
        coords = [f"{sx(x[i]):.2f},{sy(y[i]):.2f}" for i in range(len(x))]
        parts.append(
            f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" />'
        )
        for i in range(len(x)):
            parts.append(f'<circle cx="{sx(x[i]):.2f}" cy="{sy(y[i]):.2f}" r="3.2" fill="{color}" />')

    # Labels
    parts.append(
        f'<text x="{ml + pw / 2:.2f}" y="{height - 24}" font-size="18" text-anchor="middle" fill="#111">{x_label}</text>'
    )
    parts.append(
        f'<text x="26" y="{mt + ph / 2:.2f}" font-size="18" text-anchor="middle" transform="rotate(-90 26,{mt + ph / 2:.2f})" fill="#111">{y_label}</text>'
    )

    # Legend
    lg_x = width - mr - 260
    lg_y = mt + 14
    parts.append(
        f'<rect x="{lg_x}" y="{lg_y - 26}" width="246" height="{len(series) * 30 + 18}" fill="#ffffff" stroke="#dddddd" />'
    )
    for i, (name, _, color) in enumerate(series):
        yy = lg_y + i * 30
        parts.append(f'<line x1="{lg_x + 14}" y1="{yy}" x2="{lg_x + 52}" y2="{yy}" stroke="{color}" stroke-width="4" />')
        parts.append(f'<text x="{lg_x + 62}" y="{yy + 6}" font-size="16" fill="#111">{name}</text>')

    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def _bar_chart(path, title, categories, series_names, values_map, y_label):
    width = 1200
    height = 700
    ml = 92
    mr = 28
    mt = 70
    mb = 110
    pw = width - ml - mr
    ph = height - mt - mb

    vals = []
    for method in series_names:
        vals.extend(values_map[method])
    y_min = min(vals)
    y_max = max(vals)
    if y_min > 0:
        y_min = 0.0
    if y_max == y_min:
        y_max = y_min + 1.0
    pad = (y_max - y_min) * 0.08
    y0 = y_min - pad
    y1 = y_max + pad

    def sy(v):
        return mt + (y1 - v) / (y1 - y0) * ph

    n_cat = len(categories)
    n_series = len(series_names)
    group_w = pw / max(1, n_cat)
    bar_w = min(38.0, group_w * 0.75 / max(1, n_series))
    gap_w = bar_w * 0.35

    parts = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>')
    parts.append(f'<text x="{width / 2:.1f}" y="40" font-size="28" text-anchor="middle" fill="#111">{title}</text>')

    n_ticks = 6
    for i in range(n_ticks + 1):
        yy = mt + i * ph / n_ticks
        val = y1 - i * (y1 - y0) / n_ticks
        parts.append(f'<line x1="{ml}" y1="{yy:.2f}" x2="{width - mr}" y2="{yy:.2f}" stroke="#e6e6e6" stroke-width="1"/>')
        parts.append(
            f'<text x="{ml - 10}" y="{yy + 5:.2f}" font-size="15" text-anchor="end" fill="#444">{_fmt_tick(val)}</text>'
        )

    parts.append(f'<line x1="{ml}" y1="{height - mb}" x2="{width - mr}" y2="{height - mb}" stroke="#111" stroke-width="2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height - mb}" stroke="#111" stroke-width="2"/>')

    value_labels = []
    for c_idx, category in enumerate(categories):
        gx = ml + c_idx * group_w + group_w * 0.5
        start = gx - (n_series * bar_w + (n_series - 1) * gap_w) / 2.0
        for s_idx, method in enumerate(series_names):
            value = values_map[method][c_idx]
            x = start + s_idx * (bar_w + gap_w)
            y = sy(max(value, y0))
            yb = sy(0.0) if y0 <= 0 <= y1 else sy(y0)
            h = max(1.0, abs(yb - y))
            top = min(y, yb)
            color = COLORS.get(method, "#444")
            parts.append(f'<rect x="{x:.2f}" y="{top:.2f}" width="{bar_w:.2f}" height="{h:.2f}" fill="{color}" />')
            label_y = max(mt + 14, top - 8)
            value_labels.append((x + bar_w / 2.0, label_y, f"{value:.2f}"))

        parts.append(
            f'<text x="{gx:.2f}" y="{height - mb + 34}" font-size="16" text-anchor="middle" fill="#111">{category}</text>'
        )

    parts.append(
        f'<text x="26" y="{mt + ph / 2:.2f}" font-size="18" text-anchor="middle" transform="rotate(-90 26,{mt + ph / 2:.2f})" fill="#111">{y_label}</text>'
    )

    lg_x = width - mr - 260
    lg_y = mt + 14
    parts.append(
        f'<rect x="{lg_x}" y="{lg_y - 26}" width="246" height="{len(series_names) * 30 + 18}" fill="#ffffff" stroke="#dddddd" />'
    )
    for i, method in enumerate(series_names):
        yy = lg_y + i * 30
        color = COLORS.get(method, "#444")
        parts.append(f'<rect x="{lg_x + 14}" y="{yy - 8}" width="24" height="16" fill="{color}" />')
        parts.append(f'<text x="{lg_x + 50}" y="{yy + 6}" font-size="16" fill="#111">{method}</text>')

    # Draw labels last so they are never hidden by bars.
    for x, y, text in value_labels:
        parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="12" font-weight="600" '
            f'text-anchor="middle" fill="#111" stroke="#fff" stroke-width="3" paint-order="stroke">{text}</text>'
        )

    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def _relative_series(values):
    if not values:
        return values
    base = values[0]
    if abs(base) < 1e-12:
        return [1.0 for _ in values]
    return [v / base for v in values]


def _write_preview_html(path, charts):
    rows = []
    for title, rel_path in charts:
        rows.append(
            (
                f'<section class="card"><h2>{title}</h2>'
                f'<object type="image/svg+xml" data="{rel_path}"></object>'
                f'<p><a href="{rel_path}" target="_blank">Open {rel_path}</a></p></section>'
            )
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OpenSR Presentation Charts</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      background: #f5f7fb;
      color: #111827;
    }}
    .wrap {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 18px;
    }}
    h1 {{
      margin: 0 0 14px;
      font-size: 26px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
      gap: 14px;
    }}
    .card {{
      background: #fff;
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      padding: 10px;
    }}
    .card h2 {{
      margin: 4px 0 8px;
      font-size: 16px;
    }}
    .card object {{
      width: 100%;
      height: 410px;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      background: #fff;
    }}
    .card p {{
      margin: 8px 2px 2px;
      font-size: 13px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>OpenSR Pro - Charts Preview</h1>
    <div class="grid">
      {"".join(rows)}
    </div>
  </div>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser(description="Generate SVG curves for presentation.")
    parser.add_argument("--train_csv", default="runs/adapter_crosssensor/train_log.csv")
    parser.add_argument("--val_csv", default="runs/adapter_crosssensor/val_log.csv")
    parser.add_argument("--eval_csv", default="runs/eval_opensr_test/results.csv")
    parser.add_argument("--out_dir", default="outputs/presentation")
    parser.add_argument(
        "--eval_methods",
        default="bicubic,diffusion,adapter",
        help="Comma-separated methods to plot from eval CSV (ex: bicubic,diffusion).",
    )
    args = parser.parse_args()

    _ensure_dir(args.out_dir)
    selected_methods = [m.strip() for m in args.eval_methods.split(",") if m.strip()]
    if not selected_methods:
        raise ValueError("At least one eval method is required in --eval_methods.")

    train_rows = _read_csv(args.train_csv)
    val_rows = _read_csv(args.val_csv)
    eval_rows = _read_csv(args.eval_csv)

    epochs_train = [int(r["epoch"]) for r in train_rows]
    epochs_val = [int(r["epoch"]) for r in val_rows]

    train_loss = _to_float_list(train_rows, "loss")
    train_l1 = _to_float_list(train_rows, "l1")
    train_sam = _to_float_list(train_rows, "sam")
    train_ergas = _to_float_list(train_rows, "ergas")

    val_loss = _to_float_list(val_rows, "val_loss")
    val_psnr = _to_float_list(val_rows, "psnr")
    val_ssim = _to_float_list(val_rows, "ssim")
    val_sam = _to_float_list(val_rows, "sam")
    val_ergas = _to_float_list(val_rows, "ergas")

    charts = []
    out_path = os.path.join(args.out_dir, "curve_train_loss.svg")
    _line_chart(
        out_path,
        "Convergence - Training Loss",
        epochs_train,
        [("loss", train_loss, COLORS["loss"])],
        y_label="Weighted loss",
    )
    charts.append(("Convergence - Training Loss", os.path.basename(out_path)))

    out_path = os.path.join(args.out_dir, "curve_train_components_relative.svg")
    _line_chart(
        out_path,
        "Convergence - Train Components (relative to epoch 1)",
        epochs_train,
        [
            ("l1 (rel.)", _relative_series(train_l1), COLORS["l1"]),
            ("sam (rel.)", _relative_series(train_sam), COLORS["sam"]),
            ("ergas (rel.)", _relative_series(train_ergas), COLORS["ergas"]),
        ],
        y_label="Relative value",
    )
    charts.append(("Convergence - Train Components", os.path.basename(out_path)))

    out_path = os.path.join(args.out_dir, "curve_val_loss.svg")
    _line_chart(
        out_path,
        "Convergence - Validation Loss",
        epochs_val,
        [("val_loss", val_loss, COLORS["val_loss"])],
        y_label="Weighted val loss",
    )
    charts.append(("Convergence - Validation Loss", os.path.basename(out_path)))

    out_path = os.path.join(args.out_dir, "curve_val_psnr.svg")
    _line_chart(
        out_path,
        "Validation Quality - PSNR (higher is better)",
        epochs_val,
        [("psnr", val_psnr, COLORS["psnr"])],
        y_label="PSNR (dB)",
    )
    charts.append(("Validation - PSNR", os.path.basename(out_path)))

    out_path = os.path.join(args.out_dir, "curve_val_ssim.svg")
    _line_chart(
        out_path,
        "Validation Quality - SSIM (higher is better)",
        epochs_val,
        [("ssim", val_ssim, COLORS["ssim"])],
        y_label="SSIM",
    )
    charts.append(("Validation - SSIM", os.path.basename(out_path)))

    out_path = os.path.join(args.out_dir, "curve_val_sam_ergas.svg")
    _line_chart(
        out_path,
        "Validation Quality - SAM & ERGAS (lower is better)",
        epochs_val,
        [
            ("sam", val_sam, COLORS["sam"]),
            ("ergas", val_ergas, COLORS["ergas"]),
        ],
        y_label="Error metric",
    )
    charts.append(("Validation - SAM/ERGAS", os.path.basename(out_path)))

    by_dataset = defaultdict(dict)
    for row in eval_rows:
        ds = row["dataset"]
        method = row["method"]
        by_dataset[ds][method] = row

    datasets = sorted(by_dataset.keys())
    methods = [m for m in selected_methods if any(m in by_dataset[d] for d in datasets)]
    if not methods:
        raise ValueError("None of the requested --eval_methods exist in eval CSV.")

    for metric, title, ylab in [
        ("psnr", "Evaluation by Dataset - PSNR (higher is better)", "PSNR (dB)"),
        ("ssim", "Evaluation by Dataset - SSIM (higher is better)", "SSIM"),
        ("sam", "Evaluation by Dataset - SAM (lower is better)", "SAM (deg)"),
        ("ergas", "Evaluation by Dataset - ERGAS (lower is better)", "ERGAS"),
    ]:
        values = {}
        for method in methods:
            values[method] = []
            for ds in datasets:
                row = by_dataset[ds].get(method)
                values[method].append(float(row[metric]) if row else 0.0)
        out_path = os.path.join(args.out_dir, f"bar_eval_{metric}.svg")
        _bar_chart(
            out_path,
            title,
            datasets,
            methods,
            values,
            ylab,
        )
        charts.append((f"Eval by dataset - {metric.upper()}", os.path.basename(out_path)))

    # Useful quick stats for speaker notes.
    best_val = min(val_rows, key=lambda r: float(r["val_loss"]))
    best_psnr = max(val_rows, key=lambda r: float(r["psnr"]))
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"eval_methods={','.join(methods)}\n")
        f.write(f"epochs_train={len(train_rows)}\n")
        f.write(f"best_val_epoch={best_val['epoch']}\n")
        f.write(f"best_val_loss={float(best_val['val_loss']):.6f}\n")
        f.write(f"best_psnr_epoch={best_psnr['epoch']}\n")
        f.write(f"best_val_psnr={float(best_psnr['psnr']):.6f}\n")
        for ds in datasets:
            f.write(f"\n[{ds}]\n")
            for method in methods:
                row = by_dataset[ds].get(method)
                if not row:
                    continue
                f.write(
                    f"{method}: psnr={float(row['psnr']):.4f}, ssim={float(row['ssim']):.4f}, "
                    f"sam={float(row['sam']):.4f}, ergas={float(row['ergas']):.4f}\n"
                )

    preview_path = os.path.join(args.out_dir, "preview.html")
    _write_preview_html(preview_path, charts)

    print(f"Saved charts in: {args.out_dir}")
    print(f"Saved summary in: {summary_path}")
    print(f"Saved preview in: {preview_path}")


if __name__ == "__main__":
    main()
