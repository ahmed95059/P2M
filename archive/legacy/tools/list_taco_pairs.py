import argparse
import csv
from pathlib import Path

import tacoreader


def _parse_indices(text: str):
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a = int(a)
            b = int(b)
            step = 1 if b >= a else -1
            out.extend(range(a, b + step, step))
        else:
            out.append(int(part))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="List LR/HR pair paths from a TACO dataset (SEN2NAIPv2 crosssensor)."
    )
    parser.add_argument(
        "--taco_id",
        default="tacofoundation:sen2naipv2-crosssensor",
        help="TACO dataset id or local .taco file path",
    )
    parser.add_argument(
        "--indices",
        default="0-9",
        help="Indices to inspect. Example: '0-9,100,250'",
    )
    parser.add_argument(
        "--out_csv",
        default="outputs/presentation_no_adapter/taco_pair_examples.csv",
        help="CSV output path",
    )
    args = parser.parse_args()

    ds = tacoreader.load(args.taco_id)
    n = len(ds)
    indices = _parse_indices(args.indices)

    rows = []
    for idx in indices:
        if idx < 0 or idx >= n:
            rows.append(
                {
                    "index": idx,
                    "lr_path": "",
                    "hr_path": "",
                    "status": f"out_of_range(len={n})",
                }
            )
            continue
        item = ds.read(idx)
        lr_path = str(item.read(0))
        hr_path = str(item.read(1))
        rows.append(
            {
                "index": idx,
                "lr_path": lr_path,
                "hr_path": hr_path,
                "status": "ok",
            }
        )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "lr_path", "hr_path", "status"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset length: {n}")
    print(f"Wrote: {out_path}")
    for row in rows[:10]:
        print(f"[{row['index']}] {row['status']}")
        if row["status"] == "ok":
            print(f"  LR: {row['lr_path']}")
            print(f"  HR: {row['hr_path']}")


if __name__ == "__main__":
    main()
