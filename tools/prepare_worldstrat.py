import argparse
import csv
import hashlib
import os
import zipfile
from collections import defaultdict


def _scene_split(scene_id: str, val_ratio: float, test_ratio: float, seed: int):
    token = f"{seed}:{scene_id}".encode("utf-8")
    value = int(hashlib.sha1(token).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < test_ratio:
        return "test"
    if value < test_ratio + val_ratio:
        return "val"
    return "train"


def _vsizip_path(archive_path: str, member_path: str):
    archive_path = archive_path.replace("\\", "/")
    return f"/vsizip/{archive_path}/{member_path}"


def _scan_zip(archive_path: str, hr_suffix: str):
    hr_map = {}
    lr_map = defaultdict(list)

    with zipfile.ZipFile(archive_path) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            if name.startswith("hr_dataset/") and name.endswith(hr_suffix):
                scene_id = os.path.basename(name)[: -len(hr_suffix)]
                hr_map[scene_id] = _vsizip_path(archive_path, name)
                continue
            if name.startswith("lr_dataset/") and name.endswith("-L2A_data.tiff"):
                base = os.path.basename(name).replace("-L2A_data.tiff", "")
                scene_id, frame_idx = base.rsplit("-", 1)
                lr_map[scene_id].append((int(frame_idx), _vsizip_path(archive_path, name)))

    return hr_map, lr_map


def _scan_dir(root_dir: str, hr_suffix: str):
    hr_map = {}
    lr_map = defaultdict(list)

    for current_root, _, files in os.walk(root_dir):
        for fname in files:
            full_path = os.path.join(current_root, fname)
            rel_path = os.path.relpath(full_path, root_dir)
            rel_norm = rel_path.replace("\\", "/")
            if rel_norm.startswith("hr_dataset/") and rel_norm.endswith(hr_suffix):
                scene_id = fname[: -len(hr_suffix)]
                hr_map[scene_id] = rel_path
                continue
            if rel_norm.startswith("lr_dataset/") and rel_norm.endswith("-L2A_data.tiff"):
                base = fname.replace("-L2A_data.tiff", "")
                scene_id, frame_idx = base.rsplit("-", 1)
                lr_map[scene_id].append((int(frame_idx), rel_path))

    return hr_map, lr_map


def main():
    parser = argparse.ArgumentParser(description="Build a WorldStrat manifest from a zip archive or extracted folder.")
    parser.add_argument("--archive_zip", default=None, help="Path to archive.zip")
    parser.add_argument("--root_dir", default=None, help="Path to extracted WorldStrat root")
    parser.add_argument("--out", default="data/worldstrat_manifest.csv")
    parser.add_argument(
        "--hr_suffix",
        default="_ps.tiff",
        help="HR product to index. Use _ps.tiff for x4 training targets, _rgbn.tiff for native lower-res HR.",
    )
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if bool(args.archive_zip) == bool(args.root_dir):
        raise ValueError("Provide exactly one of --archive_zip or --root_dir.")

    if args.archive_zip:
        hr_map, lr_map = _scan_zip(args.archive_zip, args.hr_suffix)
        source = "zip"
    else:
        hr_map, lr_map = _scan_dir(args.root_dir, args.hr_suffix)
        source = "dir"

    rows = []
    for scene_id, hr_path in sorted(hr_map.items()):
        frames = sorted(lr_map.get(scene_id, []))
        split = _scene_split(scene_id, args.val_ratio, args.test_ratio, args.seed)
        for frame_idx, lr_path in frames:
            rows.append(
                {
                    "scene_id": scene_id,
                    "frame_idx": frame_idx,
                    "split": split,
                    "lr_path": lr_path,
                    "hr_path": hr_path,
                    "hr_suffix": args.hr_suffix,
                    "source": source,
                }
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["scene_id", "frame_idx", "split", "lr_path", "hr_path", "hr_suffix", "source"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Wrote {len(rows)} pairs across {len(hr_map)} scenes to {args.out} "
        f"(HR suffix: {args.hr_suffix})"
    )


if __name__ == "__main__":
    main()
