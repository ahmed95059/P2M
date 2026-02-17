import argparse
import os

import numpy as np
from tqdm import tqdm

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from opensr_pro.datasets.sen2naipv2_taco import SEN2NAIPv2Taco


def _update_stats(stats, arr):
    arr = arr.astype(np.float64)
    if stats["min"] is None:
        stats["min"] = arr.min(axis=(1, 2))
        stats["max"] = arr.max(axis=(1, 2))
        stats["sum"] = arr.sum(axis=(1, 2))
        stats["sum2"] = (arr**2).sum(axis=(1, 2))
        stats["count"] = arr.shape[1] * arr.shape[2]
    else:
        stats["min"] = np.minimum(stats["min"], arr.min(axis=(1, 2)))
        stats["max"] = np.maximum(stats["max"], arr.max(axis=(1, 2)))
        stats["sum"] += arr.sum(axis=(1, 2))
        stats["sum2"] += (arr**2).sum(axis=(1, 2))
        stats["count"] += arr.shape[1] * arr.shape[2]


def _finalize(stats):
    mean = stats["sum"] / stats["count"]
    var = stats["sum2"] / stats["count"] - mean**2
    std = np.sqrt(np.maximum(var, 0))
    return {
        "min": stats["min"],
        "max": stats["max"],
        "mean": mean,
        "std": std,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--taco_id", default="tacofoundation:sen2naipv2-crosssensor")
    parser.add_argument("--hr_crop", type=int, default=512)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--max_items", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    ds = SEN2NAIPv2Taco(
        taco_id=args.taco_id,
        hr_crop=args.hr_crop,
        scale=args.scale,
        max_items=args.max_items,
        normalize_lr=1.0,
        normalize_hr=1.0,
        seed=args.seed,
        deterministic=True,
        random_flip=False,
        random_rotate=False,
        clamp=False,
    )

    lr_stats = {"min": None, "max": None, "sum": None, "sum2": None, "count": 0}
    hr_stats = {"min": None, "max": None, "sum": None, "sum2": None, "count": 0}

    for i in tqdm(range(len(ds)), desc="Sampling"):
        lr, hr = ds[i]
        lr = lr.numpy()
        hr = hr.numpy()
        _update_stats(lr_stats, lr)
        _update_stats(hr_stats, hr)

    lr_stats = _finalize(lr_stats)
    hr_stats = _finalize(hr_stats)

    np.set_printoptions(precision=3, suppress=True)
    print("LR stats per band (R,G,B,NIR):")
    print("min:", lr_stats["min"])
    print("max:", lr_stats["max"])
    print("mean:", lr_stats["mean"])
    print("std:", lr_stats["std"])
    print("HR stats per band (R,G,B,NIR):")
    print("min:", hr_stats["min"])
    print("max:", hr_stats["max"])
    print("mean:", hr_stats["mean"])
    print("std:", hr_stats["std"])


if __name__ == "__main__":
    main()
