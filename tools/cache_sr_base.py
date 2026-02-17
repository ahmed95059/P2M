import argparse
import io
import os

import numpy as np
import requests
import torch
from torch import amp
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm

import opensr_model

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from opensr_pro.datasets.sen2naipv2_taco import SEN2NAIPv2Taco
from opensr_pro.utils.io import ensure_dir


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="cache/sen2naipv2_crosssensor_srbase_steps20")
    parser.add_argument("--taco_id", default="tacofoundation:sen2naipv2-crosssensor")
    parser.add_argument("--hr_crop", type=int, default=512)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--normalize_lr", type=float, default=3000.0)
    parser.add_argument("--normalize_hr", type=float, default=255.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--opensr_cfg_url",
        default="https://raw.githubusercontent.com/ESAOpenSR/opensr-model/refs/heads/main/opensr_model/configs/config_10m.yaml",
    )
    parser.add_argument("--ckpt_version", default=None)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    cfg = _load_opensr_cfg(args.opensr_cfg_url)
    model = opensr_model.SRLatentDiffusion(cfg, device=device)
    _load_pretrained(model, args.ckpt_version or getattr(cfg, "ckpt_version", None))
    model.eval()

    ds = SEN2NAIPv2Taco(
        taco_id=args.taco_id,
        hr_crop=args.hr_crop,
        scale=args.scale,
        normalize_lr=args.normalize_lr,
        normalize_hr=args.normalize_hr,
        max_items=args.max_items,
        seed=args.seed,
        deterministic=True,
        random_flip=False,
        random_rotate=False,
        return_hr=False,
    )

    n = len(ds)
    mmap_path = os.path.join(out_dir, "sr_base.f16.mmap" if args.dtype == "float16" else "sr_base.f32.mmap")
    dtype = np.float16 if args.dtype == "float16" else np.float32
    sr_base = np.memmap(mmap_path, mode="w+", dtype=dtype, shape=(n, 4, args.hr_crop, args.hr_crop))

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    )

    use_amp = args.amp and device == "cuda"
    amp_device = "cuda" if device == "cuda" else "cpu"
    print(
        f"Device: {device} | steps: {args.steps} | batch_size: {args.batch_size} "
        f"| amp: {use_amp} | tf32: {args.tf32}"
    )

    index = 0
    for batch in tqdm(loader, desc="Caching SR_base"):
        lr = batch if torch.is_tensor(batch) else batch[0]
        lr = lr.to(device, non_blocking=True)
        with torch.inference_mode(), amp.autocast(device_type=amp_device, enabled=use_amp):
            sr = model.forward(lr, sampling_steps=args.steps)
        sr = sr.clamp(0, 1).cpu().numpy().astype(dtype)
        bs = sr.shape[0]
        sr_base[index : index + bs] = sr
        index += bs
        if index % (args.batch_size * 20) == 0:
            sr_base.flush()

    sr_base.flush()
    meta_path = os.path.join(out_dir, "meta.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"N={n}\n")
        f.write(f"shape=(N,4,{args.hr_crop},{args.hr_crop})\n")
        f.write(f"dtype={args.dtype}\n")
        f.write(f"steps={args.steps}\n")
        f.write(f"scale={args.scale}\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"taco_id={args.taco_id}\n")


if __name__ == "__main__":
    main()
