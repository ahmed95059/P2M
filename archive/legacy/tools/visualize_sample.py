import argparse
import io
import os
import random

import numpy as np
import requests
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
import matplotlib.pyplot as plt

import opensr_model

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from opensr_pro.datasets.sen2naipv2_taco import SEN2NAIPv2Taco
from opensr_pro.models.adapter import AdapterNet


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


def _save_rgb(path, x):
    x = np.clip(x, 0, 1)
    plt.imsave(path, x)


def _save_gray(path, x):
    x = np.clip(x, 0, 1)
    plt.imsave(path, x, cmap="gray")


def _stretch(img, mode: str, p_low: float, p_high: float):
    if mode == "none":
        return np.clip(img, 0, 1)
    if img.ndim == 3 and img.shape[2] == 3:
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(3):
            ch = img[..., c]
            lo = np.percentile(ch, p_low)
            hi = np.percentile(ch, p_high)
            if hi <= lo + 1e-6:
                out[..., c] = np.clip(ch, 0, 1)
            else:
                out[..., c] = np.clip((ch - lo) / (hi - lo), 0, 1)
        return out
    lo = np.percentile(img, p_low)
    hi = np.percentile(img, p_high)
    if hi <= lo + 1e-6:
        return np.clip(img, 0, 1)
    return np.clip((img - lo) / (hi - lo), 0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--taco_id", default="tacofoundation:sen2naipv2-crosssensor")
    parser.add_argument("--index", type=int, default=0, help="-1 for random")
    parser.add_argument("--out_dir", default="outputs/visual")
    parser.add_argument("--hr_crop", type=int, default=512)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--normalize_lr", type=float, default=3000.0)
    parser.add_argument("--normalize_hr", type=float, default=10000.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--vis_stretch", choices=["none", "percentile"], default="percentile")
    parser.add_argument("--p_low", type=float, default=2.0)
    parser.add_argument("--p_high", type=float, default=98.0)
    parser.add_argument(
        "--only_lr",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save LR raw/up (and HR) without running diffusion/adapter.",
    )
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--opensr_cfg_url",
        default="https://raw.githubusercontent.com/ESAOpenSR/opensr-model/refs/heads/main/opensr_model/configs/config_10m.yaml",
    )
    parser.add_argument("--ckpt_version", default=None)
    parser.add_argument("--adapter_path", default="runs/adapter_crosssensor/adapter_best.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    ds = SEN2NAIPv2Taco(
        taco_id=args.taco_id,
        hr_crop=args.hr_crop,
        scale=args.scale,
        normalize_lr=args.normalize_lr,
        normalize_hr=args.normalize_hr,
        seed=args.seed,
        deterministic=True,
        random_flip=False,
        random_rotate=False,
        return_hr=True,
    )

    idx = args.index
    if idx < 0:
        idx = random.randint(0, len(ds) - 1)

    lr, hr = ds[idx]
    lr_raw = lr.clone()
    lr = lr.unsqueeze(0).to(device)
    hr = hr.unsqueeze(0).to(device)

    if args.only_lr:
        lr_raw_np = lr_raw.cpu().numpy()
        hr_np = hr.squeeze(0).cpu().numpy()
        lr_up_np = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).squeeze(0).cpu().numpy()

        def ndvi(img):
            red = img[0]
            nir = img[3]
            return (nir - red) / (nir + red + 1e-6)

        mode = args.vis_stretch
        mode = "none" if mode == "none" else "percentile"

        prefix = os.path.join(args.out_dir, f"sample_{idx}")
        _save_rgb(
            prefix + "_lr_raw_rgb.png",
            _stretch(lr_raw_np[:3].transpose(1, 2, 0), mode, args.p_low, args.p_high),
        )
        _save_rgb(
            prefix + "_lr_up_rgb.png",
            _stretch(lr_up_np[:3].transpose(1, 2, 0), mode, args.p_low, args.p_high),
        )
        _save_rgb(
            prefix + "_hr_rgb.png",
            _stretch(hr_np[:3].transpose(1, 2, 0), mode, args.p_low, args.p_high),
        )

        _save_gray(prefix + "_lr_raw_nir.png", _stretch(lr_raw_np[3], mode, args.p_low, args.p_high))
        _save_gray(prefix + "_lr_up_nir.png", _stretch(lr_up_np[3], mode, args.p_low, args.p_high))
        _save_gray(prefix + "_hr_nir.png", _stretch(hr_np[3], mode, args.p_low, args.p_high))

        _save_gray(prefix + "_lr_raw_ndvi.png", (ndvi(lr_raw_np) + 1.0) * 0.5)
        _save_gray(prefix + "_lr_up_ndvi.png", (ndvi(lr_up_np) + 1.0) * 0.5)
        _save_gray(prefix + "_hr_ndvi.png", (ndvi(hr_np) + 1.0) * 0.5)
        print(f"Saved LR/HR visuals to {args.out_dir} (sample {idx}, only_lr mode).")
        return

    cfg = _load_opensr_cfg(args.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg, device=device)
    _load_pretrained(srdiff, args.ckpt_version or getattr(cfg, "ckpt_version", None))
    srdiff.eval()

    adapter = None
    if args.adapter_path and os.path.exists(args.adapter_path):
        adapter = AdapterNet(in_ch=8, mid=96, out_ch=4).to(device)
        ckpt = torch.load(args.adapter_path, map_location=device)
        state = ckpt.get("model", ckpt)
        adapter.load_state_dict(state)
        adapter.eval()

    with torch.no_grad():
        sr_base = srdiff.forward(lr, sampling_steps=args.steps).clamp(0, 1)
        lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
        if adapter is not None:
            inp = torch.cat([sr_base, lr_up], dim=1)
            residual = adapter(inp)
            sr_adapt = (sr_base + residual).clamp(0, 1)
        else:
            sr_adapt = None

    lr_raw = lr_raw.cpu().numpy()
    lr_up = lr_up.squeeze(0).cpu().numpy()
    hr = hr.squeeze(0).cpu().numpy()
    sr_base = sr_base.squeeze(0).cpu().numpy()
    sr_adapt_np = sr_adapt.squeeze(0).cpu().numpy() if sr_adapt is not None else None

    # RGB order: R,G,B = 0,1,2
    lr_raw_rgb = lr_raw[:3].transpose(1, 2, 0)
    lr_rgb = lr_up[:3].transpose(1, 2, 0)
    hr_rgb = hr[:3].transpose(1, 2, 0)
    sr_rgb = sr_base[:3].transpose(1, 2, 0)
    if sr_adapt_np is not None:
        ad_rgb = sr_adapt_np[:3].transpose(1, 2, 0)

    # NIR + NDVI
    nir_lr_raw = lr_raw[3]
    nir_lr = lr_up[3]
    nir_hr = hr[3]
    nir_sr = sr_base[3]
    if sr_adapt_np is not None:
        nir_ad = sr_adapt_np[3]

    def ndvi(img):
        red = img[0]
        nir = img[3]
        return (nir - red) / (nir + red + 1e-6)

    ndvi_lr_raw = (ndvi(lr_raw) + 1.0) * 0.5
    ndvi_lr = (ndvi(lr_up) + 1.0) * 0.5
    ndvi_hr = (ndvi(hr) + 1.0) * 0.5
    ndvi_sr = (ndvi(sr_base) + 1.0) * 0.5
    if sr_adapt_np is not None:
        ndvi_ad = (ndvi(sr_adapt_np) + 1.0) * 0.5

    mode = args.vis_stretch
    mode = "none" if mode == "none" else "percentile"

    prefix = os.path.join(args.out_dir, f"sample_{idx}")
    _save_rgb(prefix + "_lr_raw_rgb.png", _stretch(lr_raw_rgb, mode, args.p_low, args.p_high))
    _save_rgb(prefix + "_lr_up_rgb.png", _stretch(lr_rgb, mode, args.p_low, args.p_high))
    _save_rgb(prefix + "_sr_base_rgb.png", _stretch(sr_rgb, mode, args.p_low, args.p_high))
    _save_rgb(prefix + "_hr_rgb.png", _stretch(hr_rgb, mode, args.p_low, args.p_high))
    if sr_adapt_np is not None:
        _save_rgb(prefix + "_adapter_rgb.png", _stretch(ad_rgb, mode, args.p_low, args.p_high))

    _save_gray(prefix + "_lr_raw_nir.png", _stretch(nir_lr_raw, mode, args.p_low, args.p_high))
    _save_gray(prefix + "_lr_up_nir.png", _stretch(nir_lr, mode, args.p_low, args.p_high))
    _save_gray(prefix + "_sr_base_nir.png", _stretch(nir_sr, mode, args.p_low, args.p_high))
    _save_gray(prefix + "_hr_nir.png", _stretch(nir_hr, mode, args.p_low, args.p_high))
    if sr_adapt_np is not None:
        _save_gray(prefix + "_adapter_nir.png", _stretch(nir_ad, mode, args.p_low, args.p_high))

    _save_gray(prefix + "_lr_raw_ndvi.png", ndvi_lr_raw)
    _save_gray(prefix + "_lr_up_ndvi.png", ndvi_lr)
    _save_gray(prefix + "_sr_base_ndvi.png", ndvi_sr)
    _save_gray(prefix + "_hr_ndvi.png", ndvi_hr)
    if sr_adapt_np is not None:
        _save_gray(prefix + "_adapter_ndvi.png", ndvi_ad)

    print(f"Saved visuals to {args.out_dir} (sample {idx}).")


if __name__ == "__main__":
    main()
