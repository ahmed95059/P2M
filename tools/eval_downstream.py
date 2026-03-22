"""Downstream evaluation: NDVI correlation, edge preservation, spectral consistency.

Usage:
    python tools/eval_downstream.py --config config/eval_opensr_test.yaml --out runs/eval_downstream
"""

import argparse
import csv
import io
import os

import numpy as np
import requests
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm

import opensr_model
import opensr_test

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from opensr_pro.metrics.sr_metrics import (
    band_correlation_matrix,
    spectral_distortion_index,
    psd_ratio,
)
from opensr_pro.models.adapter import AdapterNet
from opensr_pro.models.adapter_v2 import AdapterNetV2
from opensr_pro.models.lora import inject_lora, load_lora_state
from opensr_pro.utils.seed import set_seed


def _load_opensr_cfg(url):
    text = requests.get(url, timeout=30).text
    return OmegaConf.load(io.StringIO(text))


def _load_pretrained(model, ckpt_version):
    if ckpt_version:
        return model.load_pretrained(ckpt_version)
    try:
        return model.load_pretrained()
    except TypeError:
        return model.load_pretrained(ckpt_version)


def _load_module_state(module, state_dict):
    incompatible = module.load_state_dict(state_dict, strict=False)
    missing = len(getattr(incompatible, "missing_keys", []))
    unexpected = len(getattr(incompatible, "unexpected_keys", []))
    return missing, unexpected


def _load_finetuned_unet(cfg, srdiff, device):
    path = OmegaConf.select(cfg, "model.finetune_path", default=None)
    lora_path = OmegaConf.select(cfg, "model.lora_path", default=None)
    if path:
        ckpt = torch.load(path, map_location=device)
        state = ckpt.get("model", ckpt.get("unet", ckpt))
        full_ldm_prefixes = ("model.", "first_stage_model.", "cond_stage_model.", "model_ema.")
        target = srdiff.model if any(key.startswith(full_ldm_prefixes) for key in state.keys()) else srdiff.model.model
        missing, unexpected = _load_module_state(target, state)
        target_name = "ldm" if target is srdiff.model else "unet"
        print(f"Loaded finetuned weights from {path} into {target_name} (missing={missing}, unexpected={unexpected})")
    if lora_path:
        lora_rank = int(OmegaConf.select(cfg, "model.lora_rank", default=16))
        lora_alpha = float(OmegaConf.select(cfg, "model.lora_alpha", default=1.0))
        inject_lora(srdiff.model.model, rank=lora_rank, alpha=lora_alpha)
        srdiff.model = srdiff.model.to(device)
        lora_state = torch.load(lora_path, map_location=device)
        load_lora_state(srdiff.model.model, lora_state)


def _load_adapter(cfg, device):
    if not OmegaConf.select(cfg, "adapter.enable", default=False):
        return None
    adapter_type = OmegaConf.select(cfg, "adapter.type", default="adapter")
    if adapter_type == "adapter_v2":
        model = AdapterNetV2(
            in_ch=cfg.adapter.in_ch, mid=cfg.adapter.mid, out_ch=cfg.adapter.out_ch,
            num_blocks=int(OmegaConf.select(cfg, "adapter.num_blocks", default=6)),
            se_reduction=int(OmegaConf.select(cfg, "adapter.se_reduction", default=8)),
            spectral_mid=int(OmegaConf.select(cfg, "adapter.spectral_mid", default=32)),
        ).to(device)
    else:
        model = AdapterNet(in_ch=cfg.adapter.in_ch, mid=cfg.adapter.mid, out_ch=cfg.adapter.out_ch).to(device)
    ckpt = torch.load(cfg.adapter.path, map_location=device)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    return model


def _to_tensor(arr):
    if isinstance(arr, torch.Tensor):
        t = arr.float()
    else:
        t = torch.from_numpy(np.asarray(arr)).float()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    elif t.ndim == 3 and t.shape[0] not in (1, 3, 4) and t.shape[-1] in (1, 3, 4):
        t = t.permute(2, 0, 1)
    return t


def _extract_lr_hr_arrays(ds):
    if not hasattr(ds, "keys"):
        return None, None
    keys = list(ds.keys())
    lr_key = next((k for k in ["L2A", "L1C", "LR", "lr"] if k in keys), None)
    hr_key = next((k for k in ["HRharm", "HR", "hr", "gt"] if k in keys), None)
    if lr_key is None or hr_key is None:
        return None, None
    return ds[lr_key], ds[hr_key]


def _normalize(t, scale):
    mx = float(t.max())
    if scale and scale > 0:
        if mx <= 1.5 and scale > 1.5:
            return t
        return t / scale
    return t / mx if mx > 1.5 else t


def _ndvi(img):
    """Compute NDVI from (4,H,W) tensor where band 0=R, band 3=NIR."""
    red = img[0]
    nir = img[3]
    return (nir - red) / (nir + red + 1e-8)


def _sobel_edges(img):
    """Compute edge magnitude per band, return mean across bands."""
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    edges = []
    for c in range(img.shape[0]):
        gx = F.conv2d(img[c:c + 1].unsqueeze(0), kx, padding=1)
        gy = F.conv2d(img[c:c + 1].unsqueeze(0), ky, padding=1)
        edges.append(torch.sqrt(gx ** 2 + gy ** 2).squeeze())
    return torch.stack(edges).mean(dim=0)


def _edge_iou(sr_edges, hr_edges, threshold_ratio=0.5):
    """IoU of binary edge maps (thresholded at median * threshold_ratio of HR)."""
    thr = hr_edges.median() * (1.0 + threshold_ratio)
    sr_bin = sr_edges > thr
    hr_bin = hr_edges > thr
    intersection = (sr_bin & hr_bin).float().sum()
    union = (sr_bin | hr_bin).float().sum()
    return intersection / union.clamp_min(1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/eval_opensr_test.yaml")
    parser.add_argument("--out", default="runs/eval_downstream")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    set_seed(cfg.eval.seed, deterministic=False)

    device = cfg.model.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    os.makedirs(args.out, exist_ok=True)

    cfg_model = _load_opensr_cfg(cfg.model.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg_model, device=device)
    _load_pretrained(srdiff, cfg.model.ckpt_version or getattr(cfg_model, "ckpt_version", None))
    _load_finetuned_unet(cfg, srdiff, device)
    srdiff.eval()

    adapter = _load_adapter(cfg, device)
    residual_scale = float(OmegaConf.select(cfg, "adapter.residual_scale", default=1.0))

    out_csv = os.path.join(args.out, "downstream_results.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset", "index", "method",
            "ndvi_r2", "ndvi_rmse",
            "edge_iou",
            "spectral_distortion", "psd_ratio",
            "band_corr_rmse",
        ])

    limit = args.limit or OmegaConf.select(cfg, "eval.limit", default=None)

    for d in cfg.datasets:
        name = d.name
        ds = opensr_test.load(name)

        band_order = list(OmegaConf.select(d, "band_order", default=[0, 1, 2, 3]))
        lr_scale = OmegaConf.select(d, "normalize_lr", default=None) or cfg.normalize.lr
        hr_scale = OmegaConf.select(d, "normalize_hr", default=None) or cfg.normalize.hr

        lr_arr, hr_arr = _extract_lr_hr_arrays(ds)
        if lr_arr is not None:
            get_pair = lambda i: (lr_arr[i], hr_arr[i])
            total = len(lr_arr)
        else:
            get_pair = lambda i: (ds[i][0], ds[i][1]) if isinstance(ds[i], (tuple, list)) else (ds[i]["lr"], ds[i]["hr"])
            total = len(ds)

        count = 0
        for idx in tqdm(range(total), desc=f"{name} downstream"):
            lr_raw, hr_raw = get_pair(idx)
            lr = _to_tensor(lr_raw)[band_order]
            hr = _to_tensor(hr_raw)[band_order]

            lr = _normalize(lr, lr_scale).clamp(0, 1).unsqueeze(0).to(device)
            hr = _normalize(hr, hr_scale).clamp(0, 1).unsqueeze(0).to(device)

            if lr.shape[1] != 4 or hr.shape[1] != 4:
                continue

            lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

            with torch.no_grad():
                sr_base = srdiff.forward(lr, sampling_steps=cfg.model.sampling_steps).clamp(0, 1)
                sr_base = F.interpolate(sr_base, size=hr.shape[-2:], mode="bicubic", align_corners=False) \
                    if sr_base.shape[-2:] != hr.shape[-2:] else sr_base

                if adapter is not None:
                    inp = torch.cat([sr_base, lr_up], dim=1)
                    residual = adapter(inp)
                    sr_adapt = (sr_base + residual_scale * residual).clamp(0, 1)
                else:
                    sr_adapt = None

            def _eval_downstream(tag, sr_img):
                sr_s = sr_img[0]  # (4, H, W)
                hr_s = hr[0]

                # NDVI
                ndvi_sr = _ndvi(sr_s)
                ndvi_hr = _ndvi(hr_s)
                ss_res = ((ndvi_sr - ndvi_hr) ** 2).mean()
                ss_tot = ((ndvi_hr - ndvi_hr.mean()) ** 2).mean().clamp_min(1e-12)
                ndvi_r2 = max(0.0, 1.0 - (ss_res / ss_tot).item())
                ndvi_rmse = ss_res.sqrt().item()

                # Edges
                sr_edges = _sobel_edges(sr_s)
                hr_edges = _sobel_edges(hr_s)
                eiou = _edge_iou(sr_edges, hr_edges).item()

                # Spectral
                sdi = spectral_distortion_index(sr_s, hr_s).item()
                psd_r = psd_ratio(sr_s, hr_s).item()

                # Band correlation
                corr_sr = band_correlation_matrix(sr_s)
                corr_hr = band_correlation_matrix(hr_s)
                bcorr_rmse = ((corr_sr - corr_hr) ** 2).mean().sqrt().item()

                with open(out_csv, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([name, idx, tag, ndvi_r2, ndvi_rmse, eiou, sdi, psd_r, bcorr_rmse])

            _eval_downstream("bicubic", lr_up)
            _eval_downstream("diffusion", sr_base)
            if sr_adapt is not None:
                _eval_downstream("adapter", sr_adapt)

            count += 1
            if limit and count >= limit:
                break

    # Summary
    print(f"\nDownstream results written to {out_csv}")
    try:
        import pandas as pd
        df = pd.read_csv(out_csv)
        summary = df.groupby(["dataset", "method"]).mean(numeric_only=True)
        print("\n=== Summary ===")
        print(summary.to_string())
        summary.to_csv(os.path.join(args.out, "downstream_summary.csv"))
    except ImportError:
        print("Install pandas for summary table: pip install pandas")


if __name__ == "__main__":
    main()
