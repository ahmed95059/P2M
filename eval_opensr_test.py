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

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from opensr_pro.metrics.sr_metrics import ergas, psnr, sam_deg, simple_ssim
from opensr_pro.models.adapter import AdapterNet
from opensr_pro.utils.seed import set_seed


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


def _to_tensor(arr):
    if isinstance(arr, torch.Tensor):
        t = arr.float()
    else:
        t = torch.from_numpy(np.asarray(arr)).float()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    elif t.ndim == 3:
        if t.shape[0] not in (1, 3, 4) and t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1)
    return t


def _extract_lr_hr(item):
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return item[0], item[1]
    if isinstance(item, dict):
        for lk in ["lr", "LR", "lq", "low_res", "input"]:
            if lk in item:
                lr = item[lk]
                break
        else:
            raise KeyError("LR key not found in item")
        for hk in ["hr", "HR", "gt", "target", "high_res"]:
            if hk in item:
                hr = item[hk]
                break
        else:
            raise KeyError("HR key not found in item")
        return lr, hr
    raise TypeError("Unsupported dataset item format")


def _select_key(keys, candidates):
    for key in candidates:
        if key in keys:
            return key
    return None


def _extract_lr_hr_arrays(ds):
    if not hasattr(ds, "keys"):
        return None, None
    keys = list(ds.keys())
    lr_key = _select_key(keys, ["L2A", "L1C", "LR", "lr", "lq", "low_res", "input"])
    hr_key = _select_key(keys, ["HRharm", "HR", "hr", "gt", "high_res", "target"])
    if lr_key is None or hr_key is None:
        return None, None
    return ds[lr_key], ds[hr_key]


def _normalize(t, mode: str, scale: float | None):
    if mode == "auto":
        mx = float(t.max())
        if mx > 1.5:
            return t / mx
        return t
    if scale and scale > 0:
        return t / scale
    return t


def _select_bands(t, band_order):
    if band_order is None:
        return t
    return t[band_order]


def _load_adapter(cfg, device):
    if not cfg.adapter.path:
        return None
    model = AdapterNet(in_ch=cfg.adapter.in_ch, mid=cfg.adapter.mid, out_ch=cfg.adapter.out_ch).to(device)
    ckpt = torch.load(cfg.adapter.path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def _resize_sr_to_hr(sr, hr):
    if sr.shape[-2:] == hr.shape[-2:]:
        return sr, False
    sr = F.interpolate(sr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
    return sr, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/eval_opensr_test.yaml")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    set_seed(cfg.eval.seed, deterministic=False)

    device = cfg.model.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    os.makedirs(cfg.eval.out_dir, exist_ok=True)
    out_csv = os.path.join(cfg.eval.out_dir, "results.csv")
    out_per = os.path.join(cfg.eval.out_dir, "per_image.csv")

    cfg_model = _load_opensr_cfg(cfg.model.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg_model, device=device)
    _load_pretrained(srdiff, cfg.model.ckpt_version or getattr(cfg_model, "ckpt_version", None))
    srdiff.eval()

    adapter = _load_adapter(cfg, device) if cfg.adapter.enable else None

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "method", "psnr", "ssim", "sam", "ergas"])

    with open(out_per, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "index", "method", "psnr", "ssim", "sam", "ergas"])

    warned = set()
    for d in cfg.datasets:
        name = d.name
        ds = opensr_test.load(name)
        limit = OmegaConf.select(d, "limit", default=None)
        if limit is None:
            limit = cfg.eval.limit

        band_order = OmegaConf.select(d, "band_order", default=None)
        band_order = list(band_order) if band_order is not None else None
        band_order_lr = OmegaConf.select(d, "band_order_lr", default=None)
        band_order_hr = OmegaConf.select(d, "band_order_hr", default=None)
        if band_order_lr is None:
            band_order_lr = band_order
        if band_order_hr is None:
            band_order_hr = band_order
        band_order_lr = list(band_order_lr) if band_order_lr is not None else None
        band_order_hr = list(band_order_hr) if band_order_hr is not None else None

        lr_scale = OmegaConf.select(d, "normalize_lr", default=None)
        if lr_scale is None:
            lr_scale = cfg.normalize.lr

        hr_scale = OmegaConf.select(d, "normalize_hr", default=None)
        if hr_scale is None:
            hr_scale = cfg.normalize.hr

        norm_mode = OmegaConf.select(d, "normalize_mode", default=None)
        if norm_mode is None:
            norm_mode = cfg.normalize.mode

        count = 0
        meters = {
            "bicubic": {"psnr": [], "ssim": [], "sam": [], "ergas": []},
            "diffusion": {"psnr": [], "ssim": [], "sam": [], "ergas": []},
            "adapter": {"psnr": [], "ssim": [], "sam": [], "ergas": []},
        }

        lr_arr, hr_arr = _extract_lr_hr_arrays(ds)
        if lr_arr is not None and hr_arr is not None:
            iterator = range(len(lr_arr))
            get_pair = lambda i: (lr_arr[i], hr_arr[i])
        else:
            iterator = range(len(ds))
            get_pair = lambda i: _extract_lr_hr(ds[i])

        for idx in tqdm(iterator, desc=f"{name}"):
            lr, hr = get_pair(idx)
            lr = _to_tensor(lr)
            hr = _to_tensor(hr)

            lr = _select_bands(lr, band_order_lr)
            hr = _select_bands(hr, band_order_hr)

            if lr.shape[0] != 4 or hr.shape[0] != 4:
                print(f"Skipping {name} index {idx} due to channel count {lr.shape[0]}/{hr.shape[0]}")
                continue

            lr = _normalize(lr, norm_mode, lr_scale)
            hr = _normalize(hr, norm_mode, hr_scale)
            lr = lr.clamp(0, 1).unsqueeze(0).to(device)
            hr = hr.clamp(0, 1).unsqueeze(0).to(device)

            if cfg.eval.scale is None:
                scale = int(hr.shape[-1] / lr.shape[-1])
            else:
                scale = cfg.eval.scale

            lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

            with torch.no_grad():
                sr_base = srdiff.forward(lr, sampling_steps=cfg.model.sampling_steps)
                sr_base = sr_base.clamp(0, 1)
                orig_shape = tuple(sr_base.shape[-2:])
                sr_base, resized = _resize_sr_to_hr(sr_base, hr)
                if resized and name not in warned:
                    print(
                        f"Warning: {name} scale mismatch. Resizing SR_base from "
                        f"{orig_shape} to {tuple(hr.shape[-2:])} for eval."
                    )
                    warned.add(name)

                if adapter is not None:
                    inp = torch.cat([sr_base, lr_up], dim=1)
                    residual = adapter(inp)
                    sr_adapt = (sr_base + residual).clamp(0, 1)
                else:
                    sr_adapt = None

            def _eval_and_log(tag, sr):
                p = psnr(sr[0], hr[0]).item()
                s = simple_ssim(sr[0], hr[0]).item()
                sa = sam_deg(sr[0], hr[0]).item()
                e = ergas(sr[0], hr[0], scale=scale).item()
                meters[tag]["psnr"].append(p)
                meters[tag]["ssim"].append(s)
                meters[tag]["sam"].append(sa)
                meters[tag]["ergas"].append(e)
                with open(out_per, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([name, idx, tag, p, s, sa, e])

            _eval_and_log("bicubic", lr_up)
            _eval_and_log("diffusion", sr_base)
            if sr_adapt is not None:
                _eval_and_log("adapter", sr_adapt)

            count += 1
            if limit and count >= limit:
                break

        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for method, vals in meters.items():
                if not vals["psnr"]:
                    continue
                writer.writerow(
                    [
                        name,
                        method,
                        float(np.mean(vals["psnr"])),
                        float(np.mean(vals["ssim"])),
                        float(np.mean(vals["sam"])),
                        float(np.mean(vals["ergas"])),
                    ]
                )


if __name__ == "__main__":
    main()
