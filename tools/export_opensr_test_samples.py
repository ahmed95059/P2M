import argparse
import io
import os

import numpy as np
import requests
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
import matplotlib.pyplot as plt

import opensr_model
import opensr_test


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
        lr = None
        hr = None
        for key in ["L2A", "L1C", "LR", "lr", "lq", "low_res", "input"]:
            if key in item:
                lr = item[key]
                break
        for key in ["HRharm", "HR", "hr", "gt", "target", "high_res"]:
            if key in item:
                hr = item[key]
                break
        if lr is None or hr is None:
            raise KeyError("Unable to find LR/HR keys in dataset item.")
        return lr, hr
    raise TypeError("Unsupported dataset item format.")


def _extract_lr_hr_arrays(ds):
    if not hasattr(ds, "keys"):
        return None, None
    keys = list(ds.keys())
    lr_key = next((k for k in ["L2A", "L1C", "LR", "lr", "lq", "low_res", "input"] if k in keys), None)
    hr_key = next((k for k in ["HRharm", "HR", "hr", "gt", "target", "high_res"] if k in keys), None)
    if lr_key is None or hr_key is None:
        return None, None
    return ds[lr_key], ds[hr_key]


def _normalize(t: torch.Tensor, mode: str, scale: float | None):
    if mode == "auto":
        mx = float(t.max())
        if mx > 1.5:
            return t / mx
        return t
    if scale and scale > 0:
        return t / scale
    return t


def _stretch_rgb(img: np.ndarray, p_low: float, p_high: float):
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


def _save_rgb(path: str, arr: np.ndarray):
    plt.imsave(path, np.clip(arr, 0, 1))


def _parse_indices(spec: str):
    out = {}
    if not spec.strip():
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            continue
        name, idx = part.split(":", 1)
        out[name.strip()] = int(idx.strip())
    return out


def _find_valid_item(ds, requested_idx: int):
    lr_arr, hr_arr = _extract_lr_hr_arrays(ds)

    def get_pair(i):
        if lr_arr is not None and hr_arr is not None:
            return lr_arr[i], hr_arr[i]
        return _extract_lr_hr(ds[i])

    n = len(lr_arr) if lr_arr is not None else len(ds)
    start = max(0, min(requested_idx, n - 1))
    for idx in range(start, n):
        lr, hr = get_pair(idx)
        lr_t = _to_tensor(lr)
        hr_t = _to_tensor(hr)
        if lr_t.ndim == 3 and hr_t.ndim == 3 and lr_t.shape[0] >= 4 and hr_t.shape[0] >= 4:
            return idx, lr_t, hr_t
    for idx in range(start - 1, -1, -1):
        lr, hr = get_pair(idx)
        lr_t = _to_tensor(lr)
        hr_t = _to_tensor(hr)
        if lr_t.ndim == 3 and hr_t.ndim == 3 and lr_t.shape[0] >= 4 and hr_t.shape[0] >= 4:
            return idx, lr_t, hr_t
    raise RuntimeError("No sample with at least 4 bands found in dataset.")


def main():
    parser = argparse.ArgumentParser(description="Export NAIP/SPOT/VENUS LR-HR-SR sample images.")
    parser.add_argument("--config", default="config/eval_opensr_test.yaml")
    parser.add_argument("--out_dir", default="outputs/opensr_test_samples")
    parser.add_argument(
        "--indices",
        default="naip:0,spot:0,venus:0",
        help="Requested raw indices per dataset, e.g. 'naip:0,spot:1,venus:2'",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--p_low", type=float, default=2.0)
    parser.add_argument("--p_high", type=float, default=98.0)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if args.device:
        cfg.model.device = args.device
    if args.steps is not None:
        cfg.model.sampling_steps = args.steps

    device = cfg.model.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    os.makedirs(args.out_dir, exist_ok=True)
    req_indices = _parse_indices(args.indices)

    cfg_model = _load_opensr_cfg(cfg.model.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg_model, device=device)
    _load_pretrained(srdiff, cfg.model.ckpt_version or getattr(cfg_model, "ckpt_version", None))
    srdiff.eval()

    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        mf.write("dataset,requested_idx,used_idx,lr_h,lr_w,hr_h,hr_w\n")
        for d in cfg.datasets:
            name = d.name
            ds = opensr_test.load(name)

            requested_idx = req_indices.get(name, 0)
            used_idx, lr, hr = _find_valid_item(ds, requested_idx)

            band_order = OmegaConf.select(d, "band_order", default=None)
            band_order = list(band_order) if band_order is not None else None
            if band_order is not None:
                lr = lr[band_order]
                hr = hr[band_order]
            elif lr.shape[0] > 4 and hr.shape[0] > 4:
                # Fallback if no explicit band order is provided in config.
                lr = lr[:4]
                hr = hr[:4]

            if lr.shape[0] != 4 or hr.shape[0] != 4:
                raise RuntimeError(
                    f"{name} index {used_idx}: expected 4 channels after band selection, "
                    f"got lr={lr.shape[0]}, hr={hr.shape[0]}"
                )

            lr_scale = OmegaConf.select(d, "normalize_lr", default=None)
            if lr_scale is None:
                lr_scale = cfg.normalize.lr
            hr_scale = OmegaConf.select(d, "normalize_hr", default=None)
            if hr_scale is None:
                hr_scale = cfg.normalize.hr
            norm_mode = OmegaConf.select(d, "normalize_mode", default=None)
            if norm_mode is None:
                norm_mode = cfg.normalize.mode

            lr = _normalize(lr, norm_mode, lr_scale).clamp(0, 1).unsqueeze(0).to(device)
            hr = _normalize(hr, norm_mode, hr_scale).clamp(0, 1).unsqueeze(0).to(device)
            lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

            with torch.no_grad():
                sr = srdiff.forward(lr, sampling_steps=cfg.model.sampling_steps).clamp(0, 1)
                if sr.shape[-2:] != hr.shape[-2:]:
                    sr = F.interpolate(sr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

            lr_np = lr.squeeze(0).cpu().numpy()
            lr_up_np = lr_up.squeeze(0).cpu().numpy()
            hr_np = hr.squeeze(0).cpu().numpy()
            sr_np = sr.squeeze(0).cpu().numpy()

            lr_rgb = _stretch_rgb(lr_np[:3].transpose(1, 2, 0), args.p_low, args.p_high)
            lr_up_rgb = _stretch_rgb(lr_up_np[:3].transpose(1, 2, 0), args.p_low, args.p_high)
            hr_rgb = _stretch_rgb(hr_np[:3].transpose(1, 2, 0), args.p_low, args.p_high)
            sr_rgb = _stretch_rgb(sr_np[:3].transpose(1, 2, 0), args.p_low, args.p_high)

            prefix = os.path.join(args.out_dir, f"{name}_idx{used_idx}")
            _save_rgb(prefix + "_lr_raw_rgb.png", lr_rgb)
            _save_rgb(prefix + "_lr_up_rgb.png", lr_up_rgb)
            _save_rgb(prefix + "_hr_rgb.png", hr_rgb)
            _save_rgb(prefix + "_sr_rgb.png", sr_rgb)

            h_lr, w_lr = lr_np.shape[1], lr_np.shape[2]
            h_hr, w_hr = hr_np.shape[1], hr_np.shape[2]
            mf.write(f"{name},{requested_idx},{used_idx},{h_lr},{w_lr},{h_hr},{w_hr}\n")
            print(f"Saved {name} sample index {used_idx} -> {prefix}_*.png")

    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
