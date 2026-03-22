import argparse
import csv
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import opensr_model

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from opensr_pro.datasets.worldstrat import WorldStratManifest
from opensr_pro.models.adapter import AdapterNet
from opensr_pro.models.adapter_v2 import AdapterNetV2
from opensr_pro.models.lora import inject_lora, load_lora_state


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


def _load_adapter(args, device):
    if not args.adapter_path:
        return None
    if args.adapter_type == "adapter_v2":
        model = AdapterNetV2(
            in_ch=args.adapter_in_ch,
            mid=args.adapter_mid,
            out_ch=args.adapter_out_ch,
            num_blocks=args.adapter_num_blocks,
            se_reduction=args.adapter_se_reduction,
            spectral_mid=args.adapter_spectral_mid,
        ).to(device)
    else:
        model = AdapterNet(in_ch=args.adapter_in_ch, mid=args.adapter_mid, out_ch=args.adapter_out_ch).to(device)
    ckpt = torch.load(args.adapter_path, map_location=device)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    return model


def _load_srdiff(args, device):
    cfg = _load_opensr_cfg(args.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg, device=device)
    _load_pretrained(srdiff, args.ckpt_version or getattr(cfg, "ckpt_version", None))
    if args.lora_path:
        inject_lora(srdiff.model.model, rank=args.lora_rank, alpha=args.lora_alpha)
        srdiff.model = srdiff.model.to(device)
        state = torch.load(args.lora_path, map_location=device)
        load_lora_state(srdiff.model.model, state)
        print(f"Loaded LoRA weights from {args.lora_path}")
    srdiff.eval()
    return srdiff


def _parse_order(spec: str):
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _save_rgb(path: str, img: np.ndarray):
    img = np.clip(img, 0.0, 1.0)
    plt.imsave(path, img)


def _panel_stretch(img: np.ndarray, p_low: float, p_high: float, gamma: float):
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        ch = img[..., c]
        lo = np.percentile(ch, p_low)
        hi = np.percentile(ch, p_high)
        if hi <= lo + 1e-6:
            chn = np.clip(ch, 0.0, 1.0)
        else:
            chn = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
        if gamma and gamma > 0 and abs(gamma - 1.0) > 1e-6:
            chn = np.clip(chn, 0.0, 1.0) ** (1.0 / gamma)
        out[..., c] = chn
    return out


def _shared_stats(images: list[np.ndarray], p_low: float, p_high: float):
    lows = []
    highs = []
    for c in range(3):
        vals = np.concatenate([img[..., c].reshape(-1) for img in images], axis=0)
        lows.append(np.percentile(vals, p_low))
        highs.append(np.percentile(vals, p_high))
    return np.asarray(lows, dtype=np.float32), np.asarray(highs, dtype=np.float32)


def _shared_stretch(img: np.ndarray, lows: np.ndarray, highs: np.ndarray, gamma: float):
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        lo = float(lows[c])
        hi = float(highs[c])
        ch = img[..., c]
        if hi <= lo + 1e-6:
            chn = np.clip(ch, 0.0, 1.0)
        else:
            chn = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
        if gamma and gamma > 0 and abs(gamma - 1.0) > 1e-6:
            chn = np.clip(chn, 0.0, 1.0) ** (1.0 / gamma)
        out[..., c] = chn
    return out


def _make_strip(images: list[np.ndarray], titles: list[str]):
    bar = np.ones((images[0].shape[0], 6, 3), dtype=np.float32)
    strip = []
    for i, img in enumerate(images):
        strip.append(img)
        if i < len(images) - 1:
            strip.append(bar)
    return np.concatenate(strip, axis=1)


def main():
    parser = argparse.ArgumentParser(description="Visualize WorldStrat LR/HR/SR sample with pleasant RGB stretch.")
    parser.add_argument("--manifest_path", default="data/worldstrat_manifest.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out_dir", default="outputs/worldstrat_visual")
    parser.add_argument("--hr_crop", type=int, default=256)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--normalize_lr", type=float, default=1.0)
    parser.add_argument("--normalize_hr", type=float, default=10000.0)
    parser.add_argument("--lr_band_order", default="3,2,1,7")
    parser.add_argument("--hr_band_order", default="0,1,2,3")
    parser.add_argument("--lr_rgb_order", default="0,1,2")
    parser.add_argument("--pred_rgb_order", default="0,1,2")
    parser.add_argument("--hr_rgb_order", default="0,1,2")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--opensr_cfg_url",
        default="https://raw.githubusercontent.com/ESAOpenSR/opensr-model/refs/heads/main/opensr_model/configs/config_10m.yaml",
    )
    parser.add_argument("--ckpt_version", default=None)
    parser.add_argument("--lora_path", default="runs/diffusion_lora_worldstrat/lora_best.pt")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=1.0)
    parser.add_argument("--adapter_path", default="runs/adapter_v2_worldstrat_best_stage1/adapter_best.pt")
    parser.add_argument("--adapter_type", default="adapter_v2", choices=["adapter", "adapter_v2"])
    parser.add_argument("--adapter_in_ch", type=int, default=8)
    parser.add_argument("--adapter_mid", type=int, default=128)
    parser.add_argument("--adapter_out_ch", type=int, default=4)
    parser.add_argument("--adapter_num_blocks", type=int, default=6)
    parser.add_argument("--adapter_se_reduction", type=int, default=8)
    parser.add_argument("--adapter_spectral_mid", type=int, default=32)
    parser.add_argument("--residual_scale", type=float, default=0.1)
    parser.add_argument("--stretch_mode", default="panel", choices=["panel", "shared"])
    parser.add_argument("--p_low", type=float, default=2.0)
    parser.add_argument("--p_high", type=float, default=98.0)
    parser.add_argument("--gamma", type=float, default=1.15)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    ds = WorldStratManifest(
        manifest_path=args.manifest_path,
        split=args.split,
        hr_crop=args.hr_crop,
        scale=args.scale,
        normalize_lr=args.normalize_lr,
        normalize_hr=args.normalize_hr,
        deterministic=True,
        random_flip=False,
        random_rotate=False,
        return_hr=True,
        lr_band_order=_parse_order(args.lr_band_order),
        hr_band_order=_parse_order(args.hr_band_order),
    )

    idx = max(0, min(args.index, len(ds) - 1))
    rec = ds.records[idx]
    lr, hr = ds[idx]
    lr = lr.unsqueeze(0).to(device)
    hr = hr.unsqueeze(0).to(device)
    lr_rgb_order = _parse_order(args.lr_rgb_order)
    pred_rgb_order = _parse_order(args.pred_rgb_order)
    hr_rgb_order = _parse_order(args.hr_rgb_order)

    srdiff = _load_srdiff(args, device)
    adapter = _load_adapter(args, device)

    with torch.no_grad():
        sr_base = srdiff.forward(lr, sampling_steps=args.steps).clamp(0, 1)
        lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
        if adapter is not None:
            residual = adapter(torch.cat([sr_base, lr_up], dim=1))
            sr_final = (sr_base + args.residual_scale * residual).clamp(0, 1)
        else:
            sr_final = sr_base

    lr_np = lr_up.squeeze(0).cpu().numpy()
    sr_base_np = sr_base.squeeze(0).cpu().numpy()
    sr_final_np = sr_final.squeeze(0).cpu().numpy()
    hr_np = hr.squeeze(0).cpu().numpy()

    lr_up_rgb = lr_np[lr_rgb_order].transpose(1, 2, 0)
    sr_base_rgb = sr_base_np[pred_rgb_order].transpose(1, 2, 0)
    sr_final_rgb = sr_final_np[pred_rgb_order].transpose(1, 2, 0)
    hr_rgb = hr_np[hr_rgb_order].transpose(1, 2, 0)

    images = [lr_up_rgb, sr_base_rgb, sr_final_rgb, hr_rgb]
    labels = ["LR upsampled", "Diffusion", "Final output", "HR reference"]

    if args.stretch_mode == "shared":
        lows, highs = _shared_stats(images, args.p_low, args.p_high)
        vis = [_shared_stretch(img, lows, highs, args.gamma) for img in images]
    else:
        vis = [_panel_stretch(img, args.p_low, args.p_high, args.gamma) for img in images]

    safe_scene = rec.get("scene_id", f"sample_{idx}").replace("/", "_").replace("\\", "_")
    prefix = os.path.join(args.out_dir, f"{safe_scene}_frame{rec.get('frame_idx', 'na')}_idx{idx}")

    for label, img in zip(labels, vis):
        name = label.lower().replace(" ", "_")
        _save_rgb(prefix + f"_{name}.png", img)

    strip = _make_strip(vis, labels)
    _save_rgb(prefix + "_compare_rgb.png", strip)

    meta_path = prefix + "_meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"index={idx}\n")
        for key in ["scene_id", "frame_idx", "split", "lr_path", "hr_path"]:
            f.write(f"{key}={rec.get(key, '')}\n")
        f.write(f"lr_rgb_order={args.lr_rgb_order}\n")
        f.write(f"pred_rgb_order={args.pred_rgb_order}\n")
        f.write(f"hr_rgb_order={args.hr_rgb_order}\n")
        f.write(f"stretch_mode={args.stretch_mode}\n")
        f.write(f"p_low={args.p_low}\n")
        f.write(f"p_high={args.p_high}\n")
        f.write(f"gamma={args.gamma}\n")

    print(f"Saved visual comparison to {args.out_dir}")
    print(f"Main file: {prefix}_compare_rgb.png")
    print(f"Meta file: {meta_path}")


if __name__ == "__main__":
    main()
