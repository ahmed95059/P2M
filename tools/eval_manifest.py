import argparse
import csv
import io
import os

import requests
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

import opensr_model

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from opensr_pro.datasets import build_dataset_from_config
from opensr_pro.metrics.sr_metrics import ergas, psnr, sam_deg, simple_ssim
from opensr_pro.models.adapter import AdapterNet
from opensr_pro.models.adapter_v2 import AdapterNetV2
from opensr_pro.models.lora import inject_lora, load_lora_state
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

        use_ema = bool(OmegaConf.select(cfg, "model.use_ema", default=False))
        if use_ema and "ema" in ckpt and getattr(srdiff.model, "use_ema", False):
            srdiff.model.model_ema.load_state_dict(ckpt["ema"], strict=False)
            srdiff.model.model_ema.copy_to(srdiff.model.model)

    if lora_path:
        lora_rank = int(OmegaConf.select(cfg, "model.lora_rank", default=16))
        lora_alpha = float(OmegaConf.select(cfg, "model.lora_alpha", default=1.0))
        inject_lora(srdiff.model.model, rank=lora_rank, alpha=lora_alpha)
        lora_state = torch.load(lora_path, map_location=device)
        load_lora_state(srdiff.model.model, lora_state)
        print(f"Loaded LoRA weights from {lora_path}")


def _load_adapter(cfg, device):
    if not OmegaConf.select(cfg, "adapter.enable", default=False):
        return None

    adapter_type = OmegaConf.select(cfg, "adapter.type", default="adapter")
    if adapter_type == "adapter_v2":
        model = AdapterNetV2(
            in_ch=cfg.adapter.in_ch,
            mid=cfg.adapter.mid,
            out_ch=cfg.adapter.out_ch,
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/eval_worldstrat.yaml")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    set_seed(cfg.eval.seed, deterministic=False)

    device = cfg.model.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    os.makedirs(cfg.eval.out_dir, exist_ok=True)
    results_path = os.path.join(cfg.eval.out_dir, "results.csv")
    per_image_path = os.path.join(cfg.eval.out_dir, "per_image.csv")

    ds = build_dataset_from_config(cfg.data, return_hr=True)
    loader = DataLoader(
        ds,
        batch_size=int(OmegaConf.select(cfg, "eval.batch_size", default=1)),
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=False,
    )

    cfg_model = _load_opensr_cfg(cfg.model.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg_model, device=device)
    _load_pretrained(srdiff, cfg.model.ckpt_version or getattr(cfg_model, "ckpt_version", None))
    _load_finetuned_unet(cfg, srdiff, device)
    srdiff.eval()

    adapter = _load_adapter(cfg, device)
    residual_scale = float(OmegaConf.select(cfg, "adapter.residual_scale", default=1.0))
    scale = int(OmegaConf.select(cfg, "eval.scale", default=cfg.data.scale))

    meters = {
        "bicubic": {"psnr": [], "ssim": [], "sam": [], "ergas": []},
        "diffusion": {"psnr": [], "ssim": [], "sam": [], "ergas": []},
        "adapter": {"psnr": [], "ssim": [], "sam": [], "ergas": []},
    }

    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "method", "psnr", "ssim", "sam", "ergas"])

    with open(per_image_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "index", "method", "psnr", "ssim", "sam", "ergas"])

    limit = OmegaConf.select(cfg, "eval.limit", default=None)
    seen = 0
    for batch in tqdm(loader, desc="Manifest eval"):
        lr, hr = batch
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)
        lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

        with torch.no_grad():
            sr_base = srdiff.forward(lr, sampling_steps=cfg.model.sampling_steps).clamp(0, 1)
            if sr_base.shape[-2:] != hr.shape[-2:]:
                sr_base = F.interpolate(sr_base, size=hr.shape[-2:], mode="bicubic", align_corners=False)

            sr_adapt = None
            if adapter is not None:
                inp = torch.cat([sr_base, lr_up], dim=1)
                residual = adapter(inp)
                sr_adapt = (sr_base + residual_scale * residual).clamp(0, 1)

        methods = [("bicubic", lr_up), ("diffusion", sr_base)]
        if sr_adapt is not None:
            methods.append(("adapter", sr_adapt))

        for i in range(hr.shape[0]):
            global_idx = seen + i
            for method_name, pred in methods:
                p = psnr(pred[i], hr[i]).item()
                s = simple_ssim(pred[i], hr[i]).item()
                sa = sam_deg(pred[i], hr[i]).item()
                e = ergas(pred[i], hr[i], scale=scale).item()

                meters[method_name]["psnr"].append(p)
                meters[method_name]["ssim"].append(s)
                meters[method_name]["sam"].append(sa)
                meters[method_name]["ergas"].append(e)

                with open(per_image_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["manifest", global_idx, method_name, p, s, sa, e])

        seen += hr.shape[0]
        if limit and seen >= limit:
            break

    with open(results_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for method_name, values in meters.items():
            if not values["psnr"]:
                continue
            writer.writerow(
                [
                    "manifest",
                    method_name,
                    float(sum(values["psnr"]) / len(values["psnr"])),
                    float(sum(values["ssim"]) / len(values["ssim"])),
                    float(sum(values["sam"]) / len(values["sam"])),
                    float(sum(values["ergas"]) / len(values["ergas"])),
                ]
            )


if __name__ == "__main__":
    main()
