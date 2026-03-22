import argparse
import io
import os

import numpy as np
import requests
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from rasterio.transform import Affine
from rasterio.windows import Window
import rasterio as rio
from tqdm import tqdm

import opensr_model

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from opensr_pro.models.adapter import AdapterNet
from opensr_pro.models.adapter_v2 import AdapterNetV2
from opensr_pro.models.lora import inject_lora, load_lora_state
from opensr_pro.utils.tiling import compute_tiles, make_weight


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
        srdiff.model = srdiff.model.to(device)
        lora_state = torch.load(lora_path, map_location=device)
        load_lora_state(srdiff.model.model, lora_state)
        print(f"Loaded LoRA weights from {lora_path}")


def _load_adapter(cfg, device):
    if not cfg.adapter.enable:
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
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def _resolve_dtype(dtype_str: str):
    if dtype_str == "float32":
        return np.float32
    if dtype_str == "uint16":
        return np.uint16
    if dtype_str == "uint8":
        return np.uint8
    raise ValueError(f"Unsupported dtype {dtype_str}")


def _scale_to_dtype(arr, dtype, scale, ndvi=False, ndvi_scale=10000.0):
    if dtype == np.float32:
        return arr.astype(np.float32)
    if ndvi:
        arr = (arr + 1.0) * 0.5
        scale = ndvi_scale
    scaled = np.clip(arr * scale, 0, np.iinfo(dtype).max)
    return scaled.astype(dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/infer_geotiff.yaml")
    parser.add_argument("--input", default=None, help="Optional input GeoTIFF override.")
    parser.add_argument("--output", default=None, help="Optional output GeoTIFF override.")
    parser.add_argument("--tmp_dir", default=None, help="Optional temporary cache directory override.")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if args.input:
        cfg.input.path = args.input
    if args.output:
        cfg.output.path = args.output
    if args.tmp_dir:
        cfg.output.tmp_dir = args.tmp_dir

    device = cfg.model.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    os.makedirs(os.path.dirname(cfg.output.path) or ".", exist_ok=True)
    os.makedirs(cfg.output.tmp_dir, exist_ok=True)

    cfg_model = _load_opensr_cfg(cfg.model.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg_model, device=device)
    _load_pretrained(srdiff, cfg.model.ckpt_version or getattr(cfg_model, "ckpt_version", None))
    _load_finetuned_unet(cfg, srdiff, device)
    srdiff.eval()

    adapter = _load_adapter(cfg, device)
    residual_scale = float(OmegaConf.select(cfg, "adapter.residual_scale", default=1.0))

    band_order = list(cfg.data.band_order) if cfg.data.band_order is not None else None
    if band_order is None:
        band_order = [0, 1, 2, 3]

    with rio.open(cfg.input.path) as src:
        height = src.height
        width = src.width
        profile = src.profile.copy()

        lr_tile = cfg.tile.lr_size
        lr_overlap = cfg.tile.lr_overlap
        scale = cfg.data.scale
        sr_tile = lr_tile * scale
        sr_overlap = lr_overlap * scale

        if height < lr_tile or width < lr_tile:
            raise ValueError("Input is smaller than tile size. Reduce tile size in config.")

        tiles = compute_tiles(height, width, lr_tile, lr_tile, lr_overlap, lr_overlap)
        weight = make_weight(sr_tile, sr_tile, sr_overlap, sr_overlap).astype(np.float32)

        out_h = height * scale
        out_w = width * scale
        out_bands = 4 + (1 if cfg.output.ndvi else 0)

        out_tmp = os.path.join(cfg.output.tmp_dir, "sr_out.tmp")
        w_tmp = os.path.join(cfg.output.tmp_dir, "sr_w.tmp")
        out_mem = np.memmap(out_tmp, mode="w+", dtype=np.float32, shape=(out_bands, out_h, out_w))
        w_mem = np.memmap(w_tmp, mode="w+", dtype=np.float32, shape=(out_h, out_w))

        out_mem[:] = 0
        w_mem[:] = 0

        for y, x in tqdm(tiles, desc="Tiles"):
            window = Window(x, y, lr_tile, lr_tile)
            indexes = [b + 1 for b in band_order]
            lr = src.read(indexes=indexes, window=window, boundless=True, fill_value=0).astype(np.float32)
            if lr.shape[0] != 4:
                raise ValueError(f"Expected 4 bands after selection, got {lr.shape[0]}")

            lr = lr / cfg.data.normalize_lr
            lr = np.clip(lr, 0, 1)
            lr_t = torch.from_numpy(lr).unsqueeze(0).to(device)

            with torch.no_grad():
                sr_base = srdiff.forward(lr_t, sampling_steps=cfg.model.sampling_steps)
                sr_base = sr_base.clamp(0, 1)

                if adapter is not None:
                    lr_up = F.interpolate(lr_t, size=(sr_tile, sr_tile), mode="bicubic", align_corners=False)
                    inp = torch.cat([sr_base, lr_up], dim=1)
                    residual = adapter(inp)
                    sr = (sr_base + residual_scale * residual).clamp(0, 1)
                else:
                    sr = sr_base

            sr = sr.squeeze(0).cpu().numpy().astype(np.float32)
            yy = y * scale
            xx = x * scale

            out_mem[:4, yy : yy + sr_tile, xx : xx + sr_tile] += sr * weight
            w_mem[yy : yy + sr_tile, xx : xx + sr_tile] += weight

        w_mem[w_mem == 0] = 1.0
        out_mem[:4] = out_mem[:4] / w_mem[None, :, :]

        if cfg.output.ndvi:
            red = out_mem[0]
            nir = out_mem[3]
            ndvi = (nir - red) / (nir + red + 1e-6)
            out_mem[4] = ndvi

        out_dtype = _resolve_dtype(cfg.output.dtype)
        out_transform = profile["transform"] * Affine.scale(1.0 / scale)
        profile.update(
            {
                "height": out_h,
                "width": out_w,
                "count": out_bands,
                "dtype": cfg.output.dtype,
                "transform": out_transform,
            }
        )

        with rio.open(cfg.output.path, "w", **profile) as dst:
            for b in range(out_bands):
                arr = out_mem[b]
                if b == 4 and cfg.output.ndvi:
                    arr = _scale_to_dtype(arr, out_dtype, cfg.output.scale, ndvi=True, ndvi_scale=cfg.output.ndvi_scale)
                else:
                    arr = _scale_to_dtype(arr, out_dtype, cfg.output.scale)
                dst.write(arr, b + 1)

    if cfg.output.write_cog:
        try:
            from rasterio.shutil import copy as rio_copy

            cog_path = os.path.splitext(cfg.output.path)[0] + ".cog.tif"
            rio_copy(cfg.output.path, cog_path, driver="COG", compress="DEFLATE")
        except Exception as exc:
            print(f"COG export failed: {exc}")


if __name__ == "__main__":
    main()
