import argparse
import io
import os

import numpy as np
import requests
import torch
from torch import amp
from torch.utils.data import DataLoader, Subset
from omegaconf import OmegaConf
from tqdm import tqdm

import opensr_model
from omegaconf import OmegaConf

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from opensr_pro.datasets import build_dataset_from_config
from opensr_pro.models.lora import inject_lora, load_lora_state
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


def _load_module_state(module, state_dict):
    incompatible = module.load_state_dict(state_dict, strict=False)
    missing = len(getattr(incompatible, "missing_keys", []))
    unexpected = len(getattr(incompatible, "unexpected_keys", []))
    return missing, unexpected


def _load_finetuned_unet(srdiff, args, device):
    if args.finetune_path:
        ckpt = torch.load(args.finetune_path, map_location=device)
        state = ckpt.get("model", ckpt.get("unet", ckpt))
        full_ldm_prefixes = ("model.", "first_stage_model.", "cond_stage_model.", "model_ema.")
        target = srdiff.model if any(key.startswith(full_ldm_prefixes) for key in state.keys()) else srdiff.model.model
        missing, unexpected = _load_module_state(target, state)
        target_name = "ldm" if target is srdiff.model else "unet"
        print(
            f"Loaded finetuned weights from {args.finetune_path} into {target_name} "
            f"(missing={missing}, unexpected={unexpected})"
        )

        if args.use_ema and "ema" in ckpt and getattr(srdiff.model, "use_ema", False):
            srdiff.model.model_ema.load_state_dict(ckpt["ema"], strict=False)
            srdiff.model.model_ema.copy_to(srdiff.model.model)

    if args.lora_path:
        inject_lora(srdiff.model.model, rank=args.lora_rank, alpha=args.lora_alpha)
        srdiff.model = srdiff.model.to(device)
        lora_state = torch.load(args.lora_path, map_location=device)
        load_lora_state(srdiff.model.model, lora_state)
        print(f"Loaded LoRA weights from {args.lora_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="cache/sen2naipv2_crosssensor_srbase_steps20")
    parser.add_argument("--data_type", default="sen2naipv2_taco")
    parser.add_argument("--taco_id", default="tacofoundation:sen2naipv2-crosssensor")
    parser.add_argument("--manifest_path", default=None)
    parser.add_argument("--root_dir", default=None)
    parser.add_argument("--hr_crop", type=int, default=512)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--normalize_lr", type=float, default=10000.0)
    parser.add_argument("--normalize_hr", type=float, default=10000.0)
    parser.add_argument("--band_order", default=None)
    parser.add_argument("--lr_band_order", default=None)
    parser.add_argument("--hr_band_order", default=None)
    parser.add_argument("--use_manifest_split", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--split", default=None)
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
    parser.add_argument("--finetune_path", default=None)
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=1.0)
    parser.add_argument("--use_ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    cfg = _load_opensr_cfg(args.opensr_cfg_url)
    model = opensr_model.SRLatentDiffusion(cfg, device=device)
    _load_pretrained(model, args.ckpt_version or getattr(cfg, "ckpt_version", None))
    _load_finetuned_unet(model, args, device)
    model.eval()

    def _parse_order(spec):
        if not spec:
            return None
        return [int(x.strip()) for x in spec.split(",") if x.strip()]

    data_cfg = OmegaConf.create(
        {
            "type": args.data_type,
            "taco_id": args.taco_id,
            "manifest_path": args.manifest_path,
            "root_dir": args.root_dir,
            "split": args.split if args.use_manifest_split else None,
            "hr_crop": args.hr_crop,
            "scale": args.scale,
            "max_items": args.max_items,
            "normalize_lr": args.normalize_lr,
            "normalize_hr": args.normalize_hr,
            "seed": args.seed,
            "deterministic": True,
            "random_flip": False,
            "random_rotate": False,
            "band_order": _parse_order(args.band_order),
            "lr_band_order": _parse_order(args.lr_band_order),
            "hr_band_order": _parse_order(args.hr_band_order),
        }
    )
    ds = build_dataset_from_config(data_cfg, return_hr=False)

    n = len(ds)
    mmap_path = os.path.join(out_dir, "sr_base.f16.mmap" if args.dtype == "float16" else "sr_base.f32.mmap")
    progress_path = os.path.join(out_dir, "progress.txt")
    dtype = np.float16 if args.dtype == "float16" else np.float32
    expected_bytes = n * 4 * args.hr_crop * args.hr_crop * np.dtype(dtype).itemsize

    start_index = 0
    if args.resume and os.path.exists(mmap_path):
        actual_bytes = os.path.getsize(mmap_path)
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Existing cache size mismatch for resume: got {actual_bytes} bytes, expected {expected_bytes}. "
                f"Delete {mmap_path} or use a different --out directory."
            )
        sr_base = np.memmap(mmap_path, mode="r+", dtype=dtype, shape=(n, 4, args.hr_crop, args.hr_crop))
        if os.path.exists(progress_path):
            with open(progress_path, "r", encoding="utf-8") as f:
                start_index = int(f.read().strip() or "0")
        start_index = max(0, min(start_index, n))
        print(f"Resuming cache from sample {start_index}/{n}")
    else:
        sr_base = np.memmap(mmap_path, mode="w+", dtype=dtype, shape=(n, 4, args.hr_crop, args.hr_crop))
        with open(progress_path, "w", encoding="utf-8") as f:
            f.write("0\n")

    work_ds = Subset(ds, range(start_index, n)) if start_index > 0 else ds
    loader = DataLoader(
        work_ds,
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

    if start_index >= n:
        print("Cache already complete; nothing to do.")
    else:
        index = start_index
        try:
            for batch in tqdm(loader, desc="Caching SR_base", initial=start_index, total=n):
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
                    with open(progress_path, "w", encoding="utf-8") as f:
                        f.write(f"{index}\n")
        except KeyboardInterrupt:
            sr_base.flush()
            with open(progress_path, "w", encoding="utf-8") as f:
                f.write(f"{index}\n")
            print(f"\nCaching interrupted. Progress saved at sample {index}/{n}.")
            return

    sr_base.flush()
    with open(progress_path, "w", encoding="utf-8") as f:
        f.write(f"{n}\n")
    meta_path = os.path.join(out_dir, "meta.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"N={n}\n")
        f.write(f"shape=(N,4,{args.hr_crop},{args.hr_crop})\n")
        f.write(f"dtype={args.dtype}\n")
        f.write(f"steps={args.steps}\n")
        f.write(f"scale={args.scale}\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"data_type={args.data_type}\n")
        f.write(f"normalize_lr={args.normalize_lr}\n")
        f.write(f"normalize_hr={args.normalize_hr}\n")
        f.write(f"taco_id={args.taco_id}\n")
        if args.manifest_path:
            f.write(f"manifest_path={args.manifest_path}\n")
        if args.finetune_path:
            f.write(f"finetune_path={args.finetune_path}\n")
        if args.lora_path:
            f.write(f"lora_path={args.lora_path}\n")


if __name__ == "__main__":
    main()
