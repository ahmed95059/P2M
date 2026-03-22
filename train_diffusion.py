import argparse
import csv
import io
import os
import time

import numpy as np
import requests
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import amp
from torch.utils.data import DataLoader, Subset

import opensr_model
from opensr_model.diffusion.utils import LitEma as _LitEma

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from opensr_pro.datasets import build_dataset_from_config, split_indices_for_config
from opensr_pro.models.lora import inject_lora, lora_parameters, save_lora_state, load_lora_state
from opensr_pro.utils.io import ensure_dir
from opensr_pro.utils.seed import set_seed


def _patch_litema():
    if getattr(_LitEma, "_opensr_pro_patched", False):
        return

    def _forward(self, model):  # type: ignore[override]
        decay = self.decay
        if self.num_updates >= 0:
            self.num_updates += 1
            decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

        one_minus_decay = 1.0 - decay

        m_param = dict(model.named_parameters())
        shadow_params = dict(self.named_buffers())

        for key in m_param:
            if m_param[key].requires_grad:
                if key not in self.m_name2s_name:
                    continue
                sname = self.m_name2s_name[key]
                shadow_params[sname] = shadow_params[sname].type_as(m_param[key])
                shadow_params[sname].sub_(one_minus_decay * (shadow_params[sname] - m_param[key]))

    _LitEma.forward = _forward  # type: ignore[assignment]
    _LitEma._opensr_pro_patched = True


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


def _select_loss(loss_type: str):
    loss_type = (loss_type or "l2").lower()
    if loss_type in ("l2", "mse"):
        return F.mse_loss
    if loss_type in ("l1", "mae"):
        return F.l1_loss
    raise ValueError(f"Unsupported loss type: {loss_type}")


def _prepare_conditioning(lr, hr_shape, ldm, encode_conditioning: bool):
    if encode_conditioning:
        lr_up = F.interpolate(lr, size=hr_shape, mode="bilinear", align_corners=False)
        cond = ldm.first_stage_model.encode(lr_up).sample()
        return cond
    if lr.shape[-2:] != hr_shape:
        lr = F.interpolate(lr, size=hr_shape, mode="bilinear", align_corners=False)
    return lr


def build_datasets(cfg):
    ds = build_dataset_from_config(cfg.data, return_hr=True)
    train_idx, val_idx = split_indices_for_config(ds, cfg.data, cfg.train.seed)

    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)
    return train_ds, val_ds


class AverageMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.total / max(1, self.count)


def save_checkpoint(path, model, optimizer, scaler, epoch, best_val, no_improve):
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_val": best_val,
        "no_improve": no_improve,
    }
    if hasattr(model, "model_ema") and model.use_ema:
        payload["ema"] = model.model_ema.state_dict()
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer, scaler, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    if "ema" in ckpt and hasattr(model, "model_ema") and model.use_ema:
        model.model_ema.load_state_dict(ckpt["ema"], strict=False)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt.get("epoch", 0), ckpt.get("best_val", float("inf")), ckpt.get("no_improve", 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train_diffusion.yaml")
    parser.add_argument("--taco_id", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if args.taco_id:
        cfg.data.taco_id = args.taco_id
    if args.out:
        cfg.train.out_dir = args.out
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.seed is not None:
        cfg.train.seed = args.seed
        cfg.data.seed = args.seed
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.max_items is not None:
        cfg.data.max_items = args.max_items
    if args.device:
        cfg.train.device = args.device
    if args.resume:
        cfg.train.resume = args.resume

    set_seed(cfg.train.seed, deterministic=cfg.train.deterministic)

    out_dir = ensure_dir(cfg.train.out_dir)
    OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"))

    device = cfg.train.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    train_ds, val_ds = build_datasets(cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=False,
    )

    cfg_model = _load_opensr_cfg(cfg.model.opensr_cfg_url)
    srdiff = opensr_model.SRLatentDiffusion(cfg_model, device=device)
    _load_pretrained(srdiff, cfg.model.ckpt_version or getattr(cfg_model, "ckpt_version", None))

    ldm = srdiff.model
    ldm = ldm.to(device)
    ldm.train()
    _patch_litema()

    # LoRA injection (optional)
    use_lora = bool(OmegaConf.select(cfg, "model.use_lora", default=False))
    if use_lora:
        lora_rank = int(OmegaConf.select(cfg, "model.lora_rank", default=16))
        lora_alpha = float(OmegaConf.select(cfg, "model.lora_alpha", default=1.0))
        # Freeze all UNet parameters first
        for param in ldm.model.parameters():
            param.requires_grad_(False)
        # Inject LoRA into attention layers
        injected = inject_lora(ldm.model, rank=lora_rank, alpha=lora_alpha)
        ldm = ldm.to(device)
        if not injected:
            raise RuntimeError(
                "LoRA injection found 0 target layers in the OpenSR UNet. "
                "Check the target module names in src/opensr_pro/models/lora.py."
            )
        n_lora = sum(p.numel() for p in lora_parameters(ldm.model))
        n_total = sum(p.numel() for p in ldm.model.parameters())
        print(
            f"LoRA injected into {len(injected)} layers: {n_lora:,} trainable / {n_total:,} total params"
        )
        print("Sample LoRA targets:", ", ".join(injected[:8]))

    loss_fn = _select_loss(cfg.train.loss.type)
    parameterization = getattr(ldm, "parameterization", "eps")
    if parameterization not in ("eps", "x0"):
        raise ValueError(f"Unsupported parameterization: {parameterization}")

    if use_lora:
        train_params = list(lora_parameters(ldm.model))
    else:
        train_params = list(ldm.model.parameters())
    optimizer = torch.optim.AdamW(train_params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    use_amp = cfg.train.amp and device == "cuda"
    amp_device = "cuda" if device == "cuda" else "cpu"
    scaler = amp.GradScaler(amp_device, enabled=use_amp)

    start_epoch = 1
    best_val = float("inf")
    no_improve = 0
    if cfg.train.resume:
        start_epoch, best_val, no_improve = load_checkpoint(cfg.train.resume, ldm, optimizer, scaler, device)
        start_epoch += 1

    train_log_path = os.path.join(out_dir, "train_log.csv")
    val_log_path = os.path.join(out_dir, "val_log.csv")
    if start_epoch == 1:
        with open(train_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "loss", "time_sec"])
        with open(val_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "val_loss"])

    accum_steps = max(1, int(cfg.train.accum_steps))

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        ldm.train()
        t0 = time.time()
        loss_meter = AverageMeter()

        optimizer.zero_grad(set_to_none=True)
        for step, (lr, hr) in enumerate(train_loader, start=1):
            lr = lr.to(device, non_blocking=True)
            hr = hr.to(device, non_blocking=True)

            with torch.no_grad():
                enc = ldm.encode_first_stage(hr)
                z = ldm.get_first_stage_encoding(enc).detach()
                cond = _prepare_conditioning(
                    lr,
                    hr_shape=hr.shape[-2:],
                    ldm=ldm,
                    encode_conditioning=bool(cfg.model.encode_conditioning),
                ).detach()

            t = torch.randint(0, ldm.num_timesteps, (z.shape[0],), device=device).long()
            noise = torch.randn_like(z)
            z_noisy = ldm.q_sample(z, t, noise)

            with amp.autocast(device_type=amp_device, enabled=use_amp):
                pred = ldm.apply_model(z_noisy, t, cond)
                target = noise if parameterization == "eps" else z
                loss = loss_fn(pred, target)

            loss_value = loss.item()
            loss = loss / accum_steps

            scaler.scale(loss).backward()

            if step % accum_steps == 0 or step == len(train_loader):
                if cfg.train.grad_clip and cfg.train.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(ldm.model.parameters(), cfg.train.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if getattr(ldm, "use_ema", False):
                    ldm.model_ema(ldm.model)

            loss_meter.update(loss_value, lr.size(0))

            if step % cfg.train.log_every == 0:
                print(f"Epoch {epoch}/{cfg.train.epochs} step {step} loss {loss_meter.avg:.6f}")

        train_time = time.time() - t0
        with open(train_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, loss_meter.avg, train_time])

        ldm.eval()
        val_loss_meter = AverageMeter()
        with torch.no_grad():
            for lr, hr in val_loader:
                lr = lr.to(device, non_blocking=True)
                hr = hr.to(device, non_blocking=True)

                enc = ldm.encode_first_stage(hr)
                z = ldm.get_first_stage_encoding(enc)
                cond = _prepare_conditioning(
                    lr,
                    hr_shape=hr.shape[-2:],
                    ldm=ldm,
                    encode_conditioning=bool(cfg.model.encode_conditioning),
                )

                t = torch.randint(0, ldm.num_timesteps, (z.shape[0],), device=device).long()
                noise = torch.randn_like(z)
                z_noisy = ldm.q_sample(z, t, noise)

                pred = ldm.apply_model(z_noisy, t, cond)
                target = noise if parameterization == "eps" else z
                val_loss = loss_fn(pred, target)
                val_loss_meter.update(val_loss.item(), lr.size(0))

        with open(val_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, val_loss_meter.avg])

        save_checkpoint(os.path.join(out_dir, "unet_last.pt"), ldm, optimizer, scaler, epoch, best_val, no_improve)
        if use_lora:
            torch.save(save_lora_state(ldm.model), os.path.join(out_dir, "lora_last.pt"))
        if val_loss_meter.avg < best_val - cfg.train.early_stop.min_delta:
            best_val = val_loss_meter.avg
            no_improve = 0
            save_checkpoint(os.path.join(out_dir, "unet_best.pt"), ldm, optimizer, scaler, epoch, best_val, no_improve)
            if use_lora:
                torch.save(save_lora_state(ldm.model), os.path.join(out_dir, "lora_best.pt"))
        else:
            no_improve += 1

        if cfg.train.early_stop.enable and no_improve >= cfg.train.early_stop.patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no improvement for {no_improve} epochs, min_delta={cfg.train.early_stop.min_delta})."
            )
            break


if __name__ == "__main__":
    main()
