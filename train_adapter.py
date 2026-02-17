import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import amp
from torch.utils.data import DataLoader, Dataset, Subset

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from opensr_pro.datasets.sen2naipv2_taco import SEN2NAIPv2Taco
from opensr_pro.metrics.sr_metrics import (
    ergas,
    ergas_loss,
    psnr,
    sam_deg,
    sam_deg_loss,
    simple_ssim,
)
from opensr_pro.models.adapter import AdapterNet
from opensr_pro.utils.io import ensure_dir, read_meta
from opensr_pro.utils.seed import set_seed


def _parse_shape(shape_str: str, n: int):
    raw = shape_str.strip().strip("()")
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    dims = []
    for p in parts:
        if p == "N":
            dims.append(n)
        else:
            dims.append(int(p))
    return tuple(dims)


def _find_mmap(cache_dir: str):
    f16 = os.path.join(cache_dir, "sr_base.f16.mmap")
    f32 = os.path.join(cache_dir, "sr_base.f32.mmap")
    if os.path.exists(f16):
        return f16, "float16"
    if os.path.exists(f32):
        return f32, "float32"
    raise FileNotFoundError("No sr_base.f16.mmap or sr_base.f32.mmap found")


class CachedSRDataset(Dataset):
    def __init__(self, base_ds: Dataset, cache_dir: str, shape: tuple[int, ...], dtype: str):
        self.base_ds = base_ds
        self.cache_dir = cache_dir
        self.shape = shape
        self.dtype = np.float16 if dtype == "float16" else np.float32
        self._mmap = None
        self._mmap_path = _find_mmap(cache_dir)[0]

    def _open_mmap(self):
        if self._mmap is None:
            self._mmap = np.memmap(self._mmap_path, mode="r", dtype=self.dtype, shape=self.shape)
        return self._mmap

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        lr, hr = self.base_ds[idx]
        mmap = self._open_mmap()
        sr = mmap[idx].astype(np.float32)
        if getattr(self.base_ds, "deterministic", False) and getattr(self.base_ds, "seed", None) is not None:
            if getattr(self.base_ds, "random_flip", False) or getattr(self.base_ds, "random_rotate", False):
                rng = np.random.default_rng(self.base_ds.seed + idx + 999)
                if getattr(self.base_ds, "random_flip", False):
                    if rng.random() < 0.5:
                        sr = sr[:, :, ::-1]
                    if rng.random() < 0.5:
                        sr = sr[:, ::-1, :]
                if getattr(self.base_ds, "random_rotate", False):
                    k = int(rng.integers(0, 4))
                    if k:
                        sr = np.rot90(sr, k, axes=(1, 2))
                sr = np.ascontiguousarray(sr)
        sr = torch.from_numpy(sr)
        return lr, hr, sr

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mmap"] = None
        return state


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


def build_datasets(cfg):
    if not cfg.data.deterministic:
        print("Warning: forcing deterministic crops to match SR_base cache.")
    base_ds = SEN2NAIPv2Taco(
        taco_id=cfg.data.taco_id,
        hr_crop=cfg.data.hr_crop,
        scale=cfg.data.scale,
        max_items=cfg.data.max_items,
        normalize_lr=cfg.data.normalize_lr,
        normalize_hr=cfg.data.normalize_hr,
        seed=cfg.data.seed,
        deterministic=True,
        random_flip=cfg.data.random_flip,
        random_rotate=cfg.data.random_rotate,
    )

    meta = read_meta(cfg.cache.sr_cache)
    n = int(meta.get("N", len(base_ds)))
    shape_str = meta.get("shape", f"(N,4,{cfg.data.hr_crop},{cfg.data.hr_crop})")
    shape = _parse_shape(shape_str, n)

    _, dtype = _find_mmap(cfg.cache.sr_cache)
    cache_ds = CachedSRDataset(base_ds, cfg.cache.sr_cache, shape, dtype)

    n = len(cache_ds)
    indices = np.arange(n)
    rng = np.random.default_rng(cfg.train.seed)
    rng.shuffle(indices)
    split = int(n * (1.0 - cfg.data.val_ratio))
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_ds = Subset(cache_ds, train_idx)
    val_ds = Subset(cache_ds, val_idx)
    return train_ds, val_ds


def save_checkpoint(path, model, optimizer, scaler, epoch, best_val, no_improve):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_val": best_val,
            "no_improve": no_improve,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scaler, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt.get("epoch", 0), ckpt.get("best_val", float("inf")), ckpt.get("no_improve", 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train_adapter.yaml")
    parser.add_argument("--taco_id", default=None)
    parser.add_argument("--sr_cache", default=None)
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
    if args.sr_cache:
        cfg.cache.sr_cache = args.sr_cache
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

    model = AdapterNet(in_ch=cfg.model.in_ch, mid=cfg.model.mid, out_ch=cfg.model.out_ch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    use_amp = cfg.train.amp and device == "cuda"
    amp_device = "cuda" if device == "cuda" else "cpu"
    scaler = amp.GradScaler(amp_device, enabled=use_amp)

    start_epoch = 1
    best_val = float("inf")
    no_improve = 0
    if cfg.train.resume:
        start_epoch, best_val, no_improve = load_checkpoint(cfg.train.resume, model, optimizer, scaler, device)
        start_epoch += 1

    train_log_path = os.path.join(out_dir, "train_log.csv")
    val_log_path = os.path.join(out_dir, "val_log.csv")
    if start_epoch == 1:
        with open(train_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "loss", "l1", "sam", "ergas", "time_sec"])
        with open(val_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "val_loss", "psnr", "ssim", "sam", "ergas"])

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        model.train()
        t0 = time.time()
        loss_meter = AverageMeter()
        l1_meter = AverageMeter()
        sam_meter = AverageMeter()
        erg_meter = AverageMeter()

        for step, (lr, hr, sr_base) in enumerate(train_loader, start=1):
            lr = lr.to(device, non_blocking=True)
            hr = hr.to(device, non_blocking=True)
            sr_base = sr_base.to(device, non_blocking=True)

            lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
            inp = torch.cat([sr_base, lr_up], dim=1)

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(device_type=amp_device, enabled=use_amp):
                residual = model(inp)
                sr = (sr_base + residual).clamp(0, 1)
                l1 = F.l1_loss(sr, hr)
                sam = sam_deg_loss(sr, hr)
                erg = ergas_loss(sr, hr, scale=cfg.data.scale)
                loss = (
                    cfg.train.loss.l1 * l1
                    + cfg.train.loss.sam * sam
                    + cfg.train.loss.ergas * erg
                )

            scaler.scale(loss).backward()
            if cfg.train.grad_clip and cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            loss_meter.update(loss.item(), lr.size(0))
            l1_meter.update(l1.item(), lr.size(0))
            sam_meter.update(sam.item(), lr.size(0))
            erg_meter.update(erg.item(), lr.size(0))

            if step % cfg.train.log_every == 0:
                print(
                    f"Epoch {epoch}/{cfg.train.epochs} step {step} "
                    f"loss {loss_meter.avg:.4f} l1 {l1_meter.avg:.4f} "
                    f"sam {sam_meter.avg:.4f} ergas {erg_meter.avg:.4f}"
                )

        train_time = time.time() - t0
        with open(train_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, loss_meter.avg, l1_meter.avg, sam_meter.avg, erg_meter.avg, train_time])

        model.eval()
        val_loss_meter = AverageMeter()
        psnr_meter = AverageMeter()
        ssim_meter = AverageMeter()
        samv_meter = AverageMeter()
        ergv_meter = AverageMeter()

        with torch.no_grad():
            for lr, hr, sr_base in val_loader:
                lr = lr.to(device, non_blocking=True)
                hr = hr.to(device, non_blocking=True)
                sr_base = sr_base.to(device, non_blocking=True)
                lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
                inp = torch.cat([sr_base, lr_up], dim=1)
                with amp.autocast(device_type=amp_device, enabled=use_amp):
                    residual = model(inp)
                sr = (sr_base + residual).clamp(0, 1)

                l1 = F.l1_loss(sr, hr)
                sam = sam_deg_loss(sr, hr)
                ergv = ergas_loss(sr, hr, scale=cfg.data.scale)
                val_loss = (
                    cfg.train.loss.l1 * l1
                    + cfg.train.loss.sam * sam
                    + cfg.train.loss.ergas * ergv
                )
                val_loss_meter.update(val_loss.item(), lr.size(0))

                for i in range(sr.size(0)):
                    psnr_meter.update(psnr(sr[i], hr[i]).item())
                    ssim_meter.update(simple_ssim(sr[i], hr[i]).item())
                    samv_meter.update(sam_deg(sr[i], hr[i]).item())
                    ergv_meter.update(ergas(sr[i], hr[i], scale=cfg.data.scale).item())

        with open(val_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    val_loss_meter.avg,
                    psnr_meter.avg,
                    ssim_meter.avg,
                    samv_meter.avg,
                    ergv_meter.avg,
                ]
            )

        save_checkpoint(os.path.join(out_dir, "adapter_last.pt"), model, optimizer, scaler, epoch, best_val, no_improve)
        if val_loss_meter.avg < best_val - cfg.train.early_stop.min_delta:
            best_val = val_loss_meter.avg
            no_improve = 0
            save_checkpoint(os.path.join(out_dir, "adapter_best.pt"), model, optimizer, scaler, epoch, best_val, no_improve)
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
