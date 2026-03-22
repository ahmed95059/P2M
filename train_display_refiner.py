import argparse
import csv
import os
import time

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import amp
from torch.utils.data import DataLoader

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from opensr_pro.metrics.losses import FFTLoss, GradientLoss
from opensr_pro.metrics.sr_metrics import psnr, simple_ssim
from opensr_pro.models.adapter import AdapterNet
from opensr_pro.models.adapter_v2 import AdapterNetV2
from opensr_pro.models.display_refiner_rgb import DisplayRefinerRGB
from opensr_pro.utils.io import ensure_dir
from opensr_pro.utils.seed import set_seed

from train_adapter import AverageMeter, build_datasets, load_checkpoint, save_checkpoint, _build_scheduler


def _load_science_adapter(cfg, device):
    if not bool(OmegaConf.select(cfg, "science.adapter.enable", default=True)):
        return None, 1.0
    adapter_type = OmegaConf.select(cfg, "science.adapter.type", default="adapter_v2")
    if adapter_type == "adapter_v2":
        model = AdapterNetV2(
            in_ch=int(OmegaConf.select(cfg, "science.adapter.in_ch", default=8)),
            mid=int(OmegaConf.select(cfg, "science.adapter.mid", default=128)),
            out_ch=int(OmegaConf.select(cfg, "science.adapter.out_ch", default=4)),
            num_blocks=int(OmegaConf.select(cfg, "science.adapter.num_blocks", default=6)),
            se_reduction=int(OmegaConf.select(cfg, "science.adapter.se_reduction", default=8)),
            spectral_mid=int(OmegaConf.select(cfg, "science.adapter.spectral_mid", default=32)),
        ).to(device)
    else:
        model = AdapterNet(
            in_ch=int(OmegaConf.select(cfg, "science.adapter.in_ch", default=8)),
            mid=int(OmegaConf.select(cfg, "science.adapter.mid", default=128)),
            out_ch=int(OmegaConf.select(cfg, "science.adapter.out_ch", default=4)),
        ).to(device)
    ckpt = torch.load(cfg.science.adapter.path, map_location=device)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    residual_scale = float(OmegaConf.select(cfg, "science.adapter.residual_scale", default=0.1))
    return model, residual_scale


def _build_model(cfg, device):
    model = DisplayRefinerRGB(
        in_ch=int(OmegaConf.select(cfg, "model.in_ch", default=6)),
        width=int(OmegaConf.select(cfg, "model.width", default=64)),
        out_ch=int(OmegaConf.select(cfg, "model.out_ch", default=3)),
        num_blocks=int(OmegaConf.select(cfg, "model.num_blocks", default=10)),
        se_reduction=int(OmegaConf.select(cfg, "model.se_reduction", default=8)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: display_refiner_rgb ({n_params:,} trainable params)")
    return model


def _rgb_luma(x: torch.Tensor) -> torch.Tensor:
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def _tv_loss(x: torch.Tensor) -> torch.Tensor:
    loss_h = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    loss_w = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return loss_h + loss_w


def _batch_ssim_loss(sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    vals = []
    for i in range(sr.shape[0]):
        vals.append(1.0 - simple_ssim(sr[i], hr[i]))
    return torch.stack(vals).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train_display_refiner_worldstrat.yaml")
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

    science_adapter, science_residual_scale = _load_science_adapter(cfg, device)
    model = _build_model(cfg, device)
    residual_scale = float(OmegaConf.select(cfg, "model.residual_scale", default=1.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler, warmup_steps = _build_scheduler(cfg, optimizer)
    use_amp = cfg.train.amp and device == "cuda"
    amp_device = "cuda" if device == "cuda" else "cpu"
    scaler = amp.GradScaler(amp_device, enabled=use_amp)

    grad_loss = GradientLoss().to(device)
    fft_loss = FFTLoss().to(device)

    start_epoch = 1
    best_val = float("inf")
    no_improve = 0
    if cfg.train.resume:
        start_epoch, best_val, no_improve = load_checkpoint(cfg.train.resume, model, optimizer, scaler, device)
        start_epoch += 1
        for pg in optimizer.param_groups:
            pg["lr"] = cfg.train.lr

    train_log_path = os.path.join(out_dir, "train_log.csv")
    val_log_path = os.path.join(out_dir, "val_log.csv")
    if start_epoch == 1:
        with open(train_log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "loss", "l1", "ssim", "grad", "fft", "luma", "tv", "lr", "time_sec"])
        with open(val_log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "val_loss", "psnr", "ssim", "l1"])

    global_step = 0
    for epoch in range(start_epoch, cfg.train.epochs + 1):
        model.train()
        t0 = time.time()
        loss_meter = AverageMeter()
        l1_meter = AverageMeter()
        ssim_meter = AverageMeter()
        grad_meter = AverageMeter()
        fft_meter = AverageMeter()
        luma_meter = AverageMeter()
        tv_meter = AverageMeter()
        non_finite_detected = False

        for step, (lr, hr, sr_base) in enumerate(train_loader, start=1):
            global_step += 1
            if warmup_steps > 0 and global_step <= warmup_steps:
                warmup_factor = global_step / warmup_steps
                for pg in optimizer.param_groups:
                    pg["lr"] = cfg.train.lr * warmup_factor

            lr = lr.to(device, non_blocking=True)
            hr = hr.to(device, non_blocking=True)
            sr_base = sr_base.to(device, non_blocking=True)
            lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

            with torch.no_grad():
                if science_adapter is not None:
                    sci_inp = torch.cat([sr_base, lr_up], dim=1)
                    sci_residual = science_adapter(sci_inp)
                    sr_sci = (sr_base + science_residual_scale * sci_residual).clamp(0, 1)
                else:
                    sr_sci = sr_base

            sr_rgb = sr_sci[:, :3]
            lr_rgb = lr_up[:, :3]
            hr_rgb = hr[:, :3]
            model_inp = torch.cat([sr_rgb, lr_rgb], dim=1)

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(device_type=amp_device, enabled=use_amp):
                residual = model(model_inp)
                pred = (sr_rgb + residual_scale * residual).clamp(0, 1)
                l1 = F.l1_loss(pred, hr_rgb)
                ssim_l = _batch_ssim_loss(pred, hr_rgb)
                grad_l = grad_loss(pred, hr_rgb)
                fft_l = fft_loss(pred, hr_rgb)
                luma_l = F.l1_loss(_rgb_luma(pred), _rgb_luma(hr_rgb))
                tv_l = _tv_loss(pred)
                loss = (
                    float(OmegaConf.select(cfg, "train.loss.l1", default=1.0)) * l1
                    + float(OmegaConf.select(cfg, "train.loss.ssim", default=0.25)) * ssim_l
                    + float(OmegaConf.select(cfg, "train.loss.gradient", default=0.2)) * grad_l
                    + float(OmegaConf.select(cfg, "train.loss.fft", default=0.05)) * fft_l
                    + float(OmegaConf.select(cfg, "train.loss.luma", default=0.1)) * luma_l
                    + float(OmegaConf.select(cfg, "train.loss.tv", default=0.002)) * tv_l
                )

            if not torch.isfinite(loss):
                print(f"Non-finite loss detected at epoch {epoch} step {step}: loss={loss.item()}")
                non_finite_detected = True
                break

            scaler.scale(loss).backward()
            if cfg.train.grad_clip and cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = lr.size(0)
            loss_meter.update(loss.item(), bs)
            l1_meter.update(l1.item(), bs)
            ssim_meter.update(ssim_l.item(), bs)
            grad_meter.update(grad_l.item(), bs)
            fft_meter.update(fft_l.item(), bs)
            luma_meter.update(luma_l.item(), bs)
            tv_meter.update(tv_l.item(), bs)

            if step % cfg.train.log_every == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch}/{cfg.train.epochs} step {step} "
                    f"loss {loss_meter.avg:.4f} l1 {l1_meter.avg:.4f} "
                    f"ssim {ssim_meter.avg:.4f} grad {grad_meter.avg:.4f} "
                    f"fft {fft_meter.avg:.4f} luma {luma_meter.avg:.4f} "
                    f"tv {tv_meter.avg:.4f} lr {current_lr:.2e}"
                )

        if non_finite_detected:
            break

        if scheduler is not None and global_step > warmup_steps:
            scheduler.step()

        train_time = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        with open(train_log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    loss_meter.avg,
                    l1_meter.avg,
                    ssim_meter.avg,
                    grad_meter.avg,
                    fft_meter.avg,
                    luma_meter.avg,
                    tv_meter.avg,
                    current_lr,
                    train_time,
                ]
            )

        model.eval()
        val_loss_meter = AverageMeter()
        psnr_meter = AverageMeter()
        ssim_val_meter = AverageMeter()
        val_l1_meter = AverageMeter()

        with torch.no_grad():
            for lr, hr, sr_base in val_loader:
                lr = lr.to(device, non_blocking=True)
                hr = hr.to(device, non_blocking=True)
                sr_base = sr_base.to(device, non_blocking=True)
                lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

                if science_adapter is not None:
                    sci_inp = torch.cat([sr_base, lr_up], dim=1)
                    sci_residual = science_adapter(sci_inp)
                    sr_sci = (sr_base + science_residual_scale * sci_residual).clamp(0, 1)
                else:
                    sr_sci = sr_base

                sr_rgb = sr_sci[:, :3]
                lr_rgb = lr_up[:, :3]
                hr_rgb = hr[:, :3]
                model_inp = torch.cat([sr_rgb, lr_rgb], dim=1)
                with amp.autocast(device_type=amp_device, enabled=use_amp):
                    residual = model(model_inp)
                pred = (sr_rgb + residual_scale * residual).clamp(0, 1)

                l1 = F.l1_loss(pred, hr_rgb)
                ssim_l = _batch_ssim_loss(pred, hr_rgb)
                grad_l = grad_loss(pred, hr_rgb)
                fft_l = fft_loss(pred, hr_rgb)
                luma_l = F.l1_loss(_rgb_luma(pred), _rgb_luma(hr_rgb))
                tv_l = _tv_loss(pred)
                val_loss = (
                    float(OmegaConf.select(cfg, "train.loss.l1", default=1.0)) * l1
                    + float(OmegaConf.select(cfg, "train.loss.ssim", default=0.25)) * ssim_l
                    + float(OmegaConf.select(cfg, "train.loss.gradient", default=0.2)) * grad_l
                    + float(OmegaConf.select(cfg, "train.loss.fft", default=0.05)) * fft_l
                    + float(OmegaConf.select(cfg, "train.loss.luma", default=0.1)) * luma_l
                    + float(OmegaConf.select(cfg, "train.loss.tv", default=0.002)) * tv_l
                )
                val_loss_meter.update(val_loss.item(), lr.size(0))
                val_l1_meter.update(l1.item(), lr.size(0))

                for i in range(pred.size(0)):
                    psnr_meter.update(psnr(pred[i], hr_rgb[i]).item())
                    ssim_val_meter.update(simple_ssim(pred[i], hr_rgb[i]).item())

        with open(val_log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, val_loss_meter.avg, psnr_meter.avg, ssim_val_meter.avg, val_l1_meter.avg])

        save_checkpoint(os.path.join(out_dir, "display_last.pt"), model, optimizer, scaler, epoch, best_val, no_improve)
        if val_loss_meter.avg < best_val - cfg.train.early_stop.min_delta:
            best_val = val_loss_meter.avg
            no_improve = 0
            save_checkpoint(os.path.join(out_dir, "display_best.pt"), model, optimizer, scaler, epoch, best_val, no_improve)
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
