from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from opensr_pro.utils.tiling import compute_tiles, make_weight


class DisplaySEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class DisplayRefineBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels * 2, channels, 1)
        self.se = DisplaySEBlock(channels, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dw(x)
        out = self.pw1(out)
        out = self.act(out)
        out = self.pw2(out)
        out = self.se(out)
        return x + out


class DisplayRefinerRGB(nn.Module):
    """RGB-only residual refiner for visual display quality.

    Input: concat(SR_rgb, LR_up_rgb) => 6 channels
    Output: RGB residual => 3 channels
    """

    def __init__(
        self,
        in_ch: int = 6,
        width: int = 64,
        out_ch: int = 3,
        num_blocks: int = 10,
        se_reduction: int = 8,
    ):
        super().__init__()
        self.head = nn.Conv2d(in_ch, width, 3, padding=1)
        self.body = nn.Sequential(*[DisplayRefineBlock(width, reduction=se_reduction) for _ in range(num_blocks)])
        self.tail = nn.Sequential(
            nn.Conv2d(width, width // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width // 2, out_ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = self.body(feat) + feat
        return self.tail(feat)


def _resolve_device(device: str | None) -> str:
    if device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def _load_model_kwargs_from_config(path: str | Path) -> tuple[dict, float]:
    cfg_path = Path(path).resolve().parent / "config.yaml"
    kwargs = {
        "in_ch": 6,
        "width": 64,
        "out_ch": 3,
        "num_blocks": 10,
        "se_reduction": 8,
    }
    residual_scale = 1.0
    if not cfg_path.exists():
        return kwargs, residual_scale
    cfg = OmegaConf.load(cfg_path)
    kwargs["in_ch"] = int(OmegaConf.select(cfg, "model.in_ch", default=kwargs["in_ch"]))
    kwargs["width"] = int(OmegaConf.select(cfg, "model.width", default=kwargs["width"]))
    kwargs["out_ch"] = int(OmegaConf.select(cfg, "model.out_ch", default=kwargs["out_ch"]))
    kwargs["num_blocks"] = int(OmegaConf.select(cfg, "model.num_blocks", default=kwargs["num_blocks"]))
    kwargs["se_reduction"] = int(OmegaConf.select(cfg, "model.se_reduction", default=kwargs["se_reduction"]))
    residual_scale = float(OmegaConf.select(cfg, "model.residual_scale", default=residual_scale))
    return kwargs, residual_scale


def load_display_refiner(
    path: str | Path,
    device: str | None = None,
    *,
    in_ch: int | None = None,
    width: int | None = None,
    out_ch: int | None = None,
    num_blocks: int | None = None,
    se_reduction: int | None = None,
):
    device = _resolve_device(device)
    kwargs, residual_scale = _load_model_kwargs_from_config(path)
    if in_ch is not None:
        kwargs["in_ch"] = int(in_ch)
    if width is not None:
        kwargs["width"] = int(width)
    if out_ch is not None:
        kwargs["out_ch"] = int(out_ch)
    if num_blocks is not None:
        kwargs["num_blocks"] = int(num_blocks)
    if se_reduction is not None:
        kwargs["se_reduction"] = int(se_reduction)

    model = DisplayRefinerRGB(**kwargs).to(device)
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model, residual_scale, device


@torch.no_grad()
def apply_display_refiner(
    model: nn.Module,
    sr_rgb: np.ndarray,
    lr_rgb: np.ndarray,
    *,
    device: str = "cpu",
    residual_scale: float = 1.0,
    tile_size: int = 512,
    overlap: int = 48,
    use_amp: bool = True,
) -> np.ndarray:
    """Refine HWC RGB images in [0, 1] using tiled inference."""

    h, w, c = sr_rgb.shape
    if c != 3 or lr_rgb.shape != sr_rgb.shape:
        raise ValueError("Expected sr_rgb and lr_rgb with shape (H, W, 3)")

    tile_h = min(int(tile_size), h)
    tile_w = min(int(tile_size), w)
    overlap_h = min(int(overlap), max(0, tile_h // 4))
    overlap_w = min(int(overlap), max(0, tile_w // 4))

    tiles = compute_tiles(h, w, tile_h, tile_w, overlap_h, overlap_w)
    weight = make_weight(tile_h, tile_w, overlap_h, overlap_w).astype(np.float32)
    out = np.zeros((3, h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)

    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    for y, x in tiles:
        sr_patch = sr_rgb[y : y + tile_h, x : x + tile_w].transpose(2, 0, 1)
        lr_patch = lr_rgb[y : y + tile_h, x : x + tile_w].transpose(2, 0, 1)
        inp = np.concatenate([sr_patch, lr_patch], axis=0)
        inp_t = torch.from_numpy(inp).unsqueeze(0).to(device)
        sr_t = torch.from_numpy(sr_patch).unsqueeze(0).to(device)

        with torch.autocast(device_type=device_type, enabled=amp_enabled):
            residual = model(inp_t)
        pred = (sr_t + float(residual_scale) * residual).clamp(0, 1)
        pred_np = pred.squeeze(0).cpu().numpy().astype(np.float32)

        out[:, y : y + tile_h, x : x + tile_w] += pred_np * weight[None, :, :]
        wsum[y : y + tile_h, x : x + tile_w] += weight

    wsum[wsum == 0] = 1.0
    out = out / wsum[None, :, :]
    return np.clip(out.transpose(1, 2, 0), 0.0, 1.0)
