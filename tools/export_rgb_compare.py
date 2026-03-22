import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import rasterio as rio
from rasterio.enums import Resampling


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from opensr_pro.models.display_refiner_rgb import apply_display_refiner, load_display_refiner


def _to_float01(arr: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(arr / scale, 0.0, 1.0).transpose(1, 2, 0)


def _to_u8_from_float(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


def _resize_rgb(img: np.ndarray, width: int, height: int, resample) -> np.ndarray:
    pil = Image.fromarray(_to_u8_from_float(img), mode="RGB")
    resized = pil.resize((int(width), int(height)), resample=resample)
    return np.asarray(resized).astype(np.float32) / 255.0


def _resize_gray(img: np.ndarray, width: int, height: int, resample) -> np.ndarray:
    arr = np.clip(img, 0.0, 1.0)
    pil = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L")
    resized = pil.resize((int(width), int(height)), resample=resample)
    return np.asarray(resized).astype(np.float32) / 255.0


def _blur_rgb(img: np.ndarray, radius: float) -> np.ndarray:
    pil = Image.fromarray(_to_u8_from_float(img), mode="RGB")
    blurred = pil.filter(ImageFilter.GaussianBlur(radius=float(max(radius, 0.0))))
    return np.asarray(blurred).astype(np.float32) / 255.0


def _luma(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def _apply_luma_delta(rgb: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return np.clip(rgb + delta[..., None], 0.0, 1.0)


def _set_luma(rgb: np.ndarray, target_luma: np.ndarray) -> np.ndarray:
    base_luma = np.clip(_luma(rgb), 1e-4, None)
    gain = target_luma[..., None] / base_luma[..., None]
    return np.clip(rgb * gain, 0.0, 1.0)


def _boost_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    gray = _luma(img)[..., None]
    return np.clip(gray + (img - gray) * factor, 0.0, 1.0)


def _median_rgb(img: np.ndarray, size: int) -> np.ndarray:
    pil = Image.fromarray(_to_u8_from_float(img), mode="RGB")
    filtered = pil.filter(ImageFilter.MedianFilter(size=max(int(size), 3)))
    return np.asarray(filtered).astype(np.float32) / 255.0


def _unsharp_rgb(img: np.ndarray, radius: float, amount: float) -> np.ndarray:
    blurred = _blur_rgb(img, radius=radius)
    return np.clip(img + amount * (img - blurred), 0.0, 1.0)


def _shared_stretch(lr_img: np.ndarray, sr_img: np.ndarray, p_low: float, p_high: float, gamma: float):
    out_lr = np.zeros_like(lr_img, dtype=np.float32)
    out_sr = np.zeros_like(sr_img, dtype=np.float32)
    for c in range(3):
        vals = np.concatenate([lr_img[..., c].reshape(-1), sr_img[..., c].reshape(-1)], axis=0)
        lo = np.percentile(vals, p_low)
        hi = np.percentile(vals, p_high)
        if hi <= lo + 1e-6:
            lr_c = np.clip(lr_img[..., c], 0.0, 1.0)
            sr_c = np.clip(sr_img[..., c], 0.0, 1.0)
        else:
            lr_c = np.clip((lr_img[..., c] - lo) / (hi - lo), 0.0, 1.0)
            sr_c = np.clip((sr_img[..., c] - lo) / (hi - lo), 0.0, 1.0)
        if gamma and gamma > 0 and abs(gamma - 1.0) > 1e-6:
            lr_c = lr_c ** (1.0 / gamma)
            sr_c = sr_c ** (1.0 / gamma)
        out_lr[..., c] = lr_c
        out_sr[..., c] = sr_c
    return out_lr, out_sr


def _percentile_stretch_single(img: np.ndarray, p_low: float, p_high: float, gamma: float):
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(3):
        ch = img[..., c]
        lo = np.percentile(ch, p_low)
        hi = np.percentile(ch, p_high)
        if hi <= lo + 1e-6:
            chn = np.clip(ch, 0.0, 1.0)
        else:
            chn = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
        if gamma and gamma > 0 and abs(gamma - 1.0) > 1e-6:
            chn = chn ** (1.0 / gamma)
        out[..., c] = chn
    return out


def _match_color_stats(src: np.ndarray, ref: np.ndarray, match_strength: float):
    out = np.zeros_like(src, dtype=np.float32)
    strength = float(np.clip(match_strength, 0.0, 1.0))
    for c in range(3):
        s = src[..., c]
        r = ref[..., c]
        s_mean = float(s.mean())
        s_std = float(s.std())
        r_mean = float(r.mean())
        r_std = float(r.std())
        if s_std < 1e-6:
            matched = np.full_like(s, r_mean, dtype=np.float32)
        else:
            matched = ((s - s_mean) / s_std) * max(r_std, 1e-6) + r_mean
        out[..., c] = (1.0 - strength) * s + strength * matched
    return np.clip(out, 0.0, 1.0)


def _match_luminance(src: np.ndarray, ref: np.ndarray, luma_strength: float):
    strength = float(np.clip(luma_strength, 0.0, 1.0))
    src_luma = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
    ref_luma = 0.2126 * ref[..., 0] + 0.7152 * ref[..., 1] + 0.0722 * ref[..., 2]
    gain = (ref_luma.mean() + 1e-6) / (src_luma.mean() + 1e-6)
    matched = np.clip(src * gain, 0.0, 1.0)
    return np.clip((1.0 - strength) * src + strength * matched, 0.0, 1.0)


def _display_ready(lr_img: np.ndarray, sr_img: np.ndarray, p_low: float, p_high: float, gamma: float, match_strength: float, luma_strength: float):
    # Stretch LR for pleasant display, then align SR color/luminance to the LR look.
    lr_vis = _percentile_stretch_single(lr_img, p_low, p_high, gamma)
    sr_base = _percentile_stretch_single(sr_img, p_low, p_high, gamma)
    sr_vis = _match_color_stats(sr_base, lr_vis, match_strength)
    sr_vis = _match_luminance(sr_vis, lr_vis, luma_strength)
    return lr_vis, sr_vis


def _sr_luma_lr_chroma(lr_img: np.ndarray, sr_img: np.ndarray, p_low: float, p_high: float, gamma: float, detail_strength: float):
    """Display-friendly fusion: keep LR color, inject SR detail in luminance only."""
    lr_vis = _percentile_stretch_single(lr_img, p_low, p_high, gamma)
    sr_vis = _percentile_stretch_single(sr_img, p_low, p_high, gamma)

    lr_luma = 0.2126 * lr_vis[..., 0] + 0.7152 * lr_vis[..., 1] + 0.0722 * lr_vis[..., 2]
    sr_luma = 0.2126 * sr_vis[..., 0] + 0.7152 * sr_vis[..., 1] + 0.0722 * sr_vis[..., 2]
    fused_luma = (1.0 - detail_strength) * lr_luma + detail_strength * sr_luma

    out = np.zeros_like(lr_vis, dtype=np.float32)
    for c in range(3):
        ratio = lr_vis[..., c] / np.clip(lr_luma, 1e-4, None)
        out[..., c] = fused_luma * ratio

    out = np.clip(out, 0.0, 1.0)
    return lr_vis, out


def _detail_overlay(lr_img: np.ndarray, sr_img: np.ndarray, p_low: float, p_high: float, gamma: float, detail_strength: float):
    """Application-friendly display: preserve LR color, add only SR luminance detail."""
    lr_vis = _percentile_stretch_single(lr_img, p_low, p_high, gamma)
    sr_vis = _percentile_stretch_single(sr_img, p_low, p_high, gamma)

    lr_luma = _luma(lr_vis)
    sr_luma = _luma(sr_vis)
    detail = sr_luma - lr_luma

    # Robustly clip extreme luminance deltas to avoid colored speckles/artifacts.
    lo = float(np.percentile(detail, 1.0))
    hi = float(np.percentile(detail, 99.0))
    detail = np.clip(detail, lo, hi)

    out = np.clip(lr_vis + float(np.clip(detail_strength, 0.0, 1.0)) * detail[..., None], 0.0, 1.0)
    return lr_vis, out


def _gamma_earth_style(
    lr_img: np.ndarray,
    sr_img: np.ndarray,
    p_low: float,
    p_high: float,
    gamma: float,
    detail_strength: float,
    match_strength: float,
    luma_strength: float,
):
    """
    Perceptual display product:
    keep LR global look, inject SR high-frequency detail, then add moderate
    local-contrast and saturation boost for a stronger map-style rendering.
    """
    lr_vis = _percentile_stretch_single(lr_img, p_low, p_high, gamma)
    sr_vis = _percentile_stretch_single(sr_img, p_low, p_high, gamma)
    sr_vis = _match_color_stats(sr_vis, lr_vis, match_strength)
    sr_vis = _match_luminance(sr_vis, lr_vis, luma_strength)

    lr_l = _luma(lr_vis)
    sr_l = _luma(sr_vis)

    # Extract mostly high-frequency SR detail so the display remains stable.
    lr_low = _luma(_blur_rgb(lr_vis, radius=1.8))
    sr_low = _luma(_blur_rgb(sr_vis, radius=1.8))
    lr_detail = lr_l - lr_low
    sr_detail = sr_l - sr_low
    detail = sr_detail - 0.35 * lr_detail
    lo = float(np.percentile(detail, 0.5))
    hi = float(np.percentile(detail, 99.5))
    detail = np.clip(detail, lo, hi)

    out = _apply_luma_delta(lr_vis, float(np.clip(detail_strength, 0.0, 1.5)) * detail)

    # Stronger local contrast, but clipped to avoid halos.
    out_l = _luma(out)
    out_low = _luma(_blur_rgb(out, radius=3.0))
    local = out_l - out_low
    clo = float(np.percentile(local, 1.0))
    chi = float(np.percentile(local, 99.0))
    local = np.clip(local, clo, chi)
    out = _apply_luma_delta(out, 0.35 * local)

    # Lift shadows a touch and increase saturation for map-friendly display.
    out = np.clip(out ** 0.92, 0.0, 1.0)
    out = _boost_saturation(out, factor=1.18)
    return lr_vis, np.clip(out, 0.0, 1.0)


def _gamma_earth_clean(
    lr_img: np.ndarray,
    sr_img: np.ndarray,
    p_low: float,
    p_high: float,
    gamma: float,
    detail_strength: float,
    match_strength: float,
    luma_strength: float,
):
    """
    Cleaner app-display product:
    preserve LR colors strongly, inject only clipped SR high-frequency luminance,
    then add a small contrast lift for a more natural, less noisy result.
    """
    lr_vis = _percentile_stretch_single(lr_img, p_low, p_high, gamma)
    sr_vis = _percentile_stretch_single(sr_img, p_low, p_high, gamma)
    sr_vis = _match_color_stats(sr_vis, lr_vis, match_strength)
    sr_vis = _match_luminance(sr_vis, lr_vis, luma_strength)

    # Keep display color close to the input so the result looks natural.
    base_rgb = np.clip(0.88 * lr_vis + 0.12 * sr_vis, 0.0, 1.0)
    base_l = _luma(base_rgb)

    # Extract clipped high-frequency SR detail only.
    sr_low = _luma(_blur_rgb(sr_vis, radius=2.2))
    sr_detail = _luma(sr_vis) - sr_low
    dlo = float(np.percentile(sr_detail, 2.0))
    dhi = float(np.percentile(sr_detail, 98.0))
    sr_detail = np.clip(sr_detail, dlo, dhi)

    target_l = np.clip(base_l + float(np.clip(detail_strength, 0.0, 1.2)) * sr_detail, 0.0, 1.0)

    # Mild local contrast for readability, much softer than gamma_earth_style.
    low = _luma(_blur_rgb(_set_luma(base_rgb, target_l), radius=3.0))
    local = np.clip(target_l - low, -0.08, 0.08)
    target_l = np.clip(target_l + 0.18 * local, 0.0, 1.0)

    out = _set_luma(base_rgb, target_l)
    out = np.clip(out ** 0.95, 0.0, 1.0)
    out = _boost_saturation(out, factor=1.08)
    return lr_vis, np.clip(out, 0.0, 1.0)


def _app_ready(
    lr_img: np.ndarray,
    sr_img: np.ndarray,
    p_low: float,
    p_high: float,
    gamma: float,
    detail_strength: float,
    match_strength: float,
    luma_strength: float,
):
    """
    Final viewer product:
    preserve LR appearance, add moderated SR detail, then denoise lightly for
    a cleaner, more premium map-style display.
    """
    lr_vis, base = _gamma_earth_clean(
        lr_img,
        sr_img,
        p_low,
        p_high,
        gamma,
        detail_strength=min(float(detail_strength), 0.9),
        match_strength=match_strength,
        luma_strength=luma_strength,
    )

    # Mild denoising: median on small speckles + tiny blur to calm grain.
    med = _median_rgb(base, size=3)
    blur = _blur_rgb(base, radius=0.65)
    clean = np.clip(0.55 * base + 0.25 * med + 0.20 * blur, 0.0, 1.0)

    # Recover a touch of detail after denoising, but keep colors from clean image.
    base_l = _luma(clean)
    orig_l = _luma(base)
    delta = np.clip(orig_l - base_l, -0.03, 0.03)
    out = _set_luma(clean, np.clip(base_l + 0.45 * delta, 0.0, 1.0))
    out = _boost_saturation(out, factor=1.04)
    return lr_vis, np.clip(out, 0.0, 1.0)


def _app_wow(
    lr_img: np.ndarray,
    sr_img: np.ndarray,
    p_low: float,
    p_high: float,
    gamma: float,
    detail_strength: float,
    match_strength: float,
    luma_strength: float,
):
    """
    More aggressive display product for demos:
    stronger SR detail, local contrast, and sharpening than app_ready.
    """
    lr_vis = _percentile_stretch_single(lr_img, p_low, p_high, gamma)
    sr_vis = _percentile_stretch_single(sr_img, p_low, p_high, gamma)
    sr_vis = _match_color_stats(sr_vis, lr_vis, min(match_strength + 0.02, 1.0))
    sr_vis = _match_luminance(sr_vis, lr_vis, min(luma_strength + 0.02, 1.0))

    base_rgb = np.clip(0.72 * lr_vis + 0.28 * sr_vis, 0.0, 1.0)
    base_l = _luma(base_rgb)

    sr_low = _luma(_blur_rgb(sr_vis, radius=2.0))
    sr_detail = _luma(sr_vis) - sr_low
    dlo = float(np.percentile(sr_detail, 1.0))
    dhi = float(np.percentile(sr_detail, 99.0))
    sr_detail = np.clip(sr_detail, dlo, dhi)

    detail_gain = float(np.clip(detail_strength, 0.6, 1.25))
    target_l = np.clip(base_l + 1.15 * detail_gain * sr_detail, 0.0, 1.0)

    local_low = _luma(_blur_rgb(_set_luma(base_rgb, target_l), radius=4.0))
    local = np.clip(target_l - local_low, -0.10, 0.10)
    target_l = np.clip(target_l + 0.28 * local, 0.0, 1.0)

    out = _set_luma(base_rgb, target_l)
    out = _unsharp_rgb(out, radius=1.1, amount=0.65)

    # Mild cleanup so sharpening does not explode the grain.
    med = _median_rgb(out, size=3)
    out = np.clip(0.80 * out + 0.20 * med, 0.0, 1.0)

    out = np.clip(out ** 0.94, 0.0, 1.0)
    out = _boost_saturation(out, factor=1.10)
    return lr_vis, np.clip(out, 0.0, 1.0)


def _app_premium(
    lr_img: np.ndarray,
    sr_img: np.ndarray,
    p_low: float,
    p_high: float,
    gamma: float,
    detail_strength: float,
    match_strength: float,
    luma_strength: float,
):
    """
    Premium display product:
    cleaner than app_wow, sharper than app_ready.
    It preserves strong edges and large structures while suppressing speckle
    and over-textured micro-contrast.
    """
    lr_vis, base = _gamma_earth_clean(
        lr_img,
        sr_img,
        p_low,
        p_high,
        gamma,
        detail_strength=min(float(detail_strength), 0.95),
        match_strength=min(float(match_strength) + 0.01, 1.0),
        luma_strength=min(float(luma_strength) + 0.01, 1.0),
    )

    med = _median_rgb(base, size=3)
    blur_soft = _blur_rgb(base, radius=0.85)
    smooth = np.clip(0.52 * base + 0.28 * med + 0.20 * blur_soft, 0.0, 1.0)

    base_l = _luma(base)
    blur_l = _luma(_blur_rgb(base, radius=1.6))
    edge = np.abs(base_l - blur_l)
    e_lo = float(np.percentile(edge, 65.0))
    e_hi = float(np.percentile(edge, 99.0))
    if e_hi <= e_lo + 1e-6:
        edge_mask = np.zeros_like(edge, dtype=np.float32)
    else:
        edge_mask = np.clip((edge - e_lo) / (e_hi - e_lo), 0.0, 1.0).astype(np.float32)
    edge_mask = edge_mask ** 0.7

    # Preserve strong contours from the sharper base, but denoise flatter areas.
    out = np.clip((1.0 - edge_mask[..., None]) * smooth + edge_mask[..., None] * base, 0.0, 1.0)

    # Recover only a moderated luminance delta from the original sharpened base.
    out_l = _luma(out)
    delta = np.clip(base_l - out_l, -0.025, 0.025)
    out = _set_luma(out, np.clip(out_l + (0.55 * edge_mask + 0.12) * delta, 0.0, 1.0))

    # Apply a light unsharp only on edges so the image stays premium rather than gritty.
    sharp = _unsharp_rgb(out, radius=1.0, amount=0.22)
    out = np.clip((1.0 - 0.55 * edge_mask[..., None]) * out + (0.55 * edge_mask[..., None]) * sharp, 0.0, 1.0)

    out = np.clip(out ** 0.97, 0.0, 1.0)
    out = _boost_saturation(out, factor=1.05)
    return lr_vis, np.clip(out, 0.0, 1.0)


def _compute_crop_box(h: int, w: int, size: int, cx: int | None, cy: int | None) -> tuple[int, int, int, int]:
    if size <= 0 or size > min(h, w):
        return 0, 0, w, h
    cxx = w // 2 if cx is None else int(cx)
    cyy = h // 2 if cy is None else int(cy)
    x0 = max(0, min(cxx - size // 2, w - size))
    y0 = max(0, min(cyy - size // 2, h - size))
    return x0, y0, size, size


def _crop_box(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, w, h = box
    return img[y0 : y0 + h, x0 : x0 + w]


def _map_sr_box_to_lr(
    sr_box: tuple[int, int, int, int],
    sr_w: int,
    sr_h: int,
    lr_w: int,
    lr_h: int,
) -> tuple[int, int, int, int]:
    x0, y0, w, h = sr_box
    sx = lr_w / max(sr_w, 1)
    sy = lr_h / max(sr_h, 1)
    lx0 = max(0, min(int(np.floor(x0 * sx)), max(0, lr_w - 1)))
    ly0 = max(0, min(int(np.floor(y0 * sy)), max(0, lr_h - 1)))
    lx1 = max(lx0 + 1, min(int(np.ceil((x0 + w) * sx)), lr_w))
    ly1 = max(ly0 + 1, min(int(np.ceil((y0 + h) * sy)), lr_h))
    return lx0, ly0, lx1 - lx0, ly1 - ly0


def _apply_vis_mode_by_name(args, lr_img: np.ndarray, sr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if args.vis_mode == "shared_percentile":
        return _shared_stretch(lr_img, sr_img, args.p_low, args.p_high, args.gamma)
    if args.vis_mode == "display_ready":
        return _display_ready(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "sr_luma_lr_chroma":
        return _sr_luma_lr_chroma(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
        )
    if args.vis_mode == "detail_overlay":
        return _detail_overlay(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
        )
    if args.vis_mode == "gamma_earth_style":
        return _gamma_earth_style(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "gamma_earth_clean":
        return _gamma_earth_clean(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "app_ready":
        return _app_ready(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "app_premium":
        return _app_premium(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    if args.vis_mode == "app_wow":
        return _app_wow(
            lr_img,
            sr_img,
            args.p_low,
            args.p_high,
            args.gamma,
            args.detail_strength,
            args.match_strength,
            args.luma_strength,
        )
    return lr_img, sr_img


def _stack_with_separator(images: list[np.ndarray], sep: int = 2) -> np.ndarray:
    if not images:
        raise ValueError("Expected at least one image to stack.")
    h = images[0].shape[0]
    bar = np.ones((h, sep, 3), dtype=np.float32)
    parts = []
    for i, img in enumerate(images):
        parts.append(img)
        if i < len(images) - 1:
            parts.append(bar)
    return np.concatenate(parts, axis=1)


def _shared_stretch_gray(lr_img: np.ndarray, sr_img: np.ndarray, p_low: float, p_high: float, gamma: float):
    vals = np.concatenate([lr_img.reshape(-1), sr_img.reshape(-1)], axis=0)
    lo = float(np.percentile(vals, p_low))
    hi = float(np.percentile(vals, p_high))

    def _apply(img: np.ndarray):
        if hi <= lo + 1e-6:
            out = np.clip(img, 0.0, 1.0)
        else:
            out = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
        if gamma and gamma > 0 and abs(gamma - 1.0) > 1e-6:
            out = out ** (1.0 / gamma)
        return out.astype(np.float32)

    return _apply(lr_img), _apply(sr_img)


def _gray_to_rgb(img: np.ndarray) -> np.ndarray:
    return np.repeat(np.clip(img, 0.0, 1.0)[..., None], 3, axis=2)


def _ndvi_from_rgbnir(img: np.ndarray) -> np.ndarray:
    red = img[..., 0]
    nir = img[..., 3]
    return (nir - red) / np.clip(nir + red, 1e-6, None)


def _ndvi_to_rgb(ndvi: np.ndarray) -> np.ndarray:
    x = np.clip((ndvi + 1.0) * 0.5, 0.0, 1.0)
    stops = np.array(
        [
            [0.00, 0.25, 0.16, 0.12],
            [0.25, 0.55, 0.36, 0.24],
            [0.50, 0.80, 0.78, 0.60],
            [0.75, 0.36, 0.63, 0.28],
            [1.00, 0.06, 0.42, 0.14],
        ],
        dtype=np.float32,
    )
    out = np.zeros(ndvi.shape + (3,), dtype=np.float32)
    for i in range(len(stops) - 1):
        x0, r0, g0, b0 = stops[i]
        x1, r1, g1, b1 = stops[i + 1]
        mask = (x >= x0) & (x <= x1 if i == len(stops) - 2 else x < x1)
        if not np.any(mask):
            continue
        t = (x[mask] - x0) / max(x1 - x0, 1e-6)
        out[mask, 0] = r0 + t * (r1 - r0)
        out[mask, 1] = g0 + t * (g1 - g0)
        out[mask, 2] = b0 + t * (b1 - b0)
    return np.clip(out, 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RGB-only LR vs SR visual test.")
    parser.add_argument("--lr", required=True, help="Input LR GeoTIFF (RGBNIR or RGB).")
    parser.add_argument("--sr", required=True, help="Output SR GeoTIFF.")
    parser.add_argument("--out_dir", default="outputs/rgb_test", help="Output folder.")
    parser.add_argument("--scale_lr", type=float, default=10000.0, help="Radiometric scale for LR.")
    parser.add_argument("--scale_sr", type=float, default=10000.0, help="Radiometric scale for SR.")
    parser.add_argument("--crop", type=int, default=1024, help="Center crop size on SR grid.")
    parser.add_argument("--x", type=int, default=None, help="Optional crop center X on SR grid.")
    parser.add_argument("--y", type=int, default=None, help="Optional crop center Y on SR grid.")
    parser.add_argument("--resampling", default="bilinear", choices=["nearest", "bilinear", "cubic"])
    parser.add_argument(
        "--vis_mode",
        default="shared_percentile",
        choices=[
            "linear",
            "shared_percentile",
            "display_ready",
            "sr_luma_lr_chroma",
            "detail_overlay",
            "gamma_earth_style",
            "gamma_earth_clean",
            "app_ready",
            "app_premium",
            "app_wow",
        ],
    )
    parser.add_argument("--p_low", type=float, default=1.0)
    parser.add_argument("--p_high", type=float, default=99.0)
    parser.add_argument("--gamma", type=float, default=1.25)
    parser.add_argument("--match_strength", type=float, default=0.85, help="Color-stat matching strength for display_ready mode.")
    parser.add_argument("--luma_strength", type=float, default=0.85, help="Luminance matching strength for display_ready mode.")
    parser.add_argument("--detail_strength", type=float, default=0.85, help="SR luminance contribution for sr_luma_lr_chroma mode.")
    parser.add_argument("--display_refiner_path", default=None, help="Optional trained RGB display refiner checkpoint.")
    parser.add_argument("--display_device", default=None, help="Device for display refiner inference (default: auto).")
    parser.add_argument("--display_tile", type=int, default=512, help="Tile size for display refiner inference.")
    parser.add_argument("--display_overlap", type=int, default=48, help="Overlap for display refiner inference.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    resampling = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }[args.resampling]
    pil_resampling = getattr(Image, "Resampling", Image)

    with rio.open(args.sr) as sr_ds:
        sr_h, sr_w = sr_ds.height, sr_ds.width
        sr_rgb = sr_ds.read(indexes=[1, 2, 3]).astype(np.float32)
        sr_has_nir = sr_ds.count >= 4
        sr_nir = sr_ds.read(4).astype(np.float32) if sr_has_nir else None

    with rio.open(args.lr) as lr_ds:
        lr_rgb_raw = lr_ds.read(indexes=[1, 2, 3]).astype(np.float32)
        lr_h_raw, lr_w_raw = lr_ds.height, lr_ds.width
        lr_has_nir = lr_ds.count >= 4
        lr_nir_raw = lr_ds.read(4).astype(np.float32) if lr_has_nir else None
        lr_rgb_up = lr_ds.read(
            indexes=[1, 2, 3],
            out_shape=(3, sr_h, sr_w),
            resampling=resampling,
        ).astype(np.float32)
        lr_nir_up = (
            lr_ds.read(4, out_shape=(sr_h, sr_w), resampling=resampling).astype(np.float32)
            if lr_has_nir
            else None
        )

    lr_raw_img = _to_float01(lr_rgb_raw, args.scale_lr)
    lr_img = _to_float01(lr_rgb_up, args.scale_lr)
    sr_img = _to_float01(sr_rgb, args.scale_sr)
    have_science_bands = bool(lr_has_nir and sr_has_nir)
    lr_nir_raw_img = np.clip(lr_nir_raw / args.scale_lr, 0.0, 1.0) if have_science_bands else None
    lr_nir_up_img = np.clip(lr_nir_up / args.scale_lr, 0.0, 1.0) if have_science_bands else None
    sr_nir_img = np.clip(sr_nir / args.scale_sr, 0.0, 1.0) if have_science_bands else None

    sr_box = _compute_crop_box(sr_h, sr_w, args.crop, args.x, args.y)
    raw_box = _map_sr_box_to_lr(sr_box, sr_w, sr_h, lr_w_raw, lr_h_raw)

    lr_raw_native = _crop_box(lr_raw_img, raw_box)
    lr_img = _crop_box(lr_img, sr_box)
    sr_img = _crop_box(sr_img, sr_box)

    # Keep same extent if crop clamped differently by image size.
    h = min(lr_img.shape[0], sr_img.shape[0])
    w = min(lr_img.shape[1], sr_img.shape[1])
    lr_img = lr_img[:h, :w]
    sr_img = sr_img[:h, :w]
    lr_raw_up_nearest = _resize_rgb(lr_raw_native, w, h, pil_resampling.NEAREST)
    if have_science_bands:
        lr_nir_raw_native = _crop_box(lr_nir_raw_img, raw_box)
        lr_nir_up_crop = _crop_box(lr_nir_up_img, sr_box)[:h, :w]
        sr_nir_crop = _crop_box(sr_nir_img, sr_box)[:h, :w]
        lr_nir_raw_nearest = _resize_gray(lr_nir_raw_native, w, h, pil_resampling.NEAREST)
        lr_rgb4_up_crop = np.concatenate([lr_img, lr_nir_up_crop[..., None]], axis=2)
        sr_rgb4_crop = np.concatenate([sr_img, sr_nir_crop[..., None]], axis=2)
        lr_rgb4_raw_nearest = np.concatenate([lr_raw_up_nearest, lr_nir_raw_nearest[..., None]], axis=2)
    else:
        lr_nir_raw_native = None
        lr_nir_up_crop = None
        sr_nir_crop = None
        lr_nir_raw_nearest = None
        lr_rgb4_up_crop = None
        sr_rgb4_crop = None
        lr_rgb4_raw_nearest = None

    if args.display_refiner_path:
        model, residual_scale, refiner_device = load_display_refiner(args.display_refiner_path, device=args.display_device)
        sr_img = apply_display_refiner(
            model,
            sr_img,
            lr_img,
            device=refiner_device,
            residual_scale=residual_scale,
            tile_size=args.display_tile,
            overlap=args.display_overlap,
        )

    lr_raw_vis, _ = _apply_vis_mode_by_name(args, lr_raw_up_nearest, sr_img)
    lr_img, sr_img = _apply_vis_mode_by_name(args, lr_img, sr_img)
    lr_raw_native_vis = _resize_rgb(
        lr_raw_vis,
        lr_raw_native.shape[1],
        lr_raw_native.shape[0],
        pil_resampling.NEAREST,
    )

    split = _stack_with_separator([lr_img, sr_img])
    split_three = _stack_with_separator([lr_raw_vis, lr_img, sr_img])

    Image.fromarray(_to_u8_from_float(lr_raw_native_vis)).save(os.path.join(args.out_dir, "lr_rgb_raw_native.png"))
    Image.fromarray(_to_u8_from_float(lr_raw_vis)).save(os.path.join(args.out_dir, "lr_rgb_raw.png"))
    Image.fromarray(_to_u8_from_float(lr_img)).save(os.path.join(args.out_dir, "lr_rgb_up.png"))
    Image.fromarray(_to_u8_from_float(sr_img)).save(os.path.join(args.out_dir, "sr_rgb.png"))
    Image.fromarray(_to_u8_from_float(split)).save(os.path.join(args.out_dir, "compare_lr_sr_rgb.png"))
    Image.fromarray(_to_u8_from_float(split_three)).save(
        os.path.join(args.out_dir, "compare_lr_raw_lr_up_sr_rgb.png")
    )

    if have_science_bands:
        nir_raw_vis, nir_sr_vis = _shared_stretch_gray(
            lr_nir_raw_nearest, sr_nir_crop, args.p_low, args.p_high, args.gamma
        )
        _, nir_up_vis = _shared_stretch_gray(lr_nir_raw_nearest, lr_nir_up_crop, args.p_low, args.p_high, args.gamma)
        nir_raw_native_vis = _resize_gray(
            nir_raw_vis,
            lr_nir_raw_native.shape[1],
            lr_nir_raw_native.shape[0],
            pil_resampling.NEAREST,
        )
        nir_raw_rgb = _gray_to_rgb(nir_raw_vis)
        nir_up_rgb = _gray_to_rgb(nir_up_vis)
        nir_sr_rgb = _gray_to_rgb(nir_sr_vis)
        nir_raw_native_rgb = _gray_to_rgb(nir_raw_native_vis)
        nir_split = _stack_with_separator([nir_up_rgb, nir_sr_rgb])
        nir_split_three = _stack_with_separator([nir_raw_rgb, nir_up_rgb, nir_sr_rgb])

        ndvi_raw = _ndvi_from_rgbnir(lr_rgb4_raw_nearest)
        ndvi_up = _ndvi_from_rgbnir(lr_rgb4_up_crop)
        ndvi_sr = _ndvi_from_rgbnir(sr_rgb4_crop)
        ndvi_raw_native = _ndvi_from_rgbnir(
            np.concatenate([lr_raw_native, lr_nir_raw_native[..., None]], axis=2)
        )
        ndvi_raw_native_rgb = _ndvi_to_rgb(ndvi_raw_native)
        ndvi_raw_rgb = _ndvi_to_rgb(ndvi_raw)
        ndvi_up_rgb = _ndvi_to_rgb(ndvi_up)
        ndvi_sr_rgb = _ndvi_to_rgb(ndvi_sr)
        ndvi_split = _stack_with_separator([ndvi_up_rgb, ndvi_sr_rgb])
        ndvi_split_three = _stack_with_separator([ndvi_raw_rgb, ndvi_up_rgb, ndvi_sr_rgb])

        Image.fromarray(_to_u8_from_float(nir_raw_native_rgb)).save(os.path.join(args.out_dir, "nir_raw_native.png"))
        Image.fromarray(_to_u8_from_float(nir_raw_rgb)).save(os.path.join(args.out_dir, "nir_raw.png"))
        Image.fromarray(_to_u8_from_float(nir_up_rgb)).save(os.path.join(args.out_dir, "nir_up.png"))
        Image.fromarray(_to_u8_from_float(nir_sr_rgb)).save(os.path.join(args.out_dir, "nir_sr.png"))
        Image.fromarray(_to_u8_from_float(nir_split)).save(os.path.join(args.out_dir, "compare_nir.png"))
        Image.fromarray(_to_u8_from_float(nir_split_three)).save(
            os.path.join(args.out_dir, "compare_nir_raw_nir_up_nir_sr.png")
        )

        Image.fromarray(_to_u8_from_float(ndvi_raw_native_rgb)).save(os.path.join(args.out_dir, "ndvi_raw_native.png"))
        Image.fromarray(_to_u8_from_float(ndvi_raw_rgb)).save(os.path.join(args.out_dir, "ndvi_raw.png"))
        Image.fromarray(_to_u8_from_float(ndvi_up_rgb)).save(os.path.join(args.out_dir, "ndvi_up.png"))
        Image.fromarray(_to_u8_from_float(ndvi_sr_rgb)).save(os.path.join(args.out_dir, "ndvi_sr.png"))
        Image.fromarray(_to_u8_from_float(ndvi_split)).save(os.path.join(args.out_dir, "compare_ndvi.png"))
        Image.fromarray(_to_u8_from_float(ndvi_split_three)).save(
            os.path.join(args.out_dir, "compare_ndvi_raw_ndvi_up_ndvi_sr.png")
        )

    print(f"Saved RGB test images to: {args.out_dir}")
    print(" - lr_rgb_raw_native.png")
    print(" - lr_rgb_raw.png")
    print(" - lr_rgb_up.png")
    print(" - sr_rgb.png")
    print(" - compare_lr_sr_rgb.png")
    print(" - compare_lr_raw_lr_up_sr_rgb.png")
    if have_science_bands:
        print(" - nir_raw_native.png")
        print(" - nir_raw.png")
        print(" - nir_up.png")
        print(" - nir_sr.png")
        print(" - compare_nir.png")
        print(" - compare_nir_raw_nir_up_nir_sr.png")
        print(" - ndvi_raw_native.png")
        print(" - ndvi_raw.png")
        print(" - ndvi_up.png")
        print(" - ndvi_sr.png")
        print(" - compare_ndvi.png")
        print(" - compare_ndvi_raw_ndvi_up_ndvi_sr.png")


if __name__ == "__main__":
    main()
