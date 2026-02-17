import argparse
import os

import numpy as np
from PIL import Image
import rasterio as rio
from rasterio.enums import Resampling


def _to_u8(arr: np.ndarray, scale: float) -> np.ndarray:
    arr = np.clip(arr / scale, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8).transpose(1, 2, 0)


def _crop_center(img: np.ndarray, size: int, cx: int | None, cy: int | None) -> np.ndarray:
    h, w = img.shape[:2]
    if size <= 0 or size > min(h, w):
        return img
    cxx = w // 2 if cx is None else int(cx)
    cyy = h // 2 if cy is None else int(cy)
    x0 = max(0, min(cxx - size // 2, w - size))
    y0 = max(0, min(cyy - size // 2, h - size))
    return img[y0 : y0 + size, x0 : x0 + size]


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
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    resampling = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }[args.resampling]

    with rio.open(args.sr) as sr_ds:
        sr_h, sr_w = sr_ds.height, sr_ds.width
        sr_rgb = sr_ds.read(indexes=[1, 2, 3]).astype(np.float32)

    with rio.open(args.lr) as lr_ds:
        lr_rgb_up = lr_ds.read(
            indexes=[1, 2, 3],
            out_shape=(3, sr_h, sr_w),
            resampling=resampling,
        ).astype(np.float32)

    lr_img = _to_u8(lr_rgb_up, args.scale_lr)
    sr_img = _to_u8(sr_rgb, args.scale_sr)

    lr_img = _crop_center(lr_img, args.crop, args.x, args.y)
    sr_img = _crop_center(sr_img, args.crop, args.x, args.y)

    # Keep same extent if crop clamped differently by image size.
    h = min(lr_img.shape[0], sr_img.shape[0])
    w = min(lr_img.shape[1], sr_img.shape[1])
    lr_img = lr_img[:h, :w]
    sr_img = sr_img[:h, :w]

    split = np.concatenate([lr_img, sr_img], axis=1)
    split[:, w - 1 : w + 1, :] = 255

    Image.fromarray(lr_img).save(os.path.join(args.out_dir, "lr_rgb_up.png"))
    Image.fromarray(sr_img).save(os.path.join(args.out_dir, "sr_rgb.png"))
    Image.fromarray(split).save(os.path.join(args.out_dir, "compare_lr_sr_rgb.png"))

    print(f"Saved RGB test images to: {args.out_dir}")
    print(" - lr_rgb_up.png")
    print(" - sr_rgb.png")
    print(" - compare_lr_sr_rgb.png")


if __name__ == "__main__":
    main()
