import argparse
import os

import numpy as np
from PIL import Image
import mercantile
from rio_tiler.io import COGReader
from rasterio.warp import transform_bounds
import rasterio as rio
from tqdm import tqdm


def parse_zoom(s: str):
    if "-" in s:
        zmin, zmax = s.split("-", 1)
        return int(zmin), int(zmax)
    z = int(s)
    return z, z


def get_geo_bounds(path: str):
    with rio.open(path) as src:
        if src.crs is None:
            raise RuntimeError("Dataset has no CRS")
        return transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Input COG/GeoTIFF")
    parser.add_argument("--out", required=True, help="Output tiles folder")
    parser.add_argument("--zoom", default="12-17", help="Zoom or range, e.g. 12-17")
    parser.add_argument("--scale", type=float, default=10000.0, help="Value scale for uint16->uint8")
    parser.add_argument("--tilesize", type=int, default=256)
    args = parser.parse_args()

    zmin, zmax = parse_zoom(args.zoom)
    os.makedirs(args.out, exist_ok=True)

    with COGReader(args.src) as cog:
        try:
            bounds = cog.geographic_bounds
        except Exception:
            bounds = get_geo_bounds(args.src)

        minx, miny, maxx, maxy = bounds

        for z in range(zmin, zmax + 1):
            tiles = list(mercantile.tiles(minx, miny, maxx, maxy, z))
            for tile in tqdm(tiles, desc=f"z{z}"):
                try:
                    img = cog.tile(tile.x, tile.y, tile.z, tilesize=args.tilesize)
                except Exception:
                    # Skip tiles slightly outside bounds
                    continue
                data = img.data
                mask = img.mask

                if data.shape[0] >= 3:
                    rgb = data[:3]
                else:
                    rgb = np.repeat(data, 3, axis=0)

                if args.scale and args.scale > 0:
                    rgb = np.clip(rgb * (255.0 / args.scale), 0, 255).astype(np.uint8)
                elif rgb.dtype != np.uint8:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

                if mask is not None:
                    alpha = (mask > 0).astype(np.uint8) * 255
                    rgba = np.concatenate([rgb, alpha[None, :, :]], axis=0)
                    out_img = Image.fromarray(rgba.transpose(1, 2, 0), mode="RGBA")
                else:
                    out_img = Image.fromarray(rgb.transpose(1, 2, 0), mode="RGB")

                out_path = os.path.join(args.out, str(z), str(tile.x))
                os.makedirs(out_path, exist_ok=True)
                out_img.save(os.path.join(out_path, f"{tile.y}.png"))

    print(f"Tiles written to {args.out}")


if __name__ == "__main__":
    main()
