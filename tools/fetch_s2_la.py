import argparse
import os

import numpy as np
import rasterio as rio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds, transform as window_transform
from pystac_client import Client
import planetary_computer as pc


def parse_bbox(s: str):
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be 'minx,miny,maxx,maxy'")
    return parts


def pick_item(items):
    items = list(items)
    if not items:
        raise RuntimeError("No items found for given search")
    items.sort(key=lambda it: float(it.properties.get("eo:cloud_cover", 100.0)))
    return items[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bbox",
        default="-118.55,33.90,-118.15,34.12",
        help="WGS84 bbox minx,miny,maxx,maxy (default: LA core)",
    )
    parser.add_argument(
        "--datetime",
        default="2024-01-01/2024-12-31",
        help="ISO datetime or range, e.g. 2024-06-01/2024-09-30",
    )
    parser.add_argument("--cloud_lt", type=float, default=5.0)
    parser.add_argument("--out", default="data/la_s2_l2a_rgbnir.tif")
    parser.add_argument("--collection", default="sentinel-2-l2a")
    parser.add_argument("--stac", default="https://planetarycomputer.microsoft.com/api/stac/v1")
    args = parser.parse_args()

    bbox = parse_bbox(args.bbox)

    catalog = Client.open(args.stac, modifier=pc.sign_inplace)
    search = catalog.search(
        collections=[args.collection],
        bbox=bbox,
        datetime=args.datetime,
        query={"eo:cloud_cover": {"lt": args.cloud_lt}},
    )

    item = pick_item(search.get_items())
    assets = item.assets

    # Order: R,G,B,NIR
    band_keys = ["B04", "B03", "B02", "B08"]

    arrays = []
    profile = None
    out_transform = None

    for key in band_keys:
        if key not in assets:
            raise KeyError(f"Asset {key} not found in item {item.id}")
        href = assets[key].href
        with rio.open(href) as src:
            b = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
            win = from_bounds(*b, transform=src.transform)
            win = win.round_offsets().round_lengths()
            data = src.read(1, window=win, boundless=True, fill_value=0)
            arrays.append(data)
            if profile is None:
                profile = src.profile.copy()
                out_transform = window_transform(win, src.transform)

    out = np.stack(arrays, axis=0)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    profile.update(
        {
            "height": out.shape[1],
            "width": out.shape[2],
            "count": out.shape[0],
            "transform": out_transform,
            "driver": "GTiff",
        }
    )

    with rio.open(args.out, "w", **profile) as dst:
        dst.write(out)

    print(f"Saved {args.out} from item {item.id} (cloud={item.properties.get('eo:cloud_cover')})")


if __name__ == "__main__":
    main()
