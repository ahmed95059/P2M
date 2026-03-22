import csv
import os

import numpy as np
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.windows import Window, bounds as window_bounds, from_bounds
import torch
from torch.utils.data import Dataset

DEFAULT_LR_BAND_ORDER = [3, 2, 1, 7]  # Assumes standard Sentinel-2 ordering in L2A_data.tiff
DEFAULT_HR_BAND_ORDER = [0, 1, 2, 3]  # 4-band WorldStrat HR product => R,G,B,NIR


class WorldStratManifest(Dataset):
    """
    Manifest-driven WorldStrat dataset.

    Each row points to one HR Airbus/Pleiades image and one LR Sentinel-2
    revisit. The manifest can reference regular files or `/vsizip/...` URIs.

    Unlike the SEN2NAIP loader, WorldStrat is not natively aligned to an exact
    integer x4 ratio. We therefore sample the crop in LR space, map it to the
    corresponding HR geospatial window, then resample that HR window to the
    requested `hr_crop`. This lets us train a fixed x4 model from the native
    WorldStrat imagery without assuming a false pixel ratio.
    """

    def __init__(
        self,
        manifest_path: str,
        split: str | None = None,
        hr_crop: int = 512,
        scale: int = 4,
        max_items: int | None = None,
        normalize_lr: float = 10000.0,
        normalize_hr: float = 10000.0,
        seed: int = 123,
        deterministic: bool = True,
        random_flip: bool = True,
        random_rotate: bool = True,
        clamp: bool = True,
        return_hr: bool = True,
        lr_band_order: list[int] | None = None,
        hr_band_order: list[int] | None = None,
        root_dir: str | None = None,
    ):
        self.manifest_path = manifest_path
        self.split = split
        self.hr_crop = hr_crop
        self.scale = scale
        self.lr_crop = hr_crop // scale
        self.max_items = max_items
        self.normalize_lr = normalize_lr
        self.normalize_hr = normalize_hr
        self.seed = seed
        self.deterministic = deterministic
        self.random_flip = random_flip
        self.random_rotate = random_rotate
        self.clamp = clamp
        self.return_hr = return_hr
        self.lr_band_order = lr_band_order if lr_band_order is not None else DEFAULT_LR_BAND_ORDER
        self.hr_band_order = hr_band_order if hr_band_order is not None else DEFAULT_HR_BAND_ORDER
        self.root_dir = root_dir
        self._rng = np.random.default_rng(seed)
        self.records = self._load_records()

    def _load_records(self):
        records = []
        with open(self.manifest_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_split = (row.get("split") or "").strip()
                if self.split is not None and row_split != self.split:
                    continue
                row["lr_path"] = self._resolve_path(row.get("lr_path", ""))
                row["hr_path"] = self._resolve_path(row.get("hr_path", ""))
                records.append(row)
        if self.max_items is not None:
            records = records[: self.max_items]
        if not records:
            raise ValueError(f"No records found in {self.manifest_path} for split={self.split!r}")
        return records

    def _resolve_path(self, raw_path: str):
        raw_path = (raw_path or "").strip()
        if not raw_path:
            return raw_path
        if raw_path.startswith("/vsizip/"):
            return raw_path
        if os.path.isabs(raw_path):
            return raw_path
        base = self.root_dir if self.root_dir else os.path.dirname(os.path.abspath(self.manifest_path))
        return os.path.normpath(os.path.join(base, raw_path))

    def __len__(self):
        return len(self.records)

    def _sample_coords(self, idx: int, height: int, width: int, crop_h: int, crop_w: int):
        if self.deterministic:
            rng = np.random.default_rng(self.seed + idx)
        else:
            rng = self._rng
        max_x = max(1, width - crop_w + 1)
        max_y = max(1, height - crop_h + 1)
        x = int(rng.integers(0, max_x))
        y = int(rng.integers(0, max_y))
        return x, y

    def _read_window(self, src, band_order, window, *, out_shape=None, resampling=Resampling.nearest):
        indexes = [band + 1 for band in band_order]
        return src.read(
            indexes=indexes,
            window=window,
            out_shape=out_shape,
            resampling=resampling,
            boundless=True,
            fill_value=0,
        )

    def _matching_hr_window(self, lr_src, hr_src, lr_window: Window):
        if lr_src.crs and hr_src.crs and lr_src.crs == hr_src.crs:
            try:
                left, bottom, right, top = window_bounds(lr_window, lr_src.transform)
                hr_window = from_bounds(left, bottom, right, top, transform=hr_src.transform)
                if hr_window.width > 0 and hr_window.height > 0:
                    return hr_window
            except Exception:
                pass

        # Fallback when georeferencing is missing or incompatible.
        x_ratio = hr_src.width / max(lr_src.width, 1)
        y_ratio = hr_src.height / max(lr_src.height, 1)
        return Window(
            col_off=lr_window.col_off * x_ratio,
            row_off=lr_window.row_off * y_ratio,
            width=lr_window.width * x_ratio,
            height=lr_window.height * y_ratio,
        )

    def _maybe_augment(self, lr: np.ndarray, hr: np.ndarray | None, idx: int):
        if not (self.random_flip or self.random_rotate):
            return lr, hr

        if self.deterministic:
            rng = np.random.default_rng(self.seed + idx + 999)
        else:
            rng = self._rng

        if self.random_flip:
            if rng.random() < 0.5:
                lr = lr[:, :, ::-1]
                if hr is not None:
                    hr = hr[:, :, ::-1]
            if rng.random() < 0.5:
                lr = lr[:, ::-1, :]
                if hr is not None:
                    hr = hr[:, ::-1, :]

        if self.random_rotate:
            k = int(rng.integers(0, 4))
            if k:
                lr = np.rot90(lr, k, axes=(1, 2))
                if hr is not None:
                    hr = np.rot90(hr, k, axes=(1, 2))
        return lr, hr

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        lr_path = rec["lr_path"]
        hr_path = rec["hr_path"]

        with rio.open(lr_path) as lr_src:
            lx, ly = self._sample_coords(idx, lr_src.height, lr_src.width, self.lr_crop, self.lr_crop)
            lr_window = Window(lx, ly, self.lr_crop, self.lr_crop)
            lr = self._read_window(lr_src, self.lr_band_order, lr_window).astype(np.float32)

            hr = None
            if self.return_hr:
                with rio.open(hr_path) as hr_src:
                    hr_window = self._matching_hr_window(lr_src, hr_src, lr_window)
                    hr = self._read_window(
                        hr_src,
                        self.hr_band_order,
                        hr_window,
                        out_shape=(len(self.hr_band_order), self.hr_crop, self.hr_crop),
                        resampling=Resampling.bilinear,
                    ).astype(np.float32)

        lr, hr = self._maybe_augment(lr, hr, idx)
        lr = np.ascontiguousarray(lr)
        if hr is not None:
            hr = np.ascontiguousarray(hr)

        lr = lr / self.normalize_lr
        if hr is not None:
            hr = hr / self.normalize_hr

        lr = torch.from_numpy(lr)
        if hr is not None:
            hr = torch.from_numpy(hr)
        if self.clamp:
            lr = lr.clamp(0.0, 1.0)
            if hr is not None:
                hr = hr.clamp(0.0, 1.0)
        if not self.return_hr:
            return lr
        return lr, hr
