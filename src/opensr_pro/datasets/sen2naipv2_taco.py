import numpy as np
import rasterio as rio
import torch
from torch.utils.data import Dataset
import tacoreader

BAND_ORDER = [0, 1, 2, 3]  # B04,B03,B02,B08 (R,G,B,NIR)


class SEN2NAIPv2Taco(Dataset):
    """
    Read SEN2NAIPv2 via tacoreader.
      - item.read(0) = LR path (S2 / S2-like)
      - item.read(1) = HR path (NAIP / harmonized HR)
    Crops HR and corresponding LR. When deterministic=True, each index maps to
    a fixed crop (seed + idx) so cached SR_base aligns with training.
    """

    def __init__(
        self,
        taco_id: str = "tacofoundation:sen2naipv2-crosssensor",
        hr_crop: int = 512,
        scale: int = 4,
        max_items: int | None = None,
        normalize_lr: float = 3000.0,
        normalize_hr: float = 255.0,
        seed: int = 123,
        deterministic: bool = True,
        random_flip: bool = True,
        random_rotate: bool = True,
        clamp: bool = True,
        return_hr: bool = True,
        band_order: list[int] | None = None,
    ):
        self.ds = tacoreader.load(taco_id)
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
        self.band_order = band_order if band_order is not None else BAND_ORDER
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.ds)
        return n if self.max_items is None else min(n, self.max_items)

    def _read_window(self, path: str, x: int, y: int, w: int, h: int):
        with rio.open(path) as src:
            arr = src.read(window=rio.windows.Window(x, y, w, h))
        return arr

    def _sample_coords(self, idx: int, height: int, width: int):
        if self.deterministic:
            rng = np.random.default_rng(self.seed + idx)
        else:
            rng = self._rng
        max_x = max(1, width - self.hr_crop + 1)
        max_y = max(1, height - self.hr_crop + 1)
        x = int(rng.integers(0, max_x))
        y = int(rng.integers(0, max_y))
        return x, y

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
        item = self.ds.read(idx)
        lr_path = item.read(0)
        hr_path = item.read(1)

        with rio.open(hr_path) as hr_src:
            height, width = hr_src.height, hr_src.width

        x, y = self._sample_coords(idx, height, width)
        lx = x // self.scale
        ly = y // self.scale

        hr = None
        lr = self._read_window(lr_path, lx, ly, self.lr_crop, self.lr_crop).astype(np.float32)

        lr = lr[self.band_order]

        if self.return_hr:
            hr = self._read_window(hr_path, x, y, self.hr_crop, self.hr_crop).astype(np.float32)
            hr = hr[self.band_order]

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
