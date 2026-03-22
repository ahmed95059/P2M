import numpy as np
from omegaconf import OmegaConf

from .sen2naipv2_taco import SEN2NAIPv2Taco
from .worldstrat import WorldStratManifest


def _cfg_list(cfg, key: str, default=None):
    value = OmegaConf.select(cfg, key, default=default)
    if value is None:
        return None
    return list(value)


def build_dataset_from_config(cfg, *, return_hr: bool = True):
    data_type = OmegaConf.select(cfg, "type", default="sen2naipv2_taco")

    if data_type == "sen2naipv2_taco":
        return SEN2NAIPv2Taco(
            taco_id=cfg.taco_id,
            hr_crop=cfg.hr_crop,
            scale=cfg.scale,
            max_items=cfg.max_items,
            normalize_lr=cfg.normalize_lr,
            normalize_hr=cfg.normalize_hr,
            seed=cfg.seed,
            deterministic=cfg.deterministic,
            random_flip=cfg.random_flip,
            random_rotate=cfg.random_rotate,
            clamp=True,
            return_hr=return_hr,
            band_order=_cfg_list(cfg, "band_order", default=None),
        )

    if data_type == "worldstrat_manifest":
        band_order = _cfg_list(cfg, "band_order", default=None)
        lr_band_order = _cfg_list(cfg, "lr_band_order", default=band_order)
        hr_band_order = _cfg_list(cfg, "hr_band_order", default=band_order)
        return WorldStratManifest(
            manifest_path=cfg.manifest_path,
            split=OmegaConf.select(cfg, "split", default=None),
            hr_crop=cfg.hr_crop,
            scale=cfg.scale,
            max_items=cfg.max_items,
            normalize_lr=cfg.normalize_lr,
            normalize_hr=cfg.normalize_hr,
            seed=cfg.seed,
            deterministic=cfg.deterministic,
            random_flip=cfg.random_flip,
            random_rotate=cfg.random_rotate,
            clamp=True,
            return_hr=return_hr,
            lr_band_order=lr_band_order,
            hr_band_order=hr_band_order,
            root_dir=OmegaConf.select(cfg, "root_dir", default=None),
        )

    raise ValueError(f"Unsupported dataset type: {data_type}")


def split_indices_for_config(ds, cfg, seed: int):
    use_manifest_split = bool(OmegaConf.select(cfg, "use_manifest_split", default=False))
    if use_manifest_split and hasattr(ds, "records"):
        train_split = str(OmegaConf.select(cfg, "train_split", default="train"))
        val_split = str(OmegaConf.select(cfg, "val_split", default="val"))
        train_idx = np.array([i for i, rec in enumerate(ds.records) if (rec.get("split") or "").strip() == train_split])
        val_idx = np.array([i for i, rec in enumerate(ds.records) if (rec.get("split") or "").strip() == val_split])
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(
                f"Manifest split requested but no samples found for train={train_split!r} or val={val_split!r}"
            )
        return train_idx, val_idx

    n = len(ds)
    indices = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    split = int(n * (1.0 - cfg.val_ratio))
    return indices[:split], indices[split:]


__all__ = ["SEN2NAIPv2Taco", "WorldStratManifest", "build_dataset_from_config", "split_indices_for_config"]
