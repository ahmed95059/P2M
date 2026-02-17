import os


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def read_meta(cache_dir: str):
    meta_path = os.path.join(cache_dir, "meta.txt")
    meta = {}
    if not os.path.exists(meta_path):
        return meta
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, val = line.split("=", 1)
            meta[key.strip()] = val.strip()
    return meta
