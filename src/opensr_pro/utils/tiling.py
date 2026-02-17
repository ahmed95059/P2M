import numpy as np


def compute_tiles(height: int, width: int, tile_h: int, tile_w: int, overlap_h: int, overlap_w: int):
    if tile_h <= 0 or tile_w <= 0:
        raise ValueError("tile size must be positive")
    if overlap_h >= tile_h or overlap_w >= tile_w:
        raise ValueError("overlap must be smaller than tile size")

    if height <= tile_h:
        ys = [0]
    else:
        stride_h = tile_h - overlap_h
        ys = list(range(0, height - tile_h + 1, stride_h))
        if ys[-1] != height - tile_h:
            ys.append(height - tile_h)

    if width <= tile_w:
        xs = [0]
    else:
        stride_w = tile_w - overlap_w
        xs = list(range(0, width - tile_w + 1, stride_w))
        if xs[-1] != width - tile_w:
            xs.append(width - tile_w)

    tiles = []
    for y in ys:
        for x in xs:
            tiles.append((y, x))
    return tiles


def _linear_ramp(n: int, overlap: int):
    w = np.ones(n, dtype=np.float32)
    if overlap <= 0:
        return w
    ramp = np.linspace(0.0, 1.0, overlap, endpoint=False, dtype=np.float32)
    w[:overlap] = ramp
    w[-overlap:] = ramp[::-1]
    return w


def make_weight(tile_h: int, tile_w: int, overlap_h: int, overlap_w: int):
    wy = _linear_ramp(tile_h, overlap_h)
    wx = _linear_ramp(tile_w, overlap_w)
    return wy[:, None] * wx[None, :]
