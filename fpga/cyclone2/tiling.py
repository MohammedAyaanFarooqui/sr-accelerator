import numpy as np

MARGIN = 4      # receptive-field radius in low-res pixels: 2 (5x5) + 1 + 1 (3x3 layers)


def tile_origins(n, tile):
    """Start positions of the tiles along one axis of length n."""
    assert n >= tile, "the image is smaller than one tile"
    step = tile - 2 * MARGIN
    origins = [0]
    while origins[-1] + tile < n:
        origins.append(min(origins[-1] + step, n - tile))   # the last tile is pulled back to the edge
    return origins


def valid_range(origin, n, tile):
    """Low-res interval [lo, hi) of this tile whose results equal the whole-image results."""
    lo = 0 if origin == 0 else origin + MARGIN
    hi = n if origin + tile == n else origin + tile - MARGIN
    return lo, hi


def tile_jobs(h, w, tile):
    """Yield (oy, ox, y0, y1, x0, x1): a tile's origin and the low-res region it is responsible for."""
    for oy in tile_origins(h, tile):
        for ox in tile_origins(w, tile):
            y0, y1 = valid_range(oy, h, tile)
            x0, x1 = valid_range(ox, w, tile)
            yield oy, ox, y0, y1, x0, x1


def place(out, count, res, job, scale=2):
    """Copy the valid part of a tile's high-res result into the full output and count the coverage."""
    oy, ox, y0, y1, x0, x1 = job
    out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
        res[(y0 - oy) * scale:(y1 - oy) * scale, (x0 - ox) * scale:(x1 - ox) * scale]
    count[y0 * scale:y1 * scale, x0 * scale:x1 * scale] += 1


def stitch(lr, tile, upscale_tile, scale=2):
    """Upscale a whole low-res image tile by tile with the function upscale_tile."""
    h, w = lr.shape
    out = np.full((h * scale, w * scale), -1, dtype=np.int64)
    count = np.zeros((h * scale, w * scale), dtype=np.int64)
    for job in tile_jobs(h, w, tile):
        oy, ox = job[0], job[1]
        place(out, count, upscale_tile(lr[oy:oy + tile, ox:ox + tile]), job, scale)
    return out, count