"""Contrast enhancement.

:func:`clahe_like` is an honest pure-Python approximation of CLAHE
(Contrast Limited Adaptive Histogram Equalization): the image is split
into tiles, each tile's 256-bin histogram is clipped and redistributed,
a CDF mapping is built per tile, and neighbouring tile mappings are
bilinearly blended per pixel. It is *not* a bit-exact port of OpenCV's
``cv2.createCLAHE`` — tile geometry and redistribution details differ —
but it implements the same core idea and behaves similarly on
low-contrast input. Input is assumed to be in the 0-255 range.
"""

from __future__ import annotations

from typing import List, Tuple

from .core import Image, clamp, shape

_BINS = 256


def _tile_mapping(tile_values: List[int], clip_limit: float) -> List[float]:
    """Build a clipped-histogram CDF mapping for one tile."""
    total = len(tile_values)
    hist = [0] * _BINS
    for v in tile_values:
        hist[v] += 1
    if sum(1 for count in hist if count) == 1:
        # Constant tile: leave it untouched rather than letting clipping
        # and redistribution invent a brightness shift.
        return [float(i) for i in range(_BINS)]

    # Clip bins above clip_limit * (average bin count), redistribute excess.
    clip_count = max(1, int(clip_limit * total / _BINS))
    excess = sum(max(0, count - clip_count) for count in hist)
    hist = [min(count, clip_count) for count in hist]
    redistribute, remainder = divmod(excess, _BINS)
    hist = [count + redistribute for count in hist]
    # Spread the remainder evenly across bins; dumping it into the lowest
    # bins would skew the CDF and shift the whole tile's brightness.
    if remainder:
        step = _BINS / remainder
        for i in range(remainder):
            hist[int(i * step)] += 1

    cdf: List[int] = []
    running = 0
    for count in hist:
        running += count
        cdf.append(running)
    cdf_min = next((c for c in cdf if c > 0), 0)
    if total == cdf_min:  # constant tile: identity mapping
        return [float(i) for i in range(_BINS)]
    scale = 255.0 / (total - cdf_min)
    return [clamp((c - cdf_min) * scale) for c in cdf]


def _axis_weights(pos: int, centers: List[float]) -> List[Tuple[int, float]]:
    """Indices/weights of the (up to) two tile centres bracketing *pos*."""
    if len(centers) == 1 or pos <= centers[0]:
        return [(0, 1.0)]
    if pos >= centers[-1]:
        return [(len(centers) - 1, 1.0)]
    for i in range(len(centers) - 1):
        if centers[i] <= pos <= centers[i + 1]:
            span = centers[i + 1] - centers[i]
            w = 0.0 if span == 0 else (pos - centers[i]) / span
            return [(i, 1.0 - w), (i + 1, w)]
    return [(len(centers) - 1, 1.0)]  # unreachable, keeps type checkers calm


def _clahe_gray(gray: List[List[float]], tile_size: int, clip_limit: float) -> List[List[float]]:
    height, width = len(gray), len(gray[0])
    bins = [[int(clamp(round(v))) for v in row] for row in gray]

    tile_rows = list(range(0, height, tile_size))
    tile_cols = list(range(0, width, tile_size))
    mappings: List[List[List[float]]] = []
    for top in tile_rows:
        row_maps = []
        for left in tile_cols:
            values = [
                bins[y][x]
                for y in range(top, min(top + tile_size, height))
                for x in range(left, min(left + tile_size, width))
            ]
            row_maps.append(_tile_mapping(values, clip_limit))
        mappings.append(row_maps)

    y_centers = [top + (min(tile_size, height - top) - 1) / 2 for top in tile_rows]
    x_centers = [left + (min(tile_size, width - left) - 1) / 2 for left in tile_cols]

    out: List[List[float]] = []
    for y in range(height):
        y_weights = _axis_weights(y, y_centers)
        row: List[float] = []
        for x in range(width):
            value = 0.0
            for ty, wy in y_weights:
                for tx, wx in _axis_weights(x, x_centers):
                    value += wy * wx * mappings[ty][tx][bins[y][x]]
            row.append(clamp(value))
        out.append(row)
    return out


def clahe_like(image: Image, tile_size: int = 8, clip_limit: float = 2.0) -> Image:
    """Apply CLAHE-like local contrast enhancement (see module docstring).

    Args:
        tile_size: side length of the square tiles, in pixels.
        clip_limit: histogram clip threshold as a multiple of the average
            bin count; higher means stronger contrast.

    RGB images are enhanced per channel independently, which can shift
    colours slightly; convert to grayscale first if that matters.
    """
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive")
    height, width, channels = shape(image)
    if channels == 1:
        gray = [[float(p) for p in row] for row in image]  # type: ignore[arg-type]
        return _clahe_gray(gray, tile_size, clip_limit)  # type: ignore[return-value]
    planes = [
        _clahe_gray(
            [[float(row[x][c]) for x in range(width)] for row in image],  # type: ignore[index]
            tile_size,
            clip_limit,
        )
        for c in range(3)
    ]
    return [[[planes[c][y][x] for c in range(3)] for x in range(width)] for y in range(height)]


def equalize_histogram(image: Image) -> Image:
    """Global histogram equalization (single tile, clipping disabled)."""
    height, width, _ = shape(image)
    # A huge finite clip limit effectively disables histogram clipping.
    return clahe_like(image, tile_size=max(height, width), clip_limit=1e9)
