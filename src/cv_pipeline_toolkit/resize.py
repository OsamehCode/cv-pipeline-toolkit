"""Pure-Python image resizing (nearest-neighbour and bilinear)."""

from __future__ import annotations

from typing import List

from .core import Image, shape


def _check_target(new_height: int, new_width: int) -> None:
    if new_height <= 0 or new_width <= 0:
        raise ValueError("target height and width must be positive")


def resize_nearest(image: Image, new_height: int, new_width: int) -> Image:
    """Resize with nearest-neighbour sampling. Works for gray and RGB."""
    height, width, channels = shape(image)
    _check_target(new_height, new_width)
    out: Image = []
    for y in range(new_height):
        src_y = min(height - 1, int(y * height / new_height))
        row: List = []
        for x in range(new_width):
            src_x = min(width - 1, int(x * width / new_width))
            pixel = image[src_y][src_x]
            row.append([float(c) for c in pixel] if channels == 3 else float(pixel))  # type: ignore[union-attr,arg-type]
        out.append(row)
    return out


def _bilinear_at(gray: List[List[float]], src_y: float, src_x: float) -> float:
    height, width = len(gray), len(gray[0])
    y0 = max(0, min(height - 1, int(src_y // 1)))
    x0 = max(0, min(width - 1, int(src_x // 1)))
    y1 = min(height - 1, y0 + 1)
    x1 = min(width - 1, x0 + 1)
    wy = max(0.0, min(1.0, src_y - y0))
    wx = max(0.0, min(1.0, src_x - x0))
    top = gray[y0][x0] * (1 - wx) + gray[y0][x1] * wx
    bottom = gray[y1][x0] * (1 - wx) + gray[y1][x1] * wx
    return top * (1 - wy) + bottom * wy


def resize_bilinear(image: Image, new_height: int, new_width: int) -> Image:
    """Resize with bilinear interpolation (half-pixel centre convention).

    The source coordinate of destination pixel ``(y, x)`` is
    ``((y + 0.5) * H / new_H - 0.5, (x + 0.5) * W / new_W - 0.5)``,
    clamped to the image bounds — the same convention used by most
    mainstream libraries.
    """
    height, width, channels = shape(image)
    _check_target(new_height, new_width)

    # Split into per-channel planes so gray and RGB share one code path.
    if channels == 1:
        planes = [[[float(p) for p in row] for row in image]]  # type: ignore[arg-type]
    else:
        planes = [
            [[float(row[x][c]) for x in range(width)] for row in image]  # type: ignore[index]
            for c in range(3)
        ]

    resized_planes: List[List[List[float]]] = []
    for plane in planes:
        out_plane: List[List[float]] = []
        for y in range(new_height):
            src_y = (y + 0.5) * height / new_height - 0.5
            src_y = max(0.0, min(height - 1.0, src_y))
            row = []
            for x in range(new_width):
                src_x = (x + 0.5) * width / new_width - 0.5
                src_x = max(0.0, min(width - 1.0, src_x))
                row.append(_bilinear_at(plane, src_y, src_x))
            out_plane.append(row)
        resized_planes.append(out_plane)

    if channels == 1:
        return resized_planes[0]  # type: ignore[return-value]
    return [
        [[resized_planes[c][y][x] for c in range(3)] for x in range(new_width)]
        for y in range(new_height)
    ]


def resize(image: Image, new_height: int, new_width: int, method: str = "bilinear") -> Image:
    """Resize *image* to ``new_height`` x ``new_width``.

    Args:
        method: ``"nearest"`` or ``"bilinear"``.
    """
    if method == "nearest":
        return resize_nearest(image, new_height, new_width)
    if method == "bilinear":
        return resize_bilinear(image, new_height, new_width)
    raise ValueError(f"unknown resize method: {method!r} (use 'nearest' or 'bilinear')")
