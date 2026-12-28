"""Deterministic image augmentation transforms (pure Python)."""

from __future__ import annotations

import math
from typing import List

from .core import Image, clamp, copy_image, shape


def flip_horizontal(image: Image) -> Image:
    """Mirror left-right."""
    shape(image)
    return [list(reversed(copy_image([row])[0])) for row in image]


def flip_vertical(image: Image) -> Image:
    """Mirror top-bottom."""
    shape(image)
    return copy_image(list(reversed(image)))


def rotate90(image: Image, k: int = 1) -> Image:
    """Rotate by ``k * 90`` degrees clockwise (``k`` may be negative)."""
    height, width, channels = shape(image)
    result = copy_image(image)
    for _ in range(k % 4):
        h, w, _ = shape(result)
        rotated: Image = []
        for y in range(w):
            row: List = []
            for x in range(h):
                pixel = result[h - 1 - x][y]
                row.append(list(pixel) if channels == 3 else pixel)  # type: ignore[arg-type]
            rotated.append(row)
        result = rotated
    return result


def rotate(image: Image, angle_degrees: float, fill: float = 0.0) -> Image:
    """Rotate by an arbitrary angle (clockwise) with nearest sampling.

    The output keeps the input dimensions; corners that map outside the
    source are filled with *fill* (per channel for RGB).
    """
    height, width, channels = shape(image)
    theta = math.radians(angle_degrees)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    cy, cx = (height - 1) / 2, (width - 1) / 2
    fill_pixel = [float(fill)] * 3 if channels == 3 else float(fill)

    out: Image = []
    for y in range(height):
        row: List = []
        for x in range(width):
            dy, dx = y - cy, x - cx
            # Inverse rotation (counter-clockwise) to find the source pixel.
            src_x = cx + dx * cos_t + dy * sin_t
            src_y = cy - dx * sin_t + dy * cos_t
            ix, iy = round(src_x), round(src_y)
            if 0 <= iy < height and 0 <= ix < width:
                pixel = image[iy][ix]
                row.append([float(c) for c in pixel] if channels == 3 else float(pixel))  # type: ignore[union-attr,arg-type]
            else:
                row.append(list(fill_pixel) if channels == 3 else fill_pixel)  # type: ignore[arg-type]
        out.append(row)
    return out


def crop(image: Image, top: int, left: int, height: int, width: int) -> Image:
    """Crop a ``height`` x ``width`` window starting at ``(top, left)``."""
    img_h, img_w, _ = shape(image)
    if top < 0 or left < 0 or height <= 0 or width <= 0:
        raise ValueError("crop origin must be >= 0 and size must be positive")
    if top + height > img_h or left + width > img_w:
        raise ValueError(
            f"crop window ({top}, {left}, {height}, {width}) exceeds "
            f"image size ({img_h}, {img_w})"
        )
    return copy_image([row[left:left + width] for row in image[top:top + height]])


def center_crop(image: Image, height: int, width: int) -> Image:
    """Crop the centred ``height`` x ``width`` window."""
    img_h, img_w, _ = shape(image)
    if height > img_h or width > img_w:
        raise ValueError("center_crop size must not exceed image size")
    return crop(image, (img_h - height) // 2, (img_w - width) // 2, height, width)


def adjust_brightness_contrast(
    image: Image, brightness: float = 0.0, contrast: float = 1.0
) -> Image:
    """Apply ``out = clamp((in - 128) * contrast + 128 + brightness)``.

    Assumes 0-255 input; output is clamped to 0-255.
    """
    _, _, channels = shape(image)

    def adjust(v: float) -> float:
        return clamp((v - 128.0) * contrast + 128.0 + brightness)

    if channels == 1:
        return [[adjust(float(p)) for p in row] for row in image]  # type: ignore[arg-type]
    return [[[adjust(float(c)) for c in p] for p in row] for row in image]  # type: ignore[union-attr]


def apply_augmentations(
    image: Image,
    *,
    flip_h: bool = False,
    flip_v: bool = False,
    rotate_k: int = 0,
    brightness: float = 0.0,
    contrast: float = 1.0,
) -> Image:
    """Compose the common augmentations in a fixed, documented order.

    Order: flip horizontal, flip vertical, rotate90, brightness/contrast.
    """
    result = copy_image(image)
    if flip_h:
        result = flip_horizontal(result)
    if flip_v:
        result = flip_vertical(result)
    if rotate_k % 4:
        result = rotate90(result, rotate_k)
    if brightness != 0.0 or contrast != 1.0:
        result = adjust_brightness_contrast(result, brightness, contrast)
    return result
