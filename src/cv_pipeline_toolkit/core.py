"""Core image representation helpers.

Images are nested Python lists so the whole toolkit runs on the standard
library alone:

* grayscale: ``image[y][x]`` is a number (conventionally 0-255)
* RGB:       ``image[y][x]`` is a 3-element list/tuple of numbers

No NumPy, OpenCV, or Pillow is required anywhere in the core.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

Pixel = Union[float, Sequence[float]]
Image = List[List[Pixel]]


def shape(image: Image) -> Tuple[int, int, int]:
    """Return ``(height, width, channels)`` after validating *image*.

    Raises:
        ValueError: if the image is empty, ragged, or mixes pixel types.
    """
    if not isinstance(image, list) or not image:
        raise ValueError("image must be a non-empty list of rows")
    if not isinstance(image[0], list) or not image[0]:
        raise ValueError("image rows must be non-empty lists")

    width = len(image[0])
    first = image[0][0]
    channels = 3 if isinstance(first, (list, tuple)) else 1
    if channels == 3 and len(first) != 3:  # type: ignore[arg-type]
        raise ValueError("RGB pixels must have exactly 3 channels")

    for row in image:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("image rows must all have the same width")
        for pixel in row:
            if channels == 1:
                if isinstance(pixel, (list, tuple)) or not isinstance(pixel, (int, float)):
                    raise ValueError("grayscale pixels must be numbers")
            else:
                if (
                    not isinstance(pixel, (list, tuple))
                    or len(pixel) != 3
                    or not all(isinstance(c, (int, float)) for c in pixel)
                ):
                    raise ValueError("RGB pixels must be 3 numbers")
    return len(image), width, channels


def clamp(value: float, low: float = 0.0, high: float = 255.0) -> float:
    """Clamp *value* into ``[low, high]``."""
    return max(low, min(high, float(value)))


def copy_image(image: Image) -> Image:
    """Return a deep copy with every value converted to ``float``."""
    _, _, channels = shape(image)
    if channels == 1:
        return [[float(p) for p in row] for row in image]  # type: ignore[arg-type]
    return [[[float(c) for c in p] for p in row] for row in image]  # type: ignore[union-attr]


def to_grayscale(image: Image) -> List[List[float]]:
    """Convert an image to grayscale floats (ITU-R BT.601 luma weights)."""
    _, _, channels = shape(image)
    if channels == 1:
        return [[float(p) for p in row] for row in image]  # type: ignore[arg-type]
    return [
        [0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] for p in row]  # type: ignore[index]
        for row in image
    ]


def iter_values(image: Image) -> List[float]:
    """Return every channel value in *image* as a flat list of floats."""
    _, _, channels = shape(image)
    if channels == 1:
        return [float(p) for row in image for p in row]  # type: ignore[arg-type]
    return [float(c) for row in image for p in row for c in p]  # type: ignore[union-attr]
