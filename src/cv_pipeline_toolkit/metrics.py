"""Image quality metrics computed in pure Python.

Blur is estimated with the variance of the Laplacian response — a
well-known heuristic: sharp images contain strong edges and therefore a
high-variance Laplacian, while blurred images produce weak responses.
It is a relative indicator, not an absolute sharpness measure; compare
values only across similar content and scales.
"""

from __future__ import annotations

import math
from typing import Dict

from .core import Image, iter_values, shape, to_grayscale


def brightness(image: Image) -> float:
    """Mean intensity over all pixels/channels."""
    values = iter_values(image)
    return sum(values) / len(values)


def contrast_rms(image: Image) -> float:
    """RMS contrast: the standard deviation of intensities."""
    values = iter_values(image)
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def laplacian_variance(image: Image) -> float:
    """Variance of the 3x3 Laplacian response (blur estimate).

    Computed on the grayscale conversion over interior pixels only.
    Images smaller than 3x3 have no interior and return ``0.0``.
    Higher means sharper; lower means blurrier.
    """
    gray = to_grayscale(image)
    height, width = len(gray), len(gray[0])
    if height < 3 or width < 3:
        return 0.0
    responses = []
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            responses.append(
                gray[y - 1][x] + gray[y + 1][x] + gray[y][x - 1] + gray[y][x + 1]
                - 4.0 * gray[y][x]
            )
    mean = sum(responses) / len(responses)
    return sum((r - mean) ** 2 for r in responses) / len(responses)


def is_blurry(image: Image, threshold: float = 100.0) -> bool:
    """Heuristic blur flag: Laplacian variance below *threshold*.

    The default threshold (100) is a common rule of thumb for 0-255
    natural images; tune it for your own data.
    """
    return laplacian_variance(image) < threshold


def analyze_quality(image: Image) -> Dict[str, float]:
    """Return a flat dict of quality metrics for *image*."""
    height, width, channels = shape(image)
    values = iter_values(image)
    return {
        "height": float(height),
        "width": float(width),
        "channels": float(channels),
        "brightness": brightness(image),
        "contrast_rms": contrast_rms(image),
        "blur_laplacian_variance": laplacian_variance(image),
        "min_value": min(values),
        "max_value": max(values),
    }
