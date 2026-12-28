"""Intensity normalization for nested-list images."""

from __future__ import annotations

import math
from typing import Callable

from .core import Image, iter_values, shape


def _map(image: Image, fn: Callable[[float], float]) -> Image:
    _, _, channels = shape(image)
    if channels == 1:
        return [[fn(float(p)) for p in row] for row in image]  # type: ignore[arg-type]
    return [[[fn(float(c)) for c in p] for p in row] for row in image]  # type: ignore[union-attr]


def normalize(image: Image, method: str = "minmax") -> Image:
    """Normalize intensities. Statistics are computed over all channels.

    Methods:
        ``"minmax"``: scale so the minimum becomes 0.0 and maximum 1.0.
            A constant image becomes all zeros.
        ``"unit"``: divide by 255, assuming 0-255 input.
        ``"zscore"``: subtract the mean and divide by the standard
            deviation. A constant image becomes all zeros.
    """
    values = iter_values(image)
    if method == "unit":
        return _map(image, lambda v: v / 255.0)
    if method == "minmax":
        low, high = min(values), max(values)
        span = high - low
        if span == 0:
            return _map(image, lambda v: 0.0)
        return _map(image, lambda v: (v - low) / span)
    if method == "zscore":
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        std = math.sqrt(variance)
        if std == 0:
            return _map(image, lambda v: 0.0)
        return _map(image, lambda v: (v - mean) / std)
    raise ValueError(f"unknown normalize method: {method!r} (use 'minmax', 'unit', or 'zscore')")
