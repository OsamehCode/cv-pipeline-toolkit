"""Synthetic test/demo images — generated, never loaded from disk."""

from __future__ import annotations

import math
import random
from typing import List

PATTERNS = ("gradient", "checkerboard", "circle", "noise", "low_contrast")


def make_synthetic_image(
    height: int = 32,
    width: int = 32,
    pattern: str = "gradient",
    *,
    cell: int = 4,
    seed: int = 42,
) -> List[List[float]]:
    """Create a synthetic grayscale image (values in 0-255).

    Patterns:
        ``gradient``: horizontal ramp from 0 to 255.
        ``checkerboard``: alternating black/white squares of side *cell*.
        ``circle``: white filled circle on a black background.
        ``noise``: uniform random values, deterministic for a given *seed*.
        ``low_contrast``: a checkerboard-modulated gradient squeezed
            into roughly 115-145, useful for demonstrating contrast
            enhancement.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern: {pattern!r} (use one of {PATTERNS})")

    if pattern == "gradient":
        denom = max(1, width - 1)
        return [[255.0 * x / denom for x in range(width)] for _ in range(height)]
    if pattern == "low_contrast":
        denom = max(1, width - 1)
        return [
            [
                115.0 + 20.0 * x / denom
                + (10.0 if ((y // cell) + (x // cell)) % 2 else 0.0)
                for x in range(width)
            ]
            for y in range(height)
        ]
    if pattern == "checkerboard":
        if cell <= 0:
            raise ValueError("cell must be positive")
        return [
            [255.0 if ((y // cell) + (x // cell)) % 2 else 0.0 for x in range(width)]
            for y in range(height)
        ]
    if pattern == "circle":
        cy, cx = (height - 1) / 2, (width - 1) / 2
        radius = min(height, width) / 3
        return [
            [
                255.0 if math.hypot(y - cy, x - cx) <= radius else 0.0
                for x in range(width)
            ]
            for y in range(height)
        ]
    rng = random.Random(seed)
    return [[rng.uniform(0.0, 255.0) for _ in range(width)] for _ in range(height)]
