"""End-to-end demo on synthetic data. Run from the repo root:

    python examples/demo.py

Works without installing the package (adds ``src/`` to ``sys.path`` if the
import fails) and uses no third-party dependencies.
"""

import sys
from pathlib import Path

try:
    import cv_pipeline_toolkit  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cv_pipeline_toolkit import (  # noqa: E402
    analyze_quality,
    apply_augmentations,
    clahe_like,
    make_synthetic_image,
    normalize,
    resize,
    shape,
)


def main() -> None:
    # Synthetic low-contrast gradient (generated here, not a real photo).
    image = make_synthetic_image(32, 32, "low_contrast")
    print("synthetic input :", analyze_quality(image))

    enhanced = clahe_like(image, tile_size=8, clip_limit=2.0)
    print("after CLAHE-like:", analyze_quality(enhanced))

    small = resize(enhanced, 16, 16, method="bilinear")
    print("resized shape   :", shape(small))

    normalized = normalize(small, method="minmax")
    flat = [v for row in normalized for v in row]
    print(f"normalized range: {min(flat):.2f} .. {max(flat):.2f}")

    augmented = apply_augmentations(image, flip_h=True, rotate_k=1, brightness=10.0)
    print("augmented shape :", shape(augmented))


if __name__ == "__main__":
    main()
