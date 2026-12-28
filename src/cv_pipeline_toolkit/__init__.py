"""cv-pipeline-toolkit: pure-Python computer-vision pipeline utilities.

Core operations work on nested-list grayscale/RGB images using only the
standard library. Pillow/OpenCV are optional and only used, via lazy
imports, for loading common image file formats.
"""

from .augment import (
    adjust_brightness_contrast,
    apply_augmentations,
    center_crop,
    crop,
    flip_horizontal,
    flip_vertical,
    rotate,
    rotate90,
)
from .core import Image, shape, to_grayscale
from .enhance import clahe_like, equalize_histogram
from .io import load_image, load_pnm, save_pgm, save_ppm
from .metrics import (
    analyze_quality,
    brightness,
    contrast_rms,
    is_blurry,
    laplacian_variance,
)
from .normalize import normalize
from .resize import resize, resize_bilinear, resize_nearest
from .synthetic import make_synthetic_image

__version__ = "0.1.0"

__all__ = [
    "Image",
    "__version__",
    "adjust_brightness_contrast",
    "analyze_quality",
    "apply_augmentations",
    "brightness",
    "center_crop",
    "clahe_like",
    "contrast_rms",
    "crop",
    "equalize_histogram",
    "flip_horizontal",
    "flip_vertical",
    "is_blurry",
    "laplacian_variance",
    "load_image",
    "load_pnm",
    "make_synthetic_image",
    "normalize",
    "resize",
    "resize_bilinear",
    "resize_nearest",
    "rotate",
    "rotate90",
    "save_pgm",
    "save_ppm",
    "shape",
    "to_grayscale",
]
