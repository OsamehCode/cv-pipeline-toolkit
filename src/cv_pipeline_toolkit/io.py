"""Image I/O.

ASCII PGM (P2) / PPM (P3) reading and writing is implemented with the
standard library only. Loading other formats (PNG/JPEG/...) is optional:
:func:`load_image` lazily imports Pillow, then OpenCV, and raises a clear
error if neither is installed. Nothing here imports them at module load.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

from .core import Image, clamp, shape, to_grayscale

PathLike = Union[str, Path]


def save_pgm(image: Image, path: PathLike) -> Path:
    """Write *image* as an ASCII PGM (P2) file; RGB is converted to gray."""
    gray = to_grayscale(image)
    height, width = len(gray), len(gray[0])
    lines = ["P2", f"{width} {height}", "255"]
    for row in gray:
        lines.append(" ".join(str(int(clamp(round(v)))) for v in row))
    target = Path(path)
    target.write_text("\n".join(lines) + "\n", encoding="ascii")
    return target


def save_ppm(image: Image, path: PathLike) -> Path:
    """Write *image* as an ASCII PPM (P3) file; gray is replicated to RGB."""
    height, width, channels = shape(image)
    lines = ["P3", f"{width} {height}", "255"]
    for row in image:
        parts: List[str] = []
        for pixel in row:
            rgb = pixel if channels == 3 else [pixel, pixel, pixel]  # type: ignore[list-item]
            parts.extend(str(int(clamp(round(float(c))))) for c in rgb)  # type: ignore[union-attr]
        lines.append(" ".join(parts))
    target = Path(path)
    target.write_text("\n".join(lines) + "\n", encoding="ascii")
    return target


def load_pnm(path: PathLike) -> Image:
    """Load an ASCII PGM (P2) or PPM (P3) file written by this toolkit."""
    tokens: List[str] = []
    for line in Path(path).read_text(encoding="ascii").splitlines():
        tokens.extend(line.split("#", 1)[0].split())
    if len(tokens) < 4 or tokens[0] not in ("P2", "P3"):
        raise ValueError("only ASCII PGM (P2) and PPM (P3) files are supported")
    magic = tokens[0]
    width, height, max_value = int(tokens[1]), int(tokens[2]), float(tokens[3])
    data = [float(t) * 255.0 / max_value for t in tokens[4:]]
    channels = 1 if magic == "P2" else 3
    expected = width * height * channels
    if len(data) < expected:
        raise ValueError(f"truncated PNM file: expected {expected} values, got {len(data)}")
    image: Image = []
    index = 0
    for _ in range(height):
        row: List = []
        for _ in range(width):
            if channels == 1:
                row.append(data[index])
                index += 1
            else:
                row.append(data[index:index + 3])
                index += 3
        image.append(row)
    return image


def load_image(path: PathLike) -> Image:
    """Load a PNG/JPEG/etc. via Pillow or OpenCV, if either is installed.

    These are optional dependencies, imported lazily here and nowhere
    else. Raises ``RuntimeError`` with install guidance if neither is
    available; use :func:`load_pnm` for dependency-free PGM/PPM files.
    """
    try:
        from PIL import Image as PILImage  # type: ignore[import-not-found]
    except ImportError:
        PILImage = None  # type: ignore[assignment]

    if PILImage is not None:
        with PILImage.open(path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            pixels = list(rgb.getdata())
        return [
            [[float(c) for c in pixels[y * width + x]] for x in range(width)]
            for y in range(height)
        ]

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        cv2 = None  # type: ignore[assignment]

    if cv2 is not None:
        array = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if array is None:
            raise ValueError(f"OpenCV could not read image: {path}")
        # OpenCV loads BGR; reverse channels to RGB.
        return [
            [[float(pixel[2]), float(pixel[1]), float(pixel[0])] for pixel in row]
            for row in array
        ]

    raise RuntimeError(
        "loading this format needs Pillow or OpenCV: "
        "pip install 'cv-pipeline-toolkit[io]'"
    )
