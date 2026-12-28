<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=180&section=header&text=cv-pipeline-toolkit&fontSize=42&fontColor=ffffff&animation=fadeIn" width="100%" alt="cv-pipeline-toolkit" />

<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=18&duration=2600&pause=900&color=C0C0C0&center=true&vCenter=true&width=720&lines=Pure-Python+computer-vision+pipeline+utilities;Resize+%C2%B7+Normalize+%C2%B7+CLAHE-like+enhancement;Augmentation+%C2%B7+Image+quality+metrics;Zero+required+dependencies" alt="Typing SVG" /></a>

<br/>

<img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-000000?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11 | 3.12" />
<img src="https://img.shields.io/badge/License-MIT-333333?style=for-the-badge&logoColor=white" alt="MIT License" />
<img src="https://img.shields.io/badge/Dependencies-none%20(core)-1a1a1a?style=for-the-badge" alt="No core dependencies" />
<img src="https://img.shields.io/badge/Status-early%20development-555555?style=for-the-badge" alt="Status: early development" />

</div>

---

## Overview

**cv-pipeline-toolkit** is a small, dependency-free computer-vision image
pipeline library written in pure Python. Images are plain nested lists —
`image[y][x]` is a number for grayscale, or a 3-element list for RGB — so
every core operation runs anywhere Python runs, with no NumPy, OpenCV, or
Pillow required.

It is built for learning, prototyping, and lightweight preprocessing
pipelines where pulling in a heavy imaging stack is unnecessary. Optional
Pillow/OpenCV support exists only for loading common file formats
(PNG/JPEG/…), behind lazy imports; ASCII PGM/PPM read/write is built in.

> **Honest scope:** pure-Python loops are much slower than OpenCV/NumPy on
> large images, and the CLAHE implementation is a documented
> *approximation* of the algorithm, not a bit-exact port of
> `cv2.createCLAHE`. All demo and test data in this repo is **synthetic**
> (generated patterns), never real photographs.

## Features

| Area | What's included |
|---|---|
| **Resize** | Nearest-neighbour and bilinear (half-pixel convention), grayscale + RGB |
| **Normalize** | `minmax`, `unit` (÷255), and `zscore` intensity normalization |
| **Contrast** | CLAHE-like local enhancement (tiled clipped histograms, bilinear tile blending) + global histogram equalization |
| **Augmentation** | Flip H/V, rotate 90° steps, arbitrary-angle rotate (nearest), crop / center-crop, brightness & contrast, composable pipeline |
| **Quality metrics** | Brightness (mean), RMS contrast, blur estimate via Laplacian variance, `analyze_quality()` summary dict |
| **Synthetic data** | Deterministic gradient / checkerboard / circle / noise / low-contrast generators for tests and demos |
| **I/O** | ASCII PGM (P2) / PPM (P3) read & write in stdlib; optional lazy Pillow/OpenCV loading for other formats |
| **CLI** | `demo`, `analyze`, and `generate` subcommands over synthetic data or PGM/PPM files |

## Quickstart

```bash
git clone https://github.com/OsamehCode/cv-pipeline-toolkit.git
cd cv-pipeline-toolkit
pip install -e .

# End-to-end demo on synthetic data
python -m cv_pipeline_toolkit demo

# Quality metrics for a synthetic pattern (or --input file.ppm)
python -m cv_pipeline_toolkit analyze --pattern checkerboard --json

# Write a synthetic image to disk as PPM
python -m cv_pipeline_toolkit generate --pattern circle --output synthetic.ppm

# Tests (synthetic data only, no network)
pip install -e ".[dev]"
python -m pytest
```

Optional file-format support (PNG/JPEG loading via Pillow):

```bash
pip install -e ".[io]"
```

## Usage

```python
from cv_pipeline_toolkit import (
    analyze_quality,
    apply_augmentations,
    clahe_like,
    contrast_rms,
    make_synthetic_image,
    normalize,
    resize,
    shape,
)

# Synthetic low-contrast image (generated, not a real photo)
image = make_synthetic_image(32, 32, "low_contrast")

enhanced = clahe_like(image, tile_size=8, clip_limit=2.0)
print(f"RMS contrast: {contrast_rms(image):.2f} -> {contrast_rms(enhanced):.2f}")

small = resize(enhanced, 16, 16, method="bilinear")
print("resized shape:", shape(small))

normalized = normalize(small, method="minmax")   # values in 0.0 .. 1.0
augmented = apply_augmentations(image, flip_h=True, rotate_k=1, brightness=10.0)
print(analyze_quality(augmented))
```

Output:

```text
RMS contrast: 7.78 -> 18.28
resized shape: (16, 16, 1)
{'height': 32.0, 'width': 32.0, 'channels': 1.0, 'brightness': 140.0,
 'contrast_rms': 7.78, 'blur_laplacian_variance': 136.89,
 'min_value': 125.0, 'max_value': 155.0}
```

A runnable version lives in [`examples/demo.py`](examples/demo.py):

```bash
python examples/demo.py
```

## How the CLAHE-like enhancement works

1. Split the image into square tiles (`tile_size`, default 8 px).
2. Build a 256-bin histogram per tile; clip bins above
   `clip_limit × average bin count` and redistribute the excess evenly.
3. Build a CDF intensity mapping per tile (constant tiles map to identity).
4. Blend neighbouring tile mappings bilinearly for each pixel.

This follows the core CLAHE idea, but tile geometry and redistribution
details differ from OpenCV, so results will not match `cv2.createCLAHE`
pixel-for-pixel. RGB images are enhanced per channel, which can shift
colours slightly.

## Project structure

```text
cv-pipeline-toolkit/
├── src/cv_pipeline_toolkit/
│   ├── core.py        # image representation, validation, grayscale
│   ├── resize.py      # nearest / bilinear resizing
│   ├── normalize.py   # minmax / unit / zscore
│   ├── enhance.py     # CLAHE-like enhancement, histogram equalization
│   ├── augment.py     # flip, rotate, crop, brightness/contrast
│   ├── metrics.py     # brightness, RMS contrast, Laplacian-variance blur
│   ├── synthetic.py   # deterministic synthetic test/demo images
│   ├── io.py          # PGM/PPM (stdlib) + optional Pillow/OpenCV loading
│   └── cli.py         # demo / analyze / generate commands
├── tests/             # pytest suite, synthetic data only
├── examples/demo.py   # runnable end-to-end example
├── pyproject.toml
└── .github/workflows/ci.yml
```

## Roadmap

- [ ] Median / Gaussian blur and edge detection (Sobel) in pure Python
- [ ] Random-but-seeded augmentation sampler for training pipelines
- [ ] Optional NumPy fast path when NumPy is available
- [ ] Benchmarks against OpenCV on synthetic images, published honestly
- [ ] More quality metrics (e.g. entropy, sharpness gradients)

## Author

**Osameh Zabihizadeh** — Software Engineer at Vision Vanguard, Qeshm, Iran

- LinkedIn: [linkedin.com/in/osameh-zabihizadeh](https://www.linkedin.com/in/osameh-zabihizadeh)
- GitHub: [github.com/OsamehCode](https://github.com/OsamehCode)

## License

[MIT](LICENSE) © Osameh Zabihizadeh

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1a1a1a,100:000000&height=110&section=footer" width="100%" alt="" />
</div>
