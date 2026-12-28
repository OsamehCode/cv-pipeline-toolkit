"""Command-line interface: ``python -m cv_pipeline_toolkit <command>``.

Commands operate on synthetic images (or ASCII PGM/PPM files), so the CLI
works with zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .augment import apply_augmentations
from .core import shape
from .enhance import clahe_like
from .io import load_pnm, save_ppm
from .metrics import analyze_quality
from .resize import resize
from .synthetic import PATTERNS, make_synthetic_image


def _print_metrics(label: str, image) -> None:
    metrics = analyze_quality(image)
    print(label)
    for key in ("height", "width", "channels"):
        print(f"  {key}: {int(metrics[key])}")
    for key in ("brightness", "contrast_rms", "blur_laplacian_variance",
                "min_value", "max_value"):
        print(f"  {key}: {metrics[key]:.2f}")


def _cmd_demo(_args: argparse.Namespace) -> int:
    print("cv-pipeline-toolkit demo (synthetic data only)")
    image = make_synthetic_image(32, 32, "low_contrast")
    _print_metrics("synthetic low-contrast image 32x32:", image)

    enhanced = clahe_like(image, tile_size=8, clip_limit=2.0)
    _print_metrics("after CLAHE-like enhancement:", enhanced)

    small = resize(enhanced, 16, 16, method="bilinear")
    print(f"resized (bilinear): {shape(small)[0]}x{shape(small)[1]}")

    augmented = apply_augmentations(image, flip_h=True, rotate_k=1, brightness=10.0)
    print(f"augmented (flip + rotate90 + brightness): "
          f"{shape(augmented)[0]}x{shape(augmented)[1]}")

    checker = make_synthetic_image(32, 32, "checkerboard")
    _print_metrics("synthetic checkerboard 32x32:", checker)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    if args.input:
        image = load_pnm(args.input)
        source = f"file {args.input}"
    else:
        image = make_synthetic_image(args.height, args.width, args.pattern)
        source = f"synthetic pattern {args.pattern!r}"
    metrics = analyze_quality(image)
    if args.json:
        print(json.dumps({"source": source, **metrics}, indent=2))
    else:
        _print_metrics(f"quality metrics for {source}:", image)
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    image = make_synthetic_image(args.height, args.width, args.pattern)
    target = save_ppm(image, args.output)
    print(f"wrote synthetic {args.pattern} image "
          f"({args.height}x{args.width}) to {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cv-pipeline-toolkit",
        description="Pure-Python computer-vision pipeline utilities "
                    "(synthetic demo data; no third-party dependencies).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run an end-to-end synthetic demo")

    analyze = sub.add_parser("analyze", help="print image quality metrics")
    analyze.add_argument("--pattern", choices=PATTERNS, default="checkerboard",
                         help="synthetic pattern to analyze (default: checkerboard)")
    analyze.add_argument("--height", type=int, default=32)
    analyze.add_argument("--width", type=int, default=32)
    analyze.add_argument("--input", metavar="FILE",
                         help="ASCII PGM/PPM file to analyze instead of synthetic data")
    analyze.add_argument("--json", action="store_true", help="emit JSON")

    generate = sub.add_parser("generate", help="write a synthetic image as PPM")
    generate.add_argument("--pattern", choices=PATTERNS, default="circle")
    generate.add_argument("--height", type=int, default=64)
    generate.add_argument("--width", type=int, default=64)
    generate.add_argument("--output", default="synthetic.ppm")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"demo": _cmd_demo, "analyze": _cmd_analyze, "generate": _cmd_generate}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
