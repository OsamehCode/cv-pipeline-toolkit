import json

import pytest

from cv_pipeline_toolkit import (
    analyze_quality,
    brightness,
    contrast_rms,
    is_blurry,
    laplacian_variance,
    load_pnm,
    resize,
    save_pgm,
    save_ppm,
    shape,
)
from cv_pipeline_toolkit.cli import main
from cv_pipeline_toolkit.synthetic import make_synthetic_image


def test_brightness_and_contrast_known_values():
    image = [[0.0, 255.0], [0.0, 255.0]]
    assert brightness(image) == pytest.approx(127.5)
    assert contrast_rms(image) == pytest.approx(127.5)
    assert contrast_rms([[7.0, 7.0]]) == 0.0


def test_laplacian_variance_sharp_beats_smooth():
    checker = make_synthetic_image(32, 32, "checkerboard", cell=2)
    smooth = resize(checker, 8, 8, method="bilinear")
    smooth = resize(smooth, 32, 32, method="bilinear")
    assert laplacian_variance(checker) > laplacian_variance(smooth)
    assert laplacian_variance([[1.0, 2.0]]) == 0.0  # too small for interior
    assert is_blurry([[128.0] * 8 for _ in range(8)])


def test_analyze_quality_keys_and_values():
    metrics = analyze_quality(make_synthetic_image(10, 12, "gradient"))
    assert metrics["height"] == 10 and metrics["width"] == 12
    assert metrics["channels"] == 1
    assert metrics["min_value"] == 0.0 and metrics["max_value"] == 255.0
    assert 0.0 < metrics["brightness"] < 255.0


def test_synthetic_patterns_deterministic_and_validated():
    a = make_synthetic_image(8, 8, "noise", seed=3)
    b = make_synthetic_image(8, 8, "noise", seed=3)
    assert a == b
    circle = make_synthetic_image(15, 15, "circle")
    assert circle[7][7] == 255.0 and circle[0][0] == 0.0
    with pytest.raises(ValueError):
        make_synthetic_image(4, 4, "photograph")


def test_pgm_ppm_round_trip(tmp_path):
    gray = make_synthetic_image(6, 8, "checkerboard", cell=2)
    loaded = load_pnm(save_pgm(gray, tmp_path / "img.pgm"))
    assert shape(loaded) == (6, 8, 1)
    assert loaded == gray

    rgb = [[[255.0, 0.0, 0.0], [0.0, 255.0, 0.0]]]
    loaded_rgb = load_pnm(save_ppm(rgb, tmp_path / "img.ppm"))
    assert loaded_rgb == rgb


def test_shape_validation_rejects_ragged():
    with pytest.raises(ValueError):
        shape([[1.0, 2.0], [3.0]])
    with pytest.raises(ValueError):
        shape([])


def test_cli_demo_and_analyze(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "synthetic" in out and "CLAHE" in out

    assert main(["analyze", "--pattern", "gradient", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["height"] == 32.0
    assert "blur_laplacian_variance" in payload


def test_cli_generate_then_analyze_file(tmp_path, capsys):
    target = tmp_path / "synthetic.ppm"
    assert main(["generate", "--pattern", "circle", "--output", str(target)]) == 0
    assert target.exists()
    capsys.readouterr()
    assert main(["analyze", "--input", str(target)]) == 0
    assert "quality metrics" in capsys.readouterr().out
