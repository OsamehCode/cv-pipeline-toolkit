import pytest

from cv_pipeline_toolkit import normalize, resize, shape
from cv_pipeline_toolkit.synthetic import make_synthetic_image


def test_resize_nearest_upscale_replicates_pixels():
    image = [[0.0, 100.0], [200.0, 255.0]]
    out = resize(image, 4, 4, method="nearest")
    assert shape(out) == (4, 4, 1)
    assert out[0][0] == 0.0 and out[0][3] == 100.0
    assert out[3][0] == 200.0 and out[3][3] == 255.0


def test_resize_bilinear_identity_and_midpoint():
    image = [[0.0, 100.0]]
    assert resize(image, 1, 2, method="bilinear") == [[0.0, 100.0]]
    wide = resize(image, 1, 3, method="bilinear")
    assert wide[0][0] == pytest.approx(0.0)
    assert wide[0][1] == pytest.approx(50.0)
    assert wide[0][2] == pytest.approx(100.0)


def test_resize_rgb_keeps_channels():
    image = [[[255.0, 0.0, 0.0], [0.0, 0.0, 255.0]]]
    out = resize(image, 2, 4, method="bilinear")
    assert shape(out) == (2, 4, 3)
    assert out[0][0][0] > out[0][0][2]  # red dominates on the left
    assert out[0][3][2] > out[0][3][0]  # blue dominates on the right


def test_resize_rejects_bad_input():
    with pytest.raises(ValueError):
        resize([[1.0]], 0, 4)
    with pytest.raises(ValueError):
        resize([[1.0]], 2, 2, method="cubic")


def test_normalize_minmax_and_unit():
    image = [[10.0, 20.0], [30.0, 50.0]]
    out = normalize(image, "minmax")
    assert out[0][0] == 0.0 and out[1][1] == 1.0
    assert normalize([[0.0, 255.0]], "unit") == [[0.0, 1.0]]


def test_normalize_zscore_has_zero_mean_unit_std():
    image = make_synthetic_image(16, 16, "noise", seed=7)
    flat = [v for row in normalize(image, "zscore") for v in row]
    mean = sum(flat) / len(flat)
    std = (sum((v - mean) ** 2 for v in flat) / len(flat)) ** 0.5
    assert mean == pytest.approx(0.0, abs=1e-9)
    assert std == pytest.approx(1.0)


def test_normalize_constant_image_is_zeros():
    assert normalize([[5.0, 5.0]], "minmax") == [[0.0, 0.0]]
    assert normalize([[5.0, 5.0]], "zscore") == [[0.0, 0.0]]
    with pytest.raises(ValueError):
        normalize([[5.0]], "bogus")
