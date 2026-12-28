import pytest

from cv_pipeline_toolkit import (
    adjust_brightness_contrast,
    apply_augmentations,
    center_crop,
    clahe_like,
    contrast_rms,
    crop,
    equalize_histogram,
    flip_horizontal,
    flip_vertical,
    rotate,
    rotate90,
    shape,
)
from cv_pipeline_toolkit.synthetic import make_synthetic_image


def test_clahe_increases_contrast_of_low_contrast_synthetic():
    image = make_synthetic_image(32, 32, "low_contrast")
    enhanced = clahe_like(image, tile_size=8, clip_limit=2.0)
    assert shape(enhanced) == (32, 32, 1)
    assert contrast_rms(enhanced) > contrast_rms(image)
    assert all(0.0 <= v <= 255.0 for row in enhanced for v in row)


def test_clahe_constant_image_stays_constant():
    image = [[128.0] * 16 for _ in range(16)]
    enhanced = clahe_like(image, tile_size=8)
    assert all(v == pytest.approx(128.0) for row in enhanced for v in row)


def test_clahe_rgb_and_validation():
    image = [[[100.0, 110.0, 120.0]] * 8 for _ in range(8)]
    assert shape(clahe_like(image, tile_size=4)) == (8, 8, 3)
    with pytest.raises(ValueError):
        clahe_like([[1.0]], tile_size=0)
    with pytest.raises(ValueError):
        clahe_like([[1.0]], clip_limit=0)


def test_equalize_histogram_spreads_range():
    image = make_synthetic_image(32, 32, "low_contrast")
    out = equalize_histogram(image)
    flat = [v for row in out for v in row]
    assert min(flat) < 110.0 and max(flat) > 140.0


def test_flips():
    image = [[1.0, 2.0], [3.0, 4.0]]
    assert flip_horizontal(image) == [[2.0, 1.0], [4.0, 3.0]]
    assert flip_vertical(image) == [[3.0, 4.0], [1.0, 2.0]]
    assert flip_horizontal(flip_horizontal(image)) == image


def test_rotate90_clockwise_and_full_turn():
    image = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert rotate90(image, 1) == [[4.0, 1.0], [5.0, 2.0], [6.0, 3.0]]
    assert rotate90(image, 4) == image
    assert rotate90(image, -1) == rotate90(image, 3)


def test_rotate_arbitrary_angle_keeps_shape_and_fills_corners():
    image = make_synthetic_image(16, 16, "circle")
    out = rotate(image, 45.0, fill=0.0)
    assert shape(out) == (16, 16, 1)
    assert out[0][0] == 0.0
    assert rotate(image, 0.0) == image


def test_crop_and_center_crop():
    image = [[float(y * 10 + x) for x in range(6)] for y in range(6)]
    assert crop(image, 1, 2, 2, 2) == [[12.0, 13.0], [22.0, 23.0]]
    assert shape(center_crop(image, 2, 4)) == (2, 4, 1)
    with pytest.raises(ValueError):
        crop(image, 5, 5, 2, 2)
    with pytest.raises(ValueError):
        center_crop(image, 7, 2)


def test_brightness_contrast_adjust_and_clamp():
    image = [[128.0, 255.0], [0.0, 64.0]]
    out = adjust_brightness_contrast(image, brightness=10.0, contrast=1.0)
    assert out[0][0] == 138.0 and out[0][1] == 255.0  # clamped
    assert adjust_brightness_contrast([[128.0]], contrast=2.0) == [[128.0]]


def test_apply_augmentations_composes():
    image = [[1.0, 2.0], [3.0, 4.0]]
    out = apply_augmentations(image, flip_h=True, rotate_k=1)
    assert out == rotate90(flip_horizontal(image), 1)
    assert apply_augmentations(image) == image
