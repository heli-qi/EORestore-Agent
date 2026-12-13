"""Tests of eorestore.metrics that need no network and no GPU (LPIPS is left out)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from eorestore import metrics


def _png(path, array):
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)
    return path


@pytest.fixture
def pair(tmp_path):
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 256, (32, 32, 3))
    pred = np.clip(ref + rng.integers(-20, 21, ref.shape), 0, 255)
    return _png(tmp_path / "pred.png", pred), _png(tmp_path / "ref.png", ref)


def test_images_are_read_as_rgb_in_unit_range(pair):
    img = metrics.load_rgb_float(pair[1])
    assert img.dtype == np.float32 and img.shape == (32, 32, 3)
    assert 0.0 <= img.min() and img.max() <= 1.0


def test_masked_psnr_over_the_whole_image_equals_psnr(pair):
    full = np.ones((32, 32), dtype=bool)
    assert metrics.masked_psnr(*pair, full) == pytest.approx(metrics.psnr(*pair), abs=1e-6)


def test_masked_psnr_of_identical_pixels_is_inf(pair):
    assert math.isinf(metrics.masked_psnr(pair[1], pair[1], np.ones((32, 32), dtype=bool)))


@pytest.mark.parametrize("mask, error", [
    (np.zeros((32, 32), dtype=bool), ValueError),
    (np.ones((16, 16), dtype=bool), ValueError),
    (np.ones((32, 32), dtype=np.uint8), TypeError),
])
def test_masked_psnr_refuses_bad_masks(pair, mask, error):
    with pytest.raises(error):
        metrics.masked_psnr(*pair, mask)


def test_ssim_of_an_image_with_itself_is_one(pair):
    assert metrics.ssim(pair[1], pair[1]) == pytest.approx(1.0)


def test_dark_channel_of_a_constant_image_is_its_darkest_channel():
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 200, 51, 120
    assert metrics.dark_channel_mean(img) == pytest.approx(51 / 255)


def test_dark_channel_takes_the_minimum_over_the_patch():
    img = np.full((30, 30, 3), 255, dtype=np.uint8)
    img[15, 15] = 0
    # a 15 x 15 minimum filter spreads the dark pixel over a 15 x 15 block of the 30 x 30 image
    assert metrics.dark_channel_mean(img, patch=15) == pytest.approx(1 - 225 / 900)


def test_same_size_images_are_not_resized(pair, tmp_path):
    assert metrics.resize_like_reference(pair[0], pair[1], tmp_path) == pair[0]


def test_smaller_images_are_resized_to_the_reference(tmp_path):
    small = _png(tmp_path / "small.png", np.full((8, 8, 3), 100))
    ref = _png(tmp_path / "ref.png", np.full((32, 32, 3), 100))
    out = metrics.resize_like_reference(small, ref, tmp_path)
    assert out != small and Image.open(out).size == (32, 32)
