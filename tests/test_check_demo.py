"""Helpers of the demo check script."""

import numpy as np

from robocasa_relations.scripts.check_demo import max_abs_difference, psnr


def test_psnr_is_infinite_for_identical_images_and_finite_otherwise() -> None:
    image = np.full((4, 4, 3), 100, dtype=np.uint8)

    assert psnr(image, image) == float("inf")
    assert np.isclose(psnr(image, image + 5), 10 * np.log10(255.0**2 / 25))


def test_max_abs_difference_handles_unsigned_wraparound() -> None:
    low = np.zeros((2, 2, 3), dtype=np.uint8)
    high = np.full((2, 2, 3), 250, dtype=np.uint8)

    assert max_abs_difference(low, high) == 250
    assert max_abs_difference(high, high) == 0
