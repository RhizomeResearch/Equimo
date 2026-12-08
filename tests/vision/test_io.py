"""Tests for ``meristax.vision.io`` image loading."""

import jax.numpy as jnp
import numpy as np
import pytest

from meristax.vision.io import _center_crop_square, load_image
from support.optional import require_extra

# A solid colour keeps every expected pixel value derivable from the input.
RGB = (128, 64, 32)


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((64, 128, 3), (64, 64, 3)),
        ((128, 64, 3), (64, 64, 3)),
        ((64, 128), (64, 64)),
    ],
    ids=["wide", "tall", "hw"],
)
def test_center_crop_square_keeps_the_shorter_side(shape, expected):
    assert _center_crop_square(jnp.ones(shape)).shape == expected


@pytest.mark.parametrize(
    ("shape", "middle"),
    [((1, 5), 2), ((5, 1), 2), ((2, 4), [[1, 2], [5, 6]])],
    ids=["row", "column", "even-margin"],
)
def test_center_crop_square_takes_the_centre(shape, middle):
    array = jnp.arange(np.prod(shape)).reshape(shape)

    assert jnp.array_equal(
        _center_crop_square(array), jnp.asarray(middle).reshape(min(shape), min(shape))
    )


def test_center_crop_square_returns_square_input_unchanged():
    array = jnp.ones((32, 32, 3))

    assert _center_crop_square(array) is array


def test_center_crop_square_rejects_1d_input():
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        _center_crop_square(jnp.ones((64,)))


@pytest.fixture
def image_path(tmp_path):
    pil_image = require_extra("PIL.Image", "extras")
    path = tmp_path / "image.png"
    pil_image.new("RGB", (64, 48), color=RGB).save(path)
    return path


def test_load_image_returns_channel_first_float32_in_unit_range(image_path):
    image = load_image(str(image_path))

    assert image.shape == (3, 48, 64)
    assert image.dtype == jnp.float32
    np.testing.assert_allclose(
        image, np.broadcast_to(np.array(RGB)[:, None, None] / 255.0, image.shape)
    )


def test_load_image_converts_grayscale_to_rgb(tmp_path):
    pil_image = require_extra("PIL.Image", "extras")
    path = tmp_path / "gray.png"
    pil_image.new("L", (32, 32), color=128).save(path)

    image = load_image(path)

    assert image.shape == (3, 32, 32)
    np.testing.assert_allclose(image, 128 / 255.0)


@pytest.mark.parametrize(
    ("options", "shape"),
    [
        ({"size": 32}, (3, 32, 32)),
        ({"center_crop": True}, (3, 48, 48)),
        ({"center_crop": True, "size": 32}, (3, 32, 32)),
    ],
    ids=["resize", "crop", "crop-then-resize"],
)
def test_load_image_crops_and_resizes(image_path, options, shape):
    assert load_image(image_path, **options).shape == shape


def test_load_image_normalizes_each_channel(image_path):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    normalized = load_image(image_path, mean=mean, std=std)

    expected = (np.array(RGB) / 255.0 - np.array(mean)) / np.array(std)
    np.testing.assert_allclose(normalized[:, 0, 0], expected, rtol=1e-5)


@pytest.mark.parametrize(
    "stats",
    ({"mean": [0.5, 0.5, 0.5]}, {"std": [0.2, 0.2, 0.2]}),
    ids=("mean", "std"),
)
def test_load_image_requires_mean_and_std_together(stats):
    with pytest.raises(ValueError, match="mean and std"):
        load_image("unused.png", **stats)
