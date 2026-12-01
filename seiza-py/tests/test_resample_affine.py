"""resample_affine: a picture through a turn, a flip or a shift."""

import math

import numpy as np
import pytest
import seiza


def turn_about_middle(width, height, degrees):
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    middle_x, middle_y = (width - 1) / 2, (height - 1) / 2
    return {
        "matrix": ((cosine, -sine), (sine, cosine)),
        "translation_x": middle_x - (cosine * middle_x - sine * middle_y),
        "translation_y": middle_y - (sine * middle_x + cosine * middle_y),
    }


@pytest.mark.parametrize("interpolation", ["bilinear", "lanczos3"])
@pytest.mark.parametrize("shape", [(13, 19), (13, 19, 3)])
def test_the_identity_and_a_quarter_turn_keep_every_sample(interpolation, shape):
    picture = np.random.default_rng(7).random(shape, dtype=np.float32)
    height, width = shape[:2]
    same = seiza.resample_affine(
        picture, ((1, 0), (0, 1)), width, height, interpolation=interpolation
    )
    np.testing.assert_array_equal(same, picture)
    # (x, y) lands at (height - 1 - y, x): a quarter turn clockwise.
    turned = seiza.resample_affine(
        picture,
        ((0, -1), (1, 0)),
        height,
        width,
        translation_x=height - 1,
        interpolation=interpolation,
    )
    np.testing.assert_array_equal(turned, np.rot90(picture, k=-1))


def test_lanczos_stays_within_the_samples_beside_a_point_source():
    picture = np.full((41, 41), 0.1, dtype=np.float32)
    picture[20, 20] = 1.0
    turn = turn_about_middle(41, 41, 7.5)
    turn["translation_x"] += 0.5
    turned = seiza.resample_affine(picture, turn.pop("matrix"), 41, 41, fill=0.1, **turn)
    assert turned.min() >= np.float32(0.1)
    assert turned.max() <= 1.0
    assert turned.max() > 0.3


def test_outside_the_source_is_the_fill():
    picture = np.full((8, 8), 0.5, dtype=np.float32)
    shift = dict(translation_x=2.0)
    moved = seiza.resample_affine(picture, ((1, 0), (0, 1)), 8, 8, fill=-1.0, **shift)
    assert (moved[:, :2] == -1.0).all()
    assert (moved[:, 2:] == 0.5).all()
    unfilled = seiza.resample_affine(picture, ((1, 0), (0, 1)), 8, 8, **shift)
    assert np.isnan(unfilled[:, :2]).all()


def test_it_refuses_a_flat_transform_and_an_unknown_kernel():
    picture = np.zeros((8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="invertible"):
        seiza.resample_affine(picture, ((1, 1), (1, 1)), 8, 8)
    with pytest.raises(ValueError, match="bilinear or lanczos3"):
        seiza.resample_affine(picture, ((1, 0), (0, 1)), 8, 8, interpolation="cubic")
