"""Multi-resolution fusion: masters from different telescopes into one image."""

import numpy as np
import pytest
import seiza

SIZE = 192
SKY = 100.0


def stars():
    """A grid of stars, at sub-pixel positions, of a range of fluxes."""
    out = []
    for gy in range(5):
        for gx in range(5):
            out.append((20.3 + 37.0 * gx, 19.7 + 37.0 * gy, 2e3 * 1.6 ** (gx + 5 * gy) ** 0.5 * 10))
    return out


def render(fwhm, shape=(SIZE, SIZE), scale=1.0):
    """The star field through a Gaussian of `fwhm` grid pixels, sampled on
    pixels `scale` grid pixels wide."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    # Pixel centres in grid pixels.
    x = (x + 0.5) * scale - 0.5
    y = (y + 0.5) * scale - 0.5
    sigma = fwhm / 2.354820045
    image = np.full(shape, SKY, np.float64)
    for sx, sy, flux in stars():
        image += flux * scale**2 / (2 * np.pi * sigma**2) * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * sigma**2))
    return image


def noisy(image, sigma, seed):
    return (image + np.random.default_rng(seed).normal(0.0, sigma, image.shape)).astype(np.float32)


INSTRUMENTS = [(3.0, 4.0), (5.0, 2.0), (8.0, 1.5)]


def inputs(**kwargs):
    return [
        seiza.FusionInput(noisy(render(fwhm), sigma, i), noise_sigma=[sigma], **kwargs)
        for i, (fwhm, sigma) in enumerate(INSTRUMENTS)
    ]


def test_an_input_describes_itself():
    image = noisy(render(3.0), 4.0, 0)
    clipped = np.zeros((SIZE, SIZE), bool)
    clipped[10:12, 10:13] = True
    noise = np.random.default_rng(1).normal(0.0, 2.0, (SIZE, SIZE)).astype(np.float32)
    given = seiza.FusionInput(image, noise=noise, clipped=clipped, native_scale=1.5, psf_fwhm=3.0)
    assert (given.width, given.height, given.channels) == (SIZE, SIZE, 1)
    assert given.native_scale == 1.5
    assert given.clipped_pixels == 6
    assert given.noise_variance[0] == pytest.approx(4.0, rel=0.1)
    assert given.psf_fwhm[0] == pytest.approx(3.0, abs=0.05)
    np.testing.assert_array_equal(given.image, image)
    assert "native_scale=1.500" in repr(given)
    assert seiza.FusionInput(image, noise_sigma=[4.0]).psf_fwhm is None


def test_an_input_refuses_what_it_cannot_use():
    image = noisy(render(3.0), 4.0, 0)
    with pytest.raises(ValueError, match="noise"):
        seiza.FusionInput(image)
    with pytest.raises(ValueError, match="noise"):
        seiza.FusionInput(image, noise=image, noise_sigma=[1.0])
    with pytest.raises(ValueError, match="shape"):
        seiza.FusionInput(image, noise_sigma=[1.0], clipped=np.zeros((4, 4), bool))
    with pytest.raises(ValueError, match="not both"):
        seiza.FusionInput(image, noise_sigma=[1.0], psf_fwhm=3.0, psf_stamp=np.ones((5, 5), np.float32))


def test_target_psf_fusion_is_sharp_and_reports_how():
    fusion = seiza.fuse(inputs(), guard=0.0)
    report = fusion.report
    assert report.method == "target_psf"
    assert report.target_fwhm[0] == pytest.approx(3.75, abs=0.2)
    # A small field: few stars, which the report says.
    assert report.stars >= 5
    assert [w.kind for w in report.warnings] == ["few_stars"]
    assert len(report.inputs) == 3
    for measured, (fwhm, _) in zip(report.inputs, INSTRUMENTS):
        assert measured.fwhm[0] == pytest.approx(fwhm, rel=0.06)
        assert abs(measured.shift_x) < 0.1 and abs(measured.shift_y) < 0.1
        assert measured.gain[0] == pytest.approx(1.0, abs=0.02)
        assert measured.clipped == 0.0 and measured.filled == 0.0
    assert sum(r.weight[0] for r in report.inputs) == pytest.approx(1.0)
    assert fusion.image.shape == (SIZE, SIZE)
    # On the sky between stars, less noisy than the sharp input.
    truth = render(report.target_fwhm[0])
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    sky = np.ones((SIZE, SIZE), bool)
    for sx, sy, _ in stars():
        sky &= np.hypot(x - sx, y - sy) > 15
    error = np.sqrt(np.mean((fusion.image - truth)[sky] ** 2))
    assert error < 0.75 * INSTRUMENTS[0][1]


def test_the_weighted_mean_is_softer_and_never_rings():
    fusion = seiza.fuse(inputs(), method="weighted", align=False, match_levels=False)
    assert fusion.report.method == "weighted"
    assert fusion.report.target_fwhm == []
    weights = [r.weight[0] for r in fusion.report.inputs]
    raw = [1.0 / (s * s * f * f) for f, s in INSTRUMENTS]
    np.testing.assert_allclose(weights, np.array(raw) / sum(raw), atol=0.04)


def test_the_guard_and_warnings():
    fusion = seiza.fuse(inputs())
    assert fusion.report.guarded_stars >= 10
    assert 0.0 < fusion.report.guarded_area < 0.5
    under = inputs()
    under[2] = seiza.FusionInput(noisy(render(8.0), 1.5, 2), noise_sigma=[1.5], native_scale=5.0)
    warnings = seiza.fuse(under, guard=0.0).report.warnings
    (warning,) = [w for w in warnings if w.kind == "undersampled"]
    assert warning.input == 2
    assert warning.value == pytest.approx(1.6, abs=0.2)
    assert "aliased" in warning.message


def test_fuse_refuses_bad_options():
    with pytest.raises(ValueError):
        seiza.fuse([])
    with pytest.raises(ValueError, match="method"):
        seiza.fuse(inputs(), method="median")
    with pytest.raises(ValueError):
        seiza.fuse(inputs(), reference=7)


def test_prepare_puts_a_master_on_the_grid():
    # A master at 2 arcseconds a pixel, put on a 1 arcsecond grid; large
    # enough for the noise to be measured on many patches of sky.
    n = 256
    native = noisy(render(6.0, shape=(n, n), scale=2.0), 3.0, 5)
    from_wcs = seiza.Wcs.from_center_scale_rotation((150.0, 30.0), ((n - 1) / 2, (n - 1) / 2), 2.0, 0.0, False)
    to_wcs = seiza.Wcs.from_center_scale_rotation((150.0, 30.0), ((2 * n - 1) / 2, (2 * n - 1) / 2), 1.0, 0.0, False)
    prepared = seiza.FusionInput.prepare(native, from_wcs, to_wcs, 2 * n, 2 * n, saturation=1e9, seed=3)
    assert (prepared.width, prepared.height) == (2 * n, 2 * n)
    assert prepared.native_scale == pytest.approx(2.0, rel=1e-6)
    assert prepared.clipped_pixels == 0
    # Interpolation between native pixels lowers the noise of a grid pixel
    # a little; the rest is carried as correlation between neighbours.
    assert 0.3 * 9.0 < prepared.noise_variance[0] < 9.0
    with pytest.raises(ValueError):
        seiza.FusionInput.prepare(native, from_wcs, to_wcs, 2 * n, 2 * n, interpolation="cubic")
