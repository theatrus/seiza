from __future__ import annotations

import numpy as np
import pytest

import seiza


def mono(value: float) -> np.ndarray:
    return np.array([[value]], dtype=np.float32)


def test_narrowband_balance_preserves_ha_and_reports_physical_channels() -> None:
    ha = np.concatenate([np.full(60, 0.1), np.linspace(0.11, 0.75, 40)]).astype(np.float32)
    image = np.stack([ha, ha / 2, np.full_like(ha, 0.1)], axis=-1)[None, ...]
    output, report = seiza.balance_narrowband(image)
    np.testing.assert_array_equal(output[..., 0], image[..., 0])
    np.testing.assert_array_equal(output[..., 2], image[..., 2])
    assert report['channels'][1]['status'] == 'applied'
    assert report['channels'][2]['reason'] == 'too_little_signal'
    assert output[0, -1, 1] > image[0, -1, 1]
    two, report = seiza.balance_narrowband(image, has_sii=False)
    np.testing.assert_allclose(two[..., :2], output[..., :2])
    assert len(report['channels']) == 2


def test_screen_rgb_stars_reconstructs_display_original() -> None:
    starless = np.array([[[0.1, 0.2, 0.3]]], dtype=np.float32)
    original = np.array([[[0.4, 0.5, 0.8]]], dtype=np.float32)
    np.testing.assert_allclose(seiza.screen_rgb_stars(starless, original, starless), original, atol=1e-6)
    np.testing.assert_allclose(starless, [[[0.1, 0.2, 0.3]]])
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        seiza.screen_rgb_stars(starless * 20, original, starless)


def test_rgb_combines_mono_channels_without_normalization() -> None:
    rgb = seiza.combine_rgb(
        mono(0.2), mono(0.4), mono(0.6), normalization="none"
    )
    np.testing.assert_allclose(rgb, [[[0.2, 0.4, 0.6]]])


def test_lrgb_replaces_linear_luminance_and_preserves_chromaticity() -> None:
    rgb = seiza.combine_lrgb(
        mono(0.8),
        mono(0.2),
        mono(0.4),
        mono(0.1),
        normalization="none",
    )
    luminance = (
        0.2126 * rgb[0, 0, 0]
        + 0.7152 * rgb[0, 0, 1]
        + 0.0722 * rgb[0, 0, 2]
    )
    assert luminance == pytest.approx(0.8)
    assert rgb[0, 0, 0] / rgb[0, 0, 1] == pytest.approx(0.5)


def test_super_rgb_targets_channel_sum_and_preserves_chromaticity() -> None:
    rgb = seiza.combine_rgb(
        mono(0.2),
        mono(0.4),
        mono(0.1),
        luminance_mode="super",
        normalization="none",
    )
    luminance = (
        0.2126 * rgb[0, 0, 0]
        + 0.7152 * rgb[0, 0, 1]
        + 0.0722 * rgb[0, 0, 2]
    )
    assert luminance == pytest.approx(0.7)
    assert rgb[0, 0, 0] / rgb[0, 0, 1] == pytest.approx(0.5)
    assert rgb[0, 0, 2] / rgb[0, 0, 1] == pytest.approx(0.25)


def test_rgb_rejects_unknown_luminance_mode() -> None:
    with pytest.raises(ValueError, match="'native' or 'super'"):
        seiza.combine_rgb(
            mono(0.2), mono(0.4), mono(0.1), luminance_mode="sum"
        )


def test_super_lrgb_adds_all_channels_and_preserves_chromaticity() -> None:
    rgb = seiza.combine_lrgb(
        mono(0.8),
        mono(0.2),
        mono(0.4),
        mono(0.1),
        luminance_mode="super",
        normalization="none",
    )
    luminance = (
        0.2126 * rgb[0, 0, 0]
        + 0.7152 * rgb[0, 0, 1]
        + 0.0722 * rgb[0, 0, 2]
    )
    assert luminance == pytest.approx(1.5)
    assert rgb[0, 0, 0] / rgb[0, 0, 1] == pytest.approx(0.5)
    assert rgb[0, 0, 2] / rgb[0, 0, 1] == pytest.approx(0.25)


def test_super_lrgb_rejects_replace_weight() -> None:
    with pytest.raises(ValueError, match="only applies"):
        seiza.combine_lrgb(
            mono(0.8),
            mono(0.2),
            mono(0.4),
            mono(0.1),
            luminance_mode="super",
            luminance_weight=0.5,
            normalization="none",
        )


@pytest.mark.parametrize(
    ("palette", "expected"),
    [
        ("sho", [0.4, 0.2, 0.3]),
        ("hso", [0.2, 0.4, 0.3]),
        ("hoo", [0.2, 0.3, 0.3]),
    ],
)
def test_narrowband_direct_palettes(palette: str, expected: list[float]) -> None:
    rgb = seiza.combine_narrowband(
        mono(0.2),
        mono(0.3),
        mono(0.4) if palette != "hoo" else None,
        palette=palette,
        normalization="none",
    )
    np.testing.assert_allclose(rgb, [[expected]])


def test_three_filter_palette_requires_sii() -> None:
    with pytest.raises(ValueError, match="requires an SII"):
        seiza.combine_narrowband(
            mono(0.2), mono(0.3), palette="foraxx-sho", normalization="none"
        )


def test_foraxx_without_normalization_rejects_sensor_units() -> None:
    with pytest.raises(seiza.EngineError, match=r"finite samples in \[0, 1\]"):
        seiza.combine_narrowband(
            mono(1_000.0),
            mono(900.0),
            palette="foraxx-hoo",
            normalization="none",
        )


def test_foraxx_mask_smoothing_reduces_oiii_speckle() -> None:
    rng = np.random.default_rng(7)
    shape = (120, 160)
    ha = np.full(shape, 0.7, dtype=np.float32)
    sii = np.full(shape, 0.2, dtype=np.float32)
    oiii = rng.uniform(0.2, 0.5, shape).astype(np.float32)

    def compose(**keywords: float) -> np.ndarray:
        return seiza.combine_narrowband(
            ha, oiii, sii, palette="foraxx-sho", normalization="none", **keywords
        )

    plain = compose()
    np.testing.assert_array_equal(plain, compose(foraxx_mask_smoothing=0.0))
    smooth = compose(foraxx_mask_smoothing=3.0)
    # H-alpha and SII are flat, so red varies only through the OIII factor.
    assert smooth[..., 0].var() < plain[..., 0].var() / 20
    np.testing.assert_array_equal(smooth[..., 2], plain[..., 2])


def test_foraxx_mask_smoothing_skips_uncovered_pixels() -> None:
    shape = (48, 64)
    ha = np.full(shape, 0.7, dtype=np.float32)
    oiii = np.full(shape, 0.4, dtype=np.float32)
    whole = seiza.combine_narrowband(
        ha, oiii, palette="foraxx-hoo", normalization="none", foraxx_mask_smoothing=2.0
    )
    oiii[10:30, 8:20] = np.nan
    holed = seiza.combine_narrowband(
        ha, oiii, palette="foraxx-hoo", normalization="none", foraxx_mask_smoothing=2.0
    )
    uncovered = np.isnan(oiii)
    assert np.isnan(holed[uncovered]).all()
    np.testing.assert_allclose(holed[~uncovered], whole[~uncovered], atol=1e-5)


@pytest.mark.parametrize("smoothing", [-0.5, float("nan"), float("inf"), 64.5])
def test_foraxx_mask_smoothing_is_validated(smoothing: float) -> None:
    with pytest.raises(seiza.EngineError, match="Foraxx mask smoothing"):
        seiza.combine_narrowband(
            mono(0.6),
            mono(0.4),
            palette="foraxx-hoo",
            normalization="none",
            foraxx_mask_smoothing=smoothing,
        )


def bordered(blank_rows: int) -> np.ndarray:
    """A 128x128 frame blank across its top `blank_rows` rows."""
    values = np.full((128, 128), 0.25, dtype=np.float32)
    values[:blank_rows, :] = np.nan
    return values


def test_crop_trims_the_registration_border() -> None:
    rgb = seiza.combine_rgb(
        bordered(0),
        bordered(3),
        bordered(5),
        normalization="none",
        crop="inscribed",
    )
    assert rgb.shape == (123, 128, 3)
    assert np.isfinite(rgb).all()


def test_uncropped_composition_keeps_the_blank_border() -> None:
    rgb = seiza.combine_rgb(
        bordered(0), bordered(3), bordered(5), normalization="none"
    )
    assert rgb.shape == (128, 128, 3)
    assert np.isnan(rgb[0, 0, 0])


def test_crop_report_flags_a_channel_far_from_the_others() -> None:
    report = seiza.crop_report(
        {"red": bordered(0), "green": bordered(2), "blue": bordered(80)},
        crop="inscribed",
    )
    assert report["region"] == (0, 80, 128, 48)
    assert report["grid"] == (128, 128)
    assert report["retained_fraction"] == pytest.approx(48 / 128)
    flagged = [
        channel for channel in report["channels"] if channel["off_center"]
    ]
    assert [channel["name"] for channel in flagged] == ["blue"]
    assert flagged[0]["center_offset_pixels"] > 32.0
    # The limit is the larger of 32 pixels and 2% of the grid's long side.
    assert report["off_center_limit_pixels"] == 32.0
    for channel in report["channels"]:
        beyond = channel["center_offset_pixels"] > report["off_center_limit_pixels"]
        assert channel["off_center"] == beyond


def test_crop_report_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="crop must be"):
        seiza.crop_report({"red": bordered(0)}, crop="tightest")


def wcs_header() -> dict[str, object]:
    return {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 64.5,
        "CRPIX2": 64.5,
        "CRVAL1": 83.8,
        "CRVAL2": -5.4,
        "CD1_1": -0.0003,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": 0.0003,
        "OBJECT": "M42",
    }


def test_composition_writes_its_output_with_the_reference_wcs(tmp_path) -> None:
    fits = pytest.importorskip("astropy.io.fits")
    output = tmp_path / "rgb.fits"
    rgb = seiza.combine_rgb(
        bordered(0),
        bordered(3),
        bordered(5),
        normalization="none",
        crop="inscribed",
        output=output,
        header=wcs_header(),
    )
    with fits.open(output) as written:
        header = written[0].header
        assert header["SEIZACLR"] == "RGB"
        assert header["SEIZATRF"] == "LINEAR"
        # The crop moves the reference pixel by its origin.
        assert header["CRPIX2"] == pytest.approx(64.5 - 5)
        assert header["CRVAL1"] == pytest.approx(83.8)
        assert written[0].data.shape == (3, 123, 128)
        np.testing.assert_allclose(np.moveaxis(written[0].data, 0, -1), rgb)


def test_composition_writes_xisf_by_its_extension(tmp_path) -> None:
    output = tmp_path / "hoo.xisf"
    seiza.combine_narrowband(
        mono(0.2), mono(0.3), palette="hoo", normalization="none", output=output
    )
    assert output.read_bytes().startswith(b"XISF0100")


def test_header_needs_an_output() -> None:
    with pytest.raises(ValueError, match="header only applies with output"):
        seiza.combine_rgb(
            mono(0.2), mono(0.4), mono(0.6), normalization="none", header={}
        )


def test_narrowband_matrix_mixes_filters_by_weight(tmp_path) -> None:
    fits = pytest.importorskip("astropy.io.fits")
    output = tmp_path / "matrix.fits"
    rgb = seiza.combine_narrowband_matrix(
        mono(0.2),
        mono(0.6),
        mono(0.4),
        matrix={
            "red": {"sii": 0.5, "ha": 0.5},
            "green": {"ha": 1.0},
            "blue": {"oiii": 1.0},
        },
        normalization="none",
        output=output,
    )
    np.testing.assert_allclose(rgb, [[[0.3, 0.2, 0.6]]])
    with fits.open(output) as written:
        assert written[0].header["SEIZACLR"] == "NARROWBAND-MATRIX"


def test_narrowband_matrix_refuses_unknown_names_and_a_missing_sii() -> None:
    with pytest.raises(ValueError, match="matrix channels"):
        seiza.combine_narrowband_matrix(
            mono(0.2), mono(0.3), matrix={"cyan": {"ha": 1.0}}
        )
    with pytest.raises(ValueError, match="matrix filters"):
        seiza.combine_narrowband_matrix(
            mono(0.2), mono(0.3), matrix={"red": {"hb": 1.0}}
        )
    with pytest.raises(seiza.EngineError, match="SII"):
        seiza.combine_narrowband_matrix(
            mono(0.2),
            mono(0.3),
            matrix={"red": {"sii": 1.0}, "green": {"ha": 1.0}},
            normalization="none",
        )


def test_a_comet_composite_keeps_the_head_and_leaves_stars_off_the_path() -> None:
    comet = np.full((1, 40), 10.0, dtype=np.float32)
    starless = np.full_like(comet, 4.0)
    stars = np.ones_like(comet)
    picture = seiza.compose_comet(
        comet, starless, stars, nucleus=(35, 0), path=[(5, 0)], head_radius=2, path_radius=2
    )
    assert picture.shape == comet.shape
    assert (picture[0, 35], picture[0, 5], picture[0, 20]) == (11.0, 4.0, 5.0)
    # No path: the stars go everywhere. The default radii follow the size.
    picture = seiza.compose_comet(comet, starless, stars, nucleus=(35, 0))
    assert picture[0, 5] == 5.0 and picture[0, 34] == 11.0
    rgb = np.repeat(comet[..., None], 3, axis=2)
    assert seiza.compose_comet(rgb, rgb, rgb, nucleus=(0, 0)).shape == rgb.shape
    with pytest.raises(ValueError):
        seiza.compose_comet(comet, starless[:, :30], stars, nucleus=(35, 0))
    with pytest.raises(ValueError):
        seiza.compose_comet(comet, starless, stars, nucleus=(35, 0), head_radius=-1)


def test_independent_linear_star_stretch_and_screen() -> None:
    original = np.array([[[0.001, 0.01, 1.0]]], dtype=np.float32)
    starless = np.zeros_like(original)
    stars = seiza.stretch_rgb_stars(original, starless, amount=3)
    np.testing.assert_allclose(stars, [[[0.027/1.026, 0.27/1.26, 1]]], rtol=1e-6)
    np.testing.assert_array_equal(seiza.stretch_rgb_stars(original, starless, 0), original)
    assert seiza.stretch_rgb_stars(original, starless)[0, 0, 0] > stars[0, 0, 0]
    nebula = np.full_like(original, 0.2)
    result = seiza.screen_rgb_star_layer(nebula, stars)
    np.testing.assert_allclose(result, 1-(1-nebula)*(1-stars), atol=1e-7)
    np.testing.assert_array_equal(nebula, np.full_like(original, 0.2))
    for amount in [-1, 9, float('nan')]:
        with pytest.raises(ValueError):
            seiza.stretch_rgb_stars(original, starless, amount)
    with pytest.raises(ValueError):
        seiza.screen_rgb_star_layer(nebula, stars, 1.1)


def test_one_shot_color_stack_splits_into_planes_and_lines() -> None:
    ha, oiii = (1.0, 0.1, 0.05), (0.05, 1.0, 0.6)
    lines_in = np.array([[100.0, 50.0], [300.0, 20.0]])
    stack = (10.0 + lines_in @ np.array([ha, oiii])).astype(np.float32)[np.newaxis]
    red, green, blue = seiza.split_rgb(stack)
    np.testing.assert_array_equal(red, stack[..., 0])
    np.testing.assert_array_equal(green, stack[..., 1])
    np.testing.assert_array_equal(blue, stack[..., 2])
    responses = [dict(zip(("red", "green", "blue"), line)) for line in (ha, oiii)]
    lines, report = seiza.unmix_lines(stack, responses, noise=(1, 1, 1), sky=(10, 10, 10))
    np.testing.assert_allclose(lines[0], [[110, 310]], atol=1e-3)
    np.testing.assert_allclose(lines[1], [[60, 30]], atol=1e-3)
    assert len(report["weights"]) == 2 and report["lineSky"] == [10.0, 10.0]
    with pytest.raises(ValueError):
        seiza.unmix_lines(stack, [])
    with pytest.raises(ValueError):
        seiza.unmix_lines(stack, [responses[0], responses[0]], noise=(1, 1, 1))
    with pytest.raises(ValueError):
        seiza.split_rgb(stack[..., 0])
