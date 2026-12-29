from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

import seiza


def gradient(height: int = 72, width: int = 96) -> np.ndarray:
    y, x = np.mgrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]
    return np.asarray(0.2 + 0.08 * x - 0.04 * y, dtype=np.float32)


def test_background_model_corrects_without_requiring_a_model_image() -> None:
    image = gradient()
    image[20:23, 30:33] += 0.7
    model = seiza.fit_background(
        image,
        degree=1,
        samples_per_axis=9,
        sample_radius=2,
    )
    assert model.width == image.shape[1]
    assert model.height == image.shape[0]
    assert model.channels == 1
    assert model.diagnostics["accepted_samples"] > 10
    corrected = model.correct(image)
    assert corrected.dtype == np.float32
    assert corrected.shape == image.shape
    assert corrected[36, 3] == pytest.approx(corrected[36, -4], abs=0.003)
    background = model.render()
    assert background.shape == image.shape
    assert background[36, 3] == pytest.approx(image[36, 3], abs=0.003)


def test_background_model_accepts_a_structure_mask_and_preserves_nan() -> None:
    image = gradient(80, 80)
    mask = np.zeros(image.shape, dtype=np.bool_)
    image[20:60, 20:60] += 0.4
    mask[20:60, 20:60] = True
    image[0, 0] = np.nan
    model = seiza.fit_background(
        image,
        mask=mask,
        degree=1,
        samples_per_axis=9,
        sample_radius=2,
    )
    corrected = model.correct(image, mode="subtract")
    assert np.isnan(corrected[0, 0])
    assert all(not mask[y, x] for x, y, *_ in model.samples())


def test_catalog_mask_projects_legacy_objects_and_excludes_samples(tmp_path: Path) -> None:
    # A v1 catalog has a name and angular size but no ID or outlines.
    catalog = tmp_path / "objects.bin"
    catalog.write_bytes(
        b"SEIZAOB1"
        + struct.pack("<IBddffff", 1, 3, 10.0, 20.0, np.nan, 4.0, 1.0, 90.0)
        + struct.pack("<H5sH", 5, b"cloud", 0)
    )
    wcs = seiza.Wcs.from_center_scale_rotation((10.0, 20.0), (80.0, 50.0), 6.0)
    auto, info = seiza.background_catalog_mask(wcs, 161, 101, catalog_path=tmp_path)
    assert not auto.any()
    assert info["oversized"] == ["cloud"]
    mask, info = seiza.background_catalog_mask(wcs, 161, 101, catalog_path=tmp_path, names=["cloud"])
    assert mask.shape == (101, 161)
    assert mask.dtype == np.bool_
    assert mask[50, 98] and not mask[57, 80]
    assert info == {
        "extents": ["cloud"],
        "outlines": [],
        "oversized": [],
        "pixels": np.count_nonzero(mask),
    }
    padded, report = seiza.background_catalog_mask(
        wcs, 161, 101, catalog_path=catalog, names=["cloud"], padding=3
    )
    assert report["pixels"] > info["pixels"]
    assert padded[57, 80] and not padded[59, 80]
    image = gradient(101, 161)
    image[mask] += 0.6
    fit = seiza.fit_background(image, mask=padded, degree=1, sample_radius=2)
    assert all(not padded[y, x] for x, y, *_ in fit.samples())
    corrected = fit.correct(image)
    assert corrected[50, 80] - corrected[50, 10] == pytest.approx(0.6, abs=0.003)
    with pytest.raises(seiza.EngineError, match="absent"):
        seiza.background_catalog_mask(wcs, 161, 101, catalog_path=catalog, names=["absent"])


def test_background_model_rejects_unknown_correction_modes() -> None:
    image = gradient(48, 64)
    model = seiza.fit_background(image, degree=1, sample_radius=2)
    with pytest.raises(ValueError, match="subtract or divide"):
        model.correct(image, mode="future")


def test_background_model_exposes_automatic_selection_and_strength() -> None:
    height, width = 84, 112
    y, x = np.mgrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]
    image = np.asarray(
        0.3
        + 0.04 * x
        - 0.025 * y
        + 0.055 * np.sin(np.pi * x) * np.cos(np.pi * y / 2.0),
        dtype=np.float32,
    )
    model = seiza.fit_background(
        image,
        model="automatic",
        degree=2,
        rbf_smoothing=0.002,
        allow_radial_basis=True,
        minimum_improvement=0.08,
        samples_per_axis=14,
        sample_radius=1,
        search_steps=0,
    )
    assert model.model_kind == "radial_basis"
    assert model.diagnostics["model_selection"]["selected"] == "radial_basis"
    assert model.diagnostics["model_selection"]["candidates"][-1]["model"] == "radial_basis"
    unchanged = model.correct(image, strength=0.0)
    assert np.array_equal(unchanged, image)
    full = model.correct(image, strength=1.0)
    assert np.std(full) < np.std(image) * 0.1


def test_channels_fitted_apart_share_one_surface():
    y, x = np.mgrid[0:64, 0:96].astype(np.float32)
    u, v = x / 96 - 0.5, y / 64 - 0.5
    channels = [
        np.full((64, 96), 100.0, dtype=np.float32),
        (100.0 + 8.0 * u).astype(np.float32),
        (100.0 + 4.0 * u + 30.0 * (u * u + v * v)).astype(np.float32),
    ]
    models = [seiza.fit_background(channel, model="automatic", search_steps=0) for channel in channels]
    shared = seiza.select_shared_model(models)
    assert shared is not None
    assert shared["model"] in ("polynomial", "radial_basis")
    refit = [seiza.fit_background(channel, search_steps=0, **shared) for channel in channels]
    assert len({model.model_kind for model in refit}) == 1

    fixed = [seiza.fit_background(channel, model="polynomial", degree=1) for channel in channels]
    assert seiza.select_shared_model(fixed) is None


@pytest.mark.parametrize("mode", ["subtract", "divide"])
def test_a_corrected_rectangle_equals_that_rectangle_of_the_whole_image(mode: str) -> None:
    image = np.stack([gradient(), gradient() * 1.5, gradient() + 0.1], axis=-1)
    image = np.ascontiguousarray(image, dtype=np.float32)
    model = seiza.fit_background(image, degree=1, samples_per_axis=9, sample_radius=2)
    whole = model.correct(image, mode=mode, strength=0.7)
    x, y, width, height = 17, 9, 40, 23
    tile = np.ascontiguousarray(image[y : y + height, x : x + width])
    before = tile.copy()
    corrected = model.correct_region(tile, x, y, mode=mode, strength=0.7)
    assert corrected.dtype == np.float32
    assert corrected.shape == tile.shape
    assert np.array_equal(corrected, whole[y : y + height, x : x + width])
    assert np.array_equal(tile, before)


def test_a_rectangle_outside_the_fitted_image_is_refused() -> None:
    image = gradient()
    model = seiza.fit_background(image, degree=1, samples_per_axis=9, sample_radius=2)
    tile = np.ascontiguousarray(image[:16, :32])
    with pytest.raises(seiza.EngineError, match="outside the fitted"):
        model.correct_region(tile, image.shape[1] - 31, 0)
    with pytest.raises(seiza.EngineError, match="outside the fitted"):
        model.correct_region(tile, 0, image.shape[0] - 15)
    with pytest.raises(ValueError, match="channel count"):
        model.correct_region(np.zeros((4, 4, 3), dtype=np.float32), 0, 0)


def test_multiscale_model_follows_a_glow_and_a_reference_scales_to_the_image() -> None:
    rng = np.random.default_rng(7)
    height, width = 256, 384
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    glow = 0.03 * np.exp(-(((width - x) / width) ** 2 + (y / height) ** 2) / 0.18)
    sky = np.zeros((height, width), dtype=np.float32)
    for _ in range(120):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        sky += rng.uniform(0.05, 0.5) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 4.5)
    noise = lambda: rng.normal(0.0, 0.002, (height, width))
    image = np.asarray(0.1 + 2.0 * sky + glow + noise(), dtype=np.float32)
    reference = np.asarray(0.03 + 0.5 * sky + noise(), dtype=np.float32)

    model = seiza.fit_background(image, model="multiscale", scale=0.125)
    assert model.model_kind == "grid"
    rendered = model.render()
    error = rendered - glow
    assert np.std(error) < 0.002

    against = seiza.fit_background(image, model="multiscale", scale=0.125, reference=reference)
    assert abs(against.diagnostics["reference_scale"][0] / 4.0 - 1.0) < 0.1
    assert np.std(against.render() - glow) < 0.002

    with pytest.raises(seiza.EngineError, match="multiscale"):
        seiza.fit_background(image, reference=reference)
    with pytest.raises(ValueError, match="shape"):
        seiza.fit_background(image, model="multiscale", reference=reference[:100])


def test_reference_mosaic_keeps_slope_and_reports_additive_offsets() -> None:
    sky = gradient(120, 180)
    left = sky + np.float32(0.07)
    right = sky - np.float32(0.03)
    left[:, 110:] = np.nan
    right[:, :70] = np.nan
    left[:3, :5] = np.nan
    ref, offsets = seiza.combine_background_references([left, right])
    np.testing.assert_allclose(offsets, [[-0.05], [0.05]], atol=1e-7)
    assert ref.dtype == np.float32
    assert np.isnan(ref[:3, :5]).all()
    np.testing.assert_allclose(ref[3:], sky[3:] + 0.02, atol=1e-7)
    with pytest.raises(ValueError, match="same shape"):
        seiza.combine_background_references([left, right[:-1]])
    with pytest.raises(ValueError, match="at least one"):
        seiza.combine_background_references([])
    right[:, :115] = np.nan
    with pytest.raises(seiza.EngineError, match="disconnected"):
        seiza.combine_background_references([left, right])


def test_wavelet_and_illumination_fit_matched_structure() -> None:
    y, x = np.mgrid[:288, :384]
    ref = np.asarray(0.1 + 0.024 * np.sin(0.046 * x) * np.cos(0.064 * y), dtype=np.float32)
    target = np.asarray(0.3 + 1.7 * ref + 0.08 * x / 384, dtype=np.float32)
    fit = seiza.fit_background(target, reference=ref, model="wavelet")
    assert fit.model_kind == "grid"
    assert fit.diagnostics["reference_scale"] == pytest.approx([1.7], rel=0.01)
    match = fit.diagnostics["matching"]
    assert match["mode"] == "subtract" and match["levels"] > 1
    assert match["coverage"] > 0.8 and match["matches"][0] > 30
    assert match["correlation"][0] > 0.99 and match["diffuse"] == [False]
    residual = fit.correct(target) - 1.7 * ref
    assert residual.std() < 0.0001
    manual = seiza.fit_background(
        target, reference=ref, model="wavelet", reference_scale=[1.7], scale=0.0625
    )
    assert manual.diagnostics["matching"]["matches"] == [0]
    assert "correlation" not in manual.diagnostics["matching"]
    with pytest.raises(seiza.EngineError, match="subtract"):
        manual.correct(target, mode="divide")
    illumination = seiza.fit_background(target, reference=ref, model="illumination")
    assert illumination.diagnostics["matching"]["mode"] == "divide"
    np.testing.assert_allclose(illumination.correct(target, mode="divide"), target, atol=0.0001)
    with pytest.raises(seiza.EngineError, match="divide"):
        illumination.correct(target)


def test_regions_exclude_a_reference_artifact_without_masking_the_correction() -> None:
    y, x = np.mgrid[:288, :384]
    sky = np.asarray(0.1 + 0.024 * np.sin(0.046 * x) * np.cos(0.064 * y), dtype=np.float32)
    target = np.asarray(0.3 + sky + 0.08 * x / 384, dtype=np.float32)
    ref = sky.copy()
    ref[132:156, 180:204] += 0.8
    ref[65:79, 79:102] -= 0.5
    regions = [
        {"kind": "ellipse", "center": [0.5, 0.5], "radii": [0.15, 0.09], "rotation_deg": 30},
        {"kind": "polygon", "points": [[0.16, 0.16], [0.32, 0.16], [0.32, 0.33], [0.16, 0.33]]},
    ]
    fit = seiza.fit_background(
        target, reference=ref, model="wavelet", reference_scale=[1.0], protected_regions=regions
    )
    assert fit.diagnostics["protected_regions"] == 2
    assert 0.6 < fit.diagnostics["matching"]["coverage"] < 0.95
    assert np.ptp(fit.correct(target) - sky) < 0.001
    with pytest.raises(seiza.EngineError, match="polygon"):
        seiza.fit_background(target, protected_regions=[{"kind": "polygon", "points": []}])


def test_wavelet_needs_a_reference_and_a_supported_scale() -> None:
    target = gradient(128, 128)
    ref = np.zeros_like(target)
    with pytest.raises(seiza.EngineError, match="registered reference"):
        seiza.fit_background(target, model="wavelet")
    with pytest.raises(seiza.EngineError, match="shared structure"):
        seiza.fit_background(target, model="wavelet", reference=ref)
    with pytest.raises(seiza.EngineError, match="positive"):
        seiza.fit_background(target, model="wavelet", reference=ref, reference_scale=[0.0])
    with pytest.raises(ValueError, match="wavelet"):
        seiza.fit_background(target, model="multiscale", reference=ref, reference_scale=[1.0])
