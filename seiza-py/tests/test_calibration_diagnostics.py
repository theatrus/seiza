import numpy as np
import pytest

import seiza

fits = pytest.importorskip("astropy.io.fits")


def write(path, values, **headers):
    fits.writeto(path, np.broadcast_to(values, (120, 120)).astype("f4"), fits.Header(headers))
    return path


def test_dark_scale_and_off_centre_deficit(tmp_path):
    # A faint narrowband sky with a clipped rim and a deficit in one corner.
    sky = np.full((120, 120), 12.25)
    sky[:40, :40] = 11
    sky[:8, :] = sky[-8:, :] = sky[:, :8] = sky[:, -8:] = 0
    light = write(tmp_path / "light.fit", sky, EXPTIME=10, BUNIT="ADU", FILTER="Ha")
    bias = write(tmp_path / "bias.fit", 10)
    dark = write(tmp_path / "dark.fit", 14, EXPTIME=10)
    report = seiza.calibration_diagnostics(light, bias=bias, dark=dark, dark_exposure_seconds=20)
    assert report == {
        "sample_count": 3600,
        "units": "ADU",
        "raw_median": 12.25,
        "corrected_median": 0.25,
        "dark_scale": 0.5,
        "negative_fraction": pytest.approx(1 / 9),
        "indeterminate": None,
    }
    assert np.array_equal(fits.getdata(light), sky)


def test_unknown_exposure_and_normalized_samples(tmp_path):
    light = write(tmp_path / "light.fit", 0.125)
    dark = write(tmp_path / "dark.fit", 0.25, EXPTIME=10)
    report = seiza.calibration_diagnostics(light, dark=dark)
    assert report["indeterminate"] == "missing_exposure"
    assert report["sample_count"] == 0
    assert report["corrected_median"] is None
    assert report["dark_scale"] is None
    report = seiza.calibration_diagnostics(light, bias=write(tmp_path / "bias.fit", 0.25))
    assert report["units"] == "native"
    assert report["corrected_median"] == -0.125
    assert report["negative_fraction"] == 1


@pytest.mark.parametrize("key", ["GAIN", "OFFSET"])
def test_missing_exposure_does_not_hide_incompatible_masters(tmp_path, key):
    light = write(tmp_path / "light.fit", 100, **{key: 100})
    dark = write(tmp_path / "dark.fit", 80, **{key: 200})
    with pytest.raises(ValueError, match="sensor or readout"):
        seiza.calibration_diagnostics(light, dark=dark)


def test_light_override_scales_dark_without_editing_file(tmp_path):
    light = write(tmp_path / "light.fit", 510, XPOSURE=300, EXPTIME=200, EXPOSURE=100)
    original = light.read_bytes()
    masters = dict(bias=write(tmp_path / "bias.fit", 500),
                   dark=write(tmp_path / "dark.fit", 800, EXPTIME=300))
    report = seiza.calibration_diagnostics(light, exposure_seconds=60, **masters)
    assert report["dark_scale"] == pytest.approx(0.2)
    assert report["corrected_median"] == pytest.approx(-50)
    assert seiza.calibration_diagnostics(light, **masters)["dark_scale"] == 1
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="light exposure"):
            seiza.calibration_diagnostics(light, exposure_seconds=invalid)
    assert light.read_bytes() == original


def test_loaded_masters_survive_file_removal_and_check_each_light(tmp_path):
    bias = write(tmp_path / "bias.fit", 10, GAIN=100)
    dark = write(tmp_path / "dark.fit", 14, EXPTIME=100, GAIN=100)
    flat = write(tmp_path / "flat.fit", 1, FLATNORM=True, GAIN=100)
    first = write(tmp_path / "first.fit", 13, EXPTIME=20, GAIN=100)
    second = write(tmp_path / "second.fit", 16, EXPTIME=10, GAIN=100)
    wrong = write(tmp_path / "wrong.fit", 13, EXPTIME=20, GAIN=200)
    options = dict(bias=bias, dark=dark, flat=flat, dark_exposure_seconds=20)
    expected = seiza.calibration_diagnostics(first, **options)
    other = seiza.calibration_diagnostics(second, **options)
    masters = seiza.CalibrationMasters(**options)
    for path in (bias, dark, flat):
        path.unlink()

    assert masters.diagnostics(first) == expected
    assert masters.diagnostics(first, exposure_seconds=5)["corrected_median"] == 2
    with pytest.raises(ValueError, match="sensor or readout"):
        masters.diagnostics(wrong)
    with pytest.raises(ValueError, match="light exposure"):
        masters.diagnostics(first, exposure_seconds=0)
    assert masters.diagnostics(second) == other
    assert masters.diagnostics(first) == expected
    with pytest.raises(ValueError):
        seiza.CalibrationMasters(**options)


def test_loaded_masters_missing_exposure_is_local_to_each_call(tmp_path):
    light = write(tmp_path / "light.fit", 12)
    dark = write(tmp_path / "dark.fit", 8, EXPTIME=30)
    masters = seiza.CalibrationMasters(dark=dark)
    assert masters.diagnostics(light)["indeterminate"] == "missing_exposure"
    assert masters.diagnostics(light, exposure_seconds=30)["corrected_median"] == 4
    assert masters.diagnostics(light)["indeterminate"] == "missing_exposure"
    assert seiza.CalibrationMasters().diagnostics(light) == seiza.calibration_diagnostics(light)
