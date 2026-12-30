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
