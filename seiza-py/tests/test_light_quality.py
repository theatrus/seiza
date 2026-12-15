import numpy as np
import pytest

import seiza


def test_quality_errors_and_empty_batch(tmp_path):
    assert seiza.classify_light_quality([]) == []
    with pytest.raises(ValueError):
        seiza.measure_light_quality(tmp_path / "missing.fit")
    with pytest.raises((ValueError, TypeError)):
        seiza.classify_light_quality([{}])


def test_quality_raw_frame(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "raw.fits"
    y, x = np.ogrid[-1:1:240j, -1:1:360j]
    dim = 600 - 18 * np.exp(-3 * (x*x + y*y))
    fits.writeto(path, dim.astype("f4"), fits.Header({"BAYERPAT": "RGGB"}))
    m = seiza.measure_light_quality(path, group="A", panel="P1", filter="H_a", exposure_s=300)
    assert m["channel"] == "H_a" and m["seconds"] == 300
    assert m["metrics"]["center_drop"] > 10
    assert m["dark_center"]
    other = seiza.measure_light_quality(path, group="B", filter="H_a", exposure_s=300)
    a, b, c = seiza.classify_light_quality([m, other, m])
    assert a == c and a["status"] == "Review"
    assert a["peers"] == 2 and b["peers"] == 1
    assert "dark_center" in a["flags"]
