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


def test_different_pointings_without_pixel_scale(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    measurements = []
    y, x = np.ogrid[:400, :400]
    for i, (ra, count) in enumerate([(80, 100), (80, 100), (96, 25)]):
        pixels = 600 + np.random.default_rng(i + 3).normal(0, 3, (400, 400))
        for j in range(count):
            dx, dy = x - (30 + 36 * (j % 10)), y - (30 + 36 * (j // 10))
            pixels += 800 * np.exp(-(dx*dx + dy*dy) / 5)
        path = tmp_path / f"light-{i}.fits"
        header = fits.Header({"RA": ra, "DEC": 30, "FILTER": "Ha", "EXPTIME": 300, "OBJECT": "Auriga"})
        fits.writeto(path, pixels.astype("f4"), header)
        measurements.append(seiza.measure_light_quality(path))

    results = seiza.classify_light_quality(measurements)
    assert [r["peers"] for r in results] == [2, 2, 1]
    assert all(r["status"] == "Unscored" and not r["flags"] for r in results)
    # Same coordinates still support comparison when no scale was supplied.
    repeated = seiza.classify_light_quality([measurements[0]] * 3)
    assert all(r["status"] == "OK" and r["peers"] == 3 for r in repeated)
