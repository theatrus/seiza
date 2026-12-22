import numpy as np
import pytest

import seiza


def write_light(path, shadow=False, dtype="u2"):
    fits = pytest.importorskip("astropy.io.fits")
    y, x = np.mgrid[:600, :500]
    sky = 2000 + x // 4 + y // 8
    sky[(x % 47 == 0) & (y % 43 == 0)] = 60000
    if shadow:
        sky[100:180, 460:] = 1600
    fits.writeto(path, sky.astype(dtype), fits.Header({"FILTER": "LP"}))
    return path


def test_lights_come_back_in_order_with_their_findings(tmp_path):
    paths = [
        write_light(tmp_path / "shadow.fit", shadow=True),
        tmp_path / "missing.fit",
        write_light(tmp_path / "float.fit", dtype="f4"),
        write_light(tmp_path / "clear.fit"),
    ]
    heard = []
    results = seiza.screen_lights(paths, progress=lambda *step: heard.append(step))
    assert heard == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert [r["problem"] is None for r in results] == [True, False, False, True]
    assert results[0]["finding"] == {"flag": "obstruction", "shadow": "dark_patch"}
    assert results[0]["shadow_contrast"] > 0.04
    assert results[0]["cleared"] is None
    assert "16-bit" in results[2]["problem"]
    assert results[3]["finding"] is None


def test_cancel_and_a_failing_callback_stop_the_work(tmp_path):
    path = write_light(tmp_path / "clear.fit")
    with pytest.raises(ValueError, match="cancelled"):
        seiza.screen_lights([path], cancel=lambda: True)

    def fail(completed, total):
        raise RuntimeError("stop here")

    with pytest.raises(RuntimeError, match="stop here"):
        seiza.screen_lights([path], progress=fail)
