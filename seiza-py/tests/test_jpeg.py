import numpy as np
import pytest

import seiza


def ramp(width=32, height=16, peak=4.0):
    across = np.linspace(0.0, peak, width, dtype=np.float32)
    return np.repeat(np.tile(across, (height, 1))[:, :, None], 3, axis=2)


def images_in(path):
    data = path.read_bytes()
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    return 1 + data.count(b"\xff\xd9\xff\xd8")


def test_save_jpeg_writes_an_sdr_jpeg_with_its_profile(tmp_path):
    path = tmp_path / "picture.jpg"
    shown = np.clip(ramp(peak=1.0), 0.0, 1.0)
    seiza.save_jpeg(path, shown, quality=90, profile=b"a profile's bytes")
    assert images_in(path) == 1
    assert b"a profile's bytes" in path.read_bytes()
    with pytest.raises(ValueError, match="red, green and blue"):
        seiza.save_jpeg(path, np.ascontiguousarray(shown[:, :, 0]))


def test_save_gain_map_jpeg_writes_the_rendition_and_the_gain_map(tmp_path):
    path = tmp_path / "hdr.jpg"
    stops = seiza.save_gain_map_jpeg(path, ramp(), quality=90, map_quality=90)
    # Four times SDR white, compressed to just under it: two stops.
    assert 1.9 < stops < 2.1
    assert images_in(path) == 2
    data = path.read_bytes()
    assert b"hdrgm:GainMapMax" in data
    assert b"urn:iso:std:iso:ts:21496:-1" in data
    # A picture with nothing above SDR white needs no headroom.
    assert seiza.save_gain_map_jpeg(tmp_path / "sdr.jpg", ramp(peak=0.5)) == 0.0


def test_the_srgb_curve_goes_there_and_back():
    for light in (0.0, 0.002, 0.2, 1.0):
        assert seiza.srgb_decode(seiza.srgb_encode(light)) == pytest.approx(light, abs=1e-5)
    assert seiza.srgb_encode(0.214) == pytest.approx(0.5, abs=2e-3)
    assert seiza.srgb_encode(2.0) == pytest.approx(1.0)
