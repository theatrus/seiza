import numpy as np
import pytest

import seiza


def test_flag_transients_from_images():
    wcs = seiza.Wcs.from_center_scale_rotation((12, 10), (64, 64), 1)
    frames = []
    for i in range(5):
        image = np.zeros((128, 128), dtype=np.float32)
        image[30:33, 30:33] = 20
        image[80:83, 48 + i * 4:51 + i * 4] = 50
        frames.append(seiza.detect_frame(image, wcs, 2460000 + i / 96))
    flag, = seiza.flag_transients(frames)
    assert flag["kind"] == "moving"
    assert flag["east"] == pytest.approx(-16, abs=0.01)
    assert flag["matches"] is None
    assert len(flag["hits"]) == 5
    assert not seiza.flag_transients(frames, max_speed=10)
    with pytest.raises(ValueError, match="midpoint"):
        seiza.flag_transients(frames[::-1])


def test_stationary_needs_reference():
    frames = [dict(jd=2460000 + i / 48, sources=[[1, 2], [1, 2.1]]) for i in range(4)]
    assert seiza.flag_transients(frames) == []
    flag, = seiza.flag_transients(frames, reference=[[1, 2]])
    assert flag["kind"] == "stationary"
    assert flag["hits"] == [[i, 1] for i in range(4)]
    with pytest.raises(ValueError, match="reference"):
        seiza.flag_transients(frames, reference=[])
