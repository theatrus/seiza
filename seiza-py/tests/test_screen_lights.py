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


def write_sequence(folder, moving):
    fits = pytest.importorskip("astropy.io.fits")
    y, x = np.mgrid[:800, :960]
    stars = np.random.default_rng(702).integers(-320, 321, (2, 30))
    paths = []
    for i, shift in enumerate((-80, 0, 100)):
        if moving:
            # A faint foreground lane moves against fixed stars.
            sky = np.full((1920, 1080), 2000)
            sky[400:1000, 480 + 20 * i : 540 + 20 * i] = 1960
            shift = 0
        else:
            # A dark lane in nebulosity follows the stars.
            dx, dy = x - 480 - shift, y - 400
            sky = 2000 + 400 * np.exp(-(dx**2 + dy**2) / 20000)
            sky[(abs(dx) < 20) & (abs(dy) < 60)] = 2000
        sky[400 + stars[0], 480 + stars[1] + shift] += 50000 - 1000 * np.arange(30)
        path = folder / f"Light_Test_10.0s_LP_20241230-2200{i}0.fit"
        fits.writeto(path, sky.astype("u2"), fits.Header({"FILTER": "LP"}))
        paths.append(path)
    return paths


@pytest.mark.parametrize("moving", [True, False])
def test_groups_replace_folders_and_preserve_file_name_order(tmp_path, moving):
    paths = write_sequence(tmp_path, moving)
    expected = seiza.screen_lights(paths)
    isolated = seiza.screen_lights(paths, groups=["A", "a", "A"])
    if moving:
        assert expected[1]["finding"]["shadow"] == "moving"
        assert isolated[1]["finding"] is None
    else:
        assert expected[1]["cleared"] == "repeated_sky"
        assert isolated[1]["finding"]["shadow"] == "dark_patch"
        repeated = seiza.screen_lights([paths[0], paths[1], paths[1]], groups=["A"] * 3)
        assert repeated[1] == repeated[2] == isolated[1]

    # Directory order and input order both differ from capture order.
    for i, folder in enumerate(["z", "a", "m"]):
        (tmp_path / folder).mkdir()
        paths[i] = paths[i].rename(tmp_path / folder / paths[i].name)
    assert seiza.screen_lights(paths) == isolated
    order = [2, 0, 1]
    actual = seiza.screen_lights([paths[i] for i in order], groups=["session"] * 3)
    assert actual == [expected[i] for i in order]


def test_group_validation_and_progress(tmp_path):
    path = write_light(tmp_path / "clear.fit")
    heard = []
    with pytest.raises(ValueError, match="one group per path"):
        seiza.screen_lights([path], groups=[], progress=lambda *step: heard.append(step))
    with pytest.raises(ValueError, match="conflicting groups"):
        seiza.screen_lights([path, path], groups=["a", "b"])
    assert not heard
    with pytest.raises(ValueError, match="cancelled"):
        seiza.screen_lights([path], groups=["a"], cancel=lambda: True)
    results = seiza.screen_lights(
        [path, tmp_path / "missing.fit", path],
        groups=["a"] * 3,
        progress=lambda *step: heard.append(step),
    )
    assert heard == [(2, 3), (3, 3)]
    assert results[0] == results[2]
    assert results[0]["problem"] is None
    assert results[1]["problem"]
