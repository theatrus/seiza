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
    dim += np.tile([[300, 0], [0, -300]], (120, 180))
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
        assert measurements[-1]["metrics"]["stars"] == count

    results = seiza.classify_light_quality(measurements)
    assert [r["peers"] for r in results] == [2, 2, 1]
    assert all(r["status"] == "Unscored" and not r["flags"] for r in results)
    # Same coordinates still support comparison when no scale was supplied.
    repeated = seiza.classify_light_quality([measurements[0]] * 3)
    assert all(r["status"] == "OK" and r["peers"] == 3 for r in repeated)


def test_quality_uses_valid_exposure_and_filter_fallbacks(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "light.fits"
    for primary, expected in [(30, 30), (0, 60), (-1, 60)]:
        header = fits.Header({"EXPTIME": primary, "EXPOSURE": 60, "FILTER": " Ha "})
        fits.writeto(path, np.full((80, 80), 600, dtype="u2"), header, overwrite=True)
        m = seiza.measure_light_quality(path, exposure_s=float("nan"), filter="  ")
        assert (m["seconds"], m["channel"]) == (expected, "Ha")
        m = seiza.measure_light_quality(path, exposure_s=10, filter="  OIII ")
        assert (m["seconds"], m["channel"]) == (10, "OIII")


def test_camera_and_normalized_floats_have_the_same_scale(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    header = fits.Header({"EXPTIME": 300, "FILTER": "Ha", "PIERSIDE": "East"})
    y, x = np.ogrid[:480, :480]
    pixels = 600 + np.random.default_rng(6).normal(0, 3, (480, 480))
    # Broad, nearly equal peaks are nowhere near camera saturation.
    for j in range(36):
        dx, dy = x - (40 + 80 * (j % 6)), y - (40 + 80 * (j // 6))
        pixels += 4000 * np.exp(-(dx*dx + dy*dy) / 50)
    pixels = pixels.round().astype("u2")
    pixels[:120, :240] = 450
    measurements = []
    for i, data in enumerate([pixels, pixels.astype("f4"), pixels.astype("f4") / 65535]):
        path = tmp_path / f"scale-{i}.fits"
        fits.writeto(path, data, header)
        m = seiza.measure_light_quality(path, panel="A")
        measurements.append(m)
        assert m["metrics"]["stars"] >= 20
        assert m["metrics"]["stars"] == measurements[0]["metrics"]["stars"]
        assert m["metrics"]["contrast"] == pytest.approx(measurements[0]["metrics"]["contrast"])
        assert m["background"][0] == pytest.approx(-0.25, abs=0.01)
    results = seiza.classify_light_quality(measurements)
    assert all(r["status"] == "OK" and r["peers"] == 3 for r in results)

    header["SATURATE"] = 3500
    path = tmp_path / "saturated.fits"
    fits.writeto(path, pixels.astype("f4"), header)
    assert seiza.measure_light_quality(path)["metrics"]["stars"] < 8


def test_regional_checks_follow_orientation_but_star_counts_use_all_visits(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    y, x = np.ogrid[:320, :320]
    image = np.random.default_rng(44).normal(600, 3, (320, 320))
    for j in range(25):
        dx, dy = x - (32 + 64 * (j % 5)), y - (32 + 64 * (j // 5))
        image += 2000 * np.exp(-(dx*dx + dy*dy) / 18)
    image[:80, :160] = 480
    measurements = []
    for i, sign in enumerate([1, 1, -1, 1]):
        header = fits.Header({
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRVAL1": 89, "CRVAL2": 30, "CRPIX1": 160.5, "CRPIX2": 160.5,
            "CD1_1": -0.001 * sign, "CD1_2": 0., "CD2_1": 0., "CD2_2": -0.001 * sign,
            "FILTER": "Ha", "EXPTIME": 300,
        })
        path = tmp_path / f"visit-{i}.fits"
        fits.writeto(path, (image if i < 2 else image[::-1, ::-1]).astype("u2"), header)
        measurements.append(seiza.measure_light_quality(path))
    results = seiza.classify_light_quality(measurements)
    assert all(r["peers"] == 4 for r in results)
    assert results[2]["status"] == "OK"
    assert results[3]["flags"] == ["obstruction"]


def test_quality_uses_property_only_xisf_solution_and_filter(tmp_path):
    def vector(name, dims, values):
        kind = "F64Matrix" if "rows" in dims else "F64Vector"
        raw = np.asarray(values, dtype="<f8").tobytes().hex()
        return (f'<Property id="AstrometricSolution:{name}" type="{kind}" '
                f'{dims} location="inline:hex">{raw}</Property>')

    pixels = np.full((80, 80), 600 / 65535, dtype="<f4").tobytes()
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
        '<Image geometry="80:80:1" sampleFormat="Float32" bounds="0:1" '
        f'colorSpace="Gray" location="attachment:4096:{len(pixels)}">'
        '<FITSKeyword name="FILTER" value="&apos;  &apos;"/>'
        '<Property id="Instrument:Filter:Name" type="String"> Ha </Property>'
        '<Property id="AstrometricSolution:Version" type="String">1.3</Property>'
        '<Property id="AstrometricSolution:ProjectionSystem" type="String">Gnomonic</Property>'
        + vector("ReferenceCelestialCoordinates", 'length="2"', [82, 33])
        + vector("ReferenceImageCoordinates", 'length="2"', [40, 40])
        + vector("LinearTransformationMatrix", 'rows="2" columns="2"', [-0.001, 0, 0, 0.001])
        + "</Image></xisf>"
    ).encode()
    path = tmp_path / "property.xisf"
    head = b"XISF0100" + len(xml).to_bytes(4, "little") + bytes(4) + xml
    path.write_bytes(head.ljust(4096, b"\0") + pixels)
    m = seiza.measure_light_quality(path)
    assert m["channel"] == "Ha"
    assert m["sky"] == pytest.approx(600)
    assert m["field"]["ra"] == pytest.approx(82)
    assert m["field"]["dec"] == pytest.approx(33)
    assert m["field"]["radius"] > 0


def star_field():
    y, x = np.ogrid[:240, :240]
    image = np.random.default_rng(31).normal(20, 1, (240, 240))
    for j in range(16):
        dx, dy = x - (30 + 60 * (j % 4)), y - (30 + 60 * (j // 4))
        image += 190 * np.exp(-(dx*dx + dy*dy) / 18)
    return image.round().astype("u1")


def test_byte_camera_scaling_applies_exactly_once(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    pixels = star_field()
    paths = [tmp_path / f"byte-{i}.fits" for i in range(3)]
    hdu = fits.PrimaryHDU(pixels)
    hdu.header["BSCALE"] = 4
    hdu.header["BZERO"] = 600
    hdu.writeto(paths[0])
    fits.writeto(paths[1], pixels.astype("u2") * 4 + 600)
    fits.writeto(paths[2], pixels)
    scaled, physical, byte = map(seiza.measure_light_quality, paths)
    assert scaled["sky"] == physical["sky"] == 680
    assert byte["sky"] == 20 * 257
    assert scaled["metrics"] == physical["metrics"]
    assert scaled["metrics"]["stars"] == byte["metrics"]["stars"] == 16


@pytest.mark.parametrize("bits", [32, 64])
def test_high_range_integer_fits_keeps_star_contrast(tmp_path, bits):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / f"wide-{bits}.fits"
    # FITS uses signed storage and BZERO for unsigned data.
    unit = (2**bits - 1) // 65535
    pixels = star_field().astype(f"u{bits // 8}") * (30 * unit)
    fits.writeto(path, pixels)
    m = seiza.measure_light_quality(path)
    assert m["sky"] == pytest.approx(600)
    assert m["metrics"]["stars"] == 16


def write_integer_xisf(path, pixels, cards):
    raw = pixels.tobytes()
    keys = "".join(f'<FITSKeyword name="{k}" value="{v}"/>' for k, v in cards.items())
    height, width = pixels.shape
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
        f'<Image geometry="{width}:{height}:1" sampleFormat="UInt{pixels.itemsize * 8}" '
        f'colorSpace="Gray" location="attachment:4096:{len(raw)}">'
        f'{keys}</Image></xisf>'
    ).encode()
    head = b"XISF0100" + len(xml).to_bytes(4, "little") + bytes(4) + xml
    path.write_bytes(head.ljust(4096, b"\0") + raw)


@pytest.mark.parametrize("bits", [32, 64])
def test_wide_xisf_preserves_stars_metadata_and_saturation(tmp_path, bits):
    path = tmp_path / "wide.xisf"
    adu = star_field().astype("<u2") * 30
    # Encode identical 16-bit samples across the declared unsigned range.
    unit = (2**bits - 1) // 65535
    pixels = adu.astype(f"<u{bits // 8}") * unit
    cards = {"filter": "'Ha'", "xposure": "300", "instrume": "'Cam A'",
             "exptime": "0", "pierside": "'East'", "rotpos": "45"}
    write_integer_xisf(path, pixels, cards)
    m = seiza.measure_light_quality(path, panel="P1")
    assert m["channel"] == "Ha" and m["seconds"] == 300
    assert m["setup"]["camera"] == "Cam A" and m["orientation"]["angle"] == 45
    assert m["sky"] == pytest.approx(600)
    assert m["metrics"]["stars"] == 16
    write_integer_xisf(path, pixels, dict(cards, instrume="'Cam B'", exptime="120"))
    other = seiza.measure_light_quality(path, panel="P1")
    assert other["seconds"] == 120
    other = seiza.measure_light_quality(path, panel="P1", exposure_s=300)
    assert [r["peers"] for r in seiza.classify_light_quality([m, other, m])] == [2, 1, 2]
    write_integer_xisf(path, pixels, dict(cards, saturate=str(4000 * unit)))
    assert seiza.measure_light_quality(path)["metrics"]["stars"] == 0


def test_one_clipped_bayer_channel_disqualifies_a_star(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "raw.fits"
    raw = star_field().astype("u2") * 30
    # A single clipped red pixel per star stays below the limit in luminance.
    raw[30::60, 30::60] = 20000
    for limit, expected in [(65535, 16), (19000, 0)]:
        header = fits.Header({"BAYERPAT": "RGGB", "SATURATE": limit})
        fits.writeto(path, raw, header, overwrite=True)
        m = seiza.measure_light_quality(path)
        assert m["metrics"]["stars"] == expected
        assert sum(m["occupancy"]) == expected
        assert (m["preview_star"] is None) == (expected == 0)
