import numpy as np
import pytest

import seiza


def test_registered_background_uses_matched_masters_and_preserves_raw_metrics(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    header = fits.Header({
        "EXPTIME": 300., "FILTER": "Ha", "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
        "CRVAL1": 80., "CRVAL2": 30., "CRPIX1": 200.5, "CRPIX2": 200.5,
        "CD1_1": -0.00075, "CD1_2": 0., "CD2_1": 0., "CD2_2": 0.00075,
    })
    bias = tmp_path / "bias.fits"
    flat = tmp_path / "flat.fits"
    path = tmp_path / "light.fits"
    y, x = np.ogrid[:400, :400]
    response = np.broadcast_to(0.8 + x / 1000., (400, 400))
    fits.writeto(bias, np.full((400, 400), 480., dtype="f4"))
    fits.writeto(flat, response.astype("f4"), fits.Header({"FLATNORM": True}))
    calibration = dict(bias=str(bias), flat=str(flat), fixed_camera=True)
    field = 150 + np.random.default_rng(1).normal(0, 3, (400, 400))
    for j in range(100):
        dx, dy = x - (30 + 36 * (j % 10)), y - (30 + 36 * (j // 10))
        field += 800 * np.exp(-(dx*dx + dy*dy) / 5)
    measured = []
    for i in range(7):
        signal = field + i * 3
        if i == 6:
            signal[45:150, 45:150] += 24
        fits.writeto(path, (480 + signal * response).astype("f4"), header, overwrite=True)
        m = seiza.measure_light_quality(path, background_calibration=calibration)
        assert m["metrics"]["stars"] >= 8
        assert "calibrated_grid" in m
        measured.append(m)
    raw = seiza.measure_light_quality(path)
    assert measured[-1]["metrics"] == raw["metrics"]
    assert "calibrated_grid" not in raw
    scores = seiza.classify_light_quality(measured)
    assert all(r["status"] == "OK" for r in scores[:-1])
    assert "Bright patch" in scores[-1]["reason"]
    assert "background" in scores[-1]["flags"]
    with pytest.raises(ValueError, match="background calibration"):
        seiza.measure_light_quality(path, background_calibration=dict(calibration, bias="missing.fit"))
    # The host's filter is authoritative even when FILTER is missing or stale.
    fits.writeto(flat, response.astype("f4"), fits.Header({"FLATNORM": True, "FILTER": "OIII"}),
                 overwrite=True)
    corrected = seiza.measure_light_quality(path, filter="OIII", background_calibration=calibration)
    assert corrected["channel"] == "OIII" and "calibrated_grid" in corrected
    for label in ("OIII", None):
        if label is None:
            del header["FILTER"]
        else:
            header["FILTER"] = label
        fits.writeto(path, (480 + field * response).astype("f4"), header, overwrite=True)
        with pytest.raises(ValueError, match="filter"):
            seiza.measure_light_quality(path, filter="Ha", background_calibration=calibration)
    fits.writeto(path, field.astype("f4"), overwrite=True)
    assert "calibrated_grid" not in seiza.measure_light_quality(path, background_calibration=calibration)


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


@pytest.mark.parametrize("use_wcs", [True, False])
def test_regional_checks_follow_orientation_but_star_counts_use_all_visits(tmp_path, use_wcs):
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
        flipped = image[::-1, ::-1]
        if not use_wcs:
            header = fits.Header({
                "RA": 89., "DEC": 30., "PIXSCALE": 3.6, "PIERSIDE": "East", "ROTATOR": 45.,
                "ROWORDER": "TOP-DOWN" if sign > 0 else "BOTTOM-UP",
                "FILTER": "Ha", "EXPTIME": 300,
            })
            flipped = image[::-1]
        path = tmp_path / f"visit-{i}.fits"
        fits.writeto(path, (image if i < 2 else flipped).astype("u2"), header)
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


@pytest.mark.parametrize("divisor", [65535, 65536])
def test_normalized_integer_fits_matches_float(tmp_path, divisor):
    fits = pytest.importorskip("astropy.io.fits")
    pixels = star_field().astype("i4") * 30
    hdu = fits.PrimaryHDU((pixels - 32768).astype("i2"))
    hdu.header["BSCALE"] = 1 / divisor
    hdu.header["BZERO"] = 32768 / divisor
    hdu.writeto(tmp_path / "scaled.fits")
    fits.writeto(tmp_path / "float.fits", pixels.astype("f4") / divisor)
    scaled = seiza.measure_light_quality(tmp_path / "scaled.fits")
    floating = seiza.measure_light_quality(tmp_path / "float.fits")
    assert scaled["metrics"]["stars"] == floating["metrics"]["stars"] == 16
    assert scaled["sky"] == pytest.approx(floating["sky"], abs=0.01)
    assert scaled["metrics"]["contrast"] == pytest.approx(floating["metrics"]["contrast"], abs=0.01)


def measure_fits(tmp_path, pixels, **keywords):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "camera.fits"
    hdu = fits.PrimaryHDU(pixels)
    hdu.header.update({"FILTER": "Ha", "EXPTIME": 300, **keywords})
    hdu.writeto(path, overwrite=True)
    return seiza.measure_light_quality(path, panel="P1")


@pytest.mark.parametrize("dtype", ["i4", "u4", "i8", "f4"])
def test_camera_adu_in_wider_storage(tmp_path, dtype):
    pixels = star_field().astype("u2") * 30
    camera = measure_fits(tmp_path, pixels, SATURATE=65535)
    wide = measure_fits(tmp_path, pixels.astype(dtype), SATURATE=65535)
    assert wide["metrics"]["stars"] == camera["metrics"]["stars"] == 16
    assert wide["metrics"]["contrast"] == camera["metrics"]["contrast"]
    assert wide["sky"] == camera["sky"] == 600
    assert all(r["status"] == "OK" for r in seiza.classify_light_quality([wide, camera, camera]))


@pytest.mark.parametrize("factor", [65536, 65537])
def test_shifted_and_full_range_u32_match_partial_range_u16(tmp_path, factor):
    data = star_field().astype("u2") * 30
    narrow = measure_fits(tmp_path, data, SATURATE=16000)
    wide = measure_fits(tmp_path, data.astype("u4") * factor, SATURATE=16000 * factor)
    assert wide["sky"] == pytest.approx(narrow["sky"])
    assert wide["metrics"]["contrast"] == pytest.approx(narrow["metrics"]["contrast"])
    results = seiza.classify_light_quality([narrow, wide, wide])
    assert all(r["status"] == "OK" for r in results)


@pytest.mark.parametrize("dtype", ["f4", "f8", "i4"])
def test_high_camera_background_keeps_physical_values_and_detects_stars(tmp_path, dtype):
    high = (star_field().astype("i4") * 120 + 77600).astype(dtype)
    reference = measure_fits(tmp_path, high / 4, SATURATE=262143 / 4)
    m = measure_fits(tmp_path, high, SATURATE=262143)
    assert m["sky"] == 80000
    assert m["metrics"]["stars"] == reference["metrics"]["stars"] == 16
    assert m["metrics"]["contrast"] == 4 * reference["metrics"]["contrast"]
    # The original samples and the detector must apply the same cutoff.
    high[30::60, 30::60] = 262143
    clipped = measure_fits(tmp_path, high, SATURATE=262143)
    assert clipped["metrics"]["stars"] == 0
    assert clipped["preview_star"] is None


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_high_float_sky_requires_a_camera_limit(tmp_path, dtype):
    high = (star_field().astype("i4") * 120 + 77600).astype(dtype)
    with pytest.raises(ValueError, match="SATURATE or SATLEVEL"):
        measure_fits(tmp_path, high)
    measured = measure_fits(tmp_path, high, SATLEVEL=262143)
    assert measured["sky"] == 80000
    assert measured["metrics"]["stars"] == 16


def test_byte_camera_adu_in_wider_storage_does_not_cause_haze(tmp_path):
    pixels = star_field()
    narrow = measure_fits(tmp_path, pixels, SATURATE=255)
    wide = measure_fits(tmp_path, pixels.astype("u2"), SATLEVEL=255)
    assert narrow["metrics"]["stars"] == wide["metrics"]["stars"] == 16
    assert narrow["metrics"]["contrast"] == wide["metrics"]["contrast"]
    results = seiza.classify_light_quality([narrow, narrow, wide])
    assert all(r["status"] == "OK" and r["peers"] == 3 for r in results)


def test_same_center_with_coarse_pixel_scales_keeps_distinct_fields(tmp_path):
    pixels = star_field().astype("u2") * 30
    a, b = [
        measure_fits(tmp_path, pixels, RA=89., DEC=30., PIXSCALE=scale)
        for scale in (125., 250.)
    ]
    assert a["field"]["radius"] == b["field"]["radius"] == 0
    results = seiza.classify_light_quality([a, b, b])
    assert [r["peers"] for r in results] == [1, 2, 2]


def test_panel_without_coordinates_matches_pixel_scale(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "panel.fits"
    measurements = []
    for scale in [0.61, 1.19, 1.19, None]:
        header = fits.Header({"EXPTIME": 300, "FILTER": "Ha"})
        if scale is not None:
            header["PIXSCALE"] = scale
        fits.writeto(path, star_field(), header, overwrite=True)
        measurements.append(seiza.measure_light_quality(path, panel="P1"))
    results = seiza.classify_light_quality(measurements)
    assert [r["peers"] for r in results] == [1, 2, 2, 1]


def write_xisf(path, pixels, cards):
    raw = pixels.tobytes()
    keys = "".join(f'<FITSKeyword name="{k}" value="{v}"/>' for k, v in cards.items())
    height, width = pixels.shape
    sample = "Float" if pixels.dtype.kind == "f" else "UInt"
    bounds = 'bounds="0:1" ' if sample == "Float" else ""
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
        f'<Image geometry="{width}:{height}:1" sampleFormat="{sample}{pixels.itemsize * 8}" '
        f'{bounds}colorSpace="Gray" location="attachment:4096:{len(raw)}">'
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
    write_xisf(path, pixels, cards)
    m = seiza.measure_light_quality(path, panel="P1")
    assert m["channel"] == "Ha" and m["seconds"] == 300
    assert m["setup"]["camera"] == "Cam A" and m["orientation"]["angle"] == 45
    assert m["sky"] == pytest.approx(600)
    assert m["metrics"]["stars"] == 16
    write_xisf(path, pixels, dict(cards, instrume="'Cam B'", exptime="120"))
    other = seiza.measure_light_quality(path, panel="P1")
    assert other["seconds"] == 120
    other = seiza.measure_light_quality(path, panel="P1", exposure_s=300)
    assert [r["peers"] for r in seiza.classify_light_quality([m, other, m])] == [2, 1, 2]
    write_xisf(path, pixels, dict(cards, saturate=str(4000 * unit)))
    assert seiza.measure_light_quality(path)["metrics"]["stars"] == 0


def test_partial_saturation_does_not_rescale_contrast(tmp_path):
    path = tmp_path / "partial.xisf"
    measurements = []
    for dtype, unit in [("<u2", 1), ("<u4", 65537)]:
        pixels = star_field().astype(dtype) * (30 * unit)
        write_xisf(path, pixels, {"FILTER": "'Ha'", "EXPTIME": 300, "SATURATE": 16000 * unit})
        measurements.append(seiza.measure_light_quality(path, panel="P1"))
    narrow, wide = measurements
    assert narrow["metrics"]["contrast"] == pytest.approx(wide["metrics"]["contrast"])
    results = seiza.classify_light_quality([narrow, wide, wide])
    assert all(r["status"] == "OK" and r["peers"] == 3 for r in results)


def test_unquoted_xisf_text_reaches_pointing_and_setup(tmp_path):
    path = tmp_path / "text.xisf"
    cards = {"filter": "Ha", "instrume": "Cam A", "object": "Auriga", "pierside": "East",
             "rotpos": 45, "roworder": "BOTTOM-UP", "objctra": "06 00 00", "objctdec": "+33 00 00"}
    write_xisf(path, star_field(), cards)
    m = seiza.measure_light_quality(path)
    assert m["channel"] == "Ha"
    assert m["setup"]["camera"] == "Cam A" and m["setup"]["object"] == "Auriga"
    assert m["field"]["ra"] == pytest.approx(90)
    assert m["field"]["dec"] == pytest.approx(33)
    assert m["orientation"]["east"] and m["orientation"]["bottom_up"]


@pytest.mark.parametrize("keyword", ["SATURATE", "SATLEVEL"])
def test_normalized_xisf_accepts_adu_and_normalized_limits(tmp_path, keyword):
    path = tmp_path / "normalized.xisf"
    pixels = star_field().astype("<f4") * 30 / 65535
    for limit, expected in [(3500, 0), (3500 / 65535, 0), (16000, 16), (16000 / 65535, 16)]:
        write_xisf(path, pixels, {keyword: limit})
        assert seiza.measure_light_quality(path)["metrics"]["stars"] == expected


@pytest.mark.parametrize("extension", ["fits", "xisf"])
@pytest.mark.parametrize("keyword", ["SATURATE", "SATLEVEL"])
@pytest.mark.parametrize("bits", [8, 16, 18, 32])
def test_normalized_camera_limits_match_unit_limits(tmp_path, extension, keyword, bits):
    path = tmp_path / f"normalized.{extension}"
    full = 2**bits - 1
    pixels = star_field().astype("<f4") / 255
    for clipped in [False, True]:
        if clipped:
            # A single clipped pixel can be hidden by hot-pixel filtering.
            pixels[30::60, 30::60] = 1.
        for limit in (full, 1.):
            if extension == "fits":
                m = measure_fits(tmp_path, pixels, **{keyword: limit})
            else:
                write_xisf(path, pixels, {keyword: limit})
                m = seiza.measure_light_quality(path)
            assert m["sky"] == pytest.approx(20 * 257)
            assert m["metrics"]["stars"] == (0 if clipped else 16)
            assert (m["preview_star"] is None) == clipped


@pytest.mark.parametrize("extension", ["fits", "xisf"])
@pytest.mark.parametrize("keyword", ["SATURATE", "SATLEVEL"])
def test_normalized_u32_limit_keeps_the_last_adu(tmp_path, extension, keyword):
    full = 2**32 - 1
    pixels = star_field().astype("<f4") / 255
    path = tmp_path / f"u32.{extension}"
    if extension == "fits":
        fits = pytest.importorskip("astropy.io.fits")
        fits.writeto(path, pixels, fits.Header({keyword: full}))
    else:
        write_xisf(path, pixels, {keyword: full})
    m = seiza.measure_light_quality(path, normalized_full_scale=full)
    assert m["metrics"]["stars"] == 16
    with pytest.raises(ValueError, match="exceeds normalized_full_scale"):
        seiza.measure_light_quality(path, normalized_full_scale=full - 1)


@pytest.mark.parametrize("full, limit, stars", [
    (255, 200, 0), (255, 230, 16), (65535, 4095, 0),
    (262143, 200000, 0), (262143, 250000, 16),
])
def test_partial_normalized_limit_uses_original_camera_range(tmp_path, full, limit, stars):
    path = tmp_path / "partial.xisf"
    pixels = star_field().astype("<f4") / 255
    # With a partial limit the source divisor can differ from SATURATE.
    for threshold in (limit, limit / full):
        write_xisf(path, pixels, {"SATURATE": threshold})
        m = seiza.measure_light_quality(path, normalized_full_scale=full)
        assert m["metrics"]["stars"] == stars


@pytest.mark.parametrize("divisor", [255, 256])
def test_normalized_integer_uses_bscale_for_partial_limit(tmp_path, divisor):
    for limit, stars in [(200, 0), (230, 16)]:
        m = measure_fits(tmp_path, star_field(), BSCALE=1 / divisor, SATLEVEL=limit)
        assert m["metrics"]["stars"] == stars


def test_ambiguous_or_invalid_normalization_reports_an_error(tmp_path):
    path = tmp_path / "ambiguous.xisf"
    write_xisf(path, star_field().astype("<f4") / 255, {"SATLEVEL": 200000})
    for invalid in (None, 0, -1, 65535, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="normalized_full_scale"):
            seiza.measure_light_quality(path, normalized_full_scale=invalid)


@pytest.mark.parametrize("bayer", [False, True])
def test_one_clipped_raw_sample_disqualifies_a_star(tmp_path, bayer):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "raw.fits"
    raw = star_field().astype("u2") * 30
    # Hot-pixel filtering or Bayer interpolation can hide an isolated clipped peak.
    raw[30::60, 30::60] = 20000
    for limit, expected in [(65535, 16), (19000, 0)]:
        header = fits.Header({"SATURATE": limit})
        if bayer:
            header["BAYERPAT"] = "RGGB"
        fits.writeto(path, raw, header, overwrite=True)
        m = seiza.measure_light_quality(path)
        assert m["metrics"]["stars"] == expected
        assert sum(m["occupancy"]) == expected
        assert (m["preview_star"] is None) == (expected == 0)
