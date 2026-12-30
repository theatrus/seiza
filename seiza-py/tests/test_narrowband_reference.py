"""Exercise the Rust survey planner and the offline cache through Python."""

from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

import seiza


def row(field, ra, dec, revision="2"):
    filename = f"calibrated_hlsp_MDW_DMO-OBT_stack4k_{field}-Mean-HAlpha_DR1-V{revision}_img.fits"
    return f"{field},{ra / 15},{dec},downloads2/{field}/{filename}\n"


def test_mdw_selects_overlaps_across_ra_wrap_without_downloading(tmp_path):
    wcs = seiza.Wcs.from_center_scale_rotation((359.9, 60.0), (100, 100), 72, 25)
    index = tmp_path / "survey.csv"
    rows = (
        "Field,RA(hours),DEC(degrees),Calibrated\n"
        + row("0001", 5.2, 60, "2.1")
        + row("0002", 0.2, 60)
        + row("0003", 182.0, 60)
    )
    index.write_text(rows, encoding="utf-8")
    cache = tmp_path / "readonly"
    options = {"cache_dir": cache, "mdw_index": index, "offline": True}
    fields = seiza.survey_references("mdw", wcs, 201, 201, plan_only=True, **options)
    assert [f["field"] for f in fields] == ["0002", "0001"]
    for field in fields:
        assert 0 < field["coverage"] < 1
        assert "MDW" in field["credit"]
        assert field["terms"].endswith("#acknowledgements")
        assert not field["cached"] and field["sha256"] is None
        assert field["url"].startswith("https://mdw.astro.columbia.edu/downloads2/")
        assert field["path"] == str(cache / field["url"].rsplit("/", 1)[1])
    assert "V2.1" in fields[1]["url"]
    with pytest.raises(seiza.EngineError, match="above the limit"):
        seiza.survey_references("mdw", wcs, 201, 201, max_fields=1, **options)
    with pytest.raises(seiza.EngineError, match="offline survey cache"):
        seiza.survey_references("mdw", wcs, 201, 201, **options)
    assert not cache.exists()

    index.write_text(rows.replace("downloads2/0001", "https://other.example"), encoding="utf-8")
    with pytest.raises(seiza.EngineError, match="calibrated field"):
        seiza.survey_references("mdw", wcs, 201, 201, plan_only=True, **options)


@pytest.mark.parametrize("line", ["halpha", "oiii", "sii"])
def test_nsns_covers_rotated_field_and_preserves_empty_cache(tmp_path, line):
    survey = "nsns-" + line
    wcs = seiza.Wcs.from_center_scale_rotation((359.9, 76.0), (498, 86), 10.5, 38)
    options = {"cache_dir": tmp_path, "offline": True, "plan_only": True}
    (field,) = seiza.survey_references(survey, wcs, 997, 173, **options)
    link = urlsplit(field["url"])
    args = {key: values[0] for key, values in parse_qs(link.query).items()}
    assert link.netloc == "alasky.cds.unistra.fr"
    assert "CC BY-NC-SA" in field["credit"]
    assert "simg.de" in field["terms"]
    assert args["hips"] == f"simg.de/P/NSNS/DR0_2/{line}" == field["field"]
    assert args["format"] == "fits" and args["projection"] == "TAN"
    ra, dec = float(args["ra"]), float(args["dec"])
    assert (ra, dec) == pytest.approx((359.9, 76.0))
    width, height = int(args["width"]), int(args["height"])
    assert max(width, height) <= 4096
    plane = seiza.Wcs.from_center_scale_rotation((ra, dec), (0, 0), 3600)
    x, y = np.meshgrid(np.linspace(0, 996, 33), np.linspace(0, 172, 33))
    u, v = plane.world_to_pixel_array(*wcs.pixel_to_world_array(x.ravel(), y.ravel()))
    span = 2 * np.degrees(np.tan(np.radians(float(args["fov"]) / 2)))
    pitch = span / max(width, height)
    assert np.max(np.abs(u)) < width * pitch / 2
    assert np.max(np.abs(v)) < height * pitch / 2

    southern = seiza.Wcs.from_center_scale_rotation((92.1, -32.0), (10, 10), 5.4)
    with pytest.raises(seiza.EngineError, match="no .* coverage"):
        seiza.survey_references(survey, southern, 21, 21, **options)
    with pytest.raises(ValueError, match="unknown survey"):
        seiza.survey_references("invalid", wcs, 997, 173, **options)
    assert not list(tmp_path.iterdir())


def test_shassa_offline_uses_its_own_index_and_credits(tmp_path):
    wcs = seiza.Wcs.from_center_scale_rotation((51, -29), (5, 5), 10.0)
    with pytest.raises(seiza.EngineError, match="shassa-fields.txt"):
        seiza.survey_references("shassa", wcs, 11, 11, cache_dir=tmp_path, offline=True)
    # Only the last row covers this position. No survey data are embedded.
    index = tmp_path / "shassa-fields.txt"
    with index.open("w", encoding="utf-8") as output:
        for field in range(1, 543):
            ra = "03" if field == 542 else "15"
            print(
                f'<tr><td><a href="ImagePages/{field:03}.html">id</a></td>'
                '<td align=right>unused</td><td align=right>unused</td>'
                f'<td align=right>{ra}<sup>h</sup>24<sup>m</sup></td>'
                "<td align=right>-29<sup>o</sup>00'</td></tr>",
                file=output,
            )
    (field,) = seiza.survey_references(
        "shassa", wcs, 11, 11, cache_dir=tmp_path, offline=True, plan_only=True
    )
    assert field["field"] == "542"
    assert field["url"] == "https://amundsen.swarthmore.edu/SHASSA/Images/542.fl.fits.gz"
    assert field["coverage"] == 1
    assert field["path"] == str(tmp_path / "542.fl.fits")
    assert "Gaustad" in field["credit"]
    assert field["terms"] == "https://amundsen.swarthmore.edu/ack.html"
