#!/usr/bin/env python3
"""Compare the Gaia DR4 G=13 pilot with DR3 and summarize deeper DR4 layers."""

import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
from urllib.parse import urlencode
from urllib.request import urlopen

ESA = "https://gea.esac.esa.int/tap-server/tap/sync"
GAVO = "https://dc.g-vo.org/tap/sync"
DEPTHS = (13, 15, 17, 19, 20)
BANDS = ((400, 500), (500, 600), (600, 700))


def tap(path, endpoint, query):
    if not path.exists():
        params = urlencode(
            {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
        )
        with urlopen(f"{endpoint}?{params}", timeout=90) as response:
            body = response.read()
        pending = path.with_suffix(".partial")
        pending.write_bytes(body)
        pending.replace(path)
    return path.read_text()


def csv_rows(text):
    return list(csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#")))


def gaia_rows(seiza, path, max_mag):
    scope = json.loads((path / "upstream/selection.json").read_text())
    query = [
        seiza, "catalog", "gaia-dr4", "--data", path / "gaia-dr4.bin",
        "--ra", str(scope["ra"]), "--dec", str(scope["dec"]),
        "--radius-deg", str(scope["radius_deg"]), "--max-mag", str(max_mag),
    ]
    return scope, json.loads(subprocess.check_output(query))


def dr3_matches(path, source_ids):
    ids = ",".join(str(source_id) for source_id in sorted(source_ids))
    query = f"""
        SELECT x.source_id, x.dr3_source_id, x.angular_distance,
               d.phot_g_mean_mag, d.phot_bp_mean_mag, d.phot_rp_mean_mag,
               d.parallax, d.parallax_error, b.r_med_geo
        FROM gaiadr4.dr3_neighbourhood AS x
        JOIN gaiadr3.gaia_source AS d ON x.dr3_source_id = d.source_id
        LEFT OUTER JOIN external.gaiaedr3_distance AS b ON d.source_id = b.source_id
        WHERE x.source_id IN ({ids}) AND x.probable_match = 'true'
    """
    candidates = csv_rows(tap(path / "dr3-matches.csv", ESA, query))
    dr4_counts = Counter(row["source_id"] for row in candidates)
    dr3_counts = Counter(row["dr3_source_id"] for row in candidates)
    return {
        int(row["source_id"]): row for row in candidates
        if dr4_counts[row["source_id"]] == 1 and dr3_counts[row["dr3_source_id"]] == 1
    }


def dr3_xp(path, source_ids):
    if not source_ids:
        return {}
    ids = ",".join(str(source_id) for source_id in sorted(source_ids))
    query = f"SELECT source_id, flux FROM gdr3spec.spectra WHERE source_id IN ({ids})"
    data = tap(path / "dr3-xp.csv", GAVO, query)
    wavelength_lines = []
    lines = iter(data.splitlines())
    for line in lines:
        text = line.lstrip("# ").strip()
        if text.startswith("spectral"):
            wavelength_lines.append(text.split("=", maxsplit=1)[1])
        elif wavelength_lines and line[:1].isspace():
            wavelength_lines.append(text)
        if wavelength_lines and "//" in wavelength_lines[-1]:
            break
    wavelengths = [int(float(value)) for value in " ".join(wavelength_lines).split("//")[0].split()]
    if not wavelengths:
        raise ValueError("GAVO did not return its XP wavelength grid")
    spectra = {}
    for row in csv.DictReader(line for line in lines if not line.startswith("#")):
        fluxes = [float(value) for value in row["flux"].strip("[]{}").replace(",", " ").split()]
        if len(fluxes) != len(wavelengths):
            raise ValueError(f"unexpected DR3 spectrum length for {row['source_id']}")
        spectra[int(row["source_id"])] = dict(zip(wavelengths, fluxes))
    return spectra


def integrate(spectrum, band):
    wavelengths = range(band[0], band[1] + 1, 10)
    fluxes = [spectrum.get(wavelength) for wavelength in wavelengths]
    if any(value is None or not math.isfinite(value) for value in fluxes):
        return None
    return 10 * math.fsum((a + b) * 0.5 for a, b in zip(fluxes, fluxes[1:]))


def two_colors(spectrum):
    blue, green, red = [integrate(spectrum, band) for band in BANDS]
    if all(flux is not None and flux > 0 for flux in (blue, green, red)):
        return -2.5 * math.log10(red / green), -2.5 * math.log10(blue / green)
    return None


def packed_spectrum(spectrum):
    scale = max(abs(flux) for flux in spectrum.values() if flux is not None)
    return {
        wavelength: None if flux is None else scale * round(flux / scale * 32767) / 32767
        for wavelength, flux in spectrum.items()
    }


def numeric(row, key):
    value = row.get(key)
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def compare_bright(path, result):
    stars = result["stars"]
    matches = dr3_matches(path, [star["sourceId"] for star in stars])
    xp3 = dr3_xp(path, {int(row["dr3_source_id"]) for row in matches.values()})
    comparisons = []
    for star in stars:
        dr3 = matches.get(star["sourceId"])
        if dr3 is None:
            continue
        row = {
            "dr4_id": star["sourceId"],
            "dr3_id": int(dr3["dr3_source_id"]),
            "propagated_separation_mas": float(dr3["angular_distance"]),
            "dr4_g": star["g"],
        }
        for name, dr4_key, dr3_key in [
            ("g_delta_mag", "g", "phot_g_mean_mag"),
            ("bp_delta_mag", "bp", "phot_bp_mean_mag"),
            ("rp_delta_mag", "rp", "phot_rp_mean_mag"),
            ("parallax_delta_mas", "parallaxMas", "parallax"),
        ]:
            a, b = numeric(star, dr4_key), numeric(dr3, dr3_key)
            if a is not None and b is not None:
                row[name] = a - b
        row["dr3_g"] = numeric(dr3, "phot_g_mean_mag")
        if "bp_delta_mag" in row and "rp_delta_mag" in row:
            row["bp_rp_delta_mag"] = row["bp_delta_mag"] - row["rp_delta_mag"]
        if (distance := star["gspPhotDistance"]) and (geo := numeric(dr3, "r_med_geo")):
            row["relative_distance_difference"] = distance["distanceParsecs"] / geo - 1
        if (xp := star["xp"]) and (spectrum3 := xp3.get(row["dr3_id"])):
            colors4 = two_colors(dict(zip(result["wavelengthsNm"], xp["flux"])))
            colors3 = two_colors(spectrum3)
            if colors4 and colors3:
                row["xp_r_g_delta_mag"] = colors4[0] - colors3[0]
                row["xp_b_g_delta_mag"] = colors4[1] - colors3[1]
        comparisons.append(row)
    return {
        "matched": len(comparisons),
        "unmatched_or_ambiguous": len(stars) - len(comparisons),
        "fainter_than_g13_in_dr3": sum(row["dr3_g"] > 13 for row in comparisons),
        "rows": comparisons,
    }


def magnitude_layers(seiza, field_path, baseline):
    previous = {}
    layers = []
    for depth in DEPTHS:
        path = field_path / f"g{depth}"
        if not (path / "gaia-dr4.bin").exists():
            break
        result = baseline if depth == DEPTHS[0] else gaia_rows(seiza, path, depth)[1]
        stars = {star["sourceId"]: star for star in result["stars"]}
        for source_id, star in previous.items():
            if stars.get(source_id) != star:
                raise ValueError(f"{field_path.name}: depth G={depth} changed source {source_id}")
        new = [star for source_id, star in stars.items() if source_id not in previous]
        errors = [star["parallaxErrorMas"] for star in new if star["parallaxErrorMas"] is not None]
        xp_signal_to_noise = []
        packing_errors = []
        lost_colors = 0
        sample = result["wavelengthsNm"].index(550)
        for star in new:
            if (xp := star["xp"]) is not None:
                flux, error = xp["flux"][sample], xp["fluxError"][sample]
                if flux is not None and error is not None and error > 0:
                    xp_signal_to_noise.append(flux / error)
                spectrum = dict(zip(result["wavelengthsNm"], xp["flux"]))
                if (colors := two_colors(spectrum)) is not None:
                    packed = two_colors(packed_spectrum(spectrum))
                    if packed is None:
                        lost_colors += 1
                    else:
                        error = max(abs(a - b) for a, b in zip(colors, packed))
                        packing_errors.append((error, star["sourceId"]))
        packing_errors.sort()
        measurements = json.loads((path / "measurements.json").read_text())
        layers.append({
            "limit": depth, "total": len(stars), "added": len(new),
            "added_with_xp": sum(star["xp"] is not None for star in new),
            "added_with_bp_rp": sum(star["bp"] is not None and star["rp"] is not None for star in new),
            "added_with_parallax": sum(star["parallaxMas"] is not None for star in new),
            "added_with_gsp_phot_distance": sum(star["gspPhotDistance"] is not None for star in new),
            "median_parallax_error_mas": statistics.median(errors) if errors else None,
            "median_xp_snr_550nm": statistics.median(xp_signal_to_noise) if xp_signal_to_noise else None,
            "xp_packed_color_pairs": len(packing_errors),
            "xp_packed_color_lost": lost_colors,
            "xp_packed_color_p95_mag": (
                packing_errors[math.ceil(0.95 * len(packing_errors)) - 1][0]
                if packing_errors else None
            ),
            "xp_packed_color_maximum_mag": packing_errors[-1][0] if packing_errors else None,
            "xp_packed_color_maximum_source_id": packing_errors[-1][1] if packing_errors else None,
            "xp_range_bytes": measurements["xp_range_bytes"],
            "catalog_bytes": measurements["catalog_bytes"],
        })
        previous = stars
    return layers


def summarize(rows, key):
    values = [row[key] for row in rows if key in row]
    if not values:
        return None
    absolute = sorted(abs(value) for value in values)
    return {
        "n": len(values),
        "median": statistics.median(values),
        "p95_absolute": absolute[math.ceil(0.95 * len(values)) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogs", type=Path)
    parser.add_argument("--seiza", default="seiza")
    args = parser.parse_args()
    report = {"fields": {}}
    paired = []
    for field_path in sorted(args.catalogs.iterdir()):
        if not (field_path / "g13/gaia-dr4.bin").exists():
            continue
        scope, baseline = gaia_rows(args.seiza, field_path / "g13", 13)
        comparison = compare_bright(field_path, baseline)
        paired.extend(comparison["rows"])
        report["fields"][field_path.name] = {
            "scope": scope,
            "dr3_comparison": comparison,
            "dr4_layers": magnitude_layers(args.seiza, field_path, baseline),
        }
    if not report["fields"]:
        parser.error("no G=13 catalogs found under the supplied directory")
    report["matched_g13_summary"] = {
        key: summarize(paired, key) for key in (
            "g_delta_mag", "bp_delta_mag", "rp_delta_mag", "bp_rp_delta_mag", "parallax_delta_mas",
            "xp_r_g_delta_mag", "xp_b_g_delta_mag", "relative_distance_difference",
        )
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
