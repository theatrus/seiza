#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["fsspec[http]", "gaiaxpy==3.0.0", "numpy", "pyarrow"]
# ///
"""Build a small, offline Seiza Gaia DR4 catalog from public ESA data."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import urlencode

from gaia_dr4_source import (
    DISTANCE_FIELDS, SOURCE_FIELDS, TAP, atomic_write, fetch, finite, science_columns,
)
from gaia_dr4_xp import GAIAXPY_VERSION, add_spectra

MAX_ROWS = 10_000


def catalog_json(record):
    def camel_case(name):
        first, *rest = name.split("_")
        return first + "".join(word.capitalize() for word in rest)

    return {
        camel_case(key): catalog_json(value) if isinstance(value, dict) else value
        for key, value in record.items()
    }


def reuse_previous_depth(rows, scope, previous_output):
    """Copy the earlier XP results after verifying the shared source rows."""
    previous_input = previous_output / "upstream" / "sources.jsonl"
    with previous_input.open() as stream:
        previous_scope = json.loads(next(stream))
        if (
            any(previous_scope[key] != scope[key] for key in ("ra", "dec", "radiusDeg"))
            or previous_scope["maxMag"] >= scope["maxMag"]
        ):
            raise ValueError("the previous catalog must cover the same cone at a brighter limit")
        reused = set()
        for line in stream:
            previous = json.loads(line)
            source_id = previous["sourceId"]
            xp = previous.pop("xp")
            if source_id in reused or source_id not in rows:
                raise ValueError(f"DR4 source {source_id} is repeated or missing in the deeper cone")
            current = catalog_json(rows[source_id])
            current.pop("xp")
            if current != previous:
                raise ValueError(f"DR4 source {source_id} changed since the previous catalog")
            if xp is not None:
                rows[source_id]["xp"] = {"flux": xp["flux"], "flux_error": xp["fluxError"]}
            reused.add(source_id)
    return reused


def source_rows(scope, response):
    # Insist on the full result. A truncated region looks like an empty part
    # of the sky to an offline caller.
    columns = ", ".join(science_columns())
    where = f"""WHERE g.phot_g_mean_mag <= {scope['max_mag']}
        AND 1 = CONTAINS(POINT('ICRS',g.ra,g.dec),
            CIRCLE('ICRS',{scope['ra']},{scope['dec']},{scope['radius_deg']}))
    """

    def query_csv(path, query):
        if not path.exists():
            params = urlencode(
                {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                 "MAXREC": MAX_ROWS + 1, "QUERY": query}
            )
            atomic_write(path, fetch(f"{TAP}?{params}"))
        return list(csv.DictReader(io.StringIO(path.read_text())))

    count_rows = query_csv(
        response.with_name("source-count.csv"),
        f"SELECT COUNT(*) AS source_count FROM gaiadr4.gaia_source AS g {where}",
    )
    count = int(count_rows[0]["source_count"])
    if not 0 < count <= MAX_ROWS:
        raise ValueError(f"Expected 1 to {MAX_ROWS} Gaia sources, got {count}")
    records = query_csv(
        response,
        f"""SELECT TOP {MAX_ROWS + 1} {columns}
        FROM gaiadr4.gaia_source AS g
        LEFT OUTER JOIN gaiadr4.ap_xp AS p ON g.source_id = p.source_id {where}""",
    )
    if len(records) != count:
        raise ValueError(f"Expected {count} Gaia sources, received {len(records)}")
    rows = {}
    for raw in records:
        source_id = int(raw["source_id"])
        if float(raw["ref_epoch"]) != 2017.5 or source_id in rows:
            raise ValueError(f"Unexpected epoch or repeated DR4 source {source_id}")
        row = {key: finite(raw[column]) for key, column in SOURCE_FIELDS.items()}
        distance = {key: finite(raw[column]) for key, column in DISTANCE_FIELDS.items()}
        row.update(
            source_id=source_id,
            gsp_phot_distance=distance if all(value is not None for value in distance.values()) else None,
            xp=None,
        )
        rows[source_id] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ra", required=True, type=float)
    parser.add_argument("--dec", required=True, type=float)
    parser.add_argument("--radius-deg", required=True, type=float)
    parser.add_argument("--max-mag", default=20.0, type=float)
    parser.add_argument(
        "--extend-from", type=Path,
        help="Reuse XP results from an earlier, brighter build of the same cone",
    )
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--seiza", default="seiza")
    args = parser.parse_args()
    scope = {key: getattr(args, key) for key in ("ra", "dec", "radius_deg", "max_mag")}
    if (
        not all(math.isfinite(value) for value in scope.values())
        or not 0 <= args.ra < 360
        or not -90 <= args.dec <= 90
        or not 0 < args.radius_deg <= 1
        or not 1 <= args.workers <= 8
    ):
        parser.error("use finite ICRS coordinates, a radius in (0, 1] degrees and 1 to 8 workers")
    if shutil.which(args.seiza) is None:
        parser.error(f"could not find Seiza executable {args.seiza}")
    args.output.mkdir(parents=True, exist_ok=True)
    work = args.output / "upstream"
    work.mkdir(exist_ok=True)
    selection = work / "selection.json"
    encoded_scope = json.dumps(scope, sort_keys=True).encode()
    if selection.exists() and selection.read_bytes() != encoded_scope:
        parser.error("the output directory belongs to a different cone or magnitude limit")
    atomic_write(selection, encoded_scope)
    start = time.monotonic()
    source_csv = work / "sources.csv"
    rows = source_rows(scope, source_csv)
    reused = (
        reuse_previous_depth(rows, catalog_json(scope), args.extend_from)
        if args.extend_from else set()
    )
    added = {source_id: row for source_id, row in rows.items() if source_id not in reused}
    print(f"Selected {len(rows)} DR4 sources, with {len(reused)} from the previous depth.", flush=True)
    statistics = add_spectra(added, work, args.workers, incremental=args.extend_from is not None)
    input_path = work / "sources.jsonl"
    staging = input_path.with_suffix(".partial")
    with staging.open("w") as stream:
        print(json.dumps(catalog_json(scope)), file=stream)
        for row in sorted(rows.values(), key=lambda row: row["source_id"]):
            print(json.dumps(catalog_json(row), allow_nan=False), file=stream)
    staging.replace(input_path)
    catalog = args.output / "gaia-dr4.bin"
    subprocess.run(
        [args.seiza, "build-data", "gaia-dr4", "--input", input_path, "--output", catalog],
        check=True,
    )
    statistics.update(
        sources=len(rows),
        reused_sources=len(reused),
        xp_sources_added=statistics["xp_sources"],
        xp_sources=sum(row["xp"] is not None for row in rows.values()),
        sources_g19_to_20=sum(19 <= row["g"] <= 20 for row in rows.values()),
        xp_sources_g19_to_20=sum(19 <= row["g"] <= 20 and row["xp"] is not None for row in rows.values()),
        negative_parallaxes=sum((row["parallax_mas"] or 0) < 0 for row in rows.values()),
        gsp_phot_distances=sum(row["gsp_phot_distance"] is not None for row in rows.values()),
        gaiaxpy=GAIAXPY_VERSION,
        source_csv_bytes=source_csv.stat().st_size,
        catalog_bytes=catalog.stat().st_size,
        elapsed_seconds=time.monotonic() - start,
    )
    atomic_write(args.output / "measurements.json", (json.dumps(statistics, indent=2) + "\n").encode())
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
