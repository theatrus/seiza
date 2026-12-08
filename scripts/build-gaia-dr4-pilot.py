#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["fsspec[http]", "gaiaxpy==3.0.0", "numpy", "pyarrow"]
# ///
"""Build a small, offline Seiza Gaia DR4 catalog from public ESA data."""

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import fsspec
import gaiaxpy
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
BULK = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
XP = "Spectroscopy/XpContinuousMeanSpectrum/"
MAX_ROWS = 10_000
WAVELENGTHS = np.arange(330, 1051, 10, dtype=float)
SOURCE_FIELDS = {
    "ra": "ra",
    "dec": "dec",
    "g": "phot_g_mean_mag",
    "bp": "phot_bp_mean_mag",
    "rp": "phot_rp_mean_mag",
    "g_flux_over_error": "phot_g_mean_flux_over_error",
    "bp_flux_over_error": "phot_bp_mean_flux_over_error",
    "rp_flux_over_error": "phot_rp_mean_flux_over_error",
    "ruwe": "ruwe",
    "pmra": "pmra",
    "pmdec": "pmdec",
    "parallax_mas": "parallax",
    "parallax_error_mas": "parallax_error",
}
DISTANCE_FIELDS = {
    "distance_parsecs": "distance_gspphot",
    "lower_parsecs": "distance_gspphot_lower",
    "upper_parsecs": "distance_gspphot_upper",
}
XP_COLUMNS = ["source_id"] + [
    f"{band}_{field}"
    for band in ("bp", "rp")
    for field in (
        "basis_function_id",
        "coefficients",
        "coefficient_errors",
        "coefficient_correlations",
        "standard_deviation",
        "n_parameters",
        "n_relevant_bases",
    )
]


def fetch(url):
    with urlopen(url, timeout=90) as response:
        return response.read()


def atomic_write(path, data):
    staging = path.with_suffix(path.suffix + ".partial")
    staging.write_bytes(data)
    staging.replace(path)


def finite(value):
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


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
    columns = ", ".join(
        ["g.source_id", "g.ref_epoch"]
        + [f"g.{name}" for name in SOURCE_FIELDS.values()]
        + [f"p.{name}" for name in DISTANCE_FIELDS.values()]
    )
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


def region_code(source_id):
    # Gaia encodes the nested level-12 HEALPix cell above bit 34. The
    # archive path encodes the base cell in hex and its children in base 4.
    pixel = source_id >> 35
    return f"{pixel >> 24:X}" + "".join(str((pixel >> shift) & 3) for shift in range(22, -1, -2))


def file_candidates(inventory, source_ids):
    regions = {}
    for line in inventory.splitlines():
        relative, size = line.split()
        path = PurePosixPath(relative)
        size = int(size)
        region = path.parts[1].removeprefix("region=")
        regions.setdefault(region, []).append((path.as_posix(), size))
    by_region = {}
    for source_id in source_ids:
        code = region_code(source_id)
        matches = [code[:end] for end in range(1, len(code) + 1) if code[:end] in regions]
        if len(matches) != 1:
            raise ValueError(f"Could not identify one bulk region for source {source_id}")
        by_region.setdefault(matches[0], []).append(source_id)
    for region, ids in by_region.items():
        ids.sort()
        for path, size in regions[region]:
            yield path, size, ids


def read_xp(file, cached):
    path, advertised_size, source_ids = file
    destination = cached / PurePosixPath(path).name
    if destination.exists():
        return pq.read_table(destination), 0
    matches = []
    with fsspec.open(BULK + XP + path, cache_type="bytes", block_size=64 * 1024) as remote:
        if remote.size != advertised_size:
            raise ValueError(f"ESA inventory size disagrees with {path}")
        parquet = pq.ParquetFile(remote)
        source_column = parquet.schema.names.index("source_id")
        for group in range(parquet.num_row_groups):
            stats = parquet.metadata.row_group(group).column(source_column).statistics
            if stats and stats.has_min_max:
                start = bisect_left(source_ids, stats.min)
                if start == len(source_ids) or source_ids[start] > stats.max:
                    continue
            identifiers = parquet.read_row_group(group, columns=["source_id"], use_threads=False)
            selected = pc.is_in(identifiers["source_id"], value_set=pa.array(source_ids, type=pa.int64()))
            if pc.any(selected).as_py():
                matches.append(parquet.read_row_group(group, columns=XP_COLUMNS, use_threads=False).filter(selected))
        transferred = remote.cache.total_requested_bytes
        empty = pa.Table.from_batches([], schema=pa.schema([parquet.schema_arrow.field(name) for name in XP_COLUMNS]))
    table = pa.concat_tables(matches) if matches else empty
    staging = destination.with_suffix(".partial")
    pq.write_table(table, staging)
    staging.replace(destination)
    return table, transferred


def add_spectra(rows, work, workers, *, incremental=False):
    inventory = work / "xp-file-sizes.txt"
    if not inventory.exists():
        atomic_write(inventory, fetch(BULK + XP + "_data_file_sizes.txt"))
    cache = work / "xp-rows"
    if incremental:
        # A cached Parquet file contains the rows selected for that run.
        # A different base depth can require other rows from the same file.
        ids = "\n".join(str(source_id) for source_id in sorted(rows))
        cache = cache / hashlib.sha256(ids.encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    files = list(file_candidates(inventory.read_text(), rows))
    transferred = 0
    calibrated = 0
    conversion_seconds = 0.0
    cache_hits = sum((cache / PurePosixPath(file[0]).name).exists() for file in files)

    def batches(executor):
        for start in range(0, len(files), workers):
            yield from executor.map(lambda file: read_xp(file, cache), files[start:start + workers])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for table, file_bytes in batches(executor):
            transferred += file_bytes
            if not len(table):
                continue
            start = time.monotonic()
            spectra, grid = gaiaxpy.calibrate(
                table.to_pandas(),
                sampling=WAVELENGTHS, release="dr4", save_file=False, disable_info=True,
            )
            if not np.array_equal(grid, WAVELENGTHS):
                raise ValueError("GaiaXPy returned a different wavelength grid")
            for row in spectra.itertuples(index=False):
                star = rows[int(row.source_id)]
                if star["xp"] is not None:
                    raise ValueError(f"Repeated DR4 XP spectrum for source {row.source_id}")
                star["xp"] = {
                    "flux": [finite(sample) for sample in row.flux],
                    "flux_error": [finite(sample) for sample in row.flux_error],
                }
                calibrated += 1
            conversion_seconds += time.monotonic() - start
    return {
        "xp_candidate_files": len(files),
        "xp_cached_files": cache_hits,
        "xp_range_bytes": transferred,
        "xp_calibration_seconds": conversion_seconds,
        "xp_sources": calibrated,
    }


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
        gaiaxpy=gaiaxpy.__version__,
        source_csv_bytes=source_csv.stat().st_size,
        catalog_bytes=catalog.stat().st_size,
        elapsed_seconds=time.monotonic() - start,
    )
    atomic_write(args.output / "measurements.json", (json.dumps(statistics, indent=2) + "\n").encode())
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
