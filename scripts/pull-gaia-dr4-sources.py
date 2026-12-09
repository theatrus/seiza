#!/usr/bin/env python3
"""Download validated Gaia DR4 science rows into resumable source-ID partitions."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
from http.client import IncompleteRead
from itertools import islice
import json
import math
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from gaia_dr4_source import TAP, digest, hemisphere_pixels, science_columns

MAX_ROWS = 75_000
EPOCH = 2017.5
FIELDS = [column.split(".")[1] for column in science_columns()] + ["has_xp"]


class TruncatedResult(ValueError):
    """A TAP result ended before it could supply the independently counted rows."""


def tap(query, output):
    arguments = urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
        "MAXREC": MAX_ROWS, "QUERY": query,
    })
    for attempt in range(3):
        try:
            output.seek(0)
            output.truncate()
            with urlopen(f"{TAP}?{arguments}", timeout=120) as response:
                shutil.copyfileobj(response, output)
            output.flush()
            return
        except (IncompleteRead, URLError, TimeoutError, ConnectionResetError) as error:
            if attempt == 2 or (
                isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504)
            ):
                raise
            time.sleep(2 ** (attempt + 1))


def source_bounds(order, pixel):
    # The high bits encode a nested level-12 HEALPix pixel. Dropping its
    # children yields the range for any coarser nested pixel.
    shift = 35 + 2 * (12 - order)
    return pixel << shift, (pixel + 1) << shift


def inspect_science(path, lower, upper, max_mag, solver_extension=False):
    total = xp = parallaxes = distances = 0
    previous = lower - 1
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != (["source_id", "ref_epoch", "ra", "dec", "phot_g_mean_mag"] if solver_extension else FIELDS):
            raise ValueError(f"{path} has unexpected source columns")
        for row in rows:
            if None in row.values():
                raise TruncatedResult(f"{path} ends with an incomplete row")
            source = int(row["source_id"])
            ra, dec = float(row["ra"]), float(row["dec"])
            magnitude = float(row["phot_g_mean_mag"])
            if (
                not previous < source < upper
                or float(row["ref_epoch"]) != EPOCH
                or not (0 <= ra < 360 and -90 <= dec <= 90)
                or not math.isfinite(magnitude)
                or magnitude > max_mag
            ):
                raise ValueError(f"{path}: invalid or out-of-range source {source}")
            previous = source
            total += 1
            if solver_extension:
                if magnitude <= 17:
                    raise ValueError(f"{path}: bright source in the faint solver extension")
                continue
            flag = row["has_xp"].lower()
            if flag not in ("true", "t", "1", "false", "f", "0", ""):
                raise ValueError(f"{path}: unexpected XP flag for source {source}")
            xp += flag in ("true", "t", "1")
            parallaxes += bool(row["parallax"])
            distances += bool(row["distance_gspphot"])
    if solver_extension:
        return {"sources": total}
    return {
        "sources": total,
        "with_published_xp": xp,
        "with_parallax": parallaxes,
        "with_gsp_phot_distance": distances,
    }


def pull_children(root, order, pixel, max_mag, reason, solver_extension=False):
    if order == 12:
        raise ValueError(f"Cannot split order 12 pixel {pixel}: {reason}")
    print(f"Splitting order {order}, pixel {pixel}: {reason}", flush=True)
    for child in range(pixel * 4, pixel * 4 + 4):
        pull_pixel(root, order + 1, child, max_mag, solver_extension)


def pull_pixel(root, order, pixel, max_mag, solver_extension=False):
    lower, upper = source_bounds(order, pixel)
    magnitude = str(max_mag).removesuffix(".0")
    directory = root / f"g{magnitude}" / f"order-{order}" / f"pixel-{pixel:08d}"
    directory.mkdir(parents=True, exist_ok=True)
    product = "solver" if solver_extension else "science"
    path = directory / f"{product}.csv"
    manifest = directory / f"{product}.json"
    selection = {
        "release": "Gaia DR4", "epoch": EPOCH, "max_mag": max_mag,
        "healpix_order": order, "healpix_nested_pixel": pixel,
        "source_id_min_inclusive": lower, "source_id_max_exclusive": upper,
        "tables": ["gaiadr4.gaia_source", "gaiadr4.ap_xp", "gaiadr4.all_source_flags"],
        "tap": TAP,
    }
    if solver_extension:
        selection.update(min_mag_exclusive=17, tables=["gaiadr4.gaia_source"])
    if manifest.exists():
        recorded = json.loads(manifest.read_text())
        if (
            any(recorded.get(key) != value for key, value in selection.items())
            or path.stat().st_size != recorded["bytes"]
            or digest(path) != recorded["sha256"]
        ):
            raise ValueError(f"{directory} does not match its science manifest")
        print(f"Reused order {order}, pixel {pixel}: {recorded['sources']} sources", flush=True)
        return
    # A count or timeout can split the same cell differently on a later run.
    # Once a child exists, finish the children so the raw ranges stay disjoint.
    children = directory.parent.parent / f"order-{order + 1}"
    if order < 12 and any(
        (children / f"pixel-{child:08d}").is_dir() for child in range(pixel * 4, pixel * 4 + 4)
    ):
        pull_children(root, order, pixel, max_mag, "resuming existing child partitions", solver_extension)
        return
    print(f"Querying order {order}, pixel {pixel} to G {max_mag:g}", flush=True)
    where = (
        f"WHERE g.source_id >= {lower} AND g.source_id < {upper} "
        f"AND g.phot_g_mean_mag <= {max_mag}"
    )
    if solver_extension:
        where += " AND g.phot_g_mean_mag > 17"
    with NamedTemporaryFile() as count_file:
        tap(f"SELECT COUNT(*) AS source_count FROM gaiadr4.gaia_source AS g {where}", count_file)
        with Path(count_file.name).open(newline="") as stream:
            counts = list(csv.DictReader(stream))
        if len(counts) != 1 or "source_count" not in counts[0]:
            raise ValueError(f"Invalid source count for order {order}, pixel {pixel}")
        count = int(counts[0]["source_count"])
    if count > MAX_ROWS:
        pull_children(root, order, pixel, max_mag, f"{count} sources exceed the {MAX_ROWS:,}-row request size", solver_extension)
        return

    columns = ", ".join(science_columns() + ["f.has_xp"])
    query = f"""
        SELECT {columns}
        FROM gaiadr4.gaia_source AS g
        LEFT OUTER JOIN gaiadr4.ap_xp AS p ON g.source_id = p.source_id
        LEFT OUTER JOIN gaiadr4.all_source_flags AS f ON g.source_id = f.source_id
        {where} ORDER BY g.source_id
    """
    if solver_extension:
        query = ("SELECT g.source_id, g.ref_epoch, g.ra, g.dec, g.phot_g_mean_mag "
                 f"FROM gaiadr4.gaia_source AS g {where} ORDER BY g.source_id")
    try:
        with NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as temporary:
            pending = Path(temporary.name)
            try:
                tap(query, temporary)
                stats = inspect_science(pending, lower, upper, max_mag, solver_extension)
                if stats["sources"] < count:
                    raise TruncatedResult(f"expected {count} rows, received {stats['sources']}")
                if stats["sources"] > count:
                    raise ValueError(f"{directory}: expected {count} rows, read {stats['sources']}")
                size = pending.stat().st_size
                sha256 = digest(pending)
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
    except HTTPError as error:
        if error.code not in (408, 504):
            raise
        pull_children(root, order, pixel, max_mag, str(error), solver_extension)
        return
    except (TruncatedResult, IncompleteRead, TimeoutError, ConnectionResetError) as error:
        pull_children(root, order, pixel, max_mag, str(error), solver_extension)
        return
    metadata = {**selection, **stats, "bytes": size, "sha256": sha256}
    with NamedTemporaryFile(mode="w", dir=directory, suffix=".partial", delete=False) as temporary:
        json.dump(metadata, temporary, indent=2)
        temporary.write("\n")
        temporary.flush()
        Path(temporary.name).replace(manifest)
    print(f"Saved {path}: {stats}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-mag", type=float, default=13.0)
    parser.add_argument("--order", type=int, default=3, help="Nested HEALPix order for source IDs")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pixels", nargs="+", type=int, help="Nested pixel numbers")
    selection.add_argument("--all-sky", action="store_true", help="Pull every pixel at this order")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--solver-extension", action="store_true",
                        help="Only fetch solver positions for 17 < G <= 20 to extend the verified G17 bundle")
    args = parser.parse_args()
    if args.solver_extension and args.max_mag != 20:
        parser.error("--solver-extension requires --max-mag 20")
    if not math.isfinite(args.max_mag) or not 0 <= args.order <= 12 or args.workers < 1:
        parser.error("use a finite magnitude, HEALPix order 0–12, and positive worker count")
    count = 12 << (2 * args.order)
    pixels = range(count) if args.all_sky else sorted(set(args.pixels))
    if args.all_sky and args.solver_extension:
        pixels = (p for north in (True, False) for p in hemisphere_pixels(args.order, north))
    if not args.all_sky and any(not 0 <= pixel < count for pixel in pixels):
        parser.error(f"pixels at order {args.order} range from 0 to {count - 1}")
    remaining = iter(pixels)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        def submit(pixel):
            return executor.submit(pull_pixel, args.output, args.order, pixel, args.max_mag, args.solver_extension)

        pending = {submit(pixel) for pixel in islice(remaining, args.workers)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for result in finished:
                result.result()
            pending.update(submit(pixel) for pixel in islice(remaining, len(finished)))


if __name__ == "__main__":
    main()
