"""Fetch and calibrate selected Gaia DR4 mean XP spectra from ESA Parquet."""

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import PurePosixPath
import time

import fsspec
import gaiaxpy
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from gaia_dr4_source import atomic_write, fetch, finite

GAIAXPY_VERSION = gaiaxpy.__version__

BULK = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
XP = "Spectroscopy/XpContinuousMeanSpectrum/"
WAVELENGTHS = np.arange(330, 1051, 10, dtype=float)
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


def region_code(source_id):
    # Gaia encodes the nested level-12 HEALPix cell above bit 34. The
    # archive path encodes the base cell in hex and its children in base 4.
    pixel = source_id >> 35
    return f"{pixel >> 24:X}" + "".join(str((pixel >> shift) & 3) for shift in range(22, -1, -2))


def file_candidates(inventory, source_ids, *, allow_missing_regions=False):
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
        if not matches and allow_missing_regions:
            continue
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


def add_spectra(
    rows, work, workers, *, incremental=False, inventory=None, allow_missing_regions=False
):
    inventory = inventory if inventory is not None else work / "xp-file-sizes.txt"
    if not inventory.exists():
        atomic_write(inventory, fetch(BULK + XP + "_data_file_sizes.txt"))
    cache = work / "xp-rows"
    if incremental:
        # A cached Parquet file contains the rows selected for that run.
        # A different base depth can require other rows from the same file.
        ids = "\n".join(str(source_id) for source_id in sorted(rows))
        cache = cache / hashlib.sha256(ids.encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    files = list(file_candidates(
        inventory.read_text(), rows, allow_missing_regions=allow_missing_regions
    ))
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
