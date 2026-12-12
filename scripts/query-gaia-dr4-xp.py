#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["fsspec[http]", "gaiaxpy==3.0.0", "numpy", "pyarrow"]
# ///

"""Get calibrated Gaia DR4 XP spectra by source ID from the ESA archive."""

import argparse
import json
import math
import os
from pathlib import Path
import tempfile

from gaia_dr4_source import atomic_write
from gaia_dr4_xp import BULK, GAIAXPY_VERSION, WAVELENGTHS, XP, add_spectra


def source_id(value):
    try:
        value = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an integer Gaia DR4 source ID") from None
    if not 0 < value < (12 << 59):
        raise argparse.ArgumentTypeError("source ID is outside the Gaia range")
    return value


def read_spectrum(path):
    if not path.is_file():
        return None
    spectrum = json.loads(path.read_text())
    for name in ("flux", "flux_error"):
        if len(spectrum[name]) != len(WAVELENGTHS) or any(
            value is not None and not math.isfinite(value) for value in spectrum[name]
        ):
            raise ValueError(f"invalid cached Gaia DR4 XP spectrum in {path}")
    return spectrum


def query(ids, directory, workers, offline):
    cache = directory / f"dr4-330-1050-10nm-gaiaxpy-{GAIAXPY_VERSION}"
    cache.mkdir(parents=True, exist_ok=True)
    spectra = {}
    requested = {}
    for identifier in dict.fromkeys(ids):
        xp = read_spectrum(cache / f"{identifier}.json")
        if xp is None:
            requested[identifier] = {"xp": None}
        else:
            spectra[identifier] = xp
    if requested and not offline:
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            add_spectra(
                requested, Path(scratch), workers,
                inventory=cache / "xp-file-sizes.txt", allow_missing_regions=True,
            )
        for identifier, row in requested.items():
            if row["xp"] is not None:
                spectra[identifier] = row["xp"]
                atomic_write(
                    cache / f"{identifier}.json",
                    json.dumps(row["xp"], allow_nan=False).encode(),
                )
    missing = [identifier for identifier in requested if identifier not in spectra]
    return {
        "release": "Gaia DR4",
        "archive": BULK + XP,
        "gaiaxpy": GAIAXPY_VERSION,
        "wavelengths_nm": WAVELENGTHS.tolist(),
        "spectra": spectra,
        "unavailable_source_ids": [] if offline else missing,
        "uncached_source_ids": missing if offline else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_ids", nargs="+", type=source_id)
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "seiza" / "gaia-xp",
    )
    parser.add_argument("--offline", action="store_true", help="Read cached spectra exclusively")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("use a positive worker count")
    print(json.dumps(query(args.source_ids, args.cache_dir, args.workers, args.offline), allow_nan=False))


if __name__ == "__main__":
    main()
