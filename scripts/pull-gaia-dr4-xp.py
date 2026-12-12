#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["fsspec[http]", "gaiaxpy==3.0.0", "numpy", "pyarrow"]
# ///

"""Pull and verify the mean XP supplement for a local Gaia DR4 science partition."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from gaia_dr4_source import atomic_write, digest
from gaia_dr4_xp import BULK, GAIAXPY_VERSION, WAVELENGTHS, XP, add_spectra


def pull_xp(directory, workers):
    science = directory / "science.csv"
    coverage = json.loads((directory / "science.json").read_text())
    if (
        coverage["release"] != "Gaia DR4"
        or science.stat().st_size != coverage["bytes"]
        or digest(science) != coverage["sha256"]
    ):
        raise ValueError(f"{science} does not match its science manifest")

    path = directory / "xp.jsonl"
    manifest = directory / "xp.json"
    selection = {
        "release": "Gaia DR4",
        "product": "xp_continuous_mean_spectrum",
        "archive": BULK + XP,
        "gaiaxpy": GAIAXPY_VERSION,
        "wavelengths_nm": WAVELENGTHS.tolist(),
        "science_sha256": coverage["sha256"],
        "expected_spectra": coverage["with_published_xp"],
    }
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if (
            any(saved.get(key) != value for key, value in selection.items())
            or path.stat().st_size != saved["bytes"]
            or digest(path) != saved["sha256"]
        ):
            raise ValueError(f"{path} does not match its XP manifest")
        print(f"Reused {path}: {saved['expected_spectra']} spectra", flush=True)
        return

    with science.open(newline="") as stream:
        rows = {
            int(row["source_id"]): {"xp": None} for row in csv.DictReader(stream)
            if row["has_xp"].lower() in ("true", "t", "1")
        }
    if len(rows) != coverage["with_published_xp"]:
        raise ValueError(f"{science} does not list the expected number of spectra")
    stats = {}
    if rows:
        work = directory / "xp-upstream"
        work.mkdir(exist_ok=True)
        stats = add_spectra(rows, work, workers, incremental=True)
        missing = [source_id for source_id, row in rows.items() if row["xp"] is None]
        if missing:
            raise ValueError(f"{science}: Gaia flags {len(missing)} spectra absent from the bulk result")
    with NamedTemporaryFile(mode="w", dir=directory, suffix=".partial", delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            for source_id, row in sorted(rows.items()):
                print(json.dumps({"source_id": source_id, **row["xp"]}, allow_nan=False), file=temporary)
            temporary.flush()
            metadata = {**selection, **stats, "bytes": pending.stat().st_size, "sha256": digest(pending)}
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    atomic_write(manifest, (json.dumps(metadata, indent=2) + "\n").encode())
    print(f"Saved {path}: {len(rows)} spectra", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", type=Path, help="Directory with science.csv and science.json")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("use a positive worker count")
    pull_xp(args.partition, args.workers)


if __name__ == "__main__":
    main()
