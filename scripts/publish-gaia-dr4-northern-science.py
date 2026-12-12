#!/usr/bin/env python3
"""Build and mirror complete non-XP G20 cells, then add them to the DR4 inventory."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time

from gaia_dr4_source import healpix_center_ring, hemisphere_pixels


SCRIPTS = Path(__file__).resolve().parent


def run(*args):
    subprocess.run(args, check=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(bucket):
    return json.loads(subprocess.check_output(
        ["aws", "s3", "cp", f"s3://{bucket}/data/v6/manifest.json", "-", "--only-show-errors"]
    ))["products"]


def publish(args, pixel, root, tmp):
    source = root / "g20"
    parts = []
    for path in source.glob("order-*/pixel-*/science.json"):
        meta = json.loads(path.read_bytes())
        if meta["source_id_min_inclusive"] >> 53 == pixel:
            parts.append((meta["source_id_min_inclusive"], path.parent, meta))
    parts.sort()
    output = tmp / "bundle"
    run(args.seiza, "build-data", "gaia-dr4-bundle", "--compact", "--input", source,
        "--cell", f"3/{pixel}", "--science-only", "--output", output)
    # The native builder verifies every CSV hash, contiguous full-cell coverage and counts.
    name = f"gaia-dr4-g20-science-pixel-{pixel:08d}.bin"
    catalog = tmp / name
    (output / "gaia-dr4.bin").rename(catalog)
    count = sum(m["sources"] for _, _, m in parts)
    if not count or any(m["max_mag"] != 20 for _, _, m in parts):
        raise ValueError(f"Invalid G20 science inputs for {pixel}")

    date = datetime.now(timezone.utc).date().isoformat()
    archive = tmp / f"science-{pixel}-raw.tar.zst"
    members = [d.relative_to(source) / f for _, d, _ in parts for f in ("science.csv", "science.json")]
    run("tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner",
        "-I", "zstd -3", "-cf", archive, "-C", source, *members)
    checksum = digest(archive)
    uri = f"s3://{args.bucket}/raw/gaia-dr4/g20-science/{date}/{archive.name}"
    run("aws", "s3", "cp", archive, uri, "--only-show-errors", "--checksum-algorithm", "SHA256")
    with subprocess.Popen(["aws", "s3", "cp", uri, "-", "--only-show-errors"], stdout=subprocess.PIPE) as p:
        if hashlib.file_digest(p.stdout, "sha256").hexdigest() != checksum or p.wait():
            raise ValueError(f"S3 raw checksum mismatch for {pixel}")
    host, folder = args.barium.split(":", 1)
    remote = f"{folder.rstrip('/')}/{date}/{archive.name}"
    run("rsync", "-ac", "--mkpath", archive, f"{host}:{remote}")
    if subprocess.check_output(["ssh", host, "sha256sum", remote]).decode().split()[0] != checksum:
        raise ValueError(f"Barium raw checksum mismatch for {pixel}")
    metadata = tmp / "product.json"
    metadata.write_text(json.dumps({f"science-g20-{pixel}": {
        "description": "Regional G20 DR4 astrometry, G/BP/RP photometry, uncertainties and GSP-Phot distances",
        "max_g": 20, "healpix_order3_pixel": pixel, "sources": count,
        "files": [name], "formats": ["SEIZAG43"],
    }}))
    run(sys.executable, SCRIPTS / "publish-gaia-dr4-g17.py", "--work", args.work,
        "--seiza", args.seiza, "--bucket", args.bucket, "--revision", f"{date}-science-{pixel}",
        "extras", "--files", catalog, "--products", metadata)
    archive.replace(args.work / archive.name)
    catalog.replace(args.work / name)
    print(f"Published {args.hemisphere} science cell {pixel}: {count:,} sources", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "seiza"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--barium", required=True, help="Host and archive root for raw G20 science")
    parser.add_argument(
        "--hemisphere", choices=("northern", "southern"), default="northern",
        help="Publish southern cells progressively from the equator toward the pole",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pixels", type=int, nargs="+", help="Publish this explicit batch")
    mode.add_argument("--solver-cells", type=Path, help="Follow already-built G20 extension cells in the selected hemisphere")
    parser.add_argument("--input", type=Path, help="Reuse an existing complete pull containing g20/")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    northern = args.hemisphere == "northern"
    footprint = set(hemisphere_pixels(3, northern))
    if args.pixels and not set(args.pixels).issubset(footprint):
        parser.error(f"selected cell falls outside the {args.hemisphere} footprint")
    pending = set(args.pixels or footprint)
    known = inventory(args.bucket)
    pending = {p for p in pending if f"science-g20-{p}" not in known}
    while pending:
        if args.solver_cells:
            ready = {int(p.name.split("-")[1]) for p in args.solver_cells.glob("extension-*-*.bin")}
            pending_ready = pending & ready
        else:
            pending_ready = pending
        batch = sorted(pending_ready)
        if not northern:
            batch.sort(key=lambda pixel: healpix_center_ring(3, pixel))
        for pixel in batch:
            with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                tmp = Path(tmp)
                root = args.input or args.work / "pending" / f"pixel-{pixel:03d}"
                if not args.input:
                    run(sys.executable, SCRIPTS / "pull-gaia-dr4-sources.py", "--max-mag", "20",
                        "--workers", "1", "--pixels", str(pixel), "--output", root)
                publish(args, pixel, root, tmp)
                if not args.input:
                    # Only this worker owns this scratch directory. Its compressed
                    # raw archive is now verified locally, on S3, and on Barium.
                    shutil.rmtree(root)
            pending.remove(pixel)
        if not batch:
            time.sleep(90)


if __name__ == "__main__":
    main()
