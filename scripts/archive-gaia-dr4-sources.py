#!/usr/bin/env python3
"""Archive finalized DR4 source partitions to S3 and Barium, resuming after interruptions."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    checkpoint = args.cache / "archived.json"
    done = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    while True:
        manifests = sorted(args.input.glob(f"order-*/pixel-*/{args.product}.json"))
        batch = []
        ranges = []
        for path in manifests:
            meta = json.loads(path.read_bytes())
            relative = path.relative_to(args.input)
            ranges.append(
                (meta["source_id_min_inclusive"], meta["source_id_max_exclusive"])
            )
            if done.get(str(relative)) == meta["sha256"]:
                continue
            if len(batch) < 64:
                batch.append((path, relative, meta))
        if batch:
            with tempfile.TemporaryDirectory(dir=args.cache) as temporary:
                staging = Path(temporary)
                for path, relative, meta in batch:
                    source = path.with_suffix(".csv")
                    if (
                        digest(source) != meta["sha256"]
                        or source.stat().st_size != meta["bytes"]
                    ):
                        raise ValueError(f"Source manifest mismatch: {source}")
                    dest = staging / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "zstd",
                            "-q",
                            "-3",
                            "-o",
                            dest.with_suffix(".csv.zst"),
                            source,
                        ],
                        check=True,
                    )
                    dest.write_bytes(path.read_bytes())
                subprocess.run(
                    [
                        "aws",
                        "s3",
                        "cp",
                        str(staging),
                        args.s3,
                        "--recursive",
                        "--checksum-algorithm",
                        "SHA256",
                        "--only-show-errors",
                    ],
                    check=True,
                )
                subprocess.run(
                    ["rsync", "-ac", "--mkpath", str(staging) + "/", args.barium],
                    check=True,
                )
                for _, relative, meta in batch:
                    done[str(relative)] = meta["sha256"]
                pending = checkpoint.with_suffix(".tmp")
                pending.write_text(json.dumps(done, sort_keys=True))
                pending.replace(checkpoint)
                print(f"Archived {len(done)} verified partitions", flush=True)
            continue
        end = 0
        for lower, upper in sorted(ranges):
            if lower != end:
                break
            end = upper
        if end == 12 << 59:
            summary = args.cache / "partitions.json"
            records = [
                dict(path=str(p.relative_to(args.input)), **json.loads(p.read_bytes()))
                for p in manifests
            ]
            summary.write_text(
                json.dumps(
                    {
                        "release": "Gaia DR4",
                        "sources": sum(r["sources"] for r in records),
                        "coverage": "all-sky",
                        "partitions": records,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            subprocess.run(
                [
                    "aws",
                    "s3",
                    "cp",
                    summary,
                    args.s3.rstrip("/") + "/partitions.json",
                    "--checksum-algorithm",
                    "SHA256",
                    "--only-show-errors",
                ],
                check=True,
            )
            subprocess.run(
                ["rsync", "-ac", summary, args.barium.rstrip("/") + "/"], check=True
            )
            print("Archived the complete source-ID range", flush=True)
            return
        time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--s3", required=True)
    parser.add_argument("--barium", required=True)
    parser.add_argument("--product", choices=["science", "solver"], default="science")
    archive(parser.parse_args())
