#!/usr/bin/env python3
"""Extend the verified DR4 G17 solver with disjoint faint cells, then publish it in v6."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Tiles:
    def __init__(self, path):
        self.data = np.memmap(path, mode="r", dtype="u1")
        magic, bands, epoch, self.count, attr = struct.unpack_from("<8sIdQH", self.data)
        if (magic, bands, epoch) != (b"SEIZAST2", 180, 2017.5):
            raise ValueError(f"Unexpected DR4 tile header in {path}")
        self.header = (30 + attr + 7) // 8 * 8
        first = struct.unpack_from("<Q", self.data, self.header)[0]
        length, extra = divmod(first - self.header, 12)
        if extra or length <= 0:
            raise ValueError(f"Invalid tile directory in {path}")
        self.index = np.frombuffer(
            self.data,
            dtype=[("offset", "<u8"), ("count", "<u4")],
            count=length,
            offset=self.header,
        )
        if int(self.index["count"].sum()) != self.count:
            raise ValueError(f"Invalid total in {path}")

    def columns(self, tile):
        at, count = map(int, self.index[tile])
        return tuple(
            np.frombuffer(self.data, dtype, count=count, offset=at + count * shift)
            for dtype, shift in (("<u4", 0), ("<u4", 4), ("<u2", 8))
        )


def merge(base, extensions, output, expected):
    """Merge native SEIZAST2 rows one sky tile at a time without requantizing them."""
    inputs = [Tiles(p) for p in [base, *extensions]]
    original = inputs[0]
    counts = np.zeros(len(original.index), dtype="<u8")
    contributors = defaultdict(list)
    for part in inputs:
        if len(part.index) != len(counts):
            raise ValueError("Solver tile grids differ")
        counts += part.index["count"]
        for tile in np.flatnonzero(part.index["count"]):
            contributors[int(tile)].append(part)
    if int(counts.sum()) != expected or counts.max() > np.iinfo(np.uint32).max:
        raise ValueError("Unexpected solver source count")
    with tempfile.NamedTemporaryFile(dir=output.parent) as pending:
        header = bytearray(original.data[: original.header])
        struct.pack_into("<Q", header, 20, expected)
        pending.write(header)
        offset = len(header) + 12 * len(counts)
        for n in counts.tolist():
            pending.write(struct.pack("<QI", offset, n))
            offset += (10 * n + 3) // 4 * 4
        for tile, n in enumerate(counts.tolist()):
            if not n:
                continue
            columns = [part.columns(tile) for part in contributors[tile]]
            ra, dec, mag = (np.concatenate(x) for x in zip(*columns, strict=True))
            order = np.argsort(mag, kind="stable")
            for col in (ra, dec, mag):
                pending.write(col[order].tobytes())
            pending.write(bytes((-10 * n) % 4))
        pending.flush()
        if pending.tell() != offset:
            raise ValueError("Incomplete tile output")
        os.link(pending.name, output)


def ready_cells(args):
    checkpoint = args.archive / "archived.json"
    done = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else {}
    groups = defaultdict(list)
    for key, checksum in done.items():
        m = json.loads((args.input / key).read_bytes())
        if (
            m["sha256"] != checksum
            or m.get("min_mag_exclusive") != 17
            or m["max_mag"] != 20
        ):
            raise ValueError(f"Raw solver archive disagrees with {key}")
        groups[m["source_id_min_inclusive"] >> 53].append(m)
    for pixel, rows in groups.items():
        rows.sort(key=lambda m: m["source_id_min_inclusive"])
        end = pixel << 53
        for m in rows:
            if m["source_id_min_inclusive"] < end:
                raise ValueError("Overlapping raw solver partitions")
            if m["source_id_min_inclusive"] != end:
                break
            end = m["source_id_max_exclusive"]
        if end != (pixel + 1) << 53:
            continue
        fingerprint = hashlib.sha256(
            "".join(m["sha256"] for m in rows).encode()
        ).hexdigest()
        yield pixel, fingerprint, sum(m["sources"] for m in rows)


def supervise(args):
    args.work.mkdir(parents=True, exist_ok=True)
    base_meta = json.loads(args.base_manifest.read_bytes())
    record = next(f for f in base_meta["files"] if f["name"] == "stars-gaia.bin")
    if (
        sha(args.base) != record["sha256"]
        or Tiles(args.base).count != args.bright_count
    ):
        raise ValueError("G17 base differs from the verified DR4 manifest")
    while True:
        parts = []
        total = args.bright_count
        for pixel, fingerprint, count in sorted(ready_cells(args)):
            path = args.work / f"extension-{pixel:03}-{fingerprint}.bin"
            if not path.exists():
                subprocess.run(
                    [
                        args.seiza,
                        "build-data",
                        "gaia-dr4-solver-extension",
                        "--input",
                        args.input,
                        "--cell",
                        f"3/{pixel}",
                        "--output",
                        path,
                    ],
                    check=True,
                )
                print(
                    f"Built G20 extension cell {pixel}: {count:,} faint stars",
                    flush=True,
                )
            parts.append(path)
            total += count
        if len(parts) == 768:
            break
        time.sleep(90)
    if total != args.expected:
        raise ValueError(
            f"Independent ESA count {args.expected} differs from derived count {total}"
        )
    output = args.work / "stars-deep-dr4-gaia20.bin"
    if not output.exists():
        merge(args.base, parts, output, total)
    subprocess.run(
        [args.seiza, "catalog", "validate", "--data", args.index], check=True
    )
    subprocess.run(
        [
            sys.executable,
            Path(__file__).with_name("publish-gaia-dr4-g17.py"),
            "--work",
            args.work,
            "--seiza",
            args.seiza,
            "--bucket",
            args.bucket,
            "--revision",
            args.revision,
            "extras",
            "--expected",
            str(total),
            "--files",
            output,
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "input", "archive", "base", "base-manifest", "index", "seiza"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("expected", "bright-count"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--revision", required=True)
    supervise(parser.parse_args())
