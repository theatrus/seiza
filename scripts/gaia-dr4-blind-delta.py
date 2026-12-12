#!/usr/bin/env python3
"""Build or apply a lossless G13-to-G17 blind-index upgrade (zstd transport)."""

import argparse
from contextlib import ExitStack
import hashlib
import mmap
import os
from pathlib import Path
import struct
import subprocess
import tempfile


MAGIC = b"SEIZABD1"
PATTERN = 44
BATCH = 8192


def digest(data):
    return hashlib.sha256(data).digest()


class Index:
    def __init__(self, data):
        self.data = data
        magic, self.keys, n, self.patterns = struct.unpack_from("<8sQQQ", data)
        self.width = {b"SEIZABI1": 8, b"SEIZABI2": 5}[magic]
        if n != self.patterns or not struct.unpack_from("<I", data, 56)[0] & 1:
            raise ValueError("requires a key-ordered blind index")
        self.starts = 64 + self.keys * self.width
        self.offset = (
            self.starts + (self.keys + 1) * 4 + (n * 4 if self.width == 8 else 0)
        )
        if self.offset + PATTERN * n != len(data):
            raise ValueError("invalid index length")

    def buckets(self):
        for i in range(self.keys):
            at = 64 + self.width * i
            key = int.from_bytes(self.data[at : at + self.width], "little")
            a, b = struct.unpack_from("<II", self.data, self.starts + 4 * i)
            if not a <= b <= self.patterns:
                raise ValueError("invalid descriptor bucket")
            yield key, range(a, b)

    def pattern(self, i):
        at = self.offset + PATTERN * i
        return self.data[at : at + PATTERN]


def build(base, target, out):
    if target.width != 5:
        raise ValueError("target must be a compact index")
    out.write(MAGIC + digest(base.data) + digest(target.data))
    out.write(struct.pack("<Q", target.offset))
    out.write(memoryview(target.data)[: target.offset])
    old = base.buckets()
    oldkey, group = next(old, (None, ()))
    chunk = []
    matches = 0
    for key, new in target.buckets():
        while oldkey is not None and oldkey < key:
            oldkey, group = next(old, (None, ()))
        lookup = {base.pattern(i): i for i in group} if oldkey == key else {}
        for i in new:
            quad = target.pattern(i)
            idx = lookup.get(quad)
            chunk.append(
                (idx is not None, struct.pack("<I", idx) if idx is not None else quad)
            )
            matches += idx is not None
            if len(chunk) == BATCH:
                write_batch(chunk, out)
                chunk.clear()
    if chunk:
        write_batch(chunk, out)
    print(f"{matches:,} of {target.patterns:,} target quads reused", flush=True)


def write_batch(rows, out):
    flags = bytearray((len(rows) + 7) // 8)
    for i, (copied, _) in enumerate(rows):
        if copied:
            flags[i // 8] |= 1 << (i % 8)
    out.write(flags)
    out.write(b"".join(data for _, data in rows))


def exact(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("truncated index delta")
    return data


def apply(base, stream, out):
    if exact(stream, 8) != MAGIC or exact(stream, 32) != digest(base.data):
        raise ValueError("delta requires a different G13 index")
    expected = exact(stream, 32)
    (size,) = struct.unpack("<Q", exact(stream, 8))
    header = exact(stream, 64)
    magic, keys, n, patterns = struct.unpack_from("<8sQQQ", header)
    if (
        magic != b"SEIZABI2"
        or n != patterns
        or size != 68 + 9 * keys
        or keys > n
        or n > 2**32 - 1
    ):
        raise ValueError("invalid compact index header")
    out.write(header)
    left = size - 64
    while left:
        block = exact(stream, min(left, 1 << 20))
        out.write(block)
        left -= len(block)
    for start in range(0, n, BATCH):
        count = min(BATCH, n - start)
        flags = exact(stream, (count + 7) // 8)
        for i in range(count):
            if flags[i // 8] & (1 << (i % 8)):
                (idx,) = struct.unpack("<I", exact(stream, 4))
                if idx >= base.patterns:
                    raise ValueError("invalid base pattern")
                out.write(base.pattern(idx))
            else:
                out.write(exact(stream, PATTERN))
    if stream.read(1):
        raise ValueError("trailing delta bytes")
    out.flush()
    out.seek(0)
    if hashlib.file_digest(out, "sha256").digest() != expected:
        raise ValueError("reconstructed index hash mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "apply"])
    parser.add_argument("base", type=Path)
    parser.add_argument(
        "input", type=Path, help="target index for build or .zst delta for apply"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    with (
        ExitStack() as resources,
        tempfile.TemporaryDirectory(dir=args.output.parent) as directory,
    ):
        path = Path(directory) / "out"

        def mapped(file):
            f = resources.enter_context(file.open("rb"))
            return Index(
                resources.enter_context(
                    mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                )
            )

        base = mapped(args.base)
        if args.mode == "build":
            with (
                path.open("wb") as dest,
                subprocess.Popen(
                    ["zstd", "-q", "-3", "-c"], stdin=subprocess.PIPE, stdout=dest
                ) as p,
            ):
                with p.stdin:
                    build(base, mapped(args.input), p.stdin)
                if p.wait():
                    raise RuntimeError("delta compression failed")
        else:
            with (
                path.open("w+b") as dest,
                subprocess.Popen(
                    ["zstd", "-q", "-dc", args.input], stdout=subprocess.PIPE
                ) as p,
            ):
                with p.stdout:
                    apply(base, p.stdout, dest)
                if p.wait():
                    raise RuntimeError("delta decompression failed")
        os.link(path, args.output)


if __name__ == "__main__":
    main()
