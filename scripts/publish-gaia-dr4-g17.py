#!/usr/bin/env python3
"""Publish verified compact G17 regional packs or the completed all-sky v6 release."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time


def run(*args):
    subprocess.run(args, check=True)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(uri, expected):
    with subprocess.Popen(
        ["aws", "s3", "cp", uri, "-", "--only-show-errors"], stdout=subprocess.PIPE
    ) as proc:
        actual = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        if proc.wait() or actual != expected:
            raise ValueError(f"Published hash mismatch: {uri}")


def put(path, uri, cache="public,max-age=31536000,immutable"):
    run(
        "aws",
        "s3",
        "cp",
        path,
        uri,
        "--only-show-errors",
        "--checksum-algorithm",
        "SHA256",
        "--cache-control",
        cache,
    )
    verify(uri, sha(path))


def artifact(path, prefix):
    checksum = sha(path)
    key = f"artifacts/{checksum}/{path.name}"
    put(path, f"{prefix}/{key}")
    return dict(name=path.name, bytes=path.stat().st_size, sha256=checksum, key=key)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def publish_regions(args):
    prefix = f"s3://{args.bucket}/data/v6/regions/{args.revision}"
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        staging = Path(tmp)
        entries = []
        for pixel in args.pixels:
            folder = args.work / "regions" / f"pixel-{pixel}"
            names = [
                "stars-gaia.bin",
                "stars-gaia.pm.bin",
                "star-distances.bin",
                "blind-gaia17.idx",
                "gaia-dr4.bin",
            ]
            files = []
            for name in names:
                if name != "stars-gaia.pm.bin":
                    run(args.seiza, "catalog", "validate", "--data", folder / name)
                files.append(
                    dict(
                        name=name,
                        sha256=sha(folder / name),
                        bytes=(folder / name).stat().st_size,
                    )
                )
            archive = staging / f"gaia-dr4-g17-order3-{pixel}.tar.zst"
            run(
                "tar",
                "--sort=name",
                "--mtime=@0",
                "--owner=0",
                "--group=0",
                "--numeric-owner",
                "-I",
                "zstd -3",
                "-cf",
                archive,
                "-C",
                folder,
                *names,
            )
            entry = dict(
                order=3, pixel=pixel, core=artifact(archive, prefix), files=files
            )
            xp = folder / "gaia-dr4.xp" / f"pixel-{pixel:08d}.bin"
            if xp.exists():
                entry["xp"] = artifact(xp, prefix)
                entry["xp"]["install_path"] = f"gaia-dr4.xp/{xp.name}"
                entry["xp"]["spectra"] = (xp.stat().st_size - 32) // 340
            entries.append(entry)
        manifest = dict(
            gaia_release="DR4",
            epoch=2017.5,
            max_mag=17,
            ordering="NESTED",
            coverage="regional",
            shards=entries,
        )
        path = args.work / "regional-manifest.json"
        write_json(path, manifest)
        put(path, f"{prefix}/manifest.json")


def complete(args):
    if not args.archive_state.exists():
        return False
    archived = json.loads(args.archive_state.read_bytes())
    parts = [
        (json.loads(p.read_bytes()), p)
        for p in args.input.glob("order-*/pixel-*/science.json")
    ]
    end = total = 0
    for item, path in sorted(
        parts, key=lambda pair: pair[0]["source_id_min_inclusive"]
    ):
        if (item["release"], item["epoch"], item["max_mag"]) != (
            "Gaia DR4",
            2017.5,
            17,
        ):
            raise ValueError(f"Wrong release or magnitude selection in {path}")
        if (
            item["source_id_min_inclusive"] != end
            or archived.get(str(path.relative_to(args.input))) != item["sha256"]
        ):
            return False
        end = item["source_id_max_exclusive"]
        total += item["sources"]
    if end != 12 << 59:
        return False
    if total != args.expected:
        raise ValueError(f"Expected {args.expected} archive sources, found {total}")
    return True


def publish_allsky(args):
    while not complete(args):
        time.sleep(60)
    root = args.work / "allsky"
    if not root.exists():
        run(
            args.seiza,
            "build-data",
            "gaia-dr4-bundle",
            "--compact",
            "--input",
            args.input,
            "--hipparcos",
            args.hipparcos,
            "--output",
            root,
        )
    with (root / "gaia-dr4.bin").open("rb") as stream:
        scope = struct.unpack("<8sQQQd", stream.read(40))
    if scope != (b"SEIZAG43", 2**64 - 1, 0, 0, 17.0):
        raise ValueError("Release requires a compact all-sky science catalog to G17")
    with (root / "stars-gaia.bin").open("rb") as stream:
        magic, _, epoch, count = struct.unpack("<8sIdQ", stream.read(28))
    if (magic, epoch, count) != (b"SEIZAST2", 2017.5, args.expected):
        raise ValueError(
            "Release solver header disagrees with the all-sky source count"
        )
    files = args.work / "staging"
    version = f"catalog-bundle-v6-{args.revision}"
    manifest = args.work / f"{version}.json"
    source = f"s3://{args.bucket}/data/v5"
    prefix = f"s3://{args.bucket}/data/v6"
    base = args.work / "v5-base.json"
    run("aws", "s3", "cp", source + "/manifest.json", base, "--only-show-errors")
    run(
        args.seiza,
        "build-data",
        "manifest",
        "--dir",
        root,
        "--version",
        version,
        "--base-manifest",
        base,
        "--artifact-dir",
        files,
        "--zstd-level",
        "3",
        "--output",
        manifest,
    )
    document = json.loads(manifest.read_bytes())
    for item in document["files"] + document.get("transports", []):
        key = item["key"]
        uri = f"{prefix}/{key}"
        local = files / key
        if local.exists():
            put(local, uri)
        else:
            run("aws", "s3", "cp", f"{source}/{key}", uri, "--only-show-errors")
            verify(uri, item["sha256"])
    delta = args.work / "blind-gaia13-to-dr4-g17.delta.zst"
    tool = Path(__file__).with_name("gaia-dr4-blind-delta.py")
    if not delta.exists():
        run(
            sys.executable,
            tool,
            "build",
            args.g13_index,
            root / "blind-gaia17.idx",
            delta,
        )
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        restored = Path(tmp) / "blind-gaia17.idx"
        run(sys.executable, tool, "apply", args.g13_index, delta, restored)
        if sha(restored) != sha(root / "blind-gaia17.idx"):
            raise ValueError("Upgrade did not reproduce the full index")
    upgrade = artifact(delta, prefix)
    upgrade.update(
        base_sha256=sha(args.g13_index), target_sha256=sha(root / "blind-gaia17.idx")
    )
    upgrades = args.work / "blind-upgrade.json"
    write_json(upgrades, upgrade)
    put(upgrades, f"{prefix}/revisions/{version}/blind-upgrade.json")
    put(manifest, f"{prefix}/revisions/{version}/manifest.json")
    # This is the first v6 release. A late or retried job must never move
    # a public pointer back from a newer revision.
    created = subprocess.run(
        [
            "aws",
            "s3api",
            "put-object",
            "--bucket",
            args.bucket,
            "--key",
            "data/v6/manifest.json",
            "--body",
            str(manifest),
            "--content-type",
            "application/json",
            "--cache-control",
            "public,max-age=300",
            "--checksum-algorithm",
            "SHA256",
            "--if-none-match",
            "*",
        ],
        capture_output=True,
    )
    if created.returncode and b"PreconditionFailed" not in created.stderr:
        raise RuntimeError(created.stderr.decode())
    verify(f"{prefix}/manifest.json", sha(manifest))
    print(f"Published verified {version}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seiza", type=Path, required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--revision", required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    region = modes.add_parser("regions")
    region.add_argument("--pixels", type=int, nargs="+", required=True)
    sky = modes.add_parser("allsky")
    for name in ("input", "archive-state", "hipparcos", "g13-index"):
        sky.add_argument("--" + name, type=Path, required=True)
    sky.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    (publish_regions if args.mode == "regions" else publish_allsky)(args)
