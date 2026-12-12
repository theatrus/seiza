#!/usr/bin/env python3
"""Publish verified compact G17 regional packs or the completed all-sky v6 release."""

import argparse
import csv
import hashlib
import json
import os
import re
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
        products = {}
        for entry in entries:
            pixel = entry["pixel"]
            for kind in ("core", "xp"):
                if kind not in entry:
                    continue
                artifact_info = entry[kind]
                product = dict(
                    description=f"Regional DR4 G17 {kind} archive from {args.revision}",
                    max_g=17,
                    healpix_order3_pixel=pixel,
                    url=f"regions/{args.revision}/{artifact_info['key']}",
                )
                if kind == "xp":
                    product.update(
                        spectra=artifact_info["spectra"], formats=["SEIZAXP1"]
                    )
                products[f"region-{args.revision}-{pixel}-{kind}"] = product
        publish_products(args, [], products)


def publish_xp(args):
    """Verify and publish all Gaia-flagged spectra in one complete order-3 cell."""
    pixel = args.pixel
    if not 0 <= pixel < 768:
        raise ValueError("Order-3 pixel must be between 0 and 767")
    lower, upper = pixel << 53, (pixel + 1) << 53
    parts = []
    for path in args.input.glob("order-*/pixel-*/science.json"):
        m = json.loads(path.read_bytes())
        start = m["source_id_min_inclusive"]
        if lower <= start < upper:
            parts.append((start, path.parent, m))
    expected = []
    end = lower
    directories = []
    for start, directory, m in sorted(parts):
        if start != end or m["release"] != "Gaia DR4" or m["max_mag"] != args.max_mag:
            raise ValueError(
                f"Wrong G{args.max_mag} partition or discontinuous coverage at {directory}"
            )
        end = m["source_id_max_exclusive"]
        xp = json.loads((directory / "xp.json").read_bytes())
        if (
            xp["science_sha256"] != m["sha256"]
            or sha(directory / "science.csv") != m["sha256"]
        ):
            raise ValueError(f"XP does not match the source partition at {directory}")
        with (directory / "science.csv").open(newline="") as stream:
            ids = [
                int(r["source_id"])
                for r in csv.DictReader(stream)
                if r["has_xp"].lower() in {"true", "t", "1"}
            ]
        if len(ids) != m["with_published_xp"] or len(ids) != xp["expected_spectra"]:
            raise ValueError(f"Wrong XP count at {directory}")
        expected.extend(ids)
        directories.append(directory)
    if end != upper:
        raise ValueError(f"Incomplete source coverage for pixel {pixel}")
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        stage = Path(tmp)
        name = f"pixel-{pixel:08d}"
        pack = stage / f"{name}.bin"
        xp_args = [arg for d in directories for arg in ("--xp", d)]
        run(
            args.seiza,
            "build-data",
            "gaia-dr4-xp-pack",
            "--pixel",
            str(pixel),
            "--output",
            pack,
            *xp_args,
        )
        with pack.open("rb") as stream:
            magic, packed_pixel, count, reserved = struct.unpack(
                "<8sQQQ", stream.read(32)
            )
            if (magic, packed_pixel, count, reserved) != (
                b"SEIZAXP1",
                pixel,
                len(expected),
                0,
            ):
                raise ValueError("Invalid XP pack header")
            actual = struct.iter_unpack("<Q", stream.read(8 * count))
            if any(
                source != record[0]
                for source, record in zip(expected, actual, strict=True)
            ):
                raise ValueError("Packed XP identifiers differ from Gaia source flags")
        raw = stage / f"{name}-raw.tar.zst"
        members = [
            str(d.relative_to(args.input) / f)
            for d in directories
            for f in ("science.json", "xp.json", "xp.jsonl", "xp-upstream")
        ]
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
            raw,
            "-C",
            args.input,
            *members,
        )
        raw_key = f"raw/gaia-dr4/g{args.max_mag}-xp/{args.revision}/{raw.name}"
        put(raw, f"s3://{args.bucket}/{raw_key}")
        run(
            "rsync",
            "-ac",
            "--mkpath",
            raw,
            args.barium.rstrip("/") + "/" + args.revision + "/",
        )
        canonical = pack.with_name(f"gaia-dr4-xp-{name}.bin")
        pack.rename(canonical)
        products = {
            f"xp-{pixel}": dict(
                description=f"Every Gaia-flagged mean XP spectrum through G{args.max_mag} in this NESTED cell",
                max_g=args.max_mag,
                healpix_order3_pixel=pixel,
                formats=["SEIZAXP1"],
                spectra=len(expected),
                sources=sum(m["sources"] for _, _, m in parts),
                files=[canonical.name],
            )
        }
        publish_products(args, [canonical], products)


def publish_extras(args):
    products = json.loads(args.products.read_bytes()) if args.products else {}
    publish_products(args, args.files, products, args.expected)


def publish_products(args, paths, product_updates, expected=None):
    """Merge optional products into v6, using the previous ETag to preserve concurrent changes."""
    for attempt in range(8):
        if try_publish_products(args, paths, product_updates, expected):
            return
        print("DR4 manifest changed during publication; retrying with its latest revision", flush=True)
        time.sleep(min(2 ** attempt, 15))
    raise RuntimeError("Could not publish after eight concurrent DR4 manifest updates")


def try_publish_products(args, paths, product_updates, expected):
    prefix = f"s3://{args.bucket}/data/v6"
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        stage = Path(tmp)
        incoming = stage / "incoming"
        incoming.mkdir()
        names = set()
        if not paths and not product_updates:
            raise ValueError("Supply optional files or product metadata")
        for path in paths:
            if path.name in names:
                raise ValueError(f"Repeated artifact: {path.name}")
            names.add(path.name)
            with path.open("rb") as f:
                header = f.read(40)
            if path.name == "stars-deep-dr4-gaia20.bin":
                if struct.unpack("<8sIdQ", header[:28]) != (
                    b"SEIZAST2",
                    180,
                    2017.5,
                    expected,
                ):
                    raise ValueError("Wrong all-sky G20 solver header or source count")
                run(args.seiza, "catalog", "validate", "--data", path)
                product_updates["solver-g20"] = dict(
                    description="All-sky DR4 G20 verification with the shared key-ordered DR4 blind index",
                    max_g=20,
                    formats=["SEIZABI2", "SEIZAST2"],
                    sources=expected,
                    files=[
                        "stars-deep-dr4-gaia20.bin",
                        "blind-gaia17.idx",
                        "objects.bin",
                        "minor-bodies.bin",
                        "transients.bin",
                    ],
                )
            else:
                match = re.fullmatch(
                    r"gaia-dr4-(xp|g20-science)-pixel-([0-9]{8})\.bin", path.name
                )
                if not match:
                    raise ValueError(f"Unexpected optional catalog name {path.name}")
                kind, pixel = match[1], int(match[2])
                if pixel >= 768:
                    raise ValueError("Invalid order-3 cell")
                if kind == "xp":
                    magic, cell, count, reserved = struct.unpack("<8sQQQ", header[:32])
                    if (magic, cell, reserved) != (
                        b"SEIZAXP1",
                        pixel,
                        0,
                    ) or path.stat().st_size != 32 + 340 * count:
                        raise ValueError(f"Invalid XP pack {path}")
                else:
                    if struct.unpack("<8sQQQd", header) != (
                        b"SEIZAG43",
                        3,
                        pixel,
                        0,
                        20.0,
                    ):
                        raise ValueError(f"Invalid G20 science coverage in {path}")
                    run(args.seiza, "catalog", "validate", "--data", path)
                if not any(
                    path.name in p.get("files", []) for p in product_updates.values()
                ):
                    if kind == "xp":
                        product_updates[f"xp-{pixel}"] = dict(
                            description="Regional calibrated DR4 XP spectra",
                            files=[path.name],
                            formats=["SEIZAXP1"],
                            healpix_order3_pixel=pixel,
                            spectra=count,
                        )
                    else:
                        product_updates[f"science-g20-{pixel}"] = dict(
                            description="Regional G20 DR4 astrometry and photometry",
                            files=[path.name],
                            formats=["SEIZAG43"],
                            healpix_order3_pixel=pixel,
                            max_g=20,
                        )
            os.link(path, incoming / path.name)
        base = stage / "base.json"
        got = subprocess.check_output(
            [
                "aws",
                "s3api",
                "get-object",
                "--bucket",
                args.bucket,
                "--key",
                "data/v6/manifest.json",
                str(base),
            ]
        )
        original = json.loads(base.read_bytes())
        if not original["version"].startswith("catalog-bundle-v6-"):
            raise ValueError("Unexpected DR4 base manifest")
        version = "catalog-bundle-v6-" + args.revision
        manifest = stage / "manifest.json"
        objects = stage / "objects"
        run(
            args.seiza,
            "build-data",
            "manifest",
            "--dir",
            incoming,
            "--version",
            version,
            "--base-manifest",
            base,
            "--artifact-dir",
            objects,
            "--zstd-level",
            "3",
            "--output",
            manifest,
        )
        result = json.loads(manifest.read_bytes())
        result["products"] = {**original.get("products", {}), **product_updates}
        for key, product in result["products"].items():
            if (
                not product.get("description")
                or not (product.get("files") or product.get("url"))
                or set(product.get("files", [])) - {f["name"] for f in result["files"]}
            ):
                raise ValueError(f"Invalid product {key}")
        write_json(manifest, result)
        for field in ("files", "transports"):
            old = {e["name"]: e for e in original[field]}
            retained = {e["name"]: e for e in result[field] if e["name"] not in names}
            if retained != {k: v for k, v in old.items() if k not in names}:
                raise ValueError("Publishing would change an unrelated artifact")
            for row in result[field]:
                if row["name"] in names:
                    put(objects / row["key"], f"{prefix}/{row['key']}")
        if all(
            original.get(k) == result.get(k)
            for k in ("files", "transports", "products")
        ):
            return True
        # Keep each revision immutable, even if a concurrent publisher won.
        digest = sha(manifest)
        put(manifest, f"{prefix}/revisions/{version}-{digest}/manifest.json")
        publication = subprocess.run(
            [
                "aws",
                "s3api",
                "put-object",
                "--bucket",
                args.bucket,
                "--key",
                "data/v6/manifest.json",
                "--body",
                manifest,
                "--content-type",
                "application/json",
                "--cache-control",
                "public,max-age=300",
                "--checksum-algorithm",
                "SHA256",
                "--if-match",
                json.loads(got)["ETag"],
            ],
            capture_output=True,
        )
        if b"PreconditionFailed" in publication.stderr:
            return False
        if publication.returncode:
            raise RuntimeError(publication.stderr.decode(errors="replace").strip())
        print(f"Published {sorted(names)} in the DR4 v6 manifest", flush=True)
        return True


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
    extras = modes.add_parser("extras")
    extras.add_argument("--files", nargs="+", type=Path, default=[])
    extras.add_argument(
        "--products", type=Path, help="Descriptive product entries to add or update"
    )
    extras.add_argument(
        "--expected",
        type=int,
        help="Independent ESA count for an all-sky G20 solver file",
    )
    xp = modes.add_parser("xp")
    xp.add_argument("--max-mag", type=int, choices=[17, 20], default=17)
    xp.add_argument("--pixel", type=int, required=True)
    xp.add_argument("--input", type=Path, required=True)
    xp.add_argument("--barium", required=True)
    sky = modes.add_parser("allsky")
    for name in ("input", "archive-state", "hipparcos", "g13-index"):
        sky.add_argument("--" + name, type=Path, required=True)
    sky.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    {
        "regions": publish_regions,
        "extras": publish_extras,
        "xp": publish_xp,
        "allsky": publish_allsky,
    }[args.mode](args)
