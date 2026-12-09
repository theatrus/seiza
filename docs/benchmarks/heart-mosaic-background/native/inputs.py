"""Build raw-light manifests for the Heart and independent M31 replays."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np

import seiza


def fingerprint(path):
    stat = path.stat()
    sec, ns = divmod(stat.st_mtime_ns, 10**9)
    return hashlib.sha256(
        os.fsencode(path) + struct.pack("<QQI", stat.st_size, sec, ns)
    ).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def m31(archive, output):
    db = "db-49b9f973"
    stacks = archive / "_PsfGuard/stacks" / db / "stack-previews"
    jobs = [
        "253235e76ac55cbaaffd982ae49fdf4319cda96ba8eaf2639adaac0884134089",
        "396a78fd1b39f9ae28ebc5e2d8f61cdd4c853ecca8b4aabe744559b3b5944faf",
    ]
    masters = archive / "_PsfGuard/calibration-masters" / db / "calibration-masters"
    source = archive / "_ByTelescope/starfront-redcat61/_Source/2026"
    groups = [
        g
        for job in jobs
        for g in json.loads((stacks / job / "manifest.json").read_text())["groups"]
        if g["filter_name"] == "OIII"
    ]
    groups.sort(key=lambda g: g["target_name"])
    assert len(groups) == 2
    job = {"frames": [], "flats": [], "pedestal": None}
    for panel, group in enumerate(groups):
        cal = group["calibration"]
        for key in ["bias", "dark"]:
            path = str(masters / cal[key + "_master"])
            assert job.setdefault(key, path) == path
        assert len(cal["session_details"]) == 1 and cal["flat_frames"] >= 4
        job["flats"].append(str(masters / cal["flat_master"]))
        paths = {
            fingerprint(p): p
            for p in (source / group["target_name"]).glob("*/LIGHT/*OIII*.fits")
        }
        for frame in group["frames"]:
            if frame["disposition"] not in ("reference", "accepted"):
                continue
            path = str(paths[frame["source_fingerprint"]])
            if panel == 0 and frame["image_id"] == group["reference_image_id"]:
                job["reference"] = path
            job["frames"].append(
                {
                    "path": path,
                    "panel": panel,
                    "weight": frame.get("integration_weight") or [1.0],
                }
            )
    assert len(set(job["flats"])) == 2
    save(output, job)


def canvas(path, binary):
    job = json.loads(path.read_text())
    reg = path.with_suffix(".registration.json")
    subprocess.run([binary, "align", path, reg], check=True)
    records = json.loads(reg.read_text())
    job["frames"] = [
        f for f, r in zip(job["frames"], records, strict=True) if "rejected" not in r
    ]
    records = [r for r in records if "rejected" not in r]
    assert all(sum(f["panel"] == i for f in job["frames"]) >= 5 for i in range(2)), (
        "insufficient frames for two pointings"
    )
    pixels = seiza.read_image_header(job["reference"])["headers"]
    w, h = pixels["NAXIS1"], pixels["NAXIS2"]
    corners = []
    for r in records:
        t = r["transform"]
        c, s = np.cos(t["rotation_radians"]), np.sin(t["rotation_radians"])
        points = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
        corners.extend(
            points @ np.array([[c, s], [-s, c]]) * t["scale"]
            + [t["translation_x"], t["translation_y"]]
        )
    low = np.floor(np.min(corners, axis=0)).astype(int) - 8
    width, height = (np.ceil(np.max(corners, axis=0)).astype(int) + 9 - low).tolist()
    for frame, record in zip(job["frames"], records, strict=True):
        t = record["transform"].copy()
        t["translation_x"] -= float(low[0])
        t["translation_y"] -= float(low[1])
        mapping = {
            "schema_version": 1,
            "reference_width": width,
            "reference_height": height,
            "transform": t,
            "normalization": {
                "schema_version": 1,
                "width": width,
                "height": height,
                "channels": 1,
                "tile_size": max(width, height),
                "columns": 1,
                "rows": 1,
                "gains": [1.0],
                "offsets": [0.0],
            },
        }
        if record["warp"]:
            warp = record["warp"].copy()
            warp["center_x"] -= float(low[0])
            warp["center_y"] -= float(low[1])
            mapping["warp"] = warp
        frame["mapping"] = mapping
    save(path, job)


def heart(archive, mono, output, band, all_lights=False):
    source = json.loads((mono / (band + ".json")).read_text())
    detail = next(
        s
        for s in source["calibration"]["session_details"]
        if ";flat=flat-" in s["masters_signature"]
    )
    flat = detail["masters_signature"].split(";flat=")[1].split(";")[0]
    folder = archive / "_PsfGuard/calibration-masters/db-a01c581c/calibration-masters"
    frames = []
    for panel in range(1, 5):
        pool = sorted(
            (f for f in source["frames"] if f["panel"] == panel),
            key=lambda f: f["path"],
        )
        selected = (
            range(len(pool))
            if all_lights
            else np.linspace(0, len(pool) - 1, 8).round().astype(int)
        )
        for i in selected:
            frames.append(dict(pool[i], panel=panel - 1))
    save(
        output,
        {
            "frames": frames,
            "reference": frames[0]["path"],
            "bias": None,
            "dark": None,
            "pedestal": detail["estimated_pedestal_adu"],
            "mean_blocks": all_lights,
            "flats": [None, str(folder / flat), None, None],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("heart_mono", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--align", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for band in "GB":
        heart(args.archive, args.heart_mono, args.out / (band + ".json"), band)
    for band in "GB":
        heart(
            args.archive,
            args.heart_mono,
            args.out / ("Full" + band + ".json"),
            band,
            True,
        )
    m31(args.archive, args.out / "M31.json")
    if args.align:
        canvas(args.out / "M31.json", args.align)
