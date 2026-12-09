"""Summarize acquisition geometry, calibration and replay selection."""

import argparse
import json
from pathlib import Path

import numpy as np

import seiza


def dataset(root, name):
    job_name = name.split("-")[0]
    job = json.loads((root / (job_name + ".json")).read_text())
    reference = root / name / ("missing" if name.startswith("Full") else "reference")
    panels = sorted(reference.glob("panel-*.fits"))
    support = np.stack([np.isfinite(seiza.read_image(p)[0].squeeze()) for p in panels])
    cover = support.sum(axis=0)
    result = {
        "canvas": [
            job["frames"][0]["mapping"]["reference_width"],
            job["frames"][0]["mapping"]["reference_height"],
        ],
        "shared_fraction_of_covered_grid": float(
            (cover >= 2).sum() / (cover > 0).sum()
        ),
        "panels": [],
    }
    for i, flat in enumerate(job["flats"]):
        frames = [f for f in job["frames"] if f["panel"] == i]
        centers = []
        for f in frames:
            h = seiza.read_image_header(f["path"])["headers"]
            u, v = (h["NAXIS1"] - 1) / 2, (h["NAXIS2"] - 1) / 2
            t = f["mapping"]["transform"]
            a = t["rotation_radians"]
            centers.append(
                [
                    t["translation_x"] + t["scale"] * (u * np.cos(a) - v * np.sin(a)),
                    t["translation_y"] + t["scale"] * (u * np.sin(a) + v * np.cos(a)),
                ]
            )
        row = {
            "lights": len(frames),
            "nights": sorted({Path(f["path"]).parts[-3] for f in frames}),
            "median_center_px": np.median(centers, axis=0).tolist(),
        }
        if flat is not None:
            hdr = seiza.read_image_header(flat)["headers"]
            row["master_flat"] = {
                "file": Path(flat).name,
                "date": hdr.get("DATE-OBS"),
                "inputs": hdr.get("NCOMBINE"),
            }
        result["panels"].append(row)
    if len(panels) == 2:
        result["center_separation_px"] = float(
            np.linalg.norm(
                np.diff([r["median_center_px"] for r in result["panels"]], axis=0)
            )
        )
        regs = json.loads((root / (job_name + ".registration.json")).read_text())
        kept = [r for r in regs if "rejected" not in r]
        result["registration"] = {
            "accepted": len(kept),
            "rejected": len(regs) - len(kept),
            "min_stars": min(r["stars"] for r in kept),
            "max_rms_px": max(r["rms"] for r in kept),
        }
        flats = [
            seiza.read_image(f)[0].squeeze()[::8, ::8].copy() for f in job["flats"]
        ]
        a, b = [f / np.nanmedian(f) for f in flats]
        result["flat_ratio_abs_percent_p50_p90_p99"] = np.nanpercentile(
            abs(100 * (a / b - 1)), [50, 90, 99]
        ).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("working", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = {
        f: dataset(args.working, f)
        for f in ["FullG", "FullB", "M31", "M31-strip", "Sadr"]
    }
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
