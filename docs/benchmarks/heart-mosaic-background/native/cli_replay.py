"""Exercise mixed calibration sessions through the monolithic seiza stack command."""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from figures import grid, show
from measure import cell_errors, image, sky_tiles

MODES = ("missing", "sky")


def stack(cli, inputs, work, band):
    # The native benchmark selected eight lights per pointing in this manifest.
    job = json.loads((inputs / f"{band}.json").read_text())
    selected = []
    for panel in range(4):
        frames = [f for f in job["frames"] if f["panel"] == panel]
        assert len(frames) == 8
        selected.extend([frames[0], frames[4]])
    for mode in MODES:
        base = work / f"{band}-{mode}"
        matched = {"flat": job["flats"][1], "pedestal": job["pedestal"]}
        donor = {
            "flat": job["flats"][1],
            "sky_flat_pedestal_adu": job["pedestal"],
            "tolerances": {"rotation_deg": 3.0},
        }
        plan = {
            "sessions": [donor if mode == "sky" else {}, matched],
            "assignments": [int(f["panel"] == 1) for f in selected],
        }
        manifest = base.with_suffix(".json")
        manifest.write_text(json.dumps(plan, indent=2) + "\n")
        subprocess.run(
            [
                cli,
                "stack",
                "--reference",
                "expand",
                "--calibration-sessions",
                manifest,
                "--no-gpu",
                "--defects",
                "off",
                "--reintegrate",
                "--workers",
                "1",
                "--match-mosaic-backgrounds",
                "--pipeline-memory-mib",
                "192",
                "--report",
                work / f"{band}-{mode}-report.json",
                "-o",
                base.with_suffix(".fits"),
                *[f["path"] for f in selected],
            ],
            check=True,
        )


def join_center(report, input_shape):
    # Find the panel 1/3 sky independently of the CLI's chosen anchor and orientation.
    centers = []
    for panel in (1, 3):
        label = f"Heart and Soul Nebula Panel {panel}"
        positions = []
        for row in report["post_stack"]["context"]["frames"]:
            if label not in Path(row["source"]).parts:
                continue
            t = row["mapping"]["transform"]
            angle = t["rotation_radians"]
            cs, sn = np.cos(angle), np.sin(angle)
            sensor_center = (np.array(input_shape) - 1) / 2
            positions.append(
                t["scale"] * (np.array([[cs, -sn], [sn, cs]]) @ sensor_center)
                + [t["translation_x"], t["translation_y"]]
            )
        assert len(positions) == 2
        centers.append(np.mean(positions, axis=0))
    return np.rint(np.mean(centers, axis=0)).astype(int)


def panel_disagreement(binary, job, report, work, band, mode):
    # Use the CLI's freshly fitted mappings and weights to obtain its panel
    # means before blending, using the same diagnostic as the full-depth study.
    panels = {f["path"]: f["panel"] for f in job["frames"]}
    frames = [
        {
            "path": f["source"],
            "panel": panels[f["source"]],
            "weight": f["weight"],
            "mapping": f["mapping"],
        }
        for f in report["post_stack"]["context"]["frames"]
    ]
    dest = work / f"{band}-{mode}-panels"
    dest.mkdir(exist_ok=True)
    job_path, arm = dest / "job.json", dest / "arm.json"
    job_path.write_text(json.dumps(dict(job, frames=frames, mean_blocks=True)))
    arm.write_text(json.dumps({"panels": [mode, "matched", mode, mode], "donor": 1}))
    subprocess.run([binary, "stack", job_path, arm, dest], check=True)
    values = [image(p) for p in sorted(dest.glob("panel-*.fits"))]
    return cell_errors(values, None)["pair_medians"]["1-3"]


def compare(inputs, work, output, replay, cli):
    import seiza

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), layout="constrained")
    results = {}
    for band, row in zip("GB", axes, strict=True):
        job = json.loads((inputs / f"{band}.json").read_text())
        hdr = seiza.read_image_header(job["reference"])["headers"]
        crops, anchors, refs = [], [], []
        results[band] = {}
        for mode in MODES:
            report = json.loads((work / f"{band}-{mode}-report.json").read_text())
            assert (report["accepted_frames"], report["rejected_frames"]) == (8, 0)
            context = report["post_stack"]["context"]
            refs.append(context["frames"][0]["source"])
            t = context["frames"][0]["mapping"]["transform"]
            anchors.append(
                np.array([t["translation_x"], t["translation_y"]], dtype=int)
            )
            if mode == "missing":
                center = join_center(report, [hdr["NAXIS1"], hdr["NAXIS2"]])
            assert refs[0] == refs[-1]
            x, y = center + anchors[-1] - anchors[0]
            im = image(work / f"{band}-{mode}.fits")
            crop = im[y - 896 : y + 896, x - 1792 : x + 1792].copy()
            assert crop.shape == (1792, 3584)
            del im
            crops.append(crop)
            stats = sky_tiles(crops[0], crop)
            results[band][mode] = {
                "accepted": report["accepted_frames"],
                "tiles": stats["tiles"],
                "sky_spread_adu": stats["faint_spread"],
                "crop_center_xy": [int(x), int(y)],
            }
            after = work / f"{band}-{mode}-quadratic.fits"
            subprocess.run(
                [
                    cli,
                    "background",
                    work / f"{band}-{mode}.fits",
                    "--model",
                    "polynomial",
                    "--degree",
                    "2",
                    "--output",
                    after,
                ],
                check=True,
            )
            residual = image(after)[y - 896 : y + 896, x - 1792 : x + 1792]
            results[band][mode]["after_quadratic_sky_spread_adu"] = sky_tiles(
                crops[0], residual
            )["faint_spread"]
            del residual
            results[band][mode]["panel_1_3_disagreement_adu"] = panel_disagreement(
                replay, job, report, work, band, mode
            )
        data = [grid(a) for a in crops]
        limits = np.nanpercentile(data[1], [1, 98])
        for ax, pixels, label in zip(
            row, data, ["Original calibration", "Additive sky correction"], strict=True
        ):
            show(ax, pixels, limits)
            ax.set_title(f"{band} · {label}")
    fig.suptitle(
        "Heart • panel 1/3 join in the monolithic CLI stack\nTwo native exposures per pointing, common stretch within each band"
    )
    fig.savefig(output / "cli-heart.jpg", dpi=150)
    plt.close(fig)
    (output / "cli-heart.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="native benchmark working directory")
    parser.add_argument("work", type=Path, help="directory for raw replay products")
    parser.add_argument("output", type=Path, help="directory for the figure and JSON")
    parser.add_argument("--cli", default="seiza")
    parser.add_argument(
        "--replay", required=True, type=Path, help="native benchmark helper binary"
    )
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    if not args.measure_only:
        for band in "GB":
            stack(args.cli, args.inputs, args.work, band)
    compare(args.inputs, args.work, args.output, args.replay, args.cli)
