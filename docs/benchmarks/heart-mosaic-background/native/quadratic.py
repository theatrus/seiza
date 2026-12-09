"""Measure the residual Heart background after full-resolution quadratic subtraction."""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from figures import HEART_LABELS, MODES, grid, show
from measure import image, sky_tiles


def run(work, output, cli):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.1), layout="constrained")
    results = {}
    for band, row in zip("GB", axes, strict=True):
        root = work / ("Full" + band)
        baseline = image(root / "missing/stack.fits")
        results[band] = {}
        previews = []
        for mode in MODES:
            directory = root / mode
            dest = directory / "quadratic.fits"
            subprocess.run(
                [
                    cli,
                    "background",
                    directory / "stack.fits",
                    "--model",
                    "polynomial",
                    "--degree",
                    "2",
                    "--output",
                    dest,
                ],
                check=True,
            )
            after = image(dest)
            results[band][mode] = sky_tiles(baseline, after)
            binned = grid(after)
            h, w = binned.shape
            previews.append(
                binned[int(0.34 * h) : int(0.65 * h), int(2 * w / 3) : int(0.985 * w)]
            )
            del after
        limits = np.nanpercentile(previews[1], [1, 98])
        for ax, data, label in zip(row, previews, HEART_LABELS, strict=True):
            show(ax, data, limits)
            ax.set_title(f"{band} · {label}")
    fig.suptitle(
        "Heart • right-hand top/bottom join after native quadratic subtraction\nCommon display stretch within each band"
    )
    fig.savefig(output / "heart-quadratic.jpg", dpi=150)
    plt.close(fig)
    (output / "quadratic.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("working", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cli", default="seiza")
    args = parser.parse_args()
    run(args.working, args.output, args.cli)
