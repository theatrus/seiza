"""Build a coarse mosaic with panel 2 as the calibrated sky anchor."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from overlaps import (
    UNCALIBRATED,
    flat_templates,
    observed_profiles,
    overlap_cells,
    robust_fit,
)
from scipy.ndimage import distance_transform_edt


def planes(incidence, x, y, center):
    # Panel 2 has the flat and retains its entire measured sky in both previews.
    free = incidence[:, UNCALIBRATED]
    return np.hstack(
        [
            free,
            free * (x[:, None] - center[0]) / 5000,
            free * (y[:, None] - center[1]) / 5000,
        ]
    )


def preview(mono, flats, band, sky):
    manifest = json.loads((mono / (band + ".json")).read_text())
    flat = flat_templates(manifest, flats)
    with np.load(mono / band / "reference.npz") as reference:
        p, q, x, y, delta = overlap_cells(reference)
        depth = reference["depth"]
        light = reference["means"]
    incidence = (p[:, None] == np.arange(4)).astype(float) - (
        q[:, None] == np.arange(4)
    )
    center = (x.mean(), y.mean())
    design = planes(incidence, x, y, center)
    _, flat_diff, _ = observed_profiles(manifest, flat, x, y, incidence)
    raw_beta = robust_fit(design, delta)
    flat_beta = robust_fit(design, delta - flat_diff @ sky)

    h, w = depth.shape[1:]
    row, col = np.indices((h, w))
    x, y = col.ravel() * 8 + 3.5, row.ravel() * 8 + 3.5
    images = np.zeros((2, h, w))
    weights = np.zeros((h, w))
    for panel in range(4):
        valid = depth[panel] > 0.85
        # Use an identical taper and depth map for both fits.
        weight = (
            np.minimum(distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1] / 128, 1)
            * depth[panel]
        )
        weight = weight[valid]
        support = np.zeros((len(weight), 4))
        support[:, panel] = 1
        xx, yy = x[valid.ravel()], y[valid.ravel()]
        basis = planes(support, xx, yy, center)
        field = np.zeros_like(xx)
        if panel in UNCALIBRATED:
            for start in range(0, len(xx), 32768):
                chunk = slice(start, start + 32768)
                _, template, _ = observed_profiles(
                    manifest, flat, xx[chunk], yy[chunk], support[chunk]
                )
                field[chunk] = template @ sky
        data = light[panel][valid]
        images[0, valid] += weight * (data - basis @ raw_beta)
        images[1, valid] += weight * (data - basis @ flat_beta - field)
        weights[valid] += weight
    return np.divide(
        images, weights, where=weights > 0, out=np.full_like(images, np.nan)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mono", type=Path)
    parser.add_argument("flats", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    records = json.loads((args.results / "overlaps.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    for axs, band in zip(axes, "GB"):
        sky = np.median(records[band]["raw_sky_adu_panels_1_3_4"], axis=1)
        before, after = preview(args.mono, args.flats, band, sky)
        low, high = np.nanpercentile(after, [1, 98])
        for ax, im, title in zip(
            axs, [before, after], ["Overlap planes", "Detector flat + overlap planes"]
        ):
            ax.imshow(
                np.arcsinh((im - low) / 1.5),
                cmap="gray",
                origin="upper",
                vmin=0,
                vmax=np.arcsinh((high - low) / 1.5),
                interpolation="nearest",
            )
            ax.set_title(band + " · " + title)
            ax.set_axis_off()
    fig.suptitle(
        "Heart mosaic · 8-pixel panel reconstruction\nIdentical stretch, coverage and weights within each band"
    )
    fig.savefig(args.results / "panel-reconstruction.jpg", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
