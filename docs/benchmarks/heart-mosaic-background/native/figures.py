"""Draw the native replays and their matched-flat comparisons."""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from measure import image

LABELS = ["Flat withheld", "Additive sky correction", "Transferred flat division"]
HEART_LABELS = ["Original flat coverage", *LABELS[1:]]
MODES = ["missing", "sky", "divide"]


def grid(a, size=8, median=False):
    h, w = (n // size for n in a.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        blocks = a[: h * size, : w * size].reshape(h, size, w, size)
        if median:
            return np.nanmedian(blocks, axis=(1, 3))
        return np.nanmean(blocks, axis=(1, 3))


def show(ax, data, limits):
    lo, hi = limits
    ax.imshow(
        np.arcsinh((data - lo) / (hi - lo) * 4),
        origin="upper",
        cmap="gray",
        vmin=0,
        vmax=np.arcsinh(4),
        interpolation="nearest",
    )
    ax.set_axis_off()


def heart(root, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.1), layout="constrained")
    for band, row in zip("GB", axes):
        data = [grid(image(root / ("Full" + band) / m / "stack.fits")) for m in MODES]
        limits = np.nanpercentile(data[1], [1, 98])
        for ax, a, label in zip(row, data, HEART_LABELS, strict=True):
            show(ax, a, limits)
            ax.set_title(f"{band} · {label}")
    fig.suptitle(
        "Heart • native monolithic replays\n240 lights per band • fixed registration, weights and display stretch within each band"
    )
    fig.savefig(output / "heart-native.jpg", dpi=150)
    plt.close(fig)


def sadr(root, output):
    folder = root / "Sadr"
    ref = image(folder / "reference/stack.fits")
    display = grid(ref)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.3), layout="constrained")
    show(axes[0, 0], display, np.nanpercentile(display, [2, 98]))
    axes[0, 0].set_title("Session-flat reference • Sadr and Butterfly")
    residuals = []
    for mode in MODES:
        a = image(folder / f"hold-1-{mode}/stack.fits")
        # Tile medians suppress point-source noise; all maps retain the same units.
        diff = grid(a - ref, 32, median=True)
        residuals.append(diff - np.nanmedian(diff))
    bound = max(0.01, np.nanpercentile(abs(residuals[0]), 97))
    for ax, err, title in zip(axes.flat[1:], residuals, LABELS, strict=True):
        im = ax.imshow(
            err,
            cmap="RdBu_r",
            vmin=-bound,
            vmax=bound,
            origin="upper",
            interpolation="nearest",
        )
        ax.set_axis_off()
        ax.set_title(title + " • error")
    fig.colorbar(
        im,
        ax=list(axes.flat[1:]),
        shrink=0.7,
        label="Difference from reference after removing one constant (ADU)",
    )
    fig.suptitle(
        "Sadr Hα • the second pointing’s flat withheld\nNative stacks, residuals in 32 × 32 pixel cells"
    )
    fig.savefig(output / "sadr-native.jpg", dpi=150)
    plt.close(fig)


def controls(output):
    fields = ["M31", "M31-strip", "Sadr"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), layout="constrained")
    for col, (field, name) in enumerate(
        zip(
            fields,
            [
                "M31 · acquired footprint",
                "M31 · 20% overlap",
                "Sadr · acquired footprint",
            ],
        )
    ):
        data = json.loads((output / (field + ".json")).read_text())
        for held, colr, mrk in [(0, "#275b95", "o"), (1, "#a04d25", "s")]:
            arms = [data[f"hold-{held}-{m}"] for m in MODES]
            x = np.arange(3) + (held - 0.5) * 0.09
            for row, values in enumerate(
                [
                    [a["sky_tiles"]["p90_minus_p10"] for a in arms],
                    [a["stellar"]["absolute_p90_pct"] for a in arms],
                ]
            ):
                ax = axes[row, col]
                ax.plot(
                    x,
                    values,
                    marker=mrk,
                    linewidth=1,
                    color=colr,
                    label=f"Panel {held + 1} withheld",
                )
                ax.set_xticks(range(3), ["Missing", "Sky", "Division"])
        for ax in axes[:, col]:
            ax.set_ylim(bottom=0)
        axes[0, col].set_title(name)
        axes[0, col].set_ylabel("Faint-sky error spread (ADU)")
        axes[1, col].set_ylabel("90th pct. absolute flux error (%)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Difference from each field’s matched-flat reference")
    fig.savefig(output / "control-errors.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("working", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    heart(args.working, args.output)
    sadr(args.working, args.output)
    controls(args.output)
