"""Plot the measured detector flats and the full-resolution recovery experiment."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from overlaps import flat_templates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("flats", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    pairs = json.loads((args.results / "overlaps.json").read_text())
    models = json.loads((args.results / "models.json").read_text())
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    for ax, band in zip(axs[0], "GB"):
        manifest = json.loads((args.validation / "mono" / (band + ".json")).read_text())
        *_, grid = flat_templates(manifest, args.flats)
        im = ax.imshow(grid * 100, cmap="RdBu_r", vmin=-4, vmax=4, origin="upper")
        ax.set_title(f"{band} master flat")
        ax.set_axis_off()
    fig.colorbar(im, ax=axs[0, :], shrink=0.76, label="Response relative to center (%)")
    ax = axs[1, 0]
    designs = [
        "planes",
        "radial_shared",
        "rotated_control",
        "detector_map_measured_sky",
    ]
    labels = [
        "Planes",
        "+ radial\nprofile",
        "+ rotated\nflat",
        "+ aligned flat,\nraw sky",
    ]
    for offset, band, color in [(-0.18, "G", "#24714c"), (0.18, "B", "#3465a4")]:
        errors = [pairs[band]["held_out"][d]["median"] for d in designs]
        ax.bar(np.arange(4) + offset, errors, width=0.36, label=band, color=color)
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("Median held-out difference (ADU)")
    ax.set_title("Same-sky overlap errors")
    ax.set_ylim(0, 0.27)
    ax.legend(frameon=False, ncol=2)
    ax = axs[1, 1]
    ax.axhline(100, color="0.55", linewidth=1, linestyle="--")
    for i, (method, color) in enumerate(
        [
            ("polynomial", "#4d5469"),
            ("multiscale", "#38795f"),
            ("radial_basis", "#9b5127"),
        ]
    ):
        rows = [
            r
            for r in models["injection_blue"]
            if r["method"] == method and r["fwhm"] == 3000
        ]
        for shift, row in zip([-0.08, 0, 0.08], rows):
            ax.scatter(
                i + shift, 100 * row["recovered"] / row["injected"], color=color, s=44
            )
    ax.set_xticks(range(3), ["Quadratic", "Multiscale", "Radial basis"])
    ax.set_ylabel("Recovered blue contrast (%)")
    ax.set_title("3,000-pixel diffuse source at three positions")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(bottom=0, top=max(120, ax.get_ylim()[1] * 1.02))
    fig.savefig(args.results / "detector-and-signal.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
