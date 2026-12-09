"""Compare shipped background models on the linear Heart mosaic and a known signal."""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import seiza

MODELS = ("original", "polynomial", "multiscale", "radial_basis")
LABELS = ("Stack", "Quadratic", "Multiscale", "Radial basis")
BIN = 8


def read_grid(path):
    pixels = seiza.read_image(path)[0].squeeze()
    h, w = (length // BIN for length in pixels.shape)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        return np.nanmean(
            pixels[: h * BIN, : w * BIN].reshape(h, BIN, w, BIN), axis=(1, 3)
        )


def sky_spread(images):
    original = images[0]
    h, w = original.shape
    rows = []
    for y in range(16, h - 64, 64):
        for x in range(16, w - 64, 64):
            tile = np.s_[y : y + 64, x : x + 64]
            sky = original[tile]
            if np.isfinite(sky).mean() < 0.98:
                continue
            low, high = np.nanpercentile(sky, [10, 20])
            faint = (sky >= low) & (sky <= high)
            rows.append(
                [x + 32, y + 32, *(np.median(image[tile][faint]) for image in images)]
            )
    t = np.array(rows)
    right = (
        (t[:, 0] >= 2 * w / 3)
        & (t[:, 0] < 0.985 * w)
        & (t[:, 1] > 0.34 * h)
        & (t[:, 1] < 0.65 * h)
    )
    output = {}
    for name, samples in [("canvas", t), ("right_join", t[right])]:
        spread = np.ptp(np.percentile(samples[:, 2:], [10, 90], axis=0), axis=0)
        output[name] = {"tiles": len(samples), "adu": dict(zip(MODELS, spread))}
    return output


def corrected(image, method):
    model = seiza.fit_background(image, model=method)
    return model.correct(image).squeeze()


def contrast(field, core, annulus):
    return float(np.median(field[core]) - np.median(field[annulus]))


def recover_signal(path):
    # Fit every native pixel. Evaluate the differential on a regular subsample.
    original = seiza.read_image(path)[0].squeeze()
    sampled = np.s_[3::BIN, 3::BIN]
    x = np.arange(original.shape[1])
    y = np.arange(original.shape[0])
    records = []
    for method in MODELS[1:]:
        baseline = corrected(original, method)[sampled].copy()
        for cx, cy in [(3200, 2450), (7700, 5500), (5600, 3900)]:
            for fwhm in [1200, 3000]:
                sigma = fwhm / np.sqrt(8 * np.log(2))
                along_x = np.exp(-0.5 * ((x - cx) / sigma) ** 2).astype(np.float32)
                along_y = np.exp(-0.5 * ((y - cy) / sigma) ** 2).astype(np.float32)
                injected = original.copy()
                for row in range(0, len(y), 128):
                    block = slice(row, row + 128)
                    injected[block] += (3 * along_y[block, None]) * along_x
                diff = corrected(injected, method)[sampled] - baseline
                del injected
                signal = (3 * along_y[3::BIN, None]) * along_x[3::BIN]
                radius = np.hypot(x[3::BIN] - cx, y[3::BIN, None] - cy) / sigma
                # A local center-minus-annulus measurement also cancels changes
                # in the constant reference level between the two fitted images.
                valid = np.isfinite(diff)
                core = valid & (radius < 0.6)
                annulus = valid & (radius >= 1.8) & (radius < 2.4)

                records.append(
                    {
                        "method": method,
                        "center": [cx, cy],
                        "fwhm": fwhm,
                        "injected": contrast(signal, core, annulus),
                        "recovered": contrast(diff, core, annulus),
                    }
                )
                print(method, (cx, cy), fwhm, records[-1]["recovered"], flush=True)
    return records


def draw(images, output):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    # Use one stretch and subtract only a constant per view to match the sky level.
    zeroed = [a - np.nanpercentile(a, 15) for a in images]
    low, high = -0.9, np.nanpercentile(zeroed[0], 97)
    for ax, name, a in zip(axs.flat, LABELS, zeroed):
        ax.imshow(
            np.arcsinh(a / 1.5),
            cmap="gray",
            origin="upper",
            vmin=np.arcsinh(low / 1.5),
            vmax=np.arcsinh(high / 1.5),
            interpolation="nearest",
        )
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(
        "Heart mosaic · blue channel\nMatched sky level and stretch across full-resolution model fits"
    )
    fig.savefig(output / "blue-models.jpg", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "validation",
        type=Path,
        help="Heart validation directory containing right/results and right/gradient",
    )
    parser.add_argument(
        "models",
        type=Path,
        help="Directory containing multiscale and radial-basis native CLI outputs",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    results = {}
    for band in "RGB":
        name = band + ".fits"
        paths = [
            args.validation / "right/results" / name,
            args.validation / "right/gradient" / name,
            args.models / "multiscale" / name,
            args.models / "radial-basis" / name,
        ]
        images = [read_grid(path) for path in paths]
        if any(
            not np.array_equal(np.isfinite(a), np.isfinite(images[0]))
            for a in images[1:]
        ):
            raise ValueError(
                f"{band} coverage differs between models on the measurement grid"
            )
        results[band] = sky_spread(images)
        if band == "B":
            draw(images, args.output)
            results["injection_blue"] = recover_signal(paths[0])
    (args.output / "models.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
