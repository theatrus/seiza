"""Is drizzle worth trying on these frames, and with which settings?

Run it with ``python drizzle_evaluation.py [OUTPUT_DIR]``. It needs numpy and
astropy and no files: it writes a dozen dithered, undersampled frames to work
on, then follows a host's steps.

1. Register the calibrated frames with a live stack, whose dispositions give
   each one's mapping onto the reference grid, and write the registered frames.
2. ``analyze_drizzle_geometry``: where the frames sample that grid, and the
   coverage each setting would have, from the mappings alone.
3. ``estimate_drizzle_evaluation_memory``: what the next step would hold.
4. ``evaluate_drizzle_candidates``: six settings over a region of stars and
   one of blank sky, from one integration.
5. Compare each with the same part of the plain integration.

A host with frames registered elsewhere starts at step 2. Its mappings must be
Seiza's: source to reference, pixels counted from 0 with centres on whole
numbers, and the normalization its registered frames carry. Registered pixels
without data must be NaN.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import seiza
from astropy.io import fits

WIDTH, HEIGHT = 1152, 640
FWHM = 1.7  # reference pixels: fewer than two, so undersampled
CANDIDATES = [(scale, drop) for scale in (1, 2) for drop in (0.6, 0.85, 1.0)]
REGIONS = {"stars": (32, 32, 512, 512), "sky": (600, 64, 512, 512)}


def make_sources(directory: Path) -> list[Path]:
    """Calibrated, undebayered, unregistered frames: a host has its own."""
    rng = np.random.default_rng(1)
    grid = np.stack(np.meshgrid(np.arange(12), np.arange(12)), -1).reshape(-1, 2)
    stars = 50 + 40 * grid + rng.uniform(0, 8, grid.shape)
    flux = rng.uniform(8e3, 4e4, len(stars))
    falloff = 4 * np.log(2) / FWHM**2
    parts = (np.arange(5) + 0.5) / 5 - 0.5
    paths = []
    for index in range(12):
        dither = rng.uniform(-12, 12, 2) if index else np.zeros(2)
        image = rng.normal(1000, 12, (HEIGHT, WIDTH))
        for (x, y), light in zip(stars - dither, flux):
            left, top = int(x) - 8, int(y) - 8
            # Each pixel holds the star's light averaged over its square.
            across, down = (
                np.exp(-falloff * (np.arange(17)[:, None] + low + parts - at) ** 2).mean(1)
                for low, at in ((left, x), (top, y))
            )
            image[top:top + 17, left:left + 17] += light * falloff / np.pi * np.outer(down, across)
        paths.append(directory / f"source-{index:02d}.fits")
        fits.writeto(paths[-1], image.astype(np.float32))
    return paths


def register(sources: list[Path], directory: Path) -> tuple[list[Path], list[Path], list[dict]]:
    """The sources kept, each on the first one's grid, and their mappings."""
    # Without normalization a frame's mapping holds no gain or offset, so
    # `resample`, which applies neither, gives the frame the mapping describes.
    stacker = seiza.LiveStacker(sources[0], options=seiza.StackOptions(normalization="none"))
    kept, images, mappings = [sources[0]], [sources[0]], []
    for source in sources[1:]:
        frame = stacker.push_fits(source)
        if not frame:
            print(f"   {source.name} left out: {frame.reason}")
            continue
        path = directory / f"registered-{source.name}"
        fits.writeto(path, frame.resample(fits.getdata(source).astype(np.float32)))
        kept.append(source)
        images.append(path)
        mappings.append(frame.mapping)
    # The reference is its own registered frame, moved by nothing.
    unmoved = {"scale": 1.0, "rotation_radians": 0.0, "translation_x": 0.0, "translation_y": 0.0}
    reference = {**mappings[0], "transform": unmoved}
    reference.pop("warp", None)
    mappings.insert(0, reference)
    return kept, images, mappings


def star_widths(image, scale, stars):
    """Each star's FWHM in reference pixels from a Gaussian's second moment
    under a Gaussian window, so that every scale is measured alike."""
    window = 1.5
    row, column = ((np.arange(side) + 0.5) / scale - 0.5 for side in image.shape)
    widths = []
    for x, y in stars:
        for _ in range(12):
            part = np.ix_(np.abs(row - y) < 6, np.abs(column - x) < 6)
            dx, dy = column[part[1].ravel()] - x, row[part[0].ravel()] - y
            distance = dx**2 + dy[:, None] ** 2
            light = image[part] - np.median(image[part][distance > 16])
            weight = light * np.exp(-distance / (2 * window**2))
            x, y = x + (weight * dx).sum() / weight.sum(), y + (weight.T * dy).sum() / weight.sum()
        variance = (weight * distance).sum() / weight.sum() / 2
        # The window narrows what it measures; undo it.
        widths.append(2.3548 * np.sqrt(1 / (1 / variance - 1 / window**2)))
    return np.array(widths)


def main(directory: Path) -> None:
    sources, images, mappings = register(make_sources(directory), directory)
    frames = [
        {"mapping": mapping, "width": WIDTH, "height": HEIGHT, "layout": None}
        for mapping in mappings
    ]
    regions = list(REGIONS.values())

    geometry = seiza.analyze_drizzle_geometry(frames, CANDIDATES, regions=regions)
    print("Predicted from the mappings alone:")
    for name, region in zip(REGIONS, geometry["regions"]):
        phases = region["phases"][0]
        print(
            f"  {name}: {region['reaching_frames']} frames reach it, at no fewer than "
            f"{phases['distinct_phases_minimum']} sub-pixel positions"
        )
        for (scale, drop), coverage in zip(CANDIDATES, region["coverage"]):
            channel = coverage["channels"][0]
            print(
                f"    {scale}x, drop {drop}: {100 * channel['interior_hole_fraction']:.4f}% "
                f"holes, weight median {channel['weight_median']:.2f}, "
                f"lower decile {channel['weight_lower_decile']:.2f}"
            )

    memory = seiza.estimate_drizzle_evaluation_memory(frames, CANDIDATES, regions=regions)
    print(f"An evaluation would hold {memory['peak_bytes'] / 2**20:.0f} MiB at most.")
    try:
        evaluation = seiza.evaluate_drizzle_candidates(
            images, sources, frames, CANDIDATES,
            regions=regions, memory_budget_bytes=2 * 2**30,
        )
    except seiza.DrizzleMemoryBudgetError as error:
        _, needed, budget = error.args
        sys.exit(f"needs {needed} bytes of the {budget} allowed: name smaller regions")
    report = evaluation.report
    print(
        f"{len(CANDIDATES)} settings over {len(regions)} regions read "
        f"{report['registered_loads']} registered frames and {report['source_loads']} sources once."
    )

    plain = evaluation.baseline.crop(*REGIONS["stars"])
    stars = [(star.x, star.y) for star in seiza.detect(plain.image)]
    plain_widths = star_widths(plain.image, 1, stars)
    sky = evaluation.baseline.crop(*REGIONS["sky"]).image
    print(f"Against the plain integration, over {len(stars)} stars:")
    print(f"  integration: FWHM {np.median(plain_widths):.3f} px")
    for index, (scale, drop) in enumerate(CANDIDATES):
        widths = star_widths(evaluation.result(index, 0).image, scale, stars)
        # A change in measured width, which is not in itself resolution.
        change = 100 * (plain_widths - widths) / plain_widths
        # Noise in squares of 8 reference pixels, the same sky in both.
        noise = seiza.noise_at_scale(evaluation.result(index, 1).image, 8 * scale)
        plain_noise = seiza.noise_at_scale(sky, 8)
        compared = f"{noise[0]:.3f} against {plain_noise[0]:.3f}" if noise and plain_noise else "unavailable"
        print(
            f"  {scale}x, drop {drop}: FWHM {np.median(widths):.3f} px, narrower by "
            f"{np.median(change):.1f}%; sky noise in 8 px squares {compared}"
        )

    evaluation.result(4, 0).write_fits(directory / "stars-2x-0.85.fits")
    plain.write_fits(directory / "stars-integration.fits")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as scratch:
            main(Path(scratch))
