"""Write the trainer's answers for a star-removal run's own fit on a small
synthetic star field, so the crate's tests hold its Rust to the Python the
models were trained with (`starless_sky.runtime_fit`, `clean_sky` with
wings, and `starless_model.reach_plane`).

It needs the trainer, under `training`, and the `seiza` binding built from
the same source as the crate under test, which measures the PSF field, finds
the stars and fits them:

    PYTHONPATH=training python seiza-model/tests/fixtures/make_starless_fit_fixtures.py

`starless/fit/image.f32` is the image, row-major little-endian floats, NaN in
a corner nothing covers; `sky.f32` and `model.f32` the fit's starless
estimate and stars' model; `reach.f32` the reach plane made from the model.
`expected.json` holds the catalogue and galaxy given, the clip level, the
field's FWHM, the stars the run lists (with which are refined) and its
counts.
"""

import json
from pathlib import Path

import numpy as np

from seiza_training import starless_model, starless_sky
from seiza_training.noise_model import image_sigma

HERE = Path(__file__).parent / "starless" / "fit"
WIDTH, HEIGHT = 288, 224
CLIP = 6000.0
# The galaxy: its middle, semi-axes (px) and angle (degrees).
GALAXY = (196.0, 58.0, 14.0, 7.0, 30.0)


def moffat(y: np.ndarray, x: np.ndarray, cy: float, cx: float, fwhm: float, beta: float) -> np.ndarray:
    """A Moffat profile of unit light about (cx, cy)."""
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    return (beta - 1.0) / (np.pi * alpha**2) * (1.0 + ((x - cx) ** 2 + (y - cy) ** 2) / alpha**2) ** -beta


def field() -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Stars that widen from left to right, three of them clipped, a galaxy
    with a nucleus and a star before it, faint stars under the noise, on a
    sky with a nebula and a corner nothing covers; and the catalogue, which
    lacks a few of the stars and lists the galaxy's nucleus."""
    rng = np.random.default_rng(29)
    y, x = np.mgrid[:HEIGHT, :WIDTH].astype(np.float64)
    signal = 200.0 + 0.04 * x + 50.0 * np.exp(-((y - 170) ** 2 + (x - 80) ** 2) / (2 * 35.0**2))
    places = rng.uniform((10, 10), (HEIGHT - 10, WIDTH - 10), (110, 2))
    fluxes = 10 ** rng.uniform(3.3, 5.0, len(places))
    faint = rng.uniform((6, 6), (HEIGHT - 6, WIDTH - 6), (40, 2))
    faint_fluxes = 10 ** rng.uniform(1.3, 2.0, len(faint))
    bright = np.array([(40.0, 60.0), (150.0, 230.0), (120.0, 40.0)])
    bright_fluxes = np.array([4e5, 2.5e5, 3e5])
    everything = np.concatenate([places, faint, bright])
    every_flux = np.concatenate([fluxes, faint_fluxes, bright_fluxes])
    for (cy, cx), flux in zip(everything, every_flux):
        signal += flux * moffat(y, x, cy, cx, 2.6 + 0.8 * cx / WIDTH, 3.0)
    gx, gy, a, b, angle = GALAXY
    theta = np.radians(angle)
    u = (x - gx) * np.cos(theta) + (y - gy) * np.sin(theta)
    v = -(x - gx) * np.sin(theta) + (y - gy) * np.cos(theta)
    signal += 900.0 * np.exp(-np.sqrt((u / (0.45 * a)) ** 2 + (v / (0.45 * b)) ** 2))
    signal += 3e4 * moffat(y, x, gy, gx, 4.0, 2.0)
    plane = signal + rng.normal(0.0, 1.0, signal.shape) * np.sqrt(9.0 + 0.02 * (signal - 200.0))
    plane = np.minimum(plane, CLIP).astype(np.float32)
    plane[-12:, :16] = np.nan

    magnitude = lambda flux: float(-2.5 * np.log10(flux) + 25.0 + rng.normal(0.0, 0.05))  # noqa: E731
    catalogue = []
    # The first eight stars are the catalogue's gap, for the detector.
    for index, ((cy, cx), flux) in enumerate(zip(everything, every_flux)):
        if index < 8:
            continue
        catalogue.append((float(cx + rng.normal(0.0, 0.1)), float(cy + rng.normal(0.0, 0.1)), magnitude(flux)))
    catalogue.append((gx + 0.3, gy - 0.2, magnitude(4e4)))
    # Off the image: never listed.
    catalogue.append((-20.0, 50.0, 8.0))
    return plane, catalogue


def written(name: str, plane: np.ndarray) -> None:
    (HERE / name).write_bytes(np.ascontiguousarray(plane, dtype="<f4").tobytes())


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    image, catalogue = field()
    noise = image_sigma(image).astype(np.float32)
    galaxies = np.array([GALAXY], dtype=np.float64)
    made = starless_sky.runtime_fit(image, catalogue, noise=noise, galaxies=galaxies)
    reach = starless_model.reach_plane(np.nan_to_num(made["model"]))
    written("image.f32", image)
    written("sky.f32", made["sky"])
    written("model.f32", made["model"])
    written("reach.f32", reach)
    summary = made["summary"]
    expected = {
        "width": WIDTH,
        "height": HEIGHT,
        "catalogue": [list(star) for star in catalogue],
        "galaxies": [list(galaxy) for galaxy in galaxies],
        "clip": made["clip"],
        "global": made["global"],
        "fwhm_px": summary["fwhm_px"],
        "stars": [list(star) for star in made["taken"]],
        "refine": made["refine"],
        "listed": made["listed"],
        "shown": made["shown"],
        "galaxy_sources": made["galaxy_sources"],
        "detected": made["detected"],
        "psf_miss": summary["psf_miss"],
        "winged": summary["winged"],
        "haloed": summary["haloed"],
        "noise_median": float(np.nanmedian(noise)),
    }
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    print({name: expected[name] for name in ("clip", "global", "fwhm_px", "listed", "shown", "galaxy_sources",
                                             "detected", "psf_miss", "winged", "haloed")},
          "refined", sum(made["refine"]))


if __name__ == "__main__":
    main()
