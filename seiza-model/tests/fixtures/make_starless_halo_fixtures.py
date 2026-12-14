"""Write the trainer's answers for the halo step of a star-removal run's fit
(`starless_sky.haloed`) on scenes the crate's tests make again: a bright
star's halo over a sloping sky, the same by a vignetted edge, and a faint
halo there that must be left; a star on a broad nebula with no halo of its
own, and a halo with a nebula on one side of it; a long galaxy about a
source on its nucleus, a round one (taken for a halo where the galaxies are
not known, left where they are), and a halo with a long galaxy across its
outer rings. The noise is drawn from a hash of each pixel's index (the sum
of twelve uniforms, less six), so Rust draws the same values without the
scenes being committed.

    PYTHONPATH=training python seiza-model/tests/fixtures/make_starless_halo_fixtures.py

`starless/halo/<scene>.f32` holds what the step changed, every `STRIDE`th
pixel each way, row-major little-endian floats; `expected.json` the scenes
and how many halos each took. A scene is its sky, a halo of `amount` about
the star at (`x`, `y`), and, where given, a `nebula` (`broad`: Gaussian
about the star, `side`: on its right only, falling exponentially from it), a
`galaxy`'s light (`starless_sky`'s tests' `galaxy_light`) and the catalogue's
`galaxies` known over it (`GALAXY_COLUMNS`), added in that order before the
noise.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from seiza_training import starless_sky as ss

HERE = Path(__file__).parent / "starless" / "halo"
SIZE = 2400
STRIDE = 16
ROUND_GALAXY = {"x": 1200.0, "y": 1200.0, "amount": 200.0, "axes": [1.0, 1.0], "angle": 0.0}
SCENES = {
    "sloping": {"sky": "sloping", "x": 1200.3, "y": 1199.7, "amount": 70.0, "seed": 5},
    "vignetted": {"sky": "vignetted", "x": 250.0, "y": 1200.0, "amount": 70.0, "seed": 6},
    "faint": {"sky": "vignetted", "x": 250.0, "y": 1200.0, "amount": 5.0, "seed": 7},
    # A star on a broad nebula 10 times the noise, with no halo of its own.
    "nebula": {"sky": "flat", "x": 1200.0, "y": 1200.0, "amount": 0.0, "seed": 9,
               "nebula": {"kind": "broad", "amount": 10.0, "scale": 300.0}},
    # A halo with a nebula 3 times the noise on its right, fading over 60 px.
    "one-sided": {"sky": "flat", "x": 1200.0, "y": 1200.0, "amount": 70.0, "seed": 10,
                  "nebula": {"kind": "side", "amount": 3.0, "scale": 60.0}},
    # A galaxy three times as long as wide about a source on its nucleus.
    "lopsided": {"sky": "flat", "x": 1200.0, "y": 1200.0, "amount": 0.0, "seed": 11,
                 "galaxy": {"x": 1200.0, "y": 1200.0, "amount": 200.0, "axes": [3.0, 1.0], "angle": 30.0}},
    # A round galaxy: read as a halo where it is not known...
    "round-galaxy": {"sky": "flat", "x": 1200.0, "y": 1200.0, "amount": 0.0, "seed": 12,
                     "galaxy": ROUND_GALAXY},
    # ...and left where the catalogue knows it.
    "known-galaxy": {"sky": "flat", "x": 1200.0, "y": 1200.0, "amount": 0.0, "seed": 12,
                     "galaxy": ROUND_GALAXY, "galaxies": [[1200.0, 1200.0, 60.0, 40.0, 20.0]]},
    # A halo with a long galaxy 220 px off crossing its outer rings.
    "galaxy-beside": {"sky": "flat", "x": 1200.0, "y": 1200.0, "amount": 70.0, "seed": 8,
                      "galaxy": {"x": 1420.0, "y": 1200.0, "amount": 60.0, "axes": [4.0, 1.0], "angle": 90.0}},
}


def hashed(index: np.ndarray, seed: int) -> np.ndarray:
    """splitmix64 of `index` + `seed` << 40, as uniforms in [0, 1)."""
    z = index.astype(np.uint64) + np.uint64(seed << 40) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


def noise(seed: int) -> np.ndarray:
    """Close to unit normal: twelve uniforms summed in turn, less six."""
    index = np.arange(SIZE * SIZE, dtype=np.uint64) * np.uint64(12)
    total = np.zeros(SIZE * SIZE)
    for k in range(12):
        total = total + hashed(index + np.uint64(k), seed)
    return (total - 6.0).reshape(SIZE, SIZE)


def scene(spec: dict) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    if spec["sky"] == "sloping":
        sky = 100.0 + 0.002 * (xx - 1200.0)
    elif spec["sky"] == "vignetted":
        sky = 100.0 - 6.0 * np.clip((400.0 - xx) / 400.0, 0.0, 1.0) ** 2
    else:
        sky = np.full((SIZE, SIZE), 100.0)
    x, y = spec["x"], spec["y"]
    light = sky + spec["amount"] / (1.0 + ((xx - x) ** 2 + (yy - y) ** 2) / 30.0**2)
    nebula = spec.get("nebula")
    if nebula is not None and nebula["kind"] == "broad":
        light = light + nebula["amount"] * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * nebula["scale"] ** 2))
    elif nebula is not None:
        light = light + np.where(xx > x, nebula["amount"] * np.exp(-np.hypot(xx - x, yy - y) / nebula["scale"]),
                                 0.0)
    galaxy = spec.get("galaxy")
    if galaxy is not None:
        turn = math.radians(galaxy["angle"])
        along = (xx - galaxy["x"]) * math.cos(turn) + (yy - galaxy["y"]) * math.sin(turn)
        across = -(xx - galaxy["x"]) * math.sin(turn) + (yy - galaxy["y"]) * math.cos(turn)
        a, b = galaxy["axes"]
        light = light + galaxy["amount"] * np.exp(-np.hypot(along / a, across / b) / 40.0)
    return (light + noise(spec["seed"])).astype(np.float32)


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    field = SimpleNamespace(stamp_size=33)
    expected = {"size": SIZE, "stride": STRIDE, "flux": 1e7, "stamp_size": 33, "scenes": {}}
    for name, spec in SCENES.items():
        image = scene(spec)
        star = SimpleNamespace(x=spec["x"], y=spec["y"], flux=(1e7,), saturated=False)
        known = spec.get("galaxies")
        free = None if known is None else ss.galaxy_mask(np.array(known, dtype=np.float64), image.shape)
        out, model, count = ss.haloed(image, np.zeros(image.shape, np.float32), [star], field,
                                      np.ones(image.shape, np.float32), free)
        change = (out.astype(np.float64) - image)[::STRIDE, ::STRIDE].astype("<f4")
        (HERE / f"{name}.f32").write_bytes(change.tobytes())
        expected["scenes"][name] = {**spec, "haloed": count, "taken": float(model.sum())}
        print(name, count, float(model.sum()))
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")


if __name__ == "__main__":
    main()
