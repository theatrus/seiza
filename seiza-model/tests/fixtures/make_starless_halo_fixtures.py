"""Write the trainer's answers for the halo step of a star-removal run's fit
(`starless_sky.haloed`) on three scenes the crate's tests make again: a
bright star's halo over a sloping sky, the same by a vignetted edge, and a
faint halo there that must be left. The noise is drawn from a hash of each
pixel's index (the sum of twelve uniforms, less six), so Rust draws the same
values without the scenes being committed.

    PYTHONPATH=training python seiza-model/tests/fixtures/make_starless_halo_fixtures.py

`starless/halo/<scene>.f32` holds what the step changed, every `STRIDE`th
pixel each way, row-major little-endian floats; `expected.json` the scenes
and how many halos each took.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from seiza_training import starless_sky as ss

HERE = Path(__file__).parent / "starless" / "halo"
SIZE = 2400
STRIDE = 16
SCENES = {
    "sloping": {"sky": "sloping", "x": 1200.3, "y": 1199.7, "amount": 70.0, "seed": 5},
    "vignetted": {"sky": "vignetted", "x": 250.0, "y": 1200.0, "amount": 70.0, "seed": 6},
    "faint": {"sky": "vignetted", "x": 250.0, "y": 1200.0, "amount": 5.0, "seed": 7},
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
    else:
        sky = 100.0 - 6.0 * np.clip((400.0 - xx) / 400.0, 0.0, 1.0) ** 2
    halo = spec["amount"] / (1.0 + ((xx - spec["x"]) ** 2 + (yy - spec["y"]) ** 2) / 30.0**2)
    return (sky + halo + noise(spec["seed"])).astype(np.float32)


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    field = SimpleNamespace(stamp_size=33)
    expected = {"size": SIZE, "stride": STRIDE, "flux": 1e7, "stamp_size": 33, "scenes": {}}
    for name, spec in SCENES.items():
        image = scene(spec)
        star = SimpleNamespace(x=spec["x"], y=spec["y"], flux=(1e7,), saturated=False)
        out, model, count = ss.haloed(image, np.zeros(image.shape, np.float32), [star], field,
                                      np.ones(image.shape, np.float32))
        change = (out.astype(np.float64) - image)[::STRIDE, ::STRIDE].astype("<f4")
        (HERE / f"{name}.f32").write_bytes(change.tobytes())
        expected["scenes"][name] = {**spec, "haloed": count, "taken": float(model.sum())}
        print(name, count, float(model.sum()))
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")


if __name__ == "__main__":
    main()
