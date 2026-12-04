"""Write the tiny star-removal bundle that `tests/starless.rs` runs through ONNX
Runtime. Its graph is a 1 x 1 convolution from the six planes a fit-first run
reads to the four it gives, so what it gives at a pixel can be worked out by
hand from what it read there. It needs only `onnx`:

    python seiza-model/tests/fixtures/make_starless_fixtures.py
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).parent / "starless" / "tiny"
FREE = ["height", "width"]
PLANES = ["image", "fit-starless", "fit-model", "noise", "star-places", "star-marks"]
LAYERS = ["halos", "spikes", "galaxies"]
# One row per plane out, one weight per plane read: the starless image's
# residual on the fit's estimate is the image less that estimate (so the
# starless image is the image), the halos a tenth of the fit's model, the
# spikes a twentieth of the stars' places, and the galaxies minus a fifth of
# where stars are marked. `tests/starless.rs` holds the runtime to these.
WEIGHTS = [
    [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.05, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, -0.2],
]
# How the run lists and fits the stars: the trainer's constants, as the
# bundle writer's `starless_card` records them.
FIT = {
    "field": {"components": 3, "minimum_stars": 30, "maximum_stars": 400, "minimum_snr": 30.0,
              "detection_sigma": 5.0, "isolation_magnitudes": 5.0},
    "points": {"noise_reduction_radius": 0, "structure_removals": ["filtered", "atrous"], "clip_peaks": 300,
               "peak_block": 16, "core_radius": 24.0},
    "shown_snr": 3.0, "refine_snr": 5.0, "max_shift_px": 1.0, "same_star_px": 3.0, "scale_snr": 20.0,
    "scale_stars": 20,
    "galaxies": {"point_chi2": 2.0, "middle": 0.15, "least_px": 2.0},
    "psf_miss": {"flux": 2000.0, "isolation_fwhm": 4.0, "cut_fwhm": 3.0, "stars": 10},
    "wings": {"trusted": 0.6, "blended": 0.9, "fade": 0.05, "beta": [1.5, 4.0], "reach_px": 512.0},
    "halos": {"flux": 20000.0, "bins": 24, "reach_px": 768.0, "sky_px": [768.0, 896.0, 1024.0], "sectors": 8,
              "clip": 4.0, "fade": 0.25, "strong": 3.0, "strong_at_px": 48.0, "fall": 0.75, "fall_ratio": 1.6,
              "around": 2.0, "rounds": 3, "block_px": 4, "fine_px": 64.0, "round": 0.5, "round_miss": 1,
              "round_strong": 10.0, "low_sectors": 4, "low_slack": 0.15, "low_share": 0.01},
}


def main() -> None:
    shutil.rmtree(HERE, ignore_errors=True)
    HERE.mkdir(parents=True)
    kernel = np.array(WEIGHTS, dtype=np.float32)[:, :, None, None]
    weights = numpy_helper.from_array(kernel, name="weights")
    node = helper.make_node("Conv", ["planes", "weights"], ["output"])
    graph = helper.make_graph(
        [node], "starless-tiny",
        [helper.make_tensor_value_info("planes", TensorProto.FLOAT, [1, len(PLANES), *FREE])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1 + len(LAYERS), *FREE])],
        [weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    data = model.SerializeToString()
    (HERE / "model-f32.onnx").write_bytes(data)
    card = {
        "format": 1,
        "name": "starless-tiny",
        "task": "starless",
        "graphs": [{"precision": "f32", "file": "model-f32.onnx", "sha256": hashlib.sha256(data).hexdigest()}],
        "inputs": [{"tensor": "planes", "planes": PLANES}],
        "output": "output",
        "dimensions": FREE,
        "reading": {"noise_map": "image", "noise_plane": "asinh", "sky": "global", "sky_block": 32,
                    "flat_block": 256, "image_map_scale": 1.13, "noise_correlation": 1.24},
        "tiling": {"tile": 64, "margin": 8, "ramp": 20, "multiple": 16},
        "parity": ["cpu"],
        "starless": {"baseline": "fit-starless", "layers": LAYERS, "asinh": 5.0, "reach_px": 1,
                     "kept": {"halos": 0.0, "galaxies": 1.0}, "fit": FIT},
    }
    (HERE / "card.json").write_text(json.dumps(card, indent=2) + "\n")


if __name__ == "__main__":
    main()
