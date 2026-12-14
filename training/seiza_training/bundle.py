"""Write a trained noise model as a bundle Seiza's runtime opens.

A bundle holds one graph per precision and a card. A graph's height and width
stay free, so one file serves every tile size: the runtime fixes them when it
opens the graph. It is traced on a small sample, since a half-precision trace
at a full tile takes the CPU far longer.

The card is written from the fields below, never by copying `run.json`, which
holds machine paths and the whole training configuration. It names everything
that must match training, because a model given the wrong reading fails badly.

A shipped model takes an image and nothing else, so a card names only noise
inputs made from the image. A model trained on the stack's map can read one in
its place, which `evaluate-noise --noise-map` measures first.

What the runtime does around the network is the card's too: with
`reading.holes`, it keeps the image's holes from the network (`holes`), and a
card without it runs the network on the image as it is.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .holes import HoleGuard
from .noise_model import FLAT_BLOCK, IMAGE_MAP_SCALE, NOISE_CORRELATION, SKY_BLOCK, load_run
from .store import Store

CARD_FORMAT = 1
# What a card may name: the rest need a stack's own records.
IMAGE_ONLY = ("constant", "image")
SAMPLE_SIDE = 64
AXES = {"planes": {2: "height", 3: "width"}, "residual": {2: "height", 3: "width"}}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def export_graph(model: Any, path: Path, dtype: Any) -> None:
    """Write `model` as ONNX with its height and width free."""
    import torch

    sample = torch.zeros(1, 2, SAMPLE_SIDE, SAMPLE_SIDE, dtype=dtype)
    torch.onnx.export(model, (sample,), str(path), input_names=["planes"], output_names=["residual"],
                      opset_version=17, dynamo=False, dynamic_axes=AXES)


# The backends a card may name, as seiza-model's `Backend` spells them: a
# name it does not know would leave a card no backend may run.
BACKENDS = ("neural-engine", "coreml-gpu", "coreml-cpu", "tensorrt", "tensorrt-rtx", "cuda", "webgpu", "cpu")


def card(name: str, record: dict[str, Any], noise_map: str, graphs: list[dict[str, str]],
         parity: list[str], holes: HoleGuard | None = None) -> dict[str, Any]:
    """A bundle's card, from the fields it may hold."""
    unknown = [backend for backend in parity if backend not in BACKENDS]
    if unknown:
        raise ValueError(f"parity names backends the runtime knows, one of {BACKENDS}, not {unknown}")
    config, inference = record["config"], record["inference"]
    reading = {
        "noise_map": noise_map,
        "noise_plane": config.get("noise_plane", "linear"),
        "sky": config.get("sky", "global"),
        "sky_block": SKY_BLOCK,
        "flat_block": FLAT_BLOCK,
        "image_map_scale": IMAGE_MAP_SCALE,
        # The image map is raised by as much as an image's correlation
        # exceeds this, as `image_sigma` does.
        "noise_correlation": NOISE_CORRELATION,
    }
    if holes is not None:
        reading["holes"] = holes.card()
    return {
        "format": CARD_FORMAT,
        "name": name,
        "task": "denoise",
        "graphs": graphs,
        "inputs": [{"tensor": "planes", "planes": ["image", "noise"]}],
        "output": "residual",
        "dimensions": ["height", "width"],
        "reading": reading,
        "tiling": {
            "tile": inference["tile"],
            "margin": inference["margin"],
            "ramp": inference["overlap"] - 2 * inference["margin"],
            "multiple": inference["multiple"],
        },
        "parity": parity,
    }


def write_bundle(store: Store, run: str, directory: Path, *, name: str, noise_map: str | None = None,
                 parity: tuple[str, ...] = (), holes: bool | None = None) -> dict[str, Any]:
    """Write `run` to `directory` as the bundle `name`, its network reading
    `noise_map`, or the map it trained with when that is image-only, and
    the runtime keeping holes from it as the run trained, or as `holes`
    says."""
    import torch

    record, model = load_run(store, run)
    trained = bool(record["config"].get("holes"))
    guard = trained if holes is None else holes
    if guard != trained:
        print(f"bundle {name}: the runtime {'keeps holes from' if guard else 'shows holes to'} a network trained "
              f"{'with' if trained else 'without'} the guard", file=sys.stderr)
    chosen = noise_map or record["config"].get("noise_map", "raw")
    if chosen not in IMAGE_ONLY:
        raise ValueError(f"a shipped model reads one of {IMAGE_ONLY}, and {run} trained with {chosen!r}: "
                         "say which it reads instead")
    directory.mkdir(parents=True, exist_ok=True)
    graphs = []
    for precision, dtype in (("f32", torch.float32), ("f16", torch.float16)):
        path = directory / f"model-{precision}.onnx"
        export_graph(model.to(dtype), path, dtype)
        graphs.append({"precision": precision, "file": path.name, "sha256": sha256_of(path)})
    written = card(name, record, chosen, graphs, list(parity), HoleGuard() if guard else None)
    (directory / "card.json").write_text(json.dumps(written, indent=2) + "\n")
    return written


# The PSF model's bundle.
#
# A sharpening bundle holds two graphs: the stamp encoder, run once for each
# node of the image's PSF field, and the body, run on every tile with the
# nodes' vectors interpolated to its bottleneck's pixels. Its card is a noise
# card's with `task` "sharpen" and a `sharpen` section, which names
# everything the runtime makes from the image for it: the PSF field and how
# it is measured, the point sources, the stamp the encoder reads, and how the
# residual is applied. The `reading` is the image map's, as `image_sigma`
# makes it, and the planes are named as the run's are, with dashes.


def sharpen_card(name: str, record: dict[str, Any], graphs: list[dict[str, str]], encoder: dict[str, Any],
                 parity: list[str], strengths: tuple[float, float] | None = None,
                 scaled: bool = True) -> dict[str, Any]:
    """A sharpening bundle's card, from the fields it may hold: `graphs`
    are the body's, one per precision, and `encoder` the encoder's file,
    hash and vector length. With `scaled`, the runtime also sharpens an
    image whose stars are far wider than `SCALE_TO` binned toward it, as
    the sheets' scaled pass does, and a model with the rest's plane asks
    `SCALED_FULL` at full size unless told."""
    from . import psf_fields
    from .multi_night import STACK_DETECTION
    from .noise_model import IMAGE_MAP_REVISION
    from .sharpen_bank import STAMP, WIDTH_CORE
    from .sharpen_model import (BODY_AXES, BODY_INPUTS, BODY_OUTPUT, ENCODER_INPUT, ENCODER_OUTPUT, PLANES, STAMP_PLANES,
                                WINGS, settings_from)
    from .sharpen_sheets import (FULL_NONSTELLAR, FULL_STRENGTH, SCALE_BLEND, SCALE_REST, SCALE_STARS, SCALE_TO,
                                 SCALED_FULL)

    unknown = [backend for backend in parity if backend not in BACKENDS]
    if unknown:
        raise ValueError(f"parity names backends the runtime knows, one of {BACKENDS}, not {unknown}")
    config, inference = record["config"], record["inference"]
    settings = settings_from(config["settings"])
    planes = tuple(config.get("planes", PLANES))
    if planes != settings.planes:
        raise ValueError(f"the run reads {planes}, and its settings say {settings.planes}")
    if IMAGE_MAP_REVISION != 2:
        raise ValueError(f"the runtime makes the image map of revision 2, not {IMAGE_MAP_REVISION}")
    own = (SCALED_FULL if scaled else FULL_NONSTELLAR) if settings.nonstellar else (FULL_STRENGTH, FULL_STRENGTH)
    stars, rest = strengths or own
    # The scaled pass: the stars' width an image is binned toward, the
    # share of its stars' width (as a Gaussian's σ) under which its change
    # is the binned run's, the rest's ask on the binned image, and the
    # star light, in pixel noise, from which a star keeps the full-size
    # change whole (`SCALE_STARS`).
    binned = ({"scaled": {"stars_px": SCALE_TO, "blend": SCALE_BLEND, "rest": SCALE_REST, "stars": SCALE_STARS}}
              if scaled else {})
    return {
        "format": CARD_FORMAT,
        "name": name,
        "task": "sharpen",
        "graphs": graphs,
        "inputs": [{"tensor": BODY_INPUTS[0], "planes": [plane.replace("_", "-") for plane in planes]}],
        "output": BODY_OUTPUT,
        "dimensions": list(BODY_AXES[BODY_INPUTS[0]].values()),
        "reading": {
            "noise_map": "image",
            "noise_plane": "asinh",
            "sky": "global",
            "sky_block": SKY_BLOCK,
            "flat_block": FLAT_BLOCK,
            "image_map_scale": IMAGE_MAP_SCALE,
            "noise_correlation": NOISE_CORRELATION,
        },
        "tiling": {
            "tile": inference["tile"],
            "margin": inference["margin"],
            "ramp": inference["overlap"] - 2 * inference["margin"],
            "multiple": inference["multiple"],
        },
        "parity": parity,
        "sharpen": {
            "encoder": {
                "file": encoder["file"],
                "sha256": encoder["sha256"],
                "input": ENCODER_INPUT,
                "output": ENCODER_OUTPUT,
                "planes": list(config.get("stamp_planes", STAMP_PLANES)),
                "side": STAMP,
                "wings": config.get("wings", WINGS),
                "features": encoder["features"],
            },
            "vector": {"tensor": BODY_INPUTS[1], "dimensions": list(BODY_AXES[BODY_INPUTS[1]].values())},
            "residual": settings.residual,
            # The narrowest a star is asked to be, in pixels, and the
            # sharpest ask the run's known-kernel windows were drawn at.
            "floor_px": settings.floor_px,
            "sharpest": 1.0 / max(settings.kernel_ratios),
            "strengths": {"stars": stars, "rest": rest},
            "psf": {**psf_fields.MEASURE_OPTIONS, "grid_px": psf_fields.GRID_PX, "width_core": WIDTH_CORE},
            "points": {
                "noise_reduction_radius": STACK_DETECTION["noise_reduction_radius"],
                "structure_removals": list(psf_fields.STRUCTURE_REMOVALS),
                "clip_peaks": psf_fields.CLIP_PEAKS,
                "peak_block": psf_fields.PEAK_BLOCK,
                "core_radius": psf_fields.CORE_RADIUS,
            },
            **binned,
        },
    }


def write_sharpen_bundle(store: Store, run: str, directory: Path, *, name: str, parity: tuple[str, ...] = (),
                         strengths: tuple[float, float] | None = None, scaled: bool = True) -> dict[str, Any]:
    """Write the sharpening `run` to `directory` as the bundle `name`: its
    encoder and its body (`sharpen_model.export_parts`), each held to
    PyTorch, and its card. `strengths` are the shares of their width stars
    and the rest are brought to when a caller names none; `scaled` gives
    the card the scaled pass (`sharpen_card`)."""
    from .sharpen_model import export_parts, load_run as load_sharpen_run

    record, model = load_sharpen_run(store, run)
    written = export_parts(model, directory)
    worst = max([written["encoder"]["max_relative_error"],
                 *(entry["max_relative_error"] for entry in written["body"] if "max_relative_error" in entry)])
    if worst > 1e-3:
        raise ValueError(f"an exported graph of {run} differs from PyTorch by {worst:.3g} of its output")
    graphs = [{"precision": entry["precision"], "file": entry["file"], "sha256": sha256_of(directory / entry["file"])}
              for entry in written["body"]]
    encoder = {"file": written["encoder"]["file"], "sha256": sha256_of(directory / written["encoder"]["file"]),
               "features": written["features"]}
    made = sharpen_card(name, record, graphs, encoder, list(parity), strengths, scaled)
    (directory / "card.json").write_text(json.dumps(made, indent=2) + "\n")
    return {"card": made, "export": written}


# The star-removal model's bundle.
#
# One graph per precision, `planes -> output`, its height and width free: the
# starless image's residual on its baseline, then each layer the run gives.
# The card names the planes as the run reads them (the points plane as
# `star-places`, the marks as `star-marks`), and in its `starless` section
# everything the runtime makes from the image for it: the compression, how
# far the network sees (`reach_px`, which the tiling's margin covers), the
# shares kept unless told, how the stars are listed and fitted (`fit`, the
# constants of `starless_sky.runtime_fit`), and how the reach plane is made.

STARLESS_PLANES = {"input": "image", "fit_starless": "fit-starless", "fit_model": "fit-model", "noise": "noise",
                   "points": "star-places", "marks": "star-marks", "reach": "reach"}
STARLESS_AXES = {"planes": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}}
# Tiles of 512 px every 256 px, as the whole-image examples are run; twice
# both for a network that sees too far to leave a ramp in that overlap.
STARLESS_TILE, STARLESS_OVERLAP = 512, 256


def starless_fit_card() -> dict[str, Any]:
    """How the runtime lists and fits an image's stars, as
    `starless_sky.runtime_fit` does: every constant it reads."""
    from . import psf_fields, starless_sky as sky
    from .multi_night import STACK_DETECTION

    return {
        "field": dict(psf_fields.MEASURE_OPTIONS),
        "points": {
            "noise_reduction_radius": STACK_DETECTION["noise_reduction_radius"],
            "structure_removals": list(psf_fields.STRUCTURE_REMOVALS),
            "clip_peaks": psf_fields.CLIP_PEAKS,
            "peak_block": psf_fields.PEAK_BLOCK,
            "core_radius": psf_fields.CORE_RADIUS,
        },
        "shown_snr": sky.TAKE_OUT_SNR,
        "refine_snr": sky.REFINE_SNR,
        # `seiza.StarFit.fit`'s own, which the clean-sky pass leaves as it is.
        "max_shift_px": 1.0,
        "same_star_px": sky.SAME_STAR_PX,
        "scale_snr": sky.SCALE_SNR,
        "scale_stars": sky.SCALE_STARS,
        "galaxies": {"point_chi2": sky.GALAXY_POINT_CHI2, "middle": sky.GALAXY_MIDDLE, "least_px": sky.GALAXY_LEAST},
        "psf_miss": {"flux": sky.PSF_MISS_FLUX, "isolation_fwhm": sky.PSF_MISS_ISOLATION,
                     "cut_fwhm": sky.PSF_MISS_CUT, "stars": sky.PSF_MISS_STARS},
        "wings": {"trusted": sky.WING_TRUSTED, "blended": sky.WING_BLENDED, "fade": sky.WING_FADE,
                  "beta": list(sky.WING_BETA), "reach_px": float(sky.WING_REACH)},
        "halos": {"flux": sky.HALO_FLUX, "bins": sky.HALO_BINS, "reach_px": float(sky.HALO_REACH),
                  "sky_px": [float(edge) for edge in sky.HALO_SKY], "sectors": sky.GLOW_SECTORS,
                  "clip": sky.HALO_CLIP, "fade": sky.HALO_FADE, "strong": sky.HALO_STRONG,
                  "strong_at_px": sky.HALO_STRONG_AT, "fall": sky.HALO_FALL, "fall_ratio": sky.HALO_FALL_RATIO,
                  "around": sky.HALO_AROUND, "rounds": sky.HALO_ROUNDS, "block_px": sky.HALO_BLOCK,
                  "fine_px": sky.HALO_FINE, "round": sky.HALO_ROUND, "round_miss": sky.HALO_ROUND_MISS,
                  "round_strong": sky.HALO_ROUND_STRONG, "low_sectors": sky.HALO_LOW,
                  "low_slack": sky.HALO_LOW_SLACK, "low_share": sky.HALO_LOW_SHARE},
    }


def network_reach(model: Any, inputs: int, side: int = 384) -> int:
    """How far, in pixels, a starless network's output at a tile's middle
    sees: the farthest input pixel its gradient reaches. It is the network's
    shape that says, so it is read off a copy whose weights are all alike
    and positive: in the trained one, SiLU's slope is exactly 0 in single
    precision where a channel is far below zero, which hides every path
    through it (networks of one shape read 4, 13, 33 and 109 px). Off the
    coarsest level's grid lines, a pixel sees a little farther on one side
    (122 px at most, of five levels). Read again on twice the side where it
    sees to the edge of `side`."""
    import copy

    import torch

    model = copy.deepcopy(model).cpu().eval().double()
    with torch.no_grad():
        for weights in model.parameters():
            weights.fill_(1.0 / weights[0].numel() if weights.dim() > 1 else 0.0)
    planes = torch.ones(1, inputs, side, side, dtype=torch.float64, requires_grad=True)
    middle = side // 2
    model(planes)[0, :, middle, middle].sum().backward()
    touched = planes.grad.abs().sum(dim=(0, 1)) > 0
    rows, columns = torch.nonzero(touched, as_tuple=True)
    reach = int(max((rows - middle).abs().max(), (columns - middle).abs().max()))
    return reach if reach < middle - 16 else network_reach(model, inputs, 2 * side)


def starless_card(name: str, settings: Any, graphs: list[dict[str, str]], parity: list[str], reach_px: int,
                  kept: tuple[float, float] = (0.0, 1.0)) -> dict[str, Any]:
    """A star-removal bundle's card: `graphs` one per precision, the
    network seeing `reach_px` (`network_reach`), and the shares of the halos
    and galaxies `kept` in the starless image unless a caller names them."""
    from . import starless_model as sm
    from .noise_model import IMAGE_MAP_REVISION

    unknown = [backend for backend in parity if backend not in BACKENDS]
    if unknown:
        raise ValueError(f"parity names backends the runtime knows, one of {BACKENDS}, not {unknown}")
    if not settings.level_jitter:
        raise ValueError("the runtime reads a whole image about one level: a run without level_jitter never "
                         "learned to")
    if IMAGE_MAP_REVISION != 2:
        raise ValueError(f"the runtime makes the image map of revision 2, not {IMAGE_MAP_REVISION}")
    multiple = 2 ** (settings.levels - 1)
    margin = -(-reach_px // 8) * 8
    tile, overlap = STARLESS_TILE, STARLESS_OVERLAP
    while overlap - 2 * margin <= 0:
        tile, overlap = 2 * tile, 2 * overlap
    section = {
        "baseline": STARLESS_PLANES[sm.BASELINE[settings.way]],
        "layers": list(settings.channels),
        "asinh": sm.ASINH,
        "reach_px": reach_px,
        "kept": {"halos": kept[0], "galaxies": kept[1]},
        "fit": starless_fit_card(),
    }
    if settings.reach:
        section["reach"] = {"cell_px": sm.REACH_CELL, "core_px": sm.REACH_CORE, "radius_px": sm.REACH_RADIUS,
                            "soft": sm.REACH_SOFT}
    return {
        "format": CARD_FORMAT,
        "name": name,
        "task": "starless",
        "graphs": graphs,
        "inputs": [{"tensor": "planes", "planes": [STARLESS_PLANES[plane] for plane in settings.reads]}],
        "output": "output",
        "dimensions": ["height", "width"],
        "reading": {
            "noise_map": "image",
            "noise_plane": "asinh" if settings.compressed_noise else "linear",
            "sky": "global",
            "sky_block": SKY_BLOCK,
            "flat_block": FLAT_BLOCK,
            "image_map_scale": IMAGE_MAP_SCALE,
            "noise_correlation": NOISE_CORRELATION,
        },
        "tiling": {"tile": tile, "margin": margin, "ramp": overlap - 2 * margin, "multiple": multiple},
        "parity": parity,
        "starless": section,
    }


def write_starless_bundle(store: Store, run: str, directory: Path, *, name: str, parity: tuple[str, ...] = (),
                          kept: tuple[float, float] = (0.0, 1.0), half: bool = True) -> dict[str, Any]:
    """Write the starless `run` to `directory` as the bundle `name`: one
    graph per precision (with `half`, half precision too), the single
    precision one held to PyTorch on ONNX Runtime's CPU provider at a size
    the trace did not see, and its card (`starless_card`)."""
    import copy

    import numpy as np
    import onnxruntime
    import torch

    from . import starless_model as sm

    model, settings = sm.load_run(store, run, torch.device("cpu"))
    model = model.eval().float()
    inputs = len(settings.reads)
    multiple = 2 ** (settings.levels - 1)
    directory.mkdir(parents=True, exist_ok=True)
    graphs, errors = [], {}
    for precision, dtype in (("f32", torch.float32), ("f16", torch.float16))[: 2 if half else 1]:
        path = directory / f"model-{precision}.onnx"
        traced = model if dtype == torch.float32 else copy.deepcopy(model).to(dtype)
        sample = torch.zeros(1, inputs, 4 * multiple, 4 * multiple, dtype=dtype)
        torch.onnx.export(traced, (sample,), str(path), input_names=["planes"], output_names=["output"],
                          opset_version=17, dynamo=False, dynamic_axes=STARLESS_AXES)
        if precision == "f32":
            planes = torch.randn(1, inputs, 6 * multiple, 10 * multiple)
            with torch.no_grad():
                expected = model(planes).numpy()
            session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            got = session.run(None, {"planes": planes.numpy()})[0]
            errors[precision] = float(np.abs(got - expected).max() / (np.abs(expected).max() or 1.0))
            if errors[precision] > 1e-3:
                raise ValueError(f"the exported graph of {run} differs from PyTorch by {errors[precision]:.3g}")
        graphs.append({"precision": precision, "file": path.name, "sha256": sha256_of(path)})
    reach_px = network_reach(model, inputs)
    made = starless_card(name, settings, graphs, list(parity), reach_px, kept)
    (directory / "card.json").write_text(json.dumps(made, indent=2) + "\n")
    return {"card": made, "errors": errors, "reach_px": reach_px}
