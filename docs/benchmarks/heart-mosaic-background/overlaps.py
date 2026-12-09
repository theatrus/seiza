"""Measure detector illumination using differences at matched sky positions."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

import seiza

PANELS = range(4)
UNCALIBRATED = [0, 2, 3]


def flat_templates(manifest, directory):
    signatures = [
        s["masters_signature"] for s in manifest["calibration"]["session_details"]
    ]
    names = {
        part.removeprefix("flat=")
        for signature in signatures
        for part in signature.split(";")
        if part.startswith("flat=flat-")
    }
    if len(names) != 1:
        raise ValueError(f"Expected one master flat, found {names}")
    image = seiza.read_image(directory / names.pop())[0].squeeze()
    height, width = image.shape
    cx, cy = (width - 1) / 2, (height - 1) / 2
    y, x = np.mgrid[0:height:8, 0:width:8]
    radius = np.hypot(x - cx, y - cy) / np.hypot(cx, cy)
    values = image[::8, ::8]
    center = np.median(values[radius < 0.1])
    edges = np.linspace(0, 1, 65)
    bins = np.digitize(radius, edges[1:-1])
    curve = np.array([np.median(values[bins == i]) for i in range(64)]) / center - 1
    # Suppress pixel noise and compact defects. The template grid has centers at
    # native pixel 15.5 + 32*k. The last partial cell is extended at the edge.
    h, w = height // 32, width // 32
    grid = (
        np.median(image[: h * 32, : w * 32].reshape(h, 32, w, 32), axis=(1, 3)) / center
        - 1
    )
    return cx, cy, (edges[1:] + edges[:-1]) / 2, curve, grid


def detector_positions(warp, x, y):
    if warp["order"] != 2 or warp.get("distortion"):
        raise ValueError("The Heart replay uses second-order sky-to-detector warps")
    u = (x - warp["center_x"]) / warp["scale"]
    v = (y - warp["center_y"]) / warp["scale"]
    terms = np.array([np.ones_like(u), u, v, u * u, u * v, v * v])
    return np.asarray(warp["x"]) @ terms, np.asarray(warp["y"]) @ terms


def observed_profiles(manifest, flat, x, y, incidence):
    cx, cy, radius_knots, curve, grid = flat
    radial = np.zeros((len(x), len(UNCALIBRATED)))
    full = np.zeros_like(radial)
    rotated = np.zeros_like(radial)
    for col, panel in enumerate(UNCALIBRATED):
        active = incidence[:, panel] != 0
        total = np.zeros(active.sum())
        radial_sum = np.zeros_like(total)
        full_sum = np.zeros_like(total)
        rotated_sum = np.zeros_like(total)
        for frame in manifest["frames"]:
            if frame["panel"] != panel + 1:
                continue
            mapping = frame["mapping"]
            dx, dy = detector_positions(mapping["warp"], x[active], y[active])
            inside = (dx >= 0) & (dy >= 0) & (dx <= 2 * cx) & (dy <= 2 * cy)
            weight = frame["weight"][0] * inside
            gain = mapping["normalization"]["gains"]
            if len(gain) != 1:
                raise ValueError("This replay uses one normalization gain per exposure")
            total += weight
            radius = np.hypot(dx - cx, dy - cy) / np.hypot(cx, cy)
            radial_sum += weight * gain[0] * np.interp(radius, radius_knots, curve)
            values = map_coordinates(
                grid, [(dy - 15.5) / 32, (dx - 15.5) / 32], order=1, mode="nearest"
            )
            full_sum += weight * gain[0] * values
            reversed_values = map_coordinates(
                grid,
                [(2 * cy - dy - 15.5) / 32, (2 * cx - dx - 15.5) / 32],
                order=1,
                mode="nearest",
            )
            rotated_sum += weight * gain[0] * reversed_values
        if np.any(total == 0):
            raise ValueError("No detector coverage for a paired overlap measurement")
        radial[active, col] = incidence[active, panel] * radial_sum / total
        full[active, col] = incidence[active, panel] * full_sum / total
        rotated[active, col] = incidence[active, panel] * rotated_sum / total
    return radial, full, rotated


def overlap_cells(reference):
    means, depth = reference["means"], reference["depth"]
    observations = []
    for p, q in combinations(PANELS, 2):
        mask = (depth[p] > 0.85) & (depth[q] > 0.85)
        ys, xs = np.where(mask)
        if not len(ys):
            continue
        for y in range(ys.min() // 8 * 8, ys.max() + 1, 8):
            for x in range(xs.min() // 8 * 8, xs.max() + 1, 8):
                tile = np.s_[y : y + 8, x : x + 8]
                valid = mask[tile]
                if valid.sum() < 48:
                    continue
                dy, dx = np.where(valid)
                delta = means[p][tile][valid] - means[q][tile][valid]
                observations.append(
                    (
                        p,
                        q,
                        (x + np.median(dx)) * 8 + 3.5,
                        (y + np.median(dy)) * 8 + 3.5,
                        np.median(delta),
                    )
                )
    return np.asarray(observations).T


def robust_fit(design, target):
    beta = np.linalg.lstsq(design, target, rcond=1e-10)[0]
    for _ in range(12):
        residual = design @ beta - target
        scale = max(0.02, 1.4826 * np.median(abs(residual - np.median(residual))))
        weights = np.sqrt(
            np.minimum(1, 1.345 * scale / np.maximum(abs(residual), 1e-12))
        )
        updated = np.linalg.lstsq(
            design * weights[:, None], target * weights, rcond=1e-10
        )[0]
        if np.max(abs(updated - beta)) < 1e-6:
            return updated
        beta = updated
    return beta


def validate(design, delta, fold, p, q):
    error = np.empty(len(delta))
    amplitudes = []
    for index in range(5):
        test = fold == index
        beta = robust_fit(design[~test], delta[~test])
        error[test] = abs(delta[test] - design[test] @ beta)
        amplitudes.append(beta[9:].tolist())
    return {
        "median": float(np.median(error)),
        "p90": float(np.percentile(error, 90)),
        "fold_amplitudes": amplitudes,
        "fit": robust_fit(design, delta)[9:].tolist(),
        "pairs": {
            f"{i + 1}-{j + 1}": float(np.median(error[(p == i) & (q == j)]))
            for i, j in combinations(PANELS, 2)
            if np.any((p == i) & (q == j))
        },
    }


def raw_amplitudes(manifest):
    sessions = manifest["calibration"]["session_details"]
    (pedestal,) = {
        entry["estimated_pedestal_adu"]
        for entry in sessions
        if entry["estimated_pedestal_adu"] is not None
    }
    samples = []
    for panel in UNCALIBRATED:
        paths = sorted(f["path"] for f in manifest["frames"] if f["panel"] == panel + 1)
        sky = []
        for index in np.linspace(0, len(paths) - 1, 5).astype(int):
            image = seiza.read_image(paths[index])[0].squeeze()
            sky.append(float(np.median(image[::32, ::32])) - pedestal)
        samples.append(sky)
    return pedestal, samples


def estimate(band, mono, flats):
    manifest = json.loads((mono / (band + ".json")).read_text())
    with np.load(mono / band / "reference.npz") as reference:
        p, q, x, y, delta = overlap_cells(reference)
    incidence = (p[:, None] == np.arange(4)).astype(float) - (
        q[:, None] == np.arange(4)
    )
    free = incidence[:, 1:]
    planes = np.hstack(
        [
            free,
            free * (x[:, None] - x.mean()) / 5000,
            free * (y[:, None] - y.mean()) / 5000,
        ]
    )
    designs = {"planes": planes}
    result = {"overlap_cells": len(x)}
    offsets = {}
    if band in "GB":
        flat = flat_templates(manifest, flats)
        result["flat_fraction_at_90pct_radius"] = float(
            np.interp(0.9, flat[2], flat[3])
        )
        radial, full, rotated = observed_profiles(manifest, flat, x, y, incidence)
        pedestal, sky = raw_amplitudes(manifest)
        result["pedestal_adu"] = pedestal
        result["raw_sky_adu_panels_1_3_4"] = sky
        offsets["detector_map_measured_sky"] = full @ np.median(sky, axis=1)
        designs["detector_map_measured_sky"] = planes
        designs["rotated_control"] = np.column_stack([planes, rotated.sum(axis=1)])
        for name, profiles in [("radial", radial), ("detector_map", full)]:
            designs[name + "_shared"] = np.column_stack([planes, profiles.sum(axis=1)])
            designs[name + "_by_panel"] = np.column_stack([planes, profiles])
    fold = (np.floor(x / 768).astype(int) + 2 * np.floor(y / 768).astype(int)) % 5
    result["held_out"] = {
        name: validate(design, delta - offsets.get(name, 0), fold, p, q)
        for name, design in designs.items()
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mono",
        type=Path,
        help="Heart replay manifests and registered reference.npz panel summaries",
    )
    parser.add_argument(
        "flats", type=Path, help="Master directory identified by the replay manifests"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = {band: estimate(band, args.mono, args.flats) for band in "RGB"}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
