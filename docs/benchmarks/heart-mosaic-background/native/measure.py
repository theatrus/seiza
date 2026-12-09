"""Compare native sky and local-annulus stellar flux on fixed reference positions."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

import seiza


def image(path):
    return seiza.read_image(path)[0].squeeze()


def star_positions(a):
    # One isolated compact source per 192-pixel sky tile keeps the field sampled.
    h, w = a.shape
    candidates = []
    for y in range(20, h - 192 - 20, 192):
        for x in range(20, w - 192 - 20, 192):
            tile = a[y : y + 192, x : x + 192]
            if np.isfinite(tile).mean() < 0.98:
                continue
            mid = np.nanmedian(tile)
            sigma = max(0.1, 1.4826 * np.nanmedian(abs(tile - mid)))
            peaks = (tile == maximum_filter(tile, 9)) & (tile > mid + 12 * sigma)
            yy, xx = np.where(peaks)
            if len(xx) == 0:
                continue
            points = np.column_stack([xx, yy])
            neighbor = cKDTree(points).query(points, k=2)[0][:, 1]
            for i in np.argsort(tile[yy, xx])[::-1]:
                if neighbor[i] < 18 or tile[yy[i], xx[i]] >= 45000:
                    continue
                px = x + xx[i]
                py = y + yy[i]
                patch = a[py - 5 : py + 6, px - 5 : px + 6] - mid
                signal = np.maximum(0.0, patch - 2 * sigma)
                if not np.isfinite(signal).all() or signal.sum() == 0:
                    continue
                iy, ix = np.indices(signal.shape)
                dx = (signal * ix).sum() / signal.sum() - 5
                dy = (signal * iy).sum() / signal.sum() - 5
                moment = (
                    signal * ((ix - 5 - dx) ** 2 + (iy - 5 - dy) ** 2)
                ).sum() / signal.sum()
                if max(abs(dx), abs(dy)) <= 1.3 and 1.1 < moment < 13:
                    candidates.append((px + dx, py + dy))
                    break
    return np.array(candidates)


def fluxes(a, positions):
    measures = seiza.aperture_photometry(
        a,
        positions,
        aperture_radius=7,
        annulus_inner=10,
        annulus_outer=16,
        saturation=50000,
    )
    return np.array(
        [m.flux if not m.flags and m.flux and m.flux > 0 else np.nan for m in measures]
    )


def robust_plane(x, y, d, train):
    basis = np.column_stack([np.ones(len(x)), x - x.mean(), y - y.mean()])
    design = basis[train]
    target = d[train]
    coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    for _ in range(8):
        e = target - design @ coeff
        sigma = max(0.02, 1.4826 * np.median(abs(e - np.median(e))))
        weight = np.sqrt(np.minimum(1, 1.345 * sigma / np.maximum(abs(e), 1e-8)))
        coeff = np.linalg.lstsq(design * weight[:, None], target * weight, rcond=None)[
            0
        ]
    return basis @ coeff


def cell_errors(panels, refpanels, step=8):
    all_errors = []
    pairs = {}
    for i, j in combinations(range(len(panels)), 2):
        delta = panels[i] - panels[j]
        if refpanels is not None:
            delta -= refpanels[i] - refpanels[j]
        h, w = delta.shape
        rows = []
        for y in range(0, h - step + 1, step):
            for x in range(0, w - step + 1, step):
                cell = delta[y : y + step, x : x + step]
                if np.isfinite(cell).sum() >= 0.75 * step**2:
                    rows.append(
                        [x + (step - 1) / 2, y + (step - 1) / 2, np.nanmedian(cell)]
                    )
        if len(rows) < 25:
            continue
        x, y, d = np.array(rows).T
        # Split 768-native-pixel regions. Undo only relative plane/offset ambiguity.
        fold = ((x // 96 + 2 * (y // 96)) % 5).astype(int)
        residual = np.empty_like(d)
        for part in range(5):
            test = fold == part
            residual[test] = d[test] - robust_plane(x, y, d, ~test)[test]
        pairs[f"{i + 1}-{j + 1}"] = float(np.median(abs(residual)))
        all_errors.extend(abs(residual))
    return {
        "cells": len(all_errors),
        "median": float(np.median(all_errors)),
        "pair_medians": pairs,
    }


def sky_tiles(ref, a):
    error = []
    faint = []
    right = []
    h, w = ref.shape
    for y in range(0, h - 255, 256):
        for x in range(0, w - 255, 256):
            old = ref[y + 3 : y + 256 : 8, x + 3 : x + 256 : 8]
            new = a[y + 3 : y + 256 : 8, x + 3 : x + 256 : 8]
            if np.isfinite(old).mean() < 0.98:
                continue
            low, high = np.nanpercentile(old, [10, 30])
            sel = (old >= low) & (old <= high) & np.isfinite(new)
            if sel.sum() < 150:
                continue
            error.append(np.median(new[sel] - old[sel]))
            faint.append(np.median(new[sel]))
            if (
                (x + 128) >= 2 * w / 3
                and (x + 128) < 0.985 * w
                and 0.34 * h < (y + 128) < 0.65 * h
            ):
                right.append(faint[-1])
    q = np.percentile(error, [10, 50, 90])
    return {
        "tiles": len(error),
        "offset": float(q[1]),
        "p90_minus_p10": float(q[2] - q[0]),
        "faint_spread": float(np.ptp(np.percentile(faint, [10, 90]))),
        "right_faint_spread": float(np.ptp(np.percentile(right, [10, 90]))),
        "right_tiles": len(right),
    }


def stats(values):
    values = values[np.isfinite(values)]
    if not len(values):
        return {"stars": 0}
    return {
        "stars": len(values),
        "median_pct": float(np.median(values)),
        "absolute_p90_pct": float(np.percentile(abs(values), 90)),
    }


def detector_radii(job, positions):
    header = seiza.read_image_header(job["reference"])["headers"]
    cx, cy = (header["NAXIS1"] - 1) / 2, (header["NAXIS2"] - 1) / 2
    radii = [[] for _ in job["flats"]]
    for frame in job["frames"]:
        mapping = frame["mapping"]
        x, y = positions.T
        warp = mapping.get("warp")
        if warp is not None:
            if warp["order"] != 2 or warp.get("distortion"):
                raise ValueError("Unsupported replay geometry")
            u = (x - warp["center_x"]) / warp["scale"]
            v = (y - warp["center_y"]) / warp["scale"]
            terms = np.array([np.ones_like(u), u, v, u * u, u * v, v * v])
            sx, sy = np.asarray(warp["x"]) @ terms, np.asarray(warp["y"]) @ terms
        else:
            t = mapping["transform"]
            dx, dy = (
                (x - t["translation_x"]) / t["scale"],
                (y - t["translation_y"]) / t["scale"],
            )
            co, si = np.cos(t["rotation_radians"]), np.sin(t["rotation_radians"])
            sx, sy = co * dx + si * dy, -si * dx + co * dy
        radii[frame["panel"]].append(np.hypot(sx - cx, sy - cy) / np.hypot(cx, cy))
    return np.array([np.median(r, axis=0) for r in radii])


def run(root, field):
    controls = field.startswith("M31") or field == "Sadr"
    ref_name = "reference" if controls else "missing"
    folder = root / field
    modes = ("missing", "sky", "divide")
    arms = (
        [ref_name] + [f"hold-{held}-{mode}" for held in (0, 1) for mode in modes]
        if controls
        else modes
    )
    paths = sorted(folder / arm for arm in arms)
    for path in paths:
        if not (path / "complete").is_file():
            raise ValueError(f"Finish the native replay before measuring {path}")
    ref = image(folder / ref_name / "stack.fits")
    pos = star_positions(ref)
    original = fluxes(ref, pos)
    panel_paths = sorted((folder / ref_name).glob("panel-*.fits"))
    refpanels = [image(p) for p in panel_paths]
    coverage = np.array(
        [
            np.isfinite(
                p[
                    np.minimum(p.shape[0] - 1, pos[:, 1].astype(int) // 8),
                    np.minimum(p.shape[1] - 1, pos[:, 0].astype(int) // 8),
                ]
            )
            for p in refpanels
        ]
    )
    radii = detector_radii(
        json.loads((root / (field.split("-")[0] + ".json")).read_text()), pos
    )
    data = {}
    flux_table = []
    for path in paths:
        a = image(path / "stack.fits") if path.name != ref_name else ref
        panels = [image(path / p.name) for p in panel_paths]
        f = fluxes(a, pos) if path.name != ref_name else original
        flux_table.append((f / original - 1) * 100)
        data[path.name] = {
            "sky_tiles": sky_tiles(ref, a),
            "matched_sky": cell_errors(panels, refpanels if controls else None),
        }
        data[path.name]["coarse_matched_sky"] = cell_errors(
            panels, refpanels if controls else None, 32
        )
        data[path.name]["mask_changes"] = int(
            sum(
                np.count_nonzero(
                    np.isfinite(a[y : y + 128]) != np.isfinite(ref[y : y + 128])
                )
                for y in range(0, len(a), 128)
            )
        )
        del a
    common = np.isfinite(flux_table).all(axis=0)
    for p, ratio in zip(paths, flux_table, strict=True):
        data[p.name]["stellar"] = stats(ratio[common])
        if controls and p.name != ref_name:
            held = int(p.name.split("-")[1])
            single = coverage[held] & ~coverage[1 - held]
            data[p.name]["single_panel_stellar"] = stats(ratio[common & single])
        elif not controls:
            missing = (coverage.sum(axis=0) == 1) & ~coverage[1]
            data[p.name]["single_panel_stellar"] = stats(ratio[common & missing])
        if controls and p.name != ref_name:
            relevant = common & coverage[held]
            radius = radii[held]
        elif not controls:
            relevant = common & missing
            radius = radii[coverage.argmax(axis=0), np.arange(len(pos))]
        else:
            continue
        data[p.name]["stellar_by_detector_radius"] = {
            "inner": stats(ratio[relevant & (radius < 0.4)]),
            "outer": stats(ratio[relevant & (radius > 0.7)]),
        }
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("working", type=Path)
    parser.add_argument("field")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = run(args.working, args.field)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
