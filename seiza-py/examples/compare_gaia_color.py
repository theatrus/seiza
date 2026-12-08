"""Compare Gaia releases on one solved, linear RGB image using identical apertures."""
import argparse
import json
import math
from collections import defaultdict

import numpy as np
import seiza


def common_stars(first, second):
    """Accept only unambiguous, one-to-one centroid pairs within one pixel."""
    cells = defaultdict(list)
    for j, star in enumerate(second):
        cells[math.floor(star["x"]), math.floor(star["y"])].append(j)
    links = []
    counts = defaultdict(int)
    for star in first:
        x, y = star["x"], star["y"]
        candidates = [
            j for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            for j in cells[math.floor(x)+dx, math.floor(y)+dy]
            if math.hypot(x-second[j]["x"], y-second[j]["y"]) <= 1
        ]
        for j in candidates:
            counts[j] += 1
        links.append(candidates)
    return sorted(
        [(a, second[js[0]]) for a, js in zip(first, links)
         if len(js) == 1 and counts[js[0]] == 1
         and all(0 <= s["bp_rp"] <= 1.8 for s in (a, second[js[0]]))],
        key=lambda pair: (pair[0]["y"], pair[0]["x"]),
    )


def held_out(pairs):
    """Separate catalog/color differences from leverage differences in production fits."""
    if len(pairs) < 10:
        return None
    test = np.arange(len(pairs)) % 5 == 0
    result = {"common": len(pairs), "held_out": int(test.sum())}
    for release, stars in zip(("dr3", "dr4"), zip(*pairs)):
        colors = np.array([s["bp_rp"] for s in stars])
        design = np.column_stack((np.ones(len(stars)), colors))
        flux = np.array([s["flux"] for s in stars])
        observed = -2.5*np.log10(flux[:, [0, 2]]/flux[:, [1]])
        fit, _, rank, _ = np.linalg.lstsq(design[~test], observed[~test], rcond=None)
        if rank != 2:
            return None
        residual = observed[test] - design[test] @ fit
        result[release] = np.median(np.abs(residual), axis=0).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("dr3")
    parser.add_argument("dr4")
    parser.add_argument("--max-g", type=float, default=10.0)
    parser.add_argument("--epoch", type=float)
    parser.add_argument("--aperture", type=float, default=5.0)
    args = parser.parse_args()
    image, _ = seiza.read_image(args.image)
    wcs = seiza.Wcs.from_header(seiza.read_image_header(args.image)["headers"])
    result, measurements = {}, []
    for release in ("dr3", "dr4"):
        _, outcome = seiza.calibrate_color_image(
            image, wcs, catalog=getattr(args, release), epoch=args.epoch,
            aperture_radius=args.aperture, calibrator_max_g=args.max_g, minimum_stars=4,
        )
        if outcome.calibration is None:
            result[release] = {"skipped": outcome.detail}
            continue
        fit = outcome.calibration
        result[release] = {"gains": fit.gains, "measured": fit.stars_measured,
                           "red_used": fit.red_fit["stars"], "blue_used": fit.blue_fit["stars"]}
        measurements.append(fit.measurements)
    if len(measurements) == 2:
        result["matched_fit"] = held_out(common_stars(*measurements))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
