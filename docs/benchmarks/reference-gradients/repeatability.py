"""Compare H-alpha exposures on a common sky grid across a meridian flip.

Use equal exposures taken through the same filter. Prefetch the MDW panels
with seiza download-data survey. This comparison works entirely offline.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import seiza


def medians(image):
    """Nonoverlapping 64 px squares inside the central 90% of each axis."""
    h, w = image.shape
    rows, cols = int(0.9 * h / 64), int(0.9 * w / 64)
    if min(rows, cols) < 2:
        raise ValueError("too few 64 px squares to measure variation")
    top, left = (h - rows * 64) // 2, (w - cols * 64) // 2
    crop = image[top:top + rows * 64, left:left + cols * 64]
    return np.median(crop.reshape(rows, 64, cols, 64), axis=(1, 3)).astype(np.float64)


def aligned_reference(fields, wcs, width, height):
    panels = []
    for field in fields:
        pixels, header = seiza.read_image(field["path"])
        source = seiza.Wcs.from_header(header["headers"])
        panels.append(seiza.reproject(pixels, source, wcs, width, height)[0])
    return seiza.combine_background_references(panels)[0] if len(panels) > 1 else panels[0]


def measure(path, catalog, cache, grid):
    image, meta = seiza.read_image(path)
    h, w = image.shape
    hdr = meta["headers"]
    side = hdr["PIERSIDE"].strip().lower()
    if side not in ("east", "west"):
        raise ValueError(f"expected east or west in PIERSIDE for {path}")
    wcs = seiza.Wcs.from_header(hdr) or seiza.solve_image(path, catalog_dir=catalog, sip_order=3).wcs
    if grid is None:
        grid = (wcs, w, h)
    fields = seiza.survey_references("mdw", wcs, w, h, cache_dir=cache, offline=True)
    ref = aligned_reference(fields, wcs, w, h)

    def bins(data):
        return medians(seiza.reproject(data, wcs, *grid)[0])

    # Fit each exposure on its native detector grid before resampling.
    maps = {"input": bins(image)}
    record = dict(image=path.name, side=side, angle_deg=wcs.rotation_deg,
                  fields=[f["field"] for f in fields])
    for model in ("multiscale", "wavelet"):
        fit = seiza.fit_background(image, model=model, reference=ref, protection=0.0)
        maps[model] = bins(fit.correct(image))
        record[model] = {
            k: v for k, v in fit.diagnostics.items()
            if k in ("reference_scale", "matching", "accepted_samples")
        }
    print(json.dumps(record, allow_nan=False), flush=True)
    return grid, (side, maps)


def compare(exposures):
    # Each fit has an arbitrary zero point. Remove one constant per pair.
    for different in (False, True):
        pairs = [(a, b) for (sa, a), (sb, b) in itertools.combinations(exposures, 2)
                 if (sa != sb) == different]
        if not pairs:
            continue
        summary = dict(pairs=len(pairs), different_sides=different)
        for method in exposures[0][1]:
            rms = []
            for a, b in pairs:
                delta = a[method] - b[method]
                valid = delta[np.isfinite(delta)]
                if valid.size < 2:
                    raise ValueError("insufficient overlapping sky")
                rms.append(valid.std())
            summary[method] = dict(median=np.median(rms), worst=max(rms), best=min(rms))
        print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--catalog", type=Path, help="local catalog for unsolved frames")
    parser.add_argument("--cache", type=Path, required=True, help="populated MDW survey cache")
    args = parser.parse_args()
    if len(args.images) < 2:
        parser.error("supply at least two exposures")
    grid = None
    exposures = []
    for path in args.images:
        grid, exposure = measure(path, args.catalog, args.cache, grid)
        exposures.append(exposure)
    compare(exposures)
