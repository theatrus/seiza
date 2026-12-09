"""Assemble two offset Radian61 pointings and independent halves of the Ha flats."""

import argparse
from pathlib import Path

import numpy as np
from inputs import canvas, save

import seiza


def prepare(archive, work, binary):
    source = archive / "_ByTelescope/Radian61/_Source/2025"
    cal = archive / "_Calibration/Radian61-7nm-2600mm/2025-07-23"
    inputs = [
        sorted((source / name / night / "LIGHT").glob("*_HA_*.fits"))
        for name, night in [("Sadr", "2025-07-25"), ("Sadr-Butterfly", "2025-07-26")]
    ]
    selected = [
        [
            paths[j]
            for j in np.linspace(0, len(paths) - 1, min(8, len(paths)))
            .round()
            .astype(int)
        ]
        for paths in inputs
    ]
    lights = [
        {"path": str(p), "panel": i, "weight": [1.0]}
        for i, paths in enumerate(selected)
        for p in paths
    ]
    flats = sorted((cal / "FLAT").glob("*_HA_*.fits"))
    darks = sorted((cal / "DARK").glob("*_HA_*.fits"))
    assert len(flats) == 15 and len(darks) == 10
    settings = (
        "INSTRUME",
        "TELESCOP",
        "GAIN",
        "OFFSET",
        "XBINNING",
        "YBINNING",
        "NAXIS1",
        "NAXIS2",
        "FILTER",
    )
    headers = [
        seiza.read_image_header(p)["headers"]
        for p in [*(f["path"] for f in lights), *flats, *darks]
    ]
    assert len({tuple(h[k] for k in settings) for h in headers}) == 1
    assert (
        max(float(h["CCD-TEMP"]) for h in headers)
        - min(float(h["CCD-TEMP"]) for h in headers)
        < 2
    )
    folder = work / "masters"
    folder.mkdir(exist_ok=True)
    dark = folder / "ha-short-dark.fits"
    paths = [folder / f"ha-flat-{i}.fits" for i in range(2)]
    save(
        work / "Sadr.json",
        {
            "frames": lights,
            "reference": str(selected[0][len(selected[0]) // 2]),
            "flats": list(map(str, paths)),
            "bias": None,
            "dark": str(dark),
            "pedestal": None,
        },
    )
    canvas(work / "Sadr.json", binary)
    if not dark.exists():
        seiza.build_dark(darks, dark, exposure_seconds=headers[-1]["EXPTIME"])
    for i, path in enumerate(paths):
        if not path.exists():
            seiza.build_flat(
                flats[i::2],
                path,
                dark_flat=dark,
                scratch_directory=folder,
                dark_flat_exposure_seconds=headers[-1]["EXPTIME"],
                exposure_seconds=headers[-1]["EXPTIME"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("working", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.working, args.binary)
