#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["gaiaxpy==3.0.0", "numpy"]
# ///

"""Export the GaiaXPy DR4 calibration on the Seiza wavelength grid."""

import importlib
import json
from pathlib import Path
import subprocess

import gaiaxpy
import numpy as np
from gaiaxpy.core.config_dispatcher import CalibratorDispatcher
from gaiaxpy.core.dispersion_function import wl_range
from gaiaxpy.input_reader.input_correction import prepare_corrections


def main():
    if gaiaxpy.__version__ != "3.0.0":
        raise RuntimeError("use the same GaiaXPy version as the offline XP publisher")
    wave = np.arange(330, 1051, 10)
    module = importlib.import_module("gaiaxpy.calibrator.calibrator")
    files = CalibratorDispatcher().build(sampling=wave, release="dr4", basis_type="basic")
    bases, weights, _ = module.__generate_xp_matrices_and_merge(wave, files, "dr4")
    correction = prepare_corrections()
    model = []
    for band in ("bp", "rp"):
        corr = correction[band]
        limits = wl_range(band, "dr4")
        model.append(dict(
            design=bases[band].get_design_matrix().T.tolist(),
            weights=weights[band].tolist(),
            low=limits.low,
            high=limits.high,
            corrections=[
                [lo, hi, row.tolist()]
                for lo, hi, row in zip(corr["mag_min"], corr["mag_max"], corr["corr"], strict=True)
            ],
        ))
    output = Path(__file__).resolve().parents[1] / "seiza/src/catalog/gaia_dr4/live/dr4-basic.json.zst"
    subprocess.run(
        ["zstd", "-q", "-f", "-19", "-o", output],
        input=json.dumps(model, separators=(",", ":"), allow_nan=False).encode(),
        check=True,
    )


if __name__ == "__main__":
    main()
