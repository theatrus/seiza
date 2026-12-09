"""Replay identical native lights and geometry under each calibration arm."""

import argparse
import json
import subprocess
from pathlib import Path


def run(binary, root, name, label, modes, donor):
    dest = root / name / label
    dest.mkdir(parents=True, exist_ok=True)
    config = dest / "arm.json"
    arm = {"panels": modes, "donor": donor, "narrow_overlap": name == "M31-strip"}
    if (dest / "complete").is_file():
        if json.loads(config.read_text()) != arm:
            raise ValueError(
                f"Completed replay {dest} used different calibration settings"
            )
        return
    config.write_text(json.dumps(arm))
    print(name, label, flush=True)
    subprocess.run(
        [binary, "stack", root / (name.split("-")[0] + ".json"), config, dest],
        check=True,
    )
    (dest / "complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("working", type=Path)
    parser.add_argument(
        "dataset", choices=["G", "B", "FullG", "FullB", "M31", "M31-strip", "Sadr"]
    )
    args = parser.parse_args()
    if args.dataset.startswith("M31") or args.dataset == "Sadr":
        run(
            args.binary,
            args.working,
            args.dataset,
            "reference",
            ["matched", "matched"],
            0,
        )
        for held in [0, 1]:
            for mode in ["missing", "sky", "divide"]:
                panels = ["matched", "matched"]
                panels[held] = mode
                run(
                    args.binary,
                    args.working,
                    args.dataset,
                    f"hold-{held}-{mode}",
                    panels,
                    1 - held,
                )
    else:
        for mode in ["missing", "sky", "divide"]:
            run(
                args.binary,
                args.working,
                args.dataset,
                mode,
                [mode, "matched", mode, mode],
                1,
            )
