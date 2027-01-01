"""Run every case of the drizzle evaluation benchmark.

    cargo build --release -p seiza-stacking --example drizzle_evaluation_benchmark
    python docs/benchmarks/drizzle-evaluation/measure.py SCRATCH OUTPUT

SCRATCH receives about 2 GB of frames, and OUTPUT `runs.jsonl` and
`coverage.jsonl`. Each run is a process of its own. Every case runs three
times with the frames already in the file cache; each run is recorded.
"""

import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
PROGRAM = ROOT / "target/release/examples" / (
    "drizzle_evaluation_benchmark" + (".exe" if os.name == "nt" else "")
)
SIX = "1:0.6,1:0.85,1:1.0,2:0.6,2:0.85,2:1.0"
MODES = ("repeated", "whole", "regions")
SETS = {
    "mono": ("3008", "2008", "16", "mono", "plain"),
    "few": ("3008", "2008", "4", "mono", "plain"),
    "warped": ("3008", "2008", "16", "mono", "warped"),
    "rggb": ("3008", "2008", "16", "rggb", "plain"),
}
# The set, the modes, the candidates, the regions' side and the threads.
CASES = [
    ("mono", MODES, SIX, 512, None),
    ("mono", ("repeated", "whole"), "2:0.85", 512, None),
    ("mono", ("repeated", "whole"), "4:0.6,4:0.85,4:1.0", 512, None),
    ("mono", ("regions",), SIX, 256, None),
    ("mono", ("regions",), SIX, 1024, None),
    ("mono", MODES, SIX, 512, 8),
    ("few", MODES, SIX, 512, None),
    ("warped", MODES, SIX, 512, None),
    ("rggb", MODES, SIX, 512, None),
]


def call(*arguments, threads=None):
    environment = dict(os.environ)
    if threads:
        environment["RAYON_NUM_THREADS"] = str(threads)
    done = subprocess.run(
        [PROGRAM, *map(str, arguments)], env=environment, check=True, stdout=subprocess.PIPE, text=True
    )
    return [json.loads(line) for line in done.stdout.splitlines()]


def main(scratch: pathlib.Path, output: pathlib.Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, shape in SETS.items():
        if not (scratch / name / "set.json").is_file():
            call("prepare", scratch / name, *shape)
    with open(output / "runs.jsonl", "w", encoding="utf-8", newline="\n") as file:
        for name, modes, candidates, side, threads in CASES:
            for mode in modes:
                for repeat in range(3):
                    (run,) = call("run", scratch / name, mode, candidates, side, threads=threads)
                    file.write(json.dumps({"set": name, "repeat": repeat, **run}) + "\n")
                    print(name, mode, candidates, side, run["threads"], round(run["seconds"], 2), flush=True)
    with open(output / "coverage.jsonl", "w", encoding="utf-8", newline="\n") as file:
        for case in call("coverage", 3008, 2008):
            file.write(json.dumps(case) + "\n")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
