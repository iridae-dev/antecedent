"""Rebuild paired focused probes and check their complete output on every repetition."""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = {
    "events": 17,
    "graph": 30,
    "predict": 11,
    "latent": 20,
    "ode": 9,
    "history": 8,
    "sampler": 9,
}


def compare(family, before, after):
    with tempfile.TemporaryDirectory() as work:
        binaries = []
        for tag, revision in (("baseline", before), ("candidate", after)):
            exe = Path(work) / tag
            subprocess.run(
                [sys.executable, HERE / "frontier.py", family, revision, exe],
                check=True,
            )
            binaries.append(exe)
        rows = subprocess.check_output(
            [sys.executable, HERE / "pair_resampling.py", *binaries, "", "7"], text=True
        )
        if len(rows.splitlines()) != CASES[family]:
            raise RuntimeError(f"Incomplete timing output for {family}")
        print(f"## {family}\n{rows}", flush=True)


if __name__ == "__main__":
    for case in sys.argv[3:] or CASES:
        compare(case, sys.argv[1], sys.argv[2])
