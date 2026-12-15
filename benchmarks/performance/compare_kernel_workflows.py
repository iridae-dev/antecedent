# SPDX-License-Identifier: MIT OR Apache-2.0
"""Alternate two kernel_workflows executables and compare full fit records."""
import ast
import csv
import hashlib
import statistics
import subprocess
import sys
from collections import defaultdict


def compare(before, after, rounds=4):
    reference = None
    samples = defaultdict(lambda: [[], []])
    for iteration in range(rounds):
        for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            result = subprocess.run(
                [(before, after)[index], "2"], capture_output=True, check=True
            )
            if reference is None:
                reference = result.stdout
                if reference.count(b"LAPLACE_BITS ") != 16:
                    raise ValueError("expected 16 full fit records")
                print(hashlib.sha256(reference).hexdigest(), file=sys.stderr)
            if result.stdout != reference:
                raise ValueError(f"fit output changed in round {iteration}, build {index}")
            for line in result.stderr.decode().splitlines():
                family, fresh, rows, width, raw = line.split(",", 4)
                samples[family, fresh, rows, width][index].extend(ast.literal_eval(raw))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["family", "fresh", "rows", "width", "clock", "before_us",
                     "after_us", "before_samples_us", "after_samples_us"])
    for key, pair in samples.items():
        for clock, name in enumerate(("cpu", "wall")):
            times = [[t[clock] for t in group] for group in pair]
            if any(len(group) != 2 * rounds for group in times):
                raise ValueError(f"missing samples for {key}")
            writer.writerow([*key, name, *map(statistics.median, times),
                             *(" ".join(map(str, group)) for group in times)])


if __name__ == "__main__":
    compare(*sys.argv[1:])
