"""Compare complete outputs on every pair. Times in microseconds."""
import statistics
import subprocess
import sys

before, after, selector, repeats = sys.argv[1:]
samples = {before: {}, after: {}}
reference = None
for i in range(int(repeats)):
    for exe in ([before, after] if i % 2 == 0 else [after, before]):
        run = subprocess.run([exe, selector], check=True, capture_output=True)
        if reference is None:
            reference = run.stdout
        if not reference or reference != run.stdout:
            raise ValueError(f"output mismatch in {exe}")
        for line in run.stderr.decode().splitlines():
            name, us = line.split(",")
            samples[exe].setdefault(name, []).append(int(us))
for name in samples[before]:
    a, b = [statistics.median(samples[exe][name]) for exe in (before, after)]
    print(f"| {name} | {a:g} | {b:g} | {a/b:.2f}× |")
