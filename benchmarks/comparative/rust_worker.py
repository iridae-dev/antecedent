"""Supply the same fixtures to the Rust process and adapt results for shared checks."""

import json
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np


def adapt(case, value):
    if case in {"pc", "ges", "fci"}:
        return SimpleNamespace(graph_edges=[SimpleNamespace(**edge) for edge in value])
    if case in {"pcmci", "lingam"}:
        return SimpleNamespace(links=[SimpleNamespace(**edge) for edge in value])
    if case == "intervention":
        return SimpleNamespace(draws=np.asarray(value))
    if case == "counterfactual":
        return dict(zip("abc", value, strict=True))
    if case == "forecast":
        return SimpleNamespace(draws=np.asarray(value).reshape(-1, 3))
    if case == "posterior":
        return SimpleNamespace(**value, predictive=SimpleNamespace(pmf=value["pmf"]))
    if case in {"mediation", "survival"}:
        return SimpleNamespace(**value)
    return value


@contextmanager
def worker(path, case, n, seed, columns, extra=b""):
    """Read the elapsed time from inside the direct Rust call, never across IPC."""
    command = [
        str(path.resolve()),
        case,
        str(n),
        str(seed),
        str(len(extra)),
        str(len(columns)),
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        process.stdin.write(extra)
        for column in columns:
            data = np.asarray(column, dtype="<f8")
            if data.shape != (n,):
                raise ValueError(f"{case}: invalid Rust fixture shape {data.shape}")
            process.stdin.write(data.tobytes())
        process.stdin.write(b"H")  # Request the protocol handshake.
        process.stdin.flush()
        # The setup handshake confirms this is a retained-study worker.
        line = process.stdout.readline().decode().strip().split()
        if len(line) != 3 or line[0] != "five-v1":
            raise RuntimeError("Rebuild the prepared comparative example")
        _, kind, ns = line
        cached = None

        def call(prepared=False):
            nonlocal cached
            process.stdin.write(b"P" if prepared else b"R")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"{case}: Rust worker exited with status {process.wait()}"
                )
            ns, _, payload = line.rstrip().partition(b" ")
            if payload:
                cached = adapt(case, json.loads(payload))
            if cached is None or int(ns) <= 0:
                raise ValueError("Invalid Rust worker response")
            return int(ns), cached

        call.setup_ms = int(ns) / 1e6
        call.path_kind = kind
        yield call
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"{case}: Rust worker failed")
