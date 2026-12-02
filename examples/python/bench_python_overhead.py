"""How much of a call's time is spent converting the input table?

Times dict, pandas and Arrow inputs on two fixed simulated workloads: an ``analyze`` of a
confounded average effect (600 rows) and a ``PCMCI`` discovery (200 rows). Each row reports the
median conversion time, the median end-to-end time and their difference. The script asserts
only that the answers are finite; it makes no scientific claim.

``--workload routes`` (or ``all``) also times the compiled routes through the Python API, one
fixed fixture per route family of the Rust ``user_path`` bench: static adjustment, temporal
pulse, mediation, change attribution (fitted model, Bayesian draws, bootstrap replicates),
graph posterior and the graphless association. Each route reports the median ``ant.prepare``
time, the median ``estimate()`` time on the prepared handle and the median ``ant.analyze``
time, so the Python cost of a route reads against the Rust ``route_family`` and ``replicates``
groups.

Absolute timings vary with the machine and its load; compare formats on one machine. pandas
and pyarrow are optional, and a missing one is skipped.

Usage::

    python examples/python/bench_python_overhead.py
    python examples/python/bench_python_overhead.py --smoke
    python examples/python/bench_python_overhead.py --workload routes
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import antecedent
import numpy as np
from antecedent._data import as_columns, try_as_arrow_c_columns
from antecedent.descriptive import Association
from antecedent.outcomes import require_success

# Small fixtures, so conversion cost is visible beside the native work.
_N_ANALYZE = 600
_N_PCMCI = 200
_SEED = 7
_EDGES = [("z", "t"), ("z", "y"), ("t", "y")]


@dataclass(frozen=True)
class TimingRow:
    workload: str
    format: str
    iters: int
    ingest_ms: float
    total_ms: float
    native_est_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _confounded_dict(n: int = _N_ANALYZE, seed: int = _SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(-0.4 + 0.9 * z)))
    t = (rng.random(n) < p).astype(np.float64)
    y = 2.0 * t + z + rng.normal(scale=0.4, size=n)
    return {"t": t, "y": y, "z": z}


def _pcmci_dict(n: int = _N_PCMCI, seed: int = _SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    x = np.sin(t * 0.01) + 0.05 * rng.normal(size=n)
    y = np.zeros(n, dtype=np.float64)
    y[1:] = 0.8 * x[:-1] + 0.01 * np.cos(t[1:] * 0.03)
    return {"x": x, "y": y}


def _formats(base: Mapping[str, np.ndarray]) -> list[tuple[str, Any]]:
    """Build available input formats; pandas / Arrow are optional."""
    out: list[tuple[str, Any]] = [("dict", dict(base))]
    try:
        import pandas as pd

        out.append(("pandas", pd.DataFrame(base)))
    except ImportError:
        pass  # pandas is an optional format for this benchmark; skip it if absent
    try:
        import pyarrow as pa

        out.append(
            (
                "arrow",
                pa.table({k: pa.array(v, type=pa.float64()) for k, v in base.items()}),
            )
        )
    except ImportError:
        pass  # pyarrow is an optional format for this benchmark; skip it if absent
    return out


def _ingest(data: Any) -> tuple[list[str], list[Any]]:
    arrow = try_as_arrow_c_columns(data)
    if arrow is not None:
        return arrow
    return as_columns(data)


def _median_ms(fn: Callable[[], Any], iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(samples))


def _run_analyze(data: Any) -> None:
    result = antecedent.analyze(
        data,
        graph=_EDGES,
        query=antecedent.AverageEffect(treatment="t", outcome="y"),
        inference=antecedent.Frequentist(profile="interactive", bootstrap=0),
        refute=False,
        execution=antecedent.Execution(seed=1),
    )
    if not math.isfinite(result.answer.value):
        raise RuntimeError("analyze returned non-finite ATE")


def _run_pcmci(data: Any) -> None:
    # Discovery copies its input columns, so this row compares conversion cost by format
    # ahead of the native PCMCI call.
    result = antecedent.discovery.PCMCI(max_lag=1, alpha=0.05, fdr=False).run(
        data, execution=antecedent.Execution(seed=1)
    )
    if result.ci_tests < 0:
        raise RuntimeError("pcmci returned invalid ci_tests")


def run_bench(
    *,
    iters: int = 25,
    warmup: int = 3,
    workloads: tuple[str, ...] = ("analyze", "pcmci"),
) -> list[TimingRow]:
    """Time ingest helpers and end-to-end calls; return structured rows."""
    rows: list[TimingRow] = []
    fixtures: dict[str, tuple[Mapping[str, np.ndarray], Callable[[Any], None]]] = {
        "analyze": (_confounded_dict(), _run_analyze),
        "pcmci": (_pcmci_dict(), _run_pcmci),
    }
    for workload in workloads:
        base, call = fixtures[workload]
        for fmt, data in _formats(base):
            # Discovery does not accept a bare Arrow table; a mapping of Arrow arrays still
            # exercises the Arrow-to-column conversion.
            if workload == "pcmci" and fmt == "arrow":
                import pyarrow as pa

                assert isinstance(data, pa.Table)
                data = {
                    name: data.column(i).combine_chunks()
                    for i, name in enumerate(data.column_names)
                }

            ingest_ms = _median_ms(lambda d=data: _ingest(d), iters, warmup)
            total_ms = _median_ms(lambda d=data: call(d), iters, warmup)
            native_est = max(0.0, total_ms - ingest_ms)
            rows.append(
                TimingRow(
                    workload=workload,
                    format=fmt,
                    iters=iters,
                    ingest_ms=round(ingest_ms, 3),
                    total_ms=round(total_ms, 3),
                    native_est_ms=round(native_est, 3),
                )
            )
    return rows


@dataclass(frozen=True)
class RouteRow:
    """One compiled route through the Python API."""

    route: str
    iters: int
    prepare_ms: float
    estimate_ms: float
    total_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RouteCase:
    """Everything ``prepare`` and ``analyze`` need for one route, minus the execution."""

    name: str
    data: Mapping[str, np.ndarray]
    declarations: Mapping[str, Any]


def _mediation_dict(n: int, seed: int = _SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < 0.45).astype(np.float64)
    m = 0.3 + 0.9 * t + 0.3 * rng.normal(size=n)
    y = 1.0 + 0.7 * t + 1.4 * m + 0.3 * rng.normal(size=n)
    return {"t": t, "m": m, "y": y}


def _two_period_dict(n: int, seed: int = _SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    shift = np.where(np.arange(n) < n // 2, 1.0, 6.0)
    return {"x": x, "y": shift + 2.0 * x + 0.5 * rng.normal(size=n)}


def _line_dict(n: int, seed: int = _SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return {"y": 1.0 + 2.0 * x + 0.3 * rng.normal(size=n), "x": x}


def route_cases(*, replicates: int = 8, draws: int = 16, rows: int = _N_ANALYZE) -> list[RouteCase]:
    """One case per route family, mirroring the Rust ``route_family`` and ``replicates`` groups."""
    ant = antecedent
    ate = ant.AverageEffect(treatment="t", outcome="y")
    confounded = _confounded_dict(rows)
    two_period = _two_period_dict(rows)
    change = ant.ChangeAttribution(
        "y",
        baseline_start=0,
        baseline_end=rows // 2,
        comparison_start=rows // 2,
        comparison_end=rows,
    )
    xy = ant.Dag.from_edges(["x", "y"], [("x", "y")])
    names = ["t", "y", "z"]
    posterior = ant.discovery.GraphPosterior.from_graphs(
        names,
        [0.6, 0.4],
        [
            ant.Dag.from_edges(names, [("t", "y")]),
            ant.Dag.from_edges(names, [("z", "t"), ("z", "y"), ("t", "y")]),
        ],
    )
    return [
        RouteCase(
            "static_adjustment",
            confounded,
            dict(graph=_EDGES, query=ate, inference=ant.Frequentist(bootstrap=0), refute=False),
        ),
        RouteCase(
            "ate_bootstrap",
            confounded,
            dict(
                graph=_EDGES,
                query=ate,
                inference=ant.Frequentist(bootstrap=replicates),
                refute=False,
            ),
        ),
        RouteCase(
            "ate_laplace_draws",
            confounded,
            dict(
                graph=_EDGES,
                query=ate,
                inference=ant.Bayesian(backend="laplace", n_draws=draws),
                refute=False,
            ),
        ),
        RouteCase(
            "temporal_pulse",
            _pcmci_dict(rows),
            dict(
                graph=ant.TemporalDag.from_lagged_edges(["x", "y"], [("x", 1, "y", 0)]),
                query=ant.PulseEffect(
                    treatment="x", outcome="y", treatment_lag=1, horizon_steps=1
                ),
                inference=ant.Frequentist(bootstrap=0),
                refute=False,
            ),
        ),
        RouteCase(
            "mediation",
            _mediation_dict(rows),
            dict(
                graph=[("t", "m"), ("t", "y"), ("m", "y")],
                query=ant.MediationEffect("t", "y", mediators=["m"], contrast="mediated"),
                inference=ant.Frequentist(bootstrap=0),
                refute=False,
            ),
        ),
        RouteCase(
            "gcm_attribution",
            two_period,
            dict(graph=xy, query=change, inference=ant.Frequentist(bootstrap=0)),
        ),
        RouteCase(
            "attribution_bootstrap",
            two_period,
            dict(graph=xy, query=change, inference=ant.Frequentist(bootstrap=replicates)),
        ),
        RouteCase(
            "attribution_bayesian_draws",
            two_period,
            dict(
                graph=xy,
                query=change,
                inference=ant.Bayesian(backend="conjugate", n_draws=draws),
            ),
        ),
        RouteCase(
            "graph_posterior",
            confounded,
            dict(
                discovery=posterior,
                query=ate,
                inference=ant.Frequentist(bootstrap=0),
                refute="none",
            ),
        ),
        RouteCase(
            "graphless_association",
            _line_dict(rows),
            dict(query=Association("y", "x"), refute="none"),
        ),
    ]


def run_routes(
    *, iters: int = 5, warmup: int = 1, cases: list[RouteCase] | None = None
) -> list[RouteRow]:
    """Time ``prepare``, ``estimate`` on the prepared handle and ``analyze`` for each route."""
    rows: list[RouteRow] = []
    for case in cases if cases is not None else route_cases():
        declarations = dict(case.declarations)
        data = dict(case.data)

        def execution() -> Any:
            return antecedent.Execution(seed=1)

        def prepare(declarations: dict[str, Any] = declarations, data: Any = data) -> Any:
            return require_success(
                antecedent.prepare(data, execution=execution(), **declarations)
            )

        def analyze(declarations: dict[str, Any] = declarations, data: Any = data) -> Any:
            return require_success(
                antecedent.analyze(data, execution=execution(), **declarations)
            )

        prepared = prepare()

        def estimate(prepared: Any = prepared) -> Any:
            return require_success(prepared.estimate())

        rows.append(
            RouteRow(
                route=case.name,
                iters=iters,
                prepare_ms=round(_median_ms(prepare, iters, warmup), 3),
                estimate_ms=round(_median_ms(estimate, iters, warmup), 3),
                total_ms=round(_median_ms(analyze, iters, warmup), 3),
            )
        )
    return rows


def format_route_table(rows: list[RouteRow]) -> str:
    headers = ("route", "iters", "prepare_ms", "estimate_ms", "total_ms")
    body = [
        (r.route, str(r.iters), f"{r.prepare_ms:.3f}", f"{r.estimate_ms:.3f}", f"{r.total_ms:.3f}")
        for r in rows
    ]
    widths = [max(len(h), *(len(row[i]) for row in body)) for i, h in enumerate(headers)]
    lines = [
        " ".join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        " ".join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in body:
        lines.append(" ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append("")
    lines.append(
        "total_ms is one analyze (prepare plus estimate); compare with the Rust "
        "route_family and replicates groups. Not a merge gate."
    )
    return "\n".join(lines)


def format_table(rows: list[TimingRow]) -> str:
    headers = ("workload", "format", "iters", "ingest_ms", "total_ms", "native_est_ms")
    body = [
        (
            r.workload,
            r.format,
            str(r.iters),
            f"{r.ingest_ms:.3f}",
            f"{r.total_ms:.3f}",
            f"{r.native_est_ms:.3f}",
        )
        for r in rows
    ]
    widths = [max(len(h), *(len(row[i]) for row in body)) for i, h in enumerate(headers)]
    lines = [
        " ".join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        " ".join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in body:
        lines.append(" ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append("")
    lines.append(
        "native_est_ms ≈ total_ms − ingest_ms (ingest also runs inside the call; "
        "treat as a lower bound on non-ingest work)."
    )
    lines.append("Not a merge gate; machine noise is expected.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> list[TimingRow]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="few iterations for CI / earning tests (not for timing claims)",
    )
    parser.add_argument("--iters", type=int, default=None, help="timed iterations per cell")
    parser.add_argument("--warmup", type=int, default=None, help="warmup iterations per cell")
    parser.add_argument(
        "--workload",
        choices=("analyze", "pcmci", "both", "routes", "all"),
        default="both",
        help="which fixed workload(s) to time: the ingest workloads (`both`), the compiled "
        "routes (`routes`) or all of them",
    )
    args = parser.parse_args(argv)
    if args.smoke:
        iters, warmup = 2, 1
    else:
        iters = args.iters if args.iters is not None else 25
        warmup = args.warmup if args.warmup is not None else 3
    if args.iters is not None and args.smoke:
        iters = args.iters
    if args.warmup is not None and args.smoke:
        warmup = args.warmup
    workloads: tuple[str, ...]
    if args.workload in ("both", "all"):
        workloads = ("analyze", "pcmci")
    elif args.workload == "routes":
        workloads = ()
    else:
        workloads = (args.workload,)
    rows = run_bench(iters=iters, warmup=warmup, workloads=workloads) if workloads else []
    if rows:
        print(format_table(rows))
    if args.workload in ("routes", "all"):
        route_iters = 1 if args.smoke else max(1, iters // 5)
        print(format_route_table(run_routes(iters=route_iters, warmup=0 if args.smoke else 1)))
    return rows


if __name__ == "__main__":
    main()
