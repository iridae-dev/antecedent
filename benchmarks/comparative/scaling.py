"""Paired Python scaling probes. Run in the pinned comparative environment."""

import json
import sys
from contextlib import redirect_stdout
from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution, discovery, nowcast
from cases import ALPHA, SEED

EXEC = Execution(threads=1, seed=SEED)


def timed(label, ours, reference, validate, rounds):
    # Gate timings on full output agreement, including every repeat.
    baseline = ours()
    expected = reference() if reference else None
    status = validate(baseline, expected)
    out = {"case": label, "check": status}
    if status != "matched":
        return out
    times = {"antecedent": []}
    calls = {"antecedent": ours}
    if reference:
        times["external"] = []
        calls["external"] = reference
    for i in range(rounds):
        values = {}
        for name in list(calls)[:: -1 if i % 2 else 1]:
            start = perf_counter_ns()
            values[name] = calls[name]()
            times[name].append(perf_counter_ns() - start)
        if validate(values["antecedent"], values.get("external")) != "matched":
            raise ValueError(label)
    out["ns"] = times
    out["median_ms"] = {k: median(v) / 1e6 for k, v in times.items()}
    return out


def kalman(n, missing, smooth, rounds):
    from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother

    y = np.random.default_rng(SEED).normal(size=n)
    if missing:
        y[::5] = np.nan
    nc = nowcast
    plan = nc.prepare(
        nc.NowcastDeclaration(
            model=nc.StateSpace(
                transition=[[0.8]],
                disturbance_loading=[[1.0]],
                state_cov=[[0.25]],
                initial_mean=[0.0],
                initial_cov=[[1.0]],
            ),
            clock=n,
            latent=[nc.LatentSeries.selecting("x", 1, 0)],
            observed=[
                nc.ObservedSeries("y", "x", "end_of_window", values=y, variance=0.5)
            ],
            targets=[nc.WeightedTarget("final", [("x", n - 1, 1.0)])],
            scope=nc.Scope("population", "regime", "units"),
            smooth=smooth,
        ),
        execution=EXEC,
    )
    model = KalmanSmoother(k_endog=1, k_states=1)
    model.bind(y[:, None].copy())
    model.initialize_known(np.zeros(1), np.eye(1))
    for name, value in {
        "transition": 0.8,
        "design": 1.0,
        "selection": 1.0,
        "state_cov": 0.25,
        "obs_cov": 0.5,
    }.items():
        model[name] = np.array([[value]])

    def check(a, b):
        if a.n_missing != int(np.isnan(y).sum()) or a.inconsistent:
            raise ValueError("observation mismatch")
        pairs = [
            (a.filtered_means, b.filtered_state.T),
            (a.log_likelihood, b.llf),
            (a.covariance, b.filtered_state_cov[:, :, -1]),
            (a.mean, b.filtered_state[:, -1]),
        ]
        if smooth:
            pairs.append((a.smoothed_means, b.smoothed_state.T))
        for left, right in pairs:
            np.testing.assert_allclose(
                left, right, rtol=1e-8, atol=1e-9, equal_nan=False
            )
        return "matched"

    return timed(
        f"kalman n={n} missing={missing} smooth={smooth}",
        lambda: plan.run(execution=EXEC),
        model.smooth if smooth else model.filter,
        check,
        rounds,
    )


def graph(p, kind, depth, lag, rounds, compare=False):
    rng = np.random.default_rng(SEED)
    n = 1000
    x = rng.normal(size=(p, n))
    names = [f"x{i}" for i in range(p)]
    options = {"alpha": ALPHA, "fdr": False, "max_cond_size": depth}
    if lag:
        for j in range(1, p):
            k = 1 + (j - 1) % lag
            x[j, k:] += 0.65 * x[j - 1, :-k]
        method = discovery.PCMCI(max_lag=lag, **options)
    else:
        for j in range(1, p):
            parents = rng.choice(
                j,
                size=min(j, max(1, int(0.25 * p)) if kind == "dense" else 1),
                replace=False,
            )
            x[j] += (
                (rng.choice([-1.0, 1.0], size=len(parents)) @ x[parents])
                * 0.7
                / np.sqrt(len(parents))
            )
        if kind.startswith("latent"):
            for i in range(int(kind[6:])):
                x[[i, i + 2, i + 4]] += rng.normal(size=n)
            method = discovery.FCI(**options)
        else:
            method = discovery.PC(**options)
    data = dict(zip(names, x, strict=True))
    plan = discovery.prepare(data, method=method, execution=EXEC)

    def run():
        if compare:
            return method.run(data, execution=EXEC)
        return plan.run()

    def edges(a):
        if lag:
            return sorted((e.source, e.target, e.source_lag) for e in a.links)
        return sorted(
            (e.source, e.target, e.at_source, e.at_target) for e in a.graph_edges
        )

    expected = edges(plan.run() if compare else method.run(data, execution=EXEC))
    if not expected:
        raise ValueError("empty graph")
    external = None
    if compare:
        matrix = x.T.copy()
        if lag:
            from tigramite.data_processing import DataFrame
            from tigramite.independence_tests.parcorr import ParCorr
            from tigramite.pcmci import PCMCI

            frame = DataFrame(matrix)

            def external():
                engine = PCMCI(
                    dataframe=frame, cond_ind_test=ParCorr(significance="analytic")
                )
                return engine.run_pcmci(
                    tau_min=1,
                    tau_max=lag,
                    pc_alpha=ALPHA,
                    alpha_level=ALPHA,
                    max_conds_dim=depth,
                    fdr_method="none",
                )["graph"]
        elif kind.startswith("latent"):
            from causallearn.search.ConstraintBased.FCI import fci

            def external():
                with redirect_stdout(sys.stderr):
                    return fci(matrix, alpha=ALPHA, depth=depth, show_progress=False)[
                        0
                    ].graph
        else:
            from causallearn.search.ConstraintBased.PC import pc

            if depth != p - 2:
                raise ValueError("causal-learn PC has no conditioning cap")

            def external():
                return pc(
                    matrix,
                    alpha=ALPHA,
                    stable=True,
                    indep_test="fisherz",
                    show_progress=False,
                ).G.graph

    def check(a, b):
        if edges(a) != expected:
            raise ValueError("fresh/prepared mismatch")
        if b is not None:
            if lag:
                other = sorted(
                    (names[i], names[j], int(k)) for i, j, k in np.argwhere(b != "")
                )
                if other != expected:
                    return "different links"
            else:
                marks = {"tail": -1, "arrow": 1, "circle": 2}
                actual = np.zeros_like(b)
                for src, dst, left, right in expected:
                    i, j = names.index(src), names.index(dst)
                    actual[i, j], actual[j, i] = marks[left], marks[right]
                if not np.array_equal(actual, b):
                    return "different endpoints"
        return "matched"

    out = timed(f"{kind} p={p} depth={depth} lag={lag}", run, external, check, rounds)
    out["edges"] = len(expected)
    return out


if __name__ == "__main__":
    if "--compare-graphs" in sys.argv:
        for p in (10, 25, 50, 100):
            print(json.dumps(graph(p, "sparse", p - 2, 0, 4, True)), flush=True)
        for count in (1, 3, 6):
            print(json.dumps(graph(10, f"latent{count}", 2, 0, 4, True)), flush=True)
        for lag in (1, 3, 6, 12):
            print(json.dumps(graph(10, "temporal", 2, lag, 4, True)), flush=True)
        sys.exit()
    for p in (10, 25, 50, 100):
        for kind in ("sparse", "dense"):
            print(json.dumps(graph(p, kind, 2, 0, 6)), flush=True)
    for depth in (0, 1, 3, 4):
        print(json.dumps(graph(25, "dense", depth, 0, 6)), flush=True)
    for count in (1, 3, 6):
        print(json.dumps(graph(10, f"latent{count}", 2, 0, 6)), flush=True)
    for lag in (1, 3, 6, 12):
        print(json.dumps(graph(10, "temporal", 2, lag, 6)), flush=True)
    for n in (1000, 10000):
        for missing in (False, True):
            for smooth in (False, True):
                print(json.dumps(kalman(n, missing, smooth, 12)), flush=True)
