"""Specialist diagnostics. Only validated pairs enter the comparison."""

import json
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import antecedent as ant
import numpy as np
from antecedent.outcomes import require_success
from scaling import EXEC, SEED, timed
from scipy import linalg, optimize


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9, equal_nan=False)
    return "matched"


def ode(p, ratio):
    from antecedent.cyclic import Equation, OdePolicy, OdeSystem
    from scipy.integrate import solve_ivp

    rates = np.geomspace(1.0, ratio, p)
    times = np.linspace(0, 1, 21)
    initial = np.ones(p)
    exact = np.exp(-np.outer(times, rates))
    sys_ode = OdeSystem(
        tuple(Equation(f"x{i}", 0.0, (0.0,) * p, "identity") for i in range(p)),
        tuple(rates),
    )
    plan = sys_ode.prepare(
        initial.tolist(),
        times.tolist(),
        policy=OdePolicy(
            absolute_tolerance=1e-10, relative_tolerance=1e-8, initial_step=0.001
        ),
        execution=EXEC,
    )

    def check(a, b):
        if not b.success:
            raise ValueError(b.message)
        for states in (a.to_dict()["answer"]["result"]["states"], b.y.T):
            np.testing.assert_allclose(
                states, exact, rtol=2e-7, atol=2e-9, equal_nan=False
            )
        return "matched"

    return timed(
        f"ODE · {p} states · {ratio}:1",
        lambda: require_success(plan.execute()),
        lambda: solve_ivp(
            lambda t, y: -rates * y,
            (0, 1),
            initial,
            t_eval=times,
            method="RK45",
            atol=1e-10,
            rtol=1e-8,
            first_step=0.001,
        ),
        check,
        12,
    )


def identification(length):
    from y0.algorithm.identify import identify_outcomes
    from y0.dsl import Variable
    from y0.graph import NxMixedGraph

    nodes = ["T", *[f"M{i}" for i in range(length)], "Y"]
    edges = list(pairwise(nodes))
    g = ant.Dag.from_edges(
        ["U", *nodes], [("U", "T"), ("U", "Y"), *edges]
    ).latent_project(nodes)
    graph = NxMixedGraph.from_str_edges(directed=edges, undirected=[("T", "Y")])
    query = ant.AverageEffect(treatment="T", outcome="Y")
    treatment, outcome = Variable("T"), Variable("Y")

    def check(a, b):
        if not a or a.method != "general.id" or b is None:
            raise ValueError("front-door ID failed")
        return "matched"

    return timed(
        f"Front-door ID · {length} mediator" + ("s" if length != 1 else ""),
        lambda: ant.identify(graph=g, query=query),
        lambda: identify_outcomes(graph, treatment, outcome),
        check,
        12,
    )


def rd(n):
    from antecedent.quasi import SharpRegressionDiscontinuity
    from rdrobust import rdrobust

    rng = np.random.default_rng(SEED)
    x = rng.uniform(-2, 2, n)
    t = (x >= 0).astype(float)
    y = 0.4 * x + t * (1 + x) + rng.normal(size=n)

    def ours():
        r = require_success(
            ant.analyze(
                {"y": y, "t": t, "x": x},
                query=SharpRegressionDiscontinuity("y", "t", "x", 0.0, 1.5, se="hc0"),
                execution=EXEC,
            )
        )
        return r.answer.value, r.estimate.se_analytic

    def other():
        r = rdrobust(y, x, c=0, p=1, q=2, h=1.5, b=1.5, kernel="uniform", vce="hc0")
        return r.coef.iloc[0, 0], r.se.iloc[0, 0]

    return timed(f"Sharp RD · {n} rows", ours, other, equal, 12)


def matching(n):
    from antecedent.estimators import DistanceMatching
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(SEED)
    z = rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-0.4 * z))).astype(float)
    y = 2 * t + z + rng.normal(size=n)
    kwargs = {
        "query": ant.AverageEffect(treatment="t", outcome="y"),
        "graph": [("z", "t"), ("z", "y"), ("t", "y")],
        "estimator": DistanceMatching(bootstrap=0),
        "execution": EXEC,
        "refute": False,
        "inference": ant.Frequentist(bootstrap=0),
    }

    def ours():
        r = require_success(ant.analyze({"z": z, "t": t, "y": y}, **kwargs))
        return r.ate, r.estimate.se_analytic

    def other():
        diffs = np.empty(n)
        usage = np.ones(n)
        for arm in (0, 1):
            q, d = np.flatnonzero(t == arm), np.flatnonzero(t != arm)
            donor = d[cKDTree(z[d, None]).query(z[q, None])[1]]
            slope = linalg.lstsq(np.column_stack((np.ones(len(d)), z[d])), y[d])[0][1]
            diffs[q] = (2 * arm - 1) * (y[q] - y[donor] - slope * (z[q] - z[donor]))
            usage += np.bincount(donor, minlength=n)
        return diffs.mean(), np.sqrt(diffs.var(ddof=1) * 0.5 * (usage @ usage)) / n

    return timed(f"Matching · {n} rows", ours, other, equal, 12)


def panel(n):
    import pandas as pd
    import pyfixest as pf
    from antecedent.quasi import PanelDifferenceInDifferences

    rng = np.random.default_rng(SEED)
    t = np.arange(n) % 2
    y0 = rng.normal(size=n)
    y1 = y0 + 1 + t + rng.normal(size=n)
    data = {
        "id": np.tile(np.arange(n), 2),
        "post": np.repeat([0.0, 1.0], n),
        "t": np.tile(t, 2),
        "y": np.r_[y0, y1],
    }
    query = PanelDifferenceInDifferences("y", "id", "t", "post")

    frame = pd.DataFrame(data)
    correction = pf.ssc(k_adj=False, G_adj=True)

    def ours():
        fit = require_success(ant.analyze(data, query=query, execution=EXEC)).panel_did
        return fit.estimate, fit.standard_error

    def other():
        fit = pf.feols(
            "y ~ t:post | id + post", data=frame, vcov={"CRV1": "id"}, ssc=correction
        )
        return fit.coef().iloc[0], fit.se().iloc[0]

    return timed(f"Two-period fixed effects · {n} subjects", ours, other, equal, 12)


def regime(periods):
    from antecedent.regimes import LongitudinalRegime

    rng = np.random.default_rng(SEED)
    n = 1000
    history = rng.random((n, periods)) < 0.8
    x = rng.normal(size=(n, periods))
    y = history.sum(axis=1) + x.sum(axis=1) + rng.normal(size=n)
    folds = np.arange(n) % 2

    # Fit the terminal model on the opposite fold. Predict with the observed prefix,
    # all remaining actions on, and future independent covariates at mean zero.
    def train_q():
        q = np.empty_like(history, dtype=float)
        for k in (0, 1):
            train = folds != k
            beta = linalg.lstsq(
                np.column_stack((np.ones(train.sum()), x[train], history[train])),
                y[train],
            )[0]
            covariates = np.cumsum(x[~train] * beta[1 : periods + 1], axis=1)
            effects = beta[periods + 1 :]
            prefix = np.cumsum((history[~train] - 1.0) * effects, axis=1)
            q[~train] = beta[0] + covariates + effects.sum()
            q[~train, 1:] += prefix[:, :-1]
        return q

    def ours():
        q = train_q()
        query = LongitudinalRegime(
            outcome="y",
            method="sequential_dr",
            excluded_fold_predictions=True,
            outcome_observed=[True] * n,
            observation_history=np.ones_like(history),
            treatment_history=history,
            actions=[True] * periods,
            q_predictions=q,
            treatment_probabilities=np.full_like(q, 0.8),
            subject_ids=list(map(str, range(n))),
            fold_ids=folds.tolist(),
            prediction_fold_ids=folds.tolist(),
        )

        return require_success(
            ant.analyze({"y": y}, query=query, execution=EXEC)
        ).longitudinal_regime.value

    def reference():
        q = train_q()
        # Independent forward expansion of the augmented score.
        weights = np.cumprod(history / 0.8, axis=1)
        increments = np.diff(np.column_stack((q, y)), axis=1)
        return np.mean(q[:, 0] + np.sum(weights * increments, axis=1))

    return timed(
        f"Cross-fitted sequential DR · {periods} decisions", ours, reference, equal, 12
    )


def synthetic(count):
    from antecedent.quasi import SyntheticControl

    rng = np.random.default_rng(SEED)
    pre, periods = 30, 40
    donors = rng.normal(size=(count, periods))
    treated = donors.mean(axis=0) + rng.normal(scale=0.05, size=periods)
    treated[pre:] += 1
    units = [f"u{i:02}" for i in range(count)] + ["treated"]
    data = {
        "unit": np.repeat(units, periods).tolist(),
        "period": np.tile(np.arange(1, periods + 1), count + 1),
        "y": np.r_[donors.ravel(), treated],
    }
    query = SyntheticControl("y", "unit", "period", "treated", pre + 1)

    def ours():
        r = require_success(
            ant.analyze(data, query=query, execution=EXEC)
        ).synthetic_control
        return [
            r.estimate,
            r.pre_treatment_rmse,
            *dict(r.donor_weights).values(),
            *r.placebo_effects,
        ]

    def fit(pool, target):
        x = pool[:, :pre].T
        y = target[:pre]
        k = len(pool)
        res = optimize.minimize(
            lambda w: np.sum((x @ w - y) ** 2),
            np.full(k, 1 / k),
            jac=lambda w: 2 * x.T @ (x @ w - y),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones(k),
            },
            options={"ftol": 1e-12},
        )
        if not res.success:
            raise ValueError(res.message)
        return (
            (target - res.x @ pool)[pre:].mean(),
            np.sqrt(np.mean((x @ res.x - y) ** 2)),
            res.x,
        )

    def other():
        gap, error, w = fit(donors, treated)
        return [
            gap,
            error,
            *w,
            *(fit(np.delete(donors, i, axis=0), d)[0] for i, d in enumerate(donors)),
        ]

    def check(a, b):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-5, equal_nan=False)
        return "matched"

    return timed(f"Synthetic control · {count} donors", ours, other, check, 12)


def preference(constrained):
    from antecedent import decision as dec
    from antecedent.joint_distribution import (
        DistributionIdentity,
        JointDistributionArtifact,
        ScientificQuantity,
    )

    names = ["treat", "wait"]
    cols = [
        ScientificQuantity(
            variable_id=v,
            variable_name=v,
            role="outcome",
            units=u,
            population_id="target",
            regime_id=r,
            horizon=0,
            functional_id="outcome",
        )
        for r in names
        for v, u in [("benefit", "qaly"), ("harm", "events")]
    ]
    identity = DistributionIdentity(
        semantic="interventional_predictive",
        quantities=tuple(cols),
        alignment="joint",
        source_id="enumerated",
        provider_id="exact-law",
        rng_id="deterministic_exact",
        snapshot_id="enumeration-1",
        causal_contract_id="checked-contract",
    )
    source = JointDistributionArtifact(
        identity,
        np.array([[1.0, 0.0, 1.0, 0.0], [3.0, 1.0, 1.0, 0.0]]),
        calibration="exact",
    )
    actions = tuple(
        dec.Action(
            r,
            inputs={
                "benefit": cols[2 * i],
                "harm": cols[2 * i + 1],
                "cost": float(1 - i),
            },
        )
        for i, r in enumerate(names)
    )
    h = dec.tradeoff(
        "harm_weight", units="qaly/event", lower=0.0, upper=1.0, assumption="panel"
    )
    c = dec.tradeoff(
        "cost_weight", units="qaly/usd", lower=0.0, upper=1.0, assumption="payer"
    )
    relations = (
        (dec.relation("harm_outweighs_cost", 4 * c <= h),) if constrained else ()
    )
    expr = (
        dec.attribute("benefit", units="qaly")
        - h * dec.attribute("harm", units="events")
        - c * dec.attribute("cost", units="usd")
    )
    contract = dec.Contract(
        value=dec.Value(expr, units="qaly", relations=relations),
        actions=actions,
        target_population="target",
    )

    def ours():
        r = require_success(contract.evaluate(source))
        return (
            r.selected,
            r.parameter_ranges["cost_weight"],
            next(a.value_range for a in r.actions if a.id == "treat"),
        )

    def other():
        params = {"A_ub": [[-1, 4]], "b_ub": [0]} if constrained else {}

        def solve(obj):
            fit = optimize.linprog(obj, bounds=[(0, 1)] * 2, method="highs", **params)
            if not fit.success:
                raise ValueError(fit.message)
            return fit.fun

        cost = solve([0, 1]), -solve([0, -1])
        bounds = 2 + solve([-0.5, -1]), 2 - solve([0.5, 1])
        return "treat" if bounds[0] > 1 else None, cost, bounds

    def check(a, b):
        if a[0] != b[0]:
            raise ValueError("verdict mismatch")
        return equal(a[1:], b[1:])

    return timed(
        "Preference bounds · " + ("coupled" if constrained else "box"),
        ours,
        other,
        check,
        12,
    )


def kernels(label, results, reference, oracle):
    ns = {"antecedent": [], "external": []}
    for i, (elapsed, values) in enumerate(results):
        t = perf_counter_ns()
        other = reference()
        end = perf_counter_ns()
        equal(values, other)
        equal(values, oracle)
        if i:
            ns["antecedent"].append(elapsed)
            ns["external"].append(end - t)
    if len(ns["antecedent"]) != 12:
        raise ValueError(label)
    return {
        "case": label,
        "check": "matched",
        "ns": ns,
        "median_ms": {k: median(v) / 1e6 for k, v in ns.items()},
    }


def qr(folder, n, p, singular):
    x = np.random.default_rng(SEED).normal(size=(n, p))
    if singular:
        x[:, -1] = x[:, 0]
    y = x @ np.arange(1, p + 1) + np.random.default_rng(SEED + 1).normal(size=n)
    weight = np.sqrt(np.linspace(0.1, 2.0, n))
    x = np.asfortranarray(x * weight[:, None])
    y = y * weight
    data = np.concatenate((x.ravel(order="F"), y)).astype("<f8").tobytes()

    def solves():
        for _ in range(13):
            raw = subprocess.check_output(
                [
                    folder / "specialist",
                    "qr",
                    str(n),
                    str(p),
                    "singular" if singular else "full",
                ],
                input=data,
            )
            elapsed, beta = raw.split(b"\n", 1)
            yield int(elapsed), np.frombuffer(beta, dtype="<f8")

    return kernels(
        f"Weighted refit · {n} × {p} · "
        + ("rank deficient" if singular else "full rank"),
        solves(),
        lambda: linalg.lstsq(
            x, y, cond=max(n, p) * np.finfo(float).eps, lapack_driver="gelsy"
        )[0],
        np.linalg.pinv(x, rcond=max(n, p) * np.finfo(float).eps) @ y,
    )


def shapley(folder, p):
    import shap

    weights = np.arange(1.0, p + 1)
    explainer = shap.ExactExplainer(lambda x: (x @ weights) ** 2, np.zeros((1, p)))
    row = np.ones((1, p))
    raw = subprocess.check_output([folder / "comparative_shapley", str(p)], text=True)
    results = [
        (int(elapsed), json.loads(values))
        for elapsed, values in (line.split(" ", 1) for line in raw.splitlines())
    ]
    return kernels(
        f"Exact Shapley · {p} players",
        results,
        lambda: explainer(row, max_evals=2**p).values[0],
        weights * weights.sum(),
    )


def cases(folder):
    for p in (2, 8, 32):
        for ratio in (1, 100, 1000):
            yield "SciPy RK45", ode(p, ratio)
    for n in (1000, 10000):
        for singular in (False, True):
            yield "SciPy GELSY", qr(folder, n, 8, singular)
        yield "rdrobust", rd(n)
        yield "PyFixest", panel(n)
        yield "SciPy cKDTree + OLS", matching(n)
    yield "SciPy cKDTree + OLS", matching(100000)
    for count in (4, 8):
        yield "SciPy SLSQP", synthetic(count)
    for count in (2, 8, 16):
        yield "SciPy OLS + NumPy scores", regime(count)
    for length in (1, 3, 6):
        yield "y0", identification(length)
    for p in (6, 10, 12):
        yield "SHAP Exact", shapley(folder, p)
    for constrained in (False, True):
        yield "SciPy HiGHS", preference(constrained)


if __name__ == "__main__":
    rows = []
    for baseline, row in cases(Path(sys.argv[1])):
        print(row["case"], row["median_ms"], file=sys.stderr, flush=True)
        rows.append(dict(row, external=baseline))
    print(json.dumps(rows, indent=2, allow_nan=False))
