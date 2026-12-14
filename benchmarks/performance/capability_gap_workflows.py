#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Measure checked public workflow stages for the 3.2.0 capability audit."""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

from capability_component_workflows import COMPONENT_CASES
from route_stages import ROOT, Stage, fingerprint, main
from workflows import require

IV_FIXTURE = (
    ROOT / "assurance/verification/conformance/response/binary_iv_balke_pearl_table1/expected.json"
)


def close(value, expected, tolerance=1e-8):
    require(
        math.isclose(float(value), expected, rel_tol=0.0, abs_tol=tolerance),
        f"observed {value}, expected {expected} within {tolerance}",
    )


def analysis_stage(data, options, truth, fixture, phase):
    """Measure a public phase and retain the result's compiler measurement identity."""
    import antecedent as ant
    from antecedent.outcomes import require_success

    def prepare():
        return ant.prepare(data, **options)

    def verify(outcome):
        result = require_success(outcome)
        checks = truth(result)
        performance = getattr(result, "performance", None)
        return {
            **checks,
            "scientific_unit": outcome.measurement.unit,
            "native_wall_ns": performance.wall_time_ns if performance is not None else None,
            "native_stage_ns": dict(performance.stage_timings or {})
            if performance is not None
            else {},
        }

    if phase == "prepare":
        return Stage(prepare, lambda study: verify(ant.estimate(study)), fixture)
    if phase == "complete":
        return Stage(lambda: ant.analyze(data, **options), verify, fixture)
    study = prepare()
    if phase == "prepared":
        return Stage(lambda: ant.estimate(study), verify, fixture)

    outcome = ant.estimate(study)
    verify(outcome)
    artifact = outcome.export()
    retained_identity = ant.artifacts.artifact_identity(artifact)
    fixture = dict(fixture, artifact_bytes=len(bytes(artifact)))

    def check_export(value):
        require(fingerprint(value) == fingerprint(artifact), "result artifact bytes changed")
        return {"sha256": fingerprint(value)}

    def consume():
        return ant.load(
            artifact, expected=artifact.expectation, retained_identity=retained_identity
        )

    def check_consume(value):
        require(require_success(value).answer == outcome.answer, "stored answer changed")
        return {"artifact_identity": retained_identity}

    return {
        "export": Stage(outcome.export, check_export, fixture),
        "consume": Stage(consume, check_consume, fixture),
    }[phase]


def derivative_rows(kind):
    if kind in {"jacobian", "directional"}:
        grid = [i / 10 for i in range(-10, 11)]
        a, b = map(list, zip(*itertools.product(grid, repeat=2), strict=True))
        return {"a": a, "b": b, "y": [2 + x * x + 3 * z for x, z in zip(a, b, strict=True)]}
    if kind == "conditional":
        rows = list(itertools.product((0.0, 1.0), range(5), range(40)))
        t, w, _ = map(list, zip(*rows, strict=True))
        return {"a": t, "b": w, "y": [1 + (2 + 0.5 * z) * x for x, z in zip(t, w, strict=True)]}
    a = [0.2 + 1.6 * (i + 0.5) / 800 for i in range(800)]
    return {"a": a, "y": [2 + 3 * x + 0.7 * x * x for x in a]}


def derivatives(stage, _scale):
    import antecedent as ant
    import numpy as np

    kind, phase = stage.split(":")
    data = derivative_rows(kind)
    at = 1.0
    slope = 4.4
    level = 5.7
    if kind == "point_slope":
        query, expected, tolerance = ant.PointDerivative("a", "y", at=at), [slope], 0.15
    elif kind == "point_curvature":
        query, expected, tolerance = ant.PointDerivative("a", "y", at=at, order=2), [1.4], 0.3
    elif kind == "average":
        query, expected, tolerance = ant.AverageDerivative("a", "y"), [4.4], 0.3
    elif kind == "elasticity":
        query, expected, tolerance = ant.Elasticity("a", "y", at=at), [slope / level], 0.06
    elif kind == "semi_log_outcome":
        query = ant.SemiElasticity("a", "y", at=at, log_scale="outcome")
        expected, tolerance = [slope / level], 0.06
    elif kind == "semi_log_treatment":
        query = ant.SemiElasticity("a", "y", at=at, log_scale="treatment")
        expected, tolerance = [slope], 0.15
    elif kind == "jacobian":
        query = ant.ResponseJacobian(["a", "b"], ["y"], at=[0.3, 0.5])
        expected, tolerance = [0.6, 3.0], 0.06
    elif kind == "directional":
        query = ant.DirectionalDerivative(["a", "b"], ["y"], at=[0.3, 0.5], direction=[-2.0, 1.0])
        expected, tolerance = [1.8], 0.06
    else:
        query, expected, tolerance = ant.ConditionalEffect("a", "y", "b"), [3.0], 1e-7

    def check(result):
        if kind == "conditional":
            actual = [result.ate]
        elif kind in {"jacobian", "directional"}:
            actual = np.asarray(result.estimate).ravel().tolist()
        else:
            actual = [result.estimate]
        require(len(actual) == len(expected), "derivative coordinates changed")
        for value, reference in zip(actual, expected, strict=True):
            close(value, reference, tolerance)
        return {"values": actual, "analytic_truth": expected, "truth_tolerance": tolerance}

    graph = [(v, "y") for v in data if v != "y"]
    options = dict(
        graph=graph,
        query=query,
        refute="none",
        inference=ant.Frequentist(bootstrap=0),
        execution=ant.Execution(seed=17, threads=1),
    )
    if kind not in {"conditional", "jacobian", "directional"}:
        options["estimator_config"] = {"bandwidth": 0.18}
    return analysis_stage(data, options, check, {"operation": kind, "rows": len(data["y"])}, phase)


def local_rows(kink):
    data = {"x": [], "t": [], "y": []}
    for step in range(1, 80):
        for sign in (-1, 1):
            x = sign * step / 80
            for i, noise in enumerate((-0.02, -0.01, 0.01, 0.02)):
                t = 1 + 0.2 * x + 0.8 * max(x, 0) if kink else float(i == 0 if sign < 0 else i != 3)
                for name, value in (
                    ("x", x),
                    ("t", t),
                    ("y", 1 + 2 * x + 0.5 * x**2 + 3 * t + noise),
                ):
                    data[name].append(value)
    return data


def local_ratio(stage, _scale):
    import antecedent as ant
    from antecedent.quasi import FuzzyRegressionDiscontinuity, RegressionKink

    kind, phase = stage.split(":")
    kink = kind == "kink"
    data = local_rows(kink)
    query = (RegressionKink if kink else FuzzyRegressionDiscontinuity)("y", "t", "x", 0.0, 1.0)

    def check(result):
        value = result.local_polynomial_ratio
        close(value.estimate, 3.0)
        close(value.first_stage_discontinuity, 0.8 if kink else 0.5)
        require(value.ci_lower < 3.0 < value.ci_upper, "fixed-design interval omitted the truth")
        return {
            "effect": value.estimate,
            "first_stage": value.first_stage_discontinuity,
            "interval": [value.ci_lower, value.ci_upper],
            "standard_error": value.standard_error,
        }

    return analysis_stage(
        data,
        dict(query=query, execution=ant.Execution(seed=17, threads=1)),
        check,
        {"operation": kind, "rows": len(data["y"]), "bandwidth": 1.0},
        phase,
    )


def panel_rows(augmented):
    if augmented:
        trajectories = [
            [position * t + (5 if position == 3 and t >= 4 else 0) for t in range(1, 5)]
            for position in range(4)
        ]
        intervention = 4
    else:
        donors = [[0, 0, 1, 0, 1, 0], [0, 1, 0, 1, 2, 2], [1, 0, 0, 1, 0, 2]]
        trajectories = [
            *donors,
            [
                sum(x * w for x, w in zip(row, (0.2, 0.3, 0.5), strict=True)) + 5.0 * (i >= 4)
                for i, row in enumerate(zip(*donors, strict=True))
            ],
        ]
        intervention = 5
    rows = [
        (unit, t, y)
        for unit, values in zip(("a", "b", "c", "treated"), trajectories, strict=True)
        for t, y in enumerate(values, 1)
    ]
    unit, time, outcome = map(list, zip(*rows, strict=True))
    return {"unit": unit, "time": time, "y": outcome}, intervention


def synthetic(stage, _scale):
    import antecedent as ant
    from antecedent.quasi import SyntheticControl

    kind, phase = stage.split(":")
    augmented = kind == "augmented"
    rows, intervention = panel_rows(augmented)
    query = SyntheticControl(
        "y",
        "unit",
        "time",
        "treated",
        intervention,
        augmentation_ridge=1e-8 if augmented else None,
        uniform_unit_randomization=kind == "randomization",
    )

    def check(result):
        fit = result.synthetic_control
        close(fit.estimate, 5.0, 1e-4 if augmented else 1e-5)
        assignments = len(fit.randomization_statistics or ())
        require(assignments == (4 if kind == "randomization" else 0), "randomization work changed")
        return {"effect": fit.estimate, "donors": fit.n_donors, "assignments": assignments}

    return analysis_stage(
        rows,
        dict(query=query, execution=ant.Execution(seed=17, threads=1)),
        check,
        {
            "operation": kind,
            "rows": len(rows["y"]),
            "donors": 3,
            "intervention_period": intervention,
        },
        phase,
    )


def iv_rows():
    frozen = json.loads(IV_FIXTURE.read_text())
    rows = {"z": [], "d": [], "y": []}
    for arm, probabilities in enumerate(frozen["cells"]):
        for (y, t), probability in zip(
            ((0, 0), (1, 0), (0, 1), (1, 1)), probabilities, strict=True
        ):
            count = round(probability * 10_000)
            for name, value in (("z", arm), ("d", t), ("y", y)):
                rows[name].extend([value] * count)
    return rows, frozen["cells"], frozen["expected"]


def iv(stage, _scale):
    import antecedent as ant
    from antecedent.quasi import IvBounds

    kind, phase = stage.split(":")
    rows, _, oracle = iv_rows()
    draws = 400 if kind == "bayesian" else 0
    bootstrap = 200 if kind == "bootstrap" else 0
    inference = (
        ant.Bayesian(backend="conjugate", n_draws=draws)
        if draws
        else ant.Frequentist(bootstrap=bootstrap)
    )

    def check(result):
        fit = result.iv_bounds
        bounds = [fit.lower, fit.upper]
        close(fit.lower, oracle["lower"])
        close(fit.upper, oracle["upper"])
        require(result.answer.kind == "bounds", "IV bounds were promoted to a point")
        actual = {"bounds": bounds}
        if bootstrap:
            interval = fit.interval
            require(
                interval.lower <= fit.lower and interval.upper >= fit.upper, "interval omits bounds"
            )
            require(interval.replicates >= 180, "bootstrap lost more than 10% of draws")
            actual["valid_replicates"] = interval.replicates
        if draws:
            require(fit.posterior.n_draws == draws, "endpoint posterior draw count changed")
            close(fit.posterior.lower_mean, oracle["lower"], 0.01)
            close(fit.posterior.upper_mean, oracle["upper"], 0.01)
            actual["posterior_draws"] = fit.posterior.n_draws
        return actual

    options = dict(
        query=IvBounds(outcome="y", treatment="d", instrument="z"),
        refute="none",
        inference=inference,
        execution=ant.Execution(seed=7, threads=1),
    )
    return analysis_stage(
        rows,
        options,
        check,
        {"operation": kind, "rows": len(rows["y"]), "draws": draws, "bootstrap": bootstrap},
        phase,
    )


def longitudinal_rows():
    n = 800
    # Each fold contains all baseline/treatment cells. Keep the known Q and outcome laws
    # constant across folds so the bootstrap learns a genuinely held-out cell mean.
    index = [i // 16 * 16 + (i % 2) * 8 + i // 2 % 8 for i in range(n)]
    treatment = [[bool(i & 1), bool(i & 2)] for i in index]
    baseline = [float((i >> 2) & 1) for i in index]
    followup = [1 + a + 2 * b + 3 * x for (a, b), x in zip(treatment, baseline, strict=True)]
    return {
        "outcomes": followup,
        "baseline": baseline,
        "treatment": treatment,
        "ids": [f"subject-{i}" for i in range(n)],
        "folds": [i % 2 for i in range(n)],
        "fixed": [[1.0 + 0.2 * x, 2.0 + 0.3 * x] for x in baseline],
        "q": [[4.0 + 3.0 * x] * 2 for x in baseline],
    }


def longitudinal(stage, _scale):
    import antecedent as ant
    from antecedent.regimes import FittedRegimeQ, LongitudinalRegime

    kind, phase = stage.split(":")
    f = longitudinal_rows()
    n = len(f["ids"])
    extra = {}
    if kind == "g_formula":
        extra = dict(period_outcome_predictions=f["fixed"], known_fixed_outcome_predictions=True)
    if kind == "fitted_g_formula":
        extra = dict(
            fitted_q=FittedRegimeQ("baseline", bootstrap_replicates=199), fold_ids=f["folds"]
        )
    if kind == "sequential_dr":
        extra = dict(
            q_predictions=f["q"],
            observation_history=[[True, True]] * n,
            fold_ids=f["folds"],
            prediction_fold_ids=f["folds"],
            excluded_fold_predictions=True,
        )
    query = LongitudinalRegime(
        outcome="y",
        method=kind,
        treatment_history=f["treatment"],
        actions=[True, True],
        treatment_probabilities=[[0.5, 0.5]] * n,
        subject_ids=f["ids"],
        **extra,
    )

    def check(result):
        fit = result.longitudinal_regime
        close(fit.value, 3.25 if kind == "g_formula" else 5.5)
        check = {"value": fit.value, "interval_reported": fit.value_interval_95 is not None}
        if kind == "fitted_g_formula":
            require(fit.fitted_q_bootstrap_replicates_ok == 199, "Q refits incomplete")
            check["valid_refits"] = fit.fitted_q_bootstrap_replicates_ok
        return check

    return analysis_stage(
        {"y": f["outcomes"], "baseline": f["baseline"]},
        dict(query=query, execution=ant.Execution(seed=17, threads=1)),
        check,
        {"subjects": n, "periods": 2, "operation": kind},
        phase,
    )


def recovery_fixture(self_censoring=False):
    from antecedent import Admg
    from antecedent.transport import advanced as tr

    names = ("t", "y", "z", "rt", "ry", "t_obs", "y_obs")
    observed = ("z", "rt", "ry", "t_obs", "y_obs")
    levels = [(0, 1), (0, 1), (0, 1), (0, 1, "?"), (0, 1, "?")]
    masses = dict.fromkeys(itertools.product(*levels), 0.0)
    full = [0.0] * 8
    for t, y, z, rt, ry in itertools.product((0, 1), repeat=5):
        factors = zip(
            (z, t, y, rt, ry),
            (
                0.4,
                (0.3, 0.7)[z],
                ((0.2, 0.5), (0.6, 0.85))[t][z],
                (0.8, 0.5)[z],
                (0.9, 0.6)[y if self_censoring else t],
            ),
            strict=True,
        )
        p = math.prod(prob if value else 1 - prob for value, prob in factors)
        full[t * 4 + y * 2 + z] += p
        masses[z, rt, ry, t if rt else "?", y if ry else "?"] += p
    law = tr.ExactDiscreteLaw(
        "study",
        "observed",
        list(zip(observed, levels, strict=True)),
        list(masses.values()),
        snapshot_identity="gap-v1",
    )
    graph = Admg.from_edges(
        list(names),
        [
            ("z", "t"),
            ("z", "y"),
            ("t", "y"),
            ("z", "rt"),
            ("y" if self_censoring else "t", "ry"),
            ("t", "t_obs"),
            ("rt", "t_obs"),
            ("y", "y_obs"),
            ("ry", "y_obs"),
        ],
        [],
    )
    catalog = tr.EvidenceCatalog(
        environments=(
            tr.Environment(
                "study",
                tuple(
                    tr.VariableCoordinate(v, "categorical", cardinality=3)
                    if v.endswith("_obs")
                    else tr.VariableCoordinate(v, "binary")
                    for v in names
                ),
            ),
        ),
        regimes=(
            tr.EvidenceRegime("observed", "study", measured=list(observed), distribution="joint"),
        ),
        bindings=(tr.RegimeBinding("observed", "gap-v1", sampling="independent"),),
    )
    query = tr.ObservationRecoveryQuery(
        population="study",
        observed_regime="observed",
        partially_observed=[
            tr.PartiallyObservedVariable("t", "rt", "t_obs"),
            tr.PartiallyObservedVariable("y", "ry", "y_obs"),
        ],
        fully_observed=["z"],
    )
    return graph, catalog, query, law, full


def observed_rows(law):
    """Integer counts from the exact observation-pattern fixture, with explicit masks."""
    cells = list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1, "?"), (0, 1, "?")))
    counts = [round(2000 * p) for p in law.probabilities]
    counts[max(range(len(counts)), key=counts.__getitem__)] += 2000 - sum(counts)
    result = []
    for (z, rt, ry, t, y), count in zip(cells, counts, strict=True):
        pattern = (
            (rt | (ry << 1), (int(t) if rt else 0) | ((int(y) if ry else 0) << 1), z)
            if count
            else ()
        )
        start = len(result)
        result.extend((start + i, *pattern) for i in range(count))
    return result


def empirical_recovery_truth(rows):
    by_pattern = {}
    for _, response, proxy, z in rows:
        key = (response, proxy, z)
        by_pattern[key] = by_pattern.get(key, 0) + 1
    cells = [
        sum(c for (r, _, g), c in by_pattern.items() if g == z and r & 1)
        / sum(c for (_, _, g), c in by_pattern.items() if g == z)
        for z in (0, 1)
    ]
    outcome_response = [
        sum(c for (r, p, _), c in by_pattern.items() if r == 3 and p & 1 == t)
        / sum(c for (r, p, _), c in by_pattern.items() if r & 1 and p & 1 == t)
        for t in (0, 1)
    ]
    full = {
        (t, y, z): by_pattern[(3, t | (y << 1), z)] / len(rows) / cells[z] / outcome_response[t]
        for t, y, z in itertools.product((0, 1), repeat=3)
    }
    z_mass = [
        sum(p for (_, _, g), p in full.items() if g == z) / sum(full.values()) for z in (0, 1)
    ]
    return sum(
        z_mass[z]
        * (
            full[1, 1, z] / (full[1, 0, z] + full[1, 1, z])
            - full[0, 1, z] / (full[0, 0, z] + full[0, 1, z])
        )
        for z in (0, 1)
    )


def frontdoor(stage, _scale):
    import antecedent as ant
    from antecedent.outcomes import require_success

    # Latent U drives T and Y. T changes M, which mediates the effect on Y.
    # Integrating U under intervention gives P(Y=1|do(T=1)) = 0.625.
    counts = dict.fromkeys(itertools.product((0, 1), repeat=3), 0.0)
    for u, t, m, y in itertools.product((0, 1), repeat=4):
        factors = zip(
            (t, m, y), (0.25 + 0.5 * u, 0.25 + 0.5 * t, 0.125 + 0.5 * m + 0.25 * u), strict=True
        )
        counts[t, m, y] += 0.5 * math.prod(p if flag else 1 - p for flag, p in factors)
    columns = {v: [] for v in ("t", "m", "y")}
    for coordinates, probability in counts.items():
        for name, value in zip(columns, coordinates, strict=True):
            columns[name].extend([value] * round(4096 * probability))
    graph = ant.Admg.from_edges(["t", "m", "y"], [("t", "m"), ("m", "y")], bidirected=[("t", "y")])
    query = ant.InterventionalDistribution("y", interventions={"t": 1.0})
    execution = ant.Execution(seed=17, threads=1)
    fixture = {"rows": 4096, "observed_nodes": 3, "bidirected_edges": 1, "intervention": 1}

    if stage == "identify":

        def identify():
            return ant.identify(graph=graph, query=ant.AverageEffect("t", "y"))

        def check(value):
            result = require_success(value)
            require(result.method == "general.id", "front-door graph left the general ID route")
            return {"method": result.method}

        return Stage(identify, check, fixture)

    def verify(result):
        mass = next(a.probability for a in result.estimate.distribution if a.outcomes[0][1] == 1.0)
        close(mass, 0.625)
        return {"probability_y_one": mass}

    return analysis_stage(
        columns,
        dict(
            graph=graph,
            query=query,
            refute="none",
            execution=execution,
            inference=ant.Frequentist(bootstrap=0),
        ),
        verify,
        fixture,
        stage,
    )


REQUESTS = [{"t": 0.0}, {"t": 1.0}]


def recovery(stage, _scale):
    from antecedent import Execution, artifacts
    from antecedent.outcomes import require_success
    from antecedent.transport import advanced as tr

    self_censoring = stage == "self_censoring_witness"
    graph, catalog, query, law, full = recovery_fixture(self_censoring)
    fixture = {
        "operation": stage,
        "observed_axis_cells": 72,
        "recovered_cells": 8,
        "effect_requests": 2,
    }
    execution = Execution(seed=17, threads=1)

    def identify():
        return tr.identify_observation_recovery(
            graph=graph,
            query=query,
            catalog=catalog,
            effect_outcomes=None if self_censoring else ["y"],
            effect_treatments=None if self_censoring else ["t"],
            execution=execution,
        )

    if self_censoring:

        def witness(value):
            require(value.outcome == "nonrecoverable", "expected self-censoring witness")
            verified = value.decision()["verified"]
            require(verified["observed_cells_equal"] > 0, "observed witness laws were not checked")
            require(
                verified["target_masses"][0] != verified["target_masses"][1],
                "witness targets agree",
            )
            return {"verified_observed_cells": verified["observed_cells_equal"]}

        return Stage(identify, witness, dict(fixture, effect_requests=0))

    if stage.startswith("sampled"):
        from antecedent.inference import MeasuredInference

        rows = observed_rows(law)
        expected = empirical_recovery_truth(rows)
        same_seed = Execution(seed=7, threads=1)

        def sample(stage):
            return tr.sampled_observation_recovery(
                stage=stage, query=query, rows=rows, snapshot="gap-v1", execution=same_seed
            )

        def check(result):
            scalar = result.scalar("recovered_effect")
            close(scalar.point, expected, 1e-10)
            receipt = result.source_report()["receipt"]
            require(
                len(receipt["replicates"]) == 2000
                and all(value["failure"] is None for value in receipt["replicates"]),
                "whole-row bootstrap did not complete",
            )
            return {
                "point": scalar.point,
                "interval": scalar.interval,
                "attempted_replicates": len(receipt["replicates"]),
                "standing": scalar.calibration,
            }

        fixture = {
            "rows": len(rows),
            "interval": "BCa",
            "replicates": 2000,
            "observed_patterns": 18,
        }
        if stage == "sampled_complete":
            return Stage(lambda: sample(identify()), check, fixture)
        identification = identify()
        if stage == "sampled_bca":
            return Stage(lambda: sample(identification), check, fixture)
        value = sample(identification)
        artifact = bytes(value.export())
        return Stage(
            lambda: MeasuredInference.load(artifact, expected=value.expected_identity),
            check,
            dict(fixture, artifact_bytes=len(artifact)),
        )

    def verify(report):
        actual = report["recovered"]["probabilities"]
        require(len(actual) == 8, "full law size changed")
        for value, truth in zip(actual, full, strict=True):
            close(value, truth)
        points = [
            effect["probabilities"][[atom[0] for atom in effect["atoms"]].index(1.0)]
            for effect in report["effects"]
        ]
        for value, truth in zip(points, (0.32, 0.7), strict=True):
            close(value, truth)
        return {"effects": points, "recovered_probability_sum": sum(actual)}

    def prepare():
        return identify().prepare_exact(law, REQUESTS, seed=17)

    def estimate(prepared):
        return json.loads(require_success(prepared.estimate()))

    if stage == "identify":

        def check(value):
            require(value.outcome == "recovered", "recovery search failed")
            return {"decision": value.outcome}

        return Stage(identify, check, fixture)
    if stage == "complete":
        return Stage(lambda: estimate(prepare()), verify, fixture)
    if stage == "prepare":
        return Stage(prepare, lambda prepared: verify(estimate(prepared)), fixture)
    prepared = prepare()
    if stage == "evaluate":
        return Stage(lambda: estimate(prepared), verify, fixture)
    verify(estimate(prepared))
    artifact = bytes(prepared.export())
    retained = artifacts.artifact_identity(artifact)
    fixture["artifact_bytes"] = len(artifact)
    if stage == "encode":
        return Stage(
            lambda: prepared.export(),
            lambda result: verify(
                tr.consume_observation_recovery_artifact(
                    bytes(result), retained_identity=retained
                ).to_dict()
            ),
            fixture,
        )
    return Stage(
        lambda: tr.consume_observation_recovery_artifact(
            artifact, execution=execution, retained_identity=retained
        ),
        lambda result: verify(result.to_dict()),
        fixture,
    )


CASES = {
    "frontdoor": (frontdoor, ("identify", "prepare", "prepared", "complete")),
    "derivatives": (
        derivatives,
        (
            "point_slope:prepare",
            "point_slope:prepared",
            "point_slope:complete",
            "point_curvature:complete",
            "average:complete",
            "elasticity:complete",
            "semi_log_outcome:complete",
            "semi_log_treatment:complete",
            "jacobian:prepared",
            "jacobian:complete",
            "directional:complete",
            "conditional:complete",
        ),
    ),
    "local_ratio": (
        local_ratio,
        (
            "rd:prepare",
            "rd:prepared",
            "rd:complete",
            "rd:export",
            "rd:consume",
            "kink:prepared",
            "kink:complete",
        ),
    ),
    "synthetic": (
        synthetic,
        (
            "simplex:prepare",
            "simplex:prepared",
            "simplex:complete",
            "augmented:prepared",
            "augmented:complete",
            "randomization:prepared",
            "randomization:complete",
        ),
    ),
    "iv": (
        iv,
        (
            "point:prepare",
            "point:prepared",
            "point:complete",
            "bootstrap:prepared",
            "bootstrap:complete",
            "bayesian:prepared",
            "bayesian:complete",
            "point:export",
            "point:consume",
        ),
    ),
    "longitudinal": (
        longitudinal,
        (
            "ipw:prepare",
            "ipw:prepared",
            "ipw:complete",
            "g_formula:prepared",
            "g_formula:complete",
            "sequential_dr:prepared",
            "sequential_dr:complete",
            "fitted_g_formula:prepared",
            "fitted_g_formula:complete",
            "fitted_g_formula:export",
            "fitted_g_formula:consume",
        ),
    ),
    "recovery": (
        recovery,
        (
            "identify",
            "self_censoring_witness",
            "prepare",
            "evaluate",
            "complete",
            "encode",
            "verified_replay",
            "sampled_bca",
            "sampled_complete",
            "sampled_replay",
        ),
    ),
}


def export_inputs(directory):
    directory.mkdir(parents=True, exist_ok=True)
    _, cells, truth = iv_rows()
    sampled = observed_rows(recovery_fixture()[3])
    payload = {
        "derivative": derivative_rows("point_slope"),
        "gam": derivative_rows("jacobian"),
        "conditional": derivative_rows("conditional"),
        "rd": local_rows(False),
        "kink": local_rows(True),
        "simplex": panel_rows(False)[0],
        "augmented": panel_rows(True)[0],
        "iv_cells": cells,
        "iv_truth": [truth["lower"], truth["upper"]],
        "longitudinal": longitudinal_rows(),
        "sampled_recovery": sampled,
        "sampled_effect_truth": empirical_recovery_truth(sampled),
    }
    (directory / "fixtures.json").write_text(json.dumps(payload, allow_nan=False) + "\n")
    stage = recovery("encode", 1)
    artifact = stage.run()
    stage.check(artifact)
    (directory / "recovery.cbor").write_bytes(bytes(artifact))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--export-inputs":
        export_inputs(Path(sys.argv[2]))
    else:
        main(CASES | COMPONENT_CASES, __file__, __doc__)
