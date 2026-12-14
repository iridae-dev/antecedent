#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Time a public stage in a fresh worker, with verified inputs and outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from workflows import peak_rss, require

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Stage:
    run: Callable[[], Any]
    check: Callable[[Any], dict[str, Any]]
    fixture: dict[str, Any]


def fingerprint(value: Any) -> str:
    return hashlib.sha256(bytes(value)).hexdigest()


def transport(stage, scale):
    import antecedent as ant
    from antecedent.outcomes import require_success

    execution = ant.Execution(seed=11)
    if stage.startswith("empirical"):
        from antecedent.transport import advanced as tr

        graph = ant.Admg.from_edges(["x", "y"], [("x", "y")])
        identification = tr.identify_classical(
            graph,
            tr.SelectionDiagram("source", "target", []),
            outcomes=["y"],
            treatments=["x"],
        )
        catalog = tr.EvidenceCatalog(
            environments=[
                tr.Environment(name, [tr.VariableCoordinate(v, "binary") for v in ("x", "y")])
                for name in ("source", "target")
            ],
            regimes=[
                tr.EvidenceRegime(
                    "trial",
                    "source",
                    kind="experimental",
                    interventions=["x"],
                    measured=["y"],
                )
            ],
            bindings=[
                tr.RegimeBinding(
                    "trial",
                    "v1",
                    sampling="independent",
                    dependence="independent_studies",
                )
            ],
            target_sampling="representative_sample",
        )
        data = tr.StatisticalTransportData(
            samples=(
                tr.RegimeSample(
                    "source",
                    "trial",
                    "v1",
                    {"y": [0.0] * (20 * scale) + [1.0] * (80 * scale)},
                    interventions=(("x", 1.0),),
                ),
            )
        )
        replicates = 40 if "bootstrap" in stage else 0
        query = tr.StatisticalTransportQuery(
            identification,
            catalog,
            {"x": 1.0},
            bootstrap=replicates,
        )
        options = dict(query=query, execution=execution)

        def check_empirical(outcome):
            result = require_success(outcome)
            mean = result.mean("y")
            require(math.isclose(mean, 0.8), "empirical transport truth changed")
            available = result.inspect().uncertainty.available
            require(available == bool(replicates), "empirical uncertainty changed")
            return {"mean": mean, "interval_available": available}

        def prepare():
            return ant.prepare(data, **options)

        fixture = {
            "rows": 100 * scale,
            "bootstrap": replicates,
            "worlds": 1,
            "sources": 1,
        }
        if stage == "empirical_prepare":
            return Stage(prepare, lambda value: check_empirical(ant.estimate(value)), fixture)
        if stage.endswith("_prepared"):
            study = prepare()
            return Stage(lambda: ant.estimate(study), check_empirical, fixture)
        return Stage(lambda: ant.analyze(data, **options), check_empirical, fixture)

    graph = ant.Admg.from_edges(
        ["x", "z", "y"],
        [("x", "z"), ("z", "y")],
        bidirected=[("x", "z"), ("x", "y")],
    )
    evidence = ant.transport.Evidence(
        source=[
            ant.transport.Source(
                "a",
                kind="experimental",
                interventions=["x"],
                sampling="independent",
                selections=["y"],
            ),
            ant.transport.Source(
                "b",
                kind="experimental",
                interventions=["z"],
                sampling="independent",
                selections=["z"],
            ),
        ],
        target_sampling="representative_sample",
    )
    query = ant.transport.Transport(
        ant.ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=evidence,
    )
    laws = [
        ant.transport.ExactDiscreteLaw(
            population,
            regime,
            ((outcome, (0.0, 1.0)),),
            (1 - probability, probability),
            "benchmark-v1",
            interventions=((treatment, float(value)),),
        )
        for population, regime, treatment, outcome, probabilities in (
            ("a", "x_trial", "x", "z", (0.2, 0.8)),
            ("b", "z_trial", "z", "y", (0.1, 0.9)),
        )
        for value, probability in enumerate(probabilities)
    ]
    data = ant.transport.ExactTransportData(tuple(laws))
    options = dict(graph=graph, query=query, execution=execution)
    fixture = {"sources": 2, "source_laws": 4, "grid_points": 2, "variables": 3}

    def check_curve(outcome):
        result = require_success(outcome)
        curve = [round(row[0], 10) for row in result.response.values]
        require(curve == [0.26, 0.74], "two-source exact transport truth changed")
        return {"curve": curve}

    def compile_study():
        return ant.prepare(data, **options)

    prepared = compile_study()
    result = ant.estimate(prepared)
    check_curve(result)
    if stage == "exact_prepare":
        return Stage(compile_study, lambda value: check_curve(ant.estimate(value)), fixture)
    if stage == "exact_prepared_execute":
        return Stage(lambda: ant.estimate(prepared), check_curve, fixture)
    if stage == "exact_complete":
        return Stage(lambda: ant.analyze(data, **options), check_curve, fixture)

    artifact = result.export()
    identity = ant.artifacts.artifact_identity(artifact)
    if stage == "exact_export":

        def check_export(value):
            require(fingerprint(value) == fingerprint(artifact), "transport bytes changed")
            return {"bytes": len(bytes(value)), "sha256": fingerprint(value)}

        return Stage(result.export, check_export, fixture)

    def verify():
        return ant.load(artifact, expected=artifact.expectation, retained_identity=identity)

    def check_replay(value):
        checks = check_curve(value)
        return dict(checks, bytes=len(bytes(artifact)), artifact_identity=identity)

    return Stage(verify, check_replay, fixture)


def composed_decision(stage, scale):
    import antecedent as ant
    import numpy as np
    from antecedent import decision
    from antecedent.joint_distribution import ScientificQuantity
    from antecedent.outcomes import require_success

    rows = 240 * scale
    treatment = np.linspace(0.0, 2.0, rows)
    data = {
        "t": treatment,
        "y": 0.5 + 1.5 * treatment + 0.8 * np.sin(1.7 * np.arange(rows)),
    }
    doses = (0.5, 1.5)
    actions = tuple(
        decision.Action(
            name,
            utility=decision.x(0),
            inputs=(
                ScientificQuantity(
                    variable_id="y",
                    variable_name="y",
                    role="outcome",
                    units="points",
                    population_id="target",
                    regime_id=f"do(t={dose})",
                    horizon=0,
                    functional_id="mean",
                ),
            ),
        )
        for name, dose in zip(("low", "high"), doses, strict=True)
    )
    contract = decision.Contract(
        actions=actions,
        utility_units="points",
        target_population="target",
        criterion=decision.Criterion.expected_utility(),
    )

    def prepare():
        return ant.prepare(
            data,
            graph=[("t", "y")],
            query=ant.ResponseCurve("t", "y", grid=list(doses)),
            refute="none",
            inference=ant.Bayesian(backend="conjugate", n_draws=64),
            execution=ant.Execution(seed=11, threads=1),
        )

    def compile_study(study):
        return require_success(contract.compile(study))

    def check(value):
        decided = require_success(value)
        require(decided.choice == "high", "planted two-dose ranking changed")
        utilities = {action.id: action.expected_utility for action in decided.actions}
        gap = utilities["high"] - utilities["low"]
        require(abs(gap - 1.5) < 0.1, "planted dose benefit changed")
        return {"choice": decided.choice, "utility_gap": gap}

    fixture = {"rows": rows, "actions": 2, "requested_posterior_draws": 64}
    if stage == "study_to_decision":
        return Stage(lambda: compile_study(prepare()).execute(), check, fixture)
    prepared = prepare()
    if stage == "contract_compile":

        def check_plan(plan):
            require(plan.representation == "mean", "compiled decision demand changed")
            return {"representation": plan.representation}

        return Stage(lambda: compile_study(prepared), check_plan, fixture)
    return Stage(compile_study(prepared).execute, check, fixture)


def decisions(stage, scale):
    import antecedent as ant
    import numpy as np
    from antecedent import decision
    from antecedent.joint_distribution import (
        DistributionIdentity,
        JointDistributionArtifact,
        ScientificQuantity,
    )
    from antecedent.outcomes import require_success

    if stage in {"contract_compile", "compiled_execute", "study_to_decision"}:
        return composed_decision(stage, scale)

    n = 512 * scale
    names = ("hold", "deploy", "expand", "delay", "pilot", "target", "reduce", "switch")
    quantities = tuple(
        ScientificQuantity(
            variable_id="benefit",
            variable_name="benefit",
            units="points",
            role="outcome",
            population_id="target",
            regime_id=name,
            horizon=0,
            functional_id="mean",
        )
        for name in names
    )
    identity = DistributionIdentity(
        semantic="interventional_predictive",
        quantities=quantities,
        alignment="joint",
        source_id="decision-bench",
        provider_id="paired-synthetic-draws",
        rng_id="deterministic_exact",
        snapshot_id="decision-bench-v1",
        causal_contract_id="decision-bench",
    )
    # Shared sample variation preserves pairing. Deploy dominates other actions in every draw.
    offsets = np.array([0.0, 2.0, 1.1, -0.5, 0.5, 0.8, -0.7, 0.1])
    draws = np.linspace(-1.0, 1.0, n)[:, None] + offsets[None, :]
    fixture = {"draws": n, "actions": len(names), "coordinates": len(quantities)}
    execution = ant.Execution(seed=11, threads=1)
    criteria = {
        "threshold": decision.Criterion.threshold_probability(1.7),
        "quantile": decision.Criterion.quantile(0.1),
    }
    contract = decision.Contract(
        actions=tuple(
            decision.Action(name, inputs=(q,), utility=decision.x(0))
            for name, q in zip(names, quantities, strict=True)
        ),
        utility_units="points",
        target_population="target",
        horizon=0,
        criterion=criteria.get(stage, decision.Criterion.expected_utility()),
    )

    def construct():
        return JointDistributionArtifact(identity, draws, calibration="exact")

    source = construct()
    evaluated = require_success(contract.evaluate(source, execution=execution))

    def check_evaluate(value):
        value = require_success(value)
        require(value.choice == "deploy", "known draw-wise dominance was lost")
        return {"choice": value.choice, "criterion": contract.criterion.kind}

    if stage == "draw_binding":

        def check_binding(value):
            require(
                math.isclose(float(value.mean(1)), 2.0),
                "joint draws changed during binding",
            )
            return {"shape": [n, len(quantities)]}

        return Stage(construct, check_binding, fixture)
    if stage in {"expected_utility", "threshold", "quantile"}:
        return Stage(
            lambda: contract.evaluate(source, execution=execution),
            check_evaluate,
            fixture,
        )
    artifact = evaluated.export()
    if stage == "export":

        def check_export(value):
            require(fingerprint(value) == fingerprint(artifact), "decision bytes changed")
            return {"bytes": len(bytes(value)), "sha256": fingerprint(value)}

        return Stage(evaluated.export, check_export, fixture)

    retained = ant.artifacts.artifact_identity(artifact)
    return Stage(
        lambda: decision.replay(
            artifact,
            contract=contract,
            source=source,
            execution=execution,
            retained_identity=retained,
        ),
        check_evaluate,
        dict(fixture, result_bytes=len(bytes(artifact))),
    )


def predictive(stage, scale):
    import antecedent as ant
    from antecedent import predictive_assessment as pa

    target = pa.Target("forecast-outcome", "benchmark", "units")
    size = 256 * scale
    keys = pa.keys("assessment", range(size))
    means = [float(index % 16) / 8.0 for index in range(size)]
    observations = pa.Observations(
        target,
        keys,
        "real",
        [m + (index % 7 - 3) / 4 for index, m in enumerate(means)],
    )
    fit = pa.FitDeclaration.fitted_on(pa.keys("training", range(64)))
    predictors = [
        pa.Predictor(name, [pa.Gaussian(m + delta, 1.0) for m in means], target, fit=fit)
        for name, delta in (("primary", 0.0), ("shifted", 0.5))
    ]
    execution = ant.Execution(seed=11, threads=1)
    fixture = {"cases": size, "predictors": 2, "scores": ["crps", "log_score"]}

    def assess():
        return pa.assess(
            observations,
            predictors,
            pa.ValidationDesign.held_out_split(),
            scores=("crps", "log_score"),
            dependence=pa.Dependence.iid(),
            require_held_out=True,
            execution=execution,
        )

    def check_assessment(result):
        primary = result.report.predictor("primary")
        shifted = result.report.predictor("shifted")
        require(primary.overlap.label == "held_out_verified", "held-out status changed")
        score = primary.score("crps").mean
        require(0 < score < shifted.score("crps").mean, "expected score ranking changed")
        return {"crps": score, "expected_identity": result.identity.digest}

    if stage == "gaussian_score":
        law = pa.Gaussian(0, 1)

        def check_score(value):
            expected = (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
            require(math.isclose(value, expected), "closed-form Gaussian CRPS changed")
            return {"crps": value}

        return Stage(lambda: pa.score_case("crps", law, 0.0), check_score, {"cases": 1})
    if stage == "held_out":
        return Stage(assess, check_assessment, fixture)

    assessed = assess()
    artifact = assessed.export()
    if stage == "export":

        def check_export(value):
            require(fingerprint(value) == fingerprint(artifact), "assessment bytes changed")
            return {"bytes": len(bytes(value)), "sha256": fingerprint(value)}

        return Stage(assessed.export, check_export, fixture)
    expected = assessed.identity
    retained = ant.artifacts.artifact_identity(artifact)
    return Stage(
        lambda: pa.consume_predictive_assessment_artifact(
            artifact,
            expected,
            execution=execution,
            retained_identity=retained,
        ),
        check_assessment,
        dict(fixture, artifact_bytes=len(bytes(artifact))),
    )


def hawkes(stage, scale):
    from antecedent import Execution, events

    sys.path.insert(0, str(ROOT / "examples" / "python"))
    from event_driven_launch import CUTOFF, contract, synthetic_history, worlds

    execution = Execution(seed=11, threads=1)
    history = synthetic_history()
    paths = 256 * scale
    known = {"baseline": [0.4], "branching": [0.35], "decay": [1.0]}
    fixture = {
        "training_events": len(history["events"]),
        "types": 1,
        "paths": paths,
        "horizon_hours": 4,
        "max_events": 1024,
    }

    def prepare(request, *, source=None):
        return events.prepare(request, source=source, execution=execution)

    def execute(plan):
        return plan.execute(execution=execution)

    def forecast_request(source, n_paths):
        return {
            "operation": "forecast",
            "request": {
                "history": history,
                "forecast": {"start": CUTOFF, "end": CUTOFF + 4},
                "source": source,
                "paths": n_paths,
                "max_events": 1024,
                "seed": 403,
            },
        }

    def check_forecast(value, n_paths):
        report = value.report()
        found = value.paths()
        require(len(found) == n_paths, "forecast path count changed")
        require(
            all(CUTOFF <= event["time"] < CUTOFF + 4 for path in found for event in path),
            "forecast event fell outside its horizon",
        )
        return {
            "paths": len(found),
            "simulated_events": sum(map(len, found)),
            "scientific_unit": report.get("measurement", {}).get("unit"),
            "fit": report.get("fit"),
        }

    if stage == "likelihood":
        req = {"operation": "likelihood", "history": history, "parameters": known}
        plan = prepare(req)
        times = [event["time"] for event in history["events"]]
        previous, excitation = 0.0, 0.0
        expected = -0.4 * CUTOFF
        for time_at in times:
            excitation *= math.exp(previous - time_at)
            expected += math.log(0.4 + 0.35 * excitation) - 0.35 * (-math.expm1(time_at - CUTOFF))
            excitation += 1
            previous = time_at

        def check_likelihood(value):
            score = value.report()["log_likelihood"]
            require(
                math.isclose(score, expected, rel_tol=1e-12),
                "likelihood recursion changed",
            )
            return {
                "log_likelihood": score,
                "scientific_unit": (plan.unit_support() or {}).get("unit"),
            }

        return Stage(lambda: execute(plan), check_likelihood, dict(fixture, paths=0))

    declared = forecast_request({"kind": "declared", "parameters": known}, paths)
    fitted = forecast_request(
        {
            "kind": "fitted",
            "fit": {
                "decay": [1.0],
                "column_cap": 0.9,
                "iterations": 1600,
            },
        },
        1,
    )
    if stage == "forecast_prepare":

        def check_plan(plan):
            require(plan.inspect()["route"] == "EventProcess", "forecast route changed")
            return {"scientific_unit": (plan.unit_support() or {}).get("unit")}

        return Stage(lambda: prepare(declared), check_plan, fixture)
    if stage in {"fit_one_path", "declared_paths"}:
        request, n_paths = (fitted, 1) if stage == "fit_one_path" else (declared, paths)
        plan = prepare(request)

        def check(value):
            observed = check_forecast(value, n_paths)
            observed["scientific_unit"] = (plan.unit_support() or {}).get("unit")
            if stage == "fit_one_path":
                fit = observed["fit"]
                require(fit is not None, "forecast reported no fitted parameters")
                require(
                    all(math.isfinite(x) for x in fit["parameters"]["baseline"]),
                    "fitted intensity is non-finite",
                )
            return observed

        return Stage(
            lambda: execute(plan),
            check,
            dict(
                fixture,
                paths=n_paths,
                fitting_iteration_cap=1600 if stage == "fit_one_path" else 0,
            ),
        )

    law = execute(prepare(declared))
    scenario = worlds(CUTOFF)
    scenario["policy"]["paths"] = paths
    request = {"operation": "worlds", "worlds": scenario}
    if stage in {"paired_worlds_and_decision", "history_to_decision"}:
        request["contract"] = contract()
    plan = prepare(request, source=law)

    def check_worlds(value):
        report = value.report()
        require(
            bool(report["decision"]) == (stage != "paired_worlds"),
            "world decision scope changed",
        )
        require(report["grid"] is not None, "paired grid diagnostic missing")
        decision = report["decision"]
        choice = None
        if decision:
            choice = decision["verdict"].get("uniquely_optimal")
            require(choice == "hold", "paired-world decision changed")
            require(decision["n_draws"] == paths, "paired decision draw count changed")
        return {
            "choice": choice,
            "distribution_bytes": len(value.distribution()),
            "scientific_unit": (plan.unit_support() or {}).get("unit"),
            "grid": report["grid"],
        }

    def complete():
        law = execute(prepare(declared))
        return execute(prepare(request, source=law))

    run = complete if stage == "history_to_decision" else lambda: execute(plan)
    return Stage(run, check_worlds, dict(fixture, steps=16, worlds=2))


def survival(stage, scale):
    import antecedent as ant
    import numpy as np
    from antecedent.observation import IndependentGiven
    from antecedent.outcomes import require_success
    from antecedent.survival import CompetingRisksOutcome, KnownCensoringSurvival, SurvivalOutcome

    arm_rows = 128 * scale
    arm = np.repeat([0.0, 1.0], arm_rows)
    slot = np.tile(np.arange(arm_rows) % 8, 2)
    first = (slot == 0) | ((arm == 0) & (slot == 1))
    other = slot == 2
    duration = np.select([first, other], [1.0, 2.0], default=3.0)
    competing = stage.startswith("incidence")
    code = np.select([first, other], [1, 2 if competing else 1], default=0)
    delayed = stage.endswith("entry")
    weighted = stage.endswith("ipcw")
    data = {"duration": duration, "event": code, "arm": arm}
    if delayed:
        data["entry"] = np.where(slot >= 6, 1.5, 0.0)
    options = dict(
        tau=3.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        delayed_entry="entry" if delayed else None,
    )
    if weighted:
        p = np.tile([1.0, 0.8, 0.7, 0.6], (len(arm), 1))
        options["known_censoring"] = KnownCensoringSurvival.from_matrix((0.0, 1.0, 2.0, 3.0), p)
    query = (
        CompetingRisksOutcome("duration", "event", "arm", target_cause=1, **options)
        if competing
        else SurvivalOutcome("duration", "event", "arm", **options)
    )
    bootstrap = 399 if stage.endswith("band") else 299 if stage.endswith("interval") else 0
    run_options = dict(
        query=query,
        inference=ant.Frequentist(bootstrap=bootstrap),
        execution=ant.Execution(seed=17, threads=1),
    )
    fixture = {
        "rows_per_arm": arm_rows,
        "horizon": 3.0,
        "bootstrap": bootstrap,
        "endpoint": "cumulative_incidence" if competing else "rmst",
        "delayed_entry": delayed,
        "caller_supplied_weights": weighted,
    }

    def prepare():
        return ant.prepare(data, **run_options)

    def verify(outcome):
        estimate = require_success(outcome).survival
        risk_at_one = 0.75 if delayed else 1.0
        f0, f1 = 0.25, 0.125
        if competing:
            value = estimate.incidence_difference
            expected = (f1 - f0) / risk_at_one
        else:
            value = estimate.rmst_difference

            def mean(fraction):
                survival_at_one = 1.0 - fraction / risk_at_one
                return 1.0 + survival_at_one * (2.0 - 0.125 / (1.0 - fraction))

            expected = mean(f1) - mean(f0)
        require(math.isclose(value, expected, abs_tol=1e-10), "planted contrast changed")
        band = estimate.difference_band
        if bootstrap:
            require(estimate.bootstrap_replicates_ok == bootstrap, "incomplete subject bootstrap")
        require(bool(band) == stage.endswith("band"), "unexpected band status")
        return {
            "contrast": value,
            "replicates_ok": estimate.bootstrap_replicates_ok,
            "has_band": band is not None,
            "grid_points": len(estimate.times),
            "scientific_unit": outcome.measurement.unit,
        }

    if stage.endswith("prepare"):
        return Stage(prepare, lambda prepared: verify(ant.estimate(prepared)), fixture)
    if stage.endswith("complete"):
        return Stage(lambda: ant.analyze(data, **run_options), verify, fixture)
    prepared = prepare()
    if stage.endswith("export") or stage.endswith("consume"):
        outcome = ant.estimate(prepared)
        artifact = outcome.export()
        if stage.endswith("export"):

            def check_export(value):
                require(fingerprint(value) == fingerprint(artifact), "result bytes changed")
                return {"bytes": len(bytes(value)), "sha256": fingerprint(value)}

            return Stage(outcome.export, check_export, fixture)

        retained = ant.artifacts.artifact_identity(artifact)

        def consume():
            return ant.load(artifact, expected=artifact.expectation, retained_identity=retained)

        def check_consume(loaded):
            value = require_success(loaded)
            require(value.answer == outcome.answer, "restored survival answer changed")
            return {"bytes": len(bytes(artifact)), "artifact_identity": retained}

        return Stage(consume, check_consume, dict(fixture, bytes=len(bytes(artifact))))
    return Stage(lambda: ant.estimate(prepared), verify, fixture)


CASES = {
    "survival": (
        survival,
        (
            "rmst_prepare",
            "rmst_point",
            "rmst_complete",
            "rmst_entry",
            "rmst_ipcw",
            "rmst_interval",
            "rmst_band",
            "rmst_export",
            "rmst_consume",
            "incidence_point",
            "incidence_entry",
            "incidence_ipcw",
            "incidence_band",
        ),
    ),
    "transport": (
        transport,
        (
            "exact_prepare",
            "exact_prepared_execute",
            "exact_complete",
            "exact_export",
            "exact_verified_replay",
            "empirical_prepare",
            "empirical_point_prepared",
            "empirical_bootstrap_prepared",
            "empirical_point",
            "empirical_bootstrap",
        ),
    ),
    "decision": (
        decisions,
        (
            "draw_binding",
            "expected_utility",
            "threshold",
            "contract_compile",
            "compiled_execute",
            "study_to_decision",
            "quantile",
            "export",
            "verified_replay",
        ),
    ),
    "predictive": (
        predictive,
        ("gaussian_score", "held_out", "export", "verified_replay"),
    ),
    "hawkes": (
        hawkes,
        (
            "likelihood",
            "forecast_prepare",
            "fit_one_path",
            "declared_paths",
            "paired_worlds",
            "paired_worlds_and_decision",
            "history_to_decision",
        ),
    ),
}


def measure(case, name, scale, repeats, cases=CASES):
    build = cases[case][0]
    stage = build(name, scale)
    stage.check(
        stage.run()
    )  # One checked warmup. Memory since this point is still a high-water mark.
    samples = []
    for repeat in range(repeats):
        start = time.perf_counter_ns()
        value = stage.run()
        elapsed = time.perf_counter_ns() - start
        peak = peak_rss()
        samples.append(
            {
                "repeat": repeat,
                "elapsed_ns": elapsed,
                "peak_rss_bytes": peak,
                "check": stage.check(value),
            }
        )
        del value
    return {
        "case": case,
        "stage": name,
        "fixture": stage.fixture,
        "elapsed_median_ns": statistics.median(s["elapsed_ns"] for s in samples),
        "samples": samples,
    }


def main(cases=CASES, runner=__file__, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("case", choices=cases)
    parser.add_argument("--stage")
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    names = cases[args.case][1]
    if args.repeats < 1 or args.scale < 1 or args.scale > 16:
        parser.error("repeats must be positive and scale must be from 1 to 16")
    if args.stage is not None and args.stage not in names:
        parser.error(f"{args.case} stages: {', '.join(names)}")
    if args.worker:
        print(
            json.dumps(
                measure(args.case, args.stage, args.scale, args.repeats, cases),
                allow_nan=False,
            )
        )
        return
    if args.output is None:
        parser.error("--output is required")
    report = {"case": args.case, "scale": args.scale, "stages": [], "failures": []}
    for name in names if args.stage is None else (args.stage,):
        cmd = [
            sys.executable,
            runner,
            args.case,
            "--stage",
            name,
            "--scale",
            str(args.scale),
            "--repeats",
            str(args.repeats),
            "--worker",
        ]
        completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if completed.returncode:
            report["failures"].append({"stage": name, "stderr": completed.stderr})
            print(completed.stderr, file=sys.stderr)
        else:
            report["stages"].append(json.loads(completed.stdout))
            print(f"{args.case}/{name}", flush=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    require(not report["failures"], "some stage measurements failed")


if __name__ == "__main__":
    main()
