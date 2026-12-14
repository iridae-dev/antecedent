#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Time selected top-level operations in the actual 3.2.0 tutorial programs."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from workflows import peak_rss, require

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Stage:
    name: str
    first: str
    after: str | None = None  # The first statement outside a multi-statement stage.


CASES = {
    "application_component": (
        Stage("build_request_and_input", "data = make_data()"),
        Stage("compile_study", "study = prepare_request(observed_request(data))"),
        Stage("inspect_prepared_plan", "plan = read_plan(study)"),
        Stage("execute_and_read_claim", "response, outcome = execute(study)"),
        Stage("apply_host_policy", "decision = decide(response, policy)"),
        Stage(
            "compile_unidentified_request",
            "refused_study = prepare_request(confounded_request(data))",
        ),
        Stage("read_typed_refusal", "refused, refused_outcome = execute(refused_study)"),
        Stage("rebind_changed_data", "branch = ant.rebind(study, data=changed)"),
        Stage("execute_branch", "branch_response, _ = execute(branch)"),
        Stage("export_result", "artifact = outcome.export()"),
        Stage("verify_artifact_as_consumer", "loaded = consume(bytes(artifact), retained)"),
    ),
    "beyond_marketing_mix": (
        Stage("simulate_market_panel", "groups, scenarios = simulate()"),
        Stage("prepare_joint_panel", "prepared = jp.prepare("),
        Stage(
            "fit_joint_panel_posterior",
            "fitted = require_success(prepared.estimate(execution=EXECUTION))",
        ),
        Stage("materialize_fitted_report", "report = fitted.report()"),
        Stage("retarget_and_rank_three_programs", "for name, levels in PROGRAMS.items():"),
        Stage("condition_on_geo_experiment", "updated = result.condition_experiment("),
        Stage("materialize_updated_report", "posterior = updated.report(ledger)"),
        Stage("evaluate_updated_decision", "chosen = updated.decide(contract, ledger)"),
        Stage("rank_next_studies", "ranking = updated.rank_next_samples("),
        Stage(
            "export_fitted_artifact", "fitted_artifact = bytes(result.export(execution=EXECUTION))"
        ),
        Stage(
            "export_updated_artifact",
            "updated_artifact = bytes(updated.export(ledger, execution=EXECUTION))",
        ),
        Stage(
            "verify_current_artifact",
            "updated.verify_current(updated_artifact, ledger, execution=EXECUTION)",
        ),
        Stage("replay_historical_fit", "replay = require_success("),
    ),
    "experiment_to_next_study": (
        Stage("prepare_randomized_arms", "prepared = jp.prepare_native_joint_design("),
        Stage("estimate_retained_response", "result = require_success("),
        Stage("materialize_retained_report", "prior = result.report()"),
        Stage(
            "declare_bridge_and_evidence",
            'target = result.experiment_quantity(coefficients=COEFFICIENTS, outcome_units="outcome_unit")',
            "OBSERVED = prior_contrast + 0.3",
        ),
        Stage("condition_on_new_experiment", "updated = result.condition_experiment("),
        Stage("materialize_updated_report", "report = updated.report(ledger)"),
        Stage("evaluate_updated_decision", "outcome = updated.decide(contract, ledger)"),
        Stage("rank_next_studies", "ranking = updated.rank_next_samples("),
        Stage(
            "check_against_independent_quadrature",
            "reference, quadrature_error = study_value(math.sqrt(FUTURE_VARIANCE / 4))",
        ),
    ),
    "joint_intervention_program": (
        Stage("read_csv_fixture", 'rows = read_rows("randomized_interaction.csv")'),
        Stage("prepare_joint_program", "prepared = prepare(rows, draws=100, fitted=True)"),
        Stage(
            "fit_joint_point_and_100_draws",
            "result = require_success(prepared.estimate(execution=Execution(seed=SEED)))",
        ),
        Stage("materialize_fitted_report", "report = result.report()"),
        Stage(
            "read_shared_draw_contrast",
            'contrast = result.scheduled_contrast("terminal_mean", level=0.95)',
        ),
        Stage(
            "check_weekly_assignment",
            "per_week = prepare(rows, assignment=weekly_assignment(rows), exogenous_context=True).inspect()",
        ),
        Stage("read_whole_program_csv", 'experiment = read_rows("whole_program_interaction.csv")'),
        Stage("check_whole_program_assignment", "randomized = prepare("),
        Stage(
            "export_fitted_artifact",
            "exported = bytes(result.export(execution=Execution(seed=SEED)))",
        ),
        Stage("verify_historical_replay", "replay = require_success("),
    ),
    "observational_study": (
        Stage("choose_input_and_generate_fixture", "raw = real_raw()", "data = design(raw)"),
        Stage("encode_covariates", "data = design(raw)"),
        Stage("prepare_complete_case_study", "study = ant.prepare("),
        Stage(
            "weighted_ate_with_bootstrap",
            "result = ant.outcomes.require_success(ant.estimate(study))",
        ),
        Stage("estimate_among_treated", "among_quitters = ant.outcomes.require_success("),
        Stage("estimate_aipw", "aipw = ant.outcomes.require_success("),
        Stage("estimate_regression", "regression = ant.outcomes.require_success("),
        Stage("estimate_after_imputing", "imputed = ant.outcomes.require_success("),
        Stage("evalue", 'sens = v.sensitivity_range(result, "evalue")'),
    ),
    "programmable_policies": (
        Stage("generate_training_rows_and_fit_gcm", "model = fit_model(23)"),
        Stage(
            "sample_static_assigned_policy",
            'assigned = sample_policy(model, [assign("price", 10)], 128, execution=EXECUTION)',
        ),
        Stage("inspect_policy_support", "support = policy_support(model, [conditional])"),
        Stage(
            "evaluate_paired_counterfactuals_and_oracle",
            "for strategy, program in policies.items():",
        ),
        Stage("forecast_adaptive_trajectory", "forecast = sample_temporal_policy("),
        Stage("forecast_same_seed", "repeated = sample_temporal_policy("),
        Stage("encode_program", 'artifact = encode_policy_program(NAMES, policies["adaptive"])'),
        Stage(
            "verify_program",
            "verified = consume_policy_program(artifact, expected_identity=identity, supplied=NAMES)",
        ),
        Stage("counterfactual_with_replayed_program", "replay = columns(", "changed = [*policies"),
        Stage("compile_reusable_policy", "prepared = prepare_policy(model, [conditional])"),
        Stage("refit_and_rebind_policy", "rebound = prepared.rebind(fit_model(24))"),
        Stage("batch_callback_and_roundtrip", "callback = callback_example(model, conditional)"),
    ),
    "replay_and_current_decisions": (
        Stage(
            "fit_and_link_mixed_evidence",
            "workflow = md.run_mixed_decision(md.Dependence.independent(), execution=Execution(seed=SEED))",
        ),
        Stage("utility_only_reuse", "receipt = workflow.utility_only(2.0)"),
        Stage("export_decision", "exported = workflow.export_decision()"),
        Stage(
            "load_historical_decision",
            "loaded = workflow.load(exported.artifact, exported.identity)",
        ),
        Stage(
            "recompute_historical_decision",
            "replayed = md.replay_decision(exported.artifact, exported.identity, execution=Execution(seed=SEED))",
        ),
        Stage("withdraw_cluster_and_verify_standing", "verification = workflow.withdraw_cluster()"),
    ),
    "research_from_day_zero": (
        Stage("plan_study", "plan, protocol, variants = plan_study()"),
        Stage("generate_pilot", "rows, assigned, pause, ids = generate_study(plan.units, 17)"),
        Stage(
            "estimate_pilot",
            "pilot_outcome, pilot, pilot_fit = analyze(rows, assigned, pause, ids)",
        ),
        Stage("estimate_time_cost", "time_outcome = ant.analyze("),
        Stage("estimate_correct_advice_effect", "correct_outcome = ant.analyze("),
        Stage("identify_followups", "checked, mechanism = identification_followups(plan.units)"),
        Stage("rank_followup_studies", "ranking = rank_followups(pilot_source)"),
        Stage(
            "generate_factorial_followup",
            "follow_rows, content, pause, follow_ids = generate_study(",
        ),
        Stage("estimate_factorial_followup", "follow_outcome, follow, follow_fit = analyze("),
        Stage("audit_claims", "audit = ["),
        Stage(
            "collect_bibliography",
            'references = bibliography(analyses, capability_provenance("planning.choice_study_ranking"))',
        ),
        Stage("export_pilot", "artifact = pilot_outcome.export()"),
        Stage("replay_pilot", "replayed = ant.load(artifact, expected=artifact.expectation)"),
        Stage("export_factorial_followup", "follow_artifact = follow_outcome.export()"),
    ),
    "when_assumptions_change": (
        Stage("learn_january_graph", "discovered = disc.discover("),
        Stage(
            "review_pending_edge",
            'accepted = discovered.review({("price", "support"): ("tail", "arrow")})',
        ),
        Stage("prepare_january", "study = ant.prepare(january, graph=accepted, **ESTIMATE)"),
        Stage("estimate_january", "first = require_success(ant.estimate(study))"),
        Stage(
            "rebind_and_estimate_april",
            "rerun = require_success(ant.estimate(ant.rebind(study, data=april)))",
        ),
        Stage(
            "check_april_for_staleness",
            "stale = require_success(drift.staleness(study, april, policy=policy))",
        ),
        Stage("falsify_graph_on_april", "checked = falsify(april, GRAPH)"),
        Stage("bootstrap_january_graph", 'january_rate = joined(january, "engagement", "support")'),
        Stage("bootstrap_april_graph", 'april_rate = joined(april, "engagement", "support")'),
        Stage(
            "rediscover_with_hidden_confounding",
            "before, after = fci.run(january, execution=EXEC), fci.run(april, execution=EXEC)",
        ),
        Stage("compare_structural_readings", "answers = {}", "hidden_cause = ant.Admg.from_edges("),
        Stage("build_evidence_repair_plan", "described = ant.analyze("),
    ),
}


def instrument(source: str, path: Path, stages: tuple[Stage, ...]):
    tree = ast.parse(source, filename=str(path))
    lines = source.splitlines()

    def find(marker: str, after=0) -> int:
        found = [
            i
            for i, node in enumerate(tree.body)
            if i >= after and lines[node.lineno - 1].startswith(marker)
        ]
        require(
            len(found) == 1,
            f"{path.name}: expected one top-level statement for {marker!r}, found {len(found)}",
        )
        return found[0]

    spans = []
    for stage in stages:
        start = find(stage.first)
        end = find(stage.after, start + 1) if stage.after else start + 1
        spans.append((start, end, stage.name))

    body = []
    cursor = 0
    for start, end, name in sorted(spans):
        require(start >= cursor, f"{path.name}: overlapping stage {name}")
        body.extend(tree.body[cursor:start])
        context = ast.Call(
            func=ast.Name(id="_perf_measure", ctx=ast.Load()),
            args=[ast.Constant(name)],
            keywords=[],
        )
        block = ast.With(items=[ast.withitem(context_expr=context)], body=tree.body[start:end])
        body.append(ast.copy_location(block, tree.body[start]))
        cursor = end
    tree.body = body + tree.body[cursor:]
    return compile(
        ast.fix_missing_locations(tree), str(path), "exec", dont_inherit=True, optimize=0
    )


class Measurements:
    def __init__(self, mode: str):
        self.mode = mode
        self.stages = {}
        self.heap_peak = 0

    @contextmanager
    def stage(self, name):
        if self.mode == "time":
            started = time.perf_counter_ns()
            yield
            self.stages[name] = {"elapsed_ns": time.perf_counter_ns() - started}
        else:
            before, peak = tracemalloc.get_traced_memory()
            self.heap_peak = max(self.heap_peak, peak)
            tracemalloc.reset_peak()
            yield
            after, peak = tracemalloc.get_traced_memory()
            self.heap_peak = max(self.heap_peak, peak)
            self.stages[name] = {
                "traced_live_before_bytes": before,
                "traced_live_after_bytes": after,
                "traced_peak_increase_bytes": peak - before,
            }


def scientific_checks(case, v):
    if case == "application_component":
        outcome = v["outcome"].value
        return {
            "rows": len(v["data"]["reminder"]),
            "response": v["response"]["value"],
            "branch_response": v["branch_response"]["value"],
            "refusal": v["refused"]["refusal"]["reason_code"],
            "artifact_bytes": len(bytes(v["artifact"])),
            "native_wall_ns": outcome.performance.wall_time_ns,
            "native_stages_ns": dict(outcome.performance.stage_timings or {}),
        }
    if case == "beyond_marketing_mix":
        s = v["summary"]
        return {
            "groups": len(v["groups"]),
            "horizon": v["HORIZON"],
            "posterior_draws": len(v["contrasts"]),
            "fits": s["reuse_receipt"],
            "program": s["selected_program"],
            "next_study": s["next_studies"][0]["id"],
            "fitted_bytes": len(v["fitted_artifact"]),
            "updated_bytes": len(v["updated_artifact"]),
        }
    if case == "experiment_to_next_study":
        return {
            "draws": len(v["draws"]),
            "prior_contrast": v["prior_contrast"],
            "updated_contrast": v["posterior_contrast"],
            "choice": v["outcome"]["verdict"],
            "next_study": v["ranking"][0]["id"],
        }
    if case == "joint_intervention_program":
        return {
            "rows": len(v["rows"]),
            "experimental_rows": len(v["experiment"]),
            "draws": len(v["complete"]),
            "effect": v["contrast"]["point"],
            "fits": v["report"]["fits_performed"],
            "artifact_bytes": len(v["exported"]),
        }
    if case == "observational_study":
        missing = v["missing"].accounting
        result = v["result"]
        return {
            "real_data": v["real"],
            "rows": missing.rows_total,
            "rows_kept": missing.rows_kept,
            "effect": v["effect"],
            "evalue": v["sens"].range.break_even,
            "native_wall_ns": result.performance.wall_time_ns,
            "native_stages_ns": dict(result.performance.stage_timings or {}),
        }
    if case == "programmable_policies":
        return {
            "stores": v["STORES"],
            "steps": v["WEEKS"],
            "worlds": len(v["results"]),
            "artifact_bytes": len(v["artifact"]),
            "program_compilations": v["rebound"].program_compilations,
            "model_bindings": v["rebound"].model_bindings,
        }
    if case == "replay_and_current_decisions":
        return {
            "cluster_routes": v["routes"].cluster_trials,
            "temporal_routes": v["routes"].temporal_means,
            "mean": v["after"].mean,
            "artifact_bytes": len(v["exported"].artifact),
            "current_authority_after_withdrawal": v["verification"]
            .classify("decision")
            .authority_retained,
        }
    if case == "research_from_day_zero":
        return {
            "pilot_participants": v["plan"].units,
            "followup_participants": v["ranking"].best.sample_size,
            "pilot_effect": v["pilot_fit"].effect,
            "cited_references": len(v["references"]),
            "pilot_artifact_bytes": len(bytes(v["artifact"])),
            "followup_artifact_bytes": len(bytes(v["follow_artifact"])),
        }
    return {
        "rows_per_snapshot": v["ROWS"],
        "before": v["first"].answer.value,
        "after": v["rerun"].answer.value,
        "recommendation": v["stale"].recommendation,
        "best_repair": list(v["plan"].best.labels),
        "january_edge_frequency": v["january_rate"],
        "april_edge_frequency": v["april_rate"],
    }


def worker(case, mode):
    # Preload the shared engine and NumPy as a service would. Tutorial-specific imports stay timed.
    import antecedent  # noqa: F401
    import numpy  # noqa: F401

    path = ROOT / "examples" / "python" / f"{case}.py"
    source = path.read_text(encoding="utf-8")
    program = instrument(source, path, CASES[case])
    measurements = Measurements(mode)
    module = ModuleType("_antecedent_benchmark_tutorial")
    module.__file__ = str(path)
    namespace = vars(module)
    namespace["_perf_measure"] = measurements.stage
    namespace["print"] = lambda *args, **kwargs: None
    sys.modules[module.__name__] = module
    sys.path.insert(0, str(path.parent))

    if mode == "heap":
        tracemalloc.start(1)
    start = time.perf_counter_ns()
    exec(program, namespace)
    total = time.perf_counter_ns() - start
    rss = peak_rss()
    result = {
        "mode": mode,
        "peak_process_rss_bytes": rss,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "stages": measurements.stages,
    }
    if mode == "time":
        result["workflow_ns"] = total
    else:
        _, last_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        result["peak_traced_workflow_bytes"] = max(last_peak, measurements.heap_peak)
    require(set(measurements.stages) == {s.name for s in CASES[case]}, "benchmark skipped a stage")
    result["checks"] = scientific_checks(case, namespace)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*CASES, "all"))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--heap-repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("time", "heap"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.case, args.worker), allow_nan=False))
        return
    if args.output is None or args.repeats < 1 or args.heap_repeats < 0:
        parser.error("--output is required, with positive --repeats and nonnegative --heap-repeats")
    report = {}
    with TemporaryDirectory(prefix="antecedent-tutorial-data-") as directory:
        # Force the observational tutorial's versioned synthetic fallback without fetching or
        # depending on a user's local data cache.
        env = dict(os.environ, ANTECEDENT_DATA="offline", ANTECEDENT_DATA_DIR=directory)
        for case in CASES if args.case == "all" else (args.case,):
            repeats = [("time", args.repeats), ("heap", args.heap_repeats)]
            samples = []
            for mode, count in repeats:
                for _ in range(count):
                    call = [sys.executable, __file__, case, "--worker", mode]
                    result = subprocess.run(
                        call, cwd=ROOT, env=env, capture_output=True, text=True, check=False
                    )
                    if result.returncode:
                        raise RuntimeError(f"{case} {mode} failed:\n{result.stderr}")
                    samples.append(json.loads(result.stdout))
                    print(
                        f"{case} {mode} {sum(s['mode'] == mode for s in samples)}/{count}",
                        flush=True,
                    )
            report[case] = samples
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
