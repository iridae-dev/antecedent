"""Source-level integration assertions for the compiler-owned events workflow."""

import math

import pytest
from antecedent import events


def request() -> dict:
    return {
        "operation": "forecast",
        "request": {
            "history": {
                "catalog": ["mention"],
                "time_unit": "hour",
                "origin": "launch",
                "source": "news",
                "empty_origin": 0.0,
                "window": {"start": 0.0, "end": 1.0},
                "left": [],
                "events": [],
            },
            "forecast": {"start": 1.0, "end": 3.0},
            "source": {"kind": "fixture", "paths": [[{"time": 1.25, "kind": 0}], []]},
            "paths": 2,
            "max_events": 8,
            "seed": 33,
        },
    }


def test_event_forecast_replays_and_rejects_changed_path():
    declaration = request()
    result = events.prepare(declaration).execute()
    identity = result.report()["program"]
    assert events.replay(declaration, identity).paths() == result.paths()
    declaration["request"]["source"]["paths"][0][0]["time"] = 1.5
    with pytest.raises(ValueError, match="replay program identity changed"):
        events.replay(declaration, identity)


def test_off_grid_event_path_composes_with_existing_distribution():
    law = events.prepare(request()).execute()
    worlds = {
        "system": {
            "variables": ["load"],
            "inputs": [
                {
                    "name": "pressure",
                    "interpolation": "piecewise_constant",
                    "times": [1.0],
                    "values": [0.0],
                    "envelope": [0.0, 10.0],
                }
            ],
            "drift": [{"op": "variable", "variable": 1}],
            "diffusion": [{"expression": {"op": "constant", "value": 0.0}, "square_root": False}],
        },
        "population": "launch",
        "horizon": 2,
        "time_unit": "hour",
        "origin": "launch",
        "policy": {
            "start": 1.0,
            "step": 1.0,
            "steps": 2,
            "scheme": "euler_maruyama",
            "paths": 2,
            "seed": 8,
        },
        "initial": [0.0],
        "worlds": [],
        "bindings": [{"kind": 0, "input": "pressure", "magnitude": 1.0, "decay": 1.0}],
        "outputs": [
            {
                "state": "load",
                "world": "baseline",
                "variable_id": "launch.load",
                "units": "score",
                "functional": {"kind": "maximum"},
            }
        ],
    }
    result = events.prepare({"operation": "worlds", "worlds": worlds}, source=law).execute()
    assert isinstance(result.distribution(), bytes)
    assert result.report()["event_meaning"] == "fixture"
    expected_coarse = math.exp(-0.75)
    expected_refined = 0.5 * (math.exp(-0.25) + math.exp(-0.75) + math.exp(-1.25))
    assert result.report()["grid"][0]["mean"] == pytest.approx(
        (expected_coarse - expected_refined) / 2.0
    )


def test_horizon_offspring_is_not_the_lifetime_mass_or_the_discounted_resolvent():
    horizon = 2.0
    alpha = 0.4
    report = (
        events.prepare(
            {
                "operation": "offspring",
                "parameters": {"baseline": [0.5], "branching": [alpha], "decay": [1.0]},
                "source": 0,
                "horizon": horizon,
            }
        )
        .execute()
        .report()
    )
    direct = alpha * (1.0 - math.exp(-horizon))
    lifetime = alpha / (1.0 - alpha)
    exact = lifetime * (1.0 - math.exp(-(1.0 - alpha) * horizon))
    discounted = direct / (1.0 - direct)
    assert report["direct"][0] == pytest.approx(direct)
    assert report["lifetime_descendants"][0] == pytest.approx(lifetime)
    assert report["horizon_descendants"][0] == pytest.approx(exact)
    assert abs(report["horizon_descendants"][0] - discounted) > 1e-3


def test_excitation_and_marked_plans_run_under_their_own_units():
    offspring = events.prepare(
        {
            "operation": "offspring",
            "parameters": {"baseline": [0.5], "branching": [0.4], "decay": [1.0]},
            "source": 0,
            "horizon": 1.0,
        }
    )
    assert offspring.unit_support()["unit"] == "structural.hawkes_excitation"
    assert offspring.inspect()["route"] == "HawkesExcitation"
    marked = events.prepare(
        {
            "operation": "marked_likelihood",
            "history": {
                "time_unit": "hour",
                "origin": "origin",
                "source": "log",
                "empty_origin": 0.0,
                "window": {"start": 0.0, "end": 1.0},
                "left": [],
                "events": [{"time": 0.5, "prototype": 0}],
                "prototypes": [{"source": [1.0], "target": [1.0], "mass": 1.0}],
            },
            "parameters": {"baseline": [1.0], "excitation": [0.2], "decay": [1.0]},
        }
    )
    assert marked.unit_support()["unit"] == "structural.marked_event_process"


def _pair_history() -> dict:
    return {
        "catalog": ["release", "activity"],
        "time_unit": "hour",
        "origin": "launch",
        "source": "log",
        "empty_origin": 0.0,
        "window": {"start": 0.0, "end": 1.0},
        "left": [],
        "events": [
            {"time": 0.10, "kind": 0},
            {"time": 0.16, "kind": 1},
            {"time": 0.22, "kind": 1},
            {"time": 0.50, "kind": 0},
            {"time": 0.56, "kind": 1},
            {"time": 0.62, "kind": 1},
            {"time": 0.80, "kind": 0},
            {"time": 0.86, "kind": 1},
            {"time": 0.92, "kind": 1},
        ],
    }


def _provenance() -> dict[str, str]:
    digest = "01" * 32
    return {
        "method": "pc",
        "inference": "frequentist",
        "discovered_class": "dag",
        "query": digest,
        "search_bounds": "alpha=0.05;max_cond_size=1;max_lag=1;schedule=none",
        "data_snapshot": "02" * 32,
        "program": "03" * 32,
        "claim": "04" * 32,
        "review": "accepted",
        "resolved_marks": "0",
    }


def test_excluded_shock_returns_a_lag_query_without_an_excitation_coefficient():
    report = (
        events.prepare(
            {
                "operation": "shock",
                "history": _pair_history(),
                "feature": {"knots": [0.0, 0.4], "values": [0.0, 1.0]},
                "source": 0,
                "target": 1,
                "horizon": 1.0,
                "instrument": "launch_window",
            }
        )
        .execute()
        .report()
    )
    assert report == {
        "exposure": "release",
        "outcome": "activity",
        "horizon": 1.0,
        "instrument": "launch_window",
    }


def _question() -> dict:
    return {
        "operation": "excitation_question",
        "challenge": {
            "history": _pair_history(),
            "fit": {
                "decay": [0.4, 1.7, 1.0, 0.3],
                "column_cap": 0.9,
                "iterations": 800,
            },
            "alternative": {"knots": [0.0, 0.4], "values": [0.0, 1.0]},
            "source": 0,
            "target": 1,
            "horizon": 1.0,
            "tolerance": 0.05,
        },
        "bridge": {
            "source": {
                "variable_id": "edge.release_to_activity",
                "variable_name": "direct offspring",
                "units": "count",
                "population_id": "observed_stream",
                "regime_id": "observational",
                "horizon": 1,
                "functional_id": "direct_offspring",
            },
            "target": {
                "variable_id": "edge.release_to_activity",
                "variable_name": "direct offspring",
                "units": "count",
                "population_id": "observed_stream",
                "regime_id": "do_one_release",
                "horizon": 1,
                "functional_id": "direct_offspring",
            },
            "slope": 2.0,
            "intercept": 0.0,
            "statement": "one added event yields this direct mass under the declared kernel",
        },
        "action": {"kind": "now"},
        "draw": {
            "release": 0.0,
            "window_end": 2.0,
            "paths": 1,
            "max_events": 4,
            "seed": 7,
        },
    }


def test_excitation_question_uses_the_discovery_provenance():
    from antecedent import Dag

    question = _question()
    with pytest.raises(ValueError, match="discovered graph"):
        events.prepare(question)
    graph = Dag.from_edges(["release", "activity"], [("release", "activity")])
    plan = events.prepare(question, graph=graph, provenance=_provenance())
    evidence = plan.inspect()["evidence"]
    assert isinstance(evidence, str) and len(evidence) == 64
    report = plan.execute().report()
    assert report["accepted"] is False
    assert report["reading"]["status"] == "withheld"
    assert report["reading"]["reason"] == "immigrant-alternative fit is weakly identified"
    assert "bridged_direct" not in report


def _relations(structure: dict) -> list[tuple[bool, bool]]:
    return sorted(
        (member["relation"]["forward"], member["relation"]["reverse"])
        for member in structure["members"]
    )


def test_excitation_question_reads_every_structure_form():
    from antecedent import Cpdag, Dag, _native

    names = ["release", "activity"]
    question = _question()

    # A class: both orientations of the unoriented pair are identified members.
    cpdag = Cpdag.from_edges(names, [("release", "activity", "undirected")])
    plan = events.prepare(question, graph=cpdag, provenance=_provenance())
    structure = plan.inspect()["structure"]
    assert structure["form"] == "graph"
    assert _relations(structure) == [(False, True), (True, False)]
    assert all(member["status"] == "identified" for member in structure["members"])
    assert structure["weighted"] is False

    # A weighted candidate list cites its own identity as the evidence.
    candidates = [
        Dag.from_edges(names, [("release", "activity")]),
        Dag.from_edges(names, [("activity", "release")]),
    ]
    plan = events.prepare(question, graph=candidates, weights=[1.0, 3.0])
    inspected = plan.inspect()
    assert inspected["structure"]["form"] == "candidates"
    assert [m["weight"] for m in inspected["structure"]["members"]] == [0.25, 0.75]
    assert inspected["evidence"] == inspected["structure"]["identity"]

    # A posterior reads its atoms (release -> activity is bit 0, the reverse bit 1).
    posterior = _native.GraphPosterior.from_atoms(names, [0.7, 0.3], [1, 2])
    structure = events.prepare(question, graph=posterior).inspect()["structure"]
    assert structure["form"] == "posterior"
    assert [m["weight"] for m in structure["members"]] == pytest.approx([0.7, 0.3])

    # A cyclic declaration is one feedback member, read as lags and identified.
    cyclic = {
        "names": names,
        "directed": [["release", "activity"], ["activity", "release"]],
        "io_scm": True,
        "scc_product_density": True,
    }
    structure = events.prepare(question, graph=cyclic).inspect()["structure"]
    assert structure["form"] == "cyclic"
    assert structure["cyclic_reading"] == "lagged"
    assert _relations(structure) == [(True, True)]
    assert structure["members"][0]["status"] == "identified"

    with pytest.raises(ValueError, match="weights"):
        events.prepare(question, graph=cpdag, provenance=_provenance(), weights=[1.0])
    # The fixture's reading is withheld, so no member reading is produced.
    assert events.prepare(question, graph=cyclic).execute().report()["accepted"] is False


def event_question(seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    q = _question()
    challenge = q["challenge"]
    h = challenge["history"]
    h["window"]["end"] = 200.0
    roots = rng.uniform(0, 200, rng.poisson(80))
    responses = rng.uniform(0, 200, rng.poisson(60)).tolist()
    for t in roots:
        responses.extend(t + rng.exponential(size=rng.poisson(0.5)))
    rows = [(float(t), 0) for t in roots] + [(float(t), 1) for t in responses if t < 200]
    h["events"] = [{"time": t, "kind": k} for t, k in sorted(rows)]
    challenge["fit"].update(decay=[1.0] * 4, iterations=2000)
    challenge["alternative"]["knots"] = [0.0, 100.0]
    challenge["tolerance"] = 1.0
    q["draw"].update(release=200.0, window_end=202.0, paths=32, max_events=500)
    return q


@pytest.mark.parametrize("marked", [False, True])
def test_staged_bridge_retains_the_fitted_kernel_and_repeats_release_draws(marked):
    import json

    from antecedent import Dag

    q = marked_question() if marked else event_question()
    names = ["prototype-0", "prototype-1"] if marked else ["release", "activity"]
    graph = Dag.from_edges(names, [tuple(names)])
    declared = {"graph": graph, "provenance": _provenance()}
    original = events.prepare(q, **declared).execute()
    expected = original.report()["operation"]
    assert expected["accepted"]
    retained = events.prepare(
        {
            "operation": "marked_challenge" if marked else "challenge",
            "request": q["challenge"],
            "retain_kernel": True,
        }
    ).run()
    assert retained.report() == expected["reading"]
    plan = events.prepare(
        {"operation": "excitation_bridge", "bridge": q["bridge"]}, source=retained, **declared
    )
    assert plan.inspect()["evidence"] == events.prepare(q, **declared).inspect()["evidence"]
    accepted = plan.run()
    assert accepted.report() == {k: v for k, v in expected.items() if k != "reading"}
    declaration = {
        "operation": "marked_release_law" if marked else "release_law",
        "history": q["challenge"]["history"],
        "draw": q["draw"],
        "action": q["action"],
    }
    law = events.prepare(declaration, source=accepted)
    q["challenge"]["history"]["events"].clear()
    first = law.run()
    second = law.run()
    assert first.report() == second.report()
    assert json.dumps(first.paths(), sort_keys=True) == json.dumps(original.paths(), sort_keys=True)
    assert first.paths() == second.paths()


def test_a_withheld_challenge_cannot_supply_a_release_law():
    from antecedent import Dag

    q = _question()
    graph = Dag.from_edges(["release", "activity"], [("release", "activity")])
    retained = events.prepare(
        {"operation": "challenge", "request": q["challenge"], "retain_kernel": True}
    ).run()
    assert retained.report()["status"] == "withheld"
    plan = events.prepare(
        {"operation": "excitation_bridge", "bridge": q["bridge"]},
        source=retained,
        graph=graph,
        provenance=_provenance(),
    )
    with pytest.raises(events.EventRefusal):
        plan.run()
    with pytest.raises(ValueError, match="only a source for an excitation bridge"):
        events.prepare(
            {"operation": "release_law", "history": q["challenge"]["history"], "draw": q["draw"]},
            source=retained,
        )


def test_marked_draw_does_not_publish_a_catalog_law():
    declaration = {
        "operation": "marked_draw",
        "history": {
            "time_unit": "hour",
            "origin": "origin",
            "source": "log",
            "empty_origin": 0.0,
            "window": {"start": 0.0, "end": 1.0},
            "left": [],
            "events": [{"time": 0.5, "prototype": 0}],
            "prototypes": [{"source": [1.0], "target": [1.0], "mass": 1.0}],
        },
        "parameters": {"baseline": [1.0], "excitation": [0.2], "decay": [1.0]},
        "window": {"start": 1.0, "end": 3.0},
        "paths": 20,
        "max_events": 100,
        "seed": 91,
    }
    plan = events.prepare(declaration)
    assert plan.unit_support()["unit"] == "structural.marked_event_process"
    first = plan.run()
    assert first.paths() == plan.run().paths()
    assert len(first.paths()) == 20 and any(first.paths())
    assert all(e["prototype"] == 0 and 1 <= e["time"] < 3 for path in first.paths() for e in path)
    with pytest.raises(ValueError, match="does not retain an event law"):
        events.prepare(request(), source=first)


def marked_question(seed=0):
    q = event_question(seed)
    q["operation"] = "marked_excitation_question"
    history = q["challenge"]["history"]
    del history["catalog"]
    history["prototypes"] = [
        {"source": coordinate, "target": coordinate, "mass": 1.0}
        for coordinate in ([1.0, 0.0], [0.0, 1.0])
    ]
    for arrival in history["events"]:
        arrival["prototype"] = arrival.pop("kind")
    q["challenge"]["fit"] = {"decay": [1.0, 1.0], "reproduction_cap": 0.9, "iterations": 2000}
    return q
