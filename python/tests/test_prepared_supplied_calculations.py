"""Checked publication on supplied structures and randomized trial arms."""

from __future__ import annotations

import math
from dataclasses import replace
from struct import pack

import numpy as np
import pytest
from antecedent import Execution
from antecedent import experiment as exp
from antecedent import selective_discovery as sd
from antecedent.errors import CausalCancelledError, CausalError, CausalValueError

from test_prepared_diagnostics_and_discovery import _cancelled
from test_randomized_quantile import _data
from test_sample_split_analysis import CONTRACT, table


def quantile_bits(result):
    fields = [
        result.tau,
        result.difference,
        result.control_quantile,
        result.treated_quantile,
        *result.densities,
        result.se,
        *result.interval_95,
        *result.influence,
        *result.thresholds,
    ]
    return pack(f"2Q{len(fields)}d", result.n_control, result.n_treated, *fields)


def test_declared_grid_preserves_the_hand_derived_quantile_and_influence() -> None:
    data = _data()
    treated = [bool(t) for t in data["t"]]
    grid = list(range(3, 21))
    plan = exp.prepare_randomized_quantile_on_grid(data["y"], treated, thresholds=grid, tau=0.5)
    result = plan.run()
    assert result.n_control == result.n_treated == 20
    assert (result.control_quantile, result.treated_quantile, result.difference) == (10, 12, 2)
    assert result.thresholds == grid
    assert result.densities == pytest.approx((1 / 19, 1 / 19), abs=1e-12)
    assert result.se == pytest.approx(19 / math.sqrt(39), abs=1e-12)
    assert result.influence == pytest.approx([19] * 10 + [-19] * 20 + [19] * 10, abs=1e-12)
    data["y"].clear()
    treated.clear()
    grid.clear()
    with pytest.raises(CausalCancelledError):
        plan.run(execution=_cancelled())
    assert quantile_bits(plan.run(execution=Execution(threads=1))) == quantile_bits(result)


def test_declared_grid_rejects_nonboolean_arms_and_unordered_thresholds() -> None:
    data = _data()
    with pytest.raises(CausalValueError, match="boolean"):
        exp.prepare_randomized_quantile_on_grid(
            data["y"], data["t"], thresholds=[4, 8, 12], tau=0.5
        )
    with pytest.raises(CausalError):
        exp.prepare_randomized_quantile_on_grid(
            data["y"], [bool(t) for t in data["t"]], thresholds=[12, 8, 4], tau=0.5
        ).run()


def stability_bits(result):
    def pair(edge):
        return edge.source, edge.source_lag, edge.target, edge.target_lag

    def marked(edge):
        return pair(edge), edge.at_source, edge.at_target

    return (
        result.variable_names,
        result.structure_class,
        result.replicates_requested,
        result.replicates_succeeded,
        result.replicates_failed,
        result.reference_frequency.hex(),
        tuple(map(marked, result.reference_edges)),
        [
            (
                pair(e),
                e.frequency.hex(),
                e.in_reference,
                [(m.at_source, m.at_target, m.frequency.hex()) for m in e.marks],
            )
            for e in result.edges
        ],
        [(s.frequency.hex(), s.count, tuple(map(marked, s.edges))) for s in result.structures],
    )


def test_stability_keeps_supplied_outcomes_failed_mass_and_labels() -> None:
    sessions = [sd.SelectiveDiscovery("static") for _ in range(4)]
    for seed, session in enumerate(sessions, 1):
        session.run(CONTRACT, table(seed))
    plan = sd.prepare_stability_frequencies(sessions[0], sessions[1:], requested=5)
    result = plan.run()
    assert (result.replicates_requested, result.replicates_succeeded, result.replicates_failed) == (
        5,
        3,
        2,
    )
    assert sum(s.count for s in result.structures) == 3
    assert result.variable_names == CONTRACT.variables
    rng = np.random.default_rng(16)
    changed = {name: rng.normal(size=500) for name in CONTRACT.variables}
    sessions[1].run(CONTRACT, changed)
    with pytest.raises(CausalCancelledError):
        plan.run(execution=_cancelled())
    assert stability_bits(plan.run()) == stability_bits(result)
    with pytest.raises(CausalError, match="half"):
        sd.prepare_stability_frequencies(sessions[0], sessions[1:], requested=7).run()
    sessions[1].run(replace(CONTRACT, variables=("z", "x", "y")), changed)
    with pytest.raises(CausalValueError, match="ordered variables"):
        sd.prepare_stability_frequencies(sessions[0], sessions[1:], requested=3)
