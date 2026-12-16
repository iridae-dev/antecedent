"""Mixed-frequency nowcast and reconciliation through the Python facade.

The hand case is one latent local level ``x_t`` on a clock of three periods: ``x_0 ~ N(0, 1)``,
``x_{t+1} = x_t + e_t`` with ``Var e_t = 1``. A monthly indicator observes ``x_t + n_t`` with
``Var n_t = 1``; a quarterly series observes the sum ``S = x_0 + x_1 + x_2`` plus noise of
variance 1. The prior covariance of ``(x_0, x_1, x_2)`` is ``[[1, 1, 1], [1, 2, 2], [1, 2, 3]]``,
so ``Var S = 14``, ``Cov(S, x_0) = 3``, ``Cov(S, x_1) = 5``, ``Cov(S, x_2) = 6``.

* Indicator at periods 0 and 1 (``y = 1, 2``; period 2 is the ragged edge): ``E S = 3.6``,
  ``Var S = 4.6``, ``E x_2 = 1.4``, ``Var x_2 = 1.6``, ``Cov(S, x_2) = 2.4``.
* Only ``y_0 = 1``: ``E S = 1.5``, ``Var S = 9.5``, ``E x_2 = 0.5``, ``Var x_2 = 2.5``,
  ``Cov = 4.5``.
* Period 1 missing, ``y_0 = 1``, ``y_2 = 2``: ``E S = 24 / 7``, ``Var S = 26 / 7``.
* Only the quarterly sum ``15``: ``E S = 14``, ``Var S = 14 / 15``, ``E x_2 = 6``,
  ``Var x_2 = 0.6``, ``Cov = 0.4``.

Reconciliation: two latent random walks ``a`` and ``b`` on a clock of one period, independent
``N(0, 1)``, each observed once with noise variance 1: ``y_a = 1``, ``y_b = 3``. The posteriors are
``a ~ N(0.5, 0.5)`` and ``b ~ N(1.5, 0.5)``; ``total = a + b`` has mean 2 and variance 1.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import Execution, ResourceLimits
from antecedent import _reason_details as reason_details
from antecedent import nowcast as nc
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError, CausalResourceError, CausalValueError
from antecedent.nowcast import NowcastRefusal

from _refusal import assert_registered_refusal

TOL = 1e-12
NAN = np.nan


def local_level(state_cov: float = 1.0) -> nc.StateSpace:
    return nc.StateSpace(
        transition=[[1.0]],
        disturbance_loading=[[1.0]],
        state_cov=[[state_cov]],
        initial_mean=[0.0],
        initial_cov=[[1.0]],
    )


def indicator(values) -> nc.ObservedSeries:
    return nc.ObservedSeries("ind", "x", "end_of_window", values=values, variance=1.0)


def quarterly(values) -> nc.ObservedSeries:
    return nc.ObservedSeries("gdp", "x", "sum", window=3, values=values, variance=1.0)


def declaration(observed, **changes) -> nc.NowcastDeclaration:
    fields = {
        "model": local_level(),
        "clock": 3,
        "latent": [nc.LatentSeries.selecting("x", 1, 0)],
        "observed": observed,
        "targets": [
            nc.WindowTarget("q_sum", "x", "sum", start=0, length=3),
            nc.WindowTarget("last_month", "x", "end_of_window", start=2, length=1),
        ],
        "scope": nc.Scope("population", "regime", "units"),
    }
    fields.update(changes)
    return nc.NowcastDeclaration(**fields)


def check(result, expected) -> None:
    """``(mean S, mean x_2, Var S, Cov(S, x_2), Var x_2)``."""
    assert result.names == ("q_sum", "last_month")
    mean_s, mean_x, var_s, cov, var_x = expected
    assert result.mean == pytest.approx([mean_s, mean_x], abs=TOL)
    assert result.covariance == pytest.approx(np.array([[var_s, cov], [cov, var_x]]), abs=TOL)


def test_the_current_quarter_sum_matches_the_hand_computed_kalman_result():
    result = nc.nowcast(declaration([indicator([1.0, 2.0, NAN]), quarterly([NAN])]))
    check(result, (3.6, 1.4, 4.6, 2.4, 1.6))
    assert result.n_used == 2 and result.n_missing == 2 and not result.inconsistent
    assert result.reconciliation is None and result.smoothed_means is None


def test_the_ragged_edge_is_a_missing_pattern_not_a_shorter_sample():
    result = nc.nowcast(declaration([indicator([1.0, NAN, NAN]), quarterly([NAN])]))
    check(result, (1.5, 0.5, 9.5, 4.5, 2.5))


def test_a_missing_value_is_skipped_not_imputed():
    result = nc.nowcast(declaration([indicator([1.0, NAN, 2.0]), quarterly([NAN])]))
    assert result.mean[0] == pytest.approx(24.0 / 7.0, abs=TOL)
    assert result.covariance[0, 0] == pytest.approx(26.0 / 7.0, abs=TOL)


def test_the_quarterly_sum_enters_through_its_window_aggregate():
    result = nc.nowcast(declaration([indicator([NAN, NAN, NAN]), quarterly([15.0])]))
    check(result, (14.0, 6.0, 14.0 / 15.0, 0.4, 0.6))
    assert result.n_used == 1


def test_identities_are_reproduced_and_other_data_change_them():
    declared = declaration([indicator([1.0, 2.0, NAN]), quarterly([NAN])])
    first, again = nc.nowcast(declared), nc.nowcast(declared)
    assert first.law_identity == again.law_identity
    assert first.plan_identity == again.plan_identity
    other = nc.nowcast(declaration([indicator([1.0, 3.0, NAN]), quarterly([NAN])]))
    assert other.law_identity != first.law_identity
    assert other.plan_identity != first.plan_identity


def test_draws_are_under_a_draw_index_stream_and_do_not_enter_the_identity():
    result = nc.nowcast(declaration([indicator([1.0, 2.0, NAN]), quarterly([NAN])]))
    a = result.draws(5, seed=1)
    assert a.shape == (5, 2)
    assert np.array_equal(a, result.draws(5, seed=1))
    assert not np.array_equal(a, result.draws(5, seed=2))
    # Draw i depends only on (seed, i): a shorter run is a prefix of a longer one.
    assert np.array_equal(result.draws(3, seed=1), a[:3])
    big = result.draws(20_000, seed=3)
    assert big.mean(axis=0) == pytest.approx(result.mean, abs=0.1)
    assert np.cov(big.T) == pytest.approx(result.covariance, abs=0.2)


def test_filter_and_smoother_summaries_are_exposed():
    result = nc.nowcast(declaration([indicator([1.0, 2.0, NAN]), quarterly([NAN])], smooth=True))
    assert result.horizon == 3 and result.n_states == 1
    assert result.filtered_means.shape == (3, 1) and result.smoothed_means.shape == (3, 1)
    # At period 0 the filtered mean is the posterior of x_0 given y_0 = 1: 1 * 1 / 2.
    assert result.filtered_means[0, 0] == pytest.approx(0.5, abs=TOL)


def test_an_observation_the_model_contradicts_is_listed():
    model = nc.StateSpace(
        transition=[[1.0]],
        disturbance_loading=[[1.0]],
        state_cov=[[0.0]],
        initial_mean=[0.0],
        initial_cov=[[0.0]],
    )
    series = nc.ObservedSeries("ind", "x", "end_of_window", values=[5.0, NAN, NAN], variance=0.0)
    result = nc.nowcast(declaration([series], model=model))
    assert len(result.inconsistent) == 1
    assert result.inconsistent[0].row == "ind[0]"
    assert result.inconsistent[0].residual == pytest.approx(5.0, abs=TOL)


def test_an_incomplete_trailing_window_is_kept_not_truncated():
    targets = [nc.WindowTarget("first_quarter", "x", "sum", start=0, length=3)]
    series = nc.ObservedSeries(
        "gdp",
        "x",
        "sum",
        window=3,
        values=[15.0, NAN],
        variance=1.0,
        allow_incomplete_trailing=True,
    )
    result = nc.nowcast(declaration([series], clock=4, targets=targets))
    assert result.mean[0] == pytest.approx(14.0, abs=TOL)
    with pytest.raises(NowcastRefusal) as error:
        nc.nowcast(
            declaration(
                [
                    nc.ObservedSeries(
                        "gdp",
                        "x",
                        "sum",
                        window=3,
                        values=[15.0, 1.0],
                        variance=1.0,
                        allow_incomplete_trailing=True,
                    )
                ],
                clock=4,
                targets=targets,
            )
        )
    assert error.value.details == (reason_details.nowcast.VALUES_MISALIGNED,)


def test_declaration_refusals_are_typed_with_a_code_and_detail():
    ragged = indicator([NAN, NAN, NAN])
    with pytest.raises(NowcastRefusal) as unknown:
        nc.nowcast(declaration([nc.ObservedSeries("ind", "missing", "sum", [NAN] * 3, 1.0)]))
    assert unknown.value.detail == reason_details.nowcast.UNKNOWN_SERIES
    assert unknown.value.reason_code == "unknown_variable"
    assert_registered_refusal(unknown.value)

    targets = [nc.WindowTarget("t", "x", "sum", 0, 3), nc.WindowTarget("t", "x", "sum", 0, 3)]
    with pytest.raises(NowcastRefusal) as duplicate:
        nc.nowcast(declaration([ragged], targets=targets))
    assert duplicate.value.detail == reason_details.nowcast.DUPLICATE_NAME

    past = [nc.WindowTarget("past", "x", "sum", start=2, length=3)]
    with pytest.raises(NowcastRefusal) as window:
        nc.nowcast(declaration([ragged], targets=past))
    assert window.value.detail == reason_details.nowcast.WINDOW_PAST_CLOCK

    with pytest.raises(NowcastRefusal) as misaligned:
        nc.nowcast(declaration([indicator([NAN, NAN])]))
    assert misaligned.value.detail == reason_details.nowcast.VALUES_MISALIGNED

    with pytest.raises(NowcastRefusal) as psd:
        nc.nowcast(declaration([ragged], model=local_level(-1.0)))
    assert psd.value.detail == reason_details.nowcast.COVARIANCE_NOT_PSD
    assert psd.value.reason_code == "invalid_argument"
    assert isinstance(psd.value, CausalValueError)


def test_a_memory_limit_refuses_before_allocating():
    declared = declaration([indicator([1.0, NAN, NAN])])
    with pytest.raises(NowcastRefusal) as error:
        nc.nowcast(declared, execution=Execution(limits=ResourceLimits(memory_bytes=64)))
    assert error.value.detail == reason_details.nowcast.RESOURCE_LIMIT
    assert error.value.reason_code == "execution_resource_limit"
    assert isinstance(error.value, CausalResourceError)


def test_the_artifact_replays_and_binds_to_an_identity_established_separately():
    result = nc.nowcast(declaration([indicator([1.0, 2.0, NAN]), quarterly([NAN])]))
    data = bytes(result.export())
    replayed = nc.consume_nowcast_artifact(data)
    assert replayed.law_identity == result.law_identity
    assert np.array_equal(replayed.mean, result.mean)
    assert np.array_equal(replayed.covariance, result.covariance)
    assert np.array_equal(replayed.draws(4, seed=9), result.draws(4, seed=9))

    bound = nc.consume_nowcast_artifact(
        data, result.plan_identity, retained_identity=artifact_identity(data)
    )
    assert bound.acceptance.identity_bound and bound.acceptance.replayed

    with pytest.raises(NowcastRefusal) as wrong:
        nc.consume_nowcast_artifact(data, "0" * 64)
    assert wrong.value.detail == reason_details.nowcast.ARTIFACT_REFUSED
    with pytest.raises(CausalError, match="external_binding_mismatch"):
        nc.consume_nowcast_artifact(data, retained_identity=artifact_identity(b"another"))


def test_a_tampered_or_foreign_artifact_does_not_replay():
    result = nc.nowcast(declaration([indicator([1.0, 2.0, NAN]), quarterly([NAN])]))
    data = bytearray(bytes(result.export()))
    flipped = bytearray(data)
    flipped[len(flipped) // 2] ^= 0x01
    with pytest.raises(NowcastRefusal) as error:
        nc.consume_nowcast_artifact(bytes(flipped))
    assert error.value.detail == reason_details.nowcast.ARTIFACT_INVALID
    with pytest.raises(NowcastRefusal) as foreign:
        nc.consume_nowcast_artifact(b"not an artifact")
    assert foreign.value.detail == reason_details.nowcast.ARTIFACT_INVALID


# ----------------------------------------------------------------------------- reconciliation


def observed(name: str, latent: str, value: float) -> nc.ObservedSeries:
    return nc.ObservedSeries(name, latent, "end_of_window", values=[value], variance=1.0)


def weighted(name: str, terms) -> nc.WeightedTarget:
    return nc.WeightedTarget(name, [(latent, 0, weight) for latent, weight in terms])


def plan(covariance=None, **changes) -> nc.ReconciliationPlan:
    fields = {
        "bottom": ["a", "b"],
        "aggregates": [nc.StructureRow.sum_of("total", ["a", "b"])],
        "covariance": covariance or nc.ErrorCovariance.identity(),
        "draws": 64,
        "seed": 11,
    }
    fields.update(changes)
    return nc.ReconciliationPlan(**fields)


def pair_declaration(reconciliation=None, **changes) -> nc.NowcastDeclaration:
    fields = {
        "model": nc.StateSpace(
            transition=np.eye(2),
            disturbance_loading=np.eye(2),
            state_cov=np.eye(2),
            initial_mean=[0.0, 0.0],
            initial_cov=np.eye(2),
        ),
        "clock": 1,
        "latent": [nc.LatentSeries.selecting("a", 2, 0), nc.LatentSeries.selecting("b", 2, 1)],
        "observed": [observed("oa", "a", 1.0), observed("ob", "b", 3.0)],
        "targets": [
            weighted("total", [("a", 1.0), ("b", 1.0)]),
            weighted("a", [("a", 1.0)]),
            weighted("b", [("b", 1.0)]),
        ],
        "scope": nc.Scope("population", "regime", "units"),
        "reconciliation": reconciliation,
    }
    fields.update(changes)
    return nc.NowcastDeclaration(**fields)


def test_the_nowcast_and_its_reconciliation_read_their_unit_measurement():
    result = nc.nowcast(pair_declaration())
    assert result.measurement.unit == "capability:temporal.nowcast"
    after = result.reconcile(plan())
    assert after.measurement.unit == "capability:propagation_chain.law_reconciliation"
    composed = nc.nowcast(pair_declaration(plan())).reconciliation
    assert composed.measurement.unit == result.measurement.unit


def test_the_predictive_law_matches_the_hand_posterior():
    result = nc.nowcast(pair_declaration())
    assert result.mean == pytest.approx([2.0, 0.5, 1.5], abs=TOL)
    assert result.covariance[0] == pytest.approx([1.0, 0.5, 0.5], abs=TOL)
    assert result.covariance[1, 1] == pytest.approx(0.5, abs=TOL)
    assert result.covariance[1, 2] == pytest.approx(0.0, abs=TOL)
    assert result.reconciliation is None


def test_reconciled_draws_are_coherent_and_the_lineage_names_the_base():
    result = nc.nowcast(pair_declaration(plan()))
    reconciled = result.reconciliation
    assert reconciled.row_names == ("total", "a", "b")
    assert reconciled.n_draws == 64 and reconciled.draws.shape == (64, 3)
    assert np.allclose(reconciled.draws[:, 0], reconciled.draws[:, 1] + reconciled.draws[:, 2])
    assert reconciled.max_violation < 1e-9 and reconciled.max_tolerance_ratio <= 1.0
    assert reconciled.bottom_draws().shape == (64, 2)
    # The reconciled law is its own law; its lineage names the base draws and the predictive law.
    assert reconciled.law_identity != result.law_identity
    assert reconciled.law_identity != reconciled.base_law_identity
    assert reconciled.source_law_identity == result.law_identity
    # Another covariance choice is another reconciled law over the same base.
    scaled = nc.nowcast(
        pair_declaration(plan(nc.ErrorCovariance.variance_scaling([1.0, 0.5, 0.5])))
    ).reconciliation
    assert scaled.base_law_identity == reconciled.base_law_identity
    assert scaled.law_identity != reconciled.law_identity


def test_reconcile_law_is_the_reconciliation_of_the_stored_predictive_law():
    result = nc.nowcast(pair_declaration())
    via_result = result.reconcile(plan())
    via_law = nc.reconcile_law(bytes(result.export()), plan())
    assert via_law.law_identity == via_result.law_identity
    assert via_law.measurement.unit == via_result.measurement.unit
    assert via_law.row_names == via_result.row_names
    assert np.allclose(via_law.draws[:, 0], via_law.draws[:, 1] + via_law.draws[:, 2])


def test_reconciling_after_the_fact_equals_the_composed_reconciliation():
    composed = nc.nowcast(pair_declaration(plan())).reconciliation
    after = nc.nowcast(pair_declaration()).reconcile(plan())
    assert after.law_identity == composed.law_identity
    assert np.array_equal(after.draws, composed.draws)


def test_nowcast_then_reconcile_round_trips_through_one_artifact():
    result = nc.nowcast(pair_declaration(plan()))
    replayed = nc.consume_nowcast_artifact(bytes(result.export()))
    assert replayed.plan_identity == result.plan_identity
    assert replayed.reconciliation.law_identity == result.reconciliation.law_identity
    assert np.array_equal(replayed.reconciliation.draws, result.reconciliation.draws)


def test_reconciliation_refusals_are_typed():
    unknown = plan(aggregates=[nc.StructureRow.sum_of("total", ["a", "missing"])])
    with pytest.raises(NowcastRefusal) as missing:
        nc.nowcast(pair_declaration(unknown))
    assert missing.value.details == (reason_details.reconciliation.UNKNOWN_SERIES,)

    extra = pair_declaration(
        plan(),
        targets=[
            weighted("total", [("a", 1.0), ("b", 1.0)]),
            weighted("a", [("a", 1.0)]),
            weighted("b", [("b", 1.0)]),
            weighted("c", [("a", 1.0)]),
        ],
    )
    with pytest.raises(NowcastRefusal) as mismatch:
        nc.nowcast(extra)
    assert mismatch.value.details == (reason_details.reconciliation.SERIES_MISMATCH,)

    empty = plan(aggregates=[nc.StructureRow.sum_of("total", [])])
    with pytest.raises(NowcastRefusal) as incoherent:
        nc.nowcast(pair_declaration(empty))
    assert incoherent.value.details == (reason_details.reconciliation.INCOHERENT_STRUCTURE,)

    zero = plan(nc.ErrorCovariance.variance_scaling([1.0, 0.0, 1.0]))
    with pytest.raises(NowcastRefusal) as not_pd:
        nc.nowcast(pair_declaration(zero))
    assert not_pd.value.details == (reason_details.reconciliation.COVARIANCE_NOT_PSD,)
    assert_registered_refusal(not_pd.value)


def test_a_law_plan_decision_reads_its_unit_measurement():
    from antecedent import decision
    from antecedent.joint_distribution import ScientificQuantity
    from antecedent.law_plan import DecideNode, LawPlan, NowcastNode

    def quantity(variable: str, regime: str) -> ScientificQuantity:
        return ScientificQuantity(
            variable_id=variable,
            variable_name=variable,
            role="outcome",
            units="units",
            population_id="target",
            regime_id=regime,
            horizon=0,
            functional_id="outcome",
        )

    held = (quantity("q_sum", "observational"), quantity("last_month", "observational"))
    asked = (quantity("q_sum", "do(a=0)"), quantity("last_month", "do(a=1)"))
    contract = decision.Contract(
        actions=(
            decision.Action("sum", inputs=(asked[0],), utility=decision.x(0)),
            decision.Action("month", inputs=(asked[1],), utility=decision.x(0)),
        ),
        utility_units="units",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
    )
    forecast = declaration([indicator([1.0, 2.0, NAN])])
    graph = LawPlan(
        [
            NowcastNode("forecast", forecast),
            DecideNode(
                "choice",
                ["forecast"],
                contract,
                (held,),
                assumed_regimes=(("do(a=0)", "do(a=1)"),),
                draws=64,
                seed=3,
            ),
        ],
        output="choice",
    )
    result = graph.run()
    prepared = graph.prepare()
    import antecedent as ant

    composed = ant.prepare(
        ant.Decide(
            [ant.Forecast(forecast, name="forecast")],
            contract,
            (held,),
            assumed_regimes=(("do(a=0)", "do(a=1)"),),
            draws=64,
            seed=3,
            name="choice",
        )
    )
    for _ in range(2):
        retained = prepared.run()
        assert bytes(composed.run().export()) == bytes(result.export())
        assert retained.measurement == result.measurement
        assert bytes(retained.export()) == bytes(result.export())
    assert result.measurement.unit == "capability:propagation_chain.declared_law_decision"


def test_law_plan_runs_two_producers_and_replays_one_artifact():
    from antecedent.law_plan import LawPlan, NowcastNode, ReconcileNode, consume_law_plan_artifact

    forecast = declaration(
        [indicator([1.0, 2.0, NAN])],
        targets=[
            nc.WindowTarget("q_sum", "x", "sum", start=0, length=3),
            nc.WindowTarget("last_month", "x", "end_of_window", start=2, length=1),
            nc.WindowTarget("first_two_months", "x", "sum", start=0, length=2),
        ],
    )
    bottom = ["first_two_months", "last_month"]
    reconciliation = nc.ReconciliationPlan(
        bottom, [nc.StructureRow.sum_of("q_sum", bottom)], draws=16, seed=9
    )
    plan = LawPlan(
        [NowcastNode("forecast", forecast), ReconcileNode("coherent", "forecast", reconciliation)],
        output="coherent",
    )
    result = plan.run()
    prepared = plan.prepare()
    import antecedent as ant

    composed = ant.prepare(
        ant.Reconcile(ant.Forecast(forecast, name="forecast"), reconciliation, name="coherent")
    )
    for _ in range(2):
        retained = prepared.run()
        assert bytes(composed.run().export()) == bytes(result.export())
        assert bytes(retained.export()) == bytes(result.export())
        assert retained.output.draws.tobytes() == result.output.draws.tobytes()
        assert [node.content_digest for node in retained.nodes] == [
            node.content_digest for node in result.nodes
        ]
    assert tuple(node.id for node in result.nodes) == ("forecast", "coherent")
    assert result.nodes[0].unit == "temporal.nowcast"
    assert result.output.unit == "propagation_chain.law_reconciliation"
    assert result.nodes[0].mean[0] == pytest.approx(3.6)
    columns = dict(zip(result.output.names, result.output.draws.T, strict=True))
    np.testing.assert_allclose(
        columns["q_sum"], columns["first_two_months"] + columns["last_month"], atol=TOL
    )

    artifact = result.export()
    replay = consume_law_plan_artifact(
        artifact, result.identity, retained_identity=artifact_identity(artifact)
    )
    assert replay.export() == artifact
    assert replay.identity == result.identity
    assert tuple(node.content_digest for node in replay.nodes) == tuple(
        node.content_digest for node in result.nodes
    )
    np.testing.assert_array_equal(replay.output.draws, result.output.draws)
    with pytest.raises(NowcastRefusal):
        consume_law_plan_artifact(artifact, result.output.identity)


def test_rolling_reconciliation_refuses_overlap_at_the_training_origin():
    from antecedent.evidence_ledger import EvidenceLedger, SourceDeclaration

    ledger = EvidenceLedger()

    def source(label, *observations):
        rows = [("rolling forecast", bytes([index])) for index in observations]
        return ledger.add_source(SourceDeclaration(label, "observation_set", observations=rows))

    first_train = source("first train", 0)
    first_test = source("first test", 1)
    second_train = source("second train", 0, 1)
    second_test = source("second test", 2)
    third_train = source("third train", 0, 1, 2)
    third_test = source("third test", 3)
    leaked_test = source("first test with leaked row", 0, 4)
    tail = [(second_train, second_test), (third_train, third_test)]
    declared = plan(
        nc.ErrorCovariance.shrinkage(
            ["total", "a", "b"], [[1.0, 2.0, -1.0], [-2.0, -4.0, 3.0], [3.0, 1.0, 2.0]]
        )
    )
    clean = ledger.add_source(
        declared.rolling_error_source("clean", [(first_train, first_test), *tail])
    )
    leaked = ledger.add_source(
        declared.rolling_error_source("leaked", [(first_train, leaked_test), *tail])
    )
    forecast = nc.nowcast(pair_declaration())
    accepted = forecast.reconcile(declared, ledger=ledger, rolling_errors=clean)
    unchecked = forecast.reconcile(declared)
    np.testing.assert_array_equal(accepted.draws, unchecked.draws)
    assert accepted.rolling_error_source == clean
    assert accepted.law_identity != unchecked.law_identity
    retained = forecast.prepare()
    replayed = retained.reconcile(declared, ledger=ledger, rolling_errors=clean)
    assert replayed.law_identity == accepted.law_identity
    assert replayed.draws.tobytes() == accepted.draws.tobytes()
    with pytest.raises(NowcastRefusal) as overlap:
        retained.reconcile(declared, ledger=ledger, rolling_errors=leaked)
    assert overlap.value.details == (reason_details.evidence_ledger.SHARED_OBSERVATIONS,)
    with pytest.raises(NowcastRefusal) as refusal:
        forecast.reconcile(declared, ledger=ledger, rolling_errors=leaked)
    assert refusal.value.details == (reason_details.evidence_ledger.SHARED_OBSERVATIONS,)


def test_preparation_preserves_nowcast_bytes_and_fresh_forecast_draws():
    for declared in [pair_declaration(), pair_declaration(plan())]:
        expected = nc.nowcast(declared)
        study = nc.prepare(declared)
        assert study.plan_identity == expected.plan_identity
        for _ in range(2):
            result = study.run()
            assert bytes(result.export()) == bytes(expected.export())
            assert result.measurement == expected.measurement
        forecast = expected.prepare()
        for seed in (0, 29, 0):
            assert (
                forecast.draws(301, seed=seed).tobytes() == expected.draws(301, seed=seed).tobytes()
            )
        if expected.reconciliation is None:
            for seed in (3, 5, 3):
                fresh = expected.reconcile(plan(seed=seed))
                retained = forecast.reconcile(plan(seed=seed))
                assert retained.draws.tobytes() == fresh.draws.tobytes()
                assert retained.law_identity == fresh.law_identity
                assert retained.base_law_identity == fresh.base_law_identity
                assert retained.source_law_identity == fresh.source_law_identity
                assert retained.max_violation.hex() == fresh.max_violation.hex()
                assert retained.max_tolerance_ratio.hex() == fresh.max_tolerance_ratio.hex()
                assert retained.measurement == fresh.measurement


def test_preparation_checks_budgets_and_replays_the_forecast_artifact():
    from dataclasses import replace

    small = Execution(limits=ResourceLimits(memory_bytes=64))
    with pytest.raises(NowcastRefusal):
        nc.prepare(pair_declaration(), execution=small)
    result = nc.prepare(pair_declaration()).run()
    with pytest.raises(NowcastRefusal):
        replace(result, _artifact_bytes=b"invalid").prepare()
    forecast = result.prepare()
    with pytest.raises(NowcastRefusal):
        forecast.reconcile(plan(), execution=small)
    assert forecast.reconcile(plan()).n_draws == 64


def test_law_plan_checks_inputs_before_execution():
    from antecedent.law_plan import LawPlan, NowcastNode, ReconcileNode

    graph = LawPlan(
        [NowcastNode("forecast", pair_declaration()), ReconcileNode("total", "absent", plan())],
        output="total",
    )
    with pytest.raises(NowcastRefusal) as fresh:
        graph.run()
    with pytest.raises(NowcastRefusal) as prepared:
        graph.prepare()
    assert fresh.value.details == prepared.value.details


def test_forecast_report_uses_native_draws_and_preserves_dataclass_views():
    import pickle
    from dataclasses import asdict, replace

    result = nc.nowcast(pair_declaration())
    declared = plan(draws=1031)
    expected = result.reconcile(declared)
    fresh = result.prepare().reconcile(declared)
    assert not fresh.draws.flags.writeable
    assert fresh._native_report is not None
    # Even a caller editing an alias of the NumPy copy cannot rewrite Rust evidence.
    fresh.draws.base[0] += 1
    assert fresh.content_digest == expected.content_digest
    assert fresh._native_report is None
    assert fresh.measurement == expected.measurement
    for copy in (
        replace(result.reconcile(declared)),
        pickle.loads(pickle.dumps(result.reconcile(declared))),
    ):
        actual, reference = asdict(copy), asdict(expected)
        assert actual.pop("_draws").tobytes() == reference.pop("_draws").tobytes()
        assert actual == reference


def test_forecast_workers_reuse_only_the_same_random_stream():
    from concurrent.futures import ThreadPoolExecutor

    from antecedent import CachePolicy

    result = nc.nowcast(pair_declaration())
    retained = result.prepare(execution=Execution(threads=1))
    uncached = Execution(threads=1, cache=CachePolicy.disabled())
    plans = [plan(seed=seed, draws=n) for seed, n in [(7, 10000), (7, 997), (9, 1031), (7, 30000)]]
    for _ in range(3):
        retained.reconcile(plans[0])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for declaration, actual in zip(plans, pool.map(retained.reconcile, plans), strict=True):
            expected = result.reconcile(declaration, execution=uncached)
            assert actual.draws.tobytes() == expected.draws.tobytes()
            assert actual.law_identity == expected.law_identity
            assert actual.content_digest == expected.content_digest
            assert actual.max_tolerance_ratio.hex() == expected.max_tolerance_ratio.hex()
    with pytest.raises(NowcastRefusal):
        retained.reconcile(plans[0], execution=Execution(limits=ResourceLimits(memory_bytes=64)))
