"""Temporal extensions: uncertain initial state, new-period refresh, closed interval.

The truth is the enumerated two-step dynamic SCM the Rust core tests use: for the sequence
``(0, 0)`` the response given ``s0`` is ``0.33`` at ``s0 = 0`` and ``0.46`` at ``s0 = 1``; the
target law ``P(s0 = 1) = 0.7`` gives the marginalized value ``0.3 * 0.33 + 0.7 * 0.46 = 0.421``,
while fixing the state at its mode gives ``0.46``. A replacement panel whose every cell mean is
``0.1`` higher re-evaluates to ``0.521``.
"""

from __future__ import annotations

import pytest
from antecedent import _reason_details as reason_details
from antecedent.errors import (
    CausalResourceError,
    CausalSerializationError,
    CausalUnsupportedError,
)
from antecedent.execution import Execution, ResourceLimits
from antecedent.outcomes import require_success
from antecedent.transport._temporal_extensions import _temporal_dependent_interval_candidate
from antecedent.transport.advanced import (
    InitialStateLaw,
    PeriodPrior,
    PeriodRefresh,
    PeriodWindow,
    TemporalExtensionRefusal,
    TemporalPremises,
    TemporalUnitPanel,
    TemporalWindow,
    consume_period_refresh_artifact,
    consume_temporal_initial_state_artifact,
    consume_temporal_refresh_artifact,
    temporal_dependent_interval,
    temporal_initial_state,
    temporal_new_period_refresh,
)

from _refusal import assert_registered_refusal

# P(l = 1 | s0, a1) in tenths, indexed [s0][a1].
P_L1 = [[3, 7], [2, 8]]
# Outcome mean in tenths, indexed [s0][a1][l][a2].
M10 = [
    [[[3, 4], [4, 6]], [[3, 5], [5, 7]]],
    [[[4, 3], [7, 6]], [[6, 3], [5, 7]]],
]
SEQUENCE = (0, 0)


def make_panel(snapshot: str, *, first_unit: int = 0, start: int = 0, lift: int = 0):
    """Two identical units holding every (s0, a1) block in the SCM's proportions."""
    units = []
    for unit in range(2):
        rows = []
        for s0 in range(2):
            for a1 in range(2):
                n_one = 20 * P_L1[s0][a1]
                for level in range(2):
                    n_level = n_one if level == 1 else 200 - n_one
                    for a2 in range(2):
                        n_cell = n_level // 2
                        ones = n_cell * (M10[s0][a1][level][a2] + lift) // 10
                        for k in range(n_cell):
                            time_id = start + len(rows)
                            y = 1.0 if k < ones else 0.0
                            rows.append((first_unit + unit, time_id, s0, a1, level, a2, y))
        units.extend(rows)
    return TemporalUnitPanel.from_rows(snapshot, units)


def premises(**overrides) -> TemporalPremises:
    fields = {
        "initial_state_variable": "s0",
        "time_order": ["s0", "a1", "l2", "a2", "y"],
        "source_regime": "source",
        "target_regime": "target",
        "graph_id": "two_slice_graph_v1",
        "proof_id": "proof_1",
    }
    fields.update(overrides)
    return TemporalPremises(**fields)


def window(period, **overrides) -> TemporalWindow:
    fields = {
        "lag_alignment": {"s0": 1, "a1": 1, "l2": 2, "a2": 2, "y": 2},
        "intervention_history": ["a1=0", "a2=0"],
        "selection_targets": ["s_t1", "s_t2"],
    }
    fields.update(overrides)
    return TemporalWindow(period=period, **fields)


def target_law(p1: float = 0.7, snapshot: str = "target-state") -> InitialStateLaw:
    return InitialStateLaw(snapshot, {0: 1.0 - p1, 1: p1})


def held(*, with_window: bool = True, fixed_state: int | None = 1):
    return temporal_initial_state(
        make_panel("snap_old"),
        sequence=SEQUENCE,
        target_law=target_law(),
        premises=premises(),
        fixed_state=fixed_state,
        window=window((0, 1000)) if with_window else None,
    )


def new_panel(snapshot: str = "snap_new", start: int = 1000):
    return make_panel(snapshot, first_unit=10, start=start, lift=1)


def refusal_of(call) -> TemporalExtensionRefusal:
    with pytest.raises(TemporalExtensionRefusal) as caught:
        call()
    error = caught.value
    assert isinstance(error, CausalUnsupportedError)
    assert_registered_refusal(error)
    return error


# --- uncertain initial state -------------------------------------------------------------


def test_initial_state_marginalizes_over_the_target_law_not_the_fixed_mode():
    result = held()
    assert result.value == pytest.approx(0.421, abs=1e-12)
    assert result.label == "marginalized_initial_state"
    assert result.inference_claim == "point_only"
    assert result.interval is None
    assert result.sequence == SEQUENCE
    assert [c.state for c in result.contributions] == [0, 1]
    assert result.contributions[0].response == pytest.approx(0.33, abs=1e-12)
    assert result.contributions[1].response == pytest.approx(0.46, abs=1e-12)
    assert result.state_snapshot_id == "target-state"
    assert result.panel_snapshot_id == "snap_old"
    # Fixing the state at the law's mode is a different estimand with its own label.
    assert result.fixed is not None
    assert result.fixed.label == "fixed_initial_state"
    assert result.fixed.value == pytest.approx(0.46, abs=1e-12)
    assert abs(result.value - result.fixed.value) > 0.03


def test_initial_state_fixed_and_marginalized_are_never_relabeled():
    result = held()
    assert result.label != result.fixed.label
    assert result.label == advanced_label("MARGINALIZED_LABEL")
    assert result.fixed.label == advanced_label("FIXED_LABEL")
    # No fixed-state request, no fixed result: the marginalized value is not offered as one.
    alone = held(fixed_state=None)
    assert alone.fixed is None
    assert alone.value == pytest.approx(result.value, abs=0.0)
    consumed = consume_temporal_initial_state_artifact(bytes(result.export()))
    assert consumed.label == "marginalized_initial_state"
    assert consumed.fixed.label == "fixed_initial_state"
    assert consumed.value != consumed.fixed.value


def advanced_label(name: str) -> str:
    from antecedent.transport import _temporal_extensions

    return getattr(_temporal_extensions, name)


def test_initial_state_follows_the_law_and_its_snapshot():
    even = temporal_initial_state(
        make_panel("snap_old"),
        sequence=SEQUENCE,
        target_law=target_law(0.5, "target-state-v2"),
        premises=premises(),
    )
    assert even.value == pytest.approx(0.395, abs=1e-12)
    assert even.state_snapshot_id == "target-state-v2"
    assert even.state_law_digest != held().state_law_digest


def test_initial_state_export_consumes_independently():
    result = held()
    blob = bytes(result.export())
    assert isinstance(blob, bytes)
    consumed = consume_temporal_initial_state_artifact(blob)
    assert consumed.value == pytest.approx(0.421, abs=1e-12)
    assert consumed.replayed_value == consumed.value
    assert consumed.replayed_fixed_value == consumed.fixed.value
    assert consumed.fixed.state == 1
    assert consumed.law_population == "target"
    assert consumed.law_snapshot_id == "target-state"
    assert consumed.panel_snapshot_id == "snap_old"
    assert consumed.sequence == SEQUENCE
    assert consumed.inference_claim == "point_only"
    assert consumed.premises["initial_state_variable"] == "s0"
    assert consumed.premises["time_order"][0] == "s0"
    assert consumed.premises["graph_id"] == "two_slice_graph_v1"
    assert [c.state for c in consumed.contributions] == [0, 1]


def test_initial_state_consumer_is_bounded_by_the_execution_and_by_caps_a_caller_states():
    blob = bytes(held().export())
    # No count is capped by default; stating a cap above the artifact's counts changes nothing.
    assert consume_temporal_initial_state_artifact(blob).value == pytest.approx(0.421, abs=1e-12)
    capped = consume_temporal_initial_state_artifact(
        blob, max_summary_rows=10**9, max_units=10**9
    )
    assert capped.value == pytest.approx(0.421, abs=1e-12)
    # A cap below the artifact's summary refuses it.
    with pytest.raises(CausalSerializationError, match="limits_exceeded"):
        consume_temporal_initial_state_artifact(blob, max_summary_rows=1)

    # The execution's memory limit refuses bytes it cannot admit, as a resource refusal.
    tight = Execution(limits=ResourceLimits(memory_bytes=len(blob) // 2))
    error = refusal_of(lambda: consume_temporal_initial_state_artifact(blob, execution=tight))
    assert isinstance(error, CausalResourceError)
    assert error.reason_code == "execution_resource_limit"
    assert error.detail == reason_details.initial_state.EXECUTION_BUDGET_EXCEEDED


def test_initial_state_consumer_refuses_tampered_or_foreign_bytes():
    blob = bytearray(bytes(held().export()))
    blob[-3] ^= 0x55
    with pytest.raises(CausalSerializationError):
        consume_temporal_initial_state_artifact(bytes(blob))
    with pytest.raises(CausalSerializationError):
        consume_temporal_initial_state_artifact(b"not an artifact")
    refreshed = temporal_new_period_refresh(held(), new_panel(), window=window((1000, 2000)))
    with pytest.raises(CausalSerializationError):
        consume_temporal_initial_state_artifact(bytes(refreshed.export()))


def _initial_state_refusal_cases():
    source = InitialStateLaw("source-state", {0: 0.5, 1: 0.5}, population="source")
    gap = InitialStateLaw("target-state", {0: 0.5, 7: 0.5})

    def call(panel=None, law=None, **overrides):
        return lambda: temporal_initial_state(
            panel if panel is not None else make_panel("p"),
            sequence=SEQUENCE,
            target_law=law if law is not None else target_law(),
            premises=premises(**overrides),
        )

    missing = reason_details.initial_state.TARGET_LAW_MISSING
    return [
        pytest.param(
            call(law=source), "transport_missing_evidence", missing, True, id="source-law"
        ),
        pytest.param(call(law=1), "transport_missing_evidence", missing, True, id="point-state"),
        pytest.param(
            call(law=gap),
            "transport_support_failure",
            reason_details.initial_state.SUPPORT_GAP,
            False,
            id="support-gap",
        ),
        pytest.param(
            call(time_order=["a1", "s0"]),
            "invalid_argument",
            reason_details.initial_state.INVALID_PREMISES,
            False,
            id="bad-premises",
        ),
        pytest.param(
            call(panel=TemporalUnitPanel("p", None)),
            "route_not_supported",
            reason_details.temporal_interval.UNKNOWN_UNITS,
            False,
            id="unknown-units",
        ),
    ]


@pytest.mark.parametrize(
    ("call", "reason_code", "detail", "named_in_message"), _initial_state_refusal_cases()
)
def test_initial_state_refuses_missing_laws_support_gaps_bad_premises_and_unknown_units(
    call, reason_code, detail, named_in_message
):
    error = refusal_of(call)
    assert error.reason_code == reason_code
    assert error.detail == detail
    if named_in_message:
        assert detail in str(error)


# --- new-period refresh ------------------------------------------------------------------


def test_period_replace_re_evaluates_and_a_stale_interval_never_survives():
    prior = held()
    refreshed = temporal_new_period_refresh(
        prior, new_panel(), window=window((1000, 2000)), interval_existed=True
    )
    assert refreshed.value == pytest.approx(0.521, abs=1e-12)
    assert refreshed.previous_value == pytest.approx(0.421, abs=1e-12)
    assert refreshed.value != refreshed.previous_value
    assert refreshed.decision == "reusable"
    assert refreshed.label == "marginalized_initial_state"
    # The held interval was invalidated; the refreshed result has none.
    assert refreshed.interval is None
    assert refreshed.result.interval is None
    assert refreshed.interval_invalidated is True
    assert refreshed.receipt.interval_invalidated is True
    assert refreshed.receipt.inference_claim == "point_only"
    assert refreshed.receipt.old_period == (0, 1000)
    assert refreshed.receipt.new_period == (1000, 2000)
    assert refreshed.receipt.old_snapshot_id == "snap_old"
    assert refreshed.receipt.new_snapshot_id == "snap_new"
    assert refreshed.receipt.proof_id == "proof_1"
    assert refreshed.result.panel_snapshot_id == "snap_new"
    # The prior result is unchanged.
    assert prior.value == pytest.approx(0.421, abs=1e-12)
    # The fixed-state companion is re-evaluated too, under its own label.
    assert refreshed.result.fixed.label == "fixed_initial_state"
    assert refreshed.result.fixed.value == pytest.approx(0.56, abs=1e-12)


def test_period_refresh_names_exactly_the_products_that_read_the_changed_window_factors():
    prior = held()
    assert prior.invalidated_products == ()
    # Same units, new period: only the period moved. Identification reads none of the
    # period, population, cadence or regime factors, so it is reused; the design, the
    # (period-bound) model, the evidence and the next-period prior are invalidated.
    same_units = make_panel("snap_new", first_unit=0, start=1000, lift=1)
    refreshed = temporal_new_period_refresh(prior, same_units, window=window((1000, 2000)))
    assert set(refreshed.result.invalidated_products) == {
        "design",
        "model",
        "evidence",
        "prior_refresh",
    }
    assert "identification" not in refreshed.result.invalidated_products
    assert len(refreshed.result.invalidated_products) == 4
    assert refreshed.result.value == pytest.approx(0.521, abs=1e-12)
    # A new population on top of the period invalidates the same prepared products.
    moved = temporal_new_period_refresh(prior, new_panel(), window=window((1000, 2000)))
    assert set(moved.result.invalidated_products) == set(refreshed.result.invalidated_products)
    # The invalidations belong to the refreshed result; the held one is untouched.
    assert prior.invalidated_products == ()


def test_period_replace_without_a_prior_interval_records_none():
    refreshed = temporal_new_period_refresh(held(), new_panel(), window=window((1000, 2000)))
    assert refreshed.interval_invalidated is False
    assert refreshed.receipt.interval_invalidated is False


def test_period_replace_chains_and_exports_an_independent_artifact():
    first = temporal_new_period_refresh(held(), new_panel(), window=window((1000, 2000)))
    second = temporal_new_period_refresh(
        first,
        make_panel("snap_third", first_unit=20, start=2000, lift=2),
        window=window((2000, 3000)),
    )
    assert second.previous_value == pytest.approx(first.value, abs=0.0)
    assert second.value == pytest.approx(0.621, abs=1e-12)
    blob = bytes(first.export())
    consumed = consume_temporal_refresh_artifact(blob)
    assert consumed.decision == "reusable"
    assert consumed.invalidation is None
    assert consumed.old_value == pytest.approx(0.421, abs=1e-12)
    assert consumed.new_value == pytest.approx(0.521, abs=1e-12)
    assert consumed.interval_present is False
    assert consumed.label == "marginalized_initial_state"
    assert consumed.receipt.digest == first.receipt.digest
    assert consumed.receipt.new_period == (1000, 2000)
    assert consumed.new_window["snapshot_id"] == "snap_new"
    assert consumed.old_window["snapshot_id"] == "snap_old"
    assert consumed.inference_claim == "point_only"


@pytest.mark.parametrize(
    ("overrides", "detail"),
    [
        ({"horizon": 3}, reason_details.temporal_refresh.HORIZON_CHANGED),
        (
            {"lag_alignment": {"s0": 1, "a1": 2, "l2": 2, "a2": 2, "y": 2}},
            reason_details.temporal_refresh.LAG_ALIGNMENT_CHANGED,
        ),
        (
            {"intervention_history": ["a1=0", "a2=1"]},
            reason_details.temporal_refresh.INTERVENTION_HISTORY_CHANGED,
        ),
        ({"proof_id": "proof_2"}, reason_details.temporal_refresh.PREMISES_CHANGED),
        ({"graph_id": "three_slice_graph"}, reason_details.temporal_refresh.PREMISES_CHANGED),
        ({"selection_targets": ["s_t1"]}, reason_details.temporal_refresh.PREMISES_CHANGED),
    ],
)
def test_third_period_invalidates_with_a_typed_refusal(overrides, detail):
    error = refusal_of(
        lambda: temporal_new_period_refresh(
            held(), new_panel(), window=window((1000, 2000), **overrides), interval_existed=True
        )
    )
    assert error.reason_code == "route_not_supported"
    assert error.detail == detail
    assert detail in str(error)


def _refresh_refusal_cases():
    def refresh(prior=None, panel=None, period=(1000, 2000)):
        return lambda: temporal_new_period_refresh(
            prior if prior is not None else held(),
            panel if panel is not None else new_panel(),
            window=window(period),
        )

    stale = reason_details.temporal_refresh.STALE_SNAPSHOT
    invalid = reason_details.temporal_refresh.INVALID_REPLACEMENT
    return [
        pytest.param(
            refresh(panel=new_panel(snapshot="snap_old")),
            "route_not_supported",
            stale,
            id="same-snapshot",
        ),
        pytest.param(
            refresh(panel=make_panel("snap_new", first_unit=10, start=0, lift=1), period=(0, 1000)),
            None,
            stale,
            id="same-period",
        ),
        pytest.param(refresh(period=(1000, 1500)), "invalid_argument", invalid, id="short-period"),
        pytest.param(refresh(period=(2000, 2000)), None, invalid, id="empty-period"),
        pytest.param(
            refresh(prior=held(with_window=False)),
            "invalid_argument",
            reason_details.temporal_refresh.WINDOW_MISSING,
            id="held-result-has-no-window",
        ),
        pytest.param(
            lambda: held().export_refresh(),
            None,
            reason_details.temporal_refresh.NO_REFRESH,
            id="no-refresh-artifact",
        ),
    ]


@pytest.mark.parametrize(("call", "reason_code", "detail"), _refresh_refusal_cases())
def test_third_period_stale_or_invalid_replacements_and_missing_windows_refuse(
    call, reason_code, detail
):
    error = refusal_of(call)
    if reason_code is not None:
        assert error.reason_code == reason_code
    assert error.detail == detail


def test_period_reseal_consumer_refuses_tampered_refresh_bytes():
    blob = bytearray(
        bytes(
            temporal_new_period_refresh(held(), new_panel(), window=window((1000, 2000))).export()
        )
    )
    blob[-3] ^= 0x55
    with pytest.raises(CausalSerializationError):
        consume_temporal_refresh_artifact(bytes(blob))
    with pytest.raises(CausalSerializationError):
        consume_temporal_refresh_artifact(bytes(held().export()))


# --- closed dependent interval -----------------------------------------------------------


def interval_panel(units: int = 24) -> TemporalUnitPanel:
    rows = []
    for unit in range(units):
        time_id = 0
        for s0 in range(2):
            for level in range(2):
                for a2 in range(2):
                    y = ((unit * 7 + s0 * 3 + level * 5 + a2) % 10) / 10.0
                    rows.append((unit, time_id, s0, 0, level, a2, y))
                    time_id += 1
    return TemporalUnitPanel.from_rows("interval-panel", rows)


def balanced_interval_panel(units: int = 24) -> TemporalUnitPanel:
    """Every unit holds all sixteen complete binary histories exactly once."""
    rows = []
    for unit in range(units):
        time_id = 0
        for s0 in range(2):
            for a1 in range(2):
                for level in range(2):
                    for a2 in range(2):
                        y = ((unit * 7 + s0 * 3 + a1 * 2 + level * 5 + a2) % 10) / 10.0
                        rows.append((unit, time_id, s0, a1, level, a2, y))
                        time_id += 1
    return TemporalUnitPanel.from_rows("interval-panel", rows)


def test_internal_candidate_route_reports_an_interval_after_real_validation():
    # The studentized interval needs exact balanced unit scores: a panel without identical
    # complete binary histories is refused as a construction, not for its calibration.
    error = refusal_of(
        lambda: _temporal_dependent_interval_candidate(
            interval_panel(), sequence=SEQUENCE, replicates=40
        )
    )
    assert error.reason_code == "route_not_supported"
    assert error.detail == reason_details.temporal_interval.STUDENTIZED_UNBALANCED
    candidate = _temporal_dependent_interval_candidate(
        balanced_interval_panel(), sequence=SEQUENCE, replicates=40
    )
    assert candidate.lower <= candidate.point <= candidate.upper
    # The interval is reported for every estimand; calibration only annotates it.
    for kwargs in (
        {"estimand": "fixed_initial_state", "fixed_state": 1},
        {"estimand": "marginalized_initial_state", "target_law": target_law()},
    ):
        other = _temporal_dependent_interval_candidate(
            balanced_interval_panel(), sequence=SEQUENCE, replicates=40, **kwargs
        )
        assert other.lower <= other.upper


def test_dependent_interval_validates_its_arguments():
    error = refusal_of(
        lambda: temporal_dependent_interval(
            TemporalUnitPanel("interval-panel", None),
            sequence=SEQUENCE,
            target_law=target_law(),
            replicates=40,
        )
    )
    assert error.reason_code == "route_not_supported"
    assert error.detail == reason_details.temporal_interval.UNKNOWN_UNITS

    error = refusal_of(
        lambda: temporal_dependent_interval(
            interval_panel(5), sequence=SEQUENCE, target_law=target_law(), replicates=40
        )
    )
    assert error.reason_code == "too_few_clusters"
    assert error.detail == reason_details.temporal_interval.TOO_FEW_UNITS

    # Resampling work is bounded by the execution's fit work limit, not a replicate cap.
    error = refusal_of(
        lambda: temporal_dependent_interval(
            interval_panel(),
            sequence=SEQUENCE,
            target_law=target_law(),
            replicates=40,
            execution=Execution(fit_work_limit=100),
        )
    )
    assert error.reason_code == "execution_resource_limit"
    assert error.detail == reason_details.temporal_interval.EXECUTION_BUDGET_EXCEEDED

    error = refusal_of(
        lambda: temporal_dependent_interval(
            interval_panel(), sequence=SEQUENCE, target_law=target_law(), replicates=10
        )
    )
    assert error.reason_code == "invalid_argument"

    error = refusal_of(
        lambda: temporal_dependent_interval(
            interval_panel(),
            sequence=SEQUENCE,
            estimand="fixed_initial_state",
            fixed_state=9,
            replicates=40,
        )
    )
    assert error.reason_code == "route_not_supported"
    assert error.detail == reason_details.temporal_interval.UNSUPPORTED_HISTORY


# --- period refresh of a linear Gaussian mechanism ----------------------------------------------
#
# The autoregressive mechanism v_t = c + phi_1 v_{t-1} + phi_2 v_{t-2} + eps_t of one series,
# least squares and the normal-inverse-gamma posterior (m0 = 0, Lambda0 = diag(0.5, 0.4, 0.3),
# InvGamma(3, 2)) on the same rows. The expected values are numpy fits of the rows a fresh fit
# would use, so they do not restate the implementation.

SERIES = [
    0.3, 0.9, 0.4, 1.1, 0.8, 1.5, 1.0, 1.6, 1.2, 1.9, 1.1, 1.7, 1.5, 2.0, 1.4, 2.2, 1.6, 2.1,
]  # fmt: skip


def stated_prior() -> PeriodPrior:
    return PeriodPrior([0.0, 0.0, 0.0], [0.5, 0, 0, 0, 0.4, 0, 0, 0, 0.3], shape=3.0, rate=2.0)


def period_window(start, end, snapshot, units=("u1", "u2")) -> PeriodWindow:
    return PeriodWindow(
        period=(start, end),
        snapshot_id=snapshot,
        unit_ids=units,
        lag_alignment={"v": 1},
        intervention_history=["a1=1", "a2=0"],
        selection_targets=["s_t1"],
        regimes=["observational"],
        graph_id="two_slice_graph",
        proof_id="proof_1",
        initial_law="law_1",
    )


def started(*, invariant: bool) -> PeriodRefresh:
    return PeriodRefresh.start(
        SERIES[0:6],
        series_id="v",
        lags=2,
        prior=stated_prior(),
        window=period_window(0, 6, "snap_1"),
        mechanism_invariant=invariant,
    )


def assert_fit(refresh, n, beta, posterior_mean, shape, rate):
    fit = refresh.least_squares
    assert fit.n == n
    assert fit.beta == pytest.approx(beta, abs=1e-9)
    posterior = refresh.posterior
    assert posterior.n == n
    assert posterior.mean == pytest.approx(posterior_mean, abs=1e-9)
    assert posterior.shape == pytest.approx(shape, abs=1e-12)
    assert posterior.rate == pytest.approx(rate, abs=1e-9)
    assert refresh.check_against_fresh() is True


def solve(a, b):
    """Gaussian elimination, independent of the library."""
    n = len(b)
    a = [row[:] for row in a]
    b = b[:]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(a[i][col]))
        a[col], a[pivot] = a[pivot], a[col]
        b[col], b[pivot] = b[pivot], b[col]
        for row in range(col + 1, n):
            factor = a[row][col] / a[col][col]
            a[row] = [x - factor * y for x, y in zip(a[row], a[col], strict=True)]
            b[row] -= factor * b[col]
    x = [0.0] * n
    for row in reversed(range(n)):
        tail = sum(a[row][k] * x[k] for k in range(row + 1, n))
        x[row] = (b[row] - tail) / a[row][row]
    return x


def posterior_mean(rows, precision0):
    """Posterior mean ``(Lambda0 + X'X)^-1 X'y`` for a zero prior mean."""
    p = len(rows[0][0])
    gram = [
        [precision0[i][j] + sum(x[i] * x[j] for x, _ in rows) for j in range(p)] for i in range(p)
    ]
    return solve(gram, [sum(x[i] * y for x, y in rows) for i in range(p)])


def lag_rows(first, last):
    return [([1.0, SERIES[t - 1], SERIES[t - 2]], SERIES[t]) for t in range(first, last)]


def test_period_refresh_first_period_matches_the_reference_fit():
    refresh = started(invariant=True)
    assert_fit(
        refresh,
        4,
        [-0.3917647058823548, 0.5058823529411782, 1.3882352941176475],
        [0.2272942518191619, 0.16164821678711794, 0.8370005826277753],
        5.0,
        2.1763865921233685,
    )
    assert [e.outcome for e in refresh.events] == ["start"]


def test_period_refresh_extends_a_declared_invariant_mechanism_like_one_fit():
    refresh = started(invariant=True)
    outcome = require_success(refresh.refresh(SERIES[6:12], period_window(6, 12, "snap_2")))
    assert (outcome.outcome, outcome.contiguous, outcome.invalidated) == ("extended", True, ())
    assert_fit(
        refresh,
        10,
        [0.47578572103621536, -0.12081675084793765, 0.8347229368587971],
        [0.3515871568250203, 0.004469720612162134, 0.7997133706820022],
        8.0,
        2.265297812709253,
    )
    # The same posterior mean from the pooled rows, solved here.
    pooled = posterior_mean(lag_rows(2, 12), [[0.5, 0, 0], [0, 0.4, 0], [0, 0, 0.3]])
    assert refresh.posterior.mean == pytest.approx(pooled, abs=1e-9)


def test_period_refresh_gap_forms_no_spanning_rows():
    refresh = started(invariant=True)
    outcome = require_success(refresh.refresh(SERIES[8:14], period_window(8, 14, "snap_later")))
    assert (outcome.outcome, outcome.contiguous) == ("extended", False)
    assert_fit(
        refresh,
        8,
        [0.3670513885592226, -0.006186209352005272, 0.8397371231901244],
        [0.2970587733457107, 0.09556683194501768, 0.7763572332881739],
        7.0,
        2.2907118116577543,
    )


def test_period_refresh_restarts_an_undeclared_mechanism_under_the_stated_prior():
    refresh = started(invariant=False)
    outcome = require_success(refresh.refresh(SERIES[6:12], period_window(6, 12, "snap_2")))
    assert outcome.outcome == "restarted"
    assert {"model", "design", "evidence"} <= set(outcome.invalidated)
    assert "identification" not in outcome.invalidated
    assert_fit(
        refresh,
        4,
        [2.4679746835440985, -0.8291139240505575, 0.14683544303804172],
        [0.24998303743073655, 0.08424742734366153, 0.7520072373628859],
        5.0,
        2.188748727807305,
    )


def test_period_refresh_population_drift_restarts_even_when_declared_invariant():
    refresh = started(invariant=True)
    outcome = require_success(
        refresh.refresh(SERIES[12:18], period_window(12, 18, "snap_drift", ("u1", "u3")))
    )
    assert outcome.outcome == "restarted"
    assert "model" in outcome.invalidated
    assert refresh.least_squares.n == 4


def test_period_refresh_overlap_reuse_and_prior_change_are_typed_refusals():
    refresh = started(invariant=True)
    before = refresh.posterior
    error = refusal_of(
        lambda: require_success(refresh.refresh(SERIES[4:10], period_window(4, 10, "snap_overlap")))
    )
    assert error.reason_code == "invalid_argument"
    assert error.detail == "period_refresh.overlap"
    assert "supply a later period of a new snapshot" in str(error)
    error = refusal_of(
        lambda: require_success(refresh.refresh(SERIES[6:12], period_window(6, 12, "snap_1")))
    )
    assert error.detail == "period_refresh.overlap"
    assert refresh.posterior == before  # a refused period changes nothing

    other = PeriodPrior.isotropic(3, 1.0, 4.0, 1.5)
    error = refusal_of(lambda: refresh.summary_under(other))
    assert error.detail == "period_refresh.prior_changed"
    assert "rebuild from every retained block under the new prior" in str(error)
    assert refresh.summary_under(stated_prior()) == 4
    # The named next attempt: rebuild from the retained blocks under the new prior.
    refresh.reprior(other)
    rebuilt = posterior_mean(lag_rows(2, 6), [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    assert refresh.posterior.mean == pytest.approx(rebuilt, abs=1e-9)
    assert refresh.posterior.shape == pytest.approx(4.0 + 4 / 2)

    narrow = PeriodPrior.isotropic(2, 1.0, 3.0, 2.0)
    error = refusal_of(
        lambda: PeriodRefresh.start(
            SERIES[0:6],
            series_id="v",
            lags=2,
            prior=narrow,
            window=period_window(0, 6, "snap_1"),
        )
    )
    assert error.detail == "period_refresh.start"


def test_period_refresh_eviction_rebuilds_both_summaries():
    refresh = started(invariant=True)
    assert refresh.evict_row(2) == "recomputed"
    kept = lag_rows(3, 6)
    expected = posterior_mean(kept, [[0.5, 0, 0], [0, 0.4, 0], [0, 0, 0.3]])
    assert refresh.posterior.n == 3
    assert refresh.posterior.mean == pytest.approx(expected, abs=1e-9)
    assert refresh.check_against_fresh() is True
    error = refusal_of(lambda: refresh.evict_row(2))
    assert error.detail == "period_refresh.evict"


def test_period_refresh_ledger_is_recomputed_by_an_independent_consumer():
    refresh = started(invariant=True)
    require_success(refresh.refresh(SERIES[6:12], period_window(6, 12, "snap_2")))
    consumed = consume_period_refresh_artifact(bytes(refresh.export()))
    assert consumed.standing == "declared_invariant"
    assert consumed.rows_used == 10
    assert consumed.live_snapshots == ("snap_1", "snap_2")
    assert [e.outcome for e in consumed.events] == ["start", "extended"]
    assert consumed.events[1].period == (6, 12)
    assert consumed.posterior.mean == pytest.approx(refresh.posterior.mean, abs=1e-9)
    assert consumed.posterior.mean == pytest.approx(
        [0.3515871568250203, 0.004469720612162134, 0.7997133706820022], abs=1e-9
    )
    assert consumed.least_squares.beta == pytest.approx(
        [0.47578572103621536, -0.12081675084793765, 0.8347229368587971], abs=1e-9
    )
    assert consumed.prior_digest == refresh.prior_digest

    restarted = started(invariant=False)
    require_success(restarted.refresh(SERIES[6:12], period_window(6, 12, "snap_2")))
    consumed = consume_period_refresh_artifact(bytes(restarted.export()))
    assert [e.outcome for e in consumed.events] == ["start", "restarted"]
    assert consumed.live_snapshots == ("snap_2",)
    assert consumed.rows_used == 4


def test_period_refresh_tampered_ledger_is_refused_by_the_consumer():
    refresh = started(invariant=True)
    require_success(refresh.refresh(SERIES[6:12], period_window(6, 12, "snap_2")))
    blob = bytes(refresh.export())
    for fraction in (0.4, 0.6, 0.8):
        index = int(len(blob) * fraction)
        forged = blob[:index] + bytes([blob[index] ^ 0x01]) + blob[index + 1 :]
        with pytest.raises((CausalSerializationError, TemporalExtensionRefusal)):
            consume_period_refresh_artifact(forged)
    with pytest.raises(CausalSerializationError):
        consume_period_refresh_artifact(blob[:-5])
    with pytest.raises(CausalSerializationError):
        consume_period_refresh_artifact(b"not a ledger")
