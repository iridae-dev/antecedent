"""Prepared programs retain inputs and diagnostics while respecting the current execution."""

from __future__ import annotations

import pytest
from antecedent import CancellationToken, Execution, ResourceLimits
from antecedent import _reason_details as reason_details
from antecedent import mechanism_discrepancy as md
from antecedent import rpcmci_portable as portable
from antecedent import selective_discovery as sd
from antecedent.discovery import RPCMCI
from antecedent.errors import CausalCancelledError

from test_mechanism_discrepancy import YS, YT_BOTH, _one_parent, _protocol
from test_rpcmci_regime_learning import _series
from test_sample_split_analysis import CONTRACT, table


def _cancelled() -> Execution:
    token = CancellationToken()
    token.cancel()
    return Execution(cancel=token)


def test_discrepancy_checks_unit_separation_and_reproduces_the_entire_test() -> None:
    source = _one_parent("source", YS, unit_ids=["a", "b", "c", "d"])
    overlap = _one_parent("target", YT_BOTH, unit_ids=["e", "b", "g", "h"])
    with pytest.raises(md.MechanismDiscrepancyRefusal) as failure:
        md.prepare(source=source, target=overlap, protocol=_protocol())
    assert failure.value.detail == reason_details.mechanism_discrepancy.DEPENDENCE_UNKNOWN

    target = _one_parent("target", YT_BOTH, unit_ids=["e", "f", "g", "h"])
    fresh = md.diagnose_mechanism_discrepancy(source=source, target=target, protocol=_protocol())
    program = md.prepare(source=source, target=target, protocol=_protocol())
    assert bytes(program.run().export()) == bytes(fresh.export())
    with pytest.raises(CausalCancelledError):
        program.run(execution=_cancelled())
    assert bytes(program.run().export()) == bytes(fresh.export())


@pytest.mark.parametrize("explicit", [False, True])
def test_prepared_split_retains_both_parts_and_the_discovery_report(explicit: bool) -> None:
    data = table(1)
    if explicit:
        fresh = sd.discover_on_split(CONTRACT, data, discovery_rows=range(200))
        program = sd.prepare_split(CONTRACT, data, discovery_rows=range(200))
    else:
        fresh = sd.discover_on_split(CONTRACT, data, discovery_fraction=0.4, split_seed=5)
        program = sd.prepare_split(CONTRACT, data, discovery_fraction=0.4, split_seed=5)
    data["x"].fill(0)
    for _ in range(2):
        result = program.run()
        result.verify()
        assert result._handle.receipt_json() == fresh._handle.receipt_json()
        assert result._handle.outcome_json() == fresh._handle.outcome_json()
        assert result.report == fresh.report
        assert result.discovery_row_ids.tobytes() == fresh.discovery_row_ids.tobytes()
        assert result.analysis_row_ids.tobytes() == fresh.analysis_row_ids.tobytes()
        for name in data:
            assert result.discovery[name].tobytes() == fresh.discovery[name].tobytes()
            assert result.analysis[name].tobytes() == fresh.analysis[name].tobytes()


def test_portable_search_keeps_source_and_rechecks_seed_limits_and_cancellation() -> None:
    series = _series(540, 248, 0.0, seed=312)
    series["y"][248:] += 3.0
    config = RPCMCI(n_regimes=2, min_regime_len=55, starts=4, alpha=0.002, switch_penalty=18.0)
    policy = Execution(seed=22, threads=1)
    other = Execution(seed=23, threads=1)
    fresh = config.run_portable(series, execution=policy)
    changed = config.run_portable(series, execution=other)
    program = portable.prepare(config, series, execution=policy)
    series["x"].fill(0)
    for execution, reason in [
        (Execution(limits=ResourceLimits(memory_bytes=1)), "execution_resource_limit"),
        (_cancelled(), "cancelled_no_claim"),
    ]:
        with pytest.raises(portable.LearnedRpcmciRefusal) as failure:
            program.run(execution=execution)
        assert failure.value.reason_code == reason
    assert bytes(program.run(execution=other).export()) == bytes(changed.export())
    result = program.run()
    assert result.report == fresh.report
    assert result.identity == fresh.identity
    assert bytes(result.export()) == bytes(fresh.export())


def test_split_keeps_masked_out_rows_and_unnormalized_weights() -> None:
    from test_survey_weighted_split import contract, survey_weighted_sparse_scm

    data, weights, keep = survey_weighted_sparse_scm(9290586)
    fresh = sd.discover_on_split(
        contract(), data, discovery_fraction=0.5, split_seed=7, weights=weights, mask=keep
    )
    plan = sd.prepare_split(
        contract(), data, discovery_fraction=0.5, split_seed=7, weights=weights, mask=keep
    )
    result = plan.run()
    result.verify_source(data, weights=weights, mask=keep)
    assert result._handle.receipt_json() == fresh._handle.receipt_json()
    assert result._handle.outcome_json() == fresh._handle.outcome_json()
    assert result.analysis_weights is not None and fresh.analysis_weights is not None
    assert result.analysis_weights.tobytes() == fresh.analysis_weights.tobytes()
