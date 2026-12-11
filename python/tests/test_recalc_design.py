"""Checked design reuse with structural truths and source-backed artifact replay."""

import itertools
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent.execution import Execution, ResourceLimits
from antecedent.outcomes import require_success
from antecedent.recalc import RecalcReceipt, RecalcRefusal, ResumeContext, Utility
from antecedent.recalc_design import (
    DesignRequest,
    DesignSession,
    DesignWeakInstrument,
    FrontdoorModel,
    IvModel,
    RdModel,
    consume_design_result,
)


def request(kind="iv", strength=1.0):
    if kind == "iv":
        rows = np.array(
            [
                (z, strength * z + u + 0.5, 2 * (strength * z + u + 0.5) + 0.3 * u + 0.4 * e)
                for _ in range(20)
                for z, u, e in itertools.product([0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0])
            ]
        )
        names, edges, model = ["z", "t", "y"], [("z", "t"), ("t", "y")], IvModel("z")
    elif kind == "rd":
        rows = np.array(
            [
                (r, float(r >= 0), 1 + 2.5 * (r >= 0) + 0.3 * r + 0.8 * (r >= 0) * r + 0.4 * e)
                for _ in range(20)
                for r, e in itertools.product([-0.5, -0.25, 0.25, 0.5], [-1.0, 1.0])
            ]
        )
        names, edges, model = (
            ["r", "t", "y"],
            [("r", "t"), ("r", "y"), ("t", "y")],
            RdModel("r", 0, 1),
        )
    else:
        rows = np.array(
            [
                (t, 0.5 * t + d, 3 * (0.5 * t + d) + 0.4 * e)
                for _ in range(20)
                for t, d, e in itertools.product([0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0])
            ]
        )
        names, edges, model = ["t", "m", "y"], [("t", "m"), ("m", "y")], FrontdoorModel("m")
    return DesignRequest(dict(zip(names, rows.T, strict=True)), edges, "t", "y", model, Utility(1))


def full(r, actual):
    fresh = require_success(DesignSession().execute(r, execution=Execution(seed=3)))
    assert actual.law == fresh.law
    assert actual.decision == fresh.decision
    return fresh


def refused(call, code, detail, stage):
    with pytest.raises(RecalcRefusal) as caught:
        call()
    assert (caught.value.reason_code, caught.value.detail, caught.value.stage) == (
        code,
        detail,
        stage,
    )


@pytest.mark.parametrize(
    "kind,truth,fits", [("iv", 2.0, None), ("rd", 2.5, 1), ("frontdoor", 1.5, 2)]
)
def test_design_native_iv_rd_frontdoor_counts_and_truth(kind, truth, fits):
    r = request(kind)
    result = require_success(DesignSession().execute(r, execution=Execution(seed=3)))
    assert result.law.ate == pytest.approx(truth, abs=1e-11)
    counts = result.receipt.totals
    assert counts.model_fits >= 2 if fits is None else counts.model_fits == fits
    assert counts.fold_fits == counts.reweights == 0
    assert counts.law_summaries == 1
    if kind == "iv":
        assert result.law.std_error is None
        # Independent Wald ratio using the two instrument groups.
        z, t, y = (r.data[n] for n in ("z", "t", "y"))
        assert result.law.ate == pytest.approx(
            (y[z == 1].mean() - y[z == 0].mean()) / (t[z == 1].mean() - t[z == 0].mean())
        )
    full(r, result)


@pytest.mark.parametrize("kind", ["iv", "rd", "frontdoor"])
def test_design_utility_reuse_and_full_rerun(kind):
    r = request(kind)
    session = DesignSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    assert (
        require_success(session.execute(r, execution=Execution(seed=3))).receipt.totals.total == 0
    )
    changed = replace(r, utility=Utility(3, 0.2))
    result = require_success(session.execute(changed, execution=Execution(seed=3)))
    assert result.receipt.totals.total == result.receipt.totals.decisions == 1
    full(changed, result)


@pytest.mark.parametrize("kind", ["iv", "rd", "frontdoor"])
def test_design_changed_inputs_refit(kind):
    r = request(kind)
    session = DesignSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    changed = replace(r, data={**r.data, "y": 2 * r.data["y"]})
    result = require_success(session.execute(changed, execution=Execution(seed=3)))
    assert result.receipt.totals.model_fits > 0
    full(changed, result)


def test_design_weak_iv_retains_point_diagnostics_and_previous_state():
    session = DesignSession()
    strong = request()
    require_success(session.execute(strong, execution=Execution(seed=3)))
    before = session.identities
    with pytest.raises(DesignWeakInstrument) as caught:
        require_success(session.execute(request(strength=0.001), execution=Execution(seed=3)))
    error = caught.value
    assert (error.reason_code, error.detail, error.stage) == (
        "route_not_supported",
        reason_details.recalc.IV_DECISION_UNAVAILABLE,
        "decision",
    )
    assert error.point == pytest.approx(2.0, abs=1e-9)
    assert error.model_fits >= 2
    # Independent first-stage F: OLS of t on (1, z), F = beta^2 * Sxx / s^2 with n - 2 df.
    weak = request(strength=0.001).data
    z, t = weak["z"], weak["t"]
    sxx = ((z - z.mean()) ** 2).sum()
    beta = ((z - z.mean()) * (t - t.mean())).sum() / sxx
    resid = t - t.mean() - beta * (z - z.mean())
    f_independent = beta**2 * sxx / ((resid**2).sum() / (len(z) - 2))
    diagnostics = error.diagnostics
    assert diagnostics["f_statistic"] == pytest.approx(f_independent, rel=1e-6)
    assert (diagnostics["df1"], diagnostics["df2"]) == (1, len(z) - 2)
    # An instrument this weak cannot bound the effect: the AR set is the whole line.
    assert diagnostics["anderson_rubin"]["lower"] == "negative_infinity"
    assert diagnostics["anderson_rubin"]["upper"] == "positive_infinity"
    assert diagnostics["uncertainty_withheld"] is None
    assert session.identities == before and session.is_live
    assert (
        require_success(session.execute(strong, execution=Execution(seed=3))).receipt.totals.total
        == 0
    )


@pytest.mark.parametrize("kind", ["iv", "rd", "frontdoor"])
def test_design_source_backed_replay_and_mismatch_refusals_fresh_process(kind, tmp_path):
    r = request(kind)
    session = DesignSession()
    result = require_success(session.execute(r, execution=Execution(seed=3)))
    artifact = bytes(session.export(execution=Execution(seed=3)))
    replay = require_success(consume_design_result(artifact, r, execution=Execution(seed=3)))
    assert replay.session.is_live
    assert replay.result.law == result.law
    assert replay.result.receipt.totals.model_fits > 0
    assert (
        require_success(replay.session.execute(r, execution=Execution(seed=3))).receipt.totals.total
        == 0
    )
    refused(
        lambda: require_success(consume_design_result(artifact, None, execution=Execution(seed=3))),
        "score_table_unavailable",
        reason_details.recalc.DESIGN_DATA_UNAVAILABLE,
        "data_snapshot",
    )
    refused(
        lambda: require_success(
            consume_design_result(
                artifact,
                replace(r, data={**r.data, "y": 2 * r.data["y"]}),
                execution=Execution(seed=3),
            )
        ),
        "invalid_argument",
        reason_details.recalc.DESIGN_ARTIFACT_MISMATCH,
        "score_artifact",
    )
    refused(
        lambda: require_success(consume_design_result(artifact, r, execution=Execution(seed=4))),
        "invalid_argument",
        reason_details.recalc.DESIGN_ARTIFACT_MISMATCH,
        "score_artifact",
    )
    if kind == "rd":
        refused(
            lambda: require_success(
                consume_design_result(
                    artifact, replace(r, model=RdModel("r", 0, 0.75)), execution=Execution(seed=3)
                )
            ),
            "invalid_argument",
            reason_details.recalc.DESIGN_ARTIFACT_MISMATCH,
            "score_artifact",
        )
    path = tmp_path / "result.artifact"
    path.write_bytes(artifact)
    source = tmp_path / "data.json"
    source.write_text(json.dumps({n: v.tolist() for n, v in r.data.items()}))
    script = "from antecedent.outcomes import require_success\nfrom antecedent.execution import Execution\nimport json, sys\nfrom antecedent.recalc import Utility\nfrom antecedent.recalc_design import *\nk = sys.argv[3]\ndata = json.load(open(sys.argv[2]))\nmodel = {'iv': IvModel('z'), 'rd': RdModel('r', 0, 1), 'frontdoor': FrontdoorModel('m')}[k]\nedges = {'iv': [('z', 't'), ('t', 'y')], 'rd': [('r', 't'), ('r', 'y'), ('t', 'y')], 'frontdoor': [('t', 'm'), ('m', 'y')]}[k]\nr = DesignRequest(data, edges, 't', 'y', model, Utility(1))\np = require_success(consume_design_result(open(sys.argv[1], 'rb').read(), r, execution=Execution(seed=3)))\nassert p.session.is_live and p.result.receipt.totals.model_fits > 0\nreused = require_success(p.session.execute(r, execution=Execution(seed=3))).receipt.totals.total\nprint(json.dumps({'point': p.result.law.ate, 'fits': p.result.receipt.totals.model_fits, 'reused': reused, 'digest': p.artifact_digest}))\n"
    ran = subprocess.run(
        [sys.executable, "-c", script, str(path), str(source), kind],
        check=True,
        capture_output=True,
        text=True,
    )
    child = json.loads(ran.stdout)
    assert child["point"] == pytest.approx(result.law.ate, abs=1e-11)
    assert child["fits"] == replay.result.receipt.totals.model_fits
    assert child["reused"] == 0 and child["digest"] == replay.artifact_digest


@pytest.mark.parametrize("kind", ["iv", "rd", "frontdoor"])
def test_design_receipt_only_boundary_and_supplied_raw_refit(kind):
    r = request(kind)
    first = require_success(DesignSession().execute(r, execution=Execution(seed=3)))
    receipt = require_success(RecalcReceipt.consume(bytes(first.receipt.export())))
    empty = require_success(DesignSession.resume(receipt, ResumeContext(portable_fit=True)))
    refused(
        lambda: require_success(empty.execute(r, execution=Execution(seed=3))),
        "score_table_unavailable",
        reason_details.recalc.UNAVAILABLE_DATA,
        "data_snapshot",
    )
    restored = require_success(DesignSession.resume(receipt, ResumeContext(supplied_data=True)))
    result = require_success(restored.execute(r, execution=Execution(seed=3)))
    assert restored.is_live and result.receipt.totals.model_fits > 0
    full(r, result)


def test_design_resource_guards_and_native_capabilities():
    from antecedent.errors import CausalResourceError
    from antecedent.recalc_capabilities import (
        Family,
        Operation,
        RetainedKind,
        require_adapter,
        retained_kind,
    )
    from antecedent.recalc_design import _spec

    r = request()
    session = DesignSession()
    assert retained_kind(session) == RetainedKind.READABLE
    # The native copy is refused against the caller's budget before any column is taken.
    with pytest.raises(CausalResourceError) as caught:
        require_success(
            session._handle.execute(
                ["z", "t", "y"],
                [np.zeros(1), np.zeros(100_001), np.zeros(1)],
                _spec(r),
                memory_limit_bytes=800_000,
            )
        )
    assert caught.value.reason_code == "execution_resource_limit"
    assert reason_details.recalc.MEMORY_BUDGET_EXCEEDED in str(caught.value)
    with pytest.raises(CausalResourceError, match=reason_details.recalc.MEMORY_BUDGET_EXCEEDED):
        require_success(
            session.execute(r, execution=Execution(limits=ResourceLimits(memory_bytes=1)))
        )
    assert not session.is_live
    require_success(session.execute(r, execution=Execution(seed=3)))
    assert retained_kind(session) == RetainedKind.LIVE_DESIGN
    assert require_adapter(Family.DESIGN, Operation.UTILITY, session).state_type is DesignSession
    restored = require_success(
        DesignSession.resume(session.identities, ResumeContext(portable_fit=True))
    )
    assert retained_kind(restored) == RetainedKind.READABLE


def test_design_typed_invalid_design_refusals():
    r = request("rd")
    session = DesignSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    identities = session.identities
    refused(
        lambda: require_success(
            session.execute(replace(r, model=RdModel("r", 0, -1)), execution=Execution(seed=3))
        ),
        "invalid_argument",
        reason_details.recalc.INVALID_RD_WINDOW,
        "query",
    )
    assert session.identities == identities and session.is_live


@pytest.mark.parametrize("kind", ["iv", "rd", "frontdoor"])
def test_design_original_artifact_independent_consumer_fresh_process(kind, tmp_path):
    session = DesignSession()
    require_success(session.execute(request(kind), execution=Execution(seed=3)))
    path = tmp_path / "original.artifact"
    path.write_bytes(bytes(session.export(execution=Execution(seed=3))))
    script = """import antecedent as a,json,sys
r=a.artifacts.accept(open(sys.argv[1],'rb').read(), replay=True)
if sys.argv[2]=='rd': assert 'dependencies.checked_rd_operation' in r['not_replayable']
print(json.dumps({'replayed':r['replayed'],'not_replayable':r['not_replayable']}))
"""
    ran = subprocess.run(
        [sys.executable, "-c", script, str(path), kind], check=True, capture_output=True, text=True
    )
    accepted = json.loads(ran.stdout)
    if kind == "rd":
        assert "dependencies.checked_rd_operation" in accepted["not_replayable"]
    else:
        # A checked estimator operation replays from its retained inputs.
        assert accepted == {"replayed": "true", "not_replayable": ""}
