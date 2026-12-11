"""Shared selective DR execution, structural truth and portable boundaries."""

import json
import subprocess
import sys
from dataclasses import replace

import antecedent as ac
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent.errors import CausalResourceError, CausalValueError
from antecedent.estimators import DML, DRLearner
from antecedent.execution import Execution
from antecedent.learners import Auto, Linear, Logistic, Ridge
from antecedent.outcomes import require_success
from antecedent.recalc import (
    RecalcReceipt,
    RecalcRefusal,
    ResumeContext,
    Stage,
    TargetWeights,
    Utility,
)
from antecedent.recalc_capabilities import (
    Family,
    Operation,
    RetainedKind,
    require_adapter,
    retained_kind,
)
from antecedent.recalc_dr import DrRequest, DrSession, _spec


def request(cate=False):
    rng = np.random.default_rng(61)
    n = 840
    z = np.tile([-1.0, 0.0, 1.0], n // 3)
    w = np.tile(np.linspace(-1, 1, 20), n // 20)
    t = (rng.random(n) < 1 / (1 + np.exp(-0.4 * z + 0.2 * w))).astype(float)
    y = z - 0.5 * w + t * (2 + 0.4 * z - 0.2 * w)
    model = (DRLearner if cate else DML)(outcome=Linear(), treatment=Logistic(), folds=3)
    if cate:
        model = replace(model, final_learner=Linear())
    return DrRequest(
        {"z": z, "w": w, "t": t, "y": y},
        [("z", "t"), ("w", "t"), ("z", "y"), ("w", "y"), ("t", "y")],
        "t",
        "y",
        Utility(1),
        model,
    )


def full(request, actual, seed=3):
    expected = require_success(DrSession().execute(request, execution=Execution(seed=seed)))
    assert actual.law.ate == pytest.approx(expected.law.ate, abs=1e-11)
    assert actual.law.std_error == pytest.approx(expected.law.std_error, abs=1e-11)
    assert actual.decision == expected.decision
    return expected


def refusal(call, code, detail, stage):
    with pytest.raises(RecalcRefusal) as caught:
        call()
    error = caught.value
    assert (error.reason_code, error.detail, error.stage) == (code, detail, stage)


@pytest.mark.parametrize("cate", [False, True])
def test_dr_native_dml_cate_counts_and_full_rerun(cate):
    r = request(cate)
    session = DrSession()
    result = require_success(session.execute(r, execution=Execution(seed=3)))
    truth = 2 + 0.4 * r.data["z"] - 0.2 * r.data["w"]
    assert session.score_contrast() == pytest.approx(truth, abs=1e-10)
    assert result.law.ate == pytest.approx(np.mean(truth), abs=1e-10)
    assert result.receipt.totals.fold_fits == 9
    assert result.receipt.totals.model_fits == int(cate)
    assert result.receipt.totals.score_computations == 2
    existing = require_success(
        ac.analyze(
            r.data,
            graph=r.edges,
            query=ac.AverageEffect(treatment="t", outcome="y"),
            estimator=r.estimator,
            refute=False,
            execution=ac.Execution(seed=3),
        )
    )
    assert result.law.ate == pytest.approx(existing.effect, abs=1e-10)
    assert result.law.std_error == pytest.approx(existing.estimate.se_analytic, abs=1e-10)
    full(r, result)


@pytest.mark.parametrize("cate", [False, True])
def test_dr_utility_and_same_row_target_reuse_scores(cate):
    r = request(cate)
    session = DrSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    changed = replace(r, utility=Utility(3, 0.2))
    result = require_success(session.execute(changed, execution=Execution(seed=3)))
    assert result.receipt.totals.total == 1
    full(changed, result)
    weights = np.exp(0.3 * r.data["z"])
    changed = replace(changed, target=TargetWeights(weights, ("z",)))
    result = require_success(session.execute(changed, execution=Execution(seed=3)))
    phi = np.asarray(session.score_contrast())
    mean = np.average(phi, weights=weights)
    se = np.sqrt(len(phi) / (len(phi) - 1) * np.sum((weights / sum(weights) * (phi - mean)) ** 2))
    assert result.law.ate == pytest.approx(mean, abs=1e-11)
    assert result.law.std_error == pytest.approx(se, abs=1e-11)
    assert result.receipt.totals.fold_fits == result.receipt.totals.model_fits == 0
    full(changed, result)


@pytest.mark.parametrize("mutation", ["data", "graph", "folds", "rng", "learner"])
def test_dr_changed_snapshot_graph_folds_rng_learner_refit(mutation):
    r = request(True)
    session = DrSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    seed = 3
    if mutation == "data":
        r = replace(r, data={**r.data, "y": r.data["y"] + 0.2 * r.data["t"]})
    elif mutation == "graph":
        r = replace(r, edges=[*r.edges, ("z", "w")])
    elif mutation == "folds":
        r = replace(r, estimator=replace(r.estimator, folds=4))
    elif mutation == "rng":
        seed = 7
    else:
        r = replace(r, estimator=replace(r.estimator, outcome=Ridge(penalty=0.05)))
    result = require_success(session.execute(r, execution=Execution(seed=seed)))
    assert result.receipt.totals.fold_fits == 3 * r.estimator.folds
    assert result.receipt.totals.model_fits == 1
    full(r, result, seed)


def test_dr_complete_case_rows_and_fold_identity():
    r = request()
    data = {name: np.array(value, copy=True) for name, value in r.data.items()}
    data["y"][1] = np.nan
    data["z"][7] = np.nan
    r = replace(r, data=data)
    session = DrSession()
    first = require_success(session.execute(r, execution=Execution(seed=3)))
    assert session.row_ids == tuple(i for i in range(840) if i not in (1, 7))
    assert len(session.score_contrast()) == 838
    changed = replace(r, target=TargetWeights(np.ones(838), ("z",)))
    second = require_success(session.execute(changed, execution=Execution(seed=3)))
    assert second.receipt.totals.fold_fits == 0
    assert (
        first.receipt.requested[Stage.LEARNER_FOLDS_RNG]
        == second.receipt.requested[Stage.LEARNER_FOLDS_RNG]
    )
    full(changed, second)


def test_dr_cate_predict_named_schema_zero_fits_independent_truth():
    r = request(True)
    session = DrSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    rows = [[-1, -0.5], [0, 0], [1, 0.5]]
    assert session.prediction_columns == ("z", "w")
    result = require_success(session.predict(rows, columns=("z", "w")))
    assert result.values == pytest.approx([1.7, 2, 2.3], abs=1e-10)
    assert result.model_fits == 0
    assert result.to_dict()["uncertainty"]["status"] == "unavailable"
    fresh = DrSession()
    require_success(fresh.execute(r, execution=Execution(seed=3)))
    assert result.values == pytest.approx(
        require_success(fresh.predict(rows, columns=("z", "w"))).values
    )


@pytest.mark.parametrize("cate", [False, True])
def test_dr_portable_scores_and_predictor_fresh_process(tmp_path, cate):
    r = request(cate)
    session = DrSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    scores = session.export_scores()
    model = session.export_predictor(source=r.data) if cate else None
    if model is not None:
        assert model.features == ("z", "w")
        altered = {name: values.copy() for name, values in r.data.items()}
        altered["y"][0] += 1.0
        refusal(
            lambda: session.export_predictor(source=altered),
            "invalid_argument",
            reason_details.recalc.DR_SOURCE_MISMATCH,
            "data_snapshot",
        )
    else:
        refusal(
            session.export_predictor,
            "route_not_supported",
            reason_details.recalc.DR_PREDICTOR_UNAVAILABLE,
            "score_artifact",
        )
    (tmp_path / "scores").write_bytes(bytes(scores.export()))
    if model is not None:
        (tmp_path / "model").write_bytes(bytes(model.export()))
    script = "from antecedent.outcomes import require_success\nimport json, sys\nfrom antecedent.recalc_cell import FrozenScores\nfrom antecedent.prediction import FittedEffectModel\nfrom antecedent.recalc import Utility\nfrom pathlib import Path\np = Path(sys.argv[1])\nf = FrozenScores.load((p / 'scores').read_bytes(), expected_identity=sys.argv[2])\ns = require_success(f.resume(variables=['z', 'w', 't', 'y'], edges=[('z', 't'), ('w', 't'), ('z', 'y'), ('w', 'y'), ('t', 'y')], utility=Utility(1), quantity='average_effect', expected_identity=sys.argv[2]))\nr = s.retarget()\nvalues = None\nif (p / 'model').exists():\n    m = FittedEffectModel.load((p / 'model').read_bytes())\n    values = require_success(m.predict({'z': [-1, 0, 1], 'w': [-0.5, 0, 0.5]})).values\nprint(json.dumps({'ate': r.law.ate, 'fits': r.receipt.totals.fold_fits, 'values': values}))\n"
    ran = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), scores.identity],
        check=True,
        capture_output=True,
        text=True,
    )
    wire = json.loads(ran.stdout)
    assert wire["ate"] == pytest.approx(2)
    assert wire["fits"] == 0
    if cate:
        assert wire["values"] == pytest.approx([1.7, 2, 2.3], abs=1e-10)
    else:
        assert wire["values"] is None


def test_dr_receipt_only_resume_refuses_and_supplied_data_refits(tmp_path):
    r = request(True)
    result = require_success(DrSession().execute(r, execution=Execution(seed=3)))
    receipt = require_success(
        RecalcReceipt.consume(
            bytes(result.receipt.export()), expected_identity=result.receipt.identity
        )
    )
    resumed = require_success(
        DrSession.resume(
            receipt,
            ResumeContext(
                portable_fit=True,
                portable_scores=True,
                supplied_provider=True,
                scores_snapshot_bound=True,
            ),
        )
    )
    assert not resumed.is_live
    refusal(
        lambda: require_success(resumed.execute(r, execution=Execution(seed=3))),
        "score_table_unavailable",
        reason_details.recalc.UNAVAILABLE_DATA,
        "data_snapshot",
    )
    resumed = require_success(DrSession.resume(receipt, ResumeContext(supplied_data=True)))
    rerun = require_success(resumed.execute(r, execution=Execution(seed=3)))
    assert rerun.receipt.totals.fold_fits == 9
    assert rerun.receipt.totals.model_fits == 1
    full(r, rerun)
    (tmp_path / "receipt").write_bytes(bytes(receipt.export()))
    script = "from antecedent.outcomes import require_success\nfrom antecedent.execution import Execution\nimport json, sys, numpy as np\nfrom pathlib import Path\nfrom antecedent.recalc import RecalcReceipt, ResumeContext, RecalcRefusal, Utility\nfrom antecedent.recalc_dr import DrRequest, DrSession\nfrom antecedent.estimators import DRLearner\nfrom antecedent.learners import Linear, Logistic\nrng = np.random.default_rng(61)\nn = 840\nz = np.tile([-1.0, 0.0, 1.0], n // 3)\nw = np.tile(np.linspace(-1, 1, 20), n // 20)\nt = (rng.random(n) < 1 / (1 + np.exp(-0.4 * z + 0.2 * w))).astype(float)\ny = z - 0.5 * w + t * (2 + 0.4 * z - 0.2 * w)\nr = DrRequest({'z': z, 'w': w, 't': t, 'y': y}, [('z', 't'), ('w', 't'), ('z', 'y'), ('w', 'y'), ('t', 'y')], 't', 'y', Utility(1), DRLearner(outcome=Linear(), treatment=Logistic(), final_learner=Linear(), folds=3))\na = require_success(RecalcReceipt.consume(Path(sys.argv[1]).read_bytes()))\ns = require_success(DrSession.resume(a, ResumeContext(portable_fit=True, portable_scores=True, supplied_provider=True, scores_snapshot_bound=True)))\ntry:\n    require_success(s.execute(r, execution=Execution(seed=3)))\nexcept RecalcRefusal as e:\n    detail = e.detail\nelse:\n    raise AssertionError('historical receipt recreated executable state')\ns = require_success(DrSession.resume(a, ResumeContext(supplied_data=True)))\nran = require_success(s.execute(r, execution=Execution(seed=3)))\nchecked = require_success(RecalcReceipt.consume(ran.receipt.export(), expected_identity=ran.receipt.identity))\nassert checked.loaded and checked.totals == ran.receipt.totals\nassert not ran.receipt.loaded\nprint(json.dumps({'detail': detail, 'folds': ran.receipt.totals.fold_fits, 'models': ran.receipt.totals.model_fits, 'ate': ran.law.ate}))\n"
    ran = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "receipt")],
        check=True,
        text=True,
        capture_output=True,
    )
    wire = json.loads(ran.stdout)
    assert wire == {
        "detail": reason_details.recalc.UNAVAILABLE_DATA,
        "folds": 9,
        "models": 1,
        "ate": pytest.approx(2),
    }


def test_dr_unsupported_score_target_and_prediction_preserve_state():
    r = request(True)
    session = DrSession()
    require_success(session.execute(r, execution=Execution(seed=3)))
    before = session.identities
    unsupported = request()
    unsupported = replace(
        unsupported, estimator=replace(unsupported.estimator, score="partially_linear")
    )
    refusal(
        lambda: require_success(session.execute(unsupported, execution=Execution(seed=3))),
        "route_not_supported",
        reason_details.recalc.UNSUPPORTED_REQUEST,
        "treatment_grid",
    )
    for rows, names in [([[0, 0]], ["w", "z"]), ([[0]], ["z", "w"]), ([[np.nan, 0]], ["z", "w"])]:
        refusal(
            lambda rows=rows, names=names: require_success(session.predict(rows, columns=names)),
            "invalid_argument",
            reason_details.recalc.DR_PREDICTION_SCHEMA_MISMATCH,
            "score_artifact",
        )
    unsupported = replace(r, estimator=replace(r.estimator, outcome=Auto()))
    refusal(
        lambda: require_success(session.execute(unsupported, execution=Execution(seed=3))),
        "route_not_supported",
        reason_details.recalc.UNSUPPORTED_REQUEST,
        "treatment_grid",
    )
    assert session.identities == before
    marginal = DrSession()
    require_success(marginal.execute(request(), execution=Execution(seed=3)))
    refusal(
        lambda: require_success(marginal.predict([[0, 0]], columns=["z", "w"])),
        "route_not_supported",
        reason_details.recalc.DR_PREDICTOR_UNAVAILABLE,
        "score_artifact",
    )
    invalid = replace(r, target=TargetWeights(np.ones(1), ("z",)))
    refusal(
        lambda: require_success(session.execute(invalid, execution=Execution(seed=3))),
        "invalid_argument",
        reason_details.recalc.INVALID_TARGET_WEIGHTS,
        "target_population",
    )
    refusal(
        lambda: require_success(session.predict([[5, 0]], columns=["z", "w"])),
        "route_not_supported",
        reason_details.recalc.DR_PREDICTION_OUT_OF_SUPPORT,
        "score_artifact",
    )
    no_arm = replace(r, data={**r.data, "t": np.zeros(840)})
    refusal(
        lambda: require_success(session.execute(no_arm, execution=Execution(seed=3))),
        "arm_not_populated",
        reason_details.recalc.DR_ARM_NOT_POPULATED,
        "score_artifact",
    )
    malformed = replace(r, edges=[*r.edges, ("y", "t")])
    refusal(
        lambda: require_success(session.execute(malformed, execution=Execution(seed=3))),
        "invalid_argument",
        reason_details.recalc.INVALID_GRAPH,
        "graph",
    )
    invalid_query = replace(r, treatment="y")
    refusal(
        lambda: require_success(session.execute(invalid_query, execution=Execution(seed=3))),
        "invalid_argument",
        reason_details.recalc.INVALID_QUERY,
        "query",
    )
    assert session.identities == before
    prediction = require_success(session.predict([[0, 0]], columns=["z", "w"]))
    assert prediction.values == pytest.approx([2])
    assert prediction.model_fits == 0
    assert (
        require_success(session.execute(r, execution=Execution(seed=3))).receipt.totals.total == 0
    )


def test_dr_bounded_native_input_and_learner_configs():
    r = request()
    session = DrSession()
    spec = json.dumps(_spec(r))
    with pytest.raises(CausalResourceError) as caught:
        require_success(
            session._handle.execute(
                ["z", "w", "t", "y"],
                [np.zeros(1), np.zeros(100001), np.zeros(1), np.zeros(1)],
                spec,
                memory_limit_bytes=800_000,
            )
        )
    assert caught.value.reason_code == "execution_resource_limit"
    assert reason_details.recalc.MEMORY_BUDGET_EXCEEDED in str(caught.value)
    # The public declaration refuses a one-fold cross-fit before any request exists; the native
    # boundary independently refuses the same count in a request spelled directly.
    with pytest.raises(ValueError, match="at least 2"):
        replace(r.estimator, folds=1)
    one_fold = _spec(r)
    one_fold["config"] = {**one_fold["config"], "folds": 1}
    with pytest.raises(CausalValueError) as caught:
        require_success(
            session._handle.execute(
                list(r.data),
                [np.asarray(column) for column in r.data.values()],
                json.dumps(one_fold),
            )
        )
    assert caught.value.reason_code == "invalid_argument"
    assert reason_details.recalc.DR_INVALID_FOLDS in str(caught.value)
    cate = DrSession()
    require_success(cate.execute(request(True), execution=Execution(seed=3)))

    class NonIterable(list):
        def __iter__(self):
            raise AssertionError("native bounds must use actual list items")

    report, error = require_success(
        cate._handle.predict(NonIterable([NonIterable([0, 0])]), ["z", "w"])
    )
    assert error is None
    assert json.loads(report)["model_fits"] == 0
    with pytest.raises(CausalResourceError) as caught:
        require_success(
            session._handle.predict(
                [[0]] * 100001,
                ["z"],
                memory_limit_bytes=800_000,
            )
        )
    assert caught.value.reason_code == "execution_resource_limit"
    assert reason_details.recalc.MEMORY_BUDGET_EXCEEDED in str(caught.value)


def test_dr_artifact_receipt_count_replay():
    result = require_success(DrSession().execute(request(True), execution=Execution(seed=3)))
    loaded = require_success(
        RecalcReceipt.consume(
            bytes(result.receipt.export()), expected_identity=result.receipt.identity
        )
    )
    assert loaded.totals == result.receipt.totals
    assert loaded.totals.fold_fits == 9
    assert loaded.totals.model_fits == 1


def test_dr_capabilities_inspect_native_score_and_predictor_states():
    empty = DrSession()
    assert retained_kind(empty) == RetainedKind.READABLE
    refusal(
        lambda: require_success(empty.predict([[0, 0]], columns=["z", "w"])),
        "score_table_unavailable",
        reason_details.recalc.NO_LIVE_STATE,
        "score_artifact",
    )
    for cate in [False, True]:
        session = DrSession()
        current = request(cate)
        require_success(session.execute(current, execution=Execution(seed=3)))
        assert retained_kind(session) == RetainedKind.LIVE_SCORES
        adapter = require_adapter(Family.DOUBLY_ROBUST, Operation.DATA, session)
        assert adapter.python_path == "antecedent.recalc_dr.DrSession.execute"
        assert (session._handle.prediction_columns() is not None) == cate
        if cate:
            assert (
                retained_kind(session.export_predictor(source=current.data))
                == RetainedKind.PREDICTOR
            )


def test_dr_composition_bundle_fresh_process_preserves_receipt_and_resumes_scores(tmp_path):
    from antecedent.composition_bundle import Bundle, consume_bundle

    original = request(cate=True)
    session = DrSession()
    result = require_success(session.execute(original, execution=Execution(seed=3)))
    scores = session.export_scores()
    builder = Bundle.builder()
    builder.add_artifact("recalculation_receipt", bytes(result.receipt.export()), node_id="receipt")
    builder.add_artifact("frozen_scores", bytes(scores.export()), node_id="scores")
    builder.connect("receipt", "scores")
    bundle = builder.build()
    checked = require_success(
        consume_bundle(bytes(bundle.export()), expected_identity=bundle.identity)
    )
    checked.require_verified()
    assert checked.node("receipt").facts["execution_status"] == "historical_receipt"
    assert "reusable_state" not in checked.node("receipt").facts
    assert checked.node("scores").facts["reusable_state"] == "frozen_same_row_scores"
    assert "law" not in checked.node("scores").facts
    (tmp_path / "bundle.bin").write_bytes(bytes(bundle.export()))
    (tmp_path / "scores.bin").write_bytes(bytes(scores.export()))
    script = """
import json,sys
from pathlib import Path
from antecedent.composition_bundle import consume_bundle
from antecedent.outcomes import require_success
from antecedent.recalc_cell import resume_from_scores
from antecedent.recalc import Utility,Stage
p=Path(sys.argv[1])
checked=require_success(consume_bundle((p/'bundle.bin').read_bytes(),expected_identity=sys.argv[2]))
checked.require_verified()
resumed=resume_from_scores((p/'scores.bin').read_bytes(), variables=['z','w','t','y'],
    edges=[('z','t'),('w','t'),('z','y'),('w','y'),('t','y')],
    utility=Utility(1),quantity='average_effect',expected_identity=sys.argv[3])
result=resumed.retarget()
assert not result.receipt.loaded
assert result.receipt.entry(Stage.SCORE_ARTIFACT).status.reused
assert result.receipt.counts(Stage.SCORE_ARTIFACT).total==0
assert result.receipt.totals.identifications==1
assert result.receipt.totals.model_fits==0
assert result.receipt.totals.decisions==1
print(json.dumps({'ate':result.law.ate,'fits':result.receipt.totals.fold_fits,
    'reweights':result.receipt.totals.reweights,'new_identity':result.receipt.identity,'past':checked.node('receipt').facts['execution_status']}))
"""
    wire = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", script, str(tmp_path), bundle.identity, scores.identity],
            text=True,
        )
    )
    new_identity = wire.pop("new_identity")
    assert new_identity != result.receipt.identity
    assert result.receipt.totals.fold_fits == 9
    assert result.receipt.totals.model_fits == 1
    assert wire == {
        "ate": pytest.approx(2.0, abs=1e-8),
        "fits": 0,
        "reweights": 1,
        "past": "historical_receipt",
    }


@pytest.mark.parametrize("mutation", ["model", "snapshot"])
def test_dr_bundle_refuses_semantically_changed_resume_state(mutation):
    from antecedent.composition_bundle import Bundle, Failed, consume_bundle

    original = request(cate=True)
    first = require_success(DrSession().execute(original, execution=Execution(seed=3)))
    if mutation == "model":
        changed = replace(original, estimator=replace(original.estimator, folds=4))
    else:
        changed = replace(original, data={**original.data, "y": original.data["y"] + 0.5})
    other = DrSession()
    require_success(other.execute(changed, execution=Execution(seed=3)))
    builder = Bundle.builder()
    builder.add_artifact("recalculation_receipt", bytes(first.receipt.export()), node_id="receipt")
    builder.add_artifact("frozen_scores", bytes(other.export_scores().export()), node_id="scores")
    builder.connect("receipt", "scores")
    bundle = builder.build()
    checked = require_success(
        consume_bundle(bytes(bundle.export()), expected_identity=bundle.identity)
    )
    status = checked.node("scores").status
    assert isinstance(status, Failed)
    assert status.stage == "swapped_evidence"
    assert status.detail == reason_details.composition_bundle.SWAPPED_EVIDENCE
    assert status.code == "external_binding_mismatch"
