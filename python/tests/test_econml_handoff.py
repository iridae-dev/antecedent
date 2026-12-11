"""EconML adjustment-set handoff."""

from __future__ import annotations

import json

import antecedent
import numpy as np
import pytest
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.extensibility import FoldPolicy, ProviderResult, ProviderTrust
from antecedent.external import BoundExternalClaim
from antecedent.external_learners import ExternalAteEstimate
from antecedent.outcomes import require_success
from antecedent.query import Exceedance, ExceedanceGrid

from _repo_text import REPO_ROOT, load_json


def _backdoor_data(n: int = 200) -> dict[str, np.ndarray]:
    z = np.linspace(0.0, 1.0, n, dtype=np.float64)
    t = (z > 0.5).astype(np.float64)
    y = 1.0 + 2.0 * t + 3.0 * z
    return {"t": t, "y": y, "z": z}


def _backdoor_graph() -> antecedent.Dag:
    return antecedent.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])


def _backdoor_identified():
    return antecedent.identify(
        graph=_backdoor_graph(), query=antecedent.AverageEffect(treatment="t", outcome="y")
    )


def test_adjustment_api_keeps_econml_aliases_and_tool() -> None:
    spec = antecedent.handoff.adjustment(_backdoor_identified())
    assert type(spec) is antecedent.handoff.AdjustmentHandoff
    assert antecedent.handoff.econml is antecedent.handoff.adjustment
    assert antecedent.handoff.EconMLSpec is antecedent.handoff.AdjustmentHandoff
    assert antecedent.handoff.EconMLProviderAdapter is antecedent.handoff.AdjustmentProviderAdapter
    assert spec.tool == "antecedent.handoff.EconMLSpec"
    assert dict(spec.spec.provenance) == {"adapter": "antecedent.handoff.EconMLSpec"}


def test_adjustment_columns_keep_the_econml_and_named_layouts() -> None:
    spec = antecedent.handoff.adjustment(_backdoor_identified())
    data = _backdoor_data()
    econml_cols = spec.columns(data)
    assert set(econml_cols) == {"Y", "T", "W"}
    named = spec.columns(data, layout="named")
    assert set(named) == {"outcome", "treatment", "confounders", "modifiers", "weights", "origins"}
    np.testing.assert_array_equal(named["outcome"], econml_cols["Y"])
    np.testing.assert_array_equal(named["treatment"], econml_cols["T"])
    np.testing.assert_array_equal(named["confounders"], econml_cols["W"])
    assert named["modifiers"] is None and named["weights"] is None and named["origins"] is None
    with pytest.raises(antecedent.errors.CausalValueError, match="layout"):
        spec.columns(data, layout="sklearn")  # type: ignore[arg-type]


def test_adjustment_provider_run_records_the_default_and_a_caller_tool() -> None:
    identified = _backdoor_identified()
    spec = antecedent.handoff.adjustment(identified)
    data = _backdoor_data()

    def fit(columns, request):
        assert "Y" in columns and "outcome" not in columns
        return {"learner": "caller.learner", "effect": 1.0, "label": "ate"}

    default_run = require_success(spec.as_provider(fit).execute({"data": data}))
    assert default_run.provenance["adapter"] == "antecedent.handoff.EconMLProviderAdapter"
    assert default_run.provenance["tool"] == "antecedent.handoff.EconMLSpec"
    custom = antecedent.handoff.adjustment(identified, tool="caller.learner")
    assert dict(custom.spec.provenance) == {"adapter": "caller.learner"}
    custom_run = require_success(custom.as_provider(fit).execute({"data": data}))
    assert custom_run.provenance["adapter"] == "caller.learner"
    assert custom_run.provenance["tool"] == "caller.learner"


def test_backdoor_ate_emits_adjustment_set() -> None:
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    identified = antecedent.identify(graph=_backdoor_graph(), query=query)
    spec = antecedent.handoff.econml(identified)
    assert spec.treatment == "t"
    assert spec.outcome == "y"
    assert spec.confounders == ("z",)
    assert spec.identifier == "backdoor.adjustment"
    assert "Identified" in spec.status
    cols = spec.columns(_backdoor_data())
    assert cols["T"].shape == cols["Y"].shape
    assert cols["W"].shape == (200, 1)
    np.testing.assert_array_equal(cols["W"][:, 0], _backdoor_data()["z"])


def test_econml_runtime_adapter_registers_and_round_trips_attested_artifact(monkeypatch) -> None:
    import hashlib

    import antecedent.extensibility as extension
    from antecedent.extensibility import (
        ProviderRegistry,
        ProviderTrust,
        ProviderVerificationFixture,
    )

    data = _backdoor_data()
    identified = antecedent.identify(
        graph=_backdoor_graph(),
        query=antecedent.AverageEffect(treatment="t", outcome="y"),
    )
    spec = antecedent.handoff.econml(identified)
    seen = {}

    def caller_fit(columns, request):
        seen["columns"] = columns
        seen["request"] = request
        return {
            "learner": "econml.dml.CausalForestDML",
            "learner_config": {"n_estimators": 5},
            "effect": 2.0,
            "interval": [1.5, 2.5],
            "label": "ate",
        }

    class EconMLEntryPoint:
        value = "caller_package:create_econml_provider"

        def load(self):
            return lambda: spec.as_provider(caller_fit)

    class EntryPoints:
        def select(self, *, group, name):
            assert (group, name) == ("antecedent.providers", "econml")
            return [EconMLEntryPoint()]

    monkeypatch.setattr(extension.metadata, "entry_points", lambda: EntryPoints())
    registry = ProviderRegistry()
    registry.load_entry_point("econml")
    executed = require_success(registry.execute("econml", {"data": data}))
    loaded = require_success(antecedent.load(executed.artifact))
    assert seen["columns"]["W"].shape == (len(data["t"]), 1)
    assert loaded.calibration.status == "not_measured"
    assert loaded.calibration.reason == "attested_not_reverifiable"
    assert executed.trust is ProviderTrust.EXTERNALLY_ATTESTED
    assert executed.provenance["adapter"] == "antecedent.handoff.EconMLProviderAdapter"
    assert executed.provenance["entry_point"] == EconMLEntryPoint.value

    # Reference receipt is prepared independently of the provider execution.
    expected_artifact = bytes(
        spec.attach(
            learner="econml.dml.CausalForestDML",
            learner_config={"n_estimators": 5},
            effect=2.0,
            interval=[1.5, 2.5],
            data=data,
            label="ate",
        ).export()
    )
    report = registry.verify(
        "econml",
        [
            ProviderVerificationFixture(
                name="independent-known-effect",
                request={"data": data},
                expected_estimate=2.0,
                expected_uncertainty=None,
                expected_assumptions=spec.spec.identification_requirements,
                expected_support_status=spec.status,
                expected_provenance={
                    "adapter": "antecedent.handoff.EconMLProviderAdapter",
                    "entry_point": EconMLEntryPoint.value,
                },
                artifact_digest=hashlib.sha256(expected_artifact).hexdigest(),
                artifact_decoder=lambda encoded: require_success(antecedent.load(encoded)).claim_id,
                expected_decoded_artifact=require_success(
                    antecedent.load(expected_artifact)
                ).claim_id,
            )
        ],
        evidence_origin="independent-econml-fixture/v1",
    )
    verified = require_success(registry.execute("econml", {"data": data}))
    assert verified.trust is ProviderTrust.VERIFIED_EXTENSION
    assert verified.provenance["verification_evidence_digest"] == report.evidence_digest
    assert require_success(antecedent.load(verified.artifact)).claim_id == loaded.claim_id


def test_analyze_result_handoff_matches_identify() -> None:
    data = _backdoor_data()
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    result = require_success(
        antecedent.analyze(
            data,
            graph=_backdoor_graph(),
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    spec = antecedent.handoff.econml(result, treatment="t", outcome="y")
    assert result.plan.structure_source == "explicit"
    assert spec.confounders == ("z",)
    assert spec.identifier == "backdoor.adjustment"


def _partial_id_case():
    pin = load_json(
        REPO_ROOT
        / "assurance/verification/conformance"
        / "estimate"
        / "cpdag_ate_envelope"
        / "expected.json"
    )
    graph = antecedent.Cpdag.from_directed_undirected(
        pin["columns"],
        [tuple(edge) for edge in pin["graph"]["directed_edges"]],
        [tuple(edge) for edge in pin["graph"]["undirected_edges"]],
    )
    values: dict[str, list[float]] = {name: [] for name in pin["columns"]}
    for cell in pin["contingency_table"]:
        count = int(cell["count"])
        for name in pin["columns"]:
            values[name].extend([float(cell[name])] * count)
    data = {name: np.asarray(col, dtype=np.float64) for name, col in values.items()}
    result = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.plan.structure_source == "explicit"
    assert result.identification.adjustment_set == tuple([])
    spec = antecedent.handoff.EconMLSpec(
        "t", "y", (), "backdoor.adjustment", result.identification.status, _parent=result
    )
    return result, {"treatment": "t", "outcome": "y"}, spec, "point identification"


def _frontdoor_case():
    graph = antecedent.Dag.from_edges(
        ["u", "t", "m", "y"], [("u", "t"), ("u", "y"), ("t", "m"), ("m", "y")]
    )
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    identified = antecedent.identify(graph=graph, query=query, identifier="frontdoor")
    spec = antecedent.handoff.EconMLSpec(
        "t",
        "y",
        (),
        identified.identifier or identified.method,
        identified.status,
        _parent=identified,
    )
    return identified, {}, spec, "frontdoor"


def _frequentist_graph_posterior_case():
    from known_truth import STATIC, static_data, static_posterior

    result = require_success(
        antecedent.analyze(
            static_data(int(STATIC["n"])),
            discovery=static_posterior(),
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Frequentist(bootstrap=0),
            refute=False,
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.plan.structure_source == "graph_posterior"
    assert result.identification.status == "GraphDependent"
    assert result.identification.adjustment_set == tuple([])
    spec = antecedent.handoff.EconMLSpec(
        "t", "y", (), "backdoor.adjustment", "NonparametricallyIdentified", _parent=result
    )
    return result, {"treatment": "t", "outcome": "y"}, spec, "graph-posterior"


def _bayesian_graph_posterior_case():
    data = _backdoor_data()
    result = require_success(
        antecedent.analyze(
            data,
            discovery=antecedent.discovery.ExactDagPosterior().run(
                data, execution=antecedent.Execution(seed=7)
            ),
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(n_draws=32, prior_scale=100.0, backend="conjugate"),
            refute=False,
            execution=antecedent.Execution(seed=7),
        )
    )
    spec = antecedent.handoff.EconMLSpec(
        "t", "y", (), "backdoor.adjustment", "NonparametricallyIdentified", _parent=result
    )
    return result, {"treatment": "t", "outcome": "y"}, spec, "graph-posterior"


@pytest.mark.parametrize(
    "make_case",
    [
        _partial_id_case,
        _frontdoor_case,
        _frequentist_graph_posterior_case,
        _bayesian_graph_posterior_case,
    ],
    ids=["partial_id", "frontdoor", "frequentist_graph_posterior", "bayesian_graph_posterior"],
)
def test_handoff_and_attach_refuse_structures_without_a_point_adjustment(make_case) -> None:
    source, handoff_kwargs, spec, match = make_case()
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match=match):
        antecedent.handoff.econml(source, **handoff_kwargs)
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match=match):
        spec.attach(learner="econml.dml.LinearDML", effect=0.0, data=_backdoor_data())


def test_temporal_dag_pulse_emits_adjustment_set() -> None:
    graph = antecedent.TemporalDag.from_lagged_edges(
        ["t", "y", "z"],
        [("z", 0, "t", 0), ("z", 1, "y", 0), ("t", 1, "y", 0)],
    )
    query = antecedent.PulseEffect("t", "y", treatment_lag=1)
    identified = antecedent.identify(graph=graph, query=query)
    spec = antecedent.handoff.econml(identified)
    cols = spec.columns(_backdoor_data())
    np.testing.assert_array_equal(cols["T"], _backdoor_data()["t"][:-1])
    np.testing.assert_array_equal(cols["Y"], _backdoor_data()["y"][1:])
    np.testing.assert_array_equal(cols["W"][:, 0], _backdoor_data()["z"][:-1])
    np.testing.assert_array_equal(cols["origins"], np.arange(1, 200))


def test_fully_oriented_cpdag_stays_cpdag_and_emits_w() -> None:
    graph = antecedent.Cpdag.from_directed_undirected(
        ["z", "t", "y"],
        [("z", "t"), ("z", "y"), ("t", "y")],
        [],
    )
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    identified = antecedent.identify(graph=graph, query=query)
    assert isinstance(identified.graph, antecedent.Cpdag)
    spec = antecedent.handoff.econml(identified)
    assert spec.confounders == ("z",)
    assert spec.identifier == "generalized.adjustment"
    assert "Identified" in spec.status
    assert "Partial" not in spec.status


def test_identify_result_needs_names() -> None:
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    identified = antecedent.identify(graph=_backdoor_graph(), query=query)
    legacy = identified.to_identify_result()
    assert antecedent.handoff.econml(legacy).treatment == "t"
    spec = antecedent.handoff.econml(legacy, treatment="t", outcome="y")
    assert spec.confounders == ("z",)


@pytest.mark.parametrize(
    "bad, message",
    [
        (np.zeros(3), "must have the same number of rows"),
        (np.zeros((200, 1)), "requires one-dimensional columns"),
    ],
)
def test_handoff_rejects_misaligned_columns(bad, message) -> None:
    identified = antecedent.identify(
        graph=_backdoor_graph(), query=antecedent.AverageEffect("t", "y")
    )
    data = _backdoor_data()
    data["z"] = bad
    with pytest.raises(antecedent.errors.CausalValueError, match=message):
        antecedent.handoff.econml(identified).columns(data)


def test_multiple_controls_are_sample_major() -> None:
    spec = antecedent.handoff.EconMLSpec(
        "t", "y", ("z", "w"), "backdoor.adjustment", "NonparametricallyIdentified"
    )
    data = _backdoor_data()
    data["w"] = data["z"] ** 2
    cols = spec.columns(data)
    assert cols["W"].shape == (200, 2)
    np.testing.assert_array_equal(cols["W"][:, 0], data["z"])
    np.testing.assert_array_equal(cols["W"][:, 1], data["w"])


@pytest.mark.parametrize("analyzed", [False, True])
def test_relabeling_certificate_is_rejected(analyzed):
    query = antecedent.AverageEffect("t", "y")
    result = (
        require_success(
            antecedent.analyze(
                _backdoor_data(),
                graph=_backdoor_graph(),
                query=query,
                refute=False,
                inference=antecedent.Frequentist(bootstrap=0),
            )
        )
        if analyzed
        else antecedent.identify(graph=_backdoor_graph(), query=query)
    )
    with pytest.raises(antecedent.errors.CausalValueError, match="certified query"):
        antecedent.handoff.econml(result, treatment="z", outcome="y")


def test_joint_handoff_retains_both_treatment_columns():
    from test_joint_class_response import _data, _graph

    query = antecedent.InterventionResponse(
        "y", intervention=[antecedent.intervention.Set("t", 1), antecedent.intervention.Set("z", 1)]
    )
    identified = antecedent.identify(graph=_graph("cpdag", False), query=query)
    spec = antecedent.handoff.econml(identified)
    data = _data()
    cols = spec.columns(data)
    assert spec.treatments == ("t", "z")
    np.testing.assert_array_equal(cols["T"], np.column_stack([data["t"], data["z"]]))
    np.testing.assert_array_equal(cols["W"], data["w"][:, None])
    with pytest.raises(antecedent.errors.CausalValueError, match="every joint treatment"):
        antecedent.handoff.econml(identified, treatment="t")


def test_attach_export_load_keeps_attested_external_estimate() -> None:
    identified = antecedent.identify(
        graph=_backdoor_graph(), query=antecedent.AverageEffect("t", "y")
    )
    spec = antecedent.handoff.econml(identified)
    data = _backdoor_data()
    attached = spec.attach(
        learner="econml.dml.CausalForestDML",
        learner_config={"n_estimators": 100},
        effect=np.full(len(data["t"]), 2.0),
        data=data,
    )
    loaded = require_success(antecedent.load(bytes(attached.export())))
    forwarded = require_success(antecedent.load(bytes(loaded.export())))
    attested = loaded.decoded_artifact.contract["claim"]["attested"]
    assert attested
    assert attested[0]["kind"] == "external_estimate"
    assert attested[0]["reverifiable"] is False
    assert attested[0]["name"] == "econml.dml.CausalForestDML"
    assert attested[0]["payload_digest"]
    assert attested[0]["name"] == "econml.dml.CausalForestDML"
    identities = loaded.decoded_artifact.contract["identities"]
    assert identities["identification"]
    assert identities["data_snapshot"]
    assert forwarded.decoded_artifact.contract["identities"] == identities
    assert (
        forwarded.decoded_artifact.contract["claim"]["claim_id"]
        == loaded.decoded_artifact.contract["claim"]["claim_id"]
    )
    assert forwarded.decoded_artifact.contract["claim"]["attested"] == attested
    assert loaded.calibration.status == "not_measured"
    assert loaded.calibration.reason == "attested_not_reverifiable"
    inspect = loaded.inspect()
    with pytest.warns(AntecedentDeprecationWarning, match="result.measurement"):
        slot = inspect.calibration
    assert slot.status == "not_measured"
    assert slot.reason == "attested_not_reverifiable"
    with pytest.warns(AntecedentDeprecationWarning, match="result.measurement"):
        attached_slot = attached.inspect().calibration
    assert attached_slot.status == "not_measured"
    other = spec.attach(
        learner="econml.dml.CausalForestDML",
        learner_config={"n_estimators": 100},
        effect=np.full(len(data["t"]), 2.1),
        data=data,
    )
    assert attached.claim_id != other.claim_id
    again = spec.attach(
        learner="econml.dml.CausalForestDML",
        learner_config={"n_estimators": 100},
        effect=np.full(len(data["t"]), 2.0),
        data=data,
    )
    assert again.claim_id == attached.claim_id
    contract = loaded.decoded_artifact.contract
    assert contract.get("estimator") not in {"econml", "econml.dml.CausalForestDML"}
    assert contract.get("score_reuse") in (None, {})


def test_attach_from_analyzed_parent_does_not_claim_native_calibration() -> None:
    data = _backdoor_data()
    result = require_success(
        antecedent.analyze(
            data,
            graph=_backdoor_graph(),
            query=antecedent.AverageEffect("t", "y"),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
        )
    )
    attached = antecedent.handoff.econml(result).attach(
        learner="econml.dml.CausalForestDML",
        learner_config={"n_estimators": 50},
        effect=1.5,
        label="ate",
    )
    loaded = require_success(antecedent.load(bytes(attached.export())))
    assert loaded.calibration.status == "not_measured"
    assert loaded.calibration.reason == "attested_not_reverifiable"
    claim = loaded.decoded_artifact.contract["claim"]
    assert claim["kind"] == "point"
    assert claim["attested"][0]["kind"] == "external_estimate"


def test_attach_scalar_ate_is_bound_through_external_bind() -> None:
    from antecedent.extensibility import ProviderTrust

    identified = antecedent.identify(
        graph=_backdoor_graph(), query=antecedent.AverageEffect("t", "y")
    )
    spec = antecedent.handoff.econml(identified)
    data = _backdoor_data()
    attached = spec.attach(
        learner="econml.dml.LinearDML",
        learner_config={"cv": 3},
        effect=2.0,
        interval=[1.5, 2.5],
        data=data,
        label="ate",
        contrast=(0.0, 1.0),
        learner_version="0.15.1",
        outcome_units="mmHg",
        support=["supported"],
    )
    claim = attached.claim
    assert claim is not None and not claim.native
    assert claim.trust is ProviderTrust.EXTERNALLY_ATTESTED
    assert attached.value == 2.0 and list(claim.values) == [2.0]
    assert attached.support == ("supported",)
    assert claim.uncertainty_method == "caller_attested_interval"
    assert (
        "econml.dml.LinearDML/" in attached.provider_label and "@0.15.1#" in attached.provider_label
    )
    assert {"causal_contract", "external_provider", "claim"} <= claim.stages_behind()
    (quantity,) = claim.quantities
    assert quantity.units == "mmHg" and quantity.functional_id == "ate"
    assert quantity.regime_id == "do(t=1) - do(t=0)"
    assert bytes(attached.export(quantity="claim"))
    # The attested-estimate receipt is unchanged.
    assert (
        require_success(antecedent.load(bytes(attached.export()))).calibration.status
        == "not_measured"
    )

    bare = spec.attach(learner="x", effect=1.0, data=data, label="ate")
    assert bare.support == ("missing_evidence",)
    assert bare.claim.quantities[0].units == "unspecified"
    assert "@unspecified#" in bare.provider_label

    opaque = spec.attach(learner="x", effect=np.full(len(data["t"]), 2.0), data=data)
    assert opaque.claim is None and opaque.support == () and opaque.lineage == ()
    with pytest.raises(antecedent.errors.CausalValueError, match="label='ate'"):
        spec.attach(learner="x", effect=np.ones(3), data=data, learner_version="1")
    with pytest.raises(antecedent.errors.CausalValueError):
        spec.attach(learner="x", effect=float("nan"), data=data, label="ate")


def test_attach_cate_column_is_bound_with_lineage_support_and_provider_version() -> None:
    from antecedent.extensibility import ProviderTrust
    from antecedent.external import BoundExternalColumn, ExternalSpec

    identified = antecedent.identify(
        graph=_backdoor_graph(), query=antecedent.AverageEffect("t", "y")
    )
    spec = antecedent.handoff.econml(identified)
    data = _backdoor_data(5_000)
    rng = np.random.default_rng(3)
    cate = 2.0 + 0.5 * data["z"] + rng.normal(scale=0.01, size=len(data["t"]))
    labels = tuple("weak_overlap" if i % 5 == 0 else "supported" for i in range(len(cate)))
    attached = spec.attach(
        learner="econml.dml.CausalForestDML",
        learner_config={"n_estimators": 50},
        effect=cate,
        data=data,
        label="cate",
        contrast=(0.0, 1.0),
        learner_version="0.15.1",
        outcome_units="mmHg",
        support=labels,
    )
    claim = attached.claim
    assert isinstance(claim, BoundExternalColumn)
    assert not claim.native and claim.trust is ProviderTrust.EXTERNALLY_ATTESTED
    assert claim.rows == len(cate) and claim.dtype == "float64"
    assert claim.support_counts == {"supported": 4_000, "weak_overlap": 1_000}
    assert attached.support == ("weak_overlap",) == claim.support
    assert claim.support_status == "weak_overlap"
    assert "econml.dml.CausalForestDML/cate:y~t@0.15.1#" in attached.provider_label
    assert {"causal_contract", "external_provider", "claim"} <= claim.stages_behind()
    (quantity,) = claim.quantities
    assert quantity.functional_id == "cate" and quantity.units == "mmHg"
    assert quantity.regime_id == "do(t=1) - do(t=0)"
    # The claim names one quantity and keeps the column by its digest, never its rows.
    assert claim.covers(cate) and not claim.covers(cate + 1e-9) and not claim.covers(cate[:-1])
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match="rows"):
        _ = claim.values
    exported = bytes(attached.export(quantity="claim"))
    assert len(exported) < 16 * 1024
    reloaded = ExternalSpec(contract_id="", graph_id="", identification="", quantities=()).load(
        exported, expected_identity=claim.identity
    )
    assert isinstance(reloaded, BoundExternalColumn) and reloaded.covers(cate)
    assert reloaded.identity_fields == claim.identity_fields
    # The attested-estimate receipt is built exactly as for any attach.
    assert (
        require_success(antecedent.load(bytes(attached.export()))).calibration.status
        == "not_measured"
    )
    plain = spec.attach(learner="econml.dml.CausalForestDML", effect=cate, data=data)
    assert plain.claim is None

    uniform = spec.attach(
        learner="x", effect=cate, data=data, label="cate", support="supported"
    ).claim
    assert uniform.support_counts == {"supported": len(cate)}
    missing = spec.attach(learner="x", effect=cate, data=data, label="cate").claim
    assert missing.support_counts == {"missing_evidence": len(cate)}
    assert missing.support_status == "missing_evidence"


def test_attach_refusals_are_typed_with_reason_codes_and_remedies() -> None:
    from antecedent.errors import CausalUnsupportedError, CausalValueError
    from antecedent.extensibility import ProviderRefusal

    identified = antecedent.identify(
        graph=_backdoor_graph(), query=antecedent.AverageEffect("t", "y")
    )
    spec = antecedent.handoff.econml(identified)
    data = _backdoor_data(20)

    def refused(call, detail, code):
        with pytest.raises(ProviderRefusal) as caught:
            call()
        error = caught.value
        assert error.detail == detail
        assert error.reason_code == code
        assert error.remedy
        assert error.stage == "handoff"
        return error

    error = refused(
        lambda: spec.attach(learner="x", effect=np.ones(20), data=data, label="ate"),
        "handoff.label_ate_not_scalar",
        "invalid_argument",
    )
    assert isinstance(error, CausalValueError) and isinstance(error, ValueError)
    refused(
        lambda: spec.attach(learner="x", effect=np.ones(7), data=data, label="cate"),
        "handoff.cate_rows_misaligned",
        "schema_mismatch",
    )
    refused(
        lambda: spec.attach(learner="x", effect=np.ones((20, 2)), data=data, label="cate"),
        "handoff.label_cate_not_column",
        "invalid_argument",
    )
    refused(
        lambda: spec.attach(learner="x", effect=1.0, data=data, label="att"),  # type: ignore[arg-type]
        "handoff.label_unknown",
        "invalid_argument",
    )
    refused(
        lambda: spec.attach(learner="x", effect=np.full(20, np.nan), data=data, label="cate"),
        "handoff.effect_not_finite",
        "invalid_argument",
    )
    refused(
        lambda: spec.columns({"t": data["t"]}),
        "handoff.columns_missing",
        "unknown_variable",
    )
    opaque = spec.attach(learner="x", effect=np.ones(20), data=data)
    error = refused(
        lambda: opaque.export(quantity="claim"),
        "handoff.no_bound_claim",
        "attested_not_reverifiable",
    )
    assert isinstance(error, CausalUnsupportedError)


_EXCEEDANCE_GRID_EXPECTED = [[0.0, 0.0], [np.nan, np.nan], [1.0, 0.0], [1.0, 1.0]]


@pytest.mark.parametrize("layout,key", [("econml", "Y"), ("named", "outcome")])
@pytest.mark.parametrize(
    "functional, expected",
    [
        ({"kind": "exceedance", "threshold": 1.0}, [0.0, np.nan, 0.0, 1.0]),
        ({"kind": "exceedance_grid", "thresholds": [0.0, 1.0]}, _EXCEEDANCE_GRID_EXPECTED),
        (Exceedance(1.0), [0.0, np.nan, 0.0, 1.0]),
        (ExceedanceGrid([0.0, 1.0]), _EXCEEDANCE_GRID_EXPECTED),
    ],
)
def test_handoff_exceedance_preserves_missing_aligned_outcomes(layout, key, functional, expected):
    spec = antecedent.handoff.AdjustmentHandoff(
        treatment="t",
        outcome="y",
        confounders=(),
        identifier="backdoor.adjustment",
        status="Identified",
        temporal=True,
        outcome_offset=1,
        outcome_functional=functional,
    )
    data = {"t": np.arange(5), "y": np.array([np.nan, 0.0, np.nan, 1.0, 2.0])}
    cols = spec.columns(data, layout=layout)
    np.testing.assert_array_equal(cols["origins"], [0, 1, 2, 3])
    np.testing.assert_equal(cols[key], expected)


def _call_receipt(name: str, version: str) -> ProviderResult:
    return ProviderResult(
        np.zeros(0),
        None,
        (),
        "supported",
        {"registry_name": name, "version": version, "package": "test"},
        ProviderTrust.EXTERNALLY_ATTESTED,
        "point_only",
    )


_ATTACH_KWARGS = dict(
    learner="econml.dml.LinearDML",
    learner_config={"cv": 3},
    label="ate",
    learner_version="0.15.1",
    support=["supported"],
)


def _attached_adjustment_claim():
    identified = antecedent.identify(
        graph=_backdoor_graph(), query=antecedent.AverageEffect("t", "y")
    )
    spec = antecedent.handoff.adjustment(identified)
    data = _backdoor_data()
    attached = spec.attach(effect=2.0, data=data, **_ATTACH_KWARGS)
    return spec, data, attached, antecedent.handoff.adjustment_claim(attached)


def test_an_attached_handoff_is_one_adjustment_claim() -> None:
    spec, data, attached, handoff_claim = _attached_adjustment_claim()
    assert set(spec.columns(data)) >= {"Y", "T", "W"}
    assert antecedent.handoff.econml is antecedent.handoff.adjustment
    assert type(handoff_claim) is antecedent.handoff.AdjustmentClaim
    assert handoff_claim is attached.adjustment_claim
    assert handoff_claim.fold_policy is FoldPolicy.HANDOFF_UNKNOWN
    assert attached.fold_policy is FoldPolicy.HANDOFF_UNKNOWN
    assert not handoff_claim.fold_policy.assignment_recorded()
    assert handoff_claim.learner_id == "econml.dml.LinearDML"
    assert handoff_claim.learner_version == "0.15.1"
    assert isinstance(attached.claim, BoundExternalClaim)
    assert list(attached.claim.values) == [2.0]
    loaded = require_success(antecedent.load(bytes(attached.export())))
    attested = loaded.decoded_artifact.contract["claim"]["attested"]
    assert isinstance(attested, tuple)
    assert handoff_claim.effect_digest == attested[0]["payload_digest"]
    document = json.loads(antecedent.handoff.encode_adjustment_claim(handoff_claim))
    assert document["contract"] == "adjustment"
    assert document["fold_policy"] == "handoff_unknown"
    opened = antecedent.handoff.AdjustmentClaim.open(handoff_claim.export())
    assert opened == handoff_claim
    assert opened.identity == handoff_claim.identity
    assert opened.fold_policy is FoldPolicy.HANDOFF_UNKNOWN
    again = spec.attach(effect=2.0, data=data, **_ATTACH_KWARGS)
    assert again.adjustment_claim == handoff_claim
    other = spec.attach(effect=2.1, data=data, **_ATTACH_KWARGS)
    assert other.adjustment_claim.adjustment_identity == handoff_claim.adjustment_identity
    assert other.adjustment_claim.effect_digest != handoff_claim.effect_digest
    assert other.adjustment_claim.identity != handoff_claim.identity
    opaque = spec.attach(learner="x", effect=np.ones(3), data=data)
    assert opaque.claim is None
    assert opaque.adjustment_claim.fold_policy is FoldPolicy.HANDOFF_UNKNOWN
    assert opaque.adjustment_claim.learner_version == "unspecified"


def test_an_adjustment_claim_decodes_the_legacy_fold_policy_and_refuses_an_unknown_one() -> None:
    _, _, _, handoff_claim = _attached_adjustment_claim()
    document = json.loads(antecedent.handoff.encode_adjustment_claim(handoff_claim))
    legacy = dict(document)
    legacy["fold_policy"] = "external_learner_owned_not_recorded_by_handoff"
    decoded_legacy = antecedent.handoff.decode_adjustment_claim(
        json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()
    )
    assert decoded_legacy.fold_policy is FoldPolicy.HANDOFF_UNKNOWN
    assert antecedent.handoff.encode_adjustment_claim(decoded_legacy) == handoff_claim.export()
    recorded = dict(document)
    recorded["fold_policy"] = "host_owned"
    changed = antecedent.handoff.decode_adjustment_claim(
        json.dumps(recorded, sort_keys=True, separators=(",", ":")).encode()
    )
    assert changed.fold_policy is FoldPolicy.HOST_OWNED
    assert changed.fold_policy.assignment_recorded()
    assert changed.identity != handoff_claim.identity
    recorded["fold_policy"] = "shuffled"
    with pytest.raises(ValueError, match="fold policy"):
        antecedent.handoff.decode_adjustment_claim(
            json.dumps(recorded, sort_keys=True, separators=(",", ":")).encode()
        )


def test_a_learner_result_carries_its_receipts_into_one_adjustment_claim() -> None:
    fit = _call_receipt("outcome", "1")
    propensity = _call_receipt("treatment", "2")
    learner = ExternalAteEstimate(
        estimator="dml",
        score="aipw",
        estimate=1.25,
        standard_error=0.2,
        row_ids=(0, 1, 2),
        fold_ids=(0, 1, 0),
        adjustment_set=("z",),
        provenance=(
            ("external_provider", "python_receipt:0", "1"),
            ("external_provider", "python_receipt:1", "1"),
        ),
        assumptions=({"assumption": "positivity", "status": "required"},),
        cate=None,
        cate_standard_errors=None,
        receipts=((0, fit, fit), (1, propensity, propensity)),
        fold_policy=FoldPolicy.HOST_OWNED,
    )
    learned = antecedent.handoff.adjustment_claim(learner)
    assert type(learned) is antecedent.handoff.AdjustmentClaim
    assert learned.fold_policy is FoldPolicy.HOST_OWNED
    assert learned.fold_policy.assignment_recorded()
    assert learned.learner_id == '["outcome","treatment"]'
    assert learned.learner_version == '["1","2"]'
    assert learner.fold_ids == (0, 1, 0) and len(learner.receipts) == 2
    reopened = antecedent.handoff.decode_adjustment_claim(
        antecedent.handoff.encode_adjustment_claim(learned)
    )
    assert reopened == learned
    assert reopened.fold_policy.assignment_recorded()
    assert reopened.identity == learned.identity
    single = ExternalAteEstimate(
        estimator="dml",
        score="aipw",
        estimate=1.25,
        standard_error=0.2,
        row_ids=(0,),
        fold_ids=(0,),
        adjustment_set=("z",),
        provenance=(("external_provider", "python_receipt:0", "1"),),
        assumptions=(),
        cate=None,
        cate_standard_errors=None,
        receipts=((0, fit, fit),),
        fold_policy=FoldPolicy.CALLER_OWNED,
    )
    one = antecedent.handoff.adjustment_claim(single)
    assert one.fold_policy is FoldPolicy.CALLER_OWNED
    assert one.fold_policy.assignment_recorded()
    assert one.learner_id == "outcome" and one.learner_version == "1"


def test_handoff_mean_keeps_missing_outcomes():
    spec = antecedent.handoff.AdjustmentHandoff(
        treatment="t",
        outcome="y",
        confounders=(),
        identifier="backdoor.adjustment",
        status="Identified",
        outcome_functional="mean",
    )
    cols = spec.columns({"t": [0, 1], "y": [np.nan, 2.0]})
    np.testing.assert_equal(cols["Y"], [np.nan, 2.0])
