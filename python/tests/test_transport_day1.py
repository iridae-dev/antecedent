"""Day-1 transport verbs: one query, analyze/identify/estimate, one result shape."""

import json

import pytest
from antecedent import (
    Admg,
    AverageEffect,
    Execution,
    ResponseCurve,
    estimate,
    identify,
    rebind,
    transport,
)
from antecedent import analyze as _analyze
from antecedent import reconfigure as ant_reconfigure
from antecedent.errors import CausalSerializationError, CausalUnsupportedError
from antecedent.outcomes import require_success
from antecedent.results import AnalysisResult, CausalResponseView

from container_edit import edit_family, edit_nested


def analyze(*args, **kwargs):
    """The successful reading of one-shot analysis; a scientific refusal re-raises its error."""
    return require_success(_analyze(*args, **kwargs))


def _graph():
    return Admg.from_edges(["x", "y"], [("x", "y")])


def _single_source():
    return transport.Evidence(
        source=transport.Source(
            "source", kind="experimental", interventions=["x"], sampling="independent"
        ),
        target_sampling="representative_sample",
    )


def _curve():
    return transport.Transport(
        ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=_single_source(),
    )


def _ate():
    return transport.Transport(
        AverageEffect("x", "y"),
        target="target",
        evidence=_single_source(),
    )


def _statistical():
    return transport.StatisticalTransportData(
        samples=(
            transport.RegimeSample(
                "source",
                "source",
                "v1",
                {"y": [0.0] * 50 + [1.0] * 50},
                interventions=(("x", 0.0),),
            ),
            transport.RegimeSample(
                "source",
                "source",
                "v1",
                {"y": [0.0] * 20 + [1.0] * 80},
                interventions=(("x", 1.0),),
            ),
        )
    )


def _exact():
    return transport.ExactTransportData(
        (
            transport.ExactDiscreteLaw(
                "source",
                "source",
                (("y", (0.0, 1.0)),),
                (0.5, 0.5),
                "v1",
                interventions=(("x", 0.0),),
            ),
            transport.ExactDiscreteLaw(
                "source",
                "source",
                (("y", (0.0, 1.0)),),
                (0.2, 0.8),
                "v1",
                interventions=(("x", 1.0),),
            ),
        )
    )


def _meta():
    graph = Admg.from_edges(
        ["x", "z", "y"], [("x", "z"), ("z", "y")], bidirected=[("x", "z"), ("x", "y")]
    )
    evidence = transport.Evidence(
        source=[
            transport.Source(
                "a",
                kind="experimental",
                interventions=["x"],
                sampling="independent",
                selections=["y"],
            ),
            transport.Source(
                "b",
                kind="experimental",
                interventions=["z"],
                sampling="independent",
                selections=["z"],
            ),
        ],
        target_sampling="representative_sample",
    )
    query = transport.Transport(
        ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=evidence,
    )
    laws = []
    for population, regime, treatment, outcome, probabilities in [
        ("a", "x_trial", "x", "z", (0.2, 0.8)),
        ("b", "z_trial", "z", "y", (0.1, 0.9)),
    ]:
        for value, probability in enumerate(probabilities):
            laws.append(
                transport.ExactDiscreteLaw(
                    population,
                    regime,
                    ((outcome, (0.0, 1.0)),),
                    (1 - probability, probability),
                    "supplied-v1",
                    interventions=((treatment, float(value)),),
                )
            )
    return graph, query, transport.ExactTransportData(tuple(laws))


def test_inspect_does_not_require_data_or_fit(monkeypatch):
    from antecedent import prepare

    ident = identify(graph=_graph(), query=_curve())
    prepared = prepare(_statistical(), graph=_graph(), query=_curve())
    calls: list[str] = []

    def boom(name):
        def _boom(*_args, **_kwargs):
            calls.append(name)
            raise AssertionError(f"inspect must not {name}")

        return _boom

    # inspect_catalog does bounded catalog search over regime metadata, not sample tables.
    monkeypatch.setattr(transport.EmpiricalTable, "_wire", boom("fit"))
    monkeypatch.setattr(transport.advanced, "evaluate_exact", boom("evaluate"))
    monkeypatch.setattr(transport.advanced, "inspect_catalog", boom("catalog_search"))
    report = ident.inspect()
    assert report.identification.available
    assert report.support.summary
    assert ident.estimate is not None
    prepared_report = prepared.inspect()
    assert prepared_report.identification.available
    assert calls == []


def test_identify_estimate_analyze_loop():
    graph = _graph()
    query = _curve()
    ident = identify(graph=graph, query=query)
    assert ident.status == "NonparametricallyIdentified"
    report = ident.inspect()
    assert report.identification.available
    result = require_success(ident.estimate(_statistical()))
    assert isinstance(result, CausalResponseView)
    assert result.answer.kind == "response"
    assert [list(row) for row in result.response.values] == [[0.5], [0.8]]
    again = analyze(_statistical(), graph=graph, query=query)
    assert again.answer.kind == result.answer.kind
    assert list(again.response.values) == list(result.response.values)


def test_clerical_inference_from_single_table():
    data = {
        "x": [0.0] * 50 + [1.0] * 100,
        "y": [0.0] * 25 + [1.0] * 25 + [0.0] * 20 + [1.0] * 80,
    }
    result = analyze(data, graph=_graph(), query=_curve())
    assert result.answer.kind == "response"
    assert [row[0] for row in result.response.values] == [0.5, 0.8]
    assert result.transport.provider == "empirical_table"
    assert result.transport.bindings


def test_provider_opt_in_is_explicit():
    result = analyze(_statistical(), graph=_graph(), query=_curve())
    assert result.transport.provider == "empirical_table"
    learned = analyze(
        _statistical(),
        graph=_graph(),
        query=_curve(),
        provider=transport.LearnedCategorical(),
    )
    assert learned.transport.provider == "learned_categorical"
    # Two providers compute the same probabilities by different arithmetic, so they
    # agree to rounding (one ulp differs across platforms), not bit for bit.
    learned_values = [value for row in learned.response.values for value in row]
    empirical_values = [value for row in result.response.values for value in row]
    assert learned_values == pytest.approx(empirical_values, rel=1e-12)


def test_missing_evidence_inspect_and_unavailable_answer():
    query = _ate()
    ident = identify(graph=_graph(), query=query)
    report = ident.inspect()
    assert "AverageEffect of y from x" in report.identification.summary
    assert "engine" in report.identification.payload
    assert "formula" not in report.identification.payload
    support = report.support
    assert "AverageEffect of y from x is identified for target" in support.payload["detail"]
    assert "unbound" in support.payload["detail"]
    partial = transport.ExactTransportData((_exact().laws[1],))
    result = analyze(partial, graph=_graph(), query=query)
    assert result.answer.kind == "unavailable"
    # The structural catalog binds the joint; what is missing is the x=0 law, and
    # the native per-point detail says exactly that.
    assert "missing_exact_provider" in result.answer.detail
    assert "Float64(0.0)" in result.answer.detail


def test_empty_treated_stratum_keeps_the_native_detail():
    # Only x=0 rows: the treated stratum is empty, which is a per-point provider
    # failure, not an unbound joint in some source. The catalog template must not
    # replace the native detail with "the required joint in a source is unbound".
    data = {"x": [0.0] * 50, "y": [0.0] * 25 + [1.0] * 25}
    result = analyze(data, graph=_graph(), query=_ate())
    assert result.answer.kind == "unavailable"
    assert "in a source is unbound" not in result.answer.detail
    assert "missing_exact_provider" in result.answer.detail
    assert "Float64(1.0)" in result.answer.detail


def test_truncated_or_malformed_view_is_a_serialization_error():
    from antecedent import load
    from antecedent.transport._wrap import VIEW_PREFIX

    exported = analyze(_statistical(), graph=_graph(), query=_ate()).export()
    blob = bytes(exported)
    family_view = exported.family_data
    assert family_view.startswith(VIEW_PREFIX)
    envelope = json.loads(family_view[len(VIEW_PREFIX) :])

    def reencode(payload):
        # The malformed view still travels in a sealed container: the view reader refuses it.
        return edit_family(blob, lambda family: VIEW_PREFIX + json.dumps(payload).encode())

    bad_base64 = dict(envelope, specialist_artifacts=["!!not base64!!"])
    bad_base64.pop("specialist_artifact", None)
    no_question = dict(envelope, query={"target": "target"})
    for broken in (
        edit_family(blob, lambda family: family[: len(family) // 2]),
        reencode(bad_base64),
        reencode(no_question),
        reencode(["not", "an", "object"]),
    ):
        with pytest.raises(CausalSerializationError, match="malformed or truncated"):
            require_success(load(broken))


def test_result_shape_matches_across_regimes():
    curve = _curve()
    statistical = analyze(_statistical(), graph=_graph(), query=curve)
    exact = analyze(_exact(), graph=_graph(), query=curve)
    graph, meta_query, meta_data = _meta()
    complementary = analyze(meta_data, graph=graph, query=meta_query)
    for result, expected in (
        (statistical, [[0.5], [0.8]]),
        (exact, [[0.5], [0.8]]),
        (complementary, [[0.26], [0.74]]),
    ):
        assert isinstance(result, CausalResponseView)
        assert result.answer.kind == "response"
        assert result.transport.formula
        assert [round(row[0], 2) for row in result.response.values] == [
            round(value[0], 2) for value in expected
        ]
    contrast = analyze(_exact(), graph=_graph(), query=_ate())
    assert isinstance(contrast, AnalysisResult)
    assert contrast.answer.kind == "point"
    assert contrast.answer.value == pytest.approx(0.3)


def test_route_transport_tabular_explicit_day1():
    from antecedent import load

    outcome = _analyze(_statistical(), graph=_graph(), query=_curve())
    result = require_success(outcome)
    assert outcome.study is not None
    branch = rebind(outcome.study, data=_statistical())
    refreshed = require_success(estimate(branch))
    assert list(refreshed.response.values) == list(result.response.values)
    loaded = require_success(load(bytes(outcome.export())))
    assert list(loaded.response.values) == list(result.response.values)
    again = require_success(estimate(outcome.study))
    assert list(again.response.values) == list(result.response.values)


def test_day1_export_load_rehydrates_view():
    from antecedent import load

    statistical = analyze(_statistical(), graph=_graph(), query=_ate())
    loaded = require_success(load(bytes(statistical.export())))
    assert isinstance(loaded, AnalysisResult)
    assert loaded.answer.kind == statistical.answer.kind
    assert loaded.answer.value == pytest.approx(statistical.answer.value)
    assert loaded.inspect().support.summary
    assert not bytes(loaded.export()).startswith(b"ANTECEDENT-STATISTICAL-TRANSPORT")
    exact = analyze(_exact(), graph=_graph(), query=_curve())
    restored = require_success(load(bytes(exact.export())))
    assert isinstance(restored, CausalResponseView)
    assert restored.answer.kind == "response"
    assert list(restored.response.values) == list(exact.response.values)
    assert restored.support.status == exact.support.status
    assert restored.inspect().support.summary == exact.inspect().support.summary


def test_trial_aipw_requires_its_provider_and_refuses_a_response_curve():
    from antecedent.errors import CausalUnsupportedError
    from antecedent.learners import Linear

    data = transport.TrialAipwData(
        {},
        [1.0, 3.0] * 60 + [0.0] * 80,
        [False, True] * 60 + [False] * 80,
        [True] * 120 + [False] * 80,
        [0.5] * 200,
        "independent_samples",
    )
    query = transport.Transport(
        AverageEffect("a", "y"),
        target="target",
        evidence=transport.Evidence(
            source=transport.Source(
                "trial", kind="experimental", interventions=["a"], sampling="independent"
            ),
            target_sampling="representative_sample",
        ),
    )
    with pytest.raises(CausalUnsupportedError) as not_promoted:
        analyze(data, graph=Admg.from_edges(["a", "y"], [("a", "y")]), query=query)
    assert not_promoted.value.reason_code == "option_not_applicable"
    result = analyze(
        data,
        graph=Admg.from_edges(["a", "y"], [("a", "y")]),
        query=query,
        provider=transport.TrialAipw(outcome=Linear(), folds=3),
        inference=transport.TransportInference(bootstrap=0),
        execution=Execution(seed=8),
    )
    assert isinstance(result, AnalysisResult)
    assert result.answer.kind == "point"
    assert result.transport.provider == "trial_aipw"
    curve = transport.Transport(
        ResponseCurve("a", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=query.evidence,
    )
    with pytest.raises(CausalUnsupportedError) as refused_curve:
        analyze(
            data,
            graph=Admg.from_edges(["a", "y"], [("a", "y")]),
            query=curve,
            provider=transport.TrialAipw(outcome=Linear(), folds=3),
        )
    assert refused_curve.value.reason_code == "option_not_applicable"


def test_provider_refused_on_ordinary_query():
    from antecedent.errors import CausalUnsupportedError

    with pytest.raises(CausalUnsupportedError) as refused:
        analyze(
            {"x": [0.0, 1.0], "y": [1.0, 2.0]},
            graph=[("x", "y")],
            query=AverageEffect("x", "y"),
            provider=transport.EmpiricalTable(),
        )
    assert refused.value.reason_code == "option_not_applicable"


_MOVED_TO_ADVANCED = [
    "DirectFormula",
    "NonTransportableCertificate",
    "PopulationFactor",
    "RecursiveFactorizationFormula",
    "SelectionDiagram",
    "StandardizationFormula",
    "TransportCertificate",
    "TransportIdentification",
    "TransportQuery",
    "TrialTransportEstimate",
    "estimate_trial_effect",
    "identify",
]


def test_day1_surface_excludes_stage_names_and_removed_names_point_at_advanced():
    import antecedent

    assert "Transport" in transport.__all__
    assert "ExactTransportData" in transport.__all__
    assert "StatisticalTransportQuery" not in transport.__all__
    assert not hasattr(transport, "StatisticalTransportQuery")
    assert hasattr(transport.advanced, "StatisticalTransportQuery")
    for name in _MOVED_TO_ADVANCED:
        # The old spelling is gone, the advanced spelling exists, and the error says where.
        with pytest.raises(AttributeError, match=f"transport.advanced.{name}"):
            getattr(transport, name)
        assert hasattr(transport.advanced, name), name
        assert name not in transport.__all__, name
    with pytest.raises(AttributeError, match="antecedent.transport.advanced.TransportQuery"):
        antecedent.TransportQuery  # noqa: B018
    assert "TransportQuery" not in antecedent.__all__


def _surrogate_graph():
    return Admg.from_edges(
        ["w", "z", "x", "y"],
        [("w", "z"), ("z", "x"), ("x", "y"), ("w", "y")],
        [("w", "y"), ("z", "y"), ("z", "x")],
    )


def _surrogate_law():
    probabilities = []
    for w in (0, 1):
        for x in (0, 1):
            for y in (0, 1):
                probabilities.append(
                    (0.25 if w else 0.75) * (0.35 if x else 0.65) * (0.8 if y == x else 0.2)
                )
    return transport.ExactDiscreteLaw(
        "source",
        "do_z",
        (("w", (0.0, 1.0)), ("x", (0.0, 1.0)), ("y", (0.0, 1.0))),
        tuple(probabilities),
        "snapshot_z0",
        interventions=(("z", 0.0),),
    )


def _restricted_query():
    return transport.Transport(
        ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=transport.Evidence(
            source=transport.Source(
                "source", kind="experimental", interventions=["z"], sampling="independent"
            ),
            target_sampling="representative_sample",
        ),
    )


def test_restricted_experiment_uses_z_transport_not_classical_sid():
    from antecedent import prepare

    outcome = estimate(
        prepare(
            transport.ExactTransportData((_surrogate_law(),)),
            graph=_surrogate_graph(),
            query=_restricted_query(),
        )
    )
    result = require_success(outcome)
    assert result.answer.kind == "response"
    assert result.transport.formula == "single_source_z_transport_cited_joints_sound_incomplete"
    assert result.transport.provider == "exact_law"


def test_restricted_experiment_exports_one_consumable_artifact_per_grid_point():
    import base64

    from antecedent import prepare

    outcome = estimate(
        prepare(
            transport.ExactTransportData((_surrogate_law(),)),
            graph=_surrogate_graph(),
            query=_restricted_query(),
        )
    )
    result = require_success(outcome)
    # A grid execution is exported as one complete view carrying one independently
    # consumable artifact per point, in target-assignment order.
    prefix = b"ANTECEDENT-TRANSPORT-VIEW\x01"
    payload = json.loads(outcome.export().family_data[len(prefix) :])
    artifacts = [base64.b64decode(item) for item in payload["specialist_artifacts"]]
    assert len(artifacts) == 2
    consumed = transport.advanced.consume_z_transport_artifact(artifacts[0]).to_dict()
    assert consumed["probabilities"]
    assert consumed["outcomes"] == ["y"]
    distribution_payload = json.loads(
        result.transport.distribution.export().family_data[len(prefix) :]
    )
    assert distribution_payload["specialist_artifacts"] == payload["specialist_artifacts"]


def test_restricted_experiment_response_and_contrast_match_the_enumerated_values():
    from antecedent import prepare

    result = require_success(
        estimate(
            prepare(
                transport.ExactTransportData((_surrogate_law(),)),
                graph=_surrogate_graph(),
                query=_restricted_query(),
            )
        )
    )
    assert [row[0] for row in result.response.values] == pytest.approx([0.2, 0.8])
    contrast = analyze(
        transport.ExactTransportData((_surrogate_law(),)),
        graph=_surrogate_graph(),
        query=transport.Transport(
            AverageEffect("x", "y"),
            target="target",
            evidence=_restricted_query().evidence,
        ),
    )
    assert contrast.answer.value == pytest.approx(0.6)


def test_restricted_column_table_publishes_the_nominal_interval():
    probabilities = []
    rows = {"w": [], "z": [], "x": [], "y": []}
    for w in (0, 1):
        for x in (0, 1):
            for y in (0, 1):
                probability = (
                    (0.25 if w else 0.75) * (0.35 if x else 0.65) * (0.8 if y == x else 0.2)
                )
                count = round(probability * 10_000)
                probabilities.append(probability)
                rows["w"].extend([float(w)] * count)
                rows["z"].extend([0.0] * count)
                rows["x"].extend([float(x)] * count)
                rows["y"].extend([float(y)] * count)
    result = analyze(rows, graph=_surrogate_graph(), query=_restricted_query())
    assert [row[0] for row in result.response.values] == pytest.approx([0.2, 0.8], abs=0.002)
    assert result.transport.formula == "single_source_z_transport_cited_joints_sound_incomplete"


def test_two_restricted_sources_are_not_combined_by_meta_transport():
    graph = _surrogate_graph()
    query = transport.Transport(
        ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=transport.Evidence(
            source=[
                transport.Source(
                    "alpha", kind="experimental", interventions=["z"], sampling="independent"
                ),
                transport.Source(
                    "beta", kind="experimental", interventions=["z"], sampling="independent"
                ),
            ],
            target_sampling="representative_sample",
        ),
    )
    ident = identify(graph=graph, query=query)
    assert ident.status == "NotIdentified"
    assert (
        ident.certificate["engine"]["reason"] == "z_transport.multi_source_combination_not_searched"
    )


def test_one_restricted_source_identifies_without_the_other():
    graph = _surrogate_graph()
    query = transport.Transport(
        ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=transport.Evidence(
            source=[
                transport.Source(
                    "alpha", kind="experimental", interventions=["z"], sampling="independent"
                ),
                transport.Source(
                    "beta", kind="experimental", interventions=["z"], sampling="independent"
                ),
            ],
            target_sampling="representative_sample",
        ),
    )
    law = _surrogate_law()
    law = transport.ExactDiscreteLaw(
        "alpha",
        law.regime,
        law.axes,
        law.probabilities,
        law.snapshot_identity,
        interventions=law.interventions,
    )
    result = analyze(transport.ExactTransportData((law,)), graph=graph, query=query)
    assert [row[0] for row in result.response.values] == pytest.approx([0.2, 0.8])
    assert result.transport.formula == "single_source_z_transport_cited_joints_sound_incomplete"


def test_restricted_experiment_has_no_controllable_count_ceiling():
    controllable = ["c0", "c1", "c2", "c3", "c4"]
    small = Admg.from_edges(
        ["x", "y", *controllable],
        [("x", "y"), *[(name, "x") for name in controllable]],
    )
    many = transport.Transport(
        ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=transport.Evidence(
            source=transport.Source(
                "source",
                kind="experimental",
                interventions=controllable,
                sampling="independent",
            ),
            target_sampling="representative_sample",
        ),
    )
    # The checked search charges its work to a budget; the number of controllable
    # experiments is not itself a refusal.
    identified = identify(graph=small, query=many)
    assert "unsupported_controllable_count" not in json.dumps(identified.to_dict(), default=str)


def _three_source_query():
    return transport.Transport(
        ResponseCurve("x", "y", grid=[0.0, 1.0]),
        target="target",
        evidence=transport.Evidence(
            source=[
                transport.Source(
                    name, kind="experimental", interventions=["z"], sampling="independent"
                )
                for name in ("alpha", "beta", "gamma")
            ],
            target_sampling="representative_sample",
        ),
    )


def test_three_restricted_sources_are_refused_with_a_registered_code():
    with pytest.raises(
        CausalUnsupportedError, match="multi_source_combination_not_searched"
    ) as refused:
        identify(graph=_surrogate_graph(), query=_three_source_query())
    assert refused.value.reason_code == "transport_not_certified"
    with pytest.raises(CausalUnsupportedError, match="multi_source_combination_not_searched"):
        analyze(
            transport.ExactTransportData((_surrogate_law(),)),
            graph=_surrogate_graph(),
            query=_three_source_query(),
        )


def _snapshot_law(snapshot):
    law = _surrogate_law()
    return transport.ExactDiscreteLaw(
        law.population,
        law.regime,
        law.axes,
        law.probabilities,
        snapshot,
        interventions=law.interventions,
    )


def test_restricted_prepared_study_is_a_first_class_handle():
    from antecedent import load, prepare
    from antecedent.results import PhysicalPlanView

    graph = _surrogate_graph()
    study = prepare(
        transport.ExactTransportData((_surrogate_law(),)), graph=graph, query=_restricted_query()
    )
    # Only an executed outcome exports; a prepared study has no claim to forward.
    assert not hasattr(study, "export")
    outcome = estimate(study)
    result = require_success(outcome)
    assert [row[0] for row in result.response.values] == pytest.approx([0.2, 0.8])
    # The retained physical plan is read from the prepared native handle.
    plan = study._engine.plan
    assert isinstance(plan, PhysicalPlanView)
    assert plan.kernels == "z_transport_exact_point"
    assert study._engine.structure_source == "explicit"
    preview = study.preview_transform("display_precision")
    assert preview["refused"] == "false"
    refused_preview = study.preview_transform("change_graph")
    assert refused_preview["refused"] == "true"
    assert refused_preview["refusal_code"] == "option_not_applicable"
    study_view = require_success(load(bytes(outcome.export())))
    assert [row[0] for row in study_view.response.values] == pytest.approx([0.2, 0.8])
    assert study.inspect().identification.available

    # The result view carries one z-transport artifact per grid point, and
    # every reloaded number is recomputed by the native consumer.
    exported = outcome.export()
    blob = bytes(exported)
    payload = json.loads(exported.family_data[len(b"ANTECEDENT-TRANSPORT-VIEW\x01") :])
    assert len(payload["specialist_artifacts"]) == 2
    loaded = require_success(load(blob))
    assert isinstance(loaded, CausalResponseView)
    assert [row[0] for row in loaded.response.values] == pytest.approx([0.2, 0.8])
    assert loaded.identification.status == "NonparametricallyIdentified"
    assert loaded.transport.formula == result.transport.formula
    assert loaded.transport.bindings == result.transport.bindings
    # Editing a point artifact inside the envelope is refused on load.
    import base64
    import struct

    first = base64.b64decode(payload["specialist_artifacts"][0])
    probabilities = transport.advanced.consume_z_transport_artifact(first).to_dict()[
        "probabilities"
    ]

    def point_bytes(value):
        return b"\xfb" + struct.pack(">d", value)

    pattern = point_bytes(probabilities[0])

    def move(data):
        if pattern not in data:
            raise LookupError(probabilities[0])
        return data.replace(pattern, point_bytes(probabilities[0] + 0.05), 1)

    # The point artifact is a frame around a sealed container: the edit is sealed again.
    edited = edit_nested(first, move)
    payload["specialist_artifacts"][0] = base64.b64encode(edited).decode("ascii")
    with pytest.raises(CausalSerializationError, match="does not replay"):
        require_success(
            load(
                edit_family(
                    blob,
                    lambda family: b"ANTECEDENT-TRANSPORT-VIEW\x01" + json.dumps(payload).encode(),
                )
            )
        )

    contrast = analyze(
        transport.ExactTransportData((_surrogate_law(),)),
        graph=graph,
        query=transport.Transport(
            AverageEffect("x", "y"), target="target", evidence=_restricted_query().evidence
        ),
    )
    reloaded = require_success(load(bytes(contrast.export())))
    assert isinstance(reloaded, AnalysisResult)
    assert reloaded.answer.value == pytest.approx(0.6)


def test_restricted_rebind_with_a_new_snapshot_identity_rebinds_laws_and_catalog():
    from antecedent import prepare

    study = prepare(
        transport.ExactTransportData((_snapshot_law("snap_one"),)),
        graph=_surrogate_graph(),
        query=_restricted_query(),
    )
    first = require_success(estimate(study))
    assert first.transport.bindings == ("source:z=0.0:snap_one",)
    two = rebind(study, data=transport.ExactTransportData((_snapshot_law("snap_two"),)))
    second = require_success(estimate(two))
    assert second.transport.bindings == ("source:z=0.0:snap_two",)
    assert [row[0] for row in second.response.values] == pytest.approx([0.2, 0.8])
    # Same identity, native rebind: still the same claim.
    third = require_success(
        estimate(rebind(two, data=transport.ExactTransportData((_snapshot_law("snap_two"),))))
    )
    assert third.transport.bindings == ("source:z=0.0:snap_two",)
    three = rebind(study, data=transport.ExactTransportData((_snapshot_law("snap_three"),)))
    assert not hasattr(three, "export")
    assert require_success(estimate(three)).transport.bindings == ("source:z=0.0:snap_three",)
    # The source study and its first outcome keep their original binding.
    assert require_success(estimate(study)).transport.bindings == ("source:z=0.0:snap_one",)


def test_restricted_missing_evidence_is_named_in_variables_and_survives_export():
    from antecedent import load

    query = transport.Transport(
        AverageEffect("x", "y"), target="target", evidence=_restricted_query().evidence
    )
    ident = identify(graph=_surrogate_graph(), query=query)
    assert ident.status == "NotIdentified"
    assert ident.certificate["outcome"] == "missing_evidence"
    assert "VariableId" not in json.dumps(ident.to_dict()["certificate"])
    assert ident.certificate["engine"]["missing"]["kind"] in {
        "unassigned_controllable",
        "cited_factor",
    }
    assert (
        "names no level" in ident.certificate["missing_detail"]
        or "not supplied" in ident.certificate["missing_detail"]
    )
    result = analyze(None, graph=_surrogate_graph(), query=query)
    assert result.answer.kind == "unavailable"
    exported = result.export()
    blob = bytes(exported)
    payload = json.loads(exported.family_data[len(b"ANTECEDENT-TRANSPORT-VIEW\x01") :])
    assert "identification_snapshot" in payload
    loaded = require_success(load(blob))
    assert loaded.answer.kind == "unavailable"
    assert loaded.identification.status == "NotIdentified"


def _statistical_study():
    from antecedent import prepare

    from test_transport_statistical import fixture

    identified, catalog, data = fixture()
    study = prepare(
        data,
        query=transport.advanced.StatisticalTransportQuery(
            identified, catalog, {"x": 1.0}, bootstrap=0
        ),
    )
    return identified, catalog, data, study


def test_statistical_support_row_budget_is_enforced_at_prepare():
    from antecedent import prepare
    from antecedent.errors import CausalResourceError
    from antecedent.transport import TransportEvaluation

    from test_transport_statistical import fixture

    identified, catalog, data = fixture()
    with pytest.raises(CausalResourceError, match="max_support_rows"):
        prepare(
            data,
            query=transport.advanced.StatisticalTransportQuery(
                identified,
                catalog,
                {"x": 1.0},
                evaluation=TransportEvaluation(max_support_rows=1),
            ),
        )


def test_a_payload_that_is_not_statistical_data_is_refused_on_rebind():
    from antecedent.errors import CausalValueError

    _, _, data, study = _statistical_study()
    # A payload that is not statistical data is refused by the native snapshot parser
    # and leaves the source study untouched.
    with pytest.raises(CausalValueError, match="samples field"):
        require_success(estimate(rebind(study, data=tuple(data.laws))))
    with pytest.raises(CausalValueError, match="RegimeSample"):
        require_success(
            estimate(
                rebind(
                    study,
                    data=transport.StatisticalTransportData(samples=(_surrogate_law(),)),
                )
            )
        )


def test_a_cancelled_statistical_estimate_leaves_the_source_outcome_untouched():
    from antecedent.errors import CausalCancelledError
    from antecedent.state import CancellationToken

    _, _, _, study = _statistical_study()
    outcome = estimate(study)
    result = require_success(outcome)
    token = CancellationToken()
    cancelled = ant_reconfigure(study, execution=Execution(cancel=token))
    before = bytes(outcome.export())
    token.cancel()
    with pytest.raises(
        CausalCancelledError,
        match="transport (statistical execution|provider materialization) cancelled",
    ):
        require_success(estimate(cancelled))
    assert bytes(outcome.export()) == before
    assert require_success(estimate(study)).probabilities == pytest.approx(result.probabilities)
