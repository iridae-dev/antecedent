"""Joint mechanism deviations of the registered surrogate z formula (Python surface)."""

import json

import pytest
from antecedent import Admg
from antecedent import _reason_details as reason_details
from antecedent._artifact_protocol import ExportedArtifact
from antecedent.errors import CausalSerializationError, CausalUnsupportedError, CausalValueError
from antecedent.execution import Execution
from antecedent.outcomes import require_success
from antecedent.transport import advanced as transport

from container_edit import edit_family

P_W = {0: 0.65, 1: 0.35}
P_Y1 = {(0, 0): 0.2, (0, 1): 0.5, (1, 0): 0.3, (1, 1): 0.8}


def fixture():
    names = ["w", "z", "x", "y"]
    graph = Admg.from_edges(
        names,
        [("w", "z"), ("z", "x"), ("x", "y"), ("w", "y")],
        [("w", "y"), ("z", "y"), ("z", "x")],
    )
    query = transport.ZTransportQuery(
        transport.SelectionDiagram("source", "target", []),
        outcomes=["y"],
        treatments=["x"],
        controllable=["z"],
        experiment_assignment={"z": 0.0},
    )
    builder = transport.identify_z_transport(graph=graph, query=query)
    assert builder.outcome == "identified"
    coordinates = tuple(transport.VariableCoordinate(name, "binary") for name in names)
    catalog = transport.EvidenceCatalog(
        environments=(transport.Environment("source", coordinates),),
        regimes=(
            transport.EvidenceRegime(
                "do_z_0",
                "source",
                kind="experimental",
                interventions=["z"],
                intervention_values={"z": 0.0},
                measured=names,
            ),
        ),
        bindings=(
            transport.RegimeBinding(
                "do_z_0",
                "snapshot_z0",
                schema_names=names,
                sampling="independent",
                dependence="independent_studies",
            ),
        ),
    )
    probabilities = []
    for w in (0, 1):
        for x in (0, 1):
            for y in (0, 1):
                p_y = P_Y1[(w, x)] if y else 1.0 - P_Y1[(w, x)]
                probabilities.append(P_W[w] * (0.4 if x else 0.6) * p_y)
    law = transport.ExactDiscreteLaw(
        "source",
        "do_z_0",
        (("w", (0.0, 1.0)), ("x", (0.0, 1.0)), ("y", (0.0, 1.0))),
        tuple(probabilities),
        "snapshot_z0",
        interventions=(("z", 0.0),),
    )
    return graph, builder, catalog, (law,)


def closed_form(kernel, parent):
    """Independent closed form of the joint range for a binary outcome (spread 1)."""
    delta = {w: P_Y1[(w, 1)] - P_Y1[(w, 0)] for w in (0, 1)}
    up = {w: (1 - kernel) * delta[w] + kernel for w in (0, 1)}
    down = {w: (1 - kernel) * delta[w] - kernel for w in (0, 1)}
    upper = (1 - parent) * sum(P_W[w] * up[w] for w in (0, 1)) + parent * max(up.values())
    lower = (1 - parent) * sum(P_W[w] * down[w] for w in (0, 1)) + parent * min(down.values())
    return lower, upper


DEVIATION = transport.JointDeviation(
    {"shared_parent_marginal": 0.3, "outcome_kernel": 0.2},
    decision_threshold=0.5,
    frontier_points=9,
)


def prepared_stage():
    graph_builder, builder, catalog, laws = fixture()
    prepared = builder.prepare_exact(catalog, laws, {"x": 1.0})
    del builder, graph_builder
    return prepared


def test_joint_sensitivity_executes_the_retained_plan_after_builder_disposal():
    graph_builder, builder, catalog, laws = fixture()
    program = builder.inspect_proof(catalog)
    assert program["rules"] == ["ztr.surrogate_factorization"]
    prepared = builder.prepare_exact(catalog, laws, {"x": 1.0})
    del builder, graph_builder
    plan = json.loads(require_success(prepared.estimate()))
    assert plan["status"] == "available"
    joint = transport.joint_mechanism_sensitivity(prepared, DEVIATION)
    lower, upper = closed_form(0.2, 0.3)
    assert joint["assumption_range"]["minimum"] == pytest.approx(lower, abs=1e-12)
    assert joint["assumption_range"]["maximum"] == pytest.approx(upper, abs=1e-12)
    assert joint["baseline"] == pytest.approx(0.65 * 0.3 + 0.35 * 0.5, abs=1e-12)
    assert joint["inference_claim"] == "assumption_range"
    assert "not a confidence interval" in joint["interpretation"]
    assert joint["uncertainty"]["status"] == "no_interval_method"
    assert joint["uncertainty"]["reason_code"] == "uncertainty_representation_insufficient"
    assert [f["factor"] for f in joint["factors"]] == ["outcome_kernel", "shared_parent_marginal"]
    assert len(joint["frontier"]) == 9
    assert joint["receipt"]["stop"] is None
    # The kernel axis is the one-factor tipping point of the same stage.
    one_factor = prepared.mechanism_sensitivity(0.2, 0.45)
    kernel_only = transport.joint_mechanism_sensitivity(
        prepared, transport.JointDeviation({"outcome_kernel": 0.2}, decision_threshold=0.45)
    )
    assert kernel_only["assumption_range"] == one_factor["assumption_range"]
    assert kernel_only["axis_tipping"][0]["analytic"] == one_factor["tipping_fraction"]


def test_export_joint_sensitivity_after_builder_disposal():
    prepared = prepared_stage()
    builder = None
    with pytest.raises(Exception, match="estimate before exporting"):
        transport.export_joint_mechanism_sensitivity(prepared, DEVIATION)
    plan = json.loads(require_success(prepared.estimate()))
    assert plan["status"] == "available" and builder is None
    artifact = transport.export_joint_mechanism_sensitivity(prepared, DEVIATION)
    assert isinstance(artifact, ExportedArtifact) and len(bytes(artifact)) > 100
    # The v2 one-factor consumer refuses the v3 artifact by version.
    with pytest.raises(CausalSerializationError):
        transport.consume_z_transport_sensitivity_artifact(artifact)


def test_consume_joint_sensitivity_artifact_replays_the_retained_plan():
    prepared = prepared_stage()
    builder = None
    plan = json.loads(require_success(prepared.estimate()))
    assert plan["status"] == "available" and builder is None
    artifact = transport.export_joint_mechanism_sensitivity(prepared, DEVIATION)
    consumed = transport.consume_joint_mechanism_sensitivity_artifact(artifact)
    live = transport.joint_mechanism_sensitivity(prepared, DEVIATION)
    assert consumed["version"] == 3
    assert list(consumed["outcome"]["range"]) == [
        live["assumption_range"]["minimum"],
        live["assumption_range"]["maximum"],
    ]
    assert consumed["inference_claim"] == "assumption_range"
    assert consumed["sampling"]["interval"] is None
    assert consumed["sampling"]["status"] == "no_interval_method"
    assert consumed["receipt"]["operations_consumed"] == live["receipt"]["operations_consumed"]


def test_prepare_estimate_joint_sensitivity_export_and_independent_consume():
    prepared = prepared_stage()
    require_success(prepared.estimate())
    artifact = transport.export_joint_mechanism_sensitivity(prepared, DEVIATION)
    del prepared
    consumed = transport.consume_joint_mechanism_sensitivity_artifact(artifact)
    lower, upper = closed_form(0.2, 0.3)
    assert consumed["outcome"]["range"][0] == pytest.approx(lower, abs=1e-12)
    assert consumed["outcome"]["range"][1] == pytest.approx(upper, abs=1e-12)
    assert consumed["premises_digest"] and consumed["data_digest"]
    # Stored limits above the consumer's maxima refuse before any replay.
    with pytest.raises(CausalUnsupportedError) as caught:
        transport.consume_joint_mechanism_sensitivity_artifact(artifact, max_search_operations=10)
    assert caught.value.reason_code == "route_not_supported"
    assert reason_details.joint_sensitivity.CONSUMER_LIMITS in str(caught.value)


def counted_stage():
    _graph, builder, catalog, laws = fixture()
    base = laws[0]
    n = 80
    counts = [round(p * n) for p in base.probabilities]
    counts[-1] += n - sum(counts)
    total = sum(counts)
    law = transport.ExactDiscreteLaw(
        base.population,
        base.regime,
        base.axes,
        tuple(c / total for c in counts),
        base.snapshot_identity,
        interventions=base.interventions,
        empirical_counts=tuple(counts),
    )
    prepared = builder.prepare_exact(catalog, (law,), {"x": 1.0})
    del builder
    return prepared


def test_the_endpoint_bootstrap_interval_replays():
    prepared = counted_stage()
    plan = json.loads(require_success(prepared.estimate()))
    assert plan["status"] == "available"
    first = transport.joint_mechanism_sensitivity_interval(prepared, DEVIATION, replicates=199)
    second = transport.joint_mechanism_sensitivity_interval(prepared, DEVIATION, replicates=199)
    lower, upper, coverage_target = first
    assert lower <= upper
    assert coverage_target.startswith("one_sided:")
    # The interval is a one-sided bound on each endpoint of the assumption range: it contains the
    # plug-in range of the counted law and the population range of the exact closed form.
    plug_in = transport.joint_mechanism_sensitivity(prepared, DEVIATION)["assumption_range"]
    population_lower, population_upper = closed_form(0.2, 0.3)
    assert lower < plug_in["minimum"] < plug_in["maximum"] < upper
    assert lower < population_lower < population_upper < upper
    # The counted law (n = 80) is a sample of the population: its range is near, not on, the closed form.
    assert plug_in["minimum"] == pytest.approx(population_lower, abs=0.05)
    assert plug_in["maximum"] == pytest.approx(population_upper, abs=0.05)
    assert first == second
    # Calibration annotates: fewer replicates or another level are computed, not refused.
    for kwargs in ({"replicates": 198}, {"level": 0.9}):
        annotated = transport.joint_mechanism_sensitivity_interval(prepared, DEVIATION, **kwargs)
        assert annotated.lower <= annotated.upper
        assert annotated.calibration["status"] != "calibrated"
    assert first.calibration["status"] in {
        "calibrated",
        "outside_measured_scope",
        "measured_below_nominal",
        "not_measured",
    }
    for kwargs in ({"replicates": 1}, {"replicates": 2001}):
        with pytest.raises(CausalUnsupportedError) as caught:
            transport.joint_mechanism_sensitivity_interval(prepared, DEVIATION, **kwargs)
        assert caught.value.reason_code == "route_not_supported"
        assert reason_details.joint_sensitivity.BOUNDS_EXCEEDED in str(caught.value)
    with pytest.raises(CausalUnsupportedError) as exact:
        transport.joint_mechanism_sensitivity_interval(prepared_stage(), DEVIATION, replicates=199)
    assert exact.value.reason_code == "transport_numerical_failure"
    assert "exact_supplied_law_no_sampling_uncertainty" in str(exact.value)


def test_out_of_scope_requests_refuse_with_reason_codes():
    prepared = prepared_stage()
    cases = [
        (
            transport.JointDeviation({"outcome_kernel": 0.1}, total_budget=0.1),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.joint_sensitivity.BUDGET_COUPLING,
        ),
        (
            transport.JointDeviation({"outcome_kernel": 0.1, "fixed_graph_parent": 0.1}),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.joint_sensitivity.FIXED_GRAPH_PARENT,
        ),
        (
            transport.JointDeviation({"fixed_graph_conditional": 0.1}),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.joint_sensitivity.FIXED_GRAPH_CONDITIONAL,
        ),
        (
            transport.JointDeviation({"source_target_discrepancy": 0.1}),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.joint_sensitivity.SOURCE_TARGET_DISCREPANCY,
        ),
        (
            transport.JointDeviation({"treatment_mechanism": 0.1}),
            CausalValueError,
            "invalid_argument",
            reason_details.joint_sensitivity.TREATMENT_FACTOR,
        ),
        (
            transport.JointDeviation({"outcome_kernel": 1.5}),
            CausalValueError,
            "invalid_argument",
            reason_details.joint_sensitivity.INVALID_FRACTION,
        ),
        (
            transport.JointDeviation({"latent_mechanism": 0.1}),
            CausalValueError,
            "invalid_argument",
            reason_details.joint_sensitivity.UNKNOWN_FACTOR,
        ),
        (
            transport.JointDeviation({"outcome_kernel": 0.1}, frontier_points=258),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.joint_sensitivity.BOUNDS_EXCEEDED,
        ),
        (
            transport.JointDeviation({}),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.joint_sensitivity.FACTOR_COUNT,
        ),
    ]
    for deviation, error, code, detail in cases:
        with pytest.raises(error) as caught:
            transport.joint_mechanism_sensitivity(prepared, deviation)
        assert caught.value.reason_code == code, detail
        assert detail in str(caught.value)
    # The factor cap is two: a third declaration of any kind refuses by count.
    for third in ("treatment_mechanism", "fixed_graph_parent", "source_target_discrepancy"):
        deviation = transport.JointDeviation(
            {"outcome_kernel": 0.1, "shared_parent_marginal": 0.1, third: 0.1}
        )
        with pytest.raises(
            CausalUnsupportedError, match=reason_details.joint_sensitivity.FACTOR_COUNT
        ) as caught:
            transport.joint_mechanism_sensitivity(prepared, deviation)
        assert caught.value.reason_code == "route_not_supported"
    # A non-finite threshold refuses at construction with the same reason code and
    # detail as the Rust contract (invalid_argument / joint_sensitivity.invalid_threshold).
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(
            CausalValueError, match=reason_details.joint_sensitivity.INVALID_THRESHOLD
        ) as caught:
            transport.JointDeviation({"outcome_kernel": 0.1}, decision_threshold=bad)
        assert caught.value.reason_code == "invalid_argument"


def test_tampered_joint_artifact_fails_with_typed_errors():
    prepared = prepared_stage()
    require_success(prepared.estimate())
    artifact = bytes(transport.export_joint_mechanism_sensitivity(prepared, DEVIATION))
    # A flipped byte inside the embedded baseline changes the data identity.
    tampered = edit_family(
        artifact, lambda family: family.replace(b"snapshot_z0", b"snapshot_z1", 1)
    )
    with pytest.raises((CausalUnsupportedError, CausalSerializationError)) as caught:
        transport.consume_joint_mechanism_sensitivity_artifact(tampered)
    assert getattr(caught.value, "reason_code", None) == "transport_not_certified"
    assert "joint_sensitivity." in str(caught.value)
    # Truncation is a decoding failure.
    with pytest.raises(CausalSerializationError):
        transport.consume_joint_mechanism_sensitivity_artifact(artifact[:-7])


def test_a_budget_or_cancellation_stop_keeps_the_exact_range_and_its_receipt():
    from antecedent.errors import CausalError
    from antecedent.state import CancellationToken

    prepared = prepared_stage()
    require_success(prepared.estimate())
    full = transport.joint_mechanism_sensitivity(prepared, DEVIATION)
    tight = transport.JointDeviation(
        {"shared_parent_marginal": 0.3, "outcome_kernel": 0.2},
        decision_threshold=0.5,
        frontier_points=9,
        max_operations=6,
    )
    stopped = transport.joint_mechanism_sensitivity(prepared, tight)
    # The range is exact whatever the frontier budget; the frontier is not.
    assert stopped["assumption_range"] == full["assumption_range"]
    assert stopped["receipt"]["stop"] == "search.operations"
    assert stopped["unresolved_detail"] == reason_details.joint_sensitivity.BUDGET
    assert stopped["receipt"]["unevaluated"]
    assert any(point["status"] == "unevaluated" for point in stopped["frontier"])
    assert len(stopped["frontier"]) == len(full["frontier"])
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalError, match=reason_details.joint_sensitivity.BUDGET) as cancelled:
        transport.joint_mechanism_sensitivity(
            prepared, DEVIATION, execution=Execution(cancel=token)
        )
    assert cancelled.value.reason_code == "transport_budget_cancel"


def test_interval_artifact_replays_two_draws_and_keeps_current_calibration_separate():
    prepared = counted_stage()
    require_success(prepared.estimate())
    artifact = transport.export_joint_sensitivity_interval(
        prepared, DEVIATION, seed=7, replicates=2, level=0.9
    )
    read = artifact.replay()
    assert read.acceptance.replayed
    import antecedent as ant

    assert require_success(ant.load(artifact)).acceptance.replayed
    assert read["version"] == 1 and read["seed"] == 7
    assert read["numerical"]["counts"][0] == 2
    assert read["calibration"]["status"] != "calibrated"
    with pytest.raises(CausalUnsupportedError) as error:
        artifact.replay(max_replicates=1)
    assert error.value.reason_code == "route_not_supported"
    with pytest.raises(CausalUnsupportedError):
        artifact.replay(max_search_operations=1)
