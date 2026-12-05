"""TransportQuery and InterferenceQuery on the golden Python lifecycle.

Both supported design cells run on ``analyze`` and retain a study exactly like
every other supported cell::

    result = ant.analyze(data, graph=graph, query=query)
    study = result.study
    updated = ant.estimate(ant.rebind(study, data=new_data))
    report = result.inspect().to_dict()
    loaded = ant.load(result.export())

with no warnings. The retained study re-executes the same program, a rebound
branch executes on the new data, the export verifies and its answer is the live
answer, and the calibration slot carries the match key the coverage harness
binds records under. Operations with no meaning for a design-defined estimand
(retarget, a second-click refuter suite, a bootstrap) refuse with a registered
reason code, and so does a construction outside the supported cell. The
unsupported utilities ``transport.estimate_trial_effect`` and
``interference.estimate`` keep that unsupported behaviour and call the same Rust
estimator, so on a supported construction they report the analysis's point numbers.
"""

from __future__ import annotations

import json
import warnings

import antecedent as ant
import numpy as np
import pytest
from antecedent import interference
from antecedent.errors import CausalUnsupportedError
from antecedent.outcomes import require_success
from antecedent.prepared import PreparedAnalysis
from antecedent.transport import advanced as transport
from antecedent.transport.advanced import TransportQuery

from _loaded_results import assert_answer_kept, assert_refutation_replay_withheld
from _repo_text import REPO_ROOT, read_text

ROOT = REPO_ROOT
TRANSPORT_PIN = json.loads(
    read_text(
        ROOT
        / "assurance/verification/conformance"
        / "estimate"
        / "staged_transport"
        / "expected.json"
    )
)
INTERFERENCE_PIN = json.loads(
    read_text(
        ROOT
        / "assurance/verification/conformance"
        / "response"
        / "randomized_interference"
        / "expected.json"
    )
)

TRANSPORT_NAMES = ["a", "y", "trial", "s", "e", "x"]


def _transport_data(n: int, seed: int) -> dict[str, np.ndarray]:
    """Trial membership ``S | x ~ Bern(σ(x/2))``, randomized ``a`` in the trial."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    s = 1.0 / (1.0 + np.exp(-0.5 * x))
    trial = rng.uniform(size=n) < s
    a = np.where(trial, (rng.uniform(size=n) < 0.5).astype(float), 0.0)
    y = np.where(trial, 1.0 + a * (1.0 + x) + x + rng.normal(size=n), 0.0)
    return {"a": a, "y": y, "trial": trial.astype(float), "s": s, "e": np.full(n, 0.5), "x": x}


def _transport_graph() -> ant.Admg:
    return ant.Admg.from_edges(TRANSPORT_NAMES, [("a", "y"), ("x", "y")])


def _transport_query(**overrides: object) -> TransportQuery:
    fields: dict[str, object] = {
        "trial": "trial",
        "selection_probability": "s",
        "treatment_probability": "e",
    }
    fields.update(overrides)
    return TransportQuery(
        ant.ResponseCurve("a", "y", grid=[0.0, 1.0]),
        transport.SelectionDiagram("trial", "target", ["x"]),
        source_experiments=["a"],
        **fields,  # type: ignore[arg-type]
    )


UNITS = 40


def _ring() -> list[tuple[int, int]]:
    return [((i + 1) % UNITS, i) for i in range(UNITS)] + [
        ((i - 1) % UNITS, i) for i in range(UNITS)
    ]


def _interference_design(seed: int = 3) -> tuple[list[bool], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    assignment = rng.uniform(size=UNITS) < 0.5
    neighbors = np.array(
        [int(assignment[(i + 1) % UNITS]) + int(assignment[(i - 1) % UNITS]) for i in range(UNITS)]
    )
    y = 1.0 + 2.0 * assignment + 0.5 * neighbors + rng.normal(size=UNITS)
    return [bool(value) for value in assignment], {"y": y}


def _interference_query(assignment: list[bool], **overrides: object) -> ant.InterferenceQuery:
    fields: dict[str, object] = {"network": _ring(), "realized_assignment": assignment}
    fields.update(overrides)
    return ant.InterferenceQuery(
        interference.BernoulliAssignment(0.5),
        interference.NeighborCount(),
        interference.ExposureContrast(
            "y", interference.ExposureLevel(0.0), interference.ExposureLevel(1.0)
        ),
        **fields,  # type: ignore[arg-type]
    )


def _golden(data, graph, query, new_data):
    """The five golden lines, under an error filter for every warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = require_success(ant.analyze(data, graph=graph, query=query))
        study = result.study
        updated = require_success(ant.estimate(ant.rebind(study, data=new_data)))
        report = result.inspect().to_dict()
        exported = bytes(result.export())
        retained = ant.artifacts.artifact_identity(exported)
        loaded = require_success(ant.load(exported, retained_identity=retained))
    return result, study, updated, report, loaded


def _assert_lifecycle(
    result, study, updated, report, loaded, *, fresh, coordinate, key, dependency
):
    assert isinstance(study, PreparedAnalysis)
    assert result.answer.kind == "point"

    # rebinding executes the same program on the new data, on a new branch.
    assert updated.program_id == result.program_id
    assert updated.data_snapshot_id != result.data_snapshot_id
    assert updated.answer == fresh.answer
    assert updated.data_snapshot_id == fresh.data_snapshot_id
    assert updated.estimate.ate != result.estimate.ate
    # ...and the original study is unchanged: it still executes its own data.
    again = require_success(study.estimate())
    assert again.answer == result.answer
    assert again.claim_id == result.claim_id

    # inspect() reports identification, the answer, the calibration slot and identities.
    assert report["identification"]["available"] is True
    assert report["answer"]["kind"] == "point"
    assert report["answer"]["value"] == result.answer.value
    assert report["calibration"]["status"] in {
        "calibrated",
        "outside_measured_scope",
        "measured_below_nominal",
        "not_measured",
    }
    for identity in ("program_id", "claim_id", "data_snapshot_id", "identification_id"):
        assert report[identity], identity
    assert report["support"]["payload"]["matrix_coordinate"] == coordinate

    # export -> load round-trips the identities and keeps the answer, but a replay cannot
    # recompute the checked operation without the retained proof, and the default refutation
    # reports it carries have no checked replay: it names both as not replayable.
    assert_refutation_replay_withheld(loaded)
    assert dependency in loaded.replay().acceptance.not_replayable
    assert loaded.decoded_artifact.payload_kind == "analysis_result"
    assert loaded.program_id == result.program_id
    assert loaded.claim_id == result.claim_id
    for name in ("status", "reason", "record_id", "observed_coverage"):
        assert getattr(loaded.calibration, name) == getattr(result.calibration, name), name
    assert bytes(loaded.export()) == bytes(result.export())

    # The calibration slot carries the key a harness-measured record binds under.
    basis = loaded.decoded_artifact.contract["claim"]["calibration"]["basis"]["key"]
    assert {name: basis[name] for name in key} == key
    assert basis["level"] == pytest.approx(0.95)


def test_route_transport_tabular_explicit():
    """Derived product route (`test_python_products.py`): TransportQuery retains its study."""
    data, new_data = _transport_data(400, 1), _transport_data(400, 2)
    result, study, updated, report, loaded = _golden(
        data, _transport_graph(), _transport_query(), new_data
    )
    fresh = require_success(
        ant.analyze(new_data, graph=_transport_graph(), query=_transport_query())
    )
    _assert_lifecycle(
        result,
        study,
        updated,
        report,
        loaded,
        fresh=fresh,
        # The omitted suite maps to the full support axis; it is not an explicit Full suite.
        coordinate="TransportQuery:Admg:explicit:Frequentist:full",
        dependency="dependencies.checked_transport_trial_operation",
        key={
            "query": "TransportQuery",
            "graph_class": "Admg",
            "structure": "fixed",
            "modality": "tabular",
            "inference": "Frequentist",
            "estimator": "transport.trial_ipw",
            "interval_method": "analytic_se",
            "dependence": "iid",
            "identification": "point",
        },
    )
    assert result.identification.status == "NonparametricallyIdentified"
    assert result.identification.method.startswith("transport.sid")
    assert result.estimate.estimator_id == "transport.trial_ipw"
    overlap = result.transport_overlap
    assert overlap is not None
    assert overlap.treatment.probability_min == overlap.treatment.probability_max == 0.5
    trial_rows = data["trial"] != 0.0
    assert overlap.selection.probability_min == pytest.approx(float(np.min(data["s"][trial_rows])))


def test_transport_and_interference_without_refutation_keep_their_answer_on_load():
    """The same routes without refutation reports keep the recorded answer, naming the seal."""
    data = _transport_data(400, 1)
    transport_result = require_success(
        ant.analyze(data, graph=_transport_graph(), query=_transport_query(), refute="none")
    )
    assignment, interference_data = _interference_design()
    interference_result = require_success(
        ant.analyze(
            interference_data,
            graph=[],
            query=_interference_query(assignment),
            refute="none",
        )
    )
    for result, dependency in (
        (transport_result, "dependencies.checked_transport_trial_operation"),
        (interference_result, "dependencies.checked_interference_operation"),
    ):
        loaded = require_success(ant.load(bytes(result.export())))
        assert_answer_kept(loaded)
        assert not loaded.acceptance.replayed
        assert dependency in loaded.replay().acceptance.not_replayable
        assert loaded.answer == result.answer


def test_route_transport_tabular_accepted():
    """Derived product route (`test_python_products.py`): an accepted-structure TransportQuery retains."""
    data, new_data = _transport_data(400, 1), _transport_data(400, 2)
    graph = ant.AcceptedGraph(_transport_graph())
    result, study, updated, report, loaded = _golden(data, graph, _transport_query(), new_data)
    fresh = require_success(ant.analyze(new_data, graph=graph, query=_transport_query()))
    _assert_lifecycle(
        result,
        study,
        updated,
        report,
        loaded,
        fresh=fresh,
        # The omitted suite maps to the full support axis; it is not an explicit Full suite.
        coordinate="TransportQuery:Admg:accepted:Frequentist:full",
        dependency="dependencies.checked_transport_trial_operation",
        key={},
    )
    assert result.estimate.estimator_id == "transport.trial_ipw"
    explicit = require_success(
        ant.analyze(data, graph=_transport_graph(), query=_transport_query())
    )
    assert result.answer == explicit.answer


def test_route_interference_tabular_explicit():
    """Derived product route (`test_python_products.py`): InterferenceQuery retains its study."""
    assignment, data = _interference_design()
    new_data = {"y": data["y"] + np.linspace(0.0, 1.0, UNITS)}
    query = _interference_query(assignment)
    result, study, updated, report, loaded = _golden(data, [], query, new_data)
    fresh = require_success(ant.analyze(new_data, graph=[], query=query))
    _assert_lifecycle(
        result,
        study,
        updated,
        report,
        loaded,
        fresh=fresh,
        # The omitted suite maps to the full support axis; it is not an explicit Full suite.
        coordinate="InterferenceQuery:Dag:explicit:Frequentist:full",
        dependency="dependencies.checked_interference_operation",
        key={
            "query": "InterferenceQuery",
            "graph_class": "Dag",
            "structure": "fixed",
            "modality": "tabular",
            "inference": "Frequentist",
            "estimator": "interference.ht_hajek",
            "interval_method": "analytic_se",
            "dependence": "iid",
            "identification": "point",
        },
    )
    assert result.identification.status == "NonparametricallyIdentified"
    assert result.identification.method == "interference.design"
    contrast = result.interference
    assert contrast is not None
    assert result.estimate.ate == contrast.contrast.horvitz_thompson
    # Independent Horvitz-Thompson contrast from the definition: own 1 vs own 0 with no treated
    # neighbour, each exposure having Bernoulli(1/2) probability 0.5 * 0.5^2 (the product's
    # probabilities are Monte Carlo at 40 units, hence the 0.05 band around the exact one).
    treated = np.array(assignment, dtype=float)
    neighbors = np.array(
        [treated[(i + 1) % UNITS] + treated[(i - 1) % UNITS] for i in range(UNITS)]
    )
    pi = 0.5 * 0.25
    y = data["y"]
    exact = (
        y[(treated == 1.0) & (neighbors == 0.0)].sum()
        - y[(treated == 0.0) & (neighbors == 0.0)].sum()
    ) / (pi * UNITS)
    assert result.estimate.ate == pytest.approx(exact, abs=0.05)
    assert result.estimate.se_analytic == pytest.approx(
        np.sqrt(contrast.contrast.conservative_variance)
    )
    assert updated.interference.contrast == fresh.interference.contrast


def test_cluster_partial_interference_retains_study_and_refuses_cross_cluster_edges():
    clusters = [0, 0, 1, 1, 2, 2, 3, 3]
    assignment = [False] * 4 + [True] * 4
    edges = [(i, i + 1) for i in range(0, 8, 2)] + [(i + 1, i) for i in range(0, 8, 2)]
    contrast = interference.ExposureContrast(
        "y", interference.ExposureLevel(0.0, 0.0), interference.ExposureLevel(1.0, 1.0)
    )
    query = ant.InterferenceQuery(
        interference.ClusterRandomization(clusters, treated_clusters=2),
        interference.NeighborFraction(),
        contrast,
        network=edges,
        realized_assignment=assignment,
        partial_interference=interference.PartialInterference(clusters),
    )
    data = {"y": [1.0] * 4 + [3.0] * 4}
    result = require_success(ant.analyze(data, graph=[], query=query))
    assert result.estimate.ate == pytest.approx(2.0)
    assert result.interference.contrast.hajek == pytest.approx(2.0)
    assert result.estimate.se_analytic == pytest.approx(0.0)
    assert result.answer.kind == "point"
    assert result.evidence_status == "off_axis"
    assert result.inspect().to_dict()["calibration"]["status"] == "not_measured"
    assert "partial_interference" in " ".join(result.assumptions or [])
    rebound = ant.rebind(result.study, data={"y": [2.0] * 4 + [5.0] * 4})
    assert require_success(ant.estimate(rebound)).estimate.ate == pytest.approx(3.0)
    assert require_success(result.study.estimate()).estimate.ate == pytest.approx(2.0)
    loaded = require_success(ant.load(bytes(result.export())))
    assert loaded.decoded_artifact.to_dict()["payload"]["estimate"] == pytest.approx(2.0)

    crossed = ant.InterferenceQuery(
        query.assignment,
        query.exposure,
        contrast,
        network=[*edges, (0, 2)],
        realized_assignment=assignment,
        partial_interference=query.partial_interference,
    )
    with pytest.raises(ValueError, match="crosses cluster boundary"):
        require_success(ant.analyze(data, graph=[], query=crossed))


def test_transport_analyze_reproduces_the_conformance_pin():
    names = ["a", "y", "trial", "s", "e"]
    data = {
        "a": [1.0, 0.0, 0.0, 0.0],
        "y": [3.0, 1.0, 0.0, 0.0],
        "trial": [1.0, 1.0, 0.0, 0.0],
        "s": [0.5] * 4,
        "e": [0.5] * 4,
    }
    result = require_success(
        ant.analyze(
            data,
            graph=ant.Admg.from_edges(names, [("a", "y")]),
            query=TransportQuery(
                ant.ResponseCurve("a", "y", grid=[0.0, 1.0]),
                transport.SelectionDiagram("trial", "target", []),
                source_experiments=["a"],
                trial="trial",
                selection_probability="s",
                treatment_probability="e",
            ),
        )
    )
    assert abs(result.estimate.ate - TRANSPORT_PIN["ipw"]) <= TRANSPORT_PIN["tolerance"]


def test_interference_analyze_reproduces_the_conformance_pin():
    pin = INTERFERENCE_PIN
    query = ant.InterferenceQuery(
        interference.BernoulliAssignment(pin["design"]["probability"]),
        interference.NeighborCount(),
        interference.ExposureContrast(
            "y",
            interference.ExposureLevel(pin["from"]["own"], pin["from"]["neighbors"]),
            interference.ExposureLevel(pin["to"]["own"], pin["to"]["neighbors"]),
        ),
        network=[tuple(edge) for edge in pin["directed_edges"]],
        realized_assignment=pin["assignment"],
    )
    result = require_success(ant.analyze({"y": pin["outcomes"]}, graph=[], query=query))
    expected, atol = pin["expected"], pin["tolerance"]["atol"]
    contrast = result.interference.contrast
    assert abs(contrast.horvitz_thompson - expected["horvitz_thompson_contrast"]) <= atol
    assert abs(contrast.hajek - expected["hajek_contrast"]) <= atol
    assert abs(contrast.conservative_variance - expected["conservative_variance"]) <= atol
    assert result.interference.from_probability_method == expected["probability_method"]


# --- the unsupported utilities share the estimator with the supported path -----------


def test_trial_effect_utility_and_analysis_share_the_estimator():
    data = _transport_data(300, 5)
    identification = transport.identify(
        graph=_transport_graph(),
        query=_transport_query(trial=None, selection_probability=None, treatment_probability=None),
    )
    utility = transport.estimate_trial_effect(
        identification,
        data["a"] != 0.0,
        data["y"],
        data["trial"] != 0.0,
        data["s"],
        data["e"],
    )
    analysis = require_success(
        ant.analyze(data, graph=_transport_graph(), query=_transport_query())
    )
    assert utility.ipw == analysis.estimate.ate
    assert utility.overlap == analysis.transport_overlap
    assert utility.rule == identification.certificate.rule


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_interference_utility_and_analysis_share_the_estimator():
    """An exactly enumerated design, so neither side draws a Monte Carlo stream."""
    pin = INTERFERENCE_PIN
    design = interference.BernoulliAssignment(pin["design"]["probability"])
    contrast = interference.ExposureContrast(
        "y",
        interference.ExposureLevel(pin["from"]["own"], pin["from"]["neighbors"]),
        interference.ExposureLevel(pin["to"]["own"], pin["to"]["neighbors"]),
    )
    edges = [tuple(edge) for edge in pin["directed_edges"]]
    utility = require_success(
        interference.estimate(
            {"y": pin["outcomes"]},
            assignment=pin["assignment"],
            edges=edges,
            query=ant.InterferenceQuery(design, interference.NeighborCount(), contrast),
        )
    )
    analysis = require_success(
        ant.analyze(
            {"y": pin["outcomes"]},
            graph=[],
            query=ant.InterferenceQuery(
                design,
                interference.NeighborCount(),
                contrast,
                network=edges,
                realized_assignment=pin["assignment"],
            ),
        )
    )
    assert utility.contrast == analysis.interference.contrast
    assert utility.from_probability_method == analysis.interference.from_probability_method


# --- operations with no meaning for a design-defined estimand refuse --------------


def _transport_result():
    return require_success(
        ant.analyze(_transport_data(200, 7), graph=_transport_graph(), query=_transport_query())
    )


def _interference_result():
    assignment, data = _interference_design()
    return require_success(ant.analyze(data, graph=[], query=_interference_query(assignment)))


@pytest.mark.parametrize(
    ("run", "rows"),
    [(_transport_result, 200), (_interference_result, UNITS)],
    ids=["transport", "interference"],
)
def test_retarget_refuses_a_design_defined_population(run, rows):
    result = run()
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(result.study.retarget(np.ones(rows), depends_on=[]))
    assert raised.value.reason_code == "population_not_estimable"
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(result.study.reexecute_retarget(bytes(result.export())))
    assert raised.value.reason_code == "population_not_estimable"


def test_second_click_refuter_suite_refuses_on_transport():
    result = _transport_result()
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(result.study.refute(suite="placebo"))
    assert raised.value.reason_code == "option_not_applicable"


def test_second_click_refutes_an_interference_contrast_without_refitting_it():
    result = _interference_result()
    refuted = require_success(result.study.refute(suite="full"))
    assert refuted.estimate.ate == result.estimate.ate
    assert refuted.validation.reports


def test_bootstrap_refuses_on_the_design_cells():
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(
            ant.analyze(
                _transport_data(200, 7),
                graph=_transport_graph(),
                query=_transport_query(),
                inference=ant.Frequentist(bootstrap=50),
            )
        )
    assert raised.value.reason_code == "option_not_applicable"
    assignment, data = _interference_design()
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(
            ant.analyze(
                data,
                graph=[],
                query=_interference_query(assignment),
                inference=ant.Frequentist(bootstrap=50),
            )
        )
    assert raised.value.reason_code == "option_not_applicable"


def test_constructions_outside_the_supported_cells_refuse():
    assignment, data = _interference_design()
    # Bernoulli and complete randomization run under every built-in mapping; a cluster
    # assignment outside its total-effect construction is still refused.
    clusters = [unit // 2 for unit in range(UNITS)]
    cluster_count = ant.InterferenceQuery(
        interference.ClusterRandomization(clusters, treated_clusters=UNITS // 4),
        interference.NeighborCount(),
        interference.ExposureContrast(
            "y", interference.ExposureLevel(0.0), interference.ExposureLevel(1.0)
        ),
        network=[],
        realized_assignment=[cluster < UNITS // 4 for cluster in clusters],
        partial_interference=interference.PartialInterference(clusters),
    )
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(ant.analyze(data, graph=[], query=cluster_count))
    assert raised.value.reason_code == "construction_not_supported"

    derivative = TransportQuery(
        ant.PointDerivative("a", "y", at=0.5),
        transport.SelectionDiagram("trial", "target", ["x"]),
        source_experiments=["a"],
        trial="trial",
        selection_probability="s",
        treatment_probability="e",
    )
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(
            ant.analyze(_transport_data(200, 7), graph=_transport_graph(), query=derivative)
        )
    assert raised.value.reason_code == "construction_not_supported"


def test_bayesian_trial_transport_and_validated_interference_axes_on_analyze():
    bayesian = require_success(
        ant.analyze(
            _transport_data(200, 7),
            graph=_transport_graph(),
            query=_transport_query(),
            inference=ant.Bayesian(n_draws=32),
        )
    )
    assert bayesian.evidence_status == "supported"
    assert bayesian.posterior is not None
    assignment, data = _interference_design()
    # Full validation runs the interference-native suite and an accepted structure runs the
    # same known-assignment contrast as the explicit one; the supported table has an evidence
    # row for each, so both execute supported.
    validated = require_success(
        ant.analyze(data, graph=[], query=_interference_query(assignment), refute="full")
    )
    assert validated.evidence_status == "supported"
    accepted = require_success(
        ant.analyze(
            data,
            graph=ant.AcceptedGraph(ant.Dag.from_edges(["y"], [])),
            query=_interference_query(assignment),
        )
    )
    assert accepted.evidence_status == "supported"


def test_route_interference_tabular_accepted():
    """Derived product route (`test_python_products.py`): an accepted-structure InterferenceQuery retains."""
    assignment, data = _interference_design()
    new_data = {"y": data["y"] + np.linspace(0.0, 1.0, UNITS)}
    query = _interference_query(assignment)
    graph = ant.AcceptedGraph(ant.Dag.from_edges(["y"], []))
    result, study, updated, report, loaded = _golden(data, graph, query, new_data)
    fresh = require_success(ant.analyze(new_data, graph=graph, query=query))
    _assert_lifecycle(
        result,
        study,
        updated,
        report,
        loaded,
        fresh=fresh,
        # The omitted suite maps to the full support axis; it is not an explicit Full suite.
        coordinate="InterferenceQuery:Dag:accepted:Frequentist:full",
        dependency="dependencies.checked_interference_operation",
        key={},
    )
    explicit = require_success(ant.analyze(data, graph=[], query=query))
    assert result.answer == explicit.answer


def test_interference_has_no_graph_posterior_mixture():
    assignment, data = _interference_design()
    posterior = ant.discovery.ExactDagPosterior().run(data, execution=ant.Execution(seed=1))
    with pytest.raises(CausalUnsupportedError) as raised:
        require_success(
            ant.analyze(data, discovery=posterior, query=_interference_query(assignment))
        )
    assert raised.value.reason_code == "option_not_applicable"


def test_analyze_requires_the_design_facts():
    with pytest.raises(ant.errors.CausalValueError, match="trial columns"):
        require_success(
            ant.analyze(
                _transport_data(50, 1),
                graph=_transport_graph(),
                query=_transport_query(
                    trial=None, selection_probability=None, treatment_probability=None
                ),
            )
        )
    assignment, data = _interference_design()
    with pytest.raises(ant.errors.CausalValueError, match="network"):
        require_success(
            ant.analyze(
                data,
                graph=[],
                query=_interference_query(assignment, network=None, realized_assignment=None),
            )
        )
    with pytest.raises(ant.errors.CausalValueError, match="supply all three"):
        _transport_query(treatment_probability=None)
    with pytest.raises(ant.errors.CausalValueError, match="supply both"):
        _interference_query(assignment, network=None)


def test_root_query_classes_are_the_stage_module_classes():
    assert TransportQuery is transport.TransportQuery
    assert ant.InterferenceQuery is interference.InterferenceQuery
    assert _transport_query().kind == "transport"
    assert _interference_query([True] * UNITS).kind == "interference"


def test_transport_catalog_survives_prepared_execution_and_export() -> None:
    data = _transport_data(300, 22)
    catalog = transport.EvidenceCatalog(
        regimes=[
            transport.EvidenceRegime(
                "randomized-a",
                "trial",
                kind="experimental",
                interventions=["a"],
                measured=["y", "x"],
            ),
            transport.EvidenceRegime("target-x", "target", measured=["x"]),
        ],
        target_sampling="representative_sample",
    )
    result = require_success(
        ant.analyze(
            data,
            graph=_transport_graph(),
            query=_transport_query(catalog=catalog),
            inference=ant.Frequentist(bootstrap=0),
            refute="none",
        )
    )
    operation = result.study.plan_view().operation
    assert operation["kind"] == "transport_trial"
    assert operation["rule"] and operation["plan_id"] and operation["identifier"]
    assert operation["posterior_draws"] is None, "a frequentist transport draws no posterior"
    loaded = require_success(ant.load(bytes(result.export())))
    restored_catalog = loaded.decoded_artifact.to_dict()["payload"]["query"]["transport"]["catalog"]
    assert [r["label"] for r in restored_catalog["regimes"]] == ["randomized-a", "target-x"]
    assert restored_catalog["target_sampling"] == "representative_sample"
    assert restored_catalog["regimes"][0]["interventions"] == [0]
    # The checked transport trial operation is not replayable from bytes alone,
    # but the recorded answer is kept.
    assert_answer_kept(loaded)
    assert not loaded.acceptance.replayed
    assert (
        "dependencies.checked_transport_trial_operation"
        in loaded.replay().acceptance.not_replayable
    )
    assert loaded.answer == result.answer
    assert result.as_point() == pytest.approx(result.estimate.ate)


def test_a_poor_selection_overlap_design_reports_its_weights_diagnostic_and_round_trips():
    """Supplying near-zero selection probabilities for a quarter of the trial rows makes their
    selection-odds weights ``(1 - s) / s = 49`` extreme. The reported selection overlap equals
    the min/max probability, Kish effective sample size and extreme-weight count computed here
    from the supplied column, and the same diagnostic round-trips through the canonical
    transport-estimate artifact."""
    from antecedent import artifacts

    data = _transport_data(400, 1)
    trial = data["trial"] != 0.0
    selection = data["s"].copy()
    selection[np.flatnonzero(trial)[::4]] = 0.02
    data["s"] = selection
    result = require_success(ant.analyze(data, graph=_transport_graph(), query=_transport_query()))

    overlap = result.transport_overlap
    assert overlap is not None
    probabilities = selection[trial]
    weights = (1.0 - probabilities) / probabilities
    assert overlap.selection.probability_min == pytest.approx(0.02)
    assert overlap.selection.probability_max == pytest.approx(float(probabilities.max()))
    assert overlap.selection.effective_sample_size == pytest.approx(
        float(weights.sum() ** 2 / (weights**2).sum()), rel=1e-9
    )
    assert overlap.selection.extreme_weight_count == int((weights > 10.0).sum()) > 0
    # Treatment overlap is the design's constant 0.5 and is reported separately.
    assert overlap.treatment.extreme_weight_count == 0
    assert overlap.treatment.probability_min == overlap.treatment.probability_max == 0.5

    payload = {
        "ipw": float(result.estimate.ate),
        "aipw": None,
        "selection_overlap": {
            "probability_min": overlap.selection.probability_min,
            "probability_max": overlap.selection.probability_max,
            "effective_sample_size": overlap.selection.effective_sample_size,
            "extreme_weight_count": overlap.selection.extreme_weight_count,
        },
        "treatment_overlap": {
            "probability_min": overlap.treatment.probability_min,
            "probability_max": overlap.treatment.probability_max,
            "effective_sample_size": overlap.treatment.effective_sample_size,
            "extreme_weight_count": overlap.treatment.extreme_weight_count,
        },
    }
    decoded = artifacts.loads(
        artifacts.dumps(
            "transport_estimate", payload, variable_names=TRANSPORT_NAMES, artifact_id="overlap"
        )
    )
    assert decoded.to_dict()["payload"] == payload
