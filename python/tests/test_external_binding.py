"""External scientific results bound to an identified causal contract."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import textwrap
from pathlib import Path

import antecedent as ac
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import external
from antecedent.errors import (
    CausalSerializationError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.extensibility import ProviderTrust

GRID = [0.0, 1.0, 2.0]
EDGES = [("x", "a"), ("x", "y"), ("a", "y")]
NAMES = ["x", "a", "y"]


def _spec(**kwargs):
    ident = ac.identify(graph=EDGES, names=NAMES, query=ac.ResponseCurve("a", "y", grid=GRID))
    return external.response(ident, outcome_units="mmHg", population="target", **kwargs)


def _provider(**kwargs):
    fields = {
        "provider_id": "lab",
        "object_id": "curve",
        "version": "v3",
        "snapshot": "snap-9",
        "request": "req-1",
        "meaning": "interventional_predictive",
        "capabilities": ("mean",),
    }
    return external.ProviderObject(**{**fields, **kwargs})


def _response(**kwargs):
    # Closed form: E[Y | do(a)] = 1 + 2a.
    fields = {
        "provider": _provider(),
        "values": [1.0, 3.0, 5.0],
        "evidence": ("factor:z",),
        "assumptions": ("ignorability",),
        "attested_by": "lab",
    }
    return external.Response(**{**fields, **kwargs})


def _spec_with_premises():
    return _spec(require_evidence=("factor:z",), require_assumptions=("ignorability",))


def test_coordinates_come_from_the_identified_query_and_units_are_never_inferred():
    spec = _spec()
    assert [q.regime_id for q in spec.quantities] == ["do(a=0)", "do(a=1)", "do(a=2)"]
    assert {q.units for q in spec.quantities} == {"mmHg"}
    assert spec.identification == "nonparametrically_identified"
    ident = ac.identify(graph=EDGES, names=NAMES, query=ac.ResponseCurve("a", "y", grid=GRID))
    with pytest.raises(CausalValueError, match="outcome_units"):
        external.response(ident)


def test_bound_claim_is_inspectable_exportable_and_never_native():
    claim = _spec_with_premises().bind(_response())
    assert np.allclose(claim.values, [1.0, 3.0, 5.0])
    assert claim.native is False
    assert claim.trust is ProviderTrust.EXTERNALLY_ATTESTED
    assert claim.trust is not ProviderTrust.NATIVE_SUPPORTED
    # Provider declared no support, so it is missing evidence, not supported.
    assert claim.support == ("missing_evidence",) * 3
    assert claim.support_status == "missing_evidence"
    assert claim.uncertainty_method is None
    assert claim.provenance_label == "external:lab/curve@v3#snap-9"
    assert "not estimated natively" in claim.claim()
    assert {"causal_contract", "evidence", "external_provider"} <= claim.stages_behind()
    inspection = claim.inspect()
    assert inspection.native is False
    assert [link.id for link in inspection.lineage][-1] == "claim"
    # Every link carries a Merkle digest, and each link records its parents' digests.
    by_id = {link.id: link for link in inspection.lineage}
    assert all(len(link.digest) == 64 for link in inspection.lineage)
    for link in inspection.lineage:
        assert link.parent_digests == tuple(by_id[parent].digest for parent in link.parents)
    assert "trust: externally_attested" in str(inspection)


def test_identity_fields_are_detached_from_original_claim_metadata():
    claim = _spec_with_premises().bind(_response())
    identity = claim.identity
    quantities = claim.quantities
    lineage = claim.lineage
    fields = claim.identity_fields
    fields["quantities"][0]["units"] = "substituted-units"
    fields["lineage"].clear()
    fields["point_status"][0] = "supported"
    assert claim.identity == identity
    assert claim.quantities == quantities
    assert claim.lineage == lineage
    assert claim.support == ("missing_evidence",) * 3
    restored = _spec_with_premises().load(bytes(claim.export()), expected_identity=identity)
    assert restored.identity == identity
    assert restored.quantities == quantities


@pytest.mark.parametrize(
    "invalid, error, match",
    [
        (True, CausalTypeError, None),
        (np.bool_(False), CausalTypeError, None),
        (1 + 2j, CausalTypeError, None),
        (np.complex128(1 + 2j), CausalTypeError, None),
        (10**1000, CausalValueError, "too large"),
    ],
    ids=["bool", "numpy_bool", "complex", "numpy_complex", "overflowing_int"],
)
def test_foreign_numeric_inputs_are_refused_in_responses_and_probes(invalid, error, match):
    # Booleans and complex values never become reals; an integer too large for a float is a
    # value error. Both the response values and a verification probe refuse them.
    with pytest.raises(error, match=match):
        _response(values=[invalid, 3.0, 5.0])
    with pytest.raises(error, match=match):
        external.VerificationProbe("known_truth", invalid, 1.0, 0.0)


def test_foreign_real_numbers_are_normalized_without_changing_verified_semantics():
    probe = external.VerificationProbe("known_truth", np.float32(1.0), np.int64(1), 0)
    assert type(probe.observed) is type(probe.expected) is type(probe.tolerance) is float
    probes = (
        *(
            external.VerificationProbe(kind, 1.0, 1.0, 0.0)
            for kind in ("shape", "support", "moments")
        ),
        probe,
    )
    response = _response(
        values=np.array([1.0, 3.0, 5.0]),
        attested_by=None,
        probes=probes,
        support=["supported"] * 3,
        quantities=list(_spec().quantities),
    )
    assert isinstance(response.support, tuple)
    assert isinstance(response.quantities, tuple)
    claim = _spec().bind(response)
    assert claim.trust is ProviderTrust.VERIFIED_EXTENSION
    assert np.allclose(claim.values, [1.0, 3.0, 5.0])


@pytest.mark.parametrize(
    "field, value",
    [
        ("probes", None),
        ("support", "supported"),
        ("quantities", ["y"]),
        ("graph_id", 7),
        ("uncertainty_method", 7),
    ],
)
def test_malformed_optional_response_inputs_raise_causal_type_errors(field, value):
    with pytest.raises(CausalTypeError):
        _response(**{field: value})


def test_verified_trust_is_recomputed_from_independent_probes():
    probes = tuple(
        external.VerificationProbe(kind, 1.0, 1.0, 0.0)
        for kind in ("shape", "support", "moments", "known_truth")
    )
    provider = _provider(capabilities=("mean",))
    claim = _spec().bind(_response(provider=provider, attested_by=None, probes=probes))
    assert claim.trust is ProviderTrust.VERIFIED_EXTENSION
    assert claim.trust is not ProviderTrust.NATIVE_SUPPORTED

    with pytest.raises(CausalUnsupportedError) as missing:
        _spec().bind(_response(attested_by=None, probes=probes[:2]))
    assert missing.value.reason_code == "external_verification_failed"
    assert missing.value.detail == reason_details.external_object_verification.MISSING_PROBE
    assert missing.value.offending == "known_truth"

    failing = (*probes[:3], external.VerificationProbe("known_truth", 1.5, 1.0, 1e-9))
    with pytest.raises(CausalUnsupportedError) as failed:
        _spec().bind(_response(attested_by=None, probes=failing))
    assert failed.value.detail == reason_details.external_object_verification.FAILED_PROBE


def test_each_mismatch_refuses_with_a_registered_code_and_structured_fields():
    spec = _spec_with_premises()
    wrong_units = tuple(
        dataclasses.replace(q, units="kPa") if i == 1 else q for i, q in enumerate(spec.quantities)
    )
    with pytest.raises(CausalUnsupportedError) as units:
        spec.bind(_response(quantities=wrong_units))
    assert units.value.reason_code == "quantity_semantics_mismatch"
    assert units.value.detail == reason_details.external_response_binding.COORDINATE_UNITS
    assert (units.value.offending, units.value.expected, units.value.supplied) == (
        "coordinate[1]",
        "mmHg",
        "kPa",
    )
    assert units.value.stage == "bind"

    with pytest.raises(CausalUnsupportedError) as graph:
        spec.bind(_response(graph_id="graph:other"))
    assert graph.value.reason_code == "external_binding_mismatch"
    assert graph.value.detail == reason_details.external_response_binding.GRAPH

    with pytest.raises(CausalUnsupportedError) as evidence:
        spec.bind(_response(evidence=()))
    assert evidence.value.offending == "factor:z"
    assert evidence.value.remedy

    with pytest.raises(CausalUnsupportedError) as short:
        spec.bind(_response(values=[1.0, 3.0]))
    assert short.value.detail == reason_details.external_response_binding.DIMENSION

    with pytest.raises(CausalUnsupportedError) as unattested:
        spec.bind(_response(attested_by=None))
    assert unattested.value.reason_code == "invalid_argument"

    unidentified = dataclasses.replace(spec, identification="not_identified")
    with pytest.raises(CausalUnsupportedError) as notid:
        unidentified.bind(_response())
    assert notid.value.reason_code == "effect_not_identified"

    with pytest.raises(CausalUnsupportedError) as meaning:
        spec.bind(_response(provider=_provider(meaning="posterior_predictive")))
    assert meaning.value.reason_code == "distribution_meaning_mismatch"
    assert meaning.value.expected == "InterventionalPredictive"
    assert meaning.value.supplied == "PosteriorPredictive"


def test_observational_law_is_refused_without_a_checked_equivalence():
    # One requested coordinate: do(a=1). The provider offers the observational law.
    full = _spec_with_premises()
    spec = dataclasses.replace(full, quantities=(full.quantities[1],))
    observational = (dataclasses.replace(spec.quantities[0], regime_id=external.OBSERVATIONAL),)
    offered = {
        "provider": _provider(),
        "quantities": observational,
        "values": [3.0],
    }
    with pytest.raises(CausalUnsupportedError) as refused:
        spec.bind(_response(**offered))
    assert (
        refused.value.detail == reason_details.external_response_binding.UNCHECKED_OBSERVATIONAL_LAW
    )
    assert refused.value.remedy

    other_graph = external.Equivalence("graph:other", "do(a=1)", "backdoor:x")
    with pytest.raises(CausalUnsupportedError):
        dataclasses.replace(spec, equivalences=(other_graph,)).bind(_response(**offered))

    checked = dataclasses.replace(
        spec, equivalences=(external.Equivalence(spec.graph_id, "do(a=1)", "backdoor:x"),)
    )
    claim = checked.bind(_response(**offered))
    assert "transformation" in claim.stages_behind()
    assert "equivalence:backdoor:x" in [link.id for link in claim.lineage]


def test_observational_conditional_law_over_a_dose_grid_binds_under_its_equivalence():
    base = _spec_with_premises()
    offered = base.observational_quantities()
    assert [q.conditioning[0].value_id for q in offered] == ["0", "1", "2"]
    assert {q.regime_id for q in offered} == {external.OBSERVATIONAL}

    with pytest.raises(CausalUnsupportedError) as unsupported:
        base.bind(_response(quantities=offered))
    # Without any equivalence the first observed difference is the conditioning.
    assert (
        unsupported.value.detail == reason_details.external_response_binding.COORDINATE_CONDITIONING
    )
    assert (unsupported.value.expected, unsupported.value.supplied) == ("", "a=0")
    assert unsupported.value.offending == "coordinate[0]"
    assert "checked equivalence" in unsupported.value.remedy

    spec = dataclasses.replace(base, equivalences=(base.observational_equivalence("backdoor:x"),))
    claim = spec.bind(_response(quantities=offered))
    assert np.allclose(claim.values, [1.0, 3.0, 5.0])
    # The bound claim answers the interventional request, not the conditional one.
    assert [q.regime_id for q in claim.quantities] == ["do(a=0)", "do(a=1)", "do(a=2)"]
    assert all(not q.conditioning for q in claim.quantities)
    assert "equivalence:backdoor:x" in [link.id for link in claim.lineage]
    assert "transformation" in claim.stages_behind()

    # A dose mapped to the wrong intervention is not supported.
    crossed = external.Equivalence.conditioned(
        spec.graph_id, "a", {"0": "do(a=0)", "1": "do(a=2)", "2": "do(a=1)"}, "backdoor:x"
    )
    with pytest.raises(CausalUnsupportedError) as wrong:
        dataclasses.replace(spec, equivalences=(crossed,)).bind(_response(quantities=offered))
    assert (
        wrong.value.detail == reason_details.external_response_binding.UNCHECKED_OBSERVATIONAL_LAW
    )
    assert wrong.value.offending == "coordinate[1]"

    # Nothing else about the coordinate is rescued by the support.
    wrong_population = (
        offered[0],
        dataclasses.replace(offered[1], population_id="source"),
        offered[2],
    )
    with pytest.raises(CausalUnsupportedError) as population:
        spec.bind(_response(quantities=wrong_population))
    assert population.value.reason_code == "quantity_semantics_mismatch"
    assert population.value.detail == reason_details.external_response_binding.COORDINATE_POPULATION


def test_equivalence_names_exactly_one_scope():
    with pytest.raises(CausalValueError, match="exactly one scope"):
        external.Equivalence("g", None, "check")
    with pytest.raises(CausalValueError, match="exactly one scope"):
        external.Equivalence("g", "do(a=1)", "check", "a", {"1": "do(a=1)"})
    with pytest.raises(CausalValueError, match="go together"):
        external.Equivalence("g", "do(a=1)", "check", None, {"1": "do(a=1)"})
    custom = external.response(
        ac.identify(graph=EDGES, names=NAMES, query=ac.ResponseCurve("a", "y", grid=GRID)),
        quantities=_spec().quantities,
    )
    with pytest.raises(CausalValueError, match="dose grid"):
        custom.observational_equivalence("check")


def test_unknown_capability_names_are_refused_not_ignored():
    with pytest.raises(CausalUnsupportedError) as unknown:
        _spec().bind(_response(provider=_provider(capabilities=("mean", "teleport"))))
    assert unknown.value.reason_code == "invalid_argument"
    assert unknown.value.detail == reason_details.external_response_binding.MALFORMED_CAPABILITY


def test_fresh_process_consumer_loads_only_under_its_own_identity(tmp_path: Path):
    spec = _spec_with_premises()
    claim = spec.bind(_response())
    data = bytes(claim.export())
    assert spec.load(data, expected_identity=claim.identity).values.tolist() == [1.0, 3.0, 5.0]
    changed = {**claim.identity_fields, "snapshot_id": "other-snapshot"}
    with pytest.raises(Exception, match="differs"):
        spec.load(data, expected_identity=changed)

    script = textwrap.dedent(
        """
        import json, sys
        import numpy as np
        import antecedent as ac
        from antecedent import external

        ident = ac.identify(
            graph=[("x", "a"), ("x", "y"), ("a", "y")],
            names=["x", "a", "y"],
            query=ac.ResponseCurve("a", "y", grid=[0.0, 1.0, 2.0]),
        )
        spec = external.response(ident, outcome_units="mmHg", population="target")
        expected = json.loads(sys.argv[2])
        claim = spec.load(open(sys.argv[1], "rb").read(), expected_identity=expected)
        v = claim.values
        assert abs((v[2] - v[0]) / 2.0 - 2.0) < 1e-12 and abs(v[0] - 1.0) < 1e-12
        assert claim.native is False
        assert claim.provenance_label == "external:lab/curve@v3#snap-9"
        """
    )

    handle = tmp_path / "claim.bin"
    handle.write_bytes(data)
    done = subprocess.run(
        [sys.executable, "-c", script, str(handle), claim.identity],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def _column_spec(**kwargs):
    """A contract with one row-level quantity: the effect of ``a`` per unit."""
    ident = ac.identify(graph=EDGES, names=NAMES, query=ac.ResponseCurve("a", "y", grid=GRID))
    quantity = dataclasses.replace(
        external.response(ident, outcome_units="mmHg").quantities[1], functional_id="cate"
    )
    return external.response(
        ident, outcome_units="mmHg", quantities=[quantity], contract_id="contract:cate", **kwargs
    )


def _column(**kwargs):
    fields = {
        "provider": _provider(object_id="cate"),
        "values": np.linspace(0.0, 1.0, 12_000),
        "assumptions": ("ignorability",),
        "attested_by": "lab",
    }
    return external.ColumnResponse(**{**fields, **kwargs})


def test_a_column_binds_one_quantity_and_is_covered_by_its_digest_not_carried():
    spec = _column_spec(require_assumptions=("ignorability",))
    column = _column(support=["supported"] * 11_000 + ["weak_overlap"] * 1_000)
    claim = spec.bind(column)
    assert isinstance(claim, external.BoundExternalColumn)
    assert claim.rows == 12_000 and claim.dtype == "float64" and not claim.native
    assert claim.trust is ProviderTrust.EXTERNALLY_ATTESTED
    assert claim.support == ("weak_overlap",) and claim.support_status == "weak_overlap"
    assert claim.support_counts == {"supported": 11_000, "weak_overlap": 1_000}
    assert len(claim.quantities) == 1
    assert claim.provenance_label == "external:lab/cate@v3#snap-9"
    assert {"causal_contract", "external_provider", "claim"} <= claim.stages_behind()
    assert claim.covers(column.values) and not claim.covers(column.values[::-1])
    assert not claim.covers([1.0, 2.0]) and not claim.covers("not numbers")
    with pytest.raises(CausalUnsupportedError, match="rows"):
        _ = claim.values
    summary = claim.to_dict()
    assert summary["rows"] == 12_000 and "values" not in summary
    exported = bytes(claim.export())
    assert len(exported) < 16 * 1024
    restored = spec.load(exported, expected_identity=claim.identity)
    assert restored.identity == claim.identity and restored.covers(column.values)
    # A column artifact is not a response grid, and a changed digest is another claim.
    tampered = claim.identity_fields
    tampered["claim"]["values_blake3"] = "0" * 64
    with pytest.raises(CausalSerializationError, match="identity"):
        spec.load(exported, expected_identity=tampered)


def test_a_column_is_checked_like_a_response_and_never_supported_by_default():
    spec = _column_spec(require_assumptions=("ignorability",))
    unassessed = spec.bind(_column())
    assert unassessed.support_counts == {"missing_evidence": 12_000}
    assert unassessed.support_status == "missing_evidence"
    # The same refusals as a grid: a missing declared assumption, a wrong coordinate.
    with pytest.raises(CausalUnsupportedError) as missing:
        spec.bind(_column(assumptions=()))
    assert missing.value.reason_code == "external_binding_mismatch"
    other_units = dataclasses.replace(spec.quantities[0], units="kPa")
    with pytest.raises(CausalUnsupportedError) as units:
        spec.bind(_column(quantities=(other_units,)))
    assert units.value.reason_code == "quantity_semantics_mismatch"
    wrong_length = _column(support=["supported"] * 5)
    with pytest.raises(CausalUnsupportedError) as support:
        spec.bind(wrong_length)
    assert support.value.reason_code == "invalid_argument"
    assert support.value.detail == reason_details.external_response_binding.COLUMN_SUPPORT_LENGTH
    with pytest.raises(CausalValueError, match="finite"):
        _column(values=[1.0, float("nan")])
    with pytest.raises(CausalValueError, match="one-dimensional"):
        _column(values=np.ones((3, 2)))
    # A column answers one coordinate; a three-point grid contract refuses it.
    with pytest.raises(CausalUnsupportedError) as grid:
        _spec().bind(_column())
    assert grid.value.detail == reason_details.external_response_binding.COLUMN_QUANTITY
    assert grid.value.reason_code == "external_binding_mismatch"
    assert (grid.value.expected, grid.value.supplied) == ("1", "3")
