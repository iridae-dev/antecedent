"""Scientific interface contracts through the Python facade.

Every expectation is enumerated from the declarations: which dimensions of two quantities differ,
which operations a producer lacks, which path closes a cycle. Identities are cross-checked by the
clean-room consumer ``spec/consumer/validate.py``, which shares no code with the library.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest
from antecedent import _native
from antecedent import _reason_details as reason_details
from antecedent import interface_contract as ic
from antecedent.errors import CausalTypeError, CausalValueError
from antecedent.interface_contract import InterfaceContractRefusal
from antecedent.joint_distribution import ScientificQuantity

from _refusal import assert_registered_refusal

VALIDATOR = pathlib.Path(__file__).resolve().parents[2] / "spec" / "consumer" / "validate.py"
MODEL = "ab" * 32
SOURCE_A = "01" * 32
SOURCE_B = "02" * 32


def quantity(population="adults", units="mg/dL", regime="do(statin=1)"):
    return ScientificQuantity.outcome(
        "ldl_change", units=units, population=population, regime=regime
    )


def producer(population="adults", operations=("mean",), **kwargs):
    port = ic.ProducedPort(
        "effect",
        quantity(population),
        "estimand:ate",
        ic.SupportDomain.real(),
        operations=operations,
        **kwargs,
    )
    return ic.InterfaceContract("estimator", produces=[port])


def consumer(population="adults", operations=("mean",), **kwargs):
    port = ic.ConsumedPort(
        "effect",
        quantity(population),
        "estimand:ate",
        ic.SupportDomain.real(),
        operations=operations,
        **kwargs,
    )
    return ic.InterfaceContract("decision", consumes=[port])


def refusal_of(call):
    with pytest.raises(InterfaceContractRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


# --------------------------------------------------------------------------- connections


def test_a_compatible_pair_connects_and_keeps_the_producers_label():
    produced = producer(
        operations=("mean", "interval", "posterior"),
        uncertainty="causal_functional_posterior",
        calibration=ic.Calibration.measured("cal-0001"),
        measurement_models=(MODEL,),
        evidence=(SOURCE_A, SOURCE_B),
    )
    wanted = consumer(
        operations=("mean", "posterior"),
        uncertainty="causal_functional_posterior",
        calibration="measured",
        measurement_models=(MODEL,),
        dependence="declared_evidence",
    )
    connection = ic.check_connection(produced, "effect", wanted, "effect")
    assert connection.operations == ("mean", "posterior")
    assert connection.calibration == ic.Calibration.measured("cal-0001")
    assert connection.uncertainty_paradigm == "posterior"
    assert connection.evidence == (SOURCE_A, SOURCE_B)
    assert connection == ic.check_connection(produced, "effect", wanted, "effect")


def test_a_pair_that_matches_syntactically_fails_scientifically():
    # Same variable name, units and shape: another population, and a mean offered for a law.
    error = refusal_of(
        lambda: ic.check_connection(
            producer(population="trial_cohort"),
            "effect",
            consumer(operations=("law",), uncertainty="interventional_predictive"),
            "effect",
        )
    )
    assert [r.detail for r in error.refusals] == [
        reason_details.interface_contract.POPULATION_MISMATCH,
        reason_details.interface_contract.OPERATION_UNAVAILABLE,
        reason_details.interface_contract.UNCERTAINTY_MEANING_MISSING,
    ]
    assert error.reason_code == "interface_contract_quantity_mismatch"
    population = error.refusals[0]
    assert (population.expected, population.supplied) == ("adults", "trial_cohort")
    assert all(r.remedy for r in error.refusals)


def test_a_mean_does_not_supply_a_law_and_a_sampling_interval_is_not_a_posterior():
    error = refusal_of(
        lambda: ic.check_connection(
            producer(operations=("mean",)),
            "effect",
            consumer(operations=("law",), uncertainty="interventional_predictive"),
            "effect",
        )
    )
    assert reason_details.interface_contract.OPERATION_UNAVAILABLE in [
        r.detail for r in error.refusals
    ]
    error = refusal_of(
        lambda: ic.check_connection(
            producer(operations=("interval",), uncertainty="estimator_sampling"),
            "effect",
            consumer(operations=("posterior",), uncertainty="causal_functional_posterior"),
            "effect",
        )
    )
    details = [r.detail for r in error.refusals]
    assert reason_details.interface_contract.UNCERTAINTY_PARADIGM_MISMATCH in details


def test_measured_calibration_is_carried_never_raised():
    wanted = consumer(
        operations=("interval",), uncertainty="estimator_sampling", calibration="measured"
    )
    for label in (ic.Calibration.none(), ic.Calibration.not_measured()):
        connection = ic.check_connection(
            producer(operations=("interval",), uncertainty="estimator_sampling", calibration=label),
            "effect",
            wanted,
            "effect",
        )
        assert connection.calibration == label


def test_a_malformed_declaration_is_refused_alone():
    error = refusal_of(
        lambda: ic.check_connection(
            producer(operations=("interval",)), "effect", consumer(), "effect"
        )
    )
    assert error.detail == reason_details.interface_contract.UNCERTAINTY_MEANING_REQUIRED
    assert error.reason_code == "interface_contract_invalid"
    with pytest.raises(CausalValueError):
        ic.SupportDomain.interval(float("nan"), 1.0)


# --------------------------------------------------------------------------- composition


def stage(name):
    return ic.InterfaceContract(
        name,
        produces=[
            ic.ProducedPort(
                "out", quantity(), "estimand:ate", ic.SupportDomain.real(), operations=("mean",)
            )
        ],
        consumes=[
            ic.ConsumedPort(
                "in", quantity(), "estimand:ate", ic.SupportDomain.real(), operations=("mean",)
            )
        ],
    )


def test_a_feed_forward_composition_is_ordered_and_a_cycle_is_refused_with_its_path():
    parts = [stage("c"), stage("a"), stage("b")]
    composed = ic.check_composition(parts, [("a", "out", "b", "in"), ("b", "out", "c", "in")])
    assert composed.order == ("a", "b", "c")
    shuffled = ic.check_composition(
        [parts[2], parts[0], parts[1]], [("b", "out", "c", "in"), ("a", "out", "b", "in")]
    )
    assert shuffled.identity == composed.identity
    error = refusal_of(
        lambda: ic.check_composition(
            parts, [("a", "out", "b", "in"), ("b", "out", "c", "in"), ("c", "out", "a", "in")]
        )
    )
    assert error.reason_code == "interface_contract_cyclic_composition"
    assert error.detail == reason_details.interface_contract.CYCLIC_COMPOSITION
    assert error.offending == "a -> b -> c -> a"
    assert error.remedy


def test_inputs_required_disjoint_cannot_share_evidence():
    def source(name, evidence):
        return ic.InterfaceContract(
            name,
            produces=[
                ic.ProducedPort(
                    "out",
                    quantity(),
                    "estimand:ate",
                    ic.SupportDomain.real(),
                    operations=("mean",),
                    evidence=evidence,
                )
            ],
        )

    pool = ic.InterfaceContract(
        "pool",
        consumes=[
            ic.ConsumedPort(
                side,
                quantity(),
                "estimand:ate",
                ic.SupportDomain.real(),
                operations=("mean",),
                dependence="disjoint_evidence",
            )
            for side in ("left", "right")
        ],
    )
    wires = [("s1", "out", "pool", "left"), ("s2", "out", "pool", "right")]
    # Without a ledger the overlap of two declared sources is not computable, so the
    # requirement is refused whatever the source identities say (disjoint or shared).
    for second in (SOURCE_B, SOURCE_A):
        error = refusal_of(
            lambda second=second: ic.check_composition(
                [source("s1", (SOURCE_A,)), source("s2", (second,)), pool], wires
            )
        )
        assert error.reason_code == "interface_contract_assumption_mismatch"
        assert error.detail == reason_details.interface_contract.DEPENDENCE_UNKNOWN
        assert error.remedy


def test_a_ledger_decides_disjoint_evidence_at_row_level():
    from antecedent import evidence_ledger as el

    ledger = el.EvidenceLedger()

    def observed(label, start, stop):
        return ledger.add_source(
            el.SourceDeclaration(
                label, "observation_set", observations=el.rows("cohort", range(start, stop))
            )
        )

    first = observed("first", 0, 50)
    disjoint = observed("disjoint", 50, 100)
    overlapping = observed("overlapping", 25, 75)
    undeclared = ledger.add_source(el.SourceDeclaration("vendor", "external_claim"))

    def source(name, evidence):
        return ic.InterfaceContract(
            name,
            produces=[
                ic.ProducedPort(
                    "out",
                    quantity(),
                    "estimand:ate",
                    ic.SupportDomain.real(),
                    operations=("mean",),
                    evidence=(evidence,),
                )
            ],
        )

    pool = ic.InterfaceContract(
        "pool",
        consumes=[
            ic.ConsumedPort(
                side,
                quantity(),
                "estimand:ate",
                ic.SupportDomain.real(),
                operations=("mean",),
                dependence="disjoint_evidence",
            )
            for side in ("left", "right")
        ],
    )
    wires = [("s1", "out", "pool", "left"), ("s2", "out", "pool", "right")]

    def check(second):
        return ic.check_composition_with_ledger(
            [source("s1", first), source("s2", second), pool], wires, ledger
        )

    # Rows 0..50 and 50..100 share nothing: accepted, and the order puts producers first.
    composed = check(disjoint)
    assert composed.order.index("pool") > composed.order.index("s1")
    assert {c.consumed_port for c in composed.connections} == {"left", "right"}
    # Rows 0..50 and 25..75 share 25 observations.
    error = refusal_of(lambda: check(overlapping))
    assert error.detail == reason_details.interface_contract.SHARED_EVIDENCE
    # A source whose observations are not computable is unknown, never disjoint.
    unknown = refusal_of(lambda: check(undeclared))
    assert unknown.detail == reason_details.interface_contract.DEPENDENCE_UNKNOWN
    assert_registered_refusal(unknown)
    with pytest.raises(CausalTypeError):
        ic.check_composition_with_ledger([pool], [], object())


# --------------------------------------------------------------------------- artifact


def rich_contract():
    return ic.InterfaceContract(
        "estimator",
        produces=[
            ic.ProducedPort(
                "effect",
                quantity(),
                "estimand:ate",
                ic.SupportDomain.interval(-0.0, 1.0),
                operations=("mean", "draws", "interval", "posterior"),
                uncertainty="causal_functional_posterior",
                calibration=ic.Calibration.measured("cal-0001"),
                measurement_models=(MODEL,),
                evidence=(SOURCE_A,),
                provenance=("causal_contract", "claim"),
            ),
            ic.ProducedPort(
                "selection",
                quantity(),
                "estimand:enrolment",
                ic.SupportDomain.categorical(["no", "yes"]),
                operations=("point",),
                calibration=ic.Calibration.point_only(),
            ),
        ],
        consumes=[
            ic.ConsumedPort(
                "data",
                quantity(),
                "estimand:observed",
                ic.SupportDomain.non_negative(),
                operations=("mean",),
                dependence="declared_evidence",
            )
        ],
    )


def _as_container(family: bytes, identity: str) -> bytes:
    """``family`` inside the study container an export of that family writes."""
    container, _ = _native.wrap_family_artifact(
        "interface_contract_v1", json.dumps(identity), family
    )
    return bytes(container)


def test_identified_set_bridge_fixture_preserves_its_contract_and_rejects_posterior_meaning():
    fixtures = VALIDATOR.parents[1] / "conformance"
    stem = "interface_contract__identified_set_bridge"
    meta = json.loads((fixtures / f"{stem}.meta.json").read_bytes())
    # The conformance fixtures are the family's own encoding, as the clean-room consumer reads
    # them; a Python consumer takes the study container an export writes around it.
    data = _as_container((fixtures / f"{stem}.artifact").read_bytes(), meta["identity"])
    checked = ic.consume_interface_contract_artifact(data, meta["identity"])
    assert checked.identity == meta["identity"]
    assert ic.contract_identity(checked.contract) == meta["contract_identity"]
    for ports in (checked.contract.consumes, checked.contract.produces):
        assert [port.operations for port in ports] == [("identified_set",)]
    exported = checked.contract.export("interface-contract-fixture")
    assert exported.family_identity == checked.identity
    replayed = ic.consume_interface_contract_artifact(exported.data, checked.identity)
    assert replayed.contract == checked.contract

    invalid_path = fixtures / "interface_contract__identified_set_with_posterior_meaning.artifact"
    malformed = _as_container(invalid_path.read_bytes(), checked.identity)
    refusal = refusal_of(
        lambda: ic.consume_interface_contract_artifact(malformed, checked.identity)
    )
    assert refusal.detail == reason_details.interface_contract.UNCERTAINTY_MEANING_UNUSED


def test_an_exported_contract_round_trips_and_is_inspectable():
    contract = rich_contract()
    exported = contract.export("estimator-contract")
    assert exported.metadata["contract_identity"] == ic.contract_identity(contract)
    consumed = ic.consume_interface_contract_artifact(exported.data, exported.family_identity)
    assert consumed.identity == exported.family_identity
    assert [p.name for p in consumed.contract.produces] == ["effect", "selection"]
    assert consumed.contract.produces[0].support == ic.SupportDomain.interval(-0.0, 1.0)
    assert contract.export("estimator-contract").data == exported.data
    meta = ic.inspect_interface_contract_artifact(exported.data)
    assert meta["feature"] == "interface_contract_v1"
    assert meta["identity"] == exported.family_identity
    assert meta["contract"]["produces"][0]["name"] == "effect"
    error = refusal_of(lambda: ic.consume_interface_contract_artifact(exported.data, "0" * 64))
    assert error.detail == reason_details.interface_contract.IDENTITY_MISMATCH


def test_bytes_that_are_not_a_contract_artifact_are_refused_by_inspection_and_consumption():
    for not_an_artifact in (b"not an artifact", b""):
        with pytest.raises(InterfaceContractRefusal):
            ic.inspect_interface_contract_artifact(not_an_artifact)
        with pytest.raises(InterfaceContractRefusal):
            ic.consume_interface_contract_artifact(not_an_artifact)
    with pytest.raises(CausalTypeError):
        ic.inspect_interface_contract_artifact("not bytes")  # type: ignore[arg-type]


@pytest.mark.parametrize("identified_set", [False, True], ids=["rich_contract", "identified_set"])
def test_the_clean_room_consumer_accepts_an_exported_artifact_and_rejects_mutations(
    tmp_path, identified_set
):
    declaration = producer(operations=("identified_set",)) if identified_set else rich_contract()
    exported = declaration.export("estimator-contract")
    path = tmp_path / "contract.artifact"
    # The clean-room consumer reads the family's own encoding, which the container wraps.
    path.write_bytes(exported.family_data)

    def run(file, *extra):
        return subprocess.run(
            [
                sys.executable,
                "-I",
                str(VALIDATOR),
                "--kind",
                "interface_contract_v1",
                str(file),
                *extra,
            ],
            capture_output=True,
            text=True,
        )

    accepted = run(path, "--retained-identity", exported.family_identity)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
    assert exported.family_identity in accepted.stdout
    assert run(path, "--retained-identity", "0" * 64).returncode != 0
    # A flipped payload byte is a checksum failure; a flipped byte of the identity text, once
    # the container is rewritten consistently, is an identity failure.
    mutated = bytearray(exported.family_data)
    mutated[-1] ^= 0x01
    bad = tmp_path / "corrupt.artifact"
    bad.write_bytes(bytes(mutated))
    rejected = run(bad)
    assert rejected.returncode != 0
    assert "REJECT checksum" in rejected.stdout


def test_a_fresh_process_consumes_the_artifact_against_a_retained_identity(tmp_path):
    exported = rich_contract().export("estimator-contract")
    path = tmp_path / "contract.artifact"
    path.write_bytes(exported.data)
    script = (
        "import sys, json, pathlib\n"
        "from antecedent import interface_contract as ic\n"
        "c = ic.consume_interface_contract_artifact(pathlib.Path(sys.argv[1]).read_bytes(),"
        " sys.argv[2])\n"
        "print(json.dumps({'identity': c.identity, 'ports': [p.name for p in c.contract.produces]}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(path), exported.family_identity],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=True,
    )
    wire = json.loads(done.stdout)
    assert wire == {"identity": exported.family_identity, "ports": ["effect", "selection"]}
    refused = subprocess.run(
        [sys.executable, "-c", script, str(path), "0" * 64],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert refused.returncode != 0
    assert reason_details.interface_contract.IDENTITY_MISMATCH in refused.stderr


def test_non_string_connection_element_refused():
    from antecedent import _native

    with pytest.raises(ValueError, match="a connection is"):
        _native.interface_contract_check_composition("[]", json.dumps([["A", "out", 5, "B", "in"]]))
    with pytest.raises(ValueError, match="a connection is"):
        _native.interface_contract_check_composition("[]", json.dumps([["A", "out", 5, "in"]]))
