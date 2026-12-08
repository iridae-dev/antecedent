"""An independent finite oracle for shared measurement and behavior observations."""

import itertools
import math
import subprocess
import sys
from copy import deepcopy

import pytest
from antecedent import CancellationToken, Execution, ResourceLimits, decision
from antecedent import _reason_details as reason_details
from antecedent import evidence_ledger as el
from antecedent import scientific_bridge as bridge
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalCancelledError, CausalError, CausalResourceError
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

from test_heldout_preference_bridge import EXAMPLE

CELLS = tuple(itertools.product((0, 1), repeat=3))


def _joint_table(prevalence, sensitivity, specificity, behavior):
    """Return the complete law in reference, recorded, behavior order."""
    return [
        (prevalence if reference else 1 - prevalence)
        * (
            (sensitivity if recorded else 1 - sensitivity)
            if reference
            else (1 - specificity if recorded else specificity)
        )
        * (
            behavior[2 * reference + recorded]
            if realized
            else 1 - behavior[2 * reference + recorded]
        )
        for reference, recorded, realized in CELLS
    ]


def _row(population, key, values):
    return {"population": population, "namespace": "people", "key": str(key), "values": values}


def _posterior(request):
    """Enumerate all full outcomes compatible with each participant's observed fields."""
    totals = []
    for weight, hypothesis in zip(request["prior"], request["hypotheses"], strict=True):
        likelihood = []
        for row in request["rows"]:
            table = hypothesis[request["populations"].index(row["population"])]
            likelihood.append(
                sum(
                    probability
                    for cell, probability in zip(CELLS, table, strict=True)
                    if all(
                        value is None or value == state
                        for value, state in zip(row["values"], cell, strict=True)
                    )
                )
            )
        totals.append(weight * math.prod(likelihood))
    mass = sum(totals)
    return [value / mass for value in totals]


def test_joint_measurement_bridge_replays_shared_participant_dependence(tmp_path):
    training, target = "training-population", "target-population"
    rows = [
        _row(training, key, [reference, None, behavior])
        for key, (reference, behavior) in enumerate(EXAMPLE["TRAIN"])
    ]
    rows.extend(
        _row(training, 16 + key, [reference, recorded, 1 if key == 0 else None])
        for key, (reference, recorded) in enumerate(EXAMPLE["MEASUREMENT_VALIDATION"])
    )
    rows.extend(
        _row(target, 24 + key, [None, recorded, None])
        for key, recorded in enumerate(EXAMPLE["SURVEY"])
    )
    # Within each hypothesis the measurement rates transfer to the target.
    hypotheses = [
        [
            _joint_table(0.4, 0.75, 0.75, [0.2, 0.3, 0.6, 0.8]),
            _joint_table(0.6, 0.75, 0.75, [0.1, 0.3, 0.6, 0.85]),
        ],
        [
            _joint_table(0.45, 0.8, 0.7, [0.1, 0.4, 0.7, 0.7]),
            _joint_table(0.5, 0.8, 0.7, [0.35, 0.55, 0.75, 0.95]),
        ],
    ]
    names = ("preference", "survey_response", "behavior")
    quantities = tuple(
        ScientificQuantity.outcome(
            name,
            units="probability",
            population=target,
            regime="observational",
            functional="probability=1",
        )
        for name in (names[0], names[2])
    )
    request = {
        "populations": [training, target],
        "target_population": target,
        "iid_assumption": "Participants are independently sampled within each population.",
        "missingness_assumption": "The fixed collection design determines field availability.",
        "transport_assumption": "The conditional measurement rates are shared across populations.",
        "variables": [{"id": name, "role": "outcome", "levels": ["0", "1"]} for name in names],
        "rows": rows,
        "hypotheses": hypotheses,
        "prior": [0.6, 0.4],
        "projections": [
            {"variable": column, "level": 1, "quantity": quantity._wire()}
            for column, quantity in zip((0, 2), quantities, strict=True)
        ],
    }
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", quantities, decision.x(0) * 0),
            decision.Action("act", quantities, decision.x(0) * decision.x(1) - 0.325),
        ),
        target_population=target,
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    measurement, _, model, analysis, structure = EXAMPLE["measurement_transport"](
        include_inputs=True
    )
    assessment = EXAMPLE["assess_held_out"]()
    bridge_contract, _, _ = EXAMPLE["bridge_contract"](assessment.identity.digest)
    prepared = bridge.prepare_scientific_bridge(bridge_contract)
    measurement_bytes = bytes(measurement.export("joint-bridge-survey"))
    _, original_bridge = prepared.derive_measurement(
        measurement_bytes,
        retained_identity=artifact_identity(measurement_bytes),
        model_identity=measurement.estimate.model_identity,
        models=[model],
        analysis=analysis,
        structure=structure,
        transport_identity=measurement.receipt.identity,
    )
    inputs = {
        "bridge_receipt": original_bridge,
        "bridge_retained": artifact_identity(original_bridge),
        "measurement_mapping": {
            "reference_variable": 0,
            "recorded_variable": 1,
            "reference_levels": [0, 1],
            "recorded_levels": [0, 1],
        },
    }
    result, receipt = bridge.finite_joint_decision(request, terminal, **inputs)
    expected_weights = _posterior(request)
    assert result.source.identity.semantic == "parameter_posterior"
    assert result.source.weights == pytest.approx(expected_weights)
    # The incorrect product of two marginal likelihoods for the shared row
    # gives different posterior weights, so the oracle detects lost pairing.
    shared = rows[8]
    split_rows = [*rows[:8], {**shared, "values": [*shared["values"][:2], None]}, *rows[9:]]
    split_rows.append({**shared, "values": [None, None, shared["values"][2]]})
    assert expected_weights != pytest.approx(_posterior({**request, "rows": split_rows}))
    expected = math.fsum(
        weight
        * (
            sum(p for cell, p in zip(CELLS, hypothesis[1], strict=True) if cell[0])
            * sum(p for cell, p in zip(CELLS, hypothesis[1], strict=True) if cell[2])
            - 0.325
        )
        for weight, hypothesis in zip(expected_weights, hypotheses, strict=True)
    )
    assert result.actions[1].expected_utility == pytest.approx(expected)
    assert result.choice == ("act" if expected > 0 else "hold")
    replay = bridge.consume_finite_joint_decision(
        receipt, retained_identity=artifact_identity(receipt)
    )
    assert replay.source.identity == result.source.identity
    assert replay.verdict == result.verdict
    artifact = tmp_path / "joint-model-decision.cbor"
    artifact.write_bytes(receipt)
    worker = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from antecedent.scientific_bridge import consume_finite_joint_decision
result = consume_finite_joint_decision(Path(sys.argv[1]).read_bytes(), retained_identity=sys.argv[2])
print(result.choice)
""",
            str(artifact),
            artifact_identity(receipt),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert worker.stdout.strip() == result.choice

    transport_identity = measurement.receipt.identity
    held_rows = {
        "observations": [row["key"] for row in rows if row["values"][2] is not None],
        "survey": [row["key"] for row in rows if row["population"] == target],
        "calibration": [row["key"] for row in rows[8:16]],
    }
    retained = artifact_identity(receipt)
    for role in (*held_rows, "transport"):
        ledger = el.EvidenceLedger()
        sources = {
            name: ledger.add_source(
                el.SourceDeclaration(
                    name,
                    "observation_set",
                    observations=[("people", key) for key in keys],
                )
            )
            for name, keys in held_rows.items()
        }
        sources["transport"] = ledger.add_source(
            el.SourceDeclaration(
                "transport",
                "external_claim",
                lineage=el.Lineage.transform(sources["calibration"], transport_identity),
            )
        )
        wrong = ledger.add_source(
            el.SourceDeclaration(
                "wrong survey",
                "observation_set",
                observations=[("people", f"another-{key}") for key in held_rows["survey"]],
            )
        )
        head = ledger.head
        with pytest.raises(CausalError, match="survey ledger membership"):
            bridge.register_finite_joint_decision(
                ledger,
                receipt,
                retained_identity=retained,
                sources={**sources, "survey": wrong},
            )
        with pytest.raises(CausalError, match="transport ledger lineage"):
            bridge.register_finite_joint_decision(
                ledger,
                receipt,
                retained_identity=retained,
                sources={**sources, "transport": wrong},
            )
        assert ledger.head == head
        binding = bridge.register_finite_joint_decision(
            ledger,
            receipt,
            retained_identity=retained,
            sources=sources,
        )
        head = ledger.head
        assert (
            bridge.register_finite_joint_decision(
                ledger,
                receipt,
                retained_identity=retained,
                sources=sources,
            )
            == binding
        )
        restored = bridge.FiniteJointEvidenceBinding.from_dict(binding.to_dict())
        assert (
            bridge.current_finite_joint_decision(
                ledger,
                restored,
                receipt,
                retained_binding=binding.identity,
                expected_head=head,
            ).verdict
            == result.verdict
        )
        record = ledger.result(binding.result)
        assert record is not None and record.data_reuse
        assert record.mass.distinct_observations == len(rows)
        if role == "transport":
            revision = el.SourceRevision.supersede(
                sources[role],
                el.SourceDeclaration(
                    "new transport",
                    "external_claim",
                    lineage=el.Lineage.transform(sources["calibration"], "b" * 64),
                ),
            )
        else:
            revision = el.SourceRevision.withdraw(sources[role], "withdrawn")
        require_success(ledger.revise_source(revision))
        with pytest.raises(CausalError, match="trusted current revision"):
            bridge.current_finite_joint_decision(
                ledger,
                restored,
                receipt,
                retained_binding=binding.identity,
                expected_head=head,
            )
        with pytest.raises(CausalError, match="no longer current"):
            bridge.current_finite_joint_decision(
                ledger,
                restored,
                receipt,
                retained_binding=binding.identity,
                expected_head=ledger.head,
            )
        assert (
            bridge.consume_finite_joint_decision(receipt, retained_identity=retained).verdict
            == result.verdict
        )

    duplicate = {**request, "rows": [*rows, rows[8]]}
    with pytest.raises(
        CausalError, match=reason_details.finite_joint_observation.DUPLICATE_PARTICIPANT
    ):
        bridge.finite_joint_decision(duplicate, terminal, **inputs)
    foreign = deepcopy(request)
    foreign["rows"][8]["values"][0] = 1 - rows[8]["values"][0]
    with pytest.raises(
        CausalError, match=reason_details.finite_joint_observation.MEASUREMENT_MISMATCH
    ):
        bridge.finite_joint_decision(foreign, terminal, **inputs)
    changed_transport = deepcopy(request)
    changed_transport["hypotheses"][0][1] = _joint_table(0.6, 0.6, 0.75, [0.1, 0.3, 0.6, 0.85])
    with pytest.raises(
        CausalError, match=reason_details.finite_joint_observation.TRANSPORT_INVARIANCE
    ):
        bridge.finite_joint_decision(changed_transport, terminal, **inputs)
    with pytest.raises(CausalError):
        bridge.consume_finite_joint_decision(
            receipt + b"x", retained_identity=artifact_identity(receipt)
        )

    cancel = CancellationToken()
    cancel.cancel()
    with pytest.raises(CausalCancelledError):
        bridge.finite_joint_decision(
            request, terminal, execution=Execution(cancel=cancel), **inputs
        )

    budget = Execution(limits=ResourceLimits(memory_bytes=2048))
    with pytest.raises(CausalResourceError):
        bridge.finite_joint_decision(request, terminal, execution=budget, **inputs)


def test_weighted_finite_joint_decision_can_rank_follow_up():
    from antecedent import design

    q = ScientificQuantity.outcome(
        "response",
        units="probability",
        population="target",
        regime="observational",
        functional="probability=1",
    )
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", (q,), decision.x(0) * 0),
            decision.Action("act", (q,), decision.x(0) - 0.65),
        ),
        target_population="target",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    probabilities = (0.25, 0.75)
    request = {
        "populations": ["target"],
        "target_population": "target",
        "iid_assumption": "Independent participants.",
        "missingness_assumption": "The indicator is observed for every participant.",
        "variables": [{"id": "response", "role": "outcome", "levels": ["0", "1"]}],
        "rows": [_row("target", "participant", [1])],
        "hypotheses": [[[1 - p, p]] for p in probabilities],
        "prior": [0.5, 0.5],
        "projections": [{"variable": 0, "level": 1, "quantity": q._wire()}],
    }
    _, receipt = bridge.finite_joint_decision(request, terminal)
    arrived = bridge.consume_finite_joint_decision(
        receipt, retained_identity=artifact_identity(receipt)
    )
    assert arrived.source.weights == pytest.approx(probabilities)
    prospective = design.DesignDecision.from_contract(terminal, prior=arrived.source, state=q)
    prior_id = prospective.retained_prior_identity
    assert prior_id is not None
    ranked = design.rank_designs(
        [design.Candidate("verify", 1, design.BinomialSignal(), cost=0, cost_unit="utility")],
        decision=prospective,
        signal=design.SignalSpec(prior_id, q, q, ("follow-up",)),
    )
    utility = [p - 0.65 for p in probabilities]
    current = max(0.0, sum(w * u for w, u in zip(probabilities, utility, strict=True)))
    after = sum(
        max(
            0.0,
            sum(
                w * u * chance(p)
                for w, u, p in zip(
                    probabilities,
                    utility,
                    probabilities,
                    strict=True,
                )
            ),
        )
        for chance in (lambda p: p, lambda p: 1 - p)
    )
    assert ranked.candidates[0].evsi == pytest.approx(after - current)
    raw = bytes(ranked.export())
    replay = require_success(
        design.consume(
            raw, expected_identity=ranked.expectation(), retained_identity=artifact_identity(raw)
        )
    )
    assert replay.entries[0].evsi == pytest.approx(after - current)
