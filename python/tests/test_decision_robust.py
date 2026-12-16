"""Admissibility rules, claim adapters and robustness verdicts for decisions.

Mirrors `crates/antecedent-design/tests/decision_robustness.rs`,
`decision_adapters.rs` and `decision_robust_artifact.rs`: each structure is the
exact law of the payoffs of actions A and B on two equally likely rows, so every
expected value is the hand-set payoff.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import decision, decision_robust
from antecedent.errors import (
    CausalSerializationError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success


def _quantity(variable: str, regime: str) -> ScientificQuantity:
    return ScientificQuantity(
        variable_id=variable,
        variable_name=variable,
        role="outcome",
        units="units",
        population_id="target",
        regime_id=regime,
        horizon=0,
        functional_id="outcome",
    )


COLUMNS = (_quantity("a", "do(a=1)"), _quantity("b", "do(a=0)"))


def _law(a: float, b: float) -> JointDistributionArtifact:
    identity = DistributionIdentity(
        semantic="interventional_predictive",
        quantities=COLUMNS,
        alignment="joint",
        source_id="structure",
        provider_id="exact-law",
        rng_id="deterministic_exact",
        snapshot_id="enumeration",
        causal_contract_id="checked",
    )
    draws = np.array([[a, b], [a, b]], dtype=np.float64)
    return JointDistributionArtifact(identity, draws, calibration="exact")


def _base(
    policy: str = "require_invariant_best_action", *, reverse: bool = False
) -> decision.Contract:
    actions = (
        decision.Action("A", inputs=(COLUMNS[0],), utility=decision.x(0)),
        decision.Action("B", inputs=(COLUMNS[1],), utility=decision.x(0)),
    )
    return decision.Contract(
        actions=actions[::-1] if reverse else actions,
        utility_units="units",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
        structural_policy=policy,  # type: ignore[arg-type]
    )


def _contract(
    policy: str = "require_invariant_best_action",
    rules: decision_robust.AdmissibilityRules | None = None,
) -> decision_robust.AdmissibleContract:
    return decision_robust.admissible_contract(_base(policy), rules)


def _require_supported(**kwargs: object) -> decision_robust.AdmissibilityRules:
    return decision_robust.AdmissibilityRules(
        default_weakest_support="supported",
        **kwargs,  # type: ignore[arg-type]
    )


def _claims(
    s1: tuple[float, float],
    s2: tuple[float, float],
    *,
    support: tuple[decision_robust.Support | None, decision_robust.Support | None] = (None, None),
    probabilities: tuple[float | None, float | None] = (None, None),
) -> list[decision_robust.Claim]:
    return [
        decision_robust.Claim.evaluated(
            "s1", _law(*s1), support=support[0], probability=probabilities[0]
        ),
        decision_robust.Claim.evaluated(
            "s2", _law(*s2), support=support[1], probability=probabilities[1]
        ),
    ]


SUPPORTED = decision_robust.Support("supported")


def test_admissible_identity_ignores_order_and_changes_with_rules() -> None:
    rules = decision_robust.AdmissibilityRules(
        default_weakest_support="weak_overlap",
        support_rules=(
            decision_robust.SupportRule("A", 0, "supported"),
            decision_robust.SupportRule("B", 0, "extrapolative"),
        ),
        declared_exclusions=(
            decision_robust.DeclaredExclusion("A", "legal"),
            decision_robust.DeclaredExclusion("B", "not supported"),
        ),
        uncertainty="structural_envelope",
    )
    contract = decision_robust.AdmissibleContract(_base(), rules)
    reordered = decision_robust.AdmissibleContract(
        _base(reverse=True),
        decision_robust.AdmissibilityRules(
            default_weakest_support="weak_overlap",
            support_rules=rules.support_rules[::-1],
            declared_exclusions=rules.declared_exclusions[::-1],
            uncertainty="structural_envelope",
        ),
    )
    assert contract.identity == reordered.identity
    assert contract.base_identity == _base().identity
    # Rules are part of the identity.
    assert contract.identity != contract.base_identity
    assert contract.identity != decision_robust.admissible_contract(_base()).identity
    assert contract.identity != contract.with_admissibility(_require_supported()).identity
    changed = decision_robust.AdmissibilityRules(
        default_weakest_support="weak_overlap",
        support_rules=(
            decision_robust.SupportRule("A", 0, "extrapolative"),
            decision_robust.SupportRule("B", 0, "extrapolative"),
        ),
        declared_exclusions=rules.declared_exclusions,
        uncertainty="structural_envelope",
    )
    assert contract.identity != contract.with_admissibility(changed).identity


def test_admissible_contract_exports_loads_and_refuses_a_resealed_identity() -> None:
    rules = _require_supported(uncertainty="credible")
    contract = decision_robust.AdmissibleContract(_base(), rules)
    data = bytes(contract.export())
    loaded = decision_robust.AdmissibleContract.load(data, expected_identity=contract.identity)
    assert loaded.identity == contract.identity
    assert loaded.rules == rules
    assert loaded.contract.identity == _base().identity
    other = contract.with_admissibility(_require_supported(uncertainty="point_only"))
    with pytest.raises(CausalSerializationError, match="differs"):
        decision_robust.AdmissibleContract.load(data, expected_identity=other.identity)
    # The plain contract path is unchanged: it carries no rules and loads as before.
    plain = _base()
    assert decision.Contract.load(bytes(plain.export()), expected_identity=plain.identity) == plain


def test_invalid_rules_refuse_with_registered_code_and_detail() -> None:
    ghost = decision_robust.AdmissibilityRules(
        support_rules=(decision_robust.SupportRule("ghost", 0, "supported"),)
    )
    with pytest.raises(decision.DecisionRefusal) as unknown:
        _ = decision_robust.admissible_contract(_base(), ghost).identity
    assert isinstance(unknown.value, CausalUnsupportedError)
    assert unknown.value.reason_code == "invalid_argument"
    assert unknown.value.detail == reason_details.decision_admissibility.UNKNOWN_ACTION
    assert unknown.value.offending == "ghost"
    bad_input = decision_robust.AdmissibilityRules(
        support_rules=(decision_robust.SupportRule("A", 7, "supported"),)
    )
    with pytest.raises(decision.DecisionRefusal) as missing:
        _ = decision_robust.admissible_contract(_base(), bad_input).identity
    assert missing.value.detail == reason_details.decision_admissibility.UNKNOWN_INPUT
    assert missing.value.offending == "A[7]"
    with pytest.raises(CausalValueError):
        decision_robust.AdmissibilityRules(uncertainty="sometimes")  # type: ignore[arg-type]


def test_invariant_best_is_structurally_robust_and_graph_dependence_is_named() -> None:
    contract = _contract(rules=_require_supported())
    robust = require_success(
        decision_robust.finite_scenarios(
            contract, _claims((5.0, 3.0), (6.0, 2.0), support=(SUPPORTED, SUPPORTED))
        )
    )
    assert robust.verdict == decision_robust.RobustVerdict("structurally_robust", action="A")
    assert robust.selected == "A"
    assert robust.shortfalls == ()
    # The ranges are the hand-set payoffs: A in {5, 6}, B in {2, 3}.
    by_id = {a.id: a for a in robust.actions}
    assert by_id["A"].range == (5.0, 6.0)
    assert by_id["B"].range == (2.0, 3.0)
    assert robust.native_verified

    # Structures that disagree: the choice is graph dependent, never averaged.
    plain = _contract()
    graph = require_success(decision_robust.graph_dependent(plain, _claims((5.0, 3.0), (1.0, 4.0))))
    assert graph.verdict.kind == "graph_dependent_choice"
    assert graph.verdict.leaders == (("s1", ("A",)), ("s2", ("B",)))
    assert graph.selected is None
    assert graph.profile.uncertainty == "structural_envelope"
    assert graph.kind == "graph_dependent"
    assert {s["status"] for s in graph.structures} == {"evaluated"}


def test_support_robust_support_dependent_and_unsupported_states() -> None:
    contract = _contract(rules=_require_supported())
    weak = decision_robust.Support("extrapolative")
    outside = decision_robust.Support("outside_empirical_support")

    robust = require_success(
        decision_robust.robust(contract, _claims((5.0, 3.0), (6.0, 2.0), support=(SUPPORTED, weak)))
    )
    assert robust.verdict == decision_robust.RobustVerdict("support_robust", action="A")
    assert robust.unsupported_atoms == ("s2",)
    assert len(robust.shortfalls) == 2
    assert robust.shortfalls[0] == decision_robust.SupportShortfall(
        "s2", "A", 0, "extrapolative", "supported"
    )

    dependent = require_success(
        decision_robust.robust(
            contract, _claims((5.0, 3.0), (1.0, 4.0), support=(SUPPORTED, outside))
        )
    )
    assert dependent.verdict.kind == "support_dependent"
    assert dependent.verdict.action == "A"
    assert dependent.verdict.unrestricted_choice is None
    assert "depends on the support rules" in dependent.explain()

    none = require_success(
        decision_robust.robust(contract, _claims((5.0, 3.0), (6.0, 2.0), support=(weak, outside)))
    )
    assert none.verdict.kind == "unsupported_extrapolation"
    # Unassessed support counts as missing evidence once a rule needs it.
    unassessed = require_success(decision_robust.robust(contract, _claims((5.0, 3.0), (6.0, 2.0))))
    assert unassessed.verdict.kind == "unsupported_extrapolation"
    assert all(s.status == "missing_evidence" for s in unassessed.shortfalls)

    # Per-input support removes one action in one structure only.
    per_input = decision_robust.Support("supported", {("B", 0): "extrapolative"})
    mixed = require_success(
        decision_robust.robust(
            contract, _claims((5.0, 3.0), (1.0, 4.0), support=(SUPPORTED, per_input))
        )
    )
    by_id = {a.id: a for a in mixed.actions}
    assert by_id["B"].unsupported_in == ("s2",)
    assert by_id["B"].range == (3.0, 4.0)
    assert by_id["B"].supported_range == (3.0, 3.0)


def test_declared_exclusions_and_no_admissible_action_only_remove_actions() -> None:
    rules = decision_robust.AdmissibilityRules(
        declared_exclusions=(decision_robust.DeclaredExclusion("A", "legal"),)
    )
    removed = require_success(
        decision_robust.robust(_contract(rules=rules), _claims((5.0, 3.0), (6.0, 2.0)))
    )
    # A has the higher payoff everywhere but is declared inadmissible; B wins and
    # A keeps its raw range rather than a penalized one.
    assert removed.verdict.action == "B"
    by_id = {a.id: a for a in removed.actions}
    assert by_id["A"].declared_exclusion == "legal"
    assert by_id["A"].range == (5.0, 6.0)
    assert "removed by declaration" in removed.explain()

    both = decision_robust.AdmissibilityRules(
        declared_exclusions=(
            decision_robust.DeclaredExclusion("A", "legal"),
            decision_robust.DeclaredExclusion("B", "ethics"),
        )
    )
    nothing = require_success(
        decision_robust.robust(_contract(rules=both), _claims((5.0, 3.0), (6.0, 2.0)))
    )
    assert nothing.verdict.kind == "no_admissible_action"
    assert nothing.selected is None


def test_uncertainty_requirement_is_met_only_by_its_own_kind() -> None:
    claims = _claims((5.0, 3.0), (6.0, 2.0))
    for required, supplied, kind, accepted in [
        ("none", "structural_envelope", "finite_scenarios", True),
        ("structural_envelope", "structural_envelope", "finite_scenarios", True),
        ("credible", "structural_envelope", "finite_scenarios", False),
        ("point_only", "structural_envelope", "finite_scenarios", False),
    ]:
        contract = _contract(rules=decision_robust.AdmissibilityRules(uncertainty=required))  # type: ignore[arg-type]
        result = require_success(decision_robust.robust(contract, claims, kind=kind))  # type: ignore[arg-type]
        assert result.uncertainty_supplied == supplied
        assert result.uncertainty_required == required
        assert (result.verdict.kind != "insufficient_claims") is accepted, (required, kind)
    # A single point claim is a point, not an envelope.
    point = require_success(
        decision_robust.point_claim(
            _contract(rules=decision_robust.AdmissibilityRules(uncertainty="point_only")),
            decision_robust.Claim.evaluated("only", _law(5.0, 3.0)),
        )
    )
    assert point.uncertainty_supplied == "point"
    assert point.verdict.kind != "insufficient_claims"
    wrong = require_success(
        decision_robust.point_claim(
            _contract(rules=decision_robust.AdmissibilityRules(uncertainty="structural_envelope")),
            decision_robust.Claim.evaluated("only", _law(5.0, 3.0)),
        )
    )
    assert wrong.verdict.kind == "insufficient_claims"
    assert "structural_envelope" in (wrong.verdict.reason or "")


def test_weighted_atoms_keep_unresolved_mass_and_completion_counts_are_not_weights() -> None:
    # A = 0.5*5 + 0.5*1 = 3.0 and B = 0.5*3 + 0.5*4 = 3.5.
    bayes = _contract("bayes_over_structures")
    weighted = require_success(
        decision_robust.weighted_atoms(
            bayes, _claims((5.0, 3.0), (1.0, 4.0), probabilities=(0.5, 0.5))
        )
    )
    assert weighted.verdict.kind == "bayes_choice"
    assert weighted.verdict.action == "B"
    assert weighted.verdict.evaluated_mass == pytest.approx(1.0)
    assert weighted.uncertainty_supplied == "credible"
    by_id = {a["id"]: a for a in weighted._body["structural"]["actions"]}
    assert by_id["A"]["weighted_value"] == pytest.approx(3.0)
    assert by_id["B"]["weighted_value"] == pytest.approx(3.5)

    # Completion counts are not probabilities.
    counts = [
        decision_robust.Claim.evaluated("s1", _law(5.0, 3.0), completion_count=3),
        decision_robust.Claim.evaluated("s2", _law(1.0, 4.0), completion_count=1),
    ]
    with pytest.raises(decision.DecisionRefusal) as refused:
        require_success(decision_robust.weighted_atoms(bayes, counts))
    assert refused.value.detail == reason_details.decision_adapters.COMPLETION_COUNT_NOT_PROBABILITY
    assert refused.value.reason_code == "decision_contract_unsatisfied"
    # Under another policy they are retained and never used as weights.
    kept = require_success(decision_robust.weighted_atoms(_contract(), counts))
    assert kept.completion_counts == {"s1": 3, "s2": 1}
    assert kept.uncertainty_supplied == "structural_envelope"

    # Graph-dependent claims carry no probability.
    with pytest.raises(decision.DecisionRefusal) as graph:
        require_success(
            decision_robust.graph_dependent(
                _contract(), _claims((5.0, 3.0), (1.0, 4.0), probabilities=(0.5, 0.5))
            )
        )
    assert graph.value.detail == reason_details.decision_adapters.GRAPH_CLAIMS_CARRY_NO_PROBABILITY

    # Unidentified mass stays unidentified: the Bayes choice is not made on the rest.
    partial = [
        decision_robust.Claim.evaluated("s1", _law(5.0, 3.0), probability=0.8),
        decision_robust.Claim.unidentified("s2", probability=0.2),
    ]
    held = require_success(decision_robust.weighted_atoms(bayes, partial))
    assert held.verdict.kind == "insufficient_claims"
    assert held.unidentified_mass == pytest.approx(0.2)
    assert held.evaluated_mass == pytest.approx(0.8)
    assert [s["status"] for s in held.structures] == ["evaluated", "unidentified"]


def test_unresolved_structures_leave_invariance_unchecked() -> None:
    contract = _contract()
    for unresolved in (
        decision_robust.Claim.unidentified("s2"),
        decision_robust.Claim.unevaluated("s2", "budget"),
    ):
        result = require_success(
            decision_robust.robust(
                contract, [decision_robust.Claim.evaluated("s1", _law(5.0, 3.0)), unresolved]
            )
        )
        assert result.verdict.kind == "insufficient_claims", unresolved
    with pytest.raises(decision.DecisionRefusal) as no_reason:
        require_success(
            decision_robust.robust(
                contract,
                [
                    decision_robust.Claim.evaluated("s1", _law(5.0, 3.0)),
                    decision_robust.Claim("s2", "unevaluated"),
                ],
            )
        )
    assert no_reason.value.detail == reason_details.decision_adapters.UNEVALUATED_NEEDS_REASON
    with pytest.raises(decision.DecisionRefusal) as two:
        require_success(
            decision_robust.robust(contract, _claims((5.0, 3.0), (6.0, 2.0)), kind="point")
        )
    assert two.value.detail == reason_details.decision_adapters.POINT_CLAIM_IS_SINGLE


def test_identified_sets_partial_identification_reports_an_interval_per_action() -> None:
    contract = _contract()

    def decide(
        a: tuple[float, float],
        b: tuple[float, float],
        under: decision_robust.AdmissibleContract = contract,
    ) -> decision_robust.IdentifiedDecision:
        return require_success(
            decision_robust.identified_sets(
                under,
                [
                    decision_robust.IdentifiedUtility("A", *a),
                    decision_robust.IdentifiedUtility("B", *b),
                ],
            )
        )

    clear = decide((4.0, 6.0), (1.0, 3.0))
    assert clear.verdict == decision_robust.IdentifiedVerdict("necessarily_best", action="A")
    assert clear.selected == "A"
    assert not clear.conflicting_leaders
    by_id = {a.id: a for a in clear.actions}
    assert by_id["B"].dominated_by == ("A",)
    assert by_id["A"].necessarily_optimal and not by_id["B"].possibly_optimal

    # Overlapping intervals: no action is best everywhere; both stay possibly optimal.
    overlap = decide((2.0, 5.0), (3.0, 6.0))
    assert overlap.verdict.kind == "no_necessarily_best"
    assert set(overlap.verdict.actions) == {"A", "B"}
    assert overlap.selected is None
    assert overlap.lower_leader == "B" and overlap.upper_leader == "B"

    # Maximin picks the best worst case: B's lower bound 3 beats A's 2.
    maximin = decide((2.0, 9.0), (3.0, 6.0), _contract("maximin"))
    assert maximin.verdict == decision_robust.IdentifiedVerdict("worst_case_choice", action="B")
    assert maximin.conflicting_leaders

    # An identified set has no probability law.
    with pytest.raises(decision.DecisionRefusal) as bayes:
        decide((2.0, 5.0), (3.0, 6.0), _contract("bayes_over_structures"))
    assert bayes.value.detail == reason_details.decision_adapters.BAYES_OVER_IDENTIFIED_SET
    assert bayes.value.reason_code == "decision_contract_unsatisfied"
    with pytest.raises(decision.DecisionRefusal) as inverted:
        decide((5.0, 2.0), (3.0, 6.0))
    assert inverted.value.detail == reason_details.decision_adapters.INVALID_INTERVAL
    with pytest.raises(decision.DecisionRefusal) as missing:
        require_success(
            decision_robust.identified_sets(
                contract, [decision_robust.IdentifiedUtility("A", 2.0, 5.0)]
            )
        )
    assert missing.value.detail == reason_details.decision_adapters.MISSING_ACTION


def test_identified_sets_apply_support_hard_exclusions_and_interval_arithmetic() -> None:
    contract = _contract(rules=_require_supported())
    weak = decision_robust.Support("extrapolative")
    result = require_success(
        decision_robust.identified_sets(
            contract,
            [
                decision_robust.IdentifiedUtility("A", 8.0, 9.0, support=weak),
                decision_robust.IdentifiedUtility("B", 1.0, 2.0, support=SUPPORTED),
            ],
        )
    )
    # A's interval is higher but its input lacks the required support, so it is
    # removed (never penalized) and B is the only eligible action.
    by_id = {a.id: a for a in result.actions}
    assert not by_id["A"].eligible
    assert by_id["A"].support_shortfalls == ((0, "extrapolative"),)
    assert by_id["A"].utility == (8.0, 9.0)
    assert result.verdict.action == "B"

    hard = require_success(
        decision_robust.identified_sets(
            _contract(),
            [
                decision_robust.IdentifiedUtility("A", 8.0, 9.0, hard_exclusions=("cap",)),
                decision_robust.IdentifiedUtility("B", 1.0, 2.0),
            ],
        )
    )
    assert hard.verdict.action == "B"
    assert hard.actions[0].hard_exclusions == ("cap",)

    # An interval per input encloses the action's utility: (b - c) over b in [2, 5], c in [1, 2].
    two = decision.Contract(
        actions=(
            decision.Action(
                "treat",
                inputs=(COLUMNS[0], COLUMNS[1]),
                utility=decision.x(0) - decision.x(1),
            ),
            decision.Action("wait", inputs=(COLUMNS[1],), utility=decision.x(0)),
        ),
        utility_units="units",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
        structural_policy="require_invariant_best_action",
    )
    wrapped = decision_robust.admissible_contract(two)
    treat = decision_robust.IdentifiedUtility.from_inputs(
        wrapped, "treat", [(2.0, 5.0), (1.0, 2.0)]
    )
    assert (treat.lower, treat.upper) == (0.0, 4.0)
    with pytest.raises(decision.DecisionRefusal) as unknown:
        decision_robust.IdentifiedUtility.from_inputs(wrapped, "ghost", [(0.0, 1.0)])
    assert unknown.value.detail == reason_details.decision_adapters.UNKNOWN_ACTION


def test_external_callback_receipt_is_retained_and_never_labelled_native() -> None:
    contract = _contract(rules=_require_supported())
    receipt = decision_robust.ExternalReceipt(
        atom_id="s1",
        provider_id="lab-model",
        snapshot_id="snap-9",
        request_fingerprint="ab" * 32,
        attested_value=4.25,
        attestor="outside-lab",
    )
    result = require_success(
        decision_robust.robust(
            contract,
            _claims((5.0, 3.0), (6.0, 2.0), support=(SUPPORTED, SUPPORTED)),
            receipts=[receipt],
        )
    )
    assert not result.native_verified
    assert result.receipts == (receipt,)
    assert result.receipts[0].attested_value == 4.25
    assert result.receipts[0].request_fingerprint == "ab" * 32
    assert result.receipts[0].trust == "externally_attested"
    assert "not natively verified" in result.explain()
    assert "externally_attested" in result.explain()
    stages = {link.stage for link in result.lineage}
    assert {"external_provider", "distribution_artifact", "decision_contract", "claim"} <= stages
    assert result.lineage[-1].id == decision_robust.RESULT_LINK_ID
    # A native-only result has no external provider behind it.
    native = require_success(
        decision_robust.robust(
            contract, _claims((5.0, 3.0), (6.0, 2.0), support=(SUPPORTED, SUPPORTED))
        )
    )
    assert native.native_verified and native.receipts == ()
    assert "external_provider" not in {link.stage for link in native.lineage}
    # Changing the attested value changes the derivation.
    other = require_success(
        decision_robust.robust(
            contract,
            _claims((5.0, 3.0), (6.0, 2.0), support=(SUPPORTED, SUPPORTED)),
            receipts=[
                decision_robust.ExternalReceipt(
                    "s1", "lab-model", "snap-9", "ab" * 32, 4.5, attestor="outside-lab"
                )
            ],
        )
    )
    assert other.lineage[-1].digest != result.lineage[-1].digest

    # There is no native trust: it is refused, never accepted.
    forged = decision_robust.ExternalReceipt(
        "s1",
        "lab-model",
        "snap-9",
        "ab" * 32,
        4.25,
        trust="native",  # type: ignore[arg-type]
    )
    with pytest.raises(decision.DecisionRefusal) as native_claim:
        require_success(
            decision_robust.robust(contract, _claims((5.0, 3.0), (6.0, 2.0)), receipts=[forged])
        )
    assert native_claim.value.detail == "decision_robust.external_trust_never_native"
    # A receipt must name a structure that has draws.
    with pytest.raises(decision.DecisionRefusal) as ghost:
        require_success(
            decision_robust.robust(
                contract,
                _claims((5.0, 3.0), (6.0, 2.0)),
                receipts=[
                    decision_robust.ExternalReceipt(
                        "ghost", "lab-model", "snap-9", "ab" * 32, 4.25, attestor="outside-lab"
                    )
                ],
            )
        )
    assert "receipt_atom" in ghost.value.detail or "receipt_atom" in str(ghost.value.offending)


def test_robust_result_exports_replays_and_refuses_changed_inputs() -> None:
    contract = _contract(rules=_require_supported())
    claims = _claims((5.0, 3.0), (6.0, 2.0), support=(SUPPORTED, SUPPORTED))
    result = require_success(decision_robust.robust(contract, claims))
    data = bytes(result.export())
    replayed = require_success(decision_robust.replay(data, contract=contract, claims=claims))
    assert replayed.replayed
    assert replayed.verdict == result.verdict
    assert replayed.native_verified and replayed.external_atoms == ()
    assert replayed.lineage == result.lineage
    assert result.method_provenance.records
    assert replayed.method_provenance == result.method_provenance

    # Different draws, contract or support refuse.
    with pytest.raises(decision.DecisionRefusal):
        require_success(
            decision_robust.replay(
                data,
                contract=contract,
                claims=_claims((5.5, 3.0), (6.0, 2.0), support=(SUPPORTED, SUPPORTED)),
            )
        )
    with pytest.raises(decision.DecisionRefusal):
        require_success(
            decision_robust.replay(
                data, contract=_contract("maximin", _require_supported()), claims=claims
            )
        )
    with pytest.raises(decision.DecisionRefusal) as profile:
        require_success(
            decision_robust.replay(
                data,
                contract=contract,
                claims=_claims(
                    (5.0, 3.0),
                    (6.0, 2.0),
                    support=(SUPPORTED, decision_robust.Support("weak_overlap")),
                ),
            )
        )
    assert profile.value.detail.endswith("replay_profile")
    # A changed byte refuses; it is never read as a different result.
    corrupt = bytearray(data)
    corrupt[-1] ^= 0x55
    with pytest.raises(CausalUnsupportedError):
        require_success(decision_robust.replay(bytes(corrupt), contract=contract, claims=claims))

    # An external callback leaves a receipt that survives export and replay.
    receipt = decision_robust.ExternalReceipt(
        "s1", "lab-model", "snap-9", "cd" * 32, 4.25, attestor="outside-lab"
    )
    external = require_success(decision_robust.robust(contract, claims, receipts=[receipt]))
    stored = require_success(
        decision_robust.replay(bytes(external.export()), contract=contract, claims=claims)
    )
    assert stored.receipts == (receipt,)
    assert not stored.native_verified
    assert stored.external_atoms == ("s1",)
    assert stored.replayed
    # The native artifact never loads as an external one and vice versa.
    assert json.loads(json.dumps(stored.receipts[0].attested_value)) == 4.25


def test_unmapped_scalar_receipt_does_not_inherit_verified_bound_response_trust() -> None:
    from antecedent import external
    from antecedent.extensibility import ProviderTrust

    from test_external_binding import _response, _spec

    probes = tuple(
        external.VerificationProbe(kind, 1.0, 1.0, 0.0)
        for kind in ("shape", "support", "moments", "known_truth")
    )
    original = _spec().bind(_response(attested_by=None, probes=probes))
    assert original.trust is ProviderTrust.VERIFIED_EXTENSION
    scalar = 99.0
    assert scalar not in original.values
    receipt = decision_robust.ExternalReceipt.from_claim(original, "s1", scalar)
    assert receipt.trust == "externally_attested"
    assert receipt.attestor == "caller"
    assert receipt.attested_value == scalar
    assert receipt.provider_id == original.identity_fields["provider_id"]
    assert receipt.snapshot_id == original.identity_fields["snapshot_id"]
    assert receipt.request_fingerprint == original.identity_fields["provider_fingerprint"]
    contract = _contract(rules=_require_supported())
    claims = _claims((5.0, 3.0), (6.0, 2.0), support=(SUPPORTED, SUPPORTED))
    result = require_success(decision_robust.robust(contract, claims, receipts=[receipt]))
    imported = require_success(
        decision_robust.replay(bytes(result.export()), contract=contract, claims=claims)
    )
    assert imported.receipts == (receipt,)
    assert not imported.native_verified
    assert imported.receipts[0].trust == "externally_attested"
    assert original.trust is ProviderTrust.VERIFIED_EXTENSION


def test_prepared_graph_claims_own_support_and_keep_external_receipts():
    from antecedent import Execution, ResourceLimits
    from antecedent.errors import CausalResourceError

    contract = _contract(rules=_require_supported())
    per_input = {("A", 0): "weak_overlap"}
    claims = _claims(
        (5.0, 3.0), (1.0, 4.0), support=(decision_robust.Support(per_input=per_input), SUPPORTED)
    )
    receipts = [
        decision_robust.ExternalReceipt(
            "s1", "lab-model", "snap-9", "cd" * 32, 4.25, attestor="outside-lab"
        )
    ]
    operation = decision_robust.graph_dependent
    fresh = require_success(operation(contract, claims, receipts=receipts))
    expected = bytes(fresh.export())
    plan = decision_robust.prepare(operation, contract, claims, receipts=receipts)
    per_input.clear()
    claims.clear()
    receipts.clear()
    with pytest.raises(CausalResourceError):
        require_success(plan.run(execution=Execution(limits=ResourceLimits(memory_bytes=1))))
    for _ in range(2):
        result = require_success(plan.run())
        assert result is not fresh
        assert bytes(result.export()) == expected
        assert result.receipts == fresh.receipts
        assert not result.native_verified
        original = _claims(
            (5.0, 3.0),
            (1.0, 4.0),
            support=(decision_robust.Support(per_input={("A", 0): "weak_overlap"}), SUPPORTED),
        )
        replayed = require_success(
            decision_robust.replay(bytes(result.export()), contract=contract, claims=original)
        )
        assert replayed.external_atoms == ("s1",)
        assert not replayed.native_verified


@pytest.mark.parametrize(
    "kind", ["point", "graph_dependent", "weighted_graph_posterior", "finite_scenarios"]
)
def test_prepared_claim_kinds_preserve_every_artifact(kind):
    dr = decision_robust
    contract = _contract()
    claims = _claims((5.0, 3.0), (1.0, 4.0))
    if kind == "point":
        claims = claims[:1]
    if kind == "weighted_graph_posterior":
        contract = _contract("bayes_over_structures")
        claims = _claims((5.0, 3.0), (1.0, 4.0), probabilities=(0.5, 0.5))
    op = {
        "point": dr.point_claim,
        "graph_dependent": dr.graph_dependent,
        "weighted_graph_posterior": dr.weighted_atoms,
        "finite_scenarios": dr.finite_scenarios,
    }[kind]
    expected = require_success(dr.robust(contract, claims, kind=kind))
    for plan in (
        dr.prepare(dr.robust, contract, claims, kind=kind),
        dr.prepare(op, contract, claims[0] if kind == "point" else claims),
    ):
        for _ in range(2):
            result = require_success(plan.run())
            assert bytes(result.export()) == bytes(expected.export())
            assert json.dumps(result.to_dict(), sort_keys=True) == json.dumps(
                expected.to_dict(), sort_keys=True
            )


def test_prepared_sets_and_claims_keep_the_refusal_type_and_details():
    dr = decision_robust
    for operation, values in (
        (dr.identified_sets, [dr.IdentifiedUtility("A", 2.0, 5.0)]),
        (dr.graph_dependent, _claims((5.0, 3.0), (1.0, 4.0), probabilities=(0.5, 0.5))),
    ):
        contract = _contract()
        with pytest.raises(decision.DecisionRefusal) as expected:
            require_success(operation(contract, values))
        plan = dr.prepare(operation, contract, values)
        for _ in range(2):
            with pytest.raises(decision.DecisionRefusal) as actual:
                require_success(plan.run())
            assert actual.value.detail == expected.value.detail
            assert actual.value.reason_code == expected.value.reason_code
            assert str(actual.value) == str(expected.value)


def test_prepared_identified_sets_recompute_from_fixed_utilities():
    dr = decision_robust
    contract = _contract(rules=_require_supported())
    utilities = [
        dr.IdentifiedUtility("A", 8.0, 9.0, support=dr.Support("extrapolative")),
        dr.IdentifiedUtility("B", 1.0, 2.0, support=SUPPORTED),
    ]
    expected = require_success(dr.identified_sets(contract, utilities))
    plan = dr.prepare(dr.identified_sets, contract, utilities)
    utilities.clear()
    first = require_success(plan.run())
    second = require_success(plan.run())
    assert first is not second
    for result in (first, second):
        assert json.dumps(result.to_dict(), sort_keys=True, allow_nan=False) == json.dumps(
            expected.to_dict(), sort_keys=True, allow_nan=False
        )


def test_prepared_input_interval_owns_support_and_repeats_refusals():
    from antecedent import Execution, ResourceLimits
    from antecedent.errors import CausalResourceError

    dr = decision_robust
    contract = _contract()
    inputs = [(-2.75, 4.25)]
    labels = {("A", 0): "weak_overlap"}
    exclusions = ["unsafe"]
    options = dict(support=dr.Support(per_input=labels), hard_exclusions=exclusions)
    expected = dr.IdentifiedUtility.from_inputs(contract, "A", inputs, **options)._wire()
    plan = dr.prepare(dr.IdentifiedUtility.from_inputs, contract, "A", inputs, **options)
    inputs.clear()
    exclusions.clear()
    labels.clear()
    with pytest.raises(CausalResourceError):
        plan.run(execution=Execution(limits=ResourceLimits(memory_bytes=1)))
    for _ in range(2):
        assert json.dumps(plan.run()._wire(), sort_keys=True) == json.dumps(
            expected, sort_keys=True
        )
    unknown = dr.IdentifiedUtility.prepare(contract, "ghost", [(0.0, 1.0)])
    for _ in range(2):
        with pytest.raises(decision.DecisionRefusal) as refused:
            unknown.run()
        assert refused.value.detail == reason_details.decision_adapters.UNKNOWN_ACTION
