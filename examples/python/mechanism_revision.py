"""Does a result survive a revision of the model beneath it, and which alternative should it use?

A mechanism ``Y = s X + noise`` is refit on new rows to slope 1.5, then set beside an alternative
with the opposite slope. Three held-out rows at ``X = 1`` with ``y = (1, -1, 1)`` weight
the two. The script asserts that:

* a refit changes only numbers: the derivation of the identification is reused and the contrast
  is the new slope, 1.5;
* the stacking weight of the positive slope is ``(2u - v) / (3 (u - v))`` with ``u = phi(0.5)`` and
  ``v = phi(2.5)``, the optimum of the held-out log score computed by hand;
* held-out rows that overlap the rows the mechanisms were fitted on are refused before any weight
  is formed;
* a claim that rested on the earlier fit must be recomputed;
* the stack seals into an artifact that a consumer replays to the same weights.

The weights describe predictive fit on the retained rows; they are not posterior probabilities
of the structures.

Run: ``python examples/python/mechanism_revision.py``.
"""

import math

from antecedent import evidence_ledger as el
from antecedent import mechanism_composition as mc
from antecedent import mechanism_revision as mr
from antecedent.outcomes import require_success


def _source(ledger: el.EvidenceLedger, label: str, start: int, stop: int) -> str:
    return ledger.add_source(
        el.SourceDeclaration(
            label, "observation_set", observations=el.rows("unit", range(start, stop))
        )
    )


def _ledger() -> tuple[el.EvidenceLedger, dict[str, str]]:
    ledger = el.EvidenceLedger()
    sources = {
        "x": _source(ledger, "rows the root mechanism was fitted on", 400, 500),
        "fit": _source(ledger, "fit rows", 0, 100),
        "refit": _source(ledger, "second fit rows", 100, 200),
        "held_out": _source(ledger, "held-out rows", 200, 300),
        "overlapping": _source(ledger, "rows overlapping the held-out rows", 250, 350),
    }
    return ledger, sources


def _mechanism(
    variable: str, evidence: str, artifact: str, slope: float | None
) -> mc.Mechanism:
    def quantity(name: str) -> mc.Quantity:
        role = "treatment" if name == "X" else "outcome"
        return mc.Quantity(name, units="u", population_id="pop", role=role)

    return mc.Mechanism.declared_linear(
        mc.MechanismDeclaration(
            output=quantity(variable),
            parents=() if slope is None else (quantity("X"),),
            artifact_id=artifact,
            evidence_id=evidence,
        ),
        intercept=0.0,
        sigma=1.0,
        coefficients={} if slope is None else {"X": slope},
    )


def main() -> None:
    ledger, source = _ledger()
    slope = mc.MeanContrast.ate("Y", "X", 1.0, 0.0)
    composition = mc.compose_mechanisms(
        [
            _mechanism("X", source["x"], "fit:X", None),
            _mechanism("Y", source["fit"], "fit:Y", 1.0),
        ],
        target_population_id="pop",
        dependence=mc.Dependence.independent_by_design(
            "estimated from disjoint evidence"
        ),
        admit_declared_mechanisms=True,
    )
    session = mr.introduce(composition)
    first = session.version_of("Y")
    claims = [
        mr.Claim.model_conditional(
            "effect", identity="1" * 64, quantity="2" * 64, versions=[first]
        )
    ]
    before = session.scene(claims)

    # A refit changes numbers only: the derivation of the identification is reused.
    refit = mc.MechanismRefit.declared_linear(
        "Y",
        intercept=0.0,
        sigma=1.0,
        coefficients={"X": 1.5},
        artifact_id="fit:Y:2",
        evidence_id=source["refit"],
    )
    report = session.refit([refit], ledger=ledger)
    assert report.derivation_reusable and report.settled
    assert math.isclose(
        require_success(session.composition().mean_contrast(slope)), 1.5
    )
    print("Refit reuses the derivation; slope", 1.5)

    # The claim that rested on the earlier version must be recomputed.
    verdict = session.revalidate(before, claims, ledger=ledger)
    assert verdict.standing("effect").standing == "recompute"
    print("Claim on the earlier fit:", verdict.standing("effect").standing)

    # Set the refit beside an alternative with the opposite slope and stack the two.
    alternative = session.add_alternative(
        "Y", _mechanism("Y", source["refit"], "fit:Y:negative", -1.5)
    ).versions[0]
    candidates = [
        mr.StackCandidate("positive", session.composition(), session.version_of("Y")),
        mr.StackCandidate(
            "negative", session.composition_with([alternative]), alternative
        ),
    ]
    held_out = mr.StackValidation.gaussian(
        {"X": [1.0, 1.0, 1.0], "Y": [1.0, -1.0, 1.0]}
    )
    evidence = [
        mr.EvidenceMembership("fit", [source["fit"], source["refit"]]),
        mr.EvidenceMembership("validation", [source["held_out"]]),
    ]
    stacked = session.stack(candidates, held_out, memberships=evidence, ledger=ledger)

    def density(z: float) -> float:
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    u, v = density(0.5), density(2.5)
    expected = (2 * u - v) / (3 * (u - v))
    assert abs(stacked.weights.of("positive") - expected) < 1e-5
    print(
        "Stacking weights:",
        dict(zip(stacked.labels, stacked.weights.weights, strict=True)),
    )

    # Held-out rows that overlap the fit rows are refused before any weight is formed.
    overlapping = [
        mr.EvidenceMembership("fit", [source["overlapping"]]),
        mr.EvidenceMembership("validation", [source["held_out"]]),
    ]
    try:
        session.stack(candidates, held_out, memberships=overlapping, ledger=ledger)
    except mr.MechanismRevisionRefusal as error:
        print("Overlapping validation rows:", error.details[0])
    else:
        raise AssertionError("overlapping validation evidence was stacked")

    # The stack seals into an artifact a consumer replays to the same weights.
    query = mr.StackedQuery.mixture_mean_contrast(
        mc.MeanContrast.mean_at("Y", {"X": 1.0})
    )
    sealed = stacked.export(query)
    consumed = require_success(
        mr.consume_mechanism_revision_artifact(
            bytes(sealed), sealed.metadata["premises_digest"], ledger=ledger
        )
    )
    assert tuple(consumed.payload["weights"]) == stacked.weights.weights
    print("Artifact replays to the stored weights")


if __name__ == "__main__":
    main()
