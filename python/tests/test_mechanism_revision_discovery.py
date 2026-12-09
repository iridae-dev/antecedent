"""Revision proposals from a discovered structure, end to end through the Python facade.

``X`` and ``Z`` are independent and ``Y = X + Z + noise``, so PC reads the collider
``X -> Y <- Z`` (``X`` and ``Z`` are marginally independent and dependent given ``Y``). The live
mechanism of ``Y`` has the parent ``X`` only, so the one revision the structure proposes is the
added parent ``Z`` on ``Y``, with the one obligation that the parents changed. Ledger overlap is
a count of shared rows: ``[0, 2000)`` is what the discovery read, ``[2000, 4000)`` what the live
mechanisms were fitted on, ``[1000, 3000)`` shares rows with both, and ``[5000, 6000)`` is fresh.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import evidence_ledger as el
from antecedent import mechanism_composition as mc
from antecedent import mechanism_revision as mr
from antecedent import selective_discovery as sd
from antecedent.outcomes import require_success

DETAIL = reason_details.mechanism_revision
N = 2000


def quantity(variable: str) -> mc.Quantity:
    return mc.Quantity(
        variable, units="u", population_id="pop", role="treatment" if variable == "X" else "outcome"
    )


def linear(variable: str, evidence: str, parents: dict[str, float], artifact: str) -> mc.Mechanism:
    return mc.Mechanism.declared_linear(
        mc.MechanismDeclaration(
            output=quantity(variable),
            parents=tuple(quantity(p) for p in parents),
            artifact_id=artifact,
            evidence_id=evidence,
        ),
        intercept=0.0,
        sigma=1.0,
        coefficients=parents,
    )


class World:
    def __init__(self) -> None:
        self.ledger = el.EvidenceLedger()
        self.discovery = self.add("discovery rows", 0, N)
        self.fit = self.add("fit rows", N, 2 * N)
        self.overlap = self.add("rows shared with discovery", N // 2, N)
        self.fresh = self.add("fresh rows", 5000, 6000)
        self.fit_x = self.add("fit rows of X", 7000, 7000 + N)
        self.fit_z = self.add("fit rows of Z", 10000, 10000 + N)
        self.session = mr.introduce(
            mc.compose_mechanisms(
                [
                    linear("X", self.fit_x, {}, "fit:X"),
                    linear("Z", self.fit_z, {}, "fit:Z"),
                    linear("Y", self.fit, {"X": 1.0}, "fit:Y"),
                ],
                target_population_id="pop",
                dependence=mc.Dependence.independent_by_design("estimated from disjoint evidence"),
                admit_declared_mechanisms=True,
            )
        )

    def add(self, label: str, start: int, stop: int) -> str:
        return self.ledger.add_source(
            el.SourceDeclaration(
                label, "observation_set", observations=el.rows("unit", range(start, stop))
            )
        )


def discovered() -> sd.Outcome:
    rng = np.random.default_rng(7)
    x, z = rng.normal(size=N), rng.normal(size=N)
    y = x + z + 0.5 * rng.normal(size=N)
    contract = sd.StaticContract(
        variables=("X", "Z", "Y"), ci_test="parcorr", alpha=0.001, fdr=None, seed=1
    )
    adapter = sd.SelectiveDiscovery("static")
    adapter.run(contract, {"X": x, "Z": z, "Y": y})
    outcome = adapter.outcome
    assert outcome is not None
    return outcome


def test_a_discovered_collider_proposes_the_added_parent_and_accepts_it_as_an_alternative():
    world = World()
    report = world.session.propose_from_discovery(
        discovered(), sources=[world.discovery], ledger=world.ledger
    )
    assert len(report.proposals) == 1 and not report.unresolved
    proposal = report.proposals[0]
    assert proposal.kind == "added_parent"
    # The collider's edges are directed in the class, so the proposal orients no edge the class
    # leaves undirected and the class verdict is not asked.
    assert proposal.class_verdict is None
    assert [c.variable for c in proposal.changes] == ["Y"]
    assert proposal.changes[0].parents == ("X", "Z")
    assert [o["kind"] for o in proposal.obligations] == ["mechanism_parents_changed"]
    assert proposal.sources == (world.discovery,)

    live = world.session.version_of("Y")
    accepted = world.session.accept_proposal(
        proposal,
        [linear("Y", world.fit, {"X": 1.0, "Z": 1.0}, "fit:Y:2")],
        memberships=[mr.EvidenceMembership("fit", [world.fit])],
        ledger=world.ledger,
    )
    assert accepted.outcomes[0].requires_reidentification and not accepted.derivation_reusable
    assert len(accepted.versions) == 1
    assert world.session.version_of("Y") == live


def test_rows_the_discovery_read_never_validate_a_later_step_of_the_lineage():
    world = World()
    world.session.propose_from_discovery(
        discovered(), sources=[world.discovery], ledger=world.ledger
    )
    with pytest.raises(mr.MechanismRevisionRefusal) as caught:
        require_success(
            world.session.add_alternative(
                "Y",
                linear("Y", world.fit, {"X": 0.5, "Z": 0.5}, "fit:Y:3"),
                memberships=[mr.EvidenceMembership("validation", [world.overlap])],
                ledger=world.ledger,
            )
        )
    assert DETAIL.PROPOSAL_LINEAGE_OVERLAP in caught.value.details
    world.session.add_alternative(
        "Y",
        linear("Y", world.fit, {"X": 0.5, "Z": 0.5}, "fit:Y:3"),
        memberships=[mr.EvidenceMembership("validation", [world.fresh])],
        ledger=world.ledger,
    )


def test_a_proposal_with_the_wrong_coordinates_is_refused_and_changes_nothing():
    world = World()
    report = world.session.propose_from_discovery(
        discovered(), sources=[world.discovery], ledger=world.ledger
    )
    before = world.session.lineage.identity
    with pytest.raises(mr.MechanismRevisionRefusal) as caught:
        world.session.accept_proposal(
            report.proposals[0],
            [linear("Y", world.fit, {"X": 1.0}, "fit:Y:2")],
            ledger=world.ledger,
        )
    assert DETAIL.PROPOSAL_MISMATCH in caught.value.details
    assert world.session.lineage.identity == before


def test_a_discovered_edge_states_whether_the_search_settled_it():
    outcome = discovered()
    assert outcome.edges and all(edge.settled for edge in outcome.edges)


def test_an_edge_in_a_search_state_proposes_nothing_however_its_marks_read():
    from types import SimpleNamespace as ns

    world = World()

    def structure(middle: int) -> ns:
        edge = sd.Edge(sd.Node("Z", None), sd.Node("Y", None), "tail", "arrow", middle, None)
        kept = sd.Edge(sd.Node("X", None), sd.Node("Y", None), "tail", "arrow", 4, None)
        nodes = [ns(variable=v, lag=None) for v in ("X", "Z", "Y")]
        return ns(
            nodes=nodes, edges=[kept, edge], search_incomplete=False, orientation_conflict=False
        )

    # The marks read Z -> Y either way; only the search's definite adjacency makes it a statement.
    settled = world.session.propose_from_discovery(
        structure(4), sources=[world.discovery], ledger=world.ledger
    )
    assert [p.kind for p in settled.proposals] == ["added_parent"]
    open_edge = world.session.propose_from_discovery(
        structure(1), sources=[world.discovery], ledger=world.ledger
    )
    assert open_edge.proposals == ()


def test_a_retained_derivation_must_name_its_target_and_product():
    assert mr._derivation(None) is None
    with pytest.raises(mr.CausalTypeError):
        mr._derivation({"target": {}})
    wire = mr._derivation({"target": {"a": 1}, "product": {"b": 2}})
    assert wire == {"target": {"a": 1}, "product": {"b": 2}}


def test_a_retained_derivation_is_reused_by_a_refit_and_not_by_a_new_parent():
    world = World()
    derivation = world.session.identify("X", "Y")
    assert isinstance(derivation, mr.Derivation) and derivation.identified

    # A refit keeps every premise of the identification, so the derivation is reused: asking for
    # reuse succeeds.
    refit = world.session.refit(
        [
            mc.MechanismRefit.declared_linear(
                "Y",
                intercept=0.0,
                sigma=1.0,
                coefficients={"X": 0.9},
                artifact_id="fit:Y:refit",
                evidence_id=world.fit,
            )
        ],
        derivation=derivation,
        require_derivation_reuse=True,
        ledger=world.ledger,
    )
    assert refit.derivation_reusable

    # The derivation was made for premises the refit left as they were, so it is current. An
    # accepted proposal is an alternative that does not stand for its variable, so the live
    # composition and its derivation are as they were and asking for reuse is admitted; the
    # alternative itself still needs re-identification and says so.
    report = world.session.propose_from_discovery(
        discovered(), sources=[world.discovery], ledger=world.ledger
    )
    accepted = world.session.accept_proposal(
        report.proposals[0],
        [linear("Y", world.fit, {"X": 1.0, "Z": 1.0}, "fit:Y:2")],
        memberships=[mr.EvidenceMembership("fit", [world.fit])],
        derivation=derivation,
        require_derivation_reuse=True,
        ledger=world.ledger,
    )
    assert not accepted.derivation_reusable
    assert accepted.refusals
