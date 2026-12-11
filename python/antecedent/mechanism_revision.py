"""The lifecycle of a composition's mechanisms: versions, reuse, stacking and pooling.

A composed model is not final. A mechanism is refit on new data, specialized to another population
or regime, set beside an alternative structure, merged, superseded or retired. A
:class:`MechanismRevisionSession` keeps every such step as a *version* in a lineage, decides what
each step changes, and says what survives it::

    from antecedent import mechanism_composition as mc
    from antecedent import mechanism_revision as mr

    composition = mc.compose_mechanisms(mechanisms, target_population_id="pop", ...)
    session = mr.introduce(composition)
    report = session.refit([mc.MechanismRefit.declared_linear("Y", ...)], ledger=ledger)
    report.derivation_reusable        # True: same coordinates, only the numbers changed
    session.composition().mean_contrast(contrast)

What this is, and is not:

* **A revision is classified, not trusted.** Every version records its operation and what it
  changed (``statistical_realization``, ``intervention``, ``context``, ``population``,
  ``horizon`` or ``structure``). A derivation of an identification is reused only when its premises
  are unchanged: a refit keeps it, a new population, regime, parent set or latent cause does not,
  and ``require_derivation_reuse=True`` refuses the revision with the changed premise named
  (``mechanism_revision.reuse_*``). A refused revision leaves the session as it was.
* **Evidence has roles.** A revision, a stack and a pooling take :class:`EvidenceMembership`
  declarations (``proposal``, ``fit``, ``selection``, ``validation``) checked against an
  :class:`~antecedent.evidence_ledger.EvidenceLedger`. Validation evidence that overlaps another
  role, or whose overlap the ledger cannot compute, is refused, never read as independent.
* **Stacking** (:meth:`MechanismRevisionSession.stack`) weights alternative compositions by
  held-out predictive density (Yao, Vehtari, Simpson and Gelman 2018) with Bayesian-bootstrap
  weight uncertainty, and answers intervention queries from the weighted mixture. The weights
  describe predictive fit on the retained rows; they are not posterior probabilities of the
  structures. :meth:`StackedMechanismComposition.decide` weights a decision over the structures
  by them and labels the result's ``weight_basis`` as ``predictive_stacking``.
  :meth:`~StackedMechanismComposition.decide_over_arms` draws the evidence of each structure from
  that structure's own composition under each action's interventions, so the caller need not
  supply it; a :class:`~antecedent.ClassPrior` declares how candidates the validation evidence
  cannot tell apart split their weight, and :attr:`~StackedMechanismComposition.declared_structure`
  hands the structures to the routes that read a declared structure.
* **Partial pooling** (:meth:`MechanismRevisionSession.pool`) shrinks a parent mechanism and its
  specializations toward a common mean only under a declared exchangeability and evidence the
  ledger shows to be disjoint; otherwise it refuses.
* **Claims survive or not.** :meth:`MechanismRevisionSession.scene` and
  :meth:`~MechanismRevisionSession.revalidate` classify every claim of an earlier lineage as
  ``still_valid``, ``recompute`` or ``withdrawn`` given what changed and what the ledger now says
  of the evidence under it.

Every refusal is a :class:`MechanismRevisionRefusal` listing every defect found (``refusals``),
each with a registered ``reason_code``, a ``mechanism_revision.*`` or ``mechanism_composition.*``
``detail``, the offending subject and a remedy. Every classification, weight, pooled number,
identity and the artifact is computed in Rust; this module builds the declaration and presents the
result.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._freeze import thaw
from ._refusal import raise_refusal
from ._scientific import ScientificResult
from ._validate import count as _count
from ._validate import finite_number as _number
from ._validate import name as _name
from .errors import CausalTypeError, CausalValueError
from .execution import Execution, resolve_execution
from .inference import ClassPrior, _graph_posterior_class_prior_kwargs
from .joint_distribution import JointDistributionArtifact, ScientificQuantity
from .mechanism_composition import (
    Dependence,
    MeanContrast,
    Mechanism,
    MechanismCompositionRefusal,
    MechanismDeclaration,
    MechanismRefit,
    MechanismUncertainty,
    ParameterTerm,
    PreparedMechanismComposition,
    Quantity,
    _prepared,
)
from .outcomes import outcome_operation

__all__ = [
    "Claim",
    "ClaimStanding",
    "ConsumedRevision",
    "DeclaredStructure",
    "DecisionArm",
    "DecisionState",
    "Derivation",
    "EvidenceMembership",
    "FiniteStackedDistribution",
    "Lineage",
    "MechanismRevisionRefusal",
    "MechanismRevisionSession",
    "MechanismVersion",
    "MembershipFindings",
    "JointBetween",
    "JointMember",
    "JointPooling",
    "JointPosterior",
    "JointWithin",
    "PoolingMember",
    "PoolingRequest",
    "PooledMechanisms",
    "PooledTerm",
    "ProposalReport",
    "ProposedChange",
    "RevisionContext",
    "RevisionExport",
    "RevisionOutcome",
    "RevisionProposal",
    "RevisionReport",
    "RevisionScene",
    "RevisionVerification",
    "StackCandidate",
    "StackedContrastUncertainty",
    "StackedDecisionPrior",
    "StackedEventProbability",
    "StackedMechanismComposition",
    "StackedMixture",
    "StackedQuery",
    "StackValidation",
    "StackWeights",
    "StructuralDecision",
    "TauTreatment",
    "consume_mechanism_revision_artifact",
    "introduce",
]

_ROLES = ("proposal", "fit", "selection", "validation")
_ROUTES = ("graph_identified", "model_conditional")
_EXCHANGEABILITY = ("parent_and_children", "children_around_parent")
_CONTINUITY = ("refuse", "half_count")
_DEPENDENCE = {
    "assumption_free_bound": "assumption_free_upper_bound",
    "declared_independent": "declared_independent_candidates",
}


class MechanismRevisionRefusal(MechanismCompositionRefusal):
    """A typed refusal of the mechanism-revision route.

    A :class:`~antecedent.errors.CausalUnsupportedError` carrying the first defect's registered
    ``reason_code``, namespaced ``detail``, ``offending`` subject and ``remedy``. ``refusals``
    holds **every** defect found, in checker order; :attr:`details` lists their details
    (``mechanism_revision.*`` for the lifecycle, ``mechanism_composition.*`` for the composition
    a revision no longer compiles to).
    """


# --------------------------------------------------------------------------- helpers


def _dumps(value: object) -> str:
    return json.dumps(thaw(value), allow_nan=False, separators=(",", ":"))


def _unwrap(pair: tuple[Any, str | None]) -> Any:
    value, refusal = pair
    raise_refusal(refusal, MechanismRevisionRefusal)
    return value


def _ledger_handle(ledger: Any, *, required: bool = False) -> Any:
    if ledger is None:
        if required:
            raise CausalTypeError("an EvidenceLedger is required")
        return None
    handle = getattr(ledger, "_handle", None)
    if handle is None:
        raise CausalTypeError("ledger must be an EvidenceLedger")
    return handle


def _hex(value: object, what: str) -> str:
    text = _name(value, what)
    return text


def _memberships(memberships: Sequence[EvidenceMembership]) -> list[dict[str, Any]]:
    listed = list(memberships)
    if not all(isinstance(m, EvidenceMembership) for m in listed):
        raise CausalTypeError("memberships must be EvidenceMembership objects")
    return [m.to_wire() for m in listed]


@dataclass(frozen=True)
class Derivation:
    """The identification of an effect under the declared graph of a session's mechanisms.

    It is retained so a later revision is judged against its own premises.

    Obtain one from :meth:`MechanismRevisionSession.identify` and pass it as ``derivation=`` to a
    revision. ``identified`` says whether the declared graph identifies the effect. A revision
    that leaves the premises of the identification as they were (a refit) keeps the derivation
    reusable; one that changes them (a parent added, a context changed) reports what must be
    identified again, or refuses under ``require_derivation_reuse=True``. A derivation made for
    other premises than the session's current ones is refused as not current.
    """

    treatment: str
    outcome: str
    identified: bool
    _wire: Mapping[str, Any]

    @property
    def premises_digest(self) -> str:
        """The digest of the premises of the composition the derivation was made for: its
        mechanisms' contexts, parents and shared latent causes, and its admissions. A revision
        reuses the derivation only while this is the digest of the session's current premises."""
        return str(self._wire["premises"])

    def to_wire(self) -> dict[str, Any]:
        return {key: self._wire[key] for key in ("target", "product", "premises")}


def _derivation(derivation: Derivation | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if derivation is None:
        return None
    if isinstance(derivation, Derivation):
        return derivation.to_wire()
    if (
        not isinstance(derivation, Mapping)
        or not {"target", "product"} <= set(derivation)
        or not all(isinstance(derivation[key], Mapping) for key in ("target", "product"))
    ):
        raise CausalTypeError(
            "derivation must be a Derivation from MechanismRevisionSession.identify"
        )
    wire: dict[str, Any] = {
        "target": dict(derivation["target"]),
        "product": dict(derivation["product"]),
    }
    if "premises" in derivation:
        wire["premises"] = str(derivation["premises"])
    return wire


def _options(
    memberships: Sequence[EvidenceMembership],
    require_derivation_reuse: bool,
    derivation: Derivation | Mapping[str, Any] | None = None,
) -> str:
    wire: dict[str, Any] = {
        "memberships": _memberships(memberships),
        "require_derivation_reuse": bool(require_derivation_reuse),
    }
    retained = _derivation(derivation)
    if retained is not None:
        wire["derivation"] = retained
    return _dumps(wire)


def _interventions(interventions: Mapping[str, float] | None) -> str:
    return _dumps(
        {
            "interventions": [
                [_name(v, "variable"), _number(x, "intervention value")]
                for v, x in (interventions or {}).items()
            ]
        }
    )


def _finite_interventions(
    interventions: Mapping[str, str] | None, key: str = "interventions"
) -> str:
    return _dumps({key: [[_name(v, "variable"), str(x)] for v, x in (interventions or {}).items()]})


# --------------------------------------------------------------------------- declarations


@dataclass(frozen=True, slots=True)
class EvidenceMembership:
    """The ledger sources one role of a revision rests on.

    ``role`` is ``"proposal"`` (what suggested the revision), ``"fit"`` (what the numbers were
    estimated on), ``"selection"`` (what chose among alternatives) or ``"validation"`` (what
    judged them). ``sources`` are ledger source identities (64 hex characters).
    ``declared_reuse=True`` says that sharing evidence with another role is deliberate; undeclared
    sharing is refused. Validation evidence is never allowed to overlap another role, declared or
    not.
    """

    role: str
    sources: tuple[str, ...]
    declared_reuse: bool = False

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise CausalValueError(f"role must be one of {', '.join(_ROLES)}; got {self.role!r}")
        object.__setattr__(self, "sources", tuple(_hex(s, "source") for s in self.sources))

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "role": self.role,
            "sources": list(self.sources),
            "declared_reuse": bool(self.declared_reuse),
        }


@dataclass(frozen=True, slots=True)
class RevisionContext:
    """The population and regime a specialization is for."""

    population_id: str
    regime_id: str = "observational"

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "population_id": _name(self.population_id, "population_id"),
            "regime_id": _name(self.regime_id, "regime_id"),
        }


@dataclass(frozen=True, slots=True)
class Claim:
    """A claim that rests on a lineage, kept to be re-examined after a revision.

    ``route`` is ``"graph_identified"`` (an identification derived from the graph, valid while
    its premises are unchanged) or ``"model_conditional"`` (a number that holds under particular
    versions of mechanisms, ``versions``). ``identity`` and ``quantity`` are 64-hex digests.
    Build one with :meth:`graph_identified` or :meth:`model_conditional`, or take it from
    :meth:`StackedMechanismComposition.claim` or :meth:`PooledMechanisms.claim`. A claim made by
    :meth:`MechanismRevisionSession.claim_from_derivation` reads its route from the identification
    and carries the identity of the ``derivation`` it rests on, so a change to that derivation
    reaches it.
    """

    key: str
    route: str
    identity: str
    quantity: str
    versions: tuple[str, ...] = ()
    derivation: str | None = None

    def __post_init__(self) -> None:
        if self.route not in _ROUTES:
            raise CausalValueError(f"route must be one of {', '.join(_ROUTES)}")

    @classmethod
    def graph_identified(cls, key: str, *, identity: str, quantity: str) -> Claim:
        """A claim resting on a graph-derived identification."""
        return cls(key, "graph_identified", identity, quantity)

    @classmethod
    def model_conditional(
        cls, key: str, *, identity: str, quantity: str, versions: Sequence[str]
    ) -> Claim:
        """A claim holding under the listed mechanism versions."""
        return cls(key, "model_conditional", identity, quantity, tuple(versions))

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "key": _name(self.key, "key"),
            "route": self.route,
            "identity": _hex(self.identity, "identity"),
            "quantity": _hex(self.quantity, "quantity"),
            "versions": list(self.versions),
            "derivation": None if self.derivation is None else _hex(self.derivation, "derivation"),
        }


def _claim_of(text: str) -> Claim:
    wire = json.loads(text)
    return Claim(
        key=wire["key"],
        route=wire["route"],
        identity=wire["identity"],
        quantity=wire["quantity"],
        versions=tuple(wire["versions"]),
        derivation=wire.get("derivation"),
    )


# --------------------------------------------------------------------------- results: lineage


@dataclass(frozen=True, slots=True)
class MechanismVersion:
    """One version of one mechanism.

    ``operation`` is how it came to be (``introduce``, ``refit``, ``specialize``,
    ``add_alternative``, ``merge``, ``supersede`` or ``retire``) and ``status`` whether it is
    ``live`` or no longer; ``parents`` are the versions it derives from.
    """

    id: str
    variable: str
    population_id: str
    regime_id: str
    operation: str
    status: str
    parents: tuple[str, ...]
    artifact_id: str
    evidence_id: str


@dataclass(frozen=True, slots=True)
class Lineage:
    """The versions of a session, in the order they were made, and their identity."""

    identity: str
    versions: tuple[MechanismVersion, ...]

    def __len__(self) -> int:
        return len(self.versions)

    def version(self, version_id: str) -> MechanismVersion:
        """The version named ``version_id``."""
        for version in self.versions:
            if version.id == version_id:
                return version
        raise CausalValueError(f"no version {version_id!r} in the lineage")

    def live(self, variable: str | None = None) -> tuple[MechanismVersion, ...]:
        """The live versions, of ``variable`` when given."""
        return tuple(
            v
            for v in self.versions
            if v.status == "live" and (variable is None or v.variable == variable)
        )


def _lineage(wire: Mapping[str, Any]) -> Lineage:
    return Lineage(
        identity=wire["identity"],
        versions=tuple(
            MechanismVersion(
                id=v["id"],
                variable=v["variable"],
                population_id=v["population_id"],
                regime_id=v["regime_id"],
                operation=v["operation"],
                status=v["status"],
                parents=tuple(v["parents"]),
                artifact_id=v["artifact_id"],
                evidence_id=v["evidence_id"],
            )
            for v in wire["versions"]
        ),
    )


@dataclass(frozen=True, slots=True)
class MembershipFindings:
    """What the membership check found, as data.

    ``declared_reuse`` lists the evidence two roles deliberately share, ``retired_sources`` the
    sources the ledger has since retired, and ``unresolved`` the overlaps still open, each with
    the refusal that names it (``kind`` and ``refusal``).
    """

    declared_reuse: tuple[Mapping[str, Any], ...]
    retired_sources: tuple[Mapping[str, Any], ...]
    unresolved: tuple[Mapping[str, Any], ...]


def _findings(wire: Mapping[str, Any]) -> MembershipFindings:
    return MembershipFindings(
        declared_reuse=tuple(wire["declared_reuse"]),
        retired_sources=tuple(wire["retired_sources"]),
        unresolved=tuple(wire["unresolved"]),
    )


@dataclass(frozen=True, slots=True)
class RevisionOutcome:
    """What one revision step did.

    ``classes`` is what it changed; ``statistical_realization_only`` is true when only numbers
    changed; ``requires_reidentification`` says an identification must be derived again.
    ``reusable`` is whether the earlier derivation still holds and ``obligations`` what must be
    shown when it does not (each ``kind`` has a ``mechanism_revision.reuse_*`` detail).
    ``unresolved`` lists open issues, each with its refusal, and ``settled`` is true when none is
    left. ``memberships`` holds the evidence findings when memberships were declared.
    """

    version: str | None
    classes: tuple[str, ...]
    statistical_realization_only: bool
    requires_reidentification: bool
    reusable: bool
    obligations: tuple[Mapping[str, Any], ...]
    unresolved: tuple[Mapping[str, Any], ...]
    memberships: MembershipFindings | None
    settled: bool


@dataclass(repr=False, frozen=True, slots=True)
class RevisionReport(ScientificResult):
    """The outcome of one revision: a step for each version made, and what is left open.

    ``versions`` are the new version identities. ``derivation_reusable`` is true when every step
    kept the premises of the identification derivation; ``settled`` when nothing is unresolved.
    ``refusals`` lists the open obligations as refusals (empty when settled) without refusing the
    revision; ask for ``require_derivation_reuse=True`` to refuse instead.
    """

    outcomes: tuple[RevisionOutcome, ...]
    versions: tuple[str, ...]
    derivation_reusable: bool
    settled: bool
    refusals: tuple[Mapping[str, Any], ...]


def _report(text: str) -> RevisionReport:
    wire = json.loads(text)
    return RevisionReport(
        outcomes=tuple(
            RevisionOutcome(
                version=o["version"],
                classes=tuple(o["classes"]),
                statistical_realization_only=bool(o["statistical_realization_only"]),
                requires_reidentification=bool(o["requires_reidentification"]),
                reusable=bool(o["reusable"]),
                obligations=tuple(o["obligations"]),
                unresolved=tuple(o["unresolved"]),
                memberships=None if o["memberships"] is None else _findings(o["memberships"]),
                settled=bool(o["settled"]),
            )
            for o in wire["outcomes"]
        ),
        versions=tuple(wire["versions"]),
        derivation_reusable=bool(wire["derivation_reusable"]),
        settled=bool(wire["settled"]),
        refusals=tuple(wire["refusals"]),
    )


# --------------------------------------------------------------------------- proposals


@dataclass(frozen=True, slots=True)
class ProposedChange:
    """One revised mechanism of a proposal.

    ``variable`` is the output, ``from_version`` the live version the proposal departs from,
    ``parents`` the proposed parent variables in canonical order and ``latent_causes`` the shared
    latent causes. ``classes`` is what the revision would change and ``obligations`` what it owes
    before an identification derivation made for the earlier mechanism could be reused.
    """

    variable: str
    from_version: str
    parents: tuple[str, ...]
    latent_causes: tuple[Mapping[str, Any], ...]
    classes: tuple[str, ...]
    requires_reidentification: bool
    obligations: tuple[Mapping[str, Any], ...]
    mechanism: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RevisionProposal:
    """A candidate revision of the live mechanisms found by a discovery. It has no standing.

    ``kind`` is ``added_parent``, ``removed_parent``, ``reversed_orientation`` or
    ``latent_cause``. ``equivalent`` lists the proposals that orient the same undirected edge, the
    members of one equivalence class (pick none, one or fit each; the discovery chose none).
    ``prior_discovery_passes`` counts the passes over these observations before this one: a
    proposal read after such a pass carries no interval claim. ``context`` is the population the
    discovery ran in when it is not the lineage's (the proposal is then a specialization).
    ``class_verdict`` says whether the orientation the proposal gives an undirected edge keeps the
    discovered equivalence class: ``"member"``, ``"outside"`` (the proposal departs from the
    class) or ``"undecided"`` (the class could not be decided on); ``None`` when the proposal
    orients no edge that is undirected in the class.

    A proposal becomes a version only through
    :meth:`MechanismRevisionSession.accept_proposal`, with mechanisms fitted for it. It earns
    standing only as a stacking weight on validation rows that no earlier step of the lineage
    used in any role.
    """

    id: str
    kind: str
    changes: tuple[ProposedChange, ...]
    context: Mapping[str, str] | None
    sources: tuple[str, ...]
    prior_discovery_passes: int
    equivalent: tuple[str, ...]
    obligations: tuple[Mapping[str, Any], ...]
    class_verdict: str | None
    _index: int = field(repr=False, compare=False, default=0)
    _handle: Any = field(repr=False, compare=False, default=None)


@dataclass(repr=False, frozen=True, slots=True)
class ProposalReport(ScientificResult):
    """What a discovered structure proposes about the live mechanisms, and what it leaves open.

    ``proposals`` are in canonical order. ``unchanged`` are the searched variables whose live
    parents the structure confirms, ``not_searched`` the live variables the search did not cover
    (nothing is said about their edges) and ``unresolved`` the edges that settle nothing (a
    circle endpoint, a conflict, an unsettled adjacency, an absence an incomplete search cannot
    establish), each with its refusal. Nothing is dropped.
    """

    proposals: tuple[RevisionProposal, ...]
    unchanged: tuple[str, ...]
    not_searched: tuple[str, ...]
    unresolved: tuple[Mapping[str, Any], ...]
    identity: str
    _handle: Any = field(repr=False, compare=False, default=None)


def _mark_of(mark: str) -> str:
    if mark not in ("tail", "arrow", "circle", "conflict"):
        raise CausalValueError(f"unknown edge mark {mark!r}")
    return mark


def _node_wire(node: Any, mark: str) -> dict[str, Any]:
    return {
        "variable_id": _name(node.variable, "variable"),
        "lag": 0 if node.lag is None else int(node.lag),
        "mark": _mark_of(mark),
    }


def _structure_wire(structure: Any, population_id: str | None) -> dict[str, Any]:
    """A discovered structure (:class:`~antecedent.selective_discovery.Outcome`) as the neutral
    form proposals read: the variables searched, the marked edges and the search's flags."""
    try:
        nodes = tuple(structure.nodes)
        edges = tuple(structure.edges)
        incomplete = bool(structure.search_incomplete)
        conflict = bool(structure.orientation_conflict)
    except AttributeError as error:
        raise CausalTypeError("structure must be a selective_discovery.Outcome") from error
    return {
        "variables": sorted({_name(node.variable, "variable") for node in nodes}),
        "edges": [
            {
                "a": _node_wire(edge.a, edge.at_a),
                "b": _node_wire(edge.b, edge.at_b),
                # A definite adjacency is the search's own statement; an edge in a search state is
                # unresolved however its marks read.
                "settled": bool(edge.settled),
            }
            for edge in edges
        ],
        "search_incomplete": incomplete,
        "orientation_conflict": conflict,
        "population_id": None if population_id is None else _name(population_id, "population_id"),
    }


def _change_of(wire: Mapping[str, Any]) -> ProposedChange:
    proposed = wire["proposed"]
    return ProposedChange(
        variable=wire["variable_id"],
        from_version=wire["from"],
        parents=tuple(p["variable_id"] for p in proposed["parents"]),
        latent_causes=tuple(proposed["latent_causes"]),
        classes=tuple(wire["classes"]),
        requires_reidentification=bool(wire["requires_reidentification"]),
        obligations=tuple(wire["obligations"]),
        mechanism=proposed,
    )


def _proposals(handle: Any) -> ProposalReport:
    wire = json.loads(handle.json())
    return ProposalReport(
        proposals=tuple(
            RevisionProposal(
                id=p["id"],
                kind=p["kind"],
                changes=tuple(_change_of(c) for c in p["changes"]),
                context=p["context"],
                sources=tuple(p["sources"]),
                prior_discovery_passes=int(p["prior_discovery_passes"]),
                equivalent=tuple(p["equivalent"]),
                obligations=tuple(p["obligations"]),
                class_verdict=p["class_verdict"],
                _index=index,
                _handle=handle,
            )
            for index, p in enumerate(wire["proposals"])
        ),
        unchanged=tuple(wire["unchanged"]),
        not_searched=tuple(wire["not_searched"]),
        unresolved=tuple(wire["unresolved"]),
        identity=wire["identity"],
        _handle=handle,
    )


# --------------------------------------------------------------------------- results: claims


@dataclass(frozen=True, slots=True)
class RevisionScene:
    """A lineage and the claims resting on it, kept to be compared with a later one."""

    keys: tuple[str, ...]
    _handle: Any = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ClaimStanding:
    """One claim's class after a revision.

    ``standing`` is ``still_valid``, ``recompute`` (the claim may be re-derived under the new
    premises) or ``withdrawn`` (evidence under it was retired). ``reasons`` lists why, each with
    its ``reason`` and whether it is a ``withdrawal``.
    """

    key: str
    standing: str
    reasons: tuple[Mapping[str, Any], ...]

    @property
    def valid(self) -> bool:
        """Whether the claim is still valid."""
        return self.standing == "still_valid"


@dataclass(repr=False, frozen=True, slots=True)
class RevisionVerification(ScientificResult):
    """The class of every claim of a scene against an earlier one.

    ``removed`` lists claims of the earlier scene the later one no longer holds.
    """

    identity: str
    claims: tuple[ClaimStanding, ...]
    removed: tuple[str, ...]
    _handle: Any = field(repr=False, compare=False)

    def standing(self, key: str) -> ClaimStanding:
        """The class of claim ``key``."""
        for claim in self.claims:
            if claim.key == key:
                return claim
        raise CausalValueError(f"no claim {key!r} in this verification")

    def require_valid(self, key: str) -> None:
        """Raise unless claim ``key`` is still valid.

        Raises:
            MechanismRevisionRefusal: ``mechanism_revision.claim_not_valid``, naming the reasons.
        """
        raise_refusal(self._handle.require_valid(_name(key, "key")), MechanismRevisionRefusal)


# --------------------------------------------------------------------------- stacking


@dataclass(frozen=True, slots=True)
class StackCandidate:
    """One alternative composition of a stack.

    ``version`` is the mechanism version that distinguishes it, as the lineage records it; it
    lets the stack's claims name the versions they depend on.
    """

    label: str
    composition: PreparedMechanismComposition
    version: str | None = None


@dataclass(frozen=True, slots=True)
class StackValidation:
    """The held-out rows a stack is scored on, whose ledger sources are the validation role.

    Build one with :meth:`gaussian` (columns of reals, for linear-Gaussian compositions) or
    :meth:`finite` (columns of level names, for finite compositions).
    """

    family: str
    variables: tuple[str, ...]
    columns: tuple[tuple[Any, ...], ...]
    regimes: tuple[tuple[tuple[str, Any], ...], ...] | None = None

    @classmethod
    def gaussian(
        cls,
        table: Mapping[str, Sequence[float]],
        *,
        regimes: Sequence[Mapping[str, float]] | None = None,
    ) -> StackValidation:
        """Real-valued rows, one equal-length column per variable.

        ``regimes`` makes the rows interventional: one mapping per row of the variables fixed in
        that row and the values they were fixed at (an empty mapping is an observational row).
        A row then contributes the density of its other variables under that intervention, and
        the value recorded for a fixed variable is not scored. Without ``regimes`` every row is
        observational. A regime is never assumed.
        """
        return cls(
            "linear_gaussian",
            tuple(_name(v, "variable") for v in table),
            tuple(
                tuple(_number(x, "validation value") for x in np.asarray(column).tolist())
                for column in table.values()
            ),
            None
            if regimes is None
            else tuple(
                tuple((_name(v, "variable"), _number(x, "regime value")) for v, x in r.items())
                for r in regimes
            ),
        )

    @classmethod
    def finite(
        cls,
        table: Mapping[str, Sequence[str]],
        *,
        regimes: Sequence[Mapping[str, str]] | None = None,
    ) -> StackValidation:
        """Level-valued rows, one equal-length column per variable.

        ``regimes`` makes the rows interventional as for :meth:`gaussian`, with the level each
        fixed variable was set to.
        """
        return cls(
            "finite",
            tuple(_name(v, "variable") for v in table),
            tuple(tuple(str(x) for x in column) for column in table.values()),
            None
            if regimes is None
            else tuple(
                tuple((_name(v, "variable"), str(x)) for v, x in r.items()) for r in regimes
            ),
        )

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        regimes = (
            {}
            if self.regimes is None
            else {"regimes": [[[v, x] for v, x in regime] for regime in self.regimes]}
        )
        if self.family == "linear_gaussian":
            return {
                "family": self.family,
                "variables": list(self.variables),
                "columns": [list(c) for c in self.columns],
                **regimes,
            }
        n = len(self.columns[0]) if self.columns else 0
        if any(len(c) != n for c in self.columns):
            raise CausalValueError("validation columns must have equal length")
        return {
            "family": self.family,
            "variables": list(self.variables),
            "rows": [[c[i] for c in self.columns] for i in range(n)],
            **regimes,
        }


@dataclass(frozen=True, slots=True)
class StackWeights:
    """Stacking weights and their uncertainty.

    ``weights`` are in candidate order and sum to one. ``objective``, ``iterations`` and
    ``converged`` describe the stacking fit and ``candidate_scores`` each candidate's held-out
    log score. ``bootstrap`` holds the Bayesian-bootstrap replicates (``replicates`` x
    ``candidates`` ``weights``, their ``mean``, ``std_dev`` and ``quantiles``) when replicates
    were requested, else ``None``.
    """

    labels: tuple[str, ...]
    weights: tuple[float, ...]
    objective: float | None
    iterations: int | None
    converged: bool | None
    candidate_scores: tuple[float, ...]
    bootstrap: Mapping[str, Any] | None

    def of(self, label: str) -> float:
        """The weight of candidate ``label``."""
        return self.weights[self.labels.index(label)]


@dataclass(frozen=True, slots=True)
class StackedContrastUncertainty:
    """A stacked contrast with its variance over parameter and weight uncertainty.

    ``within_variance`` is the candidates' own parameter variance combined under ``dependence``;
    ``weight_variance`` is the variance from the weights. ``variance`` is their sum. It is a
    variance, not an interval, and carries no coverage claim.
    """

    point: float
    within_variance: float
    weight_variance: float
    variance: float
    standard_error: float
    replicates: int
    dependence: str
    candidate_points: tuple[float, ...]
    candidate_variances: tuple[float, ...]
    method: str


@dataclass(frozen=True, slots=True)
class StackedMixture:
    """The stacked law of an outcome: a mixture of normals, one component per candidate."""

    components: tuple[Mapping[str, float], ...]
    mean: float
    variance: float


@dataclass(frozen=True, slots=True)
class FiniteStackedDistribution:
    """The exact stacked distribution of a finite outcome and each candidate's own."""

    levels: tuple[str, ...]
    probabilities: tuple[float, ...]
    weight_variance: tuple[float, ...]
    candidate_probabilities: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class StackedEventProbability:
    """The exact stacked probability of a finite event with the variance the weights add."""

    point: float
    weight_variance: float
    weight_standard_error: float
    candidates: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StackedQuery:
    """What is asked of a stack when it is sealed into an artifact.

    Build one with the class methods; each mirrors the query method of the same name on
    :class:`StackedMechanismComposition`.
    """

    wire: Mapping[str, Any]

    @staticmethod
    def _arms(contrast: MeanContrast) -> list[list[Any]]:
        return [[w, [[v, x] for v, x in interventions]] for w, interventions in contrast.arms]

    @classmethod
    def mixture_mean_contrast(cls, contrast: MeanContrast) -> StackedQuery:
        """The stacked contrast of interventional means."""
        return cls(
            {"mixture_mean_contrast": {"outcome": contrast.outcome, "arms": cls._arms(contrast)}}
        )

    @classmethod
    def mean_contrast_uncertainty(
        cls, contrast: MeanContrast, dependence: str = "assumption_free_bound"
    ) -> StackedQuery:
        """The stacked contrast with its total variance."""
        return cls(
            {
                "mean_contrast_uncertainty": {
                    "outcome": contrast.outcome,
                    "arms": cls._arms(contrast),
                    "dependence": _DEPENDENCE[_dependence(dependence)],
                }
            }
        )

    @classmethod
    def contrast_interval(cls, contrast: MeanContrast, level: float = 0.95) -> StackedQuery:
        """The equal-tailed interval of the model-averaged contrast."""
        return cls(
            {
                "contrast_interval": {
                    "outcome": contrast.outcome,
                    "arms": cls._arms(contrast),
                    "level": _number(level, "level"),
                }
            }
        )

    @classmethod
    def outcome_interval(
        cls, interventions: Mapping[str, float], outcome: str, level: float = 0.95
    ) -> StackedQuery:
        """The equal-tailed interval of the stacked outcome law."""
        return cls(
            {
                "outcome_interval": {
                    "interventions": [[v, _number(x, "value")] for v, x in interventions.items()],
                    "outcome": _name(outcome, "outcome"),
                    "level": _number(level, "level"),
                }
            }
        )

    @classmethod
    def finite_outcome_distribution(
        cls, interventions: Mapping[str, str], outcome: str
    ) -> StackedQuery:
        """The exact stacked distribution of a finite outcome."""
        return cls(
            {
                "finite_outcome_distribution": {
                    "interventions": [[v, str(x)] for v, x in interventions.items()],
                    "outcome": _name(outcome, "outcome"),
                }
            }
        )

    @classmethod
    def event_probability(
        cls, interventions: Mapping[str, str], event: Mapping[str, str]
    ) -> StackedQuery:
        """The exact stacked probability of a finite event."""
        return cls(
            {
                "event_probability": {
                    "interventions": [[v, str(x)] for v, x in interventions.items()],
                    "event": [[v, str(x)] for v, x in event.items()],
                }
            }
        )

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return dict(self.wire)


def _dependence(dependence: str) -> str:
    if dependence not in _DEPENDENCE:
        raise CausalValueError(f"dependence must be one of {', '.join(_DEPENDENCE)}")
    return dependence


@dataclass(frozen=True, slots=True)
class StructuralDecision:
    """A decision over the structures of a stack, each weighted by its stacking weight.

    ``weight_basis`` is ``"predictive_stacking"``: the weights are the shares of a predictive
    mixture fitted on validation evidence, never posterior probabilities or probabilities that a
    structure is true. ``atoms`` has one entry per candidate (``id``, ``probability`` = its
    stacking weight, ``status`` and, when evaluated, the value of each action). ``actions`` has the weighted value of every action
    (``weighted_value``, ``per_atom``, ``range``, ``mass_where_best``). ``verdict`` is the
    structural verdict (``kind`` such as ``invariant_best``, ``bayes_choice`` or
    ``report_only``, with ``action`` and ``leaders``). ``class_measure_assumption`` names the
    assumption of the declared class measure that split the weight of candidates the validation
    evidence cannot tell apart, or is ``None`` when none was declared.
    """

    contract_identity: str
    policy: str
    atoms: tuple[Mapping[str, Any], ...]
    actions: tuple[Mapping[str, Any], ...]
    unidentified_mass: float | None
    unevaluated_mass: float | None
    evaluated_mass: float | None
    verdict: Mapping[str, Any]
    weight_basis: str = "predictive_stacking"
    class_measure_assumption: str | None = None


@dataclass(frozen=True, slots=True)
class DecisionArm:
    """One action of a decision over a stack: the regime its outcome column is read under and
    the hard interventions that realize it.

    ``regime_id`` is the regime the decision contract names for the outcome under this action
    and ``interventions`` maps each intervened variable to its value.
    """

    regime_id: str
    interventions: Mapping[str, float]

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "regime_id": _name(self.regime_id, "regime_id"),
            "interventions": [
                [_name(v, "variable"), _number(x, "intervention value")]
                for v, x in self.interventions.items()
            ],
        }


@dataclass(frozen=True, slots=True)
class DeclaredStructure:
    """The structures of a stack as the declared structure the structural routes read.

    There is one graph per candidate (a DAG of the candidate's edges, an ADMG when it declares
    shared latent causes), weighted by the stacking weights. ``identity`` commits to the graphs
    and the weights, never to the labels. Pass it as ``graph=`` to a route that reads a declared
    structure, such as :func:`antecedent.events.prepare` for an excitation question. The weights
    are a predictive mixture, not posterior probabilities of the structures.
    """

    labels: tuple[str, ...]
    weights: tuple[float, ...]
    identity: str
    _handle: Any = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class RevisionExport:
    """A sealed lineage-premised result: the artifact and the premises digest.

    A consumer that retains ``premises_digest`` independently refuses a consistently resealed
    edit.
    """

    artifact: bytes
    premises_digest: str


@dataclass(frozen=True, slots=True)
class DecisionState:
    """The one scalar a decision reads from each structure of a stack.

    Build one with :meth:`mean_contrast` (a contrast of interventional means of a linear-Gaussian
    stack) or :meth:`event_probability` (the probability of a conjunction of levels of a finite
    stack under hard interventions, a value in ``[0, 1]``).
    """

    wire: Mapping[str, Any]

    @classmethod
    def mean_contrast(
        cls, contrast: MeanContrast, *, uncertainty: str = "point_only"
    ) -> DecisionState:
        """A mean contrast.

        ``uncertainty`` is ``"point_only"`` (the contrast at the fitted parameters, one value per
        structure) or ``"declared_parameter_law"`` (normal draws around it with the first-order
        variance of each candidate's declared parameter law; a candidate with none is refused).
        """
        if uncertainty not in ("point_only", "declared_parameter_law"):
            raise CausalValueError("uncertainty must be point_only or declared_parameter_law")
        return cls(
            {
                "kind": "mean_contrast",
                "contrast": contrast.to_wire(),
                "uncertainty": uncertainty,
            }
        )

    @classmethod
    def event_probability(
        cls, event: Mapping[str, str], interventions: Mapping[str, str] | None = None
    ) -> DecisionState:
        """The probability of ``event`` under ``do(interventions)``."""
        return cls(
            {
                "kind": "event_probability",
                "interventions": [
                    [_name(v, "variable"), str(x)] for v, x in (interventions or {}).items()
                ],
                "event": [[_name(v, "variable"), str(x)] for v, x in event.items()],
            }
        )

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return dict(self.wire)


def _class_measure(class_prior: ClassPrior | None) -> dict[str, Any] | None:
    """A declared class measure over indistinguishable candidates as the native layer reads it:
    uniform under a named assumption, or keyed by the candidates' class keys."""
    if class_prior is None:
        return None
    if not isinstance(class_prior, ClassPrior):
        raise CausalTypeError("class_prior must be a ClassPrior")
    try:
        return dict(_graph_posterior_class_prior_kwargs(class_prior)["class_prior"])
    except ValueError as error:
        raise CausalValueError(str(error)) from error


def _arms(arms: Sequence[DecisionArm]) -> str:
    listed = list(arms)
    if not listed or not all(isinstance(a, DecisionArm) for a in listed):
        raise CausalTypeError("arms must be a non-empty sequence of DecisionArm")
    return _dumps([a.to_wire() for a in listed])


def _outcome_quantity(outcome: ScientificQuantity | Quantity) -> str:
    if isinstance(outcome, ScientificQuantity):
        return _dumps(outcome._wire())
    if isinstance(outcome, Quantity):
        return _dumps(outcome.to_wire())
    raise CausalTypeError("outcome must be a ScientificQuantity or a mechanism Quantity")


def _prior_config(weights: str | int, draws_per_structure: int) -> str:
    if isinstance(weights, bool) or not (
        weights in ("point", "replicate_mean") or isinstance(weights, int)
    ):
        raise CausalValueError("weights is 'point', 'replicate_mean' or a replicate index")
    return _dumps(
        {
            "weights": weights,
            "draws_per_structure": _count(
                draws_per_structure,
                "draws_per_structure",
                minimum=1,
                maximum=2**64 - 1,
                reason_code="invalid_argument",
            ),
        }
    )


@dataclass(frozen=True, slots=True)
class StackedDecisionPrior:
    """The structures of a stack as a belief over a decision state.

    ``states[k]`` holds the draws of the state under structure ``labels[k]`` and each row carries
    mass ``weights[k] / draws_per_structure``. The weights are a predictive mixture fitted on
    validation evidence, not posterior probabilities of the structures. ``identity`` is the
    ``prior_id`` the signal of every candidate study must name.
    """

    labels: tuple[str, ...]
    weights: tuple[float, ...]
    draws_per_structure: int
    states: tuple[tuple[float, ...], ...]
    identity: str

    def state_prior(self) -> Any:
        """This belief as a :class:`antecedent.design.StatePrior` for a design decision."""
        from .design import StatePrior

        return StatePrior.from_stack(self)


def _decision_prior(wire: Mapping[str, Any]) -> StackedDecisionPrior:
    return StackedDecisionPrior(
        labels=tuple(wire["labels"]),
        weights=tuple(float(w) for w in wire["weights"]),
        draws_per_structure=int(wire["draws_per_structure"]),
        states=tuple(tuple(float(x) for x in row) for row in wire["states"]),
        identity=wire["identity"],
    )


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class StackedMechanismComposition(ScientificResult):
    """A predictive mixture of alternative compositions, weighted on retained validation rows.

    Every query is the weighted combination of the candidates' own answers, computed in Rust; the
    weights are those of :attr:`weights`. Queries return an
    :class:`~antecedent.outcomes.Outcome` that refuses with the reason the answer is unavailable.

    :meth:`decision_prior` reads the structures as a belief over one scalar decision state. The
    value of a candidate study over that belief is the design engine's: build the decision with
    ``prior=design.StatePrior.from_stack(stack.decision_prior(state))`` and call
    :func:`antecedent.design.evsi` or :func:`antecedent.design.rank_designs`, which apply the
    same source-overlap, cost-unit and signal checks as for any other prior.
    """

    labels: tuple[str, ...]
    weights: StackWeights
    memberships: MembershipFindings
    _handle: Any = field(repr=False, compare=False)

    @outcome_operation
    def mixture_mean_contrast(self, contrast: MeanContrast) -> float:
        """``sum_k w_k c_k`` over the candidates' contrasts of interventional means."""
        return float(_unwrap(self._handle.mixture_mean_contrast(_dumps(contrast.to_wire()))))

    @outcome_operation
    def mean_contrast_uncertainty(
        self, contrast: MeanContrast, dependence: str = "assumption_free_bound"
    ) -> StackedContrastUncertainty:
        """The stacked contrast with its variance over parameter and weight uncertainty.

        ``dependence`` is how the candidates' parameter variances combine:
        ``"assumption_free_bound"`` (an upper bound that assumes nothing about their dependence)
        or ``"declared_independent"`` (independent candidates, which the analyst owns).
        """
        wire = json.loads(
            _unwrap(
                self._handle.mean_contrast_uncertainty(
                    _dumps(contrast.to_wire()), _dependence(dependence)
                )
            )
        )
        return StackedContrastUncertainty(
            point=float(wire["point"]),
            within_variance=float(wire["within_variance"]),
            weight_variance=float(wire["weight_variance"]),
            variance=float(wire["variance"]),
            standard_error=float(wire["standard_error"]),
            replicates=int(wire["replicates"]),
            dependence=str(wire["dependence"]),
            candidate_points=tuple(float(v) for v in wire["candidate_points"]),
            candidate_variances=tuple(float(v) for v in wire["candidate_variances"]),
            method=str(wire["method"]),
        )

    @outcome_operation
    def contrast_interval(self, contrast: MeanContrast, level: float = 0.95) -> tuple[float, float]:
        """The equal-tailed interval of the model-averaged contrast at ``level``."""
        lower, upper = _unwrap(
            self._handle.contrast_interval(_dumps(contrast.to_wire()), _number(level, "level"))
        )
        return float(lower), float(upper)

    @outcome_operation
    def outcome_interval(
        self, outcome: str, interventions: Mapping[str, float] | None = None, level: float = 0.95
    ) -> tuple[float, float]:
        """The equal-tailed interval of the stacked law of ``outcome`` under ``do(interventions)``."""
        lower, upper = _unwrap(
            self._handle.outcome_interval(
                _interventions(interventions), _name(outcome, "outcome"), _number(level, "level")
            )
        )
        return float(lower), float(upper)

    @outcome_operation
    def outcome_mixture(
        self, outcome: str, interventions: Mapping[str, float] | None = None
    ) -> StackedMixture:
        """The stacked law of ``outcome`` under ``do(interventions)`` as a mixture of normals."""
        wire = json.loads(
            _unwrap(
                self._handle.outcome_mixture(
                    _interventions(interventions), _name(outcome, "outcome")
                )
            )
        )
        return StackedMixture(
            components=tuple(
                {k: float(v) for k, v in component.items()} for component in wire["components"]
            ),
            mean=float(wire["mean"]),
            variance=float(wire["variance"]),
        )

    @outcome_operation
    def sample(
        self,
        interventions: Mapping[str, float] | None = None,
        *,
        n_rows: int,
        execution: Execution | None = None,
    ) -> dict[str, np.ndarray]:
        """Draw ``n_rows`` units from the stacked law under ``do(interventions)``.

        Each unit is drawn from one candidate chosen with the stacking weights. The seed of
        ``execution`` fixes the table.
        """
        execution = resolve_execution(execution)
        variables, columns = _unwrap(
            self._handle.sample(
                _interventions(interventions),
                _count(
                    n_rows, "n_rows", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"
                ),
                execution.seed,
                cancel=execution.cancel,
            )
        )
        return {
            name: np.asarray(column, dtype=np.float64)
            for name, column in zip(variables, columns, strict=True)
        }

    @outcome_operation
    def outcome_distribution(
        self,
        outcome: str,
        interventions: Mapping[str, str] | None = None,
        *,
        execution: Execution | None = None,
    ) -> FiniteStackedDistribution:
        """The exact stacked distribution of a finite ``outcome`` under ``do(interventions)``."""
        execution = resolve_execution(execution)
        wire = json.loads(
            _unwrap(
                self._handle.outcome_distribution(
                    _finite_interventions(interventions),
                    _name(outcome, "outcome"),
                    cancel=execution.cancel,
                )
            )
        )
        return FiniteStackedDistribution(
            levels=tuple(wire["levels"]),
            probabilities=tuple(float(p) for p in wire["probabilities"]),
            weight_variance=tuple(float(v) for v in wire["weight_variance"]),
            candidate_probabilities=tuple(
                tuple(float(p) for p in row) for row in wire["candidate_probabilities"]
            ),
        )

    @outcome_operation
    def event_probability(
        self,
        event: Mapping[str, str],
        interventions: Mapping[str, str] | None = None,
        *,
        execution: Execution | None = None,
    ) -> StackedEventProbability:
        """The exact stacked probability of a conjunction of levels under ``do(interventions)``."""
        execution = resolve_execution(execution)
        wire = json.loads(
            _unwrap(
                self._handle.event_probability(
                    _finite_interventions(interventions),
                    _finite_interventions(event),
                    cancel=execution.cancel,
                )
            )
        )
        return StackedEventProbability(
            point=float(wire["point"]),
            weight_variance=float(wire["weight_variance"]),
            weight_standard_error=float(wire["weight_standard_error"]),
            candidates=tuple(float(p) for p in wire["candidates"]),
        )

    @property
    def candidate_identities(self) -> tuple[str, ...]:
        """The identity of the composition each candidate was compiled to, in candidate order.

        It is the snapshot identity the evidence under that candidate carries, so the draws of one
        structure are never read under another.
        """
        return tuple(self._handle.candidate_identities())

    @property
    def class_keys(self) -> Mapping[str, int]:
        """The key a :class:`~antecedent.ClassPrior` keyed by member gives each candidate, by label.

        Declare a measure over candidates the validation evidence cannot tell apart as
        ``ClassPrior.from_pairs([(keys[a], 0.7), (keys[b], 0.3)]).with_assumption("...")`` or as
        ``ClassPrior.uniform("...")``.
        """
        return dict(zip(self.labels, self._handle.class_keys(), strict=True))

    @property
    def declared_structure(self) -> DeclaredStructure:
        """The structures of the stack, one graph per candidate with its stacking weight, as the
        declared structure the structural routes read (``graph=`` of an events question)."""
        handle = _unwrap(self._handle.declared_structure())
        return DeclaredStructure(
            labels=self.labels,
            weights=self.weights.weights,
            identity=handle.identity(),
            _handle=handle,
        )

    def _evidence_wire(self, evidence: Sequence[Any]) -> list[tuple[str, Any, str | None]]:
        atoms = list(evidence)
        if len(atoms) != len(self.labels):
            raise CausalValueError("evidence must have one entry per candidate")
        wire: list[tuple[str, Any, str | None]] = []
        for item in atoms:
            if item is None:
                wire.append(("unidentified", None, None))
            elif isinstance(item, str):
                wire.append(("unevaluated", None, item))
            else:
                native = getattr(item, "_native", None)
                if native is None:
                    raise CausalTypeError(
                        "structure evidence is a JointDistributionArtifact, None or a reason"
                    )
                wire.append(("evaluated", native, None))
        return wire

    @outcome_operation
    def arm_evidence(
        self,
        outcome: ScientificQuantity | Quantity,
        arms: Sequence[DecisionArm],
        *,
        draws: int,
        execution: Execution | None = None,
    ) -> tuple[JointDistributionArtifact, ...]:
        """The evidence under each structure, drawn from that structure's own composition.

        For each arm the ``outcome`` under the arm's hard interventions is one column of an aligned
        joint law whose rows share the noise of every variable, so the arms of one structure are
        read together. The law of each candidate is bound to that candidate's composition
        (:attr:`candidate_identities`); pass the result to :meth:`decide` or
        :meth:`structural_scenarios`, or use :meth:`decide_over_arms`. ``outcome`` carries the
        coordinate of the outcome the contract reads; its regime is replaced by each arm's.
        """
        execution = resolve_execution(execution)
        laws = _unwrap(
            self._handle.arm_evidence(
                _outcome_quantity(outcome),
                _arms(arms),
                _count(
                    draws, "draws", minimum=1, maximum=2**64 - 1, reason_code="invalid_argument"
                ),
                execution.seed,
                cancel=execution.cancel,
            )
        )
        return tuple(JointDistributionArtifact._from_native(law) for law in laws)

    @outcome_operation
    def decide(
        self,
        contract: Any,
        evidence: Sequence[Any],
        *,
        class_prior: ClassPrior | None = None,
    ) -> StructuralDecision:
        """Evaluate a decision contract over the structures, each weighted by its stacking weight.

        ``contract`` is a :class:`~antecedent.decision.Contract`. ``evidence`` has one entry per
        candidate, in candidate order: a :class:`~antecedent.joint_distribution.JointDistributionArtifact`
        (the structure's joint law of the quantities the contract reads, bound to that candidate's
        composition; :meth:`arm_evidence` draws it), ``None`` for a structure in which the
        contract's quantities are not identified, or a string naming why the structure was not
        evaluated.

        Candidates the validation evidence cannot tell apart split their weight by the limit of an
        iteration, not by anything the evidence determined; when they imply different decision
        values the decision is refused. ``class_prior`` declares the split instead: a
        :class:`~antecedent.ClassPrior` under a named assumption, uniform or keyed by
        :attr:`class_keys`. The result names the assumption (``class_measure_assumption``).
        """
        return self._decided(
            lambda contract_json: self._handle.decide(
                contract_json, self._evidence_wire(evidence), _class_measure(class_prior)
            ),
            contract,
        )

    @outcome_operation
    def decide_over_arms(
        self,
        contract: Any,
        outcome: ScientificQuantity | Quantity,
        arms: Sequence[DecisionArm],
        *,
        draws: int,
        class_prior: ClassPrior | None = None,
        execution: Execution | None = None,
    ) -> StructuralDecision:
        """Decide over the structures with the evidence of each drawn from its own composition.

        The evidence is :meth:`arm_evidence` (the ``outcome`` under each arm's interventions, one
        law per candidate), evaluated by :meth:`decide`; the draws are keyed by the seed of
        ``execution``. ``class_prior`` is as for :meth:`decide`.
        """
        execution = resolve_execution(execution)
        return self._decided(
            lambda contract_json: self._handle.decide_over_arms(
                contract_json,
                _outcome_quantity(outcome),
                _arms(arms),
                _count(
                    draws, "draws", minimum=1, maximum=2**64 - 1, reason_code="invalid_argument"
                ),
                execution.seed,
                _class_measure(class_prior),
                cancel=execution.cancel,
            ),
            contract,
        )

    @staticmethod
    def _decided(call: Any, contract: Any) -> StructuralDecision:
        from .scenario_decision import _contract

        body = json.loads(_unwrap(call(json.dumps(_contract(contract).contract._wire()))))
        return StructuralDecision(
            contract_identity=body["contract_identity"],
            policy=body["policy"],
            atoms=tuple(body["atoms"]),
            actions=tuple(body["actions"]),
            unidentified_mass=body["unidentified_mass"],
            unevaluated_mass=body["unevaluated_mass"],
            evaluated_mass=body["evaluated_mass"],
            verdict=body["verdict"],
            weight_basis=body["weight_basis"],
            class_measure_assumption=body["class_measure_assumption"],
        )

    @outcome_operation
    def structural_scenarios(self, evidence: Sequence[Any]) -> tuple[Any, ...]:
        """The structures of the stack as weightless :class:`~antecedent.inverse_query.Scenario`
        objects, one per candidate in candidate order.

        This is the form in which the structures enter :func:`antecedent.inverse_query.evaluate`
        and the robust adapters: they answer for every structure and read no mass from a stacking
        weight, so no scenario carries a probability. ``evidence`` is as for :meth:`decide`.
        Each scenario is identified by its declared structure, never by the candidate's label.
        """
        from .inverse_query import Scenario

        scenarios = []
        for identity, kind, law, reason in _unwrap(
            self._handle.structural_scenarios(self._evidence_wire(evidence))
        ):
            if kind == "evaluated":
                scenarios.append(
                    Scenario.evaluated(identity, JointDistributionArtifact._from_native(law))
                )
            elif kind == "unevaluated":
                scenarios.append(Scenario.unevaluated(identity, str(reason)))
            else:
                scenarios.append(Scenario.unidentified(identity))
        return tuple(scenarios)

    @outcome_operation
    def decision_prior(
        self,
        state: DecisionState,
        *,
        draws_per_structure: int = 1,
        weights: str | int = "point",
        class_prior: ClassPrior | None = None,
        execution: Execution | None = None,
    ) -> StackedDecisionPrior:
        """The structures as a belief over the scalar decision ``state``.

        ``weights`` selects the stacking weights: ``"point"`` (the stacking weights),
        ``"replicate_mean"`` (the mean of the Bayesian-bootstrap replicates) or a replicate index
        (the weights of one replicate, to see how the value depends on the weights). Draws of a
        Gaussian state are keyed by the structure label and the seed of ``execution``, so they do
        not depend on the weights or the order of the candidates. ``class_prior`` declares the
        split of weight inside a group of candidates the validation evidence cannot tell apart
        (see :meth:`decide`); the belief's identity covers the weights it produced.
        """
        execution = resolve_execution(execution)
        if not isinstance(state, DecisionState):
            raise CausalTypeError("state must be a DecisionState")
        wire = json.loads(
            _unwrap(
                self._handle.decision_prior(
                    _dumps(state.to_wire()),
                    _prior_config(weights, draws_per_structure),
                    execution.seed,
                    _class_measure(class_prior),
                    cancel=execution.cancel,
                )
            )
        )
        return _decision_prior(wire)

    def claim(self, key: str, *, quantity: str) -> Claim:
        """A claim resting on this stack's versions (``quantity`` is a 64-hex digest)."""
        return _claim_of(self._handle.claim_json(_name(key, "key"), _hex(quantity, "quantity")))

    @artifact_export
    def export(
        self, query: StackedQuery, *, execution: Execution | None = None
    ) -> ExportedArtifact[ConsumedRevision]:
        """Seal the stack's premises, weights and one query into a ``mechanism_revision_v1``
        artifact that replays to the same bits."""
        execution = resolve_execution(execution)
        if not isinstance(query, StackedQuery):
            raise CausalTypeError("query must be a StackedQuery")
        artifact, digest = _unwrap(
            self._handle.export(_dumps(query.to_wire()), cancel=execution.cancel)
        )
        return artifact_from_receipt(
            self, RevisionExport(artifact=bytes(artifact), premises_digest=digest)
        )


def _stacked(handle: Any) -> StackedMechanismComposition:
    wire = json.loads(handle.weights_json())
    labels = tuple(handle.labels())
    fit = wire["fit"]
    weights = StackWeights(
        labels=labels,
        weights=tuple(float(w) for w in wire["weights"]),
        objective=None if fit is None else float(fit["objective"]),
        iterations=None if fit is None else int(fit["iterations"]),
        converged=None if fit is None else bool(fit["converged"]),
        candidate_scores=() if fit is None else tuple(float(s) for s in fit["candidate_scores"]),
        bootstrap=wire["bootstrap"],
    )
    return StackedMechanismComposition(
        labels=labels,
        weights=weights,
        memberships=_findings(json.loads(handle.membership_report_json())),
        _handle=handle,
    )


# --------------------------------------------------------------------------- pooling


@dataclass(frozen=True, slots=True)
class PoolingMember:
    """One context of a pooling: a mechanism version and the ledger evidence behind it.

    ``row_counts`` and ``log_sigma_standard_error`` are read only for a finite mechanism's cells
    and a residual scale; a linear-Gaussian coefficient or intercept uses the variance the
    version's own fit reported.
    """

    version: str
    evidence: tuple[str, ...]
    row_counts: tuple[float, ...] = ()
    log_sigma_standard_error: float | None = None

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        wire: dict[str, Any] = {
            "version": _hex(self.version, "version"),
            "evidence": [_hex(s, "source") for s in self.evidence],
        }
        if self.row_counts:
            wire["row_counts"] = [_number(c, "row count") for c in self.row_counts]
        if self.log_sigma_standard_error is not None:
            wire["log_sigma_standard_error"] = _number(
                self.log_sigma_standard_error, "log_sigma_standard_error"
            )
        return wire


@dataclass(frozen=True, slots=True)
class TauTreatment:
    """How the between-context variance of a pooling is treated."""

    kind: str
    value: float | None = None

    @classmethod
    def reml(cls) -> TauTreatment:
        """Restricted maximum likelihood."""
        return cls("reml")

    @classmethod
    def dersimonian_laird(cls) -> TauTreatment:
        """The DerSimonian-Laird moment estimate."""
        return cls("dersimonian_laird")

    @classmethod
    def fixed(cls, tau_squared: float) -> TauTreatment:
        """A between-context variance the analyst states."""
        return cls("fixed", _number(tau_squared, "tau_squared"))

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return (
            {"kind": "fixed", "value": self.value} if self.kind == "fixed" else {"kind": self.kind}
        )


@dataclass(frozen=True, slots=True)
class JointBetween:
    """How the between-context covariance of a joint pooling is obtained.

    :meth:`fixed` states the covariance (row-major over the coordinates): the posterior is exact
    given it. :meth:`reml` and :meth:`dersimonian_laird` estimate a diagonal covariance per
    coordinate; the posterior then ignores the uncertainty of the estimate and no coverage is
    claimed for it. :meth:`uncertain` names an unrestricted or uncertain covariance, which is
    refused (``mechanism_revision.joint_pooling_covariance_treatment_unsupported``).
    """

    kind: str
    values: tuple[float, ...] = ()

    @classmethod
    def fixed(cls, values: Sequence[float]) -> JointBetween:
        """A declared between-context covariance."""
        return cls("fixed", tuple(_number(v, "between-context covariance") for v in values))

    @classmethod
    def reml(cls) -> JointBetween:
        """A diagonal plug-in by restricted maximum likelihood."""
        return cls("reml")

    @classmethod
    def dersimonian_laird(cls) -> JointBetween:
        """A diagonal plug-in by the DerSimonian-Laird moment estimate."""
        return cls("dersimonian_laird")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return (
            {"kind": self.kind, "values": list(self.values)}
            if self.kind == "fixed"
            else {"kind": self.kind}
        )


@dataclass(frozen=True, slots=True)
class JointWithin:
    """How the within-context covariance of one context is declared.

    :meth:`supplied` gives the full covariance over the coordinates from a joint fit.
    :meth:`derived` assembles it from the versions' own reported parameter covariances; the
    ``cross`` blocks give the covariance between the variables, and are zero only under a
    justified ``independent_by_design``.
    """

    kind: str
    values: tuple[float, ...] = ()
    cross: tuple[Any, ...] = ()
    independent_by_design: str | None = None

    @classmethod
    def supplied(cls, values: Sequence[float]) -> JointWithin:
        """The full within-context covariance, row-major over the coordinates."""
        return cls(
            "supplied", values=tuple(_number(v, "within-context covariance") for v in values)
        )

    @classmethod
    def derived(
        cls, cross: Sequence[Any] = (), *, independent_by_design: str | None = None
    ) -> JointWithin:
        """The covariance assembled from the versions' reported covariances and ``cross``."""
        return cls("derived", cross=tuple(cross), independent_by_design=independent_by_design)

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        if self.kind == "supplied":
            return {"kind": "supplied", "values": list(self.values)}
        return {
            "kind": "derived",
            "cross": [b.to_wire() for b in self.cross],
            "independent_by_design": self.independent_by_design,
        }


@dataclass(frozen=True, slots=True)
class JointMember:
    """What a joint pooling needs of one context beyond its first :class:`PoolingMember` version.

    ``more_versions`` are the context's other pooled variables. ``evidence_dependence`` is a
    declared dependence of this context's evidence on the others'; the pooling likelihood does not
    represent one, so a declaration is refused and ``None`` declares independence.
    """

    within: JointWithin
    more_versions: tuple[str, ...] = ()
    evidence_dependence: str | None = None

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "more_versions": [_hex(v, "version") for v in self.more_versions],
            "within": self.within.to_wire(),
            "evidence_dependence": self.evidence_dependence,
        }


@dataclass(frozen=True, slots=True)
class JointPooling:
    """The joint declaration of a :class:`PoolingRequest`: pool over ordered coordinates.

    ``coordinates`` are :class:`~antecedent.mechanism_composition.ParameterTerm` owners as
    ``(variable, term)`` pairs; ``None`` takes every parameter of every pooled variable, variables
    in name order, each intercept then its coefficients by parent name. ``members`` has one entry
    per context, parent first.
    """

    between: JointBetween
    covariance_id: str
    members: tuple[JointMember, ...]
    coordinates: tuple[tuple[str, Any], ...] | None = None

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        wire: dict[str, Any] = {
            "between": self.between.to_wire(),
            "covariance_id": _name(self.covariance_id, "covariance_id"),
            "members": [m.to_wire() for m in self.members],
        }
        if self.coordinates is not None:
            wire["coordinates"] = [
                {"mechanism": variable, "term": _term_wire(term)}
                for variable, term in self.coordinates
            ]
        return wire


def _term_wire(term: Any) -> dict[str, Any]:
    return (
        {"kind": "intercept"}
        if term.kind == "intercept"
        else {"kind": "coefficient", "parent": term.parent}
    )


@dataclass(frozen=True, slots=True)
class PoolingRequest:
    """A parent mechanism, its contextual specializations and the pooling assumed over them.

    ``exchangeability`` is ``"parent_and_children"`` (the parent and the children are draws from
    one distribution) or ``"children_around_parent"``. ``assumption_id`` names the declared
    exchangeability assumption the analyst owns; without it the pooling is refused
    (``mechanism_revision.pooling_exchangeability_undeclared``). ``continuity`` is ``"refuse"`` or
    ``"half_count"`` for a finite cell with a zero count.
    """

    parent: PoolingMember
    children: tuple[PoolingMember, ...]
    exchangeability: str
    tau: TauTreatment = field(default_factory=TauTreatment.reml)
    assumption_id: str | None = None
    continuity: str = "refuse"
    joint: JointPooling | None = None

    def __post_init__(self) -> None:
        if self.exchangeability not in _EXCHANGEABILITY:
            raise CausalValueError(f"exchangeability must be one of {', '.join(_EXCHANGEABILITY)}")
        if self.continuity not in _CONTINUITY:
            raise CausalValueError(f"continuity must be one of {', '.join(_CONTINUITY)}")
        object.__setattr__(self, "children", tuple(self.children))

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        wire: dict[str, Any] = {
            "parent": self.parent.to_wire(),
            "children": [c.to_wire() for c in self.children],
            "exchangeability": self.exchangeability,
            "assumption_id": self.assumption_id,
            "tau": self.tau.to_wire(),
            "continuity": self.continuity,
        }
        if self.joint is not None:
            wire["joint"] = self.joint.to_wire()
        return wire


@dataclass(frozen=True, slots=True)
class PooledTerm:
    """The pooled summary of one scalar of the mechanism.

    ``target`` says which (``intercept``, ``coefficient`` with its ``parent``, ``log_sigma`` or
    ``log_ratio``). ``own_weights`` is the weight each context (parent first) keeps on its own
    estimate and ``posterior_standard_errors`` its pooled standard error.
    """

    target: Mapping[str, Any]
    tau_squared: float
    common_mean: float
    common_mean_standard_error: float
    own_weights: tuple[float, ...]
    posterior_standard_errors: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class JointPosterior:
    """The joint pooling's pooled summaries over its ordered ``coordinates``.

    ``between_covariance`` is the covariance used (row-major over the coordinates);
    ``common_mean`` and ``common_mean_covariance`` its posterior; each of ``contexts`` (parent
    first) has the posterior ``mean`` and ``covariance`` of its coordinates and the ``own_weights``
    matrix it keeps on its own estimate.
    """

    identity: str
    coordinates: tuple[tuple[str, Mapping[str, Any]], ...]
    between_kind: str
    covariance_id: str
    between_covariance: tuple[float, ...]
    common_mean: tuple[float, ...]
    common_mean_covariance: tuple[float, ...]
    contexts: tuple[Mapping[str, Any], ...]


def _mechanism_of(wire: Mapping[str, Any]) -> Mechanism:
    """A mechanism from the numbers of one version."""

    def quantity(q: Mapping[str, Any]) -> Quantity:
        return Quantity(
            variable_id=q["variable_id"],
            units=q["units"],
            population_id=q["population_id"],
            regime_id=q["regime_id"],
            role=q["role"],
            variable_name=q["variable_name"],
            horizon=int(q["horizon"]),
            functional_id=q["functional_id"],
            conditioning=tuple((c["variable_id"], c["value_id"]) for c in q["conditioning"]),
            transform_id=q["transform_id"],
        )

    def domain(d: Mapping[str, Any]) -> Any:
        if d["kind"] == "real":
            return None
        if d["kind"] == "interval":
            return (d["lo"], d["hi"])
        return list(d["levels"])

    from .mechanism_composition import LatentCause

    declaration = wire["declaration"]
    uncertainty = wire["uncertainty"]
    return Mechanism(
        declaration=MechanismDeclaration(
            output=quantity(declaration["output"]),
            parents=tuple(quantity(p) for p in declaration["parents"]),
            artifact_id=declaration["artifact_id"],
            evidence_id=declaration["evidence_id"],
            latent_causes=tuple(
                LatentCause(c["latent_id"], tuple(c["shared_with_variable_ids"]))
                for c in declaration["latent_causes"]
            ),
            conditioning_variable_ids=tuple(declaration["conditioning_variable_ids"]),
        ),
        source=dict(wire["source"]),
        output_support=domain(wire["output_support"]),
        parent_domains={name: domain(d) for name, d in wire["parent_domains"]},
        uncertainty=None
        if uncertainty is None
        else MechanismUncertainty(
            parameters=tuple(
                ParameterTerm(kind=t["kind"], parent=t.get("parent"))
                for t in uncertainty["parameters"]
            ),
            covariance=tuple(float(v) for v in uncertainty["covariance"]),
            meaning=uncertainty["meaning"],
        ),
        latent_loadings={latent: float(load) for latent, load in wire["latent_loadings"]},
    )


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class PooledMechanisms(ScientificResult):
    """A partial pooling the admission gate granted.

    ``admission`` records what was granted (the parent and children versions, the evidence and
    the exchangeability assumption) and ``terms`` the pooled summary of every scalar.
    :meth:`parent_mechanism` and :meth:`child_mechanism` give the pooled numbers as mechanisms to
    compose again.
    """

    admission: Mapping[str, Any]
    exchangeability: str
    terms: tuple[PooledTerm, ...]
    _handle: Any = field(repr=False, compare=False)
    joint: JointPosterior | None = None

    def parent_mechanism(self) -> Mechanism:
        """The pooled parent mechanism."""
        if self.joint is not None:
            return self.member_mechanisms(0)[0]
        return _mechanism_of(json.loads(self._handle.parent_json()))

    def member_mechanisms(self, member: int) -> tuple[Mechanism, ...]:
        """The pooled mechanisms of context ``member`` (parent first) of a joint pooling.

        Each carries the joint posterior's marginal over its own parameters as its uncertainty;
        compose them with :meth:`dependence` so the covariance between mechanisms is kept.
        """
        self._require_joint()
        index = _count(
            member, "member", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"
        )
        return tuple(
            _mechanism_of(w)
            for w in json.loads(_unwrap(self._handle.member_mechanisms_json(index)))
        )

    def dependence(
        self,
        member: int,
        variables: Sequence[str],
        *,
        independent_of: Mapping[str, Sequence[Any]] | None = None,
    ) -> Dependence:
        """The dependence a composition of ``variables`` in context ``member`` needs.

        A variable the pooling does not cover is declared independent by naming it in
        ``independent_of`` with its parameter terms; otherwise it is refused and cross terms are
        never dropped.
        """
        self._require_joint()
        index = _count(
            member, "member", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"
        )
        declared = (
            None
            if not independent_of
            else _dumps(
                [
                    {"variable": name, "terms": [_term_wire(t) for t in terms]}
                    for name, terms in independent_of.items()
                ]
            )
        )
        return Dependence(
            json.loads(
                _unwrap(self._handle.dependence_json(index, [str(v) for v in variables], declared))
            )
        )

    def joint_law(
        self, members: Sequence[int], *, draws: int, execution: Execution | None = None
    ) -> JointDistributionArtifact:
        """The joint posterior of the contexts ``members`` as aligned draws, for a decision or a
        design ranking to read as a belief. ``draws`` must exceed the number of columns."""
        self._require_joint()
        execution = resolve_execution(execution)
        indices = [
            _count(m, "member", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument")
            for m in members
        ]
        native = _unwrap(
            self._handle.joint_law(
                indices,
                _count(
                    draws, "draws", minimum=1, maximum=2**64 - 1, reason_code="invalid_argument"
                ),
                cancel=execution.cancel,
            )
        )
        return JointDistributionArtifact._from_native(native)

    def cross_covariance(self, a: int, b: int) -> tuple[float, ...]:
        """The posterior covariance between the parameters of contexts ``a`` and ``b``."""
        self._require_joint()
        values = self._handle.joint_cross_covariance(
            _count(a, "a", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"),
            _count(b, "b", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"),
        )
        if values is None:
            raise CausalValueError(
                "a context that is not an exchangeable unit has no cross covariance"
            )
        return tuple(values)

    def _require_joint(self) -> None:
        if self.joint is None:
            raise CausalValueError("the pooling is not joint")

    def child_mechanism(self, index: int) -> Mechanism:
        """The pooled specialization ``index`` (in the order of the request)."""
        if self.joint is not None:
            return self.member_mechanisms(
                _count(index, "index", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument")
                + 1
            )[0]
        text = self._handle.child_json(
            _count(index, "index", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument")
        )
        if text is None:
            raise CausalValueError(f"no pooled specialization {index}")
        return _mechanism_of(json.loads(text))

    def fit_evidence(self) -> EvidenceMembership:
        """The ``fit`` membership of a revision that declares the pooled mechanisms: every source
        of every member of the pooling, so the versions made from it rest on all of them and
        withdrawing any one reaches them."""
        wire = json.loads(self._handle.fit_evidence_json())
        return EvidenceMembership(
            wire["role"], tuple(wire["sources"]), declared_reuse=bool(wire["declared_reuse"])
        )

    def claim(self, key: str, *, quantity: str) -> Claim:
        """A claim resting on the pooled versions (``quantity`` is a 64-hex digest)."""
        return _claim_of(self._handle.claim_json(_name(key, "key"), _hex(quantity, "quantity")))

    @artifact_export
    def export(self, *, execution: Execution | None = None) -> ExportedArtifact[ConsumedRevision]:
        """Seal the pooling's premises and pooled mechanisms into a ``mechanism_revision_v1``
        artifact that replays to the same bits."""
        execution = resolve_execution(execution)
        artifact, digest = _unwrap(self._handle.export(cancel=execution.cancel))
        return artifact_from_receipt(
            self, RevisionExport(artifact=bytes(artifact), premises_digest=digest)
        )


def _scalar_terms(terms: Mapping[str, Any]) -> tuple[PooledTerm, ...]:
    return tuple(
        PooledTerm(
            target=t["target"],
            tau_squared=float(t["tau_squared"]),
            common_mean=float(t["common_mean"]),
            common_mean_standard_error=float(t["common_mean_standard_error"]),
            own_weights=tuple(float(w) for w in t["own_weights"]),
            posterior_standard_errors=tuple(float(s) for s in t["posterior_standard_errors"]),
        )
        for t in terms["terms"]
    )


def _joint_pooled(handle: Any) -> PooledMechanisms:
    wire = json.loads(handle.joint_json())
    admission = json.loads(handle.admission_json())
    return PooledMechanisms(
        admission=admission,
        exchangeability=wire["exchangeability"],
        terms=_scalar_terms(json.loads(handle.terms_json())),
        _handle=handle,
        joint=JointPosterior(
            identity=wire["identity"],
            coordinates=tuple((c["mechanism"], c["term"]) for c in wire["coordinates"]),
            between_kind=wire["between_kind"],
            covariance_id=wire["covariance_id"],
            between_covariance=tuple(float(v) for v in wire["between_covariance"] or ()),
            common_mean=tuple(float(v) for v in wire["common_mean"] or ()),
            common_mean_covariance=tuple(float(v) for v in wire["common_mean_covariance"] or ()),
            contexts=tuple(wire["contexts"]),
        ),
    )


def _pooled(handle: Any) -> PooledMechanisms:
    if handle.is_joint():
        return _joint_pooled(handle)
    terms = json.loads(handle.terms_json())
    return PooledMechanisms(
        admission=json.loads(handle.admission_json()),
        exchangeability=terms["exchangeability"],
        terms=_scalar_terms(terms),
        _handle=handle,
    )


# --------------------------------------------------------------------------- the session


class MechanismRevisionSession:
    """The versions of a composition's mechanisms and what produced each.

    Create one with :func:`introduce`. A revision method changes the session only when it
    succeeds; a refused revision raises :class:`MechanismRevisionRefusal` and leaves the lineage,
    the live versions and the composition as they were.

    Every revision method takes ``memberships`` (the :class:`EvidenceMembership` declarations
    the revision rests on), ``ledger`` (the :class:`~antecedent.evidence_ledger.EvidenceLedger`
    they are checked against; without one, only undeclared sharing between the declared sources
    themselves is caught) and ``require_derivation_reuse`` (refuse the revision instead of
    reporting that the identification derivation must be repeated). ``derivation`` is the
    identification derivation retained for the session's current mechanisms,
    a :class:`Derivation` from :meth:`MechanismRevisionSession.identify`; with it a revision is
    judged against that derivation's own premises.
    """

    __slots__ = ("_handle",)

    def __init__(self, handle: Any) -> None:
        self._handle = handle

    def __repr__(self) -> str:
        return f"MechanismRevisionSession(versions={len(self.lineage)})"

    @property
    def lineage(self) -> Lineage:
        """Every version made so far, with its operation, status and context."""
        return _lineage(json.loads(self._handle.lineage_json()))

    def version_of(self, variable: str) -> str | None:
        """The version that stands for ``variable`` in the target composition."""
        return self._handle.version_of(_name(variable, "variable"))

    def mechanism(self, version: str) -> Mechanism:
        """The numbers of ``version`` as a mechanism."""
        text = self._handle.mechanism_json(_hex(version, "version"))
        if text is None:
            raise CausalValueError(f"no version {version!r} in the lineage")
        return _mechanism_of(json.loads(text))

    def composition(self) -> PreparedMechanismComposition:
        """The composition of the live mechanisms of the target context, carrying the lineage."""
        return _prepared(_unwrap(self._handle.composition()))

    def identify(
        self, treatment: str, outcome: str, *, execution: Execution | None = None
    ) -> Derivation:
        """Identify the average effect of ``treatment`` on ``outcome`` under the declared graph of
        the current mechanisms, retained for later revisions (``derivation=``)."""
        execution = resolve_execution(execution)
        wire = json.loads(
            _unwrap(
                self._handle.retained_derivation_json(
                    _name(treatment, "treatment"),
                    _name(outcome, "outcome"),
                    cancel=execution.cancel,
                )
            )
        )
        return Derivation(
            treatment=treatment, outcome=outcome, identified=bool(wire["identified"]), _wire=wire
        )

    def claim_from_derivation(
        self,
        key: str,
        derivation: Derivation,
        *,
        identity: str,
        quantity: str,
        versions: Sequence[str] = (),
    ) -> Claim:
        """A claim whose route and derivation identity are read from the identification
        ``derivation`` holds, not asserted.

        The claim is ``model_conditional`` when the identification rests on the mechanisms and
        ``graph_identified`` when the graph alone identifies it, and it carries the identity of
        the derivation, so a revision that changes the premises of the derivation reaches it.
        ``versions`` are the versions a model-conditional claim rests on; a graph-identified
        claim rests on none (``identity`` and ``quantity`` are 64-hex digests).

        Raises:
            MechanismRevisionRefusal: ``mechanism_revision.claim_route_unfounded`` for versions
                given to a graph-identified identification, or none to a model-conditional one.
        """
        if not isinstance(derivation, Derivation):
            raise CausalTypeError("derivation must be a Derivation from identify")
        return _claim_of(
            _unwrap(
                self._handle.claim_from_derivation_json(
                    _name(key, "key"),
                    _dumps(derivation.to_wire()),
                    _hex(identity, "identity"),
                    _hex(quantity, "quantity"),
                    [_hex(v, "version") for v in versions],
                )
            )
        )

    def composition_with(
        self, versions: Sequence[str], *, execution: Execution | None = None
    ) -> PreparedMechanismComposition:
        """The composition with ``versions`` in place of the current mechanism of each of their
        variables (the way to build the candidates of a stack)."""
        execution = resolve_execution(execution)
        return _prepared(
            _unwrap(
                self._handle.composition_with(
                    [_hex(v, "version") for v in versions], cancel=execution.cancel
                )
            )
        )

    def refit(
        self,
        refits: Sequence[MechanismRefit],
        dependence: Dependence | None = None,
        *,
        memberships: Sequence[EvidenceMembership] = (),
        require_derivation_reuse: bool = False,
        derivation: Derivation | Mapping[str, Any] | None = None,
        ledger: Any = None,
        execution: Execution | None = None,
    ) -> RevisionReport:
        """Refit mechanisms on new evidence: a new version of each, in the same slot.

        A refit changes numbers only, so the derivation of an identification is kept. A refit of
        another family or parents is refused. ``dependence`` redeclares the dependence law of the
        refitted estimates, as :meth:`~antecedent.mechanism_composition.PreparedMechanismComposition.refresh_mechanisms`
        does.
        """
        execution = resolve_execution(execution)
        return _report(
            _unwrap(
                self._handle.refit(
                    _dumps([r.to_wire() for r in refits]),
                    None if dependence is None else _dumps(dependence.to_wire()),
                    _options(memberships, require_derivation_reuse, derivation),
                    _ledger_handle(ledger),
                    cancel=execution.cancel,
                )
            )
        )

    def specialize(
        self,
        variable: str,
        context: RevisionContext,
        mechanism: Mechanism,
        *,
        memberships: Sequence[EvidenceMembership] = (),
        require_derivation_reuse: bool = False,
        derivation: Derivation | Mapping[str, Any] | None = None,
        ledger: Any = None,
    ) -> RevisionReport:
        """A version of the mechanism of ``variable`` for another population or regime.

        The derivation of an identification is not carried across a context, so the report names
        the identification still open (and ``require_derivation_reuse=True`` refuses with
        ``mechanism_revision.reuse_mechanism_context_changed``).
        """
        return _report(
            _unwrap(
                self._handle.specialize(
                    _name(variable, "variable"),
                    _dumps(context.to_wire()),
                    _dumps(mechanism.to_wire()),
                    _options(memberships, require_derivation_reuse, derivation),
                    _ledger_handle(ledger),
                )
            )
        )

    def add_alternative(
        self,
        variable: str,
        mechanism: Mechanism,
        *,
        memberships: Sequence[EvidenceMembership] = (),
        require_derivation_reuse: bool = False,
        derivation: Derivation | Mapping[str, Any] | None = None,
        ledger: Any = None,
    ) -> RevisionReport:
        """A second live version of the mechanism of ``variable``, kept beside the current one.

        It does not enter the target composition until it supersedes the current version; build
        a composition with it by :meth:`composition_with` to compare the two.
        """
        return _report(
            _unwrap(
                self._handle.add_alternative(
                    _name(variable, "variable"),
                    _dumps(mechanism.to_wire()),
                    _options(memberships, require_derivation_reuse, derivation),
                    _ledger_handle(ledger),
                )
            )
        )

    def merge(
        self,
        parents: Sequence[str],
        mechanism: Mechanism,
        *,
        memberships: Sequence[EvidenceMembership] = (),
        require_derivation_reuse: bool = False,
        derivation: Derivation | Mapping[str, Any] | None = None,
        ledger: Any = None,
        execution: Execution | None = None,
    ) -> RevisionReport:
        """Replace live versions of one output coordinate by one merged version."""
        execution = resolve_execution(execution)
        return _report(
            _unwrap(
                self._handle.merge(
                    [_hex(p, "version") for p in parents],
                    _dumps(mechanism.to_wire()),
                    _options(memberships, require_derivation_reuse, derivation),
                    _ledger_handle(ledger),
                    cancel=execution.cancel,
                )
            )
        )

    def supersede(
        self,
        target: str,
        by: str,
        *,
        memberships: Sequence[EvidenceMembership] = (),
        require_derivation_reuse: bool = False,
        derivation: Derivation | Mapping[str, Any] | None = None,
        ledger: Any = None,
        execution: Execution | None = None,
    ) -> RevisionReport:
        """Replace the live version ``target`` by the live version ``by`` of the same variable."""
        execution = resolve_execution(execution)
        return _report(
            _unwrap(
                self._handle.supersede(
                    _hex(target, "target"),
                    _hex(by, "by"),
                    _options(memberships, require_derivation_reuse, derivation),
                    _ledger_handle(ledger),
                    cancel=execution.cancel,
                )
            )
        )

    def retire(
        self,
        target: str,
        *,
        memberships: Sequence[EvidenceMembership] = (),
        require_derivation_reuse: bool = False,
        derivation: Derivation | Mapping[str, Any] | None = None,
        ledger: Any = None,
    ) -> RevisionReport:
        """Retire the live version ``target``."""
        return _report(
            _unwrap(
                self._handle.retire(
                    _hex(target, "target"),
                    _options(memberships, require_derivation_reuse, derivation),
                    _ledger_handle(ledger),
                )
            )
        )

    def scene(self, claims: Sequence[Claim]) -> RevisionScene:
        """The lineage as it stands and ``claims`` resting on it, to compare with a later one."""
        listed = list(claims)
        if not all(isinstance(c, Claim) for c in listed):
            raise CausalTypeError("claims must be Claim objects")
        handle = self._handle.scene(_dumps([c.to_wire() for c in listed]))
        return RevisionScene(keys=tuple(c.key for c in listed), _handle=handle)

    def revalidate(
        self, previous: RevisionScene, claims: Sequence[Claim], *, ledger: Any
    ) -> RevisionVerification:
        """Classify ``claims`` of this session against the earlier ``previous`` scene.

        A claim is ``still_valid``, ``recompute`` or ``withdrawn`` by what changed in the lineage
        and by what ``ledger`` now says of the evidence under it.
        """
        if not isinstance(previous, RevisionScene):
            raise CausalTypeError("previous must be a RevisionScene")
        listed = list(claims)
        if not all(isinstance(c, Claim) for c in listed):
            raise CausalTypeError("claims must be Claim objects")
        handle = _unwrap(
            self._handle.revalidate(
                previous._handle,
                _dumps([c.to_wire() for c in listed]),
                _ledger_handle(ledger, required=True),
            )
        )
        wire = json.loads(handle.claims_json())
        return RevisionVerification(
            identity=wire["identity"],
            claims=tuple(
                ClaimStanding(key=c["key"], standing=c["class"], reasons=tuple(c["reasons"]))
                for c in wire["claims"]
            ),
            removed=tuple(wire["removed"]),
            _handle=handle,
        )

    def stack(
        self,
        candidates: Sequence[StackCandidate],
        validation: StackValidation,
        *,
        memberships: Sequence[EvidenceMembership],
        ledger: Any,
        replicates: int = 200,
        execution: Execution | None = None,
    ) -> StackedMechanismComposition:
        """Stack alternative compositions on retained validation evidence.

        ``memberships`` must name the ``validation`` sources of ``validation`` and the ``fit``
        sources the candidates were estimated on; validation evidence that overlaps any other
        role, or whose overlap the ledger cannot compute, is refused before any weight is formed
        (``mechanism_revision.membership_validation_*``). ``replicates`` is the number of
        Bayesian-bootstrap replicates of the weights (``0`` for none) and the seed is that of
        ``execution``.

        Raises:
            MechanismRevisionRefusal: every defect found.
        """
        execution = resolve_execution(execution)
        listed = list(candidates)
        if not all(isinstance(c, StackCandidate) for c in listed):
            raise CausalTypeError("candidates must be StackCandidate objects")
        if not isinstance(validation, StackValidation):
            raise CausalTypeError("validation must be a StackValidation")
        handle = _unwrap(
            self._handle.stack(
                [(_name(c.label, "label"), c.composition._handle, c.version) for c in listed],
                _dumps(validation.to_wire()),
                _dumps(_memberships(memberships)),
                _ledger_handle(ledger, required=True),
                _count(
                    replicates,
                    "replicates",
                    minimum=0,
                    maximum=2**64 - 1,
                    reason_code="invalid_argument",
                ),
                execution.seed,
                cancel=execution.cancel,
            )
        )
        return _stacked(handle)

    def propose_from_discovery(
        self,
        structure: Any,
        *,
        sources: Sequence[str],
        ledger: Any,
        prior_passes: int = 0,
        population_id: str | None = None,
        execution: Execution | None = None,
    ) -> ProposalReport:
        """Propose revisions of the live mechanisms from a discovered ``structure``.

        ``structure`` is a :class:`~antecedent.selective_discovery.Outcome` and ``sources`` the
        evidence-ledger source identities of the data the discovery read. Nothing is accepted:
        each proposal is a value without standing (see :class:`RevisionProposal`). Evidence the
        discovery read is recorded as a ``proposal`` role of this session, so no later step of
        the lineage may validate on it. A discovery that already read these observations (here
        or before, as ``prior_passes`` declares) is counted on every proposal.

        ``population_id`` names the population of the discovery when it is not the lineage's;
        proposals are then specializations to it. A structure with a lagged node is refused
        (``mechanism_revision.proposal_unsupported_lag``): a composition holds no lagged parent.

        Raises:
            MechanismRevisionRefusal: every defect found.
        """
        execution = resolve_execution(execution)
        listed = [_hex(source, "source") for source in sources]
        handle = _unwrap(
            self._handle.propose_from_discovery(
                _dumps(_structure_wire(structure, population_id)),
                listed,
                _count(
                    prior_passes,
                    "prior_passes",
                    minimum=0,
                    maximum=2**32 - 1,
                    reason_code="invalid_argument",
                ),
                _ledger_handle(ledger, required=True),
                cancel=execution.cancel,
            )
        )
        return _proposals(handle)

    def accept_proposal(
        self,
        proposal: RevisionProposal,
        mechanisms: Sequence[Mechanism],
        *,
        memberships: Sequence[EvidenceMembership] = (),
        require_derivation_reuse: bool = False,
        derivation: Derivation | Mapping[str, Any] | None = None,
        ledger: Any,
        execution: Execution | None = None,
    ) -> RevisionReport:
        """Declare the mechanisms fitted for ``proposal`` as versions of the lineage.

        ``mechanisms`` has one fitted mechanism per change of the proposal, with exactly the
        output and parent coordinates the proposal names. They enter as alternatives to the live
        versions (or as specializations, for a proposal made in another population); the proposal's
        sources are added as its ``proposal`` role, so declare ``reuse`` on the ``fit`` role when
        the same observations were used to fit. The revision needs re-identification as its
        classification says. The proposal is accepted whole or not at all.

        Raises:
            MechanismRevisionRefusal: every defect found.
        """
        if not isinstance(proposal, RevisionProposal) or proposal._handle is None:
            raise CausalTypeError("proposal must be a RevisionProposal of this session")
        execution = resolve_execution(execution)
        return _report(
            _unwrap(
                self._handle.accept_proposal(
                    proposal._handle,
                    proposal._index,
                    [_dumps(m.to_wire()) for m in mechanisms],
                    _options(memberships, require_derivation_reuse, derivation),
                    _ledger_handle(ledger, required=True),
                    cancel=execution.cancel,
                )
            )
        )

    def pool(
        self, request: PoolingRequest, *, ledger: Any, execution: Execution | None = None
    ) -> PooledMechanisms:
        """Partially pool a parent mechanism and its contextual specializations.

        Refused unless exchangeability is declared (``assumption_id``) and the ledger shows the
        evidence of the contexts disjoint
        (``mechanism_revision.pooling_evidence_double_counted``,
        ``pooling_evidence_overlap_unknown``).
        """
        execution = resolve_execution(execution)
        if not isinstance(request, PoolingRequest):
            raise CausalTypeError("request must be a PoolingRequest")
        return _pooled(
            _unwrap(
                self._handle.pool(
                    _dumps(request.to_wire()),
                    _ledger_handle(ledger, required=True),
                    cancel=execution.cancel,
                )
            )
        )


def introduce(composition: PreparedMechanismComposition) -> MechanismRevisionSession:
    """Start a lineage: the mechanisms of ``composition`` become the first version of each.

    Raises:
        MechanismRevisionRefusal: a composition whose mechanisms cannot be versioned, with the
            defects found.
    """
    handle = getattr(composition, "_handle", None)
    if not isinstance(composition, PreparedMechanismComposition) or handle is None:
        raise CausalTypeError("composition must be a PreparedMechanismComposition")
    return MechanismRevisionSession(_unwrap(_native.mechanism_revision_introduce(handle)))


# --------------------------------------------------------------------------- consumption


@dataclass(repr=False, frozen=True, slots=True)
class ConsumedRevision(ScientificResult):
    """A consumed artifact: the verified identity, the lineage and the replayed result.

    ``payload`` has ``kind`` (``stacked``, ``pooling`` or ``joint_pooling``) and the replayed ``result``, with the
    weights and the model ``family`` for a stack.
    """

    premises_digest: str
    lineage: Lineage
    memberships: tuple[Mapping[str, Any], ...]
    payload: Mapping[str, Any]


@outcome_operation
@artifact_consumer(
    proof="mechanism_revision.consume_mechanism_revision_artifact: independent semantic consumer recomputes the premises digest, rebuilds the lineage, re-checks the evidence memberships and replays the stacking weights or the pooling and the stored query to identical bits",
    replayable=True,
)
def consume_mechanism_revision_artifact(
    artifact: bytes,
    expected_premises_digest: str | None = None,
    *,
    ledger: Any = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> ConsumedRevision:
    """Independently consume a mechanism-revision artifact.

    Recomputes the premises digest, rebuilds the lineage, re-checks the evidence memberships
    against ``ledger`` when one is given, and replays the weights (or the pooling) and the stored
    query to identical result bits. ``expected_premises_digest`` is the digest the consumer holds
    independently of the bytes; with it a consistently resealed edit is refused.

    Raises:
        MechanismRevisionRefusal: ``mechanism_revision.artifact_premises_mismatch`` for a digest
            that is not the stored or the retained one, ``artifact_weights_mismatch``,
            ``artifact_pooling_mismatch`` or ``artifact_result_mismatch`` for a stored value that
            does not replay, ``artifact_unreplayable`` for premises that cannot be rebuilt, and
            ``artifact_kind_mismatch`` for another kind of artifact.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.mechanism_revision.consume_mechanism_revision_artifact",
        "antecedent.mechanism_revision.consume_mechanism_revision_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_premises_digest is not None,
    )
    execution = resolve_execution(execution)
    artifact = container_bytes(artifact)
    if not isinstance(artifact, (bytes, bytearray, memoryview)):
        raise CausalTypeError("artifact must be bytes")
    wire = json.loads(
        _unwrap(
            _native.mechanism_revision_consume(
                bytes(artifact),
                expected_premises_digest,
                _ledger_handle(ledger),
                cancel=execution.cancel,
            )
        )
    )
    return ConsumedRevision(
        premises_digest=wire["premises_digest"],
        lineage=_lineage(wire["lineage"]),
        memberships=tuple(wire["memberships"]),
        payload=wire["payload"],
    )
