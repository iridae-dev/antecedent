"""General cross-world selective execution over a fully declared finite SCM.

Counterfactual and natural / path-specific quantities are computed from **coupled worlds**:
each unit's exogenous posterior given its factual evidence is enumerated exactly once, and every
named world is evaluated under that same posterior state. The pipeline keeps its stages separate
(mechanism fitting, factual abduction, exogenous draws, action-specific prediction, summary):

* an **action-only change** (new worlds, routes or quantity) reuses the retained abduction, and
  the observed work counters (:attr:`ExecutionResult.work`) show it was not redone;
* changed factual evidence, a changed mechanism parameter, graph, population or history rebuilds
  it;
* independently drawn world noise is never paired as a counterfactual joint law: a cross-world
  event with ``coupling="independent_world_noise"`` or an undeclared coupling raises
  ``joint_law_required``; another population or an incompatible history are scientific refusals
  naming what would support them (:func:`capability_matrix`, :func:`decide`);
* an exogenous term may feed several mechanisms (latent confounding in a model whose every
  mechanism and exogenous law is declared): it takes one value that every mechanism reading it
  sees in every world, so the counterfactual is enumerated with no identification question.
  Confounding whose mechanisms are not declared is ``cross_world_not_identified``; a declared
  model whose joint exogenous space exceeds the enumeration bound is executed exactly by
  variable elimination, without forming that space.

Every value is a ``point_only`` result of exact enumeration under the declared model (mechanism
adequacy is a premise, not a check). Intervals, posteriors and a sampled abduction are not supported:
:meth:`CrossWorldExecution.interval` and :meth:`CrossWorldExecution.posterior` always raise
``sampling_dependence_unknown`` and ``uncertainty_representation_insufficient``. :meth:`CrossWorldExecution.to_bytes` writes ``cross_world_execution_v1``;
:func:`consume_cross_world_execution_artifact` replays everything with a fresh executor and
refuses any edit. Every number, identity and refusal is computed in Rust.

**Whole-path uncertainty.** :meth:`CrossWorldExecution.whole_path_uncertainty` derives, from the
sealed request and result under a *declared* unit sampling, the spread of the unit values on the
abduction-action-prediction path: the enumerated posterior predictive variance of each unit, the
variance of the realized-outcome mean and, for an independent sample, the sampling variance of
the mean unit probability. Every source of uncertainty (structural, posterior, sampling,
numerical) is listed with what the path does with it. The result is an ``uncalibrated_spread``.
:meth:`CrossWorldExecution.measured_interval` turns the declared spread into an interval,
annotated by its calibration slot and conditional on the declared model;
the unqualified interval, a posterior reading and a sampled abduction stay closed. The account
is derived from the artifact bytes, never trusted: another set of units,
mechanisms, quantity or unit sampling is refused by :meth:`WholePathAccount.verify_against`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from . import _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._deprecation import fields_deprecated
from ._refusal import StructuredRefusal, raise_refusal
from ._scientific import ScientificResult
from .errors import CausalTypeError, CausalValueError
from .execution import Execution, resolve_execution
from .outcomes import Answer, outcome_operation, require_success

if TYPE_CHECKING:
    from ._artifact_protocol import ExportedArtifact

__all__ = [
    "CapabilityRow",
    "ConsumedCrossWorldExecution",
    "CrossWorldExecution",
    "CrossWorldExecutionRefusal",
    "CrossWorldExecutor",
    "CrossWorldRequest",
    "EnvelopeMember",
    "EnvelopeResult",
    "ExecutionResult",
    "ExogenousTerm",
    "FactualUnit",
    "FiniteSCM",
    "FiniteVariable",
    "MeasuredCrossWorldInterval",
    "SourceAccount",
    "UnitEnvelope",
    "UnitSpread",
    "WholePathAccount",
    "World",
    "WorldRoute",
    "capability_matrix",
    "consume_cross_world_execution_artifact",
    "decide",
    "joint_probability",
    "mean_contrast",
    "probability",
    "seal",
]


def _run(execution: Execution | None, operation: Callable[..., Any], /, *args: Any) -> Any:
    """Run a native cross-world entry under ``execution``; its token is the cancellation."""
    runner = resolve_execution(execution)
    return runner._call(operation, *args, runner.cancel)


class CrossWorldExecutionRefusal(StructuredRefusal):
    """A typed scientific refusal of a cross-world request.

    A :class:`~antecedent.errors.CausalUnsupportedError` with a registered ``reason_code``
    (``cross_world_not_identified``, ``joint_law_required``, ``not_supported``,
    ``route_not_supported``, ``invalid_argument``) and a ``cross_world_execution.*`` or
    ``joint_law_propagation.*`` ``detail``; ``remedy`` names the declaration that would support
    the request and ``missing`` the unmet prerequisites.
    """

    def __init__(self, refusal: Mapping[str, Any], *, text: str | None = None) -> None:
        super().__init__(refusal, text=text)
        #: Unmet prerequisites the refusal names (empty when none applies).
        self.missing: tuple[str, ...] = tuple(refusal.get("missing", ()))


def _refuse(payload: str | None) -> None:
    raise_refusal(payload, CrossWorldExecutionRefusal)


def _text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CausalValueError(f"{what} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ExogenousTerm:
    """A finite exogenous term with its state probabilities."""

    name: str
    pmf: tuple[float, ...]


@dataclass(frozen=True)
class FiniteVariable:
    """A finite variable and its mechanism table.

    ``table[u * n_cfg + cfg]`` is the level for exogenous state ``u`` and parent configuration
    ``cfg``, the mixed-radix index of the parent levels (first parent most significant).
    ``parents`` and ``exogenous`` may be names or indices.
    """

    name: str
    levels: int
    parents: tuple[str | int, ...]
    exogenous: str | int
    table: tuple[int, ...]


@dataclass(frozen=True)
class FiniteSCM:
    """A fully declared static SCM over finite variables, for one population and history.

    Every mechanism and every exogenous law is given. An exogenous term may be named by several
    variables; it then takes one value that all of them read, in the factual and every
    counterfactual world.
    """

    population: str
    history: str
    exogenous: tuple[ExogenousTerm, ...]
    variables: tuple[FiniteVariable, ...]


@dataclass(frozen=True)
class FactualUnit:
    """One unit's factual evidence as ``{variable: level}`` (possibly empty)."""

    unit: str
    observed: Mapping[str | int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class WorldRoute:
    """A cross-world route: ``child`` reads ``parent`` from world ``source``."""

    parent: str | int
    child: str | int
    source: str | int


@dataclass(frozen=True)
class World:
    """A named world: hard interventions ``{variable: level}`` and cross-world routes."""

    name: str
    interventions: Mapping[str | int, int] = field(default_factory=dict)
    routes: tuple[WorldRoute, ...] = ()


@dataclass(frozen=True)
class _Quantity:
    kind: str
    atoms: tuple[tuple[str | int, str | int, int], ...] = ()
    plus: tuple[str | int, str | int] | None = None
    minus: tuple[str | int, str | int] | None = None


def probability(world: str | int, variable: str | int, level: int) -> _Quantity:
    """``P(variable = level in world | evidence)``."""
    return _Quantity("probability", atoms=((world, variable, level),))


def mean_contrast(
    plus: tuple[str | int, str | int], minus: tuple[str | int, str | int]
) -> _Quantity:
    """``E[V in world a] - E[V in world b]`` with the level index as the value."""
    return _Quantity("mean_contrast", plus=plus, minus=minus)


def joint_probability(atoms: Sequence[tuple[str | int, str | int, int]]) -> _Quantity:
    """The probability that every ``(world, variable, level)`` atom holds at once."""
    return _Quantity("joint_probability", atoms=tuple(atoms))


@dataclass(frozen=True)
class CrossWorldRequest:
    """A cross-world request over a fully declared finite SCM.

    ``coupling`` is ``shared_abduced_exogenous`` (every world reads the unit's one exogenous
    posterior state), ``independent_world_noise`` or ``undeclared``. ``reading`` is ``point``;
    ``interval`` and ``posterior`` are refused. ``evidence_history`` defaults to the SCM's.
    """

    scm: FiniteSCM
    units: tuple[FactualUnit, ...]
    worlds: tuple[World, ...]
    quantity: _Quantity
    coupling: str = "shared_abduced_exogenous"
    reading: str = "point"
    exogenous_inference: str = "exact_enumeration"
    target_population: str | None = None
    evidence_history: str | None = None

    def to_json(self) -> str:
        """The wire form handed to Rust (names resolved to indices)."""
        v_names = [v.name for v in self.scm.variables]
        e_names = [e.name for e in self.scm.exogenous]
        w_names = [w.name for w in self.worlds]

        def index(ref: str | int, names: list[str], what: str) -> int:
            if isinstance(ref, bool):
                raise CausalTypeError(f"{what} must be a name or an index")
            if isinstance(ref, int):
                return ref
            if ref in names:
                return names.index(ref)
            raise CausalValueError(f"unknown {what} `{ref}`")

        def v(ref: str | int) -> int:
            return index(ref, v_names, "variable")

        def w(ref: str | int) -> int:
            return index(ref, w_names, "world")

        def level(value: object, what: str) -> int:
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 256:
                raise CausalValueError(f"{what} must be a small non-negative integer")
            return value

        quantity = self.quantity
        wire: dict[str, Any] = {
            "scm": {
                "population": _text(self.scm.population, "population"),
                "history": _text(self.scm.history, "history"),
                "exogenous": [
                    {"name": e.name, "pmf": [float(p) for p in e.pmf]} for e in self.scm.exogenous
                ],
                "variables": [
                    {
                        "name": var.name,
                        "levels": var.levels,
                        "parents": [v(p) for p in var.parents],
                        "exogenous": index(var.exogenous, e_names, "exogenous term"),
                        "table": [level(t, "table entry") for t in var.table],
                    }
                    for var in self.scm.variables
                ],
            },
            "evidence_history": self.evidence_history or self.scm.history,
            "units": [
                {
                    "unit": u.unit,
                    "observed": sorted(
                        [v(k), level(val, "observed level")] for k, val in u.observed.items()
                    ),
                }
                for u in self.units
            ],
            "worlds": [
                {
                    "name": wd.name,
                    "interventions": sorted(
                        [v(k), level(val, "intervention level")]
                        for k, val in wd.interventions.items()
                    ),
                    "routes": [
                        {"parent": v(r.parent), "child": v(r.child), "source": w(r.source)}
                        for r in wd.routes
                    ],
                }
                for wd in self.worlds
            ],
            "quantity": {
                "kind": quantity.kind,
                "atoms": [
                    {"world": w(a[0]), "variable": v(a[1]), "level": level(a[2], "level")}
                    for a in quantity.atoms
                ],
                "plus": None
                if quantity.plus is None
                else [w(quantity.plus[0]), v(quantity.plus[1])],
                "minus": None
                if quantity.minus is None
                else [w(quantity.minus[0]), v(quantity.minus[1])],
            },
            "coupling": self.coupling,
            "exogenous": self.exogenous_inference,
            "target_population": self.target_population,
            "reading": self.reading,
        }
        return json.dumps(wire, allow_nan=False)


@dataclass(frozen=True)
class CapabilityRow:
    """One row of the theorem-scoped capability matrix."""

    id: str
    quantity: str
    model: str
    conditioning: tuple[str, ...]
    history: tuple[str, ...]
    evidence: tuple[str, ...]
    population: str
    coupling: str
    status: str
    route: str
    theorem: str
    refusal_code: str | None
    refusal_detail: str | None
    remedy: str


def capability_matrix() -> tuple[CapabilityRow, ...]:
    """The capability matrix: what is executed, what keeps its own route, what is not supported."""
    rows = json.loads(_native.cross_world_capability_matrix())
    return tuple(
        CapabilityRow(
            **{
                **row,
                "conditioning": tuple(row["conditioning"]),
                "history": tuple(row["history"]),
                "evidence": tuple(row["evidence"]),
            }
        )
        for row in rows
    )


def decide(
    *,
    quantity: str,
    model: str = "finite_markovian_scm",
    conditioning: str = "factual_evidence",
    interventions: str = "hard",
    population: str = "single",
    history: str = "no_history",
    evidence: str = "declared_mechanisms",
) -> dict[str, str]:
    """Decide a matrix cell.

    Returns ``{"id", "status", "route", "coupling"}`` of the supported row.

    Raises:
        CrossWorldExecutionRefusal: the request is outside every executed row; the refusal names
            the unsupported row or dimension and what would open it.
    """
    row, refusal = _native.cross_world_decide(
        quantity, model, conditioning, interventions, population, history, evidence
    )
    _refuse(refusal)
    assert row is not None
    return dict(json.loads(row))


@dataclass(repr=False, frozen=True)
class UnitAnswer(ScientificResult):
    """One unit's value and ``P(evidence)``."""

    unit: str
    value: float
    evidence_probability: float


@dataclass(repr=False, frozen=True)
class ExecutionResult(ScientificResult):
    """The answer of one execution.

    ``work`` holds the observed counters of *this* call (``abductions``, ``abductions_reused``,
    ``world_predictions``, ``shared_draws``, ``mechanism_fits``, ...); ``stages`` the identity and
    ``declared`` / ``computed`` / ``reused`` status of each stage.
    """

    matrix_row: str
    value: float
    label: str
    units: tuple[UnitAnswer, ...]
    stages: tuple[Mapping[str, str], ...]
    work: Mapping[str, int]
    receipt: Mapping[str, str]

    @property
    def answer(self) -> Answer:
        return Answer("point", value=self.value, detail=self.label)

    @classmethod
    def _from(cls, info: Mapping[str, Any]) -> ExecutionResult:
        return cls(
            matrix_row=info["matrix_row"],
            value=info["value"],
            label=info["label"],
            units=tuple(UnitAnswer(**u) for u in info["units"]),
            stages=tuple(info["stages"]),
            work=dict(info["work"]),
            receipt=dict(info["receipt"]),
        )


@dataclass(frozen=True)
class EnvelopeMember:
    """One declared parameterisation's point value (index 0 is the request's own)."""

    index: int
    value: float


@dataclass(frozen=True)
class UnitEnvelope:
    """One unit's range over the declared set."""

    unit: str
    lower: float
    upper: float


@dataclass(repr=False, frozen=True)
class EnvelopeResult(ScientificResult):
    """The range of the exact point value over a finite declared set of parameterisations.

    It is exactly the range over the declared members, each executed by the exact point row;
    it says nothing about parameter values between or beyond them.
    """

    lower: float
    upper: float
    lower_member: int
    upper_member: int
    members: tuple[EnvelopeMember, ...]
    units: tuple[UnitEnvelope, ...]
    label: str

    @property
    def answer(self) -> Answer:
        return Answer("bounds", bounds=(self.lower, self.upper), detail=self.label)

    @classmethod
    def _from(cls, info: Mapping[str, Any]) -> EnvelopeResult:
        return cls(
            lower=info["lower"],
            upper=info["upper"],
            lower_member=info["lower_member"],
            upper_member=info["upper_member"],
            members=tuple(EnvelopeMember(**m) for m in info["members"]),
            units=tuple(UnitEnvelope(**u) for u in info["units"]),
            label=info["label"],
        )


class CrossWorldExecutor:
    """A selective executor that retains abductions across calls.

    A request whose mechanisms and factual evidence are unchanged reuses the retained abduction
    and shared exogenous states; ``execute(...).work["abductions"]`` is then ``0``.
    """

    def __init__(self, _native_executor: Any = None) -> None:
        self._native = (
            _native_executor if _native_executor is not None else _native.CrossWorldExecutor()
        )

    @outcome_operation
    def execute(
        self, request: CrossWorldRequest, *, execution: Execution | None = None
    ) -> ExecutionResult:
        """Execute a request on this executor, reusing matching retained abductions.

        The request is compiled as the ``CrossWorldFiniteExecution`` cell and gated, then run
        on the executor this object already holds.
        """
        if not isinstance(request, CrossWorldRequest):
            raise CausalTypeError("request must be a CrossWorldRequest")
        payload, refusal = _run(execution, self._native.execute, request.to_json())
        _refuse(refusal)
        assert payload is not None
        return ExecutionResult._from(json.loads(payload))

    @outcome_operation
    def execute_envelope(
        self,
        request: CrossWorldRequest,
        alternatives: Sequence[FiniteSCM],
        *,
        execution: Execution | None = None,
    ) -> EnvelopeResult:
        """The range of the point value over the request's own SCM and each alternative.

        ``alternatives`` are SCMs of the same structure (variables, parents and tables) with
        other exogenous laws or populations declared by the caller. The request is executed
        under the envelope reading on the ``CrossWorldFiniteExecution`` cell, reusing this
        executor's retained abductions.
        """
        if not isinstance(request, CrossWorldRequest):
            raise CausalTypeError("request must be a CrossWorldRequest")
        scms = tuple(alternatives)
        if not all(isinstance(scm, FiniteSCM) for scm in scms):
            raise CausalTypeError("alternatives must be FiniteSCM values")
        wire = json.loads(replace(request, reading="envelope").to_json())
        members = [json.loads(replace(request, scm=scm).to_json())["scm"] for scm in scms]
        payload, refusal = _run(
            execution,
            self._native.execute_envelope,
            json.dumps(wire, allow_nan=False),
            json.dumps(members, allow_nan=False),
        )
        _refuse(refusal)
        assert payload is not None
        return EnvelopeResult._from(json.loads(payload))

    def retained_len(self) -> int:
        """Number of retained abductions."""
        return int(self._native.retained_len())

    def counters(self) -> Mapping[str, int]:
        """Cumulative observed work of successful executions."""
        return dict(json.loads(self._native.counters()))

    def clear(self) -> None:
        """Drop every retained abduction (a process boundary)."""
        self._native.clear()

    @classmethod
    def from_artifact(
        cls,
        data: bytes,
        *,
        expected_identity: Mapping[str, str] | None = None,
        execution: Execution | None = None,
    ) -> CrossWorldExecutor:
        """An executor warmed by an artifact's verified abductions (a supported resume)."""
        data = container_bytes(data)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise CausalTypeError("data must be bytes")
        identity = None if expected_identity is None else json.dumps(dict(expected_identity))
        parsed, refusal = _run(
            execution, _native.CrossWorldExecutor.from_artifact, bytes(data), identity
        )
        _refuse(refusal)
        assert parsed is not None
        return cls(parsed[0])


@dataclass(repr=False, frozen=True)
class ConsumedCrossWorldExecution(ScientificResult):
    """A consumed artifact: replayed result, identity and shared exogenous states."""

    result: ExecutionResult
    identity: Mapping[str, str]
    matrix_row: str
    inference_claim: str
    shared_draws: tuple[Mapping[str, Any], ...]

    @property
    def answer(self) -> Answer:
        return self.result.answer


def _consumed(summary: str) -> ConsumedCrossWorldExecution:
    info = json.loads(summary)
    return ConsumedCrossWorldExecution(
        result=ExecutionResult._from(info["result"]),
        identity=dict(info["identity"]),
        matrix_row=info["matrix_row"],
        inference_claim=info["inference_claim"],
        shared_draws=tuple(info["shared_draws"]),
    )


class CrossWorldExecution(ScientificResult):
    """A sealed execution: the answer, its identities and the exportable artifact."""

    def __init__(self, data: bytes, consumed: ConsumedCrossWorldExecution) -> None:
        data = container_bytes(data)
        self._data = data
        self._consumed = consumed

    @property
    def answer(self) -> Answer:
        return self.result.answer

    def to_dict(self) -> dict[str, Any]:
        return self._consumed.to_dict()

    @property
    def result(self) -> ExecutionResult:
        """The answer."""
        return self._consumed.result

    @property
    def value(self) -> float:
        """The point value (mean over units)."""
        return self._consumed.result.value

    @property
    def identity(self) -> Mapping[str, str]:
        """Identity digests of the declarations and stages."""
        return self._consumed.identity

    @property
    def shared_draws(self) -> tuple[Mapping[str, Any], ...]:
        """Each unit's shared exogenous states."""
        return self._consumed.shared_draws

    @artifact_export
    def export(self) -> ExportedArtifact[ConsumedCrossWorldExecution]:
        """The sealed execution container, suitable for shared artifact dispatch."""
        return artifact_from_receipt(self, self._data)

    def to_bytes(self) -> bytes:
        """The ``cross_world_execution_v1`` artifact bytes."""
        return self._data

    def interval(self) -> None:
        """Always raises ``sampling_dependence_unknown``: no unit sampling is declared."""
        _refuse(_native.cross_world_unsupported_reading("interval"))

    def posterior(self) -> None:
        """Always raises ``uncertainty_representation_insufficient``."""
        _refuse(_native.cross_world_unsupported_reading("posterior"))

    @outcome_operation
    def whole_path_uncertainty(
        self,
        unit_sampling: Literal["fixed_units", "independent_sample"],
        *,
        execution: Execution | None = None,
    ) -> WholePathAccount:
        """The uncalibrated whole-path spread of this execution under a declared unit sampling.

        ``fixed_units``: the units are the whole set the claim is about; the mean is the
        estimand and has no sampling variance. ``independent_sample``: the units are an
        independent sample of a population and the claim is about the population mean of the unit
        probabilities. The derivation re-abduces and re-predicts every unit from the sealed
        request and requires every unit value and the mean to equal the executed result bit for
        bit.

        Raises:
            CrossWorldExecutionRefusal: undeclared unit sampling
                (``sampling_dependence_unknown``), a sampled or transported request
                (``not_supported``), a coupling the joint-law rule does not support, units
                with shared evidence declared independent, an exceeded bound, or cancellation.
        """
        return _whole_path(self, unit_sampling, execution)

    @outcome_operation
    def measured_interval(
        self,
        unit_sampling: Literal["fixed_units", "independent_sample"],
        *,
        execution: Execution | None = None,
    ) -> MeasuredCrossWorldInterval:
        """The interval of the executed quantity under a declared unit sampling.

        Always reported; ``calibration`` annotates it with the status of the whole-path coverage
        records for this model class, quantity, unit sampling and unit count. The interval is a statement conditional on the
        declared mechanisms being the truth: ``independent_sample`` covers the population mean of
        the unit counterfactual probabilities; ``fixed_units`` covers the mean of the realized
        counterfactual outcomes of these units. A posterior statement and a sampled abduction stay
        closed: with declared mechanisms the exogenous posterior is exact.

        Raises:
            CrossWorldExecutionRefusal: ``estimator_inference_mismatch`` (sampled abduction),
                ``transport_not_certified`` (transported request),
                ``uncertainty_representation_insufficient`` (no determined variance), or any
                refusal of :meth:`whole_path_uncertainty`.
        """
        if unit_sampling not in ("fixed_units", "independent_sample"):
            raise CausalValueError(
                f"unit_sampling is 'fixed_units' or 'independent_sample'; got {unit_sampling!r}"
            )
        payload, refusal = _run(
            execution,
            _native.cross_world_measured_interval,
            self.to_bytes(),
            unit_sampling,
            json.dumps(dict(self.identity)),
        )
        _refuse(refusal)
        assert payload is not None
        info = json.loads(payload)
        return MeasuredCrossWorldInterval(
            scalar=str(info["scalar"]),
            point=float(info["point"]),
            lower=float(info["lower"]),
            upper=float(info["upper"]),
            level=float(info["level"]),
            unit_sampling=str(info["unit_sampling"]),
            record_id=None if info["record_id"] is None else str(info["record_id"]),
            calibration=dict(info["calibration"]),
            label=str(info["label"]),
            _measurement=info.get("measurement"),
        )


@fields_deprecated(calibration="measurement")
@dataclass(repr=False, frozen=True, slots=True, eq=False)
class MeasuredCrossWorldInterval(ScientificResult):
    """A whole-path interval bound to its coverage record, conditional on the declared model."""

    scalar: str
    point: float
    lower: float
    upper: float
    level: float
    unit_sampling: str
    record_id: str | None
    calibration: Mapping[str, Any]
    label: str
    _measurement: Any = field(default=None, repr=False, compare=False)


@outcome_operation
def seal(
    request: CrossWorldRequest,
    *,
    artifact_id: str = "cross-world-execution",
    execution: Execution | None = None,
) -> CrossWorldExecution:
    """Execute with a fresh executor and seal the answer, declarations and shared states.

    Raises:
        CrossWorldExecutionRefusal: the request is outside the matrix or lacks a supported
            coupling (see :func:`decide`).
    """
    if not isinstance(request, CrossWorldRequest):
        raise CausalTypeError("request must be a CrossWorldRequest")
    parts, refusal = _run(
        execution, _native.cross_world_seal, request.to_json(), _text(artifact_id, "artifact_id")
    )
    _refuse(refusal)
    assert parts is not None
    data, summary = parts
    if not math.isfinite(json.loads(summary)["result"]["value"]):
        raise CausalValueError("non-finite cross-world value")
    return CrossWorldExecution(bytes(data), _consumed(summary))


@outcome_operation
@artifact_consumer(
    proof="cross_world_execution.consume_cross_world_execution_artifact: independent semantic consumer checks declarations, identities and stored result; recomputes the scientific result",
    replayable=True,
    input="data",
)
def consume_cross_world_execution_artifact(
    data: bytes,
    *,
    expected_identity: Mapping[str, str] | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> ConsumedCrossWorldExecution:
    """Replay an artifact with a fresh executor and refuse any difference.

    Raises:
        CrossWorldExecutionRefusal: an edited, truncated or foreign artifact, a retained
            identity that differs, or a declaration the matrix or the joint-law rule no longer
            supports.
    """
    _retained.admit(
        data,
        retained_identity,
        "antecedent.cross_world_execution.consume_cross_world_execution_artifact",
        "antecedent.cross_world_execution.consume_cross_world_execution_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    data = container_bytes(data)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise CausalTypeError("data must be bytes")
    identity = None if expected_identity is None else json.dumps(dict(expected_identity))
    summary, refusal = _run(execution, _native.cross_world_consume, bytes(data), identity)
    _refuse(refusal)
    assert summary is not None
    return _consumed(summary)


# --------------------------------------------------------------------------- whole path


@dataclass(frozen=True, slots=True)
class UnitSpread:
    """One unit's counterfactual quantity ``value`` and its predictive variance under the
    unit's exogenous posterior with shared exogenous states."""

    unit: str
    value: float
    predictive_variance: float


@dataclass(frozen=True, slots=True)
class SourceAccount:
    """One source of uncertainty and what the path does with it.

    ``treatment`` is ``premise`` (declared, not propagated, not estimable by this row),
    ``exact`` (exact by enumeration, with the observed weight defect), ``propagated`` (into a
    ``variance``), ``not_applicable`` or ``unavailable`` (both with a ``reason``).
    """

    source: Literal["structural", "posterior", "sampling", "numerical"]
    treatment: Mapping[str, Any]


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class WholePathAccount(ScientificResult):
    """The whole-path uncertainty account of an executed cross-world row.

    ``label`` is always ``uncalibrated_spread``: a labelled diagnostic, never an interval or a
    posterior. ``value`` is the mean of the unit values (identical to the executed result);
    ``realized_mean_predictive_variance`` is ``sum v_i / n^2`` and
    ``unit_mean_sampling_variance`` is ``s^2 / n`` of the unit values, present only for an
    independent sample of at least two units. ``execution_receipt_digest`` binds the account to
    the execution it was derived from.
    """

    label: str
    unit_sampling: str
    value: float
    units: tuple[UnitSpread, ...]
    realized_mean_predictive_variance: float
    realized_mean_standard_error: float
    unit_mean_sampling_variance: float | None
    unit_mean_standard_error: float | None
    sources: tuple[SourceAccount, ...]
    routes: tuple[str, ...]
    identity: str
    execution_receipt_digest: str

    def source(self, name: str) -> SourceAccount:
        """The account of one source."""
        for item in self.sources:
            if item.source == name:
                return item
        raise CausalValueError(f"no uncertainty source {name!r}")

    def verify_against(
        self, cross_world: CrossWorldExecution, *, execution: Execution | None = None
    ) -> None:
        """Derive the account again from ``execution`` and require it to equal this one.

        A stored account of other units, mechanisms, quantity or unit sampling is refused
        (``cross_world_uncertainty.account_mismatch``), never annotated.
        """
        cross_world = require_success(cross_world)
        if not isinstance(cross_world, CrossWorldExecution):
            raise CausalTypeError("cross_world must be a CrossWorldExecution")
        _refuse(
            _run(
                execution,
                _native.cross_world_whole_path_verify,
                cross_world.to_bytes(),
                self.unit_sampling,
                self.identity,
                self.execution_receipt_digest,
                json.dumps(dict(cross_world.identity)),
            )
        )

    def interval(self) -> None:
        """Always raises ``sampling_dependence_unknown``: a spread is not an interval."""
        _refuse(_native.cross_world_unsupported_reading("interval"))

    def posterior(self) -> None:
        """Always raises ``uncertainty_representation_insufficient``: a spread is not a posterior."""
        _refuse(_native.cross_world_unsupported_reading("posterior"))


def _whole_path(
    cross_world: CrossWorldExecution, unit_sampling: str, execution: Execution | None
) -> WholePathAccount:
    if unit_sampling not in ("fixed_units", "independent_sample", "undeclared"):
        raise CausalValueError(
            f"unit_sampling is 'fixed_units' or 'independent_sample'; got {unit_sampling!r}"
        )
    payload, refusal = _run(
        execution,
        _native.cross_world_whole_path,
        cross_world.to_bytes(),
        unit_sampling,
        json.dumps(dict(cross_world.identity)),
    )
    _refuse(refusal)
    assert payload is not None
    info = json.loads(payload)
    return WholePathAccount(
        label=str(info["label"]),
        unit_sampling=str(info["unit_sampling"]),
        value=float(info["value"]),
        units=tuple(
            UnitSpread(u["unit"], float(u["value"]), float(u["predictive_variance"]))
            for u in info["units"]
        ),
        realized_mean_predictive_variance=float(info["realized_mean_predictive_variance"]),
        realized_mean_standard_error=float(info["realized_mean_standard_error"]),
        unit_mean_sampling_variance=info["unit_mean_sampling_variance"],
        unit_mean_standard_error=info["unit_mean_standard_error"],
        sources=tuple(SourceAccount(s["source"], dict(s["treatment"])) for s in info["sources"]),
        routes=tuple(info["routes"]),
        identity=str(info["identity"]),
        execution_receipt_digest=str(info["execution_receipt_digest"]),
    )
