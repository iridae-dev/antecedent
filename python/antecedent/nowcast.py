"""Mixed-frequency nowcasts and probabilistic reconciliation of their predictive law.

A nowcast is declared once: a linear-Gaussian state-space model, latent series read from its
states, observed series at their own frequencies (a quarterly sum, a monthly mean, an
end-of-window value, each a window aggregate of a latent series), data with ``NaN`` for a value
that is not observed, and the functionals whose joint predictive law is wanted::

    import numpy as np
    from antecedent import nowcast as nc

    model = nc.StateSpace(
        transition=[[1.0]], disturbance_loading=[[1.0]], state_cov=[[1.0]],
        initial_mean=[0.0], initial_cov=[[1.0]],
    )
    declaration = nc.NowcastDeclaration(
        model=model,
        clock=3,                                         # three monthly periods
        latent=[nc.LatentSeries.selecting("x", 1, 0)],
        observed=[
            nc.ObservedSeries("indicator", "x", "end_of_window", values=[1.0, 2.0, np.nan],
                              variance=1.0),             # the last month is the ragged edge
            nc.ObservedSeries("gdp", "x", "sum", window=3, values=[np.nan], variance=1.0),
        ],
        targets=[nc.WindowTarget("quarter_sum", "x", "sum", start=0, length=3)],
        scope=nc.Scope("population", "regime", "units"),
    )
    result = nc.nowcast(declaration)
    result.mean            # array([3.6])    (hand-computed Kalman result)
    result.covariance      # array([[4.6]])

What is decided here, and what is not:

* **The parameters are declared, not estimated.** The transition, the state and initial
  covariances and the observation variances are inputs. Neither the model nor this route fits
  them; fitting is a separate capability and nothing here stands in for it.
* **A value that is not observed is skipped.** ``NaN`` (or a window that runs past the clock under
  ``allow_incomplete_trailing``) is a missing observation: never imputed, padded, or cut back to the
  shortest series. A scalar the model already determines exactly and the data contradict is
  listed in :attr:`NowcastResult.inconsistent`, not absorbed.
* **The law has an identity** that covers the model, the observation design, the loading, the
  data, the targets and the scope (:attr:`NowcastResult.plan_identity` for the plan,
  :attr:`NowcastResult.law_identity` for the predictive law). Draws are taken on request
  (:meth:`NowcastResult.draws`) under a draw-index alignment: draw ``i`` depends only on
  ``(seed, i)``, and draws never enter the law identity.
* **Reconciliation** is over a declared aggregation structure (:class:`ReconciliationPlan`): the
  summing rows are stated from named bottom series, never inferred from names or data. The base
  law is sampled, the one minimum-trace map for the declared error covariance
  (:class:`ErrorCovariance`) is applied to every joint draw, and a draw set that is not coherent
  with the structure is refused. The reconciled law has its own identity; its lineage names the
  base law. The method assumes unbiased base forecasts; that premise is the caller's and is not
  repaired. An assessment of the base law does not carry over to the reconciled one.
* **Artifact.** :meth:`NowcastResult.export` seals the declaration, the plan identity and the
  result; :func:`consume_nowcast_artifact` recompiles, recomputes the identity and replays the
  route to identical result bits.

Every number, identity and refusal is computed in Rust; this module builds the declaration and
presents the result. A refusal is a :class:`NowcastRefusal` with a registered ``reason_code``,
a ``nowcast.*`` or ``reconciliation.*`` ``detail`` and a remedy.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from . import _native, _retained
from ._artifact_protocol import ExportedArtifact, artifact_consumer, container_bytes
from ._freeze import thaw
from ._refusal import StructuredRefusal, raise_refusal
from ._scientific import ScientificResult
from ._validate import name as _name
from .errors import CausalTypeError, CausalValueError
from .evidence_ledger import EvidenceLedger, Lineage, SourceDeclaration
from .execution import Execution, native_controls, resolve_execution
from .measurement import Measurement, measurement_of

__all__ = [
    "ErrorCovariance",
    "InconsistentScalar",
    "LatentSeries",
    "NowcastDeclaration",
    "NowcastRefusal",
    "NowcastResult",
    "ObservedSeries",
    "PreparedNowcast",
    "PreparedForecast",
    "Reconciliation",
    "ReconciliationPlan",
    "Scope",
    "StateSpace",
    "StructureRow",
    "WeightedTarget",
    "WindowTarget",
    "consume_nowcast_artifact",
    "nowcast",
    "prepare",
    "reconcile_law",
]

_WINDOW_KINDS = ("sum", "mean", "end_of_window")


class NowcastRefusal(StructuredRefusal):
    """A typed refusal of a nowcast or its reconciliation.

    A :class:`~antecedent.errors.CausalUnsupportedError` carrying the first refusal's registered
    ``reason_code``, namespaced ``detail`` (``nowcast.*`` or ``reconciliation.*``), ``offending``
    subject and ``remedy``. ``refusals`` holds every refusal; :attr:`details` lists their details.
    """

    def __init__(self, refusal: Mapping[str, Any], *, text: str | None = None) -> None:
        super().__init__(refusal, text=text)
        listed = refusal.get("refusals")
        self.refusals: tuple[Mapping[str, Any], ...] = tuple(listed) if listed else (refusal,)

    @property
    def details(self) -> tuple[str, ...]:
        """The namespaced detail of every refusal."""
        return tuple(str(item["detail"]) for item in self.refusals)


# --------------------------------------------------------------------------- helpers


def _real(value: object, what: str) -> float:
    if isinstance(value, (bool, str)) or not hasattr(value, "__float__"):
        raise CausalTypeError(f"{what} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise CausalValueError(f"{what} must be finite")
    return number


def _count(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise CausalTypeError(f"{what} must be a non-negative integer")
    return int(value)


def _array(value: object, what: str, ndim: int) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise CausalTypeError(f"{what} must be a numeric array") from None
    if array.ndim != ndim:
        raise CausalValueError(f"{what} must be a {ndim}-dimensional array, got {array.ndim}")
    if not np.all(np.isfinite(array)):
        raise CausalValueError(f"{what} must be finite")
    return array


def _flat(array: np.ndarray) -> list[float]:
    return [float(v) for v in array.reshape(-1)]


def _kind(value: object) -> str:
    if value not in _WINDOW_KINDS:
        raise CausalValueError(f"window kind must be one of {', '.join(_WINDOW_KINDS)}")
    return str(value)


def _run(execution: Execution | None, operation: Any, *args: Any) -> Any:
    """Run one native operation under ``execution`` and raise its refusal, if any."""
    execution = resolve_execution(execution)
    value, refusal = execution._call(
        operation, *args, **native_controls(execution, cancel="cancel", memory="memory_limit_bytes")
    )
    raise_refusal(refusal, NowcastRefusal)
    return value


def _dumps(value: object) -> str:
    return json.dumps(thaw(value), allow_nan=False, separators=(",", ":"))


# --------------------------------------------------------------------------- declaration


@dataclass(frozen=True, slots=True, eq=False)
class StateSpace:
    """A linear-Gaussian state equation with declared parameters.

    ``alpha_{t+1} = T alpha_t + c_t + R eps_t``, ``eps_t ~ N(0, Q)``, ``alpha_0 ~ N(a0, P0)``.
    ``transition`` is ``T`` (``n x n``), ``disturbance_loading`` is ``R`` (``n x r``),
    ``state_cov`` is ``Q`` (``r x r``), ``initial_mean`` is ``a0`` (``n``) and ``initial_cov`` is
    ``P0`` (``n x n``). ``state_input`` is the optional deterministic input ``c_t`` (one row of
    ``n`` entries per period). The parameters are declared: nothing is estimated.
    """

    transition: Any
    disturbance_loading: Any
    state_cov: Any
    initial_mean: Any
    initial_cov: Any
    state_input: Any = None

    def to_wire(self) -> dict[str, Any]:
        transition = _array(self.transition, "transition", 2)
        loading = _array(self.disturbance_loading, "disturbance_loading", 2)
        state_cov = _array(self.state_cov, "state_cov", 2)
        initial_mean = _array(self.initial_mean, "initial_mean", 1)
        initial_cov = _array(self.initial_cov, "initial_cov", 2)
        state_input = (
            np.zeros(0) if self.state_input is None else np.asarray(self.state_input, np.float64)
        )
        if not np.all(np.isfinite(state_input)):
            raise CausalValueError("state_input must be finite")
        return {
            "n_states": int(transition.shape[0]),
            "n_shocks": int(loading.shape[1]),
            "transition": _flat(transition),
            "disturbance_loading": _flat(loading),
            "state_cov": _flat(state_cov),
            "initial_mean": _flat(initial_mean),
            "initial_cov": _flat(initial_cov),
            "state_input": _flat(state_input),
        }


@dataclass(frozen=True, slots=True, eq=False)
class LatentSeries:
    """A latent series ``x_s = l_s' alpha``, named, read from the states by its ``loading``."""

    name: str
    loading: Any

    @classmethod
    def selecting(cls, name: str, n_states: int, state: int) -> LatentSeries:
        """The latent series that is state coordinate ``state`` of ``n_states``."""
        loading = np.zeros(_count(n_states, "n_states"))
        if not 0 <= state < loading.size:
            raise CausalValueError("state is not a coordinate of the model")
        loading[state] = 1.0
        return cls(name, loading)

    def to_wire(self) -> dict[str, Any]:
        return {
            "name": _name(self.name, "latent series name"),
            "loading": _flat(_array(self.loading, "loading", 1)),
        }


@dataclass(frozen=True, slots=True, eq=False)
class ObservedSeries:
    """A series observed through window aggregates of a latent series, with its values.

    Window ``k`` covers clock periods ``offset + k * stride .. offset + k * stride + window`` and
    is the observation ``name[k]``. A quarterly sum on a monthly clock is ``kind="sum"`` with
    ``window=3`` (``stride`` defaults to ``window``); a monthly indicator is ``window=1``.
    ``values`` holds one value per window, ``NaN`` for a window that is not observed (a ragged
    edge or a missing value): nothing is imputed or padded. ``variance`` is the observation noise
    variance of every window value. With ``allow_incomplete_trailing`` a trailing window that runs
    past the clock is kept as not yet observable; otherwise it is refused.
    """

    name: str
    latent: str
    kind: str
    values: Any
    variance: float
    window: int = 1
    stride: int | None = None
    offset: int = 0
    allow_incomplete_trailing: bool = False

    def to_wire(self) -> dict[str, Any]:
        values = np.asarray(self.values, dtype=np.float64).reshape(-1)
        if np.any(np.isinf(values)):
            raise CausalValueError("values must be finite or NaN (not observed)")
        return {
            "name": _name(self.name, "observed series name"),
            "latent": _name(self.latent, "latent series name"),
            "kind": _kind(self.kind),
            "length": _count(self.window, "window"),
            "stride": _count(self.window if self.stride is None else self.stride, "stride"),
            "offset": _count(self.offset, "offset"),
            "allow_incomplete_trailing": bool(self.allow_incomplete_trailing),
            "variance": _real(self.variance, "variance"),
            "values": [None if math.isnan(v) else float(v) for v in values],
        }


@dataclass(frozen=True, slots=True)
class WindowTarget:
    """A window aggregate of one latent series over clock periods ``start .. start + length``.

    The window must lie inside the clock.
    """

    name: str
    latent: str
    kind: str
    start: int
    length: int

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": "window",
            "name": _name(self.name, "target name"),
            "latent": _name(self.latent, "latent series name"),
            "window_kind": _kind(self.kind),
            "start": _count(self.start, "start"),
            "length": _count(self.length, "length"),
        }


@dataclass(frozen=True, slots=True)
class WeightedTarget:
    """A weighted combination of latent series at declared periods.

    ``terms`` is a sequence of ``(latent, period, weight)``.
    """

    name: str
    terms: Sequence[tuple[str, int, float]]

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": "weighted",
            "name": _name(self.name, "target name"),
            "terms": [
                {
                    "latent": _name(latent, "latent series name"),
                    "period": _count(period, "period"),
                    "weight": _real(weight, "weight"),
                }
                for latent, period, weight in self.terms
            ],
        }


@dataclass(frozen=True, slots=True)
class Scope:
    """The coordinates the law is declared under.

    A law is never taken for a law of another population, regime, units or intervention.
    ``evidence`` holds identities (64-character hex digests) of the evidence records the law is
    assessed with.
    """

    population: str
    regime: str
    units: str
    intervention: str = "none"
    evidence: Sequence[str] = ()

    def to_wire(self) -> dict[str, Any]:
        return {
            "population": _name(self.population, "population"),
            "regime": _name(self.regime, "regime"),
            "units": _name(self.units, "units"),
            "intervention": _name(self.intervention, "intervention"),
            "evidence": [str(e) for e in self.evidence],
        }


@dataclass(frozen=True, slots=True, eq=False)
class ErrorCovariance:
    """The estimator of the base-forecast error covariance ``W`` of a reconciliation.

    Build one with :meth:`identity` (``W = I``, ordinary least squares), :meth:`variance_scaling`
    (a declared diagonal, one variance per structure row: the aggregates in declared order, then
    the bottom series in declared order) or :meth:`shrinkage` (shrinkage toward the diagonal
    estimated from declared error rows).
    """

    kind: str
    variances: Any = None
    names: Sequence[str] = ()
    errors: Any = None

    @classmethod
    def identity(cls) -> ErrorCovariance:
        return cls("identity")

    @classmethod
    def variance_scaling(cls, variances: Any) -> ErrorCovariance:
        return cls("variance_scaling", variances=variances)

    @classmethod
    def shrinkage(cls, names: Sequence[str], errors: Any) -> ErrorCovariance:
        """``errors`` is ``rows x len(names)``: one column per named series."""
        return cls("shrinkage", names=tuple(names), errors=errors)

    def to_wire(self) -> dict[str, Any]:
        if self.kind == "identity":
            return {"kind": "identity"}
        if self.kind == "variance_scaling":
            return {
                "kind": "variance_scaling",
                "variances": _flat(_array(self.variances, "variances", 1)),
            }
        if self.kind == "shrinkage":
            errors = _array(self.errors, "errors", 2)
            return {
                "kind": "shrinkage",
                "names": [_name(n, "series name") for n in self.names],
                "rows": int(errors.shape[0]),
                "data": _flat(errors),
            }
        raise CausalValueError(f"unknown error covariance kind `{self.kind}`")


@dataclass(frozen=True, slots=True)
class StructureRow:
    """One aggregate row of a summing structure: ``name = sum of weight * bottom``."""

    name: str
    terms: Mapping[str, float]

    @classmethod
    def sum_of(cls, name: str, bottom: Sequence[str]) -> StructureRow:
        """The aggregate ``name`` as the plain sum of the ``bottom`` series."""
        return cls(name, {series: 1.0 for series in bottom})

    def to_wire(self) -> dict[str, Any]:
        return {
            "name": _name(self.name, "aggregate name"),
            "terms": [
                {"bottom": _name(b, "bottom series"), "weight": _real(w, "weight")}
                for b, w in self.terms.items()
            ],
        }


@dataclass(frozen=True, slots=True)
class ReconciliationPlan:
    """A declared aggregation structure and how its base-forecast errors are estimated.

    ``bottom`` are the bottom-level series in column order and ``aggregates`` the summing rows.
    Every coordinate of the base law is a row of the structure, by name: the aggregates and the
    bottom series. ``draws`` joint draws of the base law (stream ``seed``) are reconciled.
    """

    bottom: Sequence[str]
    aggregates: Sequence[StructureRow]
    covariance: ErrorCovariance = field(default_factory=ErrorCovariance.identity)
    draws: int = 1000
    seed: int = 0

    def to_wire(self) -> dict[str, Any]:
        return {
            "bottom": [_name(b, "bottom series") for b in self.bottom],
            "aggregates": [row.to_wire() for row in self.aggregates],
            "covariance": self.covariance.to_wire(),
            "draws": _count(self.draws, "draws"),
            "seed": _count(self.seed, "seed"),
        }

    def rolling_error_source(
        self, label: str, origins: Sequence[tuple[str, str]]
    ) -> SourceDeclaration:
        """Declare one pair of training and test source IDs for every shrinkage error row."""
        payload, refusal = _native.nowcast_rolling_error_source(
            _dumps(self.to_wire()),
            _name(label, "error source label"),
            list(origins),
        )
        raise_refusal(refusal, NowcastRefusal)
        assert payload is not None
        wire = json.loads(payload)
        return SourceDeclaration(wire["label"], wire["kind"], lineage=Lineage(wire["lineage"]))


@dataclass(frozen=True, slots=True, eq=False)
class NowcastDeclaration:
    """A nowcast: model, latent and observed series, targets, scope and optional reconciliation.

    ``clock`` is the number of periods of the base clock; it must cover every target window.
    ``smooth`` also returns the smoothed state means. ``reconciliation`` reconciles the
    predictive law over a declared aggregation structure in the same plan, result and artifact;
    every target must then be a row of the structure, by name.
    """

    model: StateSpace
    clock: int
    latent: Sequence[LatentSeries]
    observed: Sequence[ObservedSeries]
    targets: Sequence[WindowTarget | WeightedTarget]
    scope: Scope
    smooth: bool = False
    reconciliation: ReconciliationPlan | None = None

    def to_wire(self) -> dict[str, Any]:
        for target in self.targets:
            if not isinstance(target, (WindowTarget, WeightedTarget)):
                raise CausalTypeError("a target must be a WindowTarget or WeightedTarget")
        return {
            "model": self.model.to_wire(),
            "clock": _count(self.clock, "clock"),
            "latent": [series.to_wire() for series in self.latent],
            "observed": [series.to_wire() for series in self.observed],
            "targets": [target.to_wire() for target in self.targets],
            "scope": self.scope.to_wire(),
            "smooth": bool(self.smooth),
            "reconciliation": None
            if self.reconciliation is None
            else self.reconciliation.to_wire(),
        }


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class InconsistentScalar:
    """An observation the model contradicts: it determines the quantity exactly and the value
    differs. ``row`` is ``series[window]``, ``period`` the clock period, ``residual`` the
    difference from the determined value."""

    row: str
    period: int
    residual: float


class _ReportOwner:
    # Exclude the transient Rust owner from dataclass fields, repr and pickling.
    __slots__ = ("_native_report",)
    _native_report: _native.ReconciliationReport | None


@dataclass(frozen=True, slots=True, eq=False)
class Reconciliation(_ReportOwner):
    """A reconciliation of a law over a declared aggregation structure, with its lineage.

    :attr:`draws` (aggregates then bottom series, columns :attr:`row_names`) satisfy the
    structure to rounding. The reconciled law has its own :attr:`law_identity`, which differs
    from the base's; :attr:`base_law_identity` is the retained-draws law that was reconciled and
    :attr:`source_law_identity` the predictive law those draws were taken from. A check of the
    base law does not carry over. ``max_tolerance_ratio`` is the largest coherence violation as a
    fraction of its tolerance (a draw set above ``1`` is refused). The premise of the method,
    unbiased base forecasts, is the caller's and is not repaired.
    """

    row_names: tuple[str, ...]
    bottom_names: tuple[str, ...]
    estimator: str
    shrinkage: float | None
    raw_shrinkage: float | None
    n_error_rows: int | None
    structure_identity: str
    source_law_identity: str
    base_law_identity: str
    law_identity: str
    content_digest: str
    n_draws: int
    seed: int
    projection_residual: float
    projection_tolerance: float
    max_violation: float
    max_tolerance_ratio: float
    _draws: np.ndarray | None = field(repr=False, default=None)
    _artifact_bytes: bytes = field(repr=False, default=b"")
    rolling_error_source: str | None = None
    #: What the measurement records say about the reconciliation unit; read :attr:`measurement`.
    _measurement: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def _from_native(
        cls, report: _native.ReconciliationReport, flat: np.ndarray, width: int
    ) -> Reconciliation:
        # All checks have passed. Transfer the sample now, as callers may only
        # need the array. Rust owns the evidence and hashes its original draws.
        result = object.__new__(cls)
        draws = flat.reshape(-1, width)
        draws.setflags(write=False)
        object.__setattr__(result, "_draws", draws)
        object.__setattr__(result, "_artifact_bytes", b"")
        object.__setattr__(result, "_native_report", report)
        return result

    def __getattr__(self, name: str) -> Any:
        # Only unmaterialized report slots reach here. Artifact consumers and
        # directly constructed dataclasses already have all their fields.
        if name not in type(self).__dataclass_fields__:
            raise AttributeError(name)
        report = object.__getattribute__(self, "_native_report")
        if report is not None:
            snapshot = _reconciliation(json.loads(report.read()))
            for item in fields(snapshot):
                if item.name not in ("_draws", "_artifact_bytes"):
                    object.__setattr__(self, item.name, getattr(snapshot, item.name))
            object.__setattr__(self, "_native_report", None)
        return object.__getattribute__(self, name)

    @property
    def measurement(self) -> Measurement:
        """What the measurement records say about the products of the reconciliation unit."""
        return measurement_of(self._measurement)

    @property
    def draws(self) -> np.ndarray:
        """The reconciled draws at every level, ``n_draws x len(row_names)``."""
        if self._draws is not None:
            return self._draws
        flat, width = _run(None, _native.nowcast_reconciled_draws, self._artifact_bytes)
        draws = flat.reshape(-1, width)
        draws.setflags(write=False)
        object.__setattr__(self, "_draws", draws)
        return draws

    def bottom_draws(self) -> np.ndarray:
        """The reconciled draws at the bottom level, ``n_draws x len(bottom_names)``."""
        columns = [self.row_names.index(name) for name in self.bottom_names]
        return self.draws[:, columns]


def _reconciliation(
    wire: Mapping[str, Any],
    *,
    draws: np.ndarray | None = None,
    artifact: bytes = b"",
) -> Reconciliation:
    def optional(key: str) -> float | None:
        return None if wire.get(key) is None else float(wire[key])

    if draws is not None:
        draws.setflags(write=False)
    return Reconciliation(
        row_names=tuple(str(n) for n in wire["row_names"]),
        bottom_names=tuple(str(n) for n in wire["bottom_names"]),
        estimator=str(wire["estimator"]),
        shrinkage=optional("lambda"),
        raw_shrinkage=optional("raw_lambda"),
        n_error_rows=None if wire.get("n_error_rows") is None else int(wire["n_error_rows"]),
        structure_identity=str(wire["structure_identity"]),
        source_law_identity=str(wire["source_law_identity"]),
        base_law_identity=str(wire["base_law_identity"]),
        law_identity=str(wire["law_identity"]),
        content_digest=str(wire["content_digest"]),
        n_draws=int(wire["n_draws"]),
        seed=int(wire["seed"]),
        projection_residual=float(wire["projection_residual"]),
        projection_tolerance=float(wire["projection_tolerance"]),
        max_violation=float(wire["max_violation"]),
        max_tolerance_ratio=float(wire["max_tolerance_ratio"]),
        _draws=draws,
        _artifact_bytes=artifact,
        rolling_error_source=wire.get("rolling_error_source"),
        _measurement=wire.get("measurement"),
    )


def _matrix(rows: Any) -> np.ndarray:
    array = np.array(rows, dtype=np.float64)
    array.setflags(write=False)
    return array


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class NowcastResult(ScientificResult):
    """The predictive law of the targets, with identities, filter summaries and lineage.

    :attr:`mean` and :attr:`covariance` are the Gaussian predictive law of :attr:`names` (its
    normality is the declared model's, not a fitted one). :attr:`plan_identity` covers the whole
    declaration; :attr:`law_identity` is the identity of the predictive law and no draw enters it.
    :attr:`filtered_means` (and :attr:`smoothed_means` when requested) are ``horizon x n_states``.
    ``n_missing`` rows were not observed and were skipped, never imputed. The
    :attr:`reconciliation` is present when the declaration carried one. The values are those of
    a model whose parameters were declared; the route estimated nothing.
    """

    plan_identity: str
    names: tuple[str, ...]
    mean: np.ndarray
    covariance: np.ndarray
    law_identity: str
    declaration_digest: str
    log_likelihood: float
    n_used: int
    n_zero_information: int
    n_missing: int
    inconsistent: tuple[InconsistentScalar, ...]
    horizon: int
    n_states: int
    filtered_means: np.ndarray
    smoothed_means: np.ndarray | None
    reconciliation: Reconciliation | None
    _artifact_bytes: bytes = field(repr=False, default=b"")
    #: What the measurement records say about the nowcast unit; read :attr:`measurement`.
    _measurement: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)

    @property
    def measurement(self) -> Measurement:
        """What the measurement records say about the products of the nowcast unit."""
        return measurement_of(self._measurement)

    def prepare(self, *, execution: Execution | None = None) -> PreparedForecast:
        """Verify and replay the artifact once for subsequent draws and reconciliation."""
        policy = resolve_execution(execution)
        return PreparedForecast(
            _run(policy, _native.forecast_prepare, self._artifact_bytes), policy
        )

    def draws(
        self, n_draws: int, *, seed: int = 0, execution: Execution | None = None
    ) -> np.ndarray:
        """``n_draws`` joint draws of the targets, ``n_draws x len(names)``.

        The draws share :attr:`law_identity` and sit under a draw-index alignment naming the law
        and ``seed``: draw ``i`` depends only on ``(seed, i)``, so a shorter run is a prefix of a
        longer one.
        """
        return _draws(self._artifact_bytes, n_draws, seed, execution)

    def reconcile(
        self,
        plan: ReconciliationPlan,
        *,
        ledger: EvidenceLedger | None = None,
        rolling_errors: str | None = None,
        execution: Execution | None = None,
    ) -> Reconciliation:
        """Reconcile the predictive law over ``plan`` after the fact.

        The base draws are the ones a declared reconciliation of the same plan would use, so the
        result equals the one a declaration carrying ``plan`` returns. The outcome is not part of
        this result's artifact; declare the reconciliation in the plan for one study that replays
        from one artifact. Supply ``ledger`` and a registered ``rolling_errors`` source
        together to check each error row against its own training origin.
        """
        return _reconcile(self._artifact_bytes, plan, ledger, rolling_errors, execution)


@dataclass(frozen=True, slots=True)
class PreparedForecast:
    """A verified predictive law. Each operation checks its own budget and evidence."""

    _handle: _native.PreparedForecast
    _execution: Execution

    def draws(
        self, n_draws: int, *, seed: int = 0, execution: Execution | None = None
    ) -> np.ndarray:
        """Draw from the retained law under the same draw-index alignment."""
        return _draws(
            self._handle, n_draws, seed, self._execution if execution is None else execution
        )

    def reconcile(
        self,
        plan: ReconciliationPlan,
        *,
        ledger: EvidenceLedger | None = None,
        rolling_errors: str | None = None,
        execution: Execution | None = None,
    ) -> Reconciliation:
        """Reconcile the retained law, checking rolling errors against the current ledger."""
        return _reconcile(
            self._handle,
            plan,
            ledger,
            rolling_errors,
            self._execution if execution is None else execution,
        )


def _draws(
    source: bytes | _native.PreparedForecast, n_draws: int, seed: int, execution: Execution | None
) -> np.ndarray:
    flat, width = _run(
        execution,
        _native.nowcast_draws,
        source,
        _count(n_draws, "n_draws"),
        _count(seed, "seed"),
    )
    return flat.reshape(-1, width)


def _plan_json(plan: ReconciliationPlan) -> str:
    # to_wire has already validated names, counts and coefficients and
    # allocated plain containers. Only custom representations need thaw.
    return json.dumps(plan.to_wire(), default=thaw, allow_nan=False, separators=(",", ":"))


def _reconcile(
    source: bytes | _native.PreparedForecast,
    plan: ReconciliationPlan,
    ledger: EvidenceLedger | None,
    rolling_errors: str | None,
    execution: Execution | None,
) -> Reconciliation:
    if not isinstance(plan, ReconciliationPlan):
        raise CausalTypeError("plan must be a ReconciliationPlan")
    if ledger is not None and not isinstance(ledger, EvidenceLedger):
        raise CausalTypeError("ledger must be an EvidenceLedger")
    report, flat, width = _run(
        execution,
        _native.nowcast_reconcile,
        source,
        _plan_json(plan),
        None if ledger is None else ledger._handle,
        None if rolling_errors is None else _name(rolling_errors, "rolling error source"),
    )
    return Reconciliation._from_native(report, flat, width)


@dataclass(frozen=True, slots=True)
class PreparedNowcast:
    """A checked state-space declaration ready to run the filter."""

    _handle: _native.PreparedNowcast
    _execution: Execution

    @property
    def plan_identity(self) -> str:
        """Identity of the declared plan before any filter execution."""
        return self._handle.plan_identity

    def run(self, *, execution: Execution | None = None) -> NowcastResult:
        """Execute the compiled plan and seal a fresh result."""
        payload, artifact = _run(
            self._execution if execution is None else execution, self._handle.run
        )
        return _result(payload, bytes(artifact))


def prepare(
    declaration: NowcastDeclaration, *, execution: Execution | None = None
) -> PreparedNowcast:
    """Compile and admit the declaration without executing its filter."""
    if not isinstance(declaration, NowcastDeclaration):
        raise CausalTypeError("declaration must be a NowcastDeclaration")
    policy = resolve_execution(execution)
    return PreparedNowcast(
        _run(policy, _native.nowcast_prepare, _dumps(declaration.to_wire())), policy
    )


def _result(payload: str, artifact: bytes) -> NowcastResult:
    wire = json.loads(payload)
    smoothed = wire.get("smoothed_means")
    reconciliation = wire.get("reconciliation")
    return NowcastResult(
        plan_identity=str(wire["plan_identity"]),
        names=tuple(str(n) for n in wire["names"]),
        mean=np.array(wire["mean"], dtype=np.float64),
        covariance=_matrix(wire["covariance"]),
        law_identity=str(wire["law_identity"]),
        declaration_digest=str(wire["declaration_digest"]),
        log_likelihood=float(wire["log_likelihood"]),
        n_used=int(wire["n_used"]),
        n_zero_information=int(wire["n_zero_information"]),
        n_missing=int(wire["n_missing"]),
        inconsistent=tuple(
            InconsistentScalar(str(s["row"]), int(s["period"]), float(s["residual"]))
            for s in wire["inconsistent"]
        ),
        horizon=int(wire["horizon"]),
        n_states=int(wire["n_states"]),
        filtered_means=_matrix(wire["filtered_means"]),
        smoothed_means=None if smoothed is None else _matrix(smoothed),
        reconciliation=None
        if reconciliation is None
        else _reconciliation(reconciliation, artifact=artifact),
        _artifact_bytes=artifact,
        _measurement=wire.get("measurement"),
    )


# --------------------------------------------------------------------------- entry points


def reconcile_law(
    artifact: bytes, plan: ReconciliationPlan, *, execution: Execution | None = None
) -> Reconciliation:
    """Reconcile the predictive law stored in a nowcast artifact.

    This is the law-reconciliation program on that law, not a second reconciliation of a result
    that already carries one. The coordinates of the law must be the rows of ``plan``.
    """
    if not isinstance(plan, ReconciliationPlan):
        raise CausalTypeError("plan must be a ReconciliationPlan")
    report, flat, width = _run(
        execution,
        _native.nowcast_reconcile_law,
        artifact,
        _plan_json(plan),
    )
    return Reconciliation._from_native(report, flat, width)


def nowcast(
    declaration: NowcastDeclaration, *, execution: Execution | None = None
) -> NowcastResult:
    """Compile and run a nowcast declaration.

    The state-space model is declared with fixed parameters: nothing is estimated. Every name,
    window, count and covariance is checked and every declared size is quoted against the
    ``execution`` budgets before it is allocated.

    Raises:
        NowcastRefusal: an unknown or duplicate series (``nowcast.unknown_series``,
            ``nowcast.duplicate_name``); a window that does not fit the clock under its edge
            policy (``nowcast.window_past_clock``); values that do not line up with their
            windows (``nowcast.values_misaligned``); a malformed parameter
            (``nowcast.parameter_invalid``) or a covariance that is not positive semidefinite
            (``nowcast.covariance_not_psd``); a budget the execution does not admit
            (``nowcast.resource_limit``); cancellation (``nowcast.cancelled``); or an
            incoherent reconciliation structure (``reconciliation.*``).
    """
    if not isinstance(declaration, NowcastDeclaration):
        raise CausalTypeError("declaration must be a NowcastDeclaration")
    payload, artifact = _run(execution, _native.nowcast_run, _dumps(declaration.to_wire()))
    return _result(payload, bytes(artifact))


@artifact_consumer(
    proof="nowcast.consume_nowcast_artifact: independent semantic consumer verifies the seal, recompiles the declaration, recomputes the plan identity and replays the route to identical result bits",
    replayable=True,
)
def consume_nowcast_artifact(
    artifact: bytes | ExportedArtifact[Any],
    expected_identity: str | None = None,
    *,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> NowcastResult:
    """Independently consume a nowcast artifact and replay it.

    Verifies the seal, recompiles the declaration under the execution's budgets, recomputes the
    plan identity and reruns the route; the stored result must equal the replay in every bit.
    ``expected_identity`` is the plan identity the consumer holds independently of the bytes.

    Raises:
        NowcastRefusal: ``nowcast.artifact_invalid`` for bytes that are not a nowcast artifact or
            whose seal does not verify; ``nowcast.artifact_refused`` for an identity that is not
            the stored or the expected one or a stored result that is not the replay.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.nowcast.consume_nowcast_artifact",
        "antecedent.nowcast.consume_nowcast_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    data = container_bytes(artifact)
    payload = _run(execution, _native.nowcast_consume, data, expected_identity)
    return _result(payload, data)
