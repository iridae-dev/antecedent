"""Source-target mechanism discrepancy diagnostic.

A Wald test of the null that the conditional mechanism of one node ``V`` given its parents is
the same in a source and a target population, from comparable measurements::

    result = diagnose_mechanism_discrepancy(
        source=Sample("source", outcome=y_s, parents={"x": x_s}),
        target=Sample("target", outcome=y_t, parents={"x": x_t}),
        protocol=MeasurementProtocol("V", "mg", parents=[("x", "cm")], protocol_id="protocol-1"),
        compare_intercept=True,
    )
    result.statistic, result.degrees_of_freedom, result.p_value
    result.coefficients          # per-coefficient breakdown with Holm adjustment
    result.conclusion            # "not_rejected" | "rejected"
    result.non_rejection_certifies_invariance   # always False
    result.protocol              # the measurement protocol both populations declared
    result.measurement           # what the measurement records say about the diagnostic's unit

The null is one linear regression coefficient vector ``E[V | pa]`` shared by the two populations.
The statistic is ``W = d' (V_s + V_t)^-1 d`` over the compared coefficients, chi-square with
``df`` equal to their number; ``V_s + V_t`` is the sum of the two OLS covariance matrices, valid
only for **independent** samples (shared units or an unknown dependence refuse).

What a result does **not** say:

* **Non-rejection never certifies invariance.** ``non_rejection_certifies_invariance`` is
  always ``False``; only differences larger than the ``minimal_detectable_difference`` of each
  coefficient could have been detected.
* The diagnostic **informs only a selection node on the node itself** (``informs_selection_on``):
  a rejection says the mechanism of the node is not invariant, so such a selection node cannot be
  excluded; non-rejection leaves it open and says nothing about selection nodes on other
  variables.
* It is a linear-Gaussian-mean diagnostic: a shift in a nonlinear or higher-moment feature of the
  mechanism may go undetected, and its Type I error and power are **not_measured**
  (``result.measurement`` states what the measurement records say; ``calibration`` is
  deprecated).

Rust owns the fits, the statistic, the artifact and every refusal; this module builds
declarations and raises each refusal as :class:`MechanismDiscrepancyRefusal`, a
:class:`~antecedent.errors.CausalUnsupportedError` with its registered ``reason_code`` and the
namespaced ``detail`` (``incomparable_measurements``, ``dependence_unknown``,
``rank_deficient_design``, ``degenerate_covariance``, ``sample_too_small``, ...).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from . import _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._columns import coerce_fields
from ._deprecation import UNSET, accessor_deprecated, fields_deprecated, keyword_renamed
from ._native import mechanism_discrepancy_consume as _consume
from ._native import mechanism_discrepancy_run as _run
from ._native import mechanism_discrepancy_summarize as _summarize
from ._refusal import raise_refusal
from ._validate import real, text
from .errors import CausalCancelledError, CausalTypeError, CausalValueError, StructuredRefusal
from .execution import Execution, resolve_execution

if TYPE_CHECKING:
    from .measurement import Measurement as EvidenceMeasurement

__all__ = [
    "CoefficientDiscrepancy",
    "MeasurementProtocol",
    "MechanismDiscrepancyRefusal",
    "MechanismDiscrepancyResult",
    "PopulationFit",
    "Sample",
    "SufficientStatistics",
    "diagnose_mechanism_discrepancy",
    "PreparedDiscrepancy",
    "prepare",
]

_ARTIFACT_ID = "mechanism-discrepancy"
_DEPENDENCES = ("independent", "shared_units", "unknown")


class _HasTolist(Protocol):
    def tolist(self) -> list[float]:
        """The column as a plain list."""
        ...


#: A numeric column: a sequence of numbers or an array exposing ``tolist``.
Column = Sequence[float] | _HasTolist


class MechanismDiscrepancyRefusal(StructuredRefusal):
    """A mechanism discrepancy refusal carrying the structured Rust fields.

    A :class:`~antecedent.errors.StructuredRefusal`: ``code``, ``detail``, ``offending`` and
    ``remedy`` are machine-readable. ``reason_code`` is registered. ``detail`` is the namespaced
    ``mechanism_discrepancy.<slot>``; ``message`` is the human-readable context. Typical details:
    ``incomparable_measurements`` (a different node, variable set, unit or protocol id, or a blank
    declaration; ``route_not_supported``), ``dependence_unknown`` (shared units or an unknown
    dependence; ``route_not_supported``), ``wrong_contract`` (a consumed artifact whose identity
    differs from the retained one), ``rank_deficient_design``, ``degenerate_covariance``,
    ``sample_too_small``, ``non_finite_value``, ``row_count_mismatch``, ``inconsistent_summary``,
    ``invalid_alpha``, ``invalid_power`` and ``no_compared_coefficients`` (``invalid_argument``,
    which is also a :class:`~antecedent.errors.CausalValueError`).
    """


_real = partial(real, type_message="{what} must be a number")


def _floats(name: str, values: Any) -> list[float]:
    """A one-dimensional numeric column (a sequence or an array with ``tolist``)."""
    if hasattr(values, "tolist") and not isinstance(values, (str, bytes)):
        values = values.tolist()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise CausalTypeError(f"{name} must be a one-dimensional numeric sequence or array")
    # Exact Python floats (including those produced by ndarray.tolist) already
    # satisfy the scalar type check. The native summary handles nonfinite rows.
    return [value if type(value) is float else _real(value, name) for value in values]


_text = text

# ---------------------------------------------------------------------- declarations


@dataclass(frozen=True, slots=True)
class MeasurementProtocol:
    """What was measured and how: the comparability contract of one population.

    ``node`` is the variable ``V`` whose mechanism is compared and ``node_unit`` its unit or
    coordinate; ``parents`` are ``(name, unit)`` pairs; ``protocol_id`` names the measurement
    protocol. Both populations must declare the same node, parent names, units and protocol id;
    a blank unit or id refuses (comparability is never assumed from silence). Parent order is
    irrelevant to the test; it fixes the column order of a population's summary statistics.
    """

    node: str
    node_unit: str
    parents: tuple[tuple[str, str], ...]
    protocol_id: str

    def __post_init__(self) -> None:
        _text(self.node, "node")
        _text(self.node_unit, "node_unit")
        _text(self.protocol_id, "protocol_id")
        if isinstance(self.parents, (str, bytes)) or not isinstance(self.parents, Sequence):
            raise CausalTypeError("parents must be a sequence of (name, unit) pairs")
        pairs: list[tuple[str, str]] = []
        for item in self.parents:
            if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
                raise CausalTypeError("every parent is a (name, unit) pair")
            pairs.append((_text(item[0], "parent name"), _text(item[1], "parent unit")))
        coerce_fields(self, parents=tuple(pairs))

    @property
    def parent_names(self) -> tuple[str, ...]:
        """The parent names in declaration order."""
        return tuple(name for name, _ in self.parents)

    def _wire(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "node_unit": self.node_unit,
            "parents": [{"name": name, "unit": unit} for name, unit in self.parents],
            "protocol_id": self.protocol_id,
        }


@dataclass(frozen=True, slots=True)
class SufficientStatistics:
    """One population's sufficient statistics: all the Wald test needs from the rows.

    ``n`` is the row count, ``xtx`` the symmetric ``p x p`` matrix ``X'X`` (nested rows or flat
    row-major), ``xty`` the vector ``X'y`` and ``yty`` the scalar ``y'y``, in design order
    (intercept, then the parents in :attr:`MeasurementProtocol.parents` order), ``p = 1 + parents``.
    Rust checks symmetry, ``X'X[0, 0] = n`` and at least two residual degrees of freedom
    (``inconsistent_summary``, ``sample_too_small``).
    """

    n: int
    xtx: tuple[float, ...]
    xty: tuple[float, ...]
    yty: float

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or not isinstance(self.n, int):
            raise CausalTypeError("n must be an integer")
        if self.n < 0:
            raise CausalValueError("n must be non-negative")
        rows: Any = self.xtx
        if hasattr(rows, "tolist"):
            rows = rows.tolist()
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
            raise CausalTypeError("xtx must be a matrix or a flat row-major sequence")
        if rows and isinstance(rows[0], Sequence) and not isinstance(rows[0], (str, bytes)):
            flat = [value for row in rows for value in _floats("xtx", row)]
        else:
            flat = _floats("xtx", rows)
        coerce_fields(self, xtx=tuple(flat))
        coerce_fields(self, xty=tuple(_floats("xty", self.xty)))
        coerce_fields(self, yty=_real(self.yty, "yty"))


@dataclass(frozen=True, slots=True, init=False)
class Sample:
    """One population: raw columns (``outcome`` and ``parents``) or summary ``statistics``.

    There is no ``rows=`` argument: give the columns, not a list of row records. ``outcome`` is
    one numeric column and ``parents`` maps each parent name to its numeric column::

        Sample("source", outcome=y, parents={"x": x})
        Sample.from_rows("source", [(y0, {"x": x0}), (y1, {"x": x1})], ...)

    The columns must have one value per ``outcome`` row and the names must equal the
    protocol's parent names. :meth:`from_rows` builds the columns from ``(outcome,
    {parent: value})`` row records and :meth:`from_summary` from sufficient statistics.
    ``unit_ids`` are
    optional row identities used only to detect shared units: a common id between the source and
    the target refuses (``dependence_unknown``). ``protocol`` optionally overrides the
    measurement protocol passed to :func:`diagnose_mechanism_discrepancy` for this population
    (for example to declare the population's own units). The keyword ``measurement=`` still
    works for ``protocol=`` and warns; passing both refuses.
    """

    label: str
    outcome: Column | None = None
    parents: Mapping[str, Column] | None = None
    unit_ids: Sequence[str] | None = None
    statistics: SufficientStatistics | None = None
    protocol: MeasurementProtocol | None = None

    def __init__(
        self,
        label: str,
        outcome: Column | None = None,
        parents: Mapping[str, Column] | None = None,
        unit_ids: Sequence[str] | None = None,
        statistics: SufficientStatistics | None = None,
        protocol: MeasurementProtocol | None = None,
        *,
        measurement: Any = UNSET,
    ) -> None:
        protocol = keyword_renamed(
            "antecedent.mechanism_discrepancy.Sample",
            "measurement",
            "protocol",
            measurement,
            protocol,
        )
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "outcome", outcome)
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "unit_ids", unit_ids)
        object.__setattr__(self, "statistics", statistics)
        object.__setattr__(self, "protocol", protocol)
        self.__post_init__()

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise CausalValueError("label must name the population")
        raw = self.outcome is not None or self.parents is not None
        if raw and self.statistics is not None:
            raise CausalValueError("supply raw rows or summary statistics, not both")
        if self.statistics is not None and not isinstance(self.statistics, SufficientStatistics):
            raise CausalTypeError("statistics must be SufficientStatistics")
        if not raw and self.statistics is None:
            raise CausalValueError("supply outcome and parents, or summary statistics")
        if raw and (self.outcome is None or self.parents is None):
            raise CausalValueError("raw rows need both outcome and parents")
        if self.parents is not None and not isinstance(self.parents, Mapping):
            raise CausalTypeError("parents must map names to columns")
        if self.protocol is not None and not isinstance(self.protocol, MeasurementProtocol):
            raise CausalTypeError("protocol must be a MeasurementProtocol")
        if self.unit_ids is not None:
            if isinstance(self.unit_ids, (str, bytes)) or not isinstance(self.unit_ids, Sequence):
                raise CausalTypeError("unit_ids must be a sequence of strings")
            if any(not isinstance(item, str) for item in self.unit_ids):
                raise CausalTypeError("unit_ids must be strings")

    @classmethod
    def from_rows(
        cls,
        label: str,
        rows: Iterable[tuple[float, Mapping[str, float]]],
        *,
        unit_ids: Sequence[str] | None = None,
        protocol: MeasurementProtocol | None = None,
        measurement: Any = UNSET,
    ) -> Sample:
        """A population given as ``(outcome, {parent: value})`` row records.

        Every row must name the same parents; the records are transposed into the
        ``outcome`` and ``parents`` columns of the constructor.
        """
        protocol = keyword_renamed(
            "antecedent.mechanism_discrepancy.Sample.from_rows",
            "measurement",
            "protocol",
            measurement,
            protocol,
        )
        records = list(rows)
        if not records:
            raise CausalValueError("from_rows needs at least one (outcome, parents) row")
        names: list[str] | None = None
        outcome: list[float] = []
        columns: dict[str, list[float]] = {}
        for record in records:
            if not isinstance(record, tuple) or len(record) != 2:
                raise CausalTypeError("every row is an (outcome, {parent: value}) pair")
            value, parent_values = record
            if not isinstance(parent_values, Mapping):
                raise CausalTypeError("every row's parents must be a mapping of name to value")
            if names is None:
                names = list(parent_values)
                columns = {name: [] for name in names}
            elif set(parent_values) != set(names):
                raise CausalValueError(
                    f"rows disagree on parents: {sorted(parent_values)} vs {sorted(names)}"
                )
            outcome.append(_real(value, "outcome"))
            for name in names:
                columns[name].append(_real(parent_values[name], f"parent {name!r}"))
        return cls(label, outcome=outcome, parents=columns, unit_ids=unit_ids, protocol=protocol)

    @classmethod
    def from_summary(
        cls,
        label: str,
        *,
        n: int,
        xtx: Any,
        xty: Any,
        yty: float,
        unit_ids: Sequence[str] | None = None,
        protocol: MeasurementProtocol | None = None,
        measurement: Any = UNSET,
    ) -> Sample:
        """A population given by its sufficient statistics (no rows)."""
        protocol = keyword_renamed(
            "antecedent.mechanism_discrepancy.Sample.from_summary",
            "measurement",
            "protocol",
            measurement,
            protocol,
        )
        return cls(
            label,
            statistics=SufficientStatistics(n, xtx, xty, yty),
            unit_ids=unit_ids,
            protocol=protocol,
        )

    def _population(self, declared: MeasurementProtocol) -> dict[str, Any]:
        """The wire declaration of this population under ``declared``."""
        if self.statistics is not None:
            stats = self.statistics
            n, xtx, xty, yty = stats.n, list(stats.xtx), list(stats.xty), stats.yty
        else:
            if self.parents is None:  # pragma: no cover - validated in __post_init__
                raise CausalValueError("raw rows need both outcome and parents")
            names = declared.parent_names
            if set(self.parents) != set(names):
                raise CausalValueError(
                    f"{self.label!r} supplies parents {sorted(self.parents)}, "
                    f"but its protocol declares {sorted(names)}"
                )
            text, refusal = _summarize(
                self.label,
                declared.node,
                declared.node_unit,
                list(declared.parents),
                declared.protocol_id,
                _floats("outcome", self.outcome),
                [_floats(f"parent {name!r}", self.parents[name]) for name in names],
            )
            raise_refusal(refusal, MechanismDiscrepancyRefusal)
            if text is None:  # pragma: no cover - the native contract
                raise CausalValueError("the native summary returned neither a result nor a refusal")
            summary = json.loads(text)
            n, xtx, xty, yty = (
                int(summary["n"]),
                summary["xtx"],
                summary["xty"],
                summary["yty"],
            )
        return {
            "label": self.label,
            "measurement": declared._wire(),
            "n": n,
            "xtx": xtx,
            "xty": xty,
            "yty": yty,
        }


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class PopulationFit:
    """One population's OLS fit; coefficients run intercept first, then parents by name."""

    label: str
    n: int
    residual_df: int
    residual_variance: float
    coefficients: tuple[float, ...]
    standard_errors: tuple[float, ...]

    @classmethod
    def _from_wire(cls, wire: Mapping[str, Any]) -> PopulationFit:
        return cls(
            label=str(wire["label"]),
            n=int(wire["n"]),
            residual_df=int(wire["residual_df"]),
            residual_variance=float(wire["residual_variance"]),
            coefficients=tuple(float(v) for v in wire["coefficients"]),
            standard_errors=tuple(float(v) for v in wire["standard_errors"]),
        )


@dataclass(frozen=True, slots=True)
class CoefficientDiscrepancy:
    """One compared coefficient.

    ``difference`` is ``target - source`` and ``standard_error`` is ``sqrt(V_s,jj + V_t,jj)``;
    ``p_value`` is the two-sided normal p-value and ``p_holm`` its Holm adjustment over the
    compared coefficients. ``minimal_detectable_difference`` is
    ``(z_{1-alpha/2} + z_power) * standard_error`` of a two-sided single-coefficient z test at the
    declared ``alpha`` and ``power`` (no multiplicity adjustment): a smaller difference was not
    detectable.
    """

    name: str
    source: float
    target: float
    difference: float
    standard_error: float
    z: float
    p_value: float
    p_holm: float
    rejected: bool
    minimal_detectable_difference: float

    @classmethod
    def _from_wire(cls, wire: Mapping[str, Any]) -> CoefficientDiscrepancy:
        return cls(
            name=str(wire["name"]),
            source=float(wire["source"]),
            target=float(wire["target"]),
            difference=float(wire["difference"]),
            standard_error=float(wire["standard_error"]),
            z=float(wire["z"]),
            p_value=float(wire["p_value"]),
            p_holm=float(wire["p_holm"]),
            rejected=bool(wire["rejected"]),
            minimal_detectable_difference=float(wire["minimal_detectable_difference"]),
        )


@fields_deprecated(calibration="measurement")
@dataclass(frozen=True, slots=True)
class MechanismDiscrepancyResult:
    """The mechanism discrepancy diagnostic with its identity and standing caveats.

    ``protocol`` is the :class:`MeasurementProtocol` both populations declared and
    :attr:`measurement` what the measurement records say about the diagnostic's published
    products. ``conclusion`` is ``not_rejected`` or ``rejected`` at ``alpha``; a non-rejection never
    certifies invariance (:attr:`non_rejection_certifies_invariance` is always ``False``).
    :meth:`export` serializes the result through a bounded, checksummed container and
    :meth:`consume` recomputes it from the bytes, refusing a resealed mutation.
    """

    null: str
    protocol: MeasurementProtocol
    statistic: float
    degrees_of_freedom: int
    p_value: float
    conclusion: str
    non_rejection_certifies_invariance: bool
    alpha: float
    power: float
    compare_intercept: bool
    detectability_factor: float
    power_statement: str
    coefficient_names: tuple[str, ...]
    source: PopulationFit
    target: PopulationFit
    coefficients: tuple[CoefficientDiscrepancy, ...]
    informs_selection_on: tuple[str, ...]
    alignment: str
    dependence: str
    dependence_assumption: str
    inference_claim: str
    calibration: str
    caveats: tuple[str, ...]
    identity: Mapping[str, str]
    _artifact: bytes
    _measurement: Any = field(default=None, repr=False, compare=False)

    @classmethod
    def _from_report(cls, report: Mapping[str, Any], artifact: bytes) -> MechanismDiscrepancyResult:
        artifact = container_bytes(artifact)
        body = report["result"]
        protocol = report["protocol"]
        return cls(
            null=str(report["null"]),
            protocol=MeasurementProtocol(
                node=protocol["node"],
                node_unit=protocol["node_unit"],
                parents=tuple((p["name"], p["unit"]) for p in protocol["parents"]),
                protocol_id=protocol["protocol_id"],
            ),
            statistic=float(body["statistic"]),
            degrees_of_freedom=int(body["degrees_of_freedom"]),
            p_value=float(body["p_value"]),
            conclusion=str(body["conclusion"]),
            non_rejection_certifies_invariance=bool(body["non_rejection_certifies_invariance"]),
            alpha=float(report["alpha"]),
            power=float(report["power"]),
            compare_intercept=bool(report["compare_intercept"]),
            detectability_factor=float(body["detectability_factor"]),
            power_statement=str(body["power_statement"]),
            coefficient_names=tuple(body["coefficient_names"]),
            source=PopulationFit._from_wire(body["source"]),
            target=PopulationFit._from_wire(body["target"]),
            coefficients=tuple(CoefficientDiscrepancy._from_wire(c) for c in body["coefficients"]),
            informs_selection_on=tuple(body["informs_selection_on"]),
            alignment=str(report["alignment"]),
            dependence=str(report["dependence"]),
            dependence_assumption=str(report["dependence_assumption"]),
            inference_claim=str(report["inference_claim"]),
            calibration=str(report["calibration"]),
            caveats=tuple(report["caveats"]),
            identity=dict(report["identity"]),
            _artifact=artifact,
            _measurement=report.get("measurement"),
        )

    @property
    def measurement(self) -> EvidenceMeasurement:
        """What the measurement records say about the diagnostic's published products.

        A :class:`~antecedent.measurement.Measurement` from the records of the unit the
        diagnostic runs under. The measurement protocol both populations declared is
        :attr:`protocol`.
        """
        from .measurement import measurement_of

        return measurement_of(self)

    @property
    def rejected(self) -> bool:
        """Whether the null was rejected at ``alpha`` (``False`` is not evidence of invariance)."""
        return self.conclusion == "rejected"

    @property
    def minimal_detectable_differences(self) -> dict[str, float]:
        """Per compared coefficient, the smallest difference detectable at the declared level."""
        return {c.name: c.minimal_detectable_difference for c in self.coefficients}

    def explain(self) -> str:
        """The decision, what it ranges over and what it is not."""
        node = self.protocol.node
        head = (
            f"Wald statistic {self.statistic:.6g} on {self.degrees_of_freedom} degree(s) of "
            f"freedom, p = {self.p_value:.6g}."
        )
        if self.rejected:
            verdict = (
                f"The null was rejected at alpha {self.alpha:g}: the mechanism of {node!r} given "
                f"its parents differs between {self.source.label!r} and {self.target.label!r}, so a "
                f"selection node on {node!r} cannot be excluded."
            )
        else:
            verdict = (
                f"The null was not rejected at alpha {self.alpha:g}. This does not certify that "
                f"the mechanism of {node!r} is unchanged: {self.power_statement}"
            )
        return f"{head} {verdict} {self.alignment}; {self.caveats[-1]}."

    # -- artifact --------------------------------------------------------------

    @artifact_export
    def export(self) -> ExportedArtifact:
        """The result as a bounded, checksummed artifact (recompute with :meth:`consume`)."""
        return artifact_from_receipt(self, self._artifact)

    @classmethod
    def consume(
        cls,
        data: bytes,
        *,
        expected_identity: Mapping[str, str] | None = None,
        retained_identity: str | None = None,
    ) -> MechanismDiscrepancyResult:
        """Consume by recomputation; refuses a resealed mutation.

        The request is rebuilt from the stored declarations and summary statistics, both OLS
        fits, the statistic, the p-value, the Holm breakdown and the detectability are
        recomputed and must equal the stored ones bit for bit, and the identity digests are
        recomputed. When the consumer retained ``expected_identity`` (the dict of
        :attr:`identity`) independently of the bytes, every field must match it, so a changed
        measurement contract, summary statistic, level or null is refused even when the artifact
        was resealed consistently (``mechanism_discrepancy.wrong_contract``).
        """
        _retained.admit(
            data,
            retained_identity,
            "antecedent.mechanism_discrepancy.MechanismDiscrepancyResult.consume",
            "antecedent.mechanism_discrepancy.MechanismDiscrepancyResult.consume(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
            bound=expected_identity is not None,
        )
        data = container_bytes(data)
        if not isinstance(data, bytes):
            raise CausalTypeError("artifact must be bytes")
        text, refusal = _consume(
            data, None if expected_identity is None else json.dumps(dict(expected_identity))
        )
        raise_refusal(refusal, MechanismDiscrepancyRefusal)
        if text is None:  # pragma: no cover - the native contract
            raise CausalValueError("the native consumer returned neither a result nor a refusal")
        return cls._from_report(json.loads(text), data)

    def __repr__(self) -> str:
        return (
            f"<MechanismDiscrepancyResult {self.protocol.node} W={self.statistic:.6g} "
            f"df={self.degrees_of_freedom} p={self.p_value:.6g} {self.conclusion}>"
        )


# ---------------------------------------------------------------------------- entry


def _declared(sample: Sample, shared: MeasurementProtocol | None, role: str) -> MeasurementProtocol:
    declared = sample.protocol if sample.protocol is not None else shared
    if declared is None:
        raise CausalValueError(
            f"the {role} population needs a measurement protocol: pass protocol= or "
            "Sample(protocol=...)"
        )
    return declared


def diagnose_mechanism_discrepancy(
    *,
    source: Sample,
    target: Sample,
    protocol: MeasurementProtocol | None = None,
    compare_intercept: bool = True,
    alpha: float = 0.05,
    power: float = 0.8,
    dependence: str = "independent",
    measurement: Any = UNSET,
) -> MechanismDiscrepancyResult:
    """Test whether the mechanism of one node differs between a source and a target population.

    ``source`` and ``target`` are :class:`Sample` values (raw rows or summary statistics) and
    ``protocol`` the :class:`MeasurementProtocol` both share (a sample's own ``protocol``
    overrides it). The keyword ``measurement=`` still works for ``protocol=`` and warns.
    ``compare_intercept`` declares whether the intercept enters the compared coefficient vector
    (it is always fitted). ``alpha`` (in ``[1e-12, 1)``) is the level of the
    decisions and ``power`` (in ``[0.5, 1 - 1e-12]``) the power of the minimal detectable
    differences. ``dependence`` declares the relationship of the two samples: ``"independent"``
    (the only value the test runs under, disjoint units); ``"shared_units"`` and ``"unknown"``
    refuse with ``dependence_unknown``, as does any ``unit_ids`` overlap.

    Different nodes, parent sets, units or protocol ids, or a blank unit or protocol id, refuse
    with ``route_not_supported`` / ``mechanism_discrepancy.incomparable_measurements``. A
    rank-deficient design, a sample with fewer than two residual degrees of freedom, a population
    that fits its mechanism exactly and non-finite values refuse with ``invalid_argument`` and
    their own detail. The result never certifies invariance on non-rejection.

    Raises:
        CausalTypeError: ``source`` / ``target`` are not :class:`Sample` values, or another
            argument has the wrong type.
        CausalValueError: ``dependence`` is not a known value, ``alpha`` / ``power`` are not
            finite, a population has no measurement protocol, both ``protocol=`` and the
            deprecated ``measurement=`` are passed, or its parents do not match its protocol.
        MechanismDiscrepancyRefusal: the comparison is refused (see above); an
            ``invalid_argument`` refusal is also a :class:`CausalValueError`.
    """
    arguments = _inputs(
        source=source,
        target=target,
        protocol=protocol,
        compare_intercept=compare_intercept,
        alpha=alpha,
        power=power,
        dependence=dependence,
        measurement=measurement,
    )
    return _result(_run(*arguments))


@dataclass(frozen=True, slots=True, eq=False)
class PreparedDiscrepancy:
    """Retained population summaries and checked unit separation."""

    _program: _native.PreparedDiscrepancy
    _policy: Execution

    def run(self, *, execution: Execution | None = None) -> MechanismDiscrepancyResult:
        """Recompute the fits, test and diagnostic evidence from the fixed summaries."""
        policy = self._policy if execution is None else resolve_execution(execution)
        _check_cancel(policy)
        result = policy._call(self._program.run)
        _check_cancel(policy)
        return _result(result)


def _check_cancel(policy: Execution) -> None:
    if policy.cancel is not None and policy.cancel.is_cancelled():
        raise CausalCancelledError("mechanism discrepancy cancelled")


def prepare(
    *,
    source: Sample,
    target: Sample,
    protocol: MeasurementProtocol | None = None,
    compare_intercept: bool = True,
    alpha: float = 0.05,
    power: float = 0.8,
    dependence: str = "independent",
    execution: Execution | None = None,
) -> PreparedDiscrepancy:
    """Summarize both populations once without running the discrepancy test."""
    policy = resolve_execution(execution)
    _check_cancel(policy)
    arguments = _inputs(
        source=source,
        target=target,
        protocol=protocol,
        compare_intercept=compare_intercept,
        alpha=alpha,
        power=power,
        dependence=dependence,
    )
    program, refusal = policy._call(_native.mechanism_discrepancy_prepare, *arguments)
    raise_refusal(refusal, MechanismDiscrepancyRefusal)
    assert program is not None
    return PreparedDiscrepancy(program, policy)


def _inputs(
    *,
    source: Sample,
    target: Sample,
    protocol: MeasurementProtocol | None = None,
    compare_intercept: bool = True,
    alpha: float = 0.05,
    power: float = 0.8,
    dependence: str = "independent",
    measurement: Any = UNSET,
) -> tuple[str, list[str], list[str], str]:
    if not isinstance(source, Sample) or not isinstance(target, Sample):
        raise CausalTypeError("source and target must be Sample values")
    protocol = keyword_renamed(
        "antecedent.mechanism_discrepancy.diagnose_mechanism_discrepancy",
        "measurement",
        "protocol",
        measurement,
        protocol,
    )
    if protocol is not None and not isinstance(protocol, MeasurementProtocol):
        raise CausalTypeError("protocol must be a MeasurementProtocol or None")
    if not isinstance(compare_intercept, bool):
        raise CausalTypeError("compare_intercept must be a bool")
    if not isinstance(dependence, str) or dependence not in _DEPENDENCES:
        raise CausalValueError(f"dependence must be one of {_DEPENDENCES}")
    level = _real(alpha, "alpha")
    target_power = _real(power, "power")
    if not (math.isfinite(level) and math.isfinite(target_power)):
        raise CausalValueError("alpha and power must be finite")
    request = {
        "source": source._population(_declared(source, protocol, "source")),
        "target": target._population(_declared(target, protocol, "target")),
        "compare_intercept": compare_intercept,
        "alpha": level,
        "power": target_power,
        "dependence": dependence,
    }
    return (
        json.dumps(request),
        list(source.unit_ids or ()),
        list(target.unit_ids or ()),
        _ARTIFACT_ID,
    )


def _result(result: tuple[str | None, bytes | None, str | None]) -> MechanismDiscrepancyResult:
    report, data, refusal = result
    raise_refusal(refusal, MechanismDiscrepancyRefusal)
    if report is None or data is None:  # pragma: no cover - the native contract
        raise CausalValueError("the native diagnostic returned neither a result nor a refusal")
    return MechanismDiscrepancyResult._from_report(json.loads(report), data)


def __getattr__(name: str) -> Any:
    """Resolve the deprecated ``Measurement`` name to :class:`MeasurementProtocol`."""
    if name == "Measurement":
        accessor_deprecated("antecedent.mechanism_discrepancy.Measurement", "MeasurementProtocol")
        return MeasurementProtocol
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
