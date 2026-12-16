"""Assumption range for a violated transport premise, from a transported response.

A transported response is only as good as the premise the transport rests on. This module
builds, from the response's own point value, coordinate and receipt, the *assumption range* of
that value for a declared violation of the premise, and the sealed
:class:`~antecedent.sensitivity_decision.SensitivityArtifact` of a decision between acting on the
transported quantity and keeping a reference value::

    from antecedent.transport import sensitivity

    result = sensitivity.transport_sensitivity(
        response,
        family="additive_shift",
        bound=0.5,
        grid_points=3,
        reference=reference_quantity,
        reference_value=1.75,
        route="cohort_decision",
    )
    result.lower, result.upper          # the range at each declared grid point
    result.reference_reached_at         # the smallest shift that reaches the reference
    result.decision_source              # decide through sensitivity_decision
    result.export()                     # typed independent artifact

What the range is: an assumption range at the declared grid points only. The bound is the
caller's declaration of how far the premise may fail; nothing in the data supports it. It is never
a confidence interval, a credible interval or a posterior, no probability attaches to a shift,
and a sampling interval is withheld (``transport_sensitivity.interval_not_composed``).

**Lifecycle.** Outcome-only data cannot move an assumption range: the range is a function of the
point value, the declared family and bound, and the transport identity. New data produces a new
transported response; calling :func:`transport_sensitivity` again keeps the declared family,
bound and grid and recomputes the baseline and every grid number. The range is bound to the
response's target population and quantity through its identity: the same family applied to a
response about another population is a different range.

Refused: a law-valued response (``transport_sensitivity.law_response_not_scalar``), a structural
premise (``transport_sensitivity.no_scalar_family``: whether an edge holds in the target is not a
shift of a number), a response whose route is ``declared`` with no ``route`` named
(``transport_sensitivity.route_undeclared``), a coordinate outside the response, a proportional
shift of a zero point, and a reference in another population or units.

Rust owns the range, the artifact and every refusal. Refusals raise
:class:`~antecedent.transported_response.TransportedResponseRefusal` with a registered
``reason_code``, a ``transport_sensitivity.*`` ``detail`` and a ``remedy``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .. import _native
from .._artifact_protocol import ExportedArtifact, artifact_from_receipt
from .._refusal import raise_refusal
from .._scientific import ScientificResult
from .._validate import choice, count, real
from ..errors import CausalTypeError, CausalValueError
from ..execution import Execution, resolve_execution
from ..joint_distribution import ScientificQuantity
from ..transported_response import TransportedResponse, TransportedResponseRefusal, _run_checked

__all__ = [
    "PreparedTransportSensitivity",
    "TransportSensitivity",
    "prepare",
    "transport_sensitivity",
]

ViolationFamily = Literal["additive_shift", "proportional_shift"]
_FAMILIES = ("additive_shift", "proportional_shift")


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class TransportSensitivity(ScientificResult):
    """The assumption range of a transported point and its sealed decision artifact.

    ``lower`` and ``upper`` are the range of the point value at each ``grid`` shift (from ``0``
    to the declared ``bound``); ``range_at_bound`` is its last entry. ``reference_reached_at``
    is the smallest shift at which the range reaches ``reference_value``, or ``None`` when the
    shift needed exceeds the declared bound. ``statement`` must accompany the range.
    ``identity`` binds route, premise, family, populations, derivation and every grid number.

    Read ``range_at_bound`` and ``reference_reached_at`` first, with ``statement``. Every field
    is computed by Rust:

    * ``route`` -- the transport route the range was computed for.
    * ``premise`` -- the transport premise whose violation is bounded.
    * ``family`` -- ``"additive_shift"`` or ``"proportional_shift"``.
    * ``bound`` -- the declared largest shift.
    * ``point_value`` -- the transported point the range is centred on.
    * ``grid`` -- the shifts at which the range is evaluated, on ``[0, bound]``.
    * ``lower``, ``upper`` -- the range at each ``grid`` shift.
    * ``range_at_bound`` -- ``(lower[-1], upper[-1])``.
    * ``reference_value`` -- the value of the alternative the decision keeps.
    * ``reference_reached_at`` -- as above.
    * ``statement`` -- the text that states what the range is and is not.
    * ``identity`` -- as above.

    The range is an assumption range, not a confidence or credible interval (see
    :attr:`label`). Use :attr:`decision_source` to decide and :meth:`export` to hand the
    sealed artifact to an independent consumer.
    """

    route: str
    premise: str
    family: str
    bound: float
    point_value: float
    grid: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    range_at_bound: tuple[float, float]
    reference_value: float
    reference_reached_at: float | None
    statement: str
    identity: str
    _artifact: Any = field(repr=False, compare=False, default=None)

    @property
    def decision_source(self) -> Any:
        """The sealed :class:`~antecedent.sensitivity_decision.SensitivityArtifact` of the decision.

        Decide, export and consume it through :mod:`antecedent.sensitivity_decision`.
        """
        return self._artifact

    def export(self) -> ExportedArtifact[Any]:
        """Export the sealed sensitivity decision source, without recomputation.

        Returns an :class:`~antecedent.artifacts.ExportedArtifact`; ``bytes(exported)`` is the
        container.

        Raises:
            CausalValueError: the range has no sealed decision source (it was not built by
                :func:`transport_sensitivity`).
        """
        if self._artifact is None:
            raise CausalValueError("This range has no sealed decision source")
        return artifact_from_receipt(self, self._artifact.export())

    @property
    def label(self) -> str:
        """The standing of the range: an assumption range, never a probability statement."""
        return "assumption_range"


def transport_sensitivity(
    response: TransportedResponse,
    *,
    family: ViolationFamily,
    bound: float,
    grid_points: int,
    reference: ScientificQuantity,
    reference_value: float,
    coordinate: int = 0,
    route: str | None = None,
) -> TransportSensitivity:
    """The assumption range of coordinate ``coordinate`` of a transported point.

    ``family`` is ``additive_shift`` (the quantity lies within ``bound`` of the point value, in
    its units) or ``proportional_shift`` (within ``bound * |value|``; refused at a point of
    zero). ``grid_points`` (at least two) points are placed on ``[0, bound]``. ``route`` names
    the transport route (``cohort_decision``, ``mechanism_transport``, ...); omitted, it is
    taken from the response's own route, and a ``declared`` route must be named.
    ``reference`` is the quantity of the alternative the decision keeps (same population and
    units) and ``reference_value`` its value. ``coordinate`` (default ``0``) indexes the
    response's coordinates.

    Returns:
        A :class:`TransportSensitivity`; read ``range_at_bound``, ``reference_reached_at`` and
        ``statement`` first.

    Raises:
        TransportedResponseRefusal: Rust refuses the range or the decision artifact; the
            ``detail`` is a ``transport_sensitivity.*`` code, for example
            ``law_response_not_scalar``, ``no_scalar_family``, ``route_undeclared``,
            ``coordinate_out_of_range``, ``invalid_bound``, ``invalid_grid``,
            ``proportional_at_zero`` or ``quantity_not_in_target``, with a ``remedy``.
        CausalTypeError: ``response`` is not a
            :class:`~antecedent.transported_response.TransportedResponse` or ``reference`` is not
            a :class:`~antecedent.joint_distribution.ScientificQuantity`, or a numeric
            argument has the wrong type.
        CausalValueError: ``family`` or ``route`` is not a known name, a real number is not
            finite, or ``grid_points`` or ``coordinate`` is negative.
    """
    inputs, position = _range_inputs(
        response, family, bound, grid_points, reference, reference_value, coordinate
    )
    return _range_result(
        *_native.transport_sensitivity_build(*inputs, coordinate=position, route=route)
    )


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTransportSensitivity:
    """Checked transport declaration and reference coordinate."""

    _program: _native.PreparedTransportRange
    _execution: Execution

    def run(self, *, execution: Execution | None = None) -> TransportSensitivity:
        """Evaluate the range and independently seal the decision source."""
        policy = self._execution if execution is None else resolve_execution(execution)
        return _range_result(*_run_checked(policy, self._program))


def prepare(
    response: TransportedResponse,
    *,
    family: ViolationFamily,
    bound: float,
    grid_points: int,
    reference: ScientificQuantity,
    reference_value: float,
    coordinate: int = 0,
    route: str | None = None,
    execution: Execution | None = None,
) -> PreparedTransportSensitivity:
    """Bind the transported response and sensitivity request without evaluating the grid."""
    inputs, position = _range_inputs(
        response, family, bound, grid_points, reference, reference_value, coordinate
    )
    policy = resolve_execution(execution)
    program, refusal = policy._call(
        _native.prepare_transport_range, *inputs, coordinate=position, route=route
    )
    raise_refusal(refusal, TransportedResponseRefusal)
    assert program is not None
    return PreparedTransportSensitivity(program, policy)


def _range_inputs(
    response: TransportedResponse,
    family: ViolationFamily,
    bound: float,
    grid_points: int,
    reference: ScientificQuantity,
    reference_value: float,
    coordinate: int,
) -> tuple[tuple[_native.TransportedResponseHandle, str, float, int, str, float], int]:
    if not isinstance(response, TransportedResponse):
        raise CausalTypeError("response must be a TransportedResponse")
    if not isinstance(reference, ScientificQuantity):
        raise CausalTypeError("reference must be a ScientificQuantity")
    choice(family, "family", _FAMILIES)
    return (
        response._handle,
        family,
        real(bound, "bound"),
        count(grid_points, "grid_points", minimum=0),
        json.dumps(reference._wire()),
        real(reference_value, "reference_value"),
    ), count(coordinate, "coordinate", minimum=0)


def _range_result(
    artifact: _native.SensitivityArtifact | None, summary: str | None, refusal: str | None
) -> TransportSensitivity:
    raise_refusal(refusal, TransportedResponseRefusal)
    assert artifact is not None and summary is not None
    from ..sensitivity_decision import SensitivityArtifact

    info: Mapping[str, Any] = json.loads(summary)
    low, high = info["range_at_bound"]
    reached = info["reference_reached_at"]
    return TransportSensitivity(
        route=str(info["route"]),
        premise=str(info["premise"]),
        family=str(info["family"]),
        bound=float(info["bound"]),
        point_value=float(info["point_value"]),
        grid=tuple(float(v) for v in info["grid"]),
        lower=tuple(float(v) for v in info["lower"]),
        upper=tuple(float(v) for v in info["upper"]),
        range_at_bound=(float(low), float(high)),
        reference_value=float(info["reference_value"]),
        reference_reached_at=None if reached is None else float(reached),
        statement=str(info["statement"]),
        identity=str(info["identity"]),
        _artifact=SensitivityArtifact(artifact),
    )
