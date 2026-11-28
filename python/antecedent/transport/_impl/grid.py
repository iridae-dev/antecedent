from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..._artifact_protocol import (
    ArtifactAcceptance,
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ..._columns import coerce_fields
from ..._defaults import OMITTED
from ..._scientific import ScientificResult
from ..._transport_results import TransportContrast, TransportGridPoint
from ...execution import Execution
from .._evaluation import TransportEvaluation, require_evaluation

if TYPE_CHECKING:
    from ...estimation import _PreparedEngine


from ... import _retained
from .catalog import EvidenceCatalog
from .exact import ClassicalTransportIdentification, ExactTransportData
from .statistical import EmpiricalTable, LearnedCategorical, StatisticalTransportData


@dataclass(frozen=True, slots=True)
class TransportResponseGridQuery:
    """Finite mean-response request; unsupported coordinates remain in the result."""

    identification: ClassicalTransportIdentification
    catalog: EvidenceCatalog
    at: Sequence[Mapping[str, float]]
    bootstrap: int = OMITTED["transport_bootstrap"]
    coverage_level: float = OMITTED["transport_coverage_level"]
    estimator: EmpiricalTable | LearnedCategorical | str = "plugin"

    evaluation: TransportEvaluation = field(default_factory=TransportEvaluation)

    def __post_init__(self) -> None:
        require_evaluation(self.evaluation)
        coerce_fields(self, at=tuple(MappingProxyType(dict(point)) for point in self.at))


@dataclass(frozen=True, slots=True)
class TransportResponseGrid(ScientificResult):
    """Native-authorized response family with explicit point-local failures."""

    acceptance: Any = field(default=None, init=False, repr=False, compare=False)

    points: tuple[TransportGridPoint, ...]
    execution_id: str
    _execution: Any = field(repr=False, compare=False)

    def mean(self, point: int, outcome: str) -> float:
        row = self.points[point]
        if row["status"] != "available":
            raise ValueError(f"Grid point {point} is unavailable: {row['detail']}")
        return float(row["means"][outcome])

    def contrast(self, left: int, right: int, outcome: str) -> TransportContrast:
        """Transform two points using native paired draws and retained parent identity."""
        import json

        result = dict(json.loads(self._execution.contrast(left, right, outcome)))
        if result["interval"] is not None:
            result["interval"] = tuple(result["interval"])
        return TransportContrast(result)

    def scalar_projection(self, point: int, outcome: str) -> dict[str, Any]:
        """Return a scalar and loss receipt; this projection cannot impersonate the full grid."""
        import json

        return dict(json.loads(self._execution.scalar_projection(point, outcome)))

    def inspect(self) -> Any:
        import json

        from ...results._report import InspectionReport

        return InspectionReport(**json.loads(self._execution.inspection_json()))

    @artifact_export
    def export(self) -> ExportedArtifact[Any]:
        return artifact_from_receipt(self, bytes(self._execution.export()))


def _response_grid(native: Any, payload: str) -> TransportResponseGrid:
    import json

    parsed = json.loads(payload)
    return TransportResponseGrid(
        tuple(TransportGridPoint(point) for point in parsed["points"]),
        parsed["execution_id"],
        native.freeze(),
    )


def _prepare_response_grid(
    identification: ClassicalTransportIdentification,
    catalog: EvidenceCatalog,
    data: ExactTransportData | StatisticalTransportData,
    *,
    at: Sequence[Mapping[str, float]],
    estimator: EmpiricalTable | LearnedCategorical | str = "plugin",
    bootstrap: int = OMITTED["transport_bootstrap"],
    coverage_level: float = OMITTED["transport_coverage_level"],
    seed: int = 1,
    max_operations: int = 10_000_000,
    max_depth: int = 256,
    max_support_rows: int = 1_000_000,
    memory_bytes: int | None = None,
    cancel: Any = None,
) -> _PreparedEngine[TransportResponseGrid]:
    """Prepare exact or empirical finite responses on the common study lifecycle."""
    from ... import _native
    from ...estimation import _Controls, _PreparedEngine

    if not isinstance(data, (ExactTransportData, StatisticalTransportData)):
        raise TypeError("Grid data must be exact laws or explicit statistical providers")
    statistical = isinstance(data, StatisticalTransportData)
    native = _native.prepare_transport_grid(
        identification._native,
        catalog,
        data,
        [dict(point) for point in at],
        statistical=statistical,
        # Exact laws have no sampling uncertainty to estimate, so no estimator configures them.
        estimator=estimator if statistical else None,
        bootstrap=bootstrap,
        coverage_level=coverage_level,
        seed=seed,
        max_operations=max_operations,
        max_depth=max_depth,
        max_support_rows=max_support_rows,
        memory_bytes=memory_bytes,
        cancel=cancel,
    )
    return _PreparedEngine(native, kind="transport_grid", controls=_Controls(cancel=cancel))


def _grid_acceptance(result: Any, bound: bool) -> ArtifactAcceptance:
    import json

    # Read the actual native consumer's retained provider capability and ordered outcomes.
    view = json.loads(result._native.inspection_json())
    resumable = bool(view["capabilities"]["estimator_replay"])
    carried = view["support"]["payload"].get("points") or {}
    unresolved = tuple(
        f"{point['at']}: {point['status']}"
        for point in carried.get("points", ())
        if point["status"] != "available"
    )
    if not resumable:
        unresolved += (
            "raw statistical samples are not embedded; bind_snapshot before re-estimation",
        )
    return ArtifactAcceptance(
        "replayed",
        bound,
        True,
        resumable,
        proof="native grid proof/identity and per-point consumption; recorded failures remain unresolved",
        unresolved=unresolved,
    )


@artifact_consumer(
    proof="PreparedStudy<TransportGridState>::consume verifies ordered local outcomes and every embedded point",
    acceptance=_grid_acceptance,
    identity=(),
)
def _consume_response_grid(
    artifact: bytes,
    *,
    max_operations: int = 10_000_000,
    max_depth: int = 256,
    max_support_rows: int = 1_000_000,
    memory_bytes: int | None = None,
    cancel: Any = None,
    retained_identity: str | None = None,
) -> _PreparedEngine[TransportResponseGrid]:
    """Verify a grid without fetching, fitting, or rebuilding raw samples."""
    artifact = container_bytes(artifact)
    _retained.admit(
        artifact, retained_identity, "_consume_response_grid", "_consume_response_grid"
    )
    from ... import _native
    from ...estimation import _Controls, _PreparedEngine

    native = _native.consume_transport_grid(
        artifact,
        max_operations=max_operations,
        max_depth=max_depth,
        max_support_rows=max_support_rows,
        memory_bytes=memory_bytes,
        cancel=cancel,
    )
    return _PreparedEngine(native, kind="transport_grid", controls=_Controls(cancel=cancel))


def consume_response_grid(
    artifact: bytes,
    *,
    evaluation: TransportEvaluation | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> TransportResponseGrid:
    """Independently verify a response grid and read its ordered local outcomes.

    Every embedded point is consumed without fetching, fitting or rebuilding raw
    samples. The result is a read model, not a resumable study. ``evaluation``
    bounds replay; memory and cancellation belong to ``execution``.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.transport._impl.grid.consume_response_grid",
        "antecedent.transport._impl.grid.consume_response_grid(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
    )
    from ..._workflow import _consumed_transport_view

    limits = TransportEvaluation() if evaluation is None else evaluation
    require_evaluation(limits)

    def consume() -> Any:
        return _consume_response_grid(
            artifact,
            retained_identity=_retained.ADMITTED,
            max_operations=limits.max_operations,
            max_depth=limits.max_depth,
            max_support_rows=limits.max_support_rows,
        )

    prepared = consume() if execution is None else execution._call(consume)
    return _consumed_transport_view(
        prepared, _response_grid(prepared._native, prepared._native.last_result())
    )
