"""Advanced measured scalar producers and explicit internal candidate lifecycles.

A standard producer reports a measured interval whose calibration status is resolved from
the coverage records of its original native source and every actual scalar basis. Internal
candidate artifacts keep the calibration status not_measured. Other routes retain their own
refusal boundaries.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, Literal, cast

from antecedent import _reason_details

from .. import _checkpoint, _native
from .._checkpoint import Checkpoint
from .._measured_inference import MeasuredInference
from .._native import binary_nested_markov_scope as _binary_nested_markov_scope
from .._native import joint_bayesian_transport_scope as _joint_bayesian_transport_scope
from .._native import (
    sampled_observation_recovery_scope as _sampled_observation_recovery_scope,
)
from .._prepared_request import PreparedRequest
from .._validate import names
from ..errors import CausalTypeError, CausalUnsupportedError, CausalValueError
from ..execution import Execution
from ..graph import Admg
from ._controls import call_native, resolve
from ._impl import TransportIdentification, _non_negative
from ._joint_posterior import (
    JointTransportPriors,
    JointTransportSource,
    JointTransportTarget,
    _measured,
)
from ._nested_fisher import NestedFisherCandidate
from ._nested_posterior import NestedMarkovPosteriorCandidate, NestedMarkovPrior
from ._recovery import ObservationRecoveryQuery
from ._sampled_candidate import SampledRecoveryCandidate

__all__ = [
    "NestedFisherCandidate",
    "NestedMarkovPrior",
    "NestedMarkovPosteriorCandidate",
    "binary_nested_markov",
    "binary_nested_markov_pilot",
    "binary_nested_markov_fisher_interval",
    "joint_bayesian_transport",
    "sampled_observation_recovery",
]

_GRAPH_CLASSES = ("fixed_dag", "admg", "graph_posterior")
_MAX_BYTE = 255


def _unavailable(route: str, detail: str) -> CausalUnsupportedError:
    """A build without the route's native producer; a request in scope reaches it."""
    return CausalUnsupportedError(
        f"{detail}: {route} has no native producer in this build",
        reason_code="not_supported",
    )


def _identification_required(route: str, detail: str) -> CausalUnsupportedError:
    """A request inside the route's scope that names no identification to produce from."""
    return CausalUnsupportedError(
        f"{detail}: {route} produces its interval from an original identification and complete "
        "priors; supply identification= and priors=",
        reason_code="transport_missing_evidence",
    )


_names = partial(
    names,
    sequence_message="{what} must be a sequence of names",
    entry_error=CausalValueError,
    entry_message="{what} must hold non-empty names",
    duplicate_message="{what} must not repeat a name",
    as_list=True,
)


def _has_bidirected_edge(graph: Admg) -> bool:
    return any(graph.bidirected_neighbors(node) for node in graph.nodes())


def joint_bayesian_transport(
    *,
    sources: Sequence[Mapping[str, Any] | JointTransportSource],
    target: Mapping[str, Any] | JointTransportTarget | None,
    features: Sequence[str],
    graph: Admg | None = None,
    graph_class: str = "fixed_dag",
    dependence: str = "independent_samples",
    varying: str = "intercept",
    sharing: str = "independent_varying_blocks",
    draws: int = 4000,
    identification: TransportIdentification | None = None,
    priors: JointTransportPriors | None = None,
    treatment: str = "a",
    outcome: str = "y",
    max_unsupported_mass: float = 0.0,
    conflict_z_threshold: float = 3.0,
    level: float = 0.95,
    execution: Execution | None = None,
) -> MeasuredInference:
    """Return native-authorized measured inference for the target-effect scalar.

    Requires original identification, typed source/target and complete declared
    Gaussian priors. Every scalar retains its own record and actual basis; a
    configuration outside the measured known-variance finite validation design at .95
    is still reported, with calibration not_measured and its scope naming why. The
    original complete candidate law remains model-conditional and not_measured; these
    records are not universal prior calibration or confidence guarantees for arbitrary
    data-generating laws.
    """
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
        raise CausalTypeError("sources must be a sequence of source trials")
    if any(not isinstance(source, (Mapping, JointTransportSource)) for source in sources):
        raise CausalTypeError("every source must be a mapping")
    if target is not None and not isinstance(target, (Mapping, JointTransportTarget)):
        raise CausalTypeError("target must be a mapping or None")
    feature_names = _names(features, "features")
    if graph is not None and not isinstance(graph, Admg):
        raise CausalTypeError("graph must be an Admg or None")
    if not isinstance(graph_class, str) or graph_class not in _GRAPH_CLASSES:
        raise CausalValueError(f"graph_class must be one of {_GRAPH_CLASSES}")
    for name, value in (("dependence", dependence), ("varying", varying), ("sharing", sharing)):
        if not isinstance(value, str):
            raise CausalTypeError(f"{name} must be a string")
    declared = "admg" if graph is not None and _has_bidirected_edge(graph) else graph_class
    _non_negative("draws", draws)
    execution = resolve(execution)
    seed = execution.seed
    _non_negative("seed", seed)
    if (
        getattr(_native, "joint_transport_measured", None) is not None
        and identification is not None
    ):
        if declared != "fixed_dag":
            raise CausalUnsupportedError(
                _reason_details.bayesian_transport.UNSUPPORTED_GRAPH,
                reason_code="route_not_supported",
            )
        if graph is not None:
            raise CausalValueError(
                "candidate graph is bound by identification; omit the redundant graph argument"
            )
        if priors is None:
            raise CausalTypeError("candidate transport needs explicit complete priors")
        return _measured(
            level=level,
            execution=execution,
            sources=sources,
            target=target,
            features=feature_names,
            identification=identification,
            priors=priors,
            treatment=treatment,
            outcome=outcome,
            varying=varying,
            sharing=sharing,
            dependence=dependence,
            basis_degree=1,
            draws=draws,
            seed=seed,
            learned=False,
            max_unsupported_mass=max_unsupported_mass,
            conflict_z_threshold=conflict_z_threshold,
        )
    _joint_bayesian_transport_scope(
        declared,
        dependence,
        varying,
        sharing,
        len(feature_names),
        len(sources),
        target is not None and (isinstance(target, JointTransportTarget) or len(target) > 0),
        draws,
    )
    raise _identification_required(
        "antecedent.transport.joint_bayesian",
        _reason_details.bayesian_transport.IDENTIFICATION_REQUIRED,
    )


def _regime_table(
    names: list[str], index: Mapping[str, int], regime: Mapping[str, Any]
) -> tuple[list[int] | None, list[int], list[float]]:
    if not isinstance(regime, Mapping):
        raise CausalTypeError("every regime must be a mapping")
    counts = regime.get("counts")
    if isinstance(counts, (str, bytes)) or not isinstance(counts, Sequence):
        raise CausalTypeError("a regime needs counts, a sequence of cell counts")
    if len(counts) != 16:
        raise CausalUnsupportedError(
            "nested_markov.outside_binary_scope: the table is not the 2x2x2x2 binary cell table",
            reason_code="route_not_supported",
        )
    cells: list[float] = []
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            raise CausalTypeError("cell counts must be numbers")
        try:
            numeric = float(count)
        except OverflowError as error:
            raise CausalValueError(
                "cell counts must be finite", reason_code="invalid_argument"
            ) from error
        if not math.isfinite(numeric):
            raise CausalValueError("cell counts must be finite", reason_code="invalid_argument")
        cells.append(numeric)
    levels = regime.get("levels")
    if levels is not None and (
        isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence)
    ):
        raise CausalTypeError(
            "levels must be a sequence of integer domain sizes", reason_code="invalid_argument"
        )
    if levels is not None and len(levels) != 4:
        raise CausalUnsupportedError(
            "nested_markov.outside_binary_scope: a variable domain is not binary",
            reason_code="route_not_supported",
        )
    level_list = [2] * len(names) if levels is None else [_non_negative("level", v) for v in levels]
    intervened = regime.get("intervened")
    fixed: list[int] | None = None
    if intervened is not None:
        fixed = []
        for name in _names(intervened, "intervened"):
            if name not in index:
                raise CausalValueError(f"intervened variable {name!r} is not in the graph")
            fixed.append(index[name])
    return fixed, level_list, cells


def _nested_arguments(
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    max_iterations: int,
    tolerance: float,
) -> tuple[
    list[str],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[list[int] | None, list[int], list[float]]],
]:
    if not isinstance(graph, Admg):
        raise CausalTypeError("binary_nested_markov requires graph=Admg(...)")
    if isinstance(regimes, (str, bytes)) or not isinstance(regimes, Sequence):
        raise CausalTypeError("regimes must be a sequence of regime count tables")
    _non_negative("max_iterations", max_iterations)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise CausalTypeError("tolerance must be a number")
    try:
        finite_tolerance = math.isfinite(tolerance)
    except OverflowError as error:
        raise CausalValueError(
            "tolerance must be finite and positive", reason_code="invalid_argument"
        ) from error
    if not finite_tolerance or tolerance <= 0:
        raise CausalValueError(
            "tolerance must be finite and positive", reason_code="invalid_argument"
        )
    if len(regimes) != 1:
        raise CausalUnsupportedError(
            "nested_markov.outside_binary_scope: the route needs exactly the observational regime",
            reason_code="route_not_supported",
        )
    names = list(graph.nodes())
    if len(names) > 6:
        raise CausalUnsupportedError(
            "nested_markov.outside_binary_scope: more than 6 observed variables",
            reason_code="route_not_supported",
        )
    index = {name: position for position, name in enumerate(names)}
    directed = [
        (index[parent], index[child]) for parent in names for child in graph.children(parent)
    ]
    bidirected = sorted(
        {
            (min(index[a], index[b]), max(index[a], index[b]))
            for a in names
            for b in graph.bidirected_neighbors(a)
        }
    )
    tables = [_regime_table(names, index, regime) for regime in regimes]
    return names, directed, bidirected, tables


def _pilot_threshold(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CausalTypeError("refuse_constraint_residual_above must be numeric")
    try:
        if math.isfinite(value) and value >= 0:
            return float(value)
    except OverflowError:
        pass
    raise CausalValueError("refuse_constraint_residual_above must be finite and non-negative")


def _pilot_report(text: str) -> dict[str, Any]:
    return dict(json.loads(text))


def binary_nested_markov_pilot(
    *,
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    max_iterations: int = 50_000,
    tolerance: float = 1e-11,
    refuse_constraint_residual_above: float | None = None,
    execution: Execution | None = None,
) -> dict[str, Any]:
    """Fit the four-variable binary nested-Markov likelihood and compare point contrasts.

    Supply the selected X1 → X2 → X3 → X4 graph with X2 ↔ X4 and one observational
    regime containing 16 positive counts in binary order, X4 varying fastest. The
    returned report includes fitted cells and parameters, the likelihood, diagnostics,
    the model and plug-in contrasts for intervening on X2 and their separate scientific
    standings. This point calculation supplies no interval. A numerical refusal keeps
    its available fit diagnostics on the exception as ``fit_diagnostics``.

    Use ``advanced.prepare(advanced.binary_nested_markov_pilot, graph=..., regimes=...)``
    to retain the declaration for repeated fits with fresh execution controls.
    """
    args = _nested_arguments(graph, regimes, max_iterations, tolerance)
    text = resolve(execution)._call(
        _native.binary_nested_markov_pilot,
        *args,
        max_iterations,
        tolerance,
        _pilot_threshold(refuse_constraint_residual_above),
    )
    return _pilot_report(text)


def _prepare_binary_nested_markov_pilot(
    *,
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    max_iterations: int = 50_000,
    tolerance: float = 1e-11,
    refuse_constraint_residual_above: float | None = None,
    execution: Execution | None = None,
) -> PreparedRequest[dict[str, Any]]:
    args = _nested_arguments(graph, regimes, max_iterations, tolerance)
    policy = resolve(execution)
    program = policy._call(
        _native.prepare_binary_nested_markov_pilot,
        *args,
        max_iterations,
        tolerance,
        _pilot_threshold(refuse_constraint_residual_above),
    )
    return PreparedRequest(program.run, _pilot_report, policy)


def binary_nested_markov(
    *,
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    max_iterations: int = 50_000,
    tolerance: float = 1e-11,
    prior: NestedMarkovPrior | None = None,
    work: int | None = None,
    checkpoint: Checkpoint | Sequence[Checkpoint] | None = None,
    execution: Execution | None = None,
) -> MeasuredInference | Checkpoint:
    """Measured mean0, mean1 and contrast95 under the fixed full-11D posterior route.

    Native execution checks the frozen prior/sampler/model/count protocol and resolves
    each scalar's original measured basis. Evidence concerns the finite declared
    interior model design; it does not support arbitrary prior or model coverage.
    The underlying continuous posterior artifact retains not_measured standing.

    The sampler's four chains are independent, chain ``c`` drawing from the stream
    ``(seed, c)`` alone. ``work`` runs at most that many chains and returns a
    :class:`~antecedent.execution.Checkpoint` until every chain is held; passing it (or a
    sequence of checkpoints from several workers) as ``checkpoint`` with the same arguments
    continues the run and publishes exactly the uninterrupted call's result. A chain held twice
    counts once; state of another declaration, input, native build or stream scheme is refused
    with ``unit_checkpoint.binding_mismatch``.
    """
    execution = resolve(execution)
    arguments, prior = _nested_posterior_declaration(
        graph, regimes, max_iterations, tolerance, prior, execution.seed
    )
    names, directed, bidirected, tables = arguments
    alpha, beta = prior._wire()
    declaration = _checkpoint.canonical(
        {
            "variables": list(names),
            "directed": [list(edge) for edge in directed],
            "bidirected": [list(edge) for edge in bidirected],
            "regimes": [[fixed, list(levels), list(cells)] for fixed, levels, cells in tables],
            "max_iterations": max_iterations,
            "tolerance": float(tolerance),
            "alpha": list(alpha),
            "beta": list(beta),
            "seed": execution.seed,
        }
    )
    held = _checkpoint.states(checkpoint) if checkpoint is not None else ()
    return cast(
        "MeasuredInference | Checkpoint",
        _checkpoint.advance(
            _checkpoint.NESTED_MARKOV_POSTERIOR, declaration, work, held, execution
        ),
    )


def _nested_posterior_declaration(
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    max_iterations: int,
    tolerance: float,
    prior: NestedMarkovPrior | None,
    seed: int,
) -> tuple[
    tuple[
        list[str],
        list[tuple[int, int]],
        list[tuple[int, int]],
        list[tuple[list[int] | None, list[int], list[float]]],
    ],
    NestedMarkovPrior,
]:
    """The one validation of a nested-Markov posterior declaration, shared by every route."""
    arguments = _nested_arguments(graph, regimes, max_iterations, tolerance)
    if prior is None:
        prior = NestedMarkovPrior()
    if not isinstance(prior, NestedMarkovPrior):
        raise CausalTypeError("prior must be a NestedMarkovPrior", reason_code="invalid_argument")
    _non_negative("seed", seed)
    if seed > (1 << 64) - 1:
        raise CausalValueError(
            "seed must fit an unsigned 64-bit integer", reason_code="invalid_argument"
        )
    return arguments, prior


def _nested_posterior_candidate(
    *,
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    max_iterations: int = 50_000,
    tolerance: float = 1e-11,
    prior: NestedMarkovPrior | None = None,
    seed: int = 0,
    execution: Execution | None = None,
) -> NestedMarkovPosteriorCandidate:
    """Explicit internal candidate route, retaining original prior-sensitivity scope.

    The measured posterior is ``binary_nested_markov``; this route publishes the continuous
    posterior artifact itself, with the declaration validated by the same helper.
    """
    execution = resolve(execution)
    arguments, prior = _nested_posterior_declaration(
        graph, regimes, max_iterations, tolerance, prior, seed
    )
    candidate = getattr(_native, "nested_markov_posterior_candidate", None)
    if candidate is not None:
        alpha, beta = prior._wire()
        native = call_native(
            execution,
            candidate,
            *arguments,
            max_iterations,
            tolerance,
            alpha,
            beta,
            seed,
            cancel=None,
            memory=None,
        )
        return NestedMarkovPosteriorCandidate._from_native(native)
    _binary_nested_markov_scope(*arguments)
    raise _unavailable(
        "antecedent.transport.binary_nested_markov", _reason_details.nested_markov.PRODUCER_MISSING
    )


def _row(row: Sequence[int]) -> tuple[int, int, int, int]:
    if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != 4:
        raise CausalTypeError("a row is (id, responses, proxies, fully)")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in row):
        raise CausalTypeError("row fields must be integers")
    row_id, responses, proxies, fully = row
    if not 0 <= row_id <= 2**64 - 1 or any(
        not 0 <= value <= _MAX_BYTE for value in (responses, proxies, fully)
    ):
        raise CausalValueError("a row id must be in 0..=2**64-1 and each pattern field in 0..=255")
    return row_id, responses, proxies, fully


def binary_nested_markov_fisher_interval(
    *,
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    nominal_level: float = 0.95,
    max_iterations: int = 50_000,
    tolerance: float = 1e-11,
    execution: Execution | None = None,
) -> MeasuredInference:
    """Native-authorized Fisher/delta mean0, mean1 and contrast intervals.

    Each scalar resolves its actual construction and current measured record. The
    finite interior IID binary validation protocol and original supported ID remain
    mandatory; other nominal levels/options/count scopes refuse without support
    the complete not_measured candidate covariance or an arbitrary model.
    """
    return cast(
        MeasuredInference,
        _nested_fisher_entry(
            graph=graph,
            regimes=regimes,
            nominal_level=nominal_level,
            max_iterations=max_iterations,
            tolerance=tolerance,
            measured=True,
            execution=execution,
        ),
    )


def _nested_fisher_candidate(**kwargs: Any) -> NestedFisherCandidate:
    """Explicit internal Fisher candidate with its original 90/95 numerical scope."""
    return cast(NestedFisherCandidate, _nested_fisher_entry(**kwargs, measured=False))


def _nested_fisher_entry(
    *,
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    nominal_level: float = 0.95,
    max_iterations: int = 50_000,
    tolerance: float = 1e-11,
    measured: bool,
    execution: Execution | None = None,
) -> MeasuredInference | NestedFisherCandidate:
    """Shared original-domain validation and separate native authority dispatch."""
    execution = resolve(execution)
    if isinstance(nominal_level, bool) or not isinstance(nominal_level, (int, float)):
        raise CausalTypeError("nominal_level must be a number")
    try:
        valid_level = math.isfinite(nominal_level) and 0 < nominal_level < 1
    except OverflowError:
        valid_level = False
    if not valid_level:
        raise CausalValueError(
            "nested_markov.fisher_invalid_level: nominal level must lie between zero and one",
            reason_code="invalid_argument",
        )
    arguments = _nested_arguments(graph, regimes, max_iterations, tolerance)
    # The only bounds are the native count's own range: zero sweeps cannot fit, and a count
    # beyond 64 bits cannot be represented. How many sweeps a run may take is the execution's.
    if not 1 <= max_iterations <= 2**64 - 1:
        raise CausalValueError(
            "nested_markov.fisher_invalid_options: max_iterations must be a positive 64-bit count",
            reason_code="invalid_argument",
        )
    from .. import _native

    candidate = getattr(
        _native,
        "nested_markov_fisher_measured" if measured else "nested_markov_fisher_candidate",
        None,
    )
    if candidate is not None:
        native = call_native(
            execution,
            candidate,
            *arguments,
            nominal_level,
            max_iterations,
            tolerance,
            cancel="cancel" if measured else None,
            memory="memory_limit_bytes" if measured else None,
        )
        return (
            MeasuredInference._from_native(native)
            if measured
            else NestedFisherCandidate._from_native(native)
        )
    _binary_nested_markov_scope(*arguments)
    raise _unavailable(
        "antecedent.transport.binary_nested_markov_fisher_interval",
        _reason_details.nested_markov.PRODUCER_MISSING,
    )


def sampled_observation_recovery(
    *,
    stage: Any,
    query: ObservationRecoveryQuery,
    rows: Sequence[Sequence[int]],
    snapshot: str,
    replicates: int = 2000,
    interval_method: Literal["bootstrap_bca"] = "bootstrap_bca",
    execution: Execution | None = None,
) -> MeasuredInference:
    """Measured recovered-effect scalar with original native recovery proof.

    The measured finite IID missingness design supports BCa whole-row intervals at
    .95 with 2000 bootstrap replicates and 1000..4000 original rows; other counts and rows outside that range are
    reported with a calibration annotation, never refused. Native
    execution and fresh replay retain the original query, proof, data, configuration
    and complete attempted-work receipt. The original recovery artifact and numerical
    diagnostics stay not_measured.
    """
    execution = resolve(execution)
    return cast(
        MeasuredInference,
        _sampled_recovery_entry(
            stage=stage,
            query=query,
            rows=rows,
            snapshot=snapshot,
            replicates=replicates,
            seed=execution.seed,
            interval_method=interval_method,
            measured=True,
            execution=execution,
        ),
    )


def _sampled_observation_recovery_candidate(**kwargs: Any) -> SampledRecoveryCandidate:
    """Explicit internal original BCa candidate."""
    return cast(SampledRecoveryCandidate, _sampled_recovery_entry(**kwargs, measured=False))


def _sampled_recovery_entry(
    *,
    stage: Any,
    query: ObservationRecoveryQuery,
    rows: Sequence[Sequence[int]],
    snapshot: str,
    replicates: int = 2000,
    seed: int = 0,
    interval_method: Literal["bootstrap_bca"] = "bootstrap_bca",
    measured: bool,
    execution: Execution | None = None,
) -> MeasuredInference | SampledRecoveryCandidate:
    """Original query/row validation with distinct native authority dispatch."""
    execution = resolve(execution)
    if not isinstance(stage, _native.ObservationRecoveryStage):
        raise CausalTypeError("stage must retain an original native recovery stage")
    if interval_method != "bootstrap_bca":
        raise CausalValueError("interval_method must be bootstrap_bca")
    outcome = getattr(stage, "outcome", None)
    if outcome not in ("recovered", "nonrecoverable"):
        raise CausalTypeError("stage must be the stage of identify_observation_recovery")
    if not isinstance(query, ObservationRecoveryQuery):
        raise CausalTypeError("query must be an ObservationRecoveryQuery")
    if not isinstance(snapshot, str) or not snapshot.strip():
        raise CausalValueError("snapshot must name the rows' snapshot")
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise CausalTypeError("rows must be a sequence of (id, responses, proxies, fully)")
    _non_negative("replicates", replicates)
    if replicates < 2:
        raise CausalValueError("BCa requires at least 2 whole-row bootstrap replicates")
    _non_negative("seed", seed)
    if seed > 2**64 - 1 or replicates > 2**64 - 1:
        raise CausalValueError("seed and replicates must fit unsigned 64-bit integers")
    checked = [_row(row) for row in rows]
    _sampled_observation_recovery_scope(
        outcome == "recovered",
        len(query.partially_observed),
        len(query.fully_observed),
        replicates,
        checked,
    )
    candidate = getattr(stage, "sampled_measured" if measured else "sampled_candidate", None)
    if candidate is None:
        raise _unavailable(
            "antecedent.transport.sampled_observation_recovery",
            _reason_details.sampled_recovery.PRODUCER_MISSING,
        )
    produced = call_native(
        execution,
        candidate,
        query.population,
        query.observed_regime,
        [(p.variable, p.response, p.proxy) for p in query.partially_observed],
        list(query.fully_observed),
        checked,
        snapshot,
        replicates,
        seed,
        interval_method,
        cancel="cancel" if measured else None,
        memory="memory_limit_bytes" if measured else None,
    )
    if measured:
        return MeasuredInference._from_native(produced)
    payload, artifact = produced
    return SampledRecoveryCandidate._from_native(payload, bytes(artifact))
