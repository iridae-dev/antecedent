"""Explicit provider-backed nuisance learner fit and predict operations.

Each operation executes through :class:`ProviderRegistry`, so verification is evaluated
for that exact request. This module does not by itself provide cross-fitting or establish
that a pretrained model excludes evaluation rows.

:func:`antecedent.analyze` and :func:`antecedent.prepare` take the learners as a study
setting. ``estimator`` is the only knob on that call: ``aipw``, ``dml`` (the partially
linear score), ``dr_learner`` or ``causal_forest``. :func:`analyze_ate` keeps the older
reading, ``estimator`` and ``score`` together, as the compatibility wrapper. The direct
entries :func:`dml_ate`, :func:`aipw_ate`, :func:`dr_learner_ate`, and :func:`causal_forest_ate`
are deprecated wrappers around the compiled fit. :func:`cross_fit_aipw` is the
deprecated prediction-only entry for callers supplying their own fold assignment;
:func:`analyze_ate` with ``fold_ids`` cross-fits on that assignment and returns the
out-of-fold ``control``, ``treated`` and ``propensity`` predictions with the estimate.
"""

from __future__ import annotations

import base64
import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from . import _deprecation
from . import _reason_details as reason_details
from .errors import INVALID_ARGUMENT, CausalTypeError, CausalUnsupportedError, CausalValueError
from .execution import Execution, native_controls
from .extensibility import (
    FoldPolicy,
    ProviderRegistry,
    ProviderResult,
    _digest,
    _request_digest,
    _spec_evidence,
    connect_learner,
)


@dataclass(frozen=True, slots=True)
class ExternalLearner:
    """A registered provider's declared nuisance task and fit behavior.

    Providers use ``query_family='nuisance_learner'`` and declare ``mean``. Connecting
    one to this slot goes through the interface contract (``fit``, ``predict`` and
    ``mean``). Fit returns a model in ``ProviderExecution.artifact``; prediction
    receives it as base64 in its request. A variable ``output_shape`` declaration is
    needed because folds vary in size. The fold policy is :class:`~antecedent.extensibility.FoldPolicy`.
    Weighted fitting additionally requires ``sample_weights`` in the provider's declared
    ``data_dependence``.
    """

    registry: ProviderRegistry
    name: str
    task: Literal["regression", "binary_probability"]
    supports_weights: bool = False
    training: Literal["fold_fit", "frozen", "fine_tuned"] = "fold_fit"
    configuration: Mapping[str, Any] | None = None
    _pinned_spec_digest: str | None = field(default=None, repr=False, compare=False)
    #: ``predict`` is a pure function of the artifact bytes and the rows. A provider
    #: that needs live process state is not portable. Recorded from the artifact codec.
    portable: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        spec = self.registry._entry(self.name)[0].spec
        object.__setattr__(self, "portable", spec.artifact_codec == PORTABLE_PREDICTION_MAP)
        if type(self) is ExternalLearner:
            _require_iid_policy(spec.fold_policy)

    def fit(self, x: Any, y: Any, weights: Any | None = None) -> FittedExternalLearner:
        """Fit or bind the model to these training rows and retain the execution receipt."""
        return self._fit(x, y, weights, None)

    def _fit_columns(
        self,
        columns: NDArray[np.float64],
        y: NDArray[np.float64],
        weights: NDArray[np.float64] | None,
        callback_bytes: int,
    ) -> FittedExternalLearner:
        # Each row here is one contiguous feature column in the native allocation.
        return self._fit(columns.T, y, weights, callback_bytes)

    def _fit(
        self, x: Any, y: Any, weights: Any | None, callback_bytes: int | None
    ) -> FittedExternalLearner:
        if self.task not in ("regression", "binary_probability"):
            raise CausalValueError("unknown nuisance prediction task")
        if self.training not in ("fold_fit", "frozen", "fine_tuned"):
            raise CausalValueError("unknown nuisance training declaration")
        spec = self.registry._entry(self.name)[0].spec
        if (
            self._pinned_spec_digest is not None
            and _digest("spec", _spec_evidence(spec)) != self._pinned_spec_digest
        ):
            raise CausalValueError("nuisance provider specification changed during the run")
        forecast_adapter = isinstance(self, ForecastNuisanceAdapter) and (
            self.information_contract == "iid_row_conditional_mean"
            and "iid_row_conditional_mean" in spec.data_dependence
        )
        connect_learner(spec, as_learner=forecast_adapter)
        if type(self.supports_weights) is not bool:
            raise CausalValueError("supports_weights must be a bool")
        if self.supports_weights and "sample_weights" not in spec.data_dependence:
            raise CausalValueError("provider does not declare sample_weights in data_dependence")
        copy_inputs = callback_bytes is None
        matrix = _matrix(x, copy=copy_inputs)
        target = _vector(y, matrix.shape[0], "target", copy=copy_inputs)
        if self.task == "binary_probability" and np.any((target != 0) & (target != 1)):
            raise CausalValueError("binary probability targets must be 0 or 1")
        selected_weights = None
        if weights is not None:
            if not self.supports_weights:
                raise CausalValueError("nuisance provider does not declare sample-weight support")
            selected_weights = _vector(weights, matrix.shape[0], "weights", copy=copy_inputs)
            if np.any(selected_weights < 0) or not np.any(selected_weights > 0):
                raise CausalValueError("weights must be nonnegative and have positive mass")
        config = copy.deepcopy(dict(self.configuration or {}))
        digest = _digest("spec", _spec_evidence(spec))
        request = {
            "operation": "fit",
            "version": 1,
            "task": self.task,
            "training": self.training,
            "configuration": config,
            "x": matrix,
            "y": target,
            "weights": selected_weights,
        }
        request_digest = _request_digest(request)
        result = self.registry.execute(self.name, request)
        if _request_digest(request) != request_digest:
            raise CausalValueError("nuisance provider changed its fit request")
        if _digest("spec", _spec_evidence(self.registry._entry(self.name)[0].spec)) != digest:
            raise CausalValueError("nuisance provider specification changed during fit")
        if result.estimate.size != 0 or result.uncertainty is not None or result.artifact is None:
            raise CausalValueError(
                "nuisance fit must return an empty estimate and a model artifact"
            )
        return FittedExternalLearner(
            self.registry,
            self.name,
            self.task,
            config,
            _request_digest(config),
            digest,
            bytes(result.artifact),
            matrix.shape[1],
            result if callback_bytes is None else replace(result, callback_bytes=callback_bytes),
            FoldPolicy.decode(spec.fold_policy),
        )


@dataclass(frozen=True, slots=True)
class ForecastNuisanceAdapter(ExternalLearner):
    """Opt in to IID-row conditional means from a compatible forecast provider.

    The provider must declare ``iid_row_conditional_mean`` in ``data_dependence`` and
    implement the nuisance fit/predict operations. This is not a temporal validation
    contract; time-ordered cross-fitting remains refused.
    """

    information_contract: Literal["iid_row_conditional_mean"] = "iid_row_conditional_mean"


def _snapshot_learner(learner: ExternalLearner) -> ExternalLearner:
    """Pin one run's specification and copy its configuration before any folds execute."""
    with learner.registry._execution_lock:
        spec = learner.registry._entry(learner.name)[0].spec
        return replace(
            learner,
            configuration=copy.deepcopy(dict(learner.configuration or {})),
            _pinned_spec_digest=_digest("spec", _spec_evidence(spec)),
        )


@dataclass(frozen=True, slots=True)
class FittedExternalLearner:
    """A fitted model and its fit receipt; each prediction has its own trust receipt."""

    registry: ProviderRegistry
    name: str
    task: str
    configuration: Mapping[str, Any]
    configuration_digest: str
    spec_digest: str
    model: bytes
    n_features: int
    fit_receipt: ProviderResult
    fold_policy: FoldPolicy

    def predict(self, x: Any) -> ProviderResult:
        """Predict on the supplied rows and return the registry's validated result."""
        return self._predict(x, None)

    def _predict_columns(self, columns: NDArray[np.float64], callback_bytes: int) -> ProviderResult:
        return self._predict(columns.T, callback_bytes)

    def _predict(self, x: Any, callback_bytes: int | None) -> ProviderResult:
        matrix = _matrix(x, copy=callback_bytes is None)
        if matrix.shape[1] != self.n_features:
            raise CausalValueError("nuisance prediction feature count differs from fit")
        if _request_digest(self.configuration) != self.configuration_digest:
            raise CausalValueError("nuisance configuration changed since fit")
        if (
            _digest("spec", _spec_evidence(self.registry._entry(self.name)[0].spec))
            != self.spec_digest
        ):
            raise CausalValueError("nuisance provider specification changed since fit")
        request = {
            "operation": "predict",
            "version": 1,
            "task": self.task,
            "configuration": copy.deepcopy(dict(self.configuration)),
            "x": matrix,
            "model_base64": base64.b64encode(self.model).decode("ascii"),
        }
        request_digest = _request_digest(request)
        result = self.registry.execute(self.name, request)
        if _request_digest(request) != request_digest:
            raise CausalValueError("nuisance provider changed its prediction request")
        if (
            _digest("spec", _spec_evidence(self.registry._entry(self.name)[0].spec))
            != self.spec_digest
        ):
            raise CausalValueError("nuisance provider specification changed during prediction")
        if result.estimate.shape != (matrix.shape[0],) or result.uncertainty is not None:
            raise CausalValueError("nuisance prediction needs one point value per row")
        if self.task == "binary_probability" and np.any(
            (result.estimate < 0) | (result.estimate > 1)
        ):
            raise CausalValueError("nuisance probability predictions must lie in [0, 1]")
        return result if callback_bytes is None else replace(result, callback_bytes=callback_bytes)


@dataclass(frozen=True, slots=True)
class CrossFittedAipwNuisances:
    """Held-out nuisance predictions, folds, and per-model provider receipts.

    Each group of three provenance entries corresponds to the control outcome,
    treated outcome, and propensity model for a fold, in fold order. The numeric
    identifier in each provenance entry links it to the fit and prediction receipts.
    """

    control: tuple[float, ...]
    treated: tuple[float, ...]
    propensity: tuple[float, ...]
    fold_ids: tuple[int, ...]
    provenance: tuple[tuple[str, ...], ...]
    receipts: tuple[tuple[int, ProviderResult, ProviderResult], ...]
    fold_policy: FoldPolicy


@dataclass(frozen=True, slots=True)
class ExternalAteEstimate:
    """A static DAG ATE estimate and the evidence for its external nuisance fits.

    Its standard error is the IID cross-fitted score standard error; its validity
    requires the declared causal graph and the usual nuisance-rate conditions.
    External provider claims and any prior training overlap remain unverified except
    to the extent of the individual exact-request receipts.
    """

    estimator: Literal["dml", "aipw", "dr_learner", "causal_forest"]
    score: Literal["aipw", "partially_linear"]
    estimate: float
    standard_error: float
    row_ids: tuple[int, ...]
    fold_ids: tuple[int, ...]
    adjustment_set: tuple[str, ...]
    provenance: tuple[tuple[str, ...], ...]
    assumptions: tuple[Mapping[str, Any], ...]
    cate: tuple[float, ...] | None
    cate_standard_errors: tuple[float, ...] | None
    receipts: tuple[tuple[int, ProviderResult, ProviderResult], ...]
    fold_policy: FoldPolicy
    #: Out-of-fold treatment propensity of each analysed row as the learner returned it, when
    #: the fit cross-fits one (set by :func:`analyze_ate`, weighted fits included; the direct
    #: entries leave it ``None``).
    propensity: tuple[float, ...] | None = None
    #: The compiled identification as ``(status, method, assumption_count, derivation_steps)``,
    #: set by :func:`analyze_ate` and the direct entries from the study the estimate ran in.
    identification: tuple[str, str, int, int] | None = None
    #: Out-of-fold control-arm outcome prediction of each analysed row, set by
    #: :func:`analyze_ate` for the ``dml`` and ``dr_learner`` estimators and for ``aipw``
    #: (``None`` for the direct entries and for ``causal_forest``). Each value comes from
    #: models fitted on the other folds.
    control: tuple[float, ...] | None = None
    #: Out-of-fold treated-arm outcome prediction of each analysed row; see :attr:`control`.
    treated: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class Learners:
    """The outcome-regression and propensity learners a study declares.

    ``outcome`` must be a ``regression`` learner and ``treatment`` a ``binary_probability``
    learner. Each run pins both providers' specifications and configurations, and their names,
    specification digests and configuration digests become the declaration's identity, so two
    studies that differ only in their learners compile to different programs.
    """

    outcome: ExternalLearner
    treatment: ExternalLearner

    def __post_init__(self) -> None:
        _check_iid_learners(self.outcome, self.treatment)


def _learner_identity(learner: ExternalLearner) -> dict[str, Any]:
    return {
        "name": learner.name,
        "task": learner.task,
        "training": learner.training,
        "supports_weights": learner.supports_weights,
        "spec": learner._pinned_spec_digest,
        "configuration": _request_digest(dict(learner.configuration or {})),
        "portable": learner.portable,
    }


def _columns(data: Mapping[str, Any]) -> tuple[list[str], list[NDArray[np.float64]], int]:
    if (
        not isinstance(data, Mapping)
        or not data
        or any(not isinstance(k, str) or not k for k in data)
    ):
        raise CausalValueError("data must map nonempty column names to numeric columns")
    names = list(data)
    raw_columns = [np.asarray(data[name], dtype=np.float64) for name in names]
    n = len(raw_columns[0]) if raw_columns[0].ndim == 1 else 0
    if not n or any(
        column.shape != (n,) or not np.isfinite(column).all() for column in raw_columns
    ):
        raise CausalValueError("data columns must be nonempty, finite and equally sized")
    return names, raw_columns, n


#: Artifact codec whose bytes are a prediction map: ``predict`` reads only those
#: bytes and the rows. Any other codec needs live process state.
PORTABLE_PREDICTION_MAP = "portable_prediction_map_v1"

#: One refusal for a non-portable learner declared on smoothed dose, trial AIPW
#: or joint-cell scores. The runtime reason is ``route_not_supported``.
LEARNER_NOT_PORTABLE = reason_details.dose_response.LEARNER_NOT_PORTABLE

PORTABLE_ROUTES = ("smoothed_dose", "trial_aipw", "joint_cells")


def declare_portable_route(route: str, learners: Learners) -> Learners:
    """Admit ``learners`` on a route that evaluates ``predict`` from the artifact.

    ``route`` is ``smoothed_dose``, ``trial_aipw`` or ``joint_cells``. A learner
    whose predict needs live process state is refused with
    :data:`LEARNER_NOT_PORTABLE`. The same learner stays admissible on a route
    that refits in process.
    """
    if route not in PORTABLE_ROUTES:
        raise CausalValueError(f"unknown portable learner route {route!r}")
    if not isinstance(learners, Learners):
        raise CausalValueError("learners must be a Learners declaration")
    for role, learner in (("outcome", learners.outcome), ("treatment", learners.treatment)):
        if not learner.portable:
            raise CausalUnsupportedError(
                f"{LEARNER_NOT_PORTABLE}: the {role} learner's predict needs live process "
                f"state; {route} evaluates predict from the artifact bytes and the rows",
                reason_code="route_not_supported",
            )
    return learners


def _require_iid_policy(policy: FoldPolicy | str) -> None:
    if not FoldPolicy.decode(policy).estimator_honours():
        raise CausalValueError("temporal cross-fitting is not supported by this fold contract")


def _check_iid_learners(outcome: ExternalLearner, treatment: ExternalLearner) -> None:
    """Check both current declarations before passing them to an IID cross-fit."""
    if not isinstance(outcome, ExternalLearner) or not isinstance(treatment, ExternalLearner):
        raise CausalValueError("outcome and treatment must be ExternalLearner instances")
    for learner in (outcome, treatment):
        if isinstance(learner, OriginScopedLearner):
            raise CausalValueError("shuffled folds are refused for an origin-scoped series model")
    for learner in (outcome, treatment):
        _require_iid_policy(learner.registry._entry(learner.name)[0].spec.fold_policy)


def _fold_policy(value: FoldPolicy | str, *, iid: FoldPolicy) -> FoldPolicy:
    """Decode a legacy word onto the fold policy. ``iid`` is this route's policy."""
    if value == "iid":
        policy = iid
    else:
        try:
            policy = FoldPolicy.decode(value)
        except (TypeError, ValueError) as error:
            raise CausalValueError(str(error)) from error
    _require_iid_policy(policy)
    return policy


def _check_estimator(estimator: str, score: str) -> None:
    if estimator not in ("dml", "aipw", "dr_learner", "causal_forest"):
        raise CausalValueError("unknown external learner estimator")
    if score not in ("aipw", "partially_linear") or (estimator != "dml" and score != "aipw"):
        raise CausalValueError("invalid score for the requested estimator")


def analyze_ate(
    data: Mapping[str, Any],
    edges: Any,
    treatment_name: str,
    outcome_name: str,
    *,
    learners: Learners,
    folds: int | None = None,
    fold_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
    weights: Any | None = None,
    fold_policy: FoldPolicy | str = FoldPolicy.HOST_OWNED,
    estimator: Literal["dml", "aipw", "dr_learner", "causal_forest"] = "dml",
    score: Literal["aipw", "partially_linear"] = "aipw",
    execution: Execution | None = None,
) -> ExternalAteEstimate:
    """Compatibility wrapper for a static DAG average effect with declared learners.

    Today's reading stays: the default is ``estimator="dml"`` with ``score="aipw"``, and
    any score other than ``"aipw"`` is accepted only with ``estimator="dml"``. The study
    setting that replaces this call is :func:`antecedent.analyze` / :func:`antecedent.prepare`,
    where ``estimator`` is the only knob and ``dml`` means the partially linear score.

    ``fold_ids`` cross-fits on the caller's own folds instead of the study's seeded plan:
    one non-negative fold id per row of ``data`` (at most 65535), where the largest id plus
    one is the fold count and every fold must keep at least one analysed row. It is exclusive
    with ``folds`` and is accepted for ``estimator="dml"`` and ``"dr_learner"``; the ``aipw``
    estimator fixes five study-assigned folds, so request the same cross-fitted AIPW nuisances
    with ``estimator="dml"`` and ``score="aipw"``. The result's ``fold_ids`` are the ids of the
    analysed rows and its ``control`` and ``treated`` hold the out-of-fold outcome predictions
    of each analysed row, so a caller who needs the nuisance predictions of explicit folds reads
    them here.
    """
    if not isinstance(learners, Learners):
        raise CausalValueError("learners must be a Learners declaration")
    return _fit_static_ate(
        data,
        edges,
        treatment_name,
        outcome_name,
        outcome=learners.outcome,
        treatment=learners.treatment,
        folds=folds,
        weights=weights,
        fold_policy=fold_policy,
        estimator=estimator,
        score=score,
        execution=execution,
        fold_ids=fold_ids,
    )


def _declared_fold_ids(fold_ids: Any, n: int, folds: int | None) -> list[int] | None:
    """The caller's fold ids as a list of non-negative 16-bit integers, one per data row."""
    if fold_ids is None:
        return None
    if folds is not None:
        raise CausalValueError(
            "folds and fold_ids both declare the cross-fit plan; give one of them",
            reason_code=INVALID_ARGUMENT,
        )
    ids = np.asarray(fold_ids)
    if (
        ids.shape != (n,)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids > 65535)
    ):
        raise CausalValueError(
            "fold ids must be nonnegative 16-bit integers aligned with rows",
            reason_code=INVALID_ARGUMENT,
        )
    return [int(v) for v in ids]


def _fit_static_ate(
    data: Mapping[str, Any],
    edges: Any,
    treatment_name: str,
    outcome_name: str,
    *,
    outcome: ExternalLearner,
    treatment: ExternalLearner,
    folds: int | None,
    weights: Any | None,
    fold_policy: FoldPolicy | str,
    estimator: Literal["dml", "aipw", "dr_learner", "causal_forest"],
    score: Literal["aipw", "partially_linear"],
    execution: Execution | None,
    fold_ids: Any = None,
) -> ExternalAteEstimate:
    from . import _native

    _check_iid_learners(outcome, treatment)
    policy = _fold_policy(fold_policy, iid=FoldPolicy.HOST_OWNED)
    _check_estimator(estimator, score)
    outcome, treatment = _snapshot_learner(outcome), _snapshot_learner(treatment)
    identity = json.dumps(
        {"outcome": _learner_identity(outcome), "treatment": _learner_identity(treatment)},
        sort_keys=True,
        separators=(",", ":"),
    )
    names, raw_columns, n = _columns(data)
    selected_weights = None if weights is None else _vector(weights, n, "weights")
    declared_folds = _declared_fold_ids(fold_ids, n, folds)
    (
        point,
        se,
        rows,
        fold_ids,
        adjustment,
        provenance,
        assumptions,
        cate,
        cate_se,
        receipts,
        (propensity, identification, control, treated),
    ) = _native.declared_learner_ate(
        names,
        raw_columns,
        list(edges),
        treatment_name,
        outcome_name,
        outcome,
        treatment,
        identity=identity,
        folds=folds,
        fold_ids=declared_folds,
        weights=selected_weights,
        method=estimator,
        score=score,
        **native_controls(
            execution,
            seed="seed",
            cancel="cancel",
            memory="memory_limit_bytes",
        ),
    )
    return ExternalAteEstimate(
        estimator,
        score,
        point,
        se,
        tuple(rows),
        tuple(fold_ids),
        tuple(names[index] for index in adjustment),
        tuple(tuple(item) for item in provenance),
        tuple(json.loads(assumptions)),
        None if cate is None else tuple(cate),
        None if cate_se is None else tuple(cate_se),
        tuple(receipts),
        policy,
        None if propensity is None else tuple(propensity),
        identification,
        None if control is None else tuple(control),
        None if treated is None else tuple(treated),
    )


_ANALYZE = (
    "antecedent.analyze(data, graph=edges, query=antecedent.AverageEffect(treatment_name, outcome_name), "
    "learners=antecedent.external_learners.Learners(outcome, treatment), estimator={estimator!r})"
)


def _study_replacement(
    estimator: str, score: str = "aipw", *, folds: int | None = None, weights: Any = None
) -> str:
    selector = "aipw" if estimator == "dml" and score == "aipw" else estimator
    study = _ANALYZE.format(estimator=selector)
    if folds is not None or weights is not None or (estimator == "dml" and score == "aipw"):
        return (
            "antecedent.external_learners.analyze_ate with learners=Learners(outcome, treatment) "
            f"and estimator={estimator!r}, score={score!r}, folds={folds!r}, preserving weights and execution, "
            f"or {study} for a five-fold unweighted {selector} study"
        )
    return study


def dml_ate(
    data: Mapping[str, Any],
    edges: Any,
    treatment_name: str,
    outcome_name: str,
    *,
    outcome: ExternalLearner,
    treatment: ExternalLearner,
    folds: int | None = None,
    weights: Any | None = None,
    fold_policy: FoldPolicy | str = FoldPolicy.HOST_OWNED,
    estimator: Literal["dml", "aipw", "dr_learner", "causal_forest"] = "dml",
    score: Literal["aipw", "partially_linear"] = "aipw",
    execution: Execution | None = None,
) -> ExternalAteEstimate:
    """Identify a static DAG and fit its binary-treatment DML AIPW estimate.

    The supplied graph is the caller's causal assumption. Only IID cross-fitting
    is implemented; temporal training and validation are explicitly refused.
    Provider receipts are returned for every fold and treatment arm.

    For a partially linear fit use :func:`antecedent.analyze` with ``estimator="dml"``.
    To keep this wrapper's default DML fit with its AIPW score, use :func:`analyze_ate`
    with the same folds, weights and execution.
    """
    _deprecation.compiled_wrapper_deprecated(
        "antecedent.external_learners.dml_ate",
        _study_replacement(estimator, score, folds=folds, weights=weights),
    )
    return _direct_ate(
        data,
        edges,
        treatment_name,
        outcome_name,
        outcome=outcome,
        treatment=treatment,
        folds=folds,
        weights=weights,
        fold_policy=fold_policy,
        estimator=estimator,
        score=score,
        execution=execution,
    )


def _direct_ate(
    data: Mapping[str, Any],
    edges: Any,
    treatment_name: str,
    outcome_name: str,
    *,
    outcome: ExternalLearner,
    treatment: ExternalLearner,
    folds: int | None = None,
    weights: Any | None = None,
    fold_policy: FoldPolicy | str = FoldPolicy.HOST_OWNED,
    estimator: Literal["dml", "aipw", "dr_learner", "causal_forest"] = "dml",
    score: Literal["aipw", "partially_linear"] = "aipw",
    execution: Execution | None = None,
) -> ExternalAteEstimate:
    result = _fit_static_ate(
        data,
        edges,
        treatment_name,
        outcome_name,
        outcome=outcome,
        treatment=treatment,
        folds=folds,
        weights=weights,
        fold_policy=fold_policy,
        estimator=estimator,
        score=score,
        execution=execution,
    )
    return replace(result, propensity=None, control=None, treated=None)


def aipw_ate(
    data: Mapping[str, Any], edges: Any, treatment_name: str, outcome_name: str, **kwargs: Any
) -> ExternalAteEstimate:
    """Identify a static DAG and fit the supported five-fold external AIPW route.

    Deprecated: :func:`antecedent.analyze` with ``estimator="aipw"`` returns the same numbers.
    """
    _deprecation.compiled_wrapper_deprecated(
        "antecedent.external_learners.aipw_ate",
        _study_replacement("aipw", folds=kwargs.get("folds"), weights=kwargs.get("weights")),
    )
    return _direct_ate(data, edges, treatment_name, outcome_name, estimator="aipw", **kwargs)


def dr_learner_ate(
    data: Mapping[str, Any], edges: Any, treatment_name: str, outcome_name: str, **kwargs: Any
) -> ExternalAteEstimate:
    """Fit external nuisances with the built-in linear DR-learner final stage.

    Deprecated: :func:`antecedent.analyze` with ``estimator="dr_learner"`` returns the same numbers.
    """
    _deprecation.compiled_wrapper_deprecated(
        "antecedent.external_learners.dr_learner_ate",
        _study_replacement("dr_learner", folds=kwargs.get("folds"), weights=kwargs.get("weights")),
    )
    return _direct_ate(data, edges, treatment_name, outcome_name, estimator="dr_learner", **kwargs)


def causal_forest_ate(
    data: Mapping[str, Any], edges: Any, treatment_name: str, outcome_name: str, **kwargs: Any
) -> ExternalAteEstimate:
    """Fit native forest CATE trees and external nuisances for the marginal ATE.

    Deprecated: :func:`antecedent.analyze` with ``estimator="causal_forest"`` returns the same
    numbers.
    """
    _deprecation.compiled_wrapper_deprecated(
        "antecedent.external_learners.causal_forest_ate",
        _study_replacement(
            "causal_forest", folds=kwargs.get("folds"), weights=kwargs.get("weights")
        ),
    )
    return _direct_ate(
        data, edges, treatment_name, outcome_name, estimator="causal_forest", **kwargs
    )


def cross_fit_aipw(
    outcome: ExternalLearner,
    treatment: ExternalLearner,
    x: Any,
    y: Any,
    t: Any,
    fold_ids: Any,
    *,
    weights: Any | None = None,
    fold_policy: FoldPolicy | str = FoldPolicy.CALLER_OWNED,
    execution: Execution | None = None,
) -> CrossFittedAipwNuisances:
    """Run native AIPW nuisance cross-fitting on an explicit fold assignment.

    This produces predictions, not a causal estimate. Every provider receives only
    the rows belonging to its fit or prediction call. The caller must choose a fold
    plan suitable for the data; no temporal validation is inferred here.

    Deprecated: :func:`analyze_ate` with ``fold_ids`` runs this cross-fit inside the compiled
    study and returns the same ``control``, ``treated``, ``propensity`` and ``fold_ids``.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.external_learners.cross_fit_aipw",
        "antecedent.external_learners.analyze_ate(data, edges, treatment_name, outcome_name, "
        "learners=Learners(outcome, treatment), estimator='dml', score='aipw', fold_ids=fold_ids) "
        "on a declared graph; its result's control, treated, propensity and fold_ids are these "
        "out-of-fold nuisance predictions, or "
        + _ANALYZE.format(estimator="aipw")
        + " for a causal estimate with study-assigned folds",
    )
    from . import _native

    _check_iid_learners(outcome, treatment)
    policy = _fold_policy(fold_policy, iid=FoldPolicy.CALLER_OWNED)
    outcome, treatment = _snapshot_learner(outcome), _snapshot_learner(treatment)
    matrix = _matrix(x)
    target = _vector(y, matrix.shape[0], "target")
    arms = _vector(t, matrix.shape[0], "treatment")
    folds = np.asarray(fold_ids)
    if (
        folds.shape != (matrix.shape[0],)
        or folds.dtype.kind not in "iu"
        or np.any(folds < 0)
        or np.any(folds > 65535)
    ):
        raise CausalValueError("fold ids must be nonnegative 16-bit integers aligned with rows")
    selected_weights = None if weights is None else _vector(weights, matrix.shape[0], "weights")
    m0, m1, e, provenance, receipts = _native.external_aipw_crossfit(
        outcome,
        treatment,
        matrix,
        target,
        arms,
        folds.astype(np.uint16, copy=False),
        weights=selected_weights,
        **native_controls(
            execution,
            seed="seed",
            cancel="cancel",
            memory="memory_limit_bytes",
        ),
    )
    return CrossFittedAipwNuisances(
        tuple(m0),
        tuple(m1),
        tuple(e),
        tuple(int(v) for v in folds),
        tuple(tuple(item) for item in provenance),
        tuple(receipts),
        policy,
    )


def _matrix(value: Any, *, copy: bool = True) -> NDArray[np.float64]:
    matrix = np.array(value, dtype=np.float64, copy=copy)
    if (
        matrix.ndim != 2
        or not matrix.shape[0]
        or not matrix.shape[1]
        or not np.isfinite(matrix).all()
    ):
        raise CausalValueError("nuisance design must be a nonempty finite matrix")
    matrix.flags.writeable = False
    return matrix


def _vector(value: Any, length: int, name: str, *, copy: bool = True) -> NDArray[np.float64]:
    vector = np.array(value, dtype=np.float64, copy=copy)
    if vector.shape != (length,) or not np.isfinite(vector).all():
        raise CausalValueError(f"nuisance {name} must have one finite value per row")
    vector.flags.writeable = False
    return vector


@dataclass(frozen=True, slots=True)
class OriginScopedLearner(ExternalLearner):
    """A registered series model fitted forward from each origin.

    History ends at the origin and predictions are only after it. The provider's
    fold policy is ``origin_scoped``. Shuffled folds are refused. This is not
    :class:`ForecastNuisanceAdapter`: that adapter stays the IID opt-in.
    """

    def fit_at_origins(
        self,
        x: Any,
        y: Any,
        times: Sequence[int],
        origins: Sequence[int],
    ) -> tuple[Any, ...]:
        """Fit one receipt per origin. Predictions are the rows strictly after it."""
        from .forecasting import fit_at_origins

        return fit_at_origins(self, x, y, times, origins)


@dataclass(frozen=True, slots=True)
class OriginScopedLearners:
    """Outcome and treatment series models for one temporal average-effect route."""

    outcome: OriginScopedLearner
    treatment: OriginScopedLearner
    #: Overlap clip of the temporal AIPW propensity; ``None`` is the library default.
    propensity_clip: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, OriginScopedLearner) or not isinstance(
            self.treatment, OriginScopedLearner
        ):
            raise CausalValueError("outcome and treatment must be OriginScopedLearner instances")
        for learner in (self.outcome, self.treatment):
            policy = learner.registry._entry(learner.name)[0].spec.fold_policy
            if policy is not FoldPolicy.ORIGIN_SCOPED:
                raise CausalValueError(
                    "shuffled folds are refused for an origin-scoped fit; the series model "
                    "must declare an origin_scoped fold policy"
                )


@dataclass(frozen=True, slots=True)
class OriginNuisance:
    """The nuisance fits of one origin, each with its own receipt."""

    origin: int
    fits: tuple[Any, ...]


def _selected_estimator(
    estimator: Any,
) -> tuple[
    Literal["dml", "aipw", "dr_learner", "causal_forest"], Literal["aipw", "partially_linear"]
]:
    from .estimators import learner_estimator

    if estimator is None:
        estimator = "dml"
    if not isinstance(estimator, str):
        raise CausalValueError(
            "the learner study's only knob is estimator: aipw, dml, dr_learner or causal_forest"
        )
    try:
        selected = learner_estimator(estimator)
    except ValueError as error:
        raise CausalValueError(str(error)) from error
    return cast(
        tuple[
            Literal["dml", "aipw", "dr_learner", "causal_forest"],
            Literal["aipw", "partially_linear"],
        ],
        selected,
    )


def _edge_list(graph: Any) -> list[tuple[str, str]]:
    if graph is None:
        raise CausalValueError("a learner study needs a graph")
    if isinstance(graph, Sequence) and not isinstance(graph, (str, bytes)):
        edges = list(graph)
    else:
        listed = getattr(graph, "edges", None)
        if not callable(listed):
            raise CausalTypeError("graph must be an edge list or a graph")
        edges = list(listed())
    if any(not isinstance(edge, tuple) or len(edge) != 2 for edge in edges):
        raise CausalValueError("a learner study takes a static graph of (cause, effect) edges")
    return [(str(cause), str(effect)) for cause, effect in edges]


def _decline_learner_options(declarations: Mapping[str, Any], *, temporal: bool) -> None:
    from .inference import Frequentist
    from .prepared import _AUTO_DATA_DIAGNOSTICS

    blocked: list[str] = []
    if declarations.get("discovery") is not None:
        blocked.append("discovery")
    if declarations.get("accept_discovered"):
        blocked.append("accept_discovered")
    inference = declarations.get("inference")
    if inference is not None and not (
        isinstance(inference, Frequentist)
        and inference.kind == "frequentist"
        and inference.bootstrap in (None, 0)
        and inference.profile is None
    ):
        blocked.append("inference")
    for name in (
        "identifier",
        "estimator_config",
        "class_prior",
        "max_completions",
        "participant",
        "missing",
        "population_registry",
        "validators",
        "regimes",
        "provider",
        "unit_key",
        "evidence_candidates",
        "outcome_units",
        "dose_units",
        "curve_refutation_replicates",
        "stability_replicates",
        "rerandomization_replicates",
    ):
        if declarations.get(name) is not None:
            blocked.append(name)
    if declarations.get("refute") not in (None, False, "none"):
        blocked.append("refute")
    if declarations.get("retain_joint_horizons"):
        blocked.append("retain_joint_horizons")
    if declarations.get("on_refusal") not in (None, "refuse"):
        blocked.append("on_refusal")
    if declarations.get("quantity_population") not in (None, "target"):
        blocked.append("quantity_population")
    if declarations.get("quantity_transform") not in (None, "identity"):
        blocked.append("quantity_transform")
    if declarations.get("data_diagnostics") not in (None, _AUTO_DATA_DIAGNOSTICS):
        blocked.append("data_diagnostics")
    sampling = declarations.get("sampling_design")
    if temporal:
        if sampling not in (None, "dependent_time_series"):
            blocked.append("sampling_design")
    elif sampling is not None:
        blocked.append("sampling_design")
    if blocked:
        raise CausalUnsupportedError(
            "a learner study fits the declared nuisances once; "
            + ", ".join(blocked)
            + " does not apply",
            reason_code="option_not_applicable",
        )


def _require_binary_effect(query: Any) -> None:
    from .query import AverageEffect

    if not isinstance(query, AverageEffect):
        raise CausalUnsupportedError(
            "declared learners apply to a binary average effect",
            reason_code="option_not_applicable",
        )
    if query.control_level != 0 or query.active_level != 1:
        raise CausalUnsupportedError(
            "declared learners apply to the binary contrast of 0 and 1",
            reason_code="option_not_applicable",
        )
    if query.target_population is not None or query.outcome_functional is not None:
        raise CausalUnsupportedError(
            "declared learners apply to the mean effect on the observed rows",
            reason_code="option_not_applicable",
        )


def _analysis_result(
    *,
    point: float,
    se: float,
    estimator: str,
    method: str,
    adjustment: Sequence[str],
    identification: tuple[str, str, int, int],
    provenance: Mapping[str, Any],
    query: Any,
    cate: tuple[float, ...] | None = None,
    cate_se: tuple[float, ...] | None = None,
) -> Any:
    from .results._views import (
        AnalysisResult,
        EstimateView,
        IdentificationView,
        PerformanceView,
        ValidationView,
    )

    status, identification_method, assumption_count, derivation_step_count = identification
    return AnalysisResult(
        identification=IdentificationView(
            status=status,
            method=identification_method,
            adjustment_set=tuple(adjustment),
            assumption_count=assumption_count,
            derivation_step_count=derivation_step_count,
        ),
        estimate=EstimateView(
            ate=float(point),
            se_analytic=float(se),
            se_bootstrap=None,
            estimator_id=estimator,
            method=method,
            cate=cate,
            cate_se=cate_se,
        ),
        posterior=None,
        validation=ValidationView(passed=None, ran=False, count=0),
        performance=PerformanceView(),
        diagnostics=(),
        provenance=dict(provenance),
        query=query,
    )


def _static_result(spec: Mapping[str, Any]) -> Any:
    learners = spec["learners"]
    query = spec["query"]
    _require_binary_effect(query)
    edges = _edge_list(spec["graph"])
    method, score = _selected_estimator(spec["estimator"])
    effect = _fit_static_ate(
        spec["data"],
        edges,
        query.treatment,
        query.outcome,
        outcome=learners.outcome,
        treatment=learners.treatment,
        folds=None,
        weights=None,
        fold_policy=FoldPolicy.HOST_OWNED,
        estimator=method,
        score=score,
        execution=spec["execution"],
    )
    return _analysis_result(
        point=effect.estimate,
        se=effect.standard_error,
        estimator=effect.estimator,
        method=effect.score,
        adjustment=effect.adjustment_set,
        identification=cast(tuple[str, str, int, int], effect.identification),
        provenance={
            "fold_receipts": effect.receipts,
            "fold_ids": effect.fold_ids,
            "assumptions": effect.assumptions,
            "learner_provenance": effect.provenance,
            "propensity": effect.propensity,
            "estimator": effect.estimator,
            "score": effect.score,
        },
        query=query,
        cate=effect.cate,
        cate_se=effect.cate_standard_errors,
    )


def _series_frame(
    data: Mapping[str, Any], query: Any
) -> tuple[list[NDArray[np.float64]], list[int], NDArray[np.float64], tuple[str, ...]]:
    from . import _native

    names, columns, n = _columns(data)
    times, covariates = _native.forward_series_frame(names, columns, query.treatment, query.outcome)
    kept = tuple(names[index] for index in covariates)
    if kept:
        matrix = np.column_stack([columns[index] for index in covariates])
    else:
        matrix = np.ones((n, 1), dtype=np.float64)
    return columns, times, matrix, kept


def _temporal_result(spec: Mapping[str, Any]) -> Any:
    from .forecasting import fit_origin

    learners = spec["learners"]
    query = spec["query"]
    _require_binary_effect(query)
    _edge_list(spec["graph"])
    method, score = _selected_estimator(spec["estimator"])
    if method not in ("aipw", "dml"):
        raise CausalUnsupportedError(
            "an origin-scoped series model supplies a temporal AIPW or DML route",
            reason_code="option_not_applicable",
        )
    from . import _native

    columns, times, matrix, _covariates = _series_frame(spec["data"], query)
    names = list(spec["data"])
    treatment = columns[names.index(query.treatment)]
    outcome = columns[names.index(query.outcome)]
    windows = _native.forward_origin_windows(times)
    groups: list[OriginNuisance] = []
    scored: list[int] = []
    keys = (
        ("control_mean", "treated_mean", "propensity")
        if method == "aipw"
        else ("outcome_hat", "treatment_hat")
    )
    arrays: dict[str, list[float]] = {key: [] for key in keys}
    for origin, history, predict in windows:
        if method == "aipw":
            arms = _native.forward_arm_histories([float(v) for v in treatment], history)
            if arms is None:
                continue
            hist0, hist1 = arms
            fits = tuple(
                fit_origin(
                    learner,
                    matrix,
                    target,
                    origin=origin,
                    times=times,
                    history=rows,
                    predict=predict,
                )
                for learner, target, rows in (
                    (learners.outcome, outcome, hist0),
                    (learners.outcome, outcome, hist1),
                    (learners.treatment, treatment, history),
                )
            )
            m0, m1, propensity = fits
            arrays["control_mean"].extend(m0.predictions)
            arrays["treated_mean"].extend(m1.predictions)
            arrays["propensity"].extend(propensity.predictions)
        else:
            fits = tuple(
                fit_origin(
                    learner,
                    matrix,
                    target,
                    origin=origin,
                    times=times,
                    history=history,
                    predict=predict,
                )
                for learner, target in (
                    (learners.outcome, outcome),
                    (learners.treatment, treatment),
                )
            )
            arrays["outcome_hat"].extend(fits[0].predictions)
            arrays["treatment_hat"].extend(fits[1].predictions)
        scored.extend(predict)
        groups.append(OriginNuisance(origin, fits))
    execution = spec["execution"]
    point, se, adjustment_set, identification = _native.forward_external_effect(
        names,
        columns,
        _edge_list(spec["graph"]),
        query.treatment,
        query.outcome,
        method,
        np.asarray([treatment[row] for row in scored], dtype=np.float64),
        np.asarray([outcome[row] for row in scored], dtype=np.float64),
        **cast(
            "dict[str, Any]",
            {key: np.asarray(values, dtype=np.float64) for key, values in arrays.items()},
        ),
        propensity_clip=learners.propensity_clip,
        **native_controls(
            execution,
            seed="seed",
            cancel="cancel",
            memory="memory_limit_bytes",
        ),
    )
    assumptions = (
        "origin_scoped_fit",
        "forward_only",
        f"estimator:{method}",
        f"score:{score}",
    )
    return _analysis_result(
        point=point,
        se=se,
        estimator=method,
        method=score,
        adjustment=adjustment_set,
        identification=identification,
        provenance={
            "fold_receipts": tuple(groups),
            "assumptions": assumptions,
            "estimator": method,
            "score": score,
            "forward_only": True,
        },
        query=query,
    )


class _DeclaredLearnerEngine:
    """Study engine that fits the declared learners when the study is estimated."""

    _kind = "declared_learners"
    _native = None
    _transport = None
    _last_result = None
    participants = None
    validator_names = ()

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self._spec = dict(spec)

    def estimate(self) -> Any:
        learners = self._spec["learners"]
        if isinstance(learners, OriginScopedLearners):
            return _temporal_result(self._spec)
        if isinstance(learners, Learners):
            return _static_result(self._spec)
        raise CausalValueError("learners must be a Learners or OriginScopedLearners declaration")

    def _bind(self, data: Any, execution: Execution) -> _DeclaredLearnerEngine:
        spec = dict(self._spec)
        spec["data"] = data
        spec["execution"] = execution
        return _DeclaredLearnerEngine(spec)

    def _branch(self, execution: Execution) -> _DeclaredLearnerEngine:
        spec = dict(self._spec)
        spec["execution"] = execution
        return _DeclaredLearnerEngine(spec)

    def plan_view(self) -> Any:
        raise CausalUnsupportedError(
            "a learner study compiles when it is estimated",
            reason_code="plan_view_unavailable",
        )

    def preflight(self) -> Any:
        return self.inspect()

    def inspect(self) -> Any:
        from .results._report import InspectionReport, SlotModel

        slot = SlotModel(
            available=False,
            reason="declared_learners",
            summary="the declared learners are fitted when the study is estimated",
        )
        return InspectionReport(
            identification=slot,
            support=slot,
            uncertainty=slot,
            assumptions=slot,
            stage="prepared",
            operations=("inspect", "estimate", "rebind", "reconfigure"),
        )


def prepare_learner_study(
    data: Any,
    *,
    execution: Execution,
    declarations: Mapping[str, Any],
) -> Any:
    """Prepare a study whose nuisance fits are the declared learners.

    Nothing is fitted. :func:`antecedent.estimate` runs the static average-effect
    route, or the origin-scoped temporal route when ``learners`` is an
    :class:`OriginScopedLearners`.
    """
    from .prepared import PreparedAnalysis

    learners = declarations["learners"]
    temporal = isinstance(learners, OriginScopedLearners)
    if not temporal and not isinstance(learners, Learners):
        raise CausalValueError("learners must be a Learners or OriginScopedLearners declaration")
    _decline_learner_options(declarations, temporal=temporal)
    _require_binary_effect(declarations["query"])
    _edge_list(declarations["graph"])
    _selected_estimator(declarations["estimator"])
    if not isinstance(data, Mapping):
        raise CausalValueError("learner data must map column names to numeric columns")
    _columns(data)
    engine = _DeclaredLearnerEngine(
        {
            "data": data,
            "execution": execution,
            "learners": learners,
            "query": declarations["query"],
            "graph": declarations["graph"],
            "estimator": declarations["estimator"],
        }
    )
    return PreparedAnalysis(
        _engine=engine,
        execution=execution,
        _declarations=declarations,
        _data=data,
    )
