"""Validation: discovery stability, target-native refutation and sensitivity ranges.

* Discovery stability validators: thin wrappers over ``antecedent-validate`` stability checks
  (PCMCI block bootstrap, false-positive surrogates, parameter grids, orientation, null
  calibration, environment holdout, regime stability).
* Sensitivity ranges beyond the marginal sensitivity model, each an
  :class:`AssumptionRange` tied to its target (what is assumed, the range tested, the
  break-even value): :func:`evalue`, :func:`omitted_variable_bias`,
  :func:`omitted_variable_bias_from_data`, :func:`rosenbaum_bounds`,
  :func:`matched_sets_sensitivity`, :func:`amplify` and :func:`mediation_sensitivity`. Supplied
  evidence compiles through its own programs: :func:`matched_design_sensitivity` (matched pairs
  and sets), :func:`supplied_evalue`, :func:`supplied_evalue_vector` and
  :func:`supplied_evalue_posterior` (estimates computed outside the library) and
  :func:`supplied_omitted_variable_bias`, :func:`supplied_omitted_variable_bias_vector` and
  :func:`supplied_omitted_variable_bias_posterior` (regression summaries computed outside it),
  :func:`supplied_mediation_sensitivity_posterior`, :func:`supplied_mediation_sensitivity_vector`
  and :func:`supplied_mediation_sensitivity_paths` (mediation summaries computed outside it),
  and :func:`supplied_msm_parameter_sensitivity` (the outcome, exposure columns and subject
  weights of a marginal structural model computed outside it).
* Target-native refutation: :func:`target_refutation_plan` (the refuter catalogue of a target
  family and quadrant), :func:`derivative_consistency`, :func:`local_linearity`,
  :func:`prior_sensitivity_target` and :func:`posterior_predictive_target`; draws computed
  outside the library compile through :func:`supplied_prior_sensitivity_target` and
  :func:`supplied_posterior_predictive_target`. A prepared study refutes its own target with
  ``PreparedAnalysis.refute_target``.

Every number is computed in Rust; calibration of these diagnostics is not_measured.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, Literal, ParamSpec, TypeVar

import numpy as np
from numpy.typing import NDArray

from . import _deprecation, _native
from ._callback_signature import check_signature
from ._data import as_columns, as_multi_env_columns
from ._defaults import METHOD
from ._ovb_profile import (
    OvbBenchmark,
    OvbContour,
    OvbPoint,
    OvbProfile,
    _decode_ovb_profile,
    omitted_variable_bias_contour,
    omitted_variable_bias_profile,
)
from ._scientific import ScientificResult
from ._validate import name as _name
from .errors import CausalTypeError, CausalValueError, StructuredRefusal
from .execution import Execution, native_controls, resolve_execution
from .outcomes import Answer, Outcome, outcome_operation, require_success

if TYPE_CHECKING:
    from .measurement import Measurement
    from .prepared import PreparedAnalysis
    from .results._execution import ResultAPI

from ._native import (
    sensitivity_amplify as _sensitivity_amplify,
)
from ._native import (
    sensitivity_evalue as _sensitivity_evalue,
)
from ._native import (
    sensitivity_evalue_posterior as _sensitivity_evalue_posterior,
)
from ._native import (
    sensitivity_evalue_vector as _sensitivity_evalue_vector,
)
from ._native import (
    sensitivity_matched_pair_vector_compiled as _sensitivity_matched_pair_vector_compiled,
)
from ._native import (
    sensitivity_matched_pairs_compiled as _sensitivity_matched_pairs_compiled,
)
from ._native import (
    sensitivity_matched_sets as _sensitivity_matched_sets,
)
from ._native import (
    sensitivity_matched_sets_compiled as _sensitivity_matched_sets_compiled,
)
from ._native import (
    sensitivity_mediation as _sensitivity_mediation,
)
from ._native import (
    sensitivity_mediation_paths as _sensitivity_mediation_paths,
)
from ._native import (
    sensitivity_mediation_posterior as _sensitivity_mediation_posterior,
)
from ._native import (
    sensitivity_mediation_vector as _sensitivity_mediation_vector,
)
from ._native import (
    sensitivity_msm_parameters as _sensitivity_msm_parameters,
)
from ._native import (
    sensitivity_msm_parameters_refit as _sensitivity_msm_parameters_refit,
)
from ._native import (
    sensitivity_omitted_variable_bias as _sensitivity_omitted_variable_bias,
)
from ._native import (
    sensitivity_omitted_variable_bias_fit as _sensitivity_omitted_variable_bias_fit,
)
from ._native import (
    sensitivity_ovb_posterior as _sensitivity_ovb_posterior,
)
from ._native import (
    sensitivity_ovb_vector as _sensitivity_ovb_vector,
)
from ._native import (
    sensitivity_rosenbaum as _sensitivity_rosenbaum,
)
from ._native import (
    sensitivity_rosenbaum_vector as _sensitivity_rosenbaum_vector,
)
from ._native import (
    sensitivity_supplied_evalue_compiled as _sensitivity_supplied_evalue_compiled,
)
from ._native import (
    sensitivity_supplied_evalue_posterior_compiled as _sensitivity_supplied_evalue_posterior_compiled,
)
from ._native import (
    sensitivity_supplied_evalue_vector_compiled as _sensitivity_supplied_evalue_vector_compiled,
)
from ._native import (
    sensitivity_supplied_mediation_paths_compiled as _sensitivity_supplied_mediation_paths_compiled,
)
from ._native import (
    sensitivity_supplied_mediation_posterior_compiled as _sensitivity_supplied_mediation_posterior_compiled,
)
from ._native import (
    sensitivity_supplied_mediation_vector_compiled as _sensitivity_supplied_mediation_vector_compiled,
)
from ._native import (
    sensitivity_supplied_msm_parameters_compiled as _sensitivity_supplied_msm_parameters_compiled,
)
from ._native import (
    sensitivity_supplied_omitted_variable_bias_compiled as _sensitivity_supplied_ovb_compiled,
)
from ._native import (
    sensitivity_supplied_omitted_variable_bias_posterior_compiled as _sensitivity_supplied_ovb_posterior_compiled,
)
from ._native import (
    sensitivity_supplied_omitted_variable_bias_vector_compiled as _sensitivity_supplied_ovb_vector_compiled,
)
from ._native import (
    target_derivative_consistency as _target_derivative_consistency,
)
from ._native import (
    target_local_linearity as _target_local_linearity,
)
from ._native import (
    target_posterior_predictive as _target_posterior_predictive,
)
from ._native import (
    target_prior_sensitivity as _target_prior_sensitivity,
)
from ._native import (
    target_refutation_plan as _target_refutation_plan,
)
from ._native import (
    target_supplied_posterior_predictive_compiled as _target_supplied_posterior_predictive_compiled,
)
from ._native import (
    target_supplied_prior_sensitivity_compiled as _target_supplied_prior_sensitivity_compiled,
)
from ._native import (
    validate_environment_holdout as _validate_environment_holdout,
)
from ._native import (
    validate_pcmci_alpha_sensitivity as _validate_pcmci_alpha_sensitivity,
)
from ._native import (
    validate_pcmci_block_bootstrap as _validate_pcmci_block_bootstrap,
)
from ._native import (
    validate_pcmci_ci_sensitivity as _validate_pcmci_ci_sensitivity,
)
from ._native import (
    validate_pcmci_false_positive as _validate_pcmci_false_positive,
)
from ._native import (
    validate_pcmci_lag_sensitivity as _validate_pcmci_lag_sensitivity,
)
from ._native import (
    validate_pcmci_plus_orientation as _validate_pcmci_plus_orientation,
)
from ._native import (
    validate_regime_stability as _validate_regime_stability,
)
from ._native import (
    validate_synthetic_null_calibration as _validate_synthetic_null_calibration,
)


@dataclass(frozen=True, slots=True)
class _DeclaredValidator:
    name: str
    _function: Callable[..., dict[str, Any]] = field(repr=False)

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self._function(**kwargs)


def validator(*, name: str) -> Callable[[Callable[..., dict[str, Any]]], _DeclaredValidator]:
    """Name a caller-defined effect validator.

    Pass the decorated callback in the `validators` sequence of :func:`antecedent.prepare`
    or :func:`antecedent.analyze`. It receives `ate`, `se_analytic`, `method` and
    `adjustment_set` as keywords and returns a dict with a boolean `passed`. Optional
    fields include a numeric `comparison` and a textual `failure_condition`. The name
    identifies caller-defined validation evidence.
    """
    label = _name(name, "validator name")

    def decorate(fn: Callable[..., dict[str, Any]]) -> _DeclaredValidator:
        check_signature(
            fn, "validator callback", ate=None, se_analytic=None, method=None, adjustment_set=None
        )
        return _DeclaredValidator(label, fn)

    return decorate


def _validator_declarations(
    validators: Sequence[Any] | Mapping[str, Any] | None,
) -> list[Any] | Mapping[str, Any] | None:
    if validators is None or isinstance(validators, Mapping):
        return validators
    items = list(validators)
    if not any(isinstance(item, _DeclaredValidator) for item in items):
        return items
    named: dict[str, Any] = {}
    for item in items:
        if isinstance(item, _DeclaredValidator):
            label = item.name
        else:
            owner = item if hasattr(item, "__qualname__") else type(item)
            module = getattr(owner, "__module__", None)
            qualname = owner.__qualname__
            label = f"{module}.{qualname}" if isinstance(module, str) else qualname
        if label in named:
            raise CausalValueError(f"validator name {label!r} is not unique")
        named[label] = item
    return named


def _run(
    fn: Callable[..., dict[str, Any]], execution: Execution | None, *args: Any, **kwargs: Any
) -> dict[str, Any]:
    """Run one native validator under the execution's policy and physical controls."""
    execution = Execution() if execution is None else execution
    return execution._call(
        fn, *args, **kwargs, **native_controls(execution, seed="seed", threads="threads")
    )


def _with_columns(
    fn: Callable[..., dict[str, Any]],
    data: Mapping[str, Any] | Any,
    *args: Any,
    execution: Execution | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    names, columns = as_columns(data)
    return _run(fn, execution, names, columns, *args, **kwargs)


def _with_multi_env(
    fn: Callable[..., dict[str, Any]],
    data: Sequence[Mapping[str, Any] | Any],
    *,
    execution: Execution | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    names, env_columns = as_multi_env_columns(data)
    return _run(fn, execution, names, env_columns, **kwargs)


def validate_pcmci_block_bootstrap(
    data: Mapping[str, Any] | Any,
    *,
    max_lag: int = 1,
    alpha: float = 0.05,
    fdr: bool = False,
    ci: str = "parcorr",
    replicates: int = 20,
    block_size: int = 20,
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_pcmci_block_bootstrap",
        'antecedent.discovery_validation.validate_discovery(data, "block_bootstrap", ...)',
    )
    return _with_columns(
        _validate_pcmci_block_bootstrap,
        data,
        max_lag=max_lag,
        alpha=alpha,
        fdr=fdr,
        ci=ci,
        replicates=replicates,
        block_size=block_size,
        execution=execution,
    )


def validate_pcmci_false_positive(
    data: Mapping[str, Any] | Any,
    *,
    max_lag: int = 1,
    alpha: float = 0.05,
    fdr: bool = False,
    ci: str = "parcorr",
    transform: str = "permute",
    replicates: int = 20,
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_pcmci_false_positive",
        'antecedent.discovery_validation.validate_discovery(data, "false_positive", ...)',
    )
    return _with_columns(
        _validate_pcmci_false_positive,
        data,
        max_lag=max_lag,
        alpha=alpha,
        fdr=fdr,
        ci=ci,
        transform=transform,
        replicates=replicates,
        execution=execution,
    )


def validate_pcmci_alpha_sensitivity(
    data: Mapping[str, Any] | Any,
    alphas: Sequence[float],
    *,
    max_lag: int = 1,
    fdr: bool = False,
    ci: str = "parcorr",
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_pcmci_alpha_sensitivity",
        'antecedent.discovery_validation.validate_discovery(data, "alpha", ...)',
    )
    return _with_columns(
        _validate_pcmci_alpha_sensitivity,
        data,
        list(alphas),
        max_lag=max_lag,
        fdr=fdr,
        ci=ci,
        execution=execution,
    )


def validate_pcmci_lag_sensitivity(
    data: Mapping[str, Any] | Any,
    max_lags: Sequence[int],
    *,
    alpha: float = 0.05,
    fdr: bool = False,
    ci: str = "parcorr",
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_pcmci_lag_sensitivity",
        'antecedent.discovery_validation.validate_discovery(data, "lag_window", ...)',
    )
    return _with_columns(
        _validate_pcmci_lag_sensitivity,
        data,
        [int(m) for m in max_lags],
        alpha=alpha,
        fdr=fdr,
        ci=ci,
        execution=execution,
    )


def validate_pcmci_ci_sensitivity(
    data: Mapping[str, Any] | Any,
    ci_names: Sequence[str],
    *,
    max_lag: int = 1,
    alpha: float = 0.05,
    fdr: bool = False,
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_pcmci_ci_sensitivity",
        'antecedent.discovery_validation.validate_discovery(data, "ci_test", ...)',
    )
    return _with_columns(
        _validate_pcmci_ci_sensitivity,
        data,
        list(ci_names),
        max_lag=max_lag,
        alpha=alpha,
        fdr=fdr,
        execution=execution,
    )


def validate_pcmci_plus_orientation(
    data: Mapping[str, Any] | Any,
    *,
    max_lag: int = 1,
    alpha: float = 0.05,
    fdr: bool = False,
    ci: str = "parcorr",
    replicates: int = 20,
    block_size: int = 20,
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_pcmci_plus_orientation",
        'antecedent.discovery_validation.validate_discovery(data, "orientation", ...)',
    )
    return _with_columns(
        _validate_pcmci_plus_orientation,
        data,
        max_lag=max_lag,
        alpha=alpha,
        fdr=fdr,
        ci=ci,
        replicates=replicates,
        block_size=block_size,
        execution=execution,
    )


def validate_synthetic_null_calibration(
    *,
    max_lag: int = 1,
    alpha: float = 0.05,
    fdr: bool = False,
    ci: str = "parcorr",
    n_sim: int = 20,
    n_obs: int = 100,
    n_vars: int = 3,
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_synthetic_null_calibration",
        'antecedent.discovery_validation.validate_discovery(series, "synthetic_null", ...)',
    )
    return _run(
        _validate_synthetic_null_calibration,
        execution,
        max_lag=max_lag,
        alpha=alpha,
        fdr=fdr,
        ci=ci,
        n_sim=n_sim,
        n_obs=n_obs,
        n_vars=n_vars,
    )


def validate_environment_holdout(
    data: Sequence[Mapping[str, Any] | Any],
    *,
    max_lag: int = 1,
    alpha: float = 0.05,
    fdr: bool = False,
    ci: str = "parcorr",
    n_discovery: int = 1,
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_environment_holdout",
        'antecedent.discovery_validation.validate_discovery(data, "environment_holdout", ...)',
    )
    return _with_multi_env(
        _validate_environment_holdout,
        data,
        max_lag=max_lag,
        alpha=alpha,
        fdr=fdr,
        ci=ci,
        n_discovery=n_discovery,
        execution=execution,
    )


def validate_regime_stability(
    data: Mapping[str, Any] | Any,
    regimes: Sequence[int],
    *,
    max_lag: int = 1,
    alpha: float = 0.05,
    fdr: bool = False,
    ci: str = "parcorr",
    replicates: int = 10,
    block_size: int = 20,
    execution: Execution | None = None,
) -> dict[str, Any]:
    _deprecation.direct_path_deprecated(
        "antecedent.validation.validate_regime_stability",
        'antecedent.discovery_validation.validate_discovery(data, "regime_stability", ...)',
    )
    return _with_columns(
        _validate_regime_stability,
        data,
        [int(r) for r in regimes],
        max_lag=max_lag,
        alpha=alpha,
        fdr=fdr,
        ci=ci,
        replicates=replicates,
        block_size=block_size,
        execution=execution,
    )


# --- Target-native refutation and sensitivity ranges -----------------------------------


@dataclass(frozen=True)
class RefutationTarget:
    """The quantity a refutation or a sensitivity range speaks to.

    Two targets are the same exactly when their ``identity`` is equal; it binds the family,
    the quadrant, the coordinate labels and the defining ``source`` (the identity of the
    compiled program, for a prepared study's target).
    """

    family: str
    quadrant: str
    labels: tuple[str, ...]
    identity: str
    source: str

    @classmethod
    def _from_wire(cls, wire: Mapping[str, Any]) -> RefutationTarget:
        return cls(
            family=str(wire["family"]),
            quadrant=str(wire["quadrant"]),
            labels=tuple(str(label) for label in wire["labels"]),
            identity=str(wire["identity"]),
            source=str(wire["source"]),
        )


@dataclass(frozen=True)
class RangePoint:
    """One probed value of a sensitivity parameter and the target (or its test) there."""

    parameter: float | None
    target: float | None
    test: float | None


@_deprecation.fields_deprecated(calibration="measurement")
@dataclass(frozen=True)
class AssumptionRange:
    """A sensitivity analysis as an assumption range tied to its target.

    ``assumption`` names the untestable assumption and ``statement`` says how the range
    relaxes it; ``tested`` lists the probed values of ``parameter`` (``null_parameter`` is the
    value at which the assumption holds); ``break_even`` is the value at which the conclusion
    is explained away and ``break_even_significance`` the value at which it loses
    significance, when reached. ``identity`` binds the target identity and every number.
    """

    target: RefutationTarget
    assumption: str
    statement: str
    parameter: str
    null_parameter: float
    tested: tuple[RangePoint, ...]
    break_even: float | None
    break_even_significance: float | None
    identity: str
    calibration: str
    #: The measurement of the unit the range was computed under, as the native result carries
    #: it; absent for a range of a deprecated direct function, which ran under no unit.
    _measurement: Any = field(default=None, repr=False, compare=False)

    @property
    def measurement(self) -> Measurement:
        """What the measurement records say about this range's published products.

        A :class:`~antecedent.measurement.Measurement` from the records of the unit the range
        was computed under, or one stating that it was computed under no unit (a range of a
        deprecated direct function).
        """
        from .measurement import measurement_of

        return measurement_of(self)

    @classmethod
    def _from_wire(cls, wire: Mapping[str, Any]) -> AssumptionRange:
        return cls(
            target=RefutationTarget._from_wire(wire["target"]),
            assumption=str(wire["assumption"]),
            statement=str(wire["statement"]),
            parameter=str(wire["parameter"]),
            null_parameter=float(wire["null_parameter"]),
            tested=tuple(
                RangePoint(parameter=p["parameter"], target=p["target"], test=p["test"])
                for p in wire["tested"]
            ),
            break_even=wire["break_even"],
            break_even_significance=wire["break_even_significance"],
            identity=str(wire["identity"]),
            calibration=str(wire["calibration"]),
            _measurement=wire.get("measurement"),
        )


@dataclass(frozen=True)
class SensitivityResult:
    """A sensitivity analysis: its summary numbers and its :class:`AssumptionRange`."""

    method: str
    summary: Mapping[str, Any]
    range: AssumptionRange | None
    #: The measurement of the unit the analysis ran under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)

    @property
    def measurement(self) -> Measurement:
        """What the measurement records say about this analysis' published products.

        The measurement of its range when it has one, else of the unit it ran under; one stating
        that it ran under no unit for a deprecated direct function.
        """
        from .measurement import measurement_of

        if self.range is not None and self.range._measurement is not None:
            return self.range.measurement
        return measurement_of(self)


def _sensitivity(method: str, raw: str) -> SensitivityResult:
    wire = json.loads(raw)
    range_wire = wire.pop("range", None)
    return SensitivityResult(
        method=method,
        summary=wire,
        range=None if range_wire is None else AssumptionRange._from_wire(range_wire),
        _measurement=wire.pop("measurement", None),
    )


@dataclass(frozen=True)
class TargetCheck:
    """One target-native refutation on the whole target vector."""

    refuter: str
    target: str
    original: tuple[float | None, ...]
    refuted: tuple[float | None, ...]
    statistic: str
    value: float | None
    df: int
    p_value: float | None
    passed: bool
    informative: bool
    replicates: int
    failure: str | None
    #: The identity of the compiled program that ran the check; absent for a deprecated direct
    #: function.
    _program: str | None = field(default=None, repr=False, compare=False)
    #: The measurement of the unit the check ran under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)

    @property
    def program(self) -> str | None:
        """Identity of the compiled program that ran the check, when it ran through one."""
        return self._program

    @property
    def measurement(self) -> Measurement:
        """What the measurement records say about this check's published products.

        A :class:`~antecedent.measurement.Measurement` from the records of the unit the check
        ran under, or one stating that it ran under no unit (a deprecated direct function).
        """
        from .measurement import measurement_of

        return measurement_of(self)

    @classmethod
    def _from_wire(cls, wire: Mapping[str, Any]) -> TargetCheck:
        return cls(
            refuter=str(wire["refuter"]),
            target=str(wire["target"]),
            original=tuple(wire["original"]),
            refuted=tuple(wire["refuted"]),
            statistic=str(wire["statistic"]),
            value=wire["value"],
            df=int(wire["df"]),
            p_value=wire["p_value"],
            passed=bool(wire["passed"]),
            informative=bool(wire["informative"]),
            replicates=int(wire["replicates"]),
            failure=wire["failure"],
        )


@dataclass(frozen=True)
class RefuterRefusal:
    """A target-native refuter a route could not run, with the next attempt."""

    refuter: str
    reason: str
    next_attempt: str

    @property
    def code(self) -> Literal["refutation_not_applicable"]:
        """Stable standing; ``reason`` retains the native scientific explanation."""
        return "refutation_not_applicable"


@dataclass(frozen=True, slots=True)
class TargetRefutationSpec:
    """Scientific perturbations and budgets of a target-native validation run.

    ``None`` controls are resolved by the native graph or original declaration.
    A class posterior requires an explicit ``within_class`` assumption for a
    common-cause perturbation; no division of class mass is inferred.
    """

    suite: Literal["cheap", "placebo", "full"] = "full"
    replicates: int = METHOD["refute_target"]["replicates"]
    alpha: float = 0.05
    subset_fraction: float = METHOD["refute_target"]["subset_fraction"]
    pre_trend_lead: int = 1
    negative_control_exposure: str | None = None
    negative_control_outcome: str | None = None
    mediator: str | None = None
    mediation_rho_bar: float = METHOD["refute_target"]["mediation_rho_bar"]
    common_cause_strength: float = 0.0
    prior_scale_factors: tuple[float, ...] = (0.25, 4.0)
    prior_shift_tolerance: float = 0.5
    derivative_step: float | None = None
    derivative_tolerance: float = 0.1
    linearity_tolerance: float = 0.25
    gathered_resamples: bool = False
    within_class: Literal["uniform_over_members"] | None = None

    def __post_init__(self) -> None:
        import math

        if self.suite not in ("cheap", "placebo", "full"):
            raise CausalValueError("suite must be cheap, placebo or full")
        for name in ("replicates", "pre_trend_lead"):
            value = getattr(self, name)
            if type(value) is not int:
                raise CausalTypeError(f"{name} must be an integer")
            if not 1 <= value <= 2**32 - 1:
                raise CausalValueError(f"{name} must lie in [1, 2**32 - 1]")
        for name in ("alpha", "subset_fraction"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise CausalTypeError(f"{name} must be a number")
            if not 0 < value < 1:
                raise CausalValueError(f"{name} must lie in (0, 1)")
        for name in (
            "mediation_rho_bar",
            "common_cause_strength",
            "prior_shift_tolerance",
            "derivative_tolerance",
            "linearity_tolerance",
            "derivative_step",
        ):
            value = getattr(self, name)
            if value is None and name == "derivative_step":
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise CausalTypeError(f"{name} must be a number")
            if not math.isfinite(value) or (name != "common_cause_strength" and value < 0):
                raise CausalValueError(f"{name} must be finite and nonnegative")
            if name == "derivative_step" and value == 0:
                raise CausalValueError("derivative_step must be positive")
        for name in ("negative_control_exposure", "negative_control_outcome", "mediator"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise CausalTypeError(f"{name} must be a nonempty column name or None")
        if type(self.gathered_resamples) is not bool:
            raise CausalTypeError("gathered_resamples must be a bool")
        if self.within_class not in (None, "uniform_over_members"):
            raise CausalValueError("within_class must be uniform_over_members or None")
        if isinstance(self.prior_scale_factors, (str, bytes)):
            raise CausalTypeError("prior_scale_factors must be a sequence of positive numbers")
        try:
            factors = tuple(self.prior_scale_factors)
        except TypeError as error:
            raise CausalTypeError("prior_scale_factors must be a sequence") from error
        if any(type(value) not in (int, float) for value in factors):
            raise CausalTypeError("prior_scale_factors must contain numbers")
        if any(not math.isfinite(value) or value <= 0 for value in factors):
            raise CausalValueError("prior_scale_factors must be finite and positive")
        object.__setattr__(self, "prior_scale_factors", factors)


@_deprecation.fields_deprecated(calibration="measurement")
@dataclass(frozen=True, repr=False)
class TargetRefutation(ScientificResult):
    """The target-native suite of one prepared result: plan, reports, refusals, certificate."""

    target: RefutationTarget
    suite: str
    plan: tuple[str, ...]
    reports: tuple[TargetCheck, ...]
    refused: tuple[RefuterRefusal, ...]
    certificate: str
    calibration: str
    reused_original_result: bool = False
    original_executions: int | None = None
    program: str | None = None
    declaration: TargetRefutationSpec | None = None
    #: The measurement of the unit the refutation ran under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)

    def _summary_fields(self) -> dict[str, Any]:
        return {
            "family": self.target.family,
            "suite": self.suite,
            "reports": len(self.reports),
            "refused": len(self.refused),
            "passed": self.passed,
            "calibration": self.calibration,
        }

    @property
    def answer(self) -> Answer:
        return Answer(
            "partial" if self.refused else "structured",
            detail="target_native_refutation",
            structured=self._summary_fields(),
        )

    @property
    def identities(self) -> Mapping[str, Any]:
        return {
            "program_id": self.program,
            "target_id": self.target.identity,
            "certificate": self.certificate,
        }

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "program": self.program,
            "target": self.target.identity,
            "reused_original_result": self.reused_original_result,
            "original_executions": self.original_executions,
            "calibration": self.calibration,
        }

    def inspect(self) -> Any:
        from .results._report import SlotModel

        return (
            super()
            .inspect()
            .model_copy(
                update={
                    "uncertainty": SlotModel(
                        available=False,
                        reason="diagnostic_not_measured",
                        summary="Target-native diagnostic; operating characteristics not_measured",
                    ),
                    "next_actions": tuple(
                        {"refuter": r.refuter, "action": r.next_attempt} for r in self.refused
                    ),
                    "assumptions": SlotModel(
                        available=True,
                        summary="Native target and declared perturbation assumptions",
                        payload={
                            "target_family": self.target.family,
                            "quadrant": self.target.quadrant,
                            "within_class": self.declaration.within_class
                            if self.declaration
                            else None,
                        },
                    ),
                    "program_id": self.program,
                    "target_id": self.target.identity,
                }
            )
        )

    @property
    def passed(self) -> bool | None:
        """Whether every informative report passed."""
        informative = tuple(report for report in self.reports if report.informative)
        return all(report.passed for report in informative) if informative else None

    @classmethod
    def _from_json(cls, raw: str) -> TargetRefutation:
        wire = json.loads(raw)
        return cls(
            target=RefutationTarget._from_wire(wire["target"]),
            suite=str(wire["suite"]),
            plan=tuple(str(k) for k in wire["plan"]),
            reports=tuple(TargetCheck._from_wire(r) for r in wire["reports"]),
            refused=tuple(
                RefuterRefusal(
                    refuter=str(r["refuter"]),
                    reason=str(r["reason"]),
                    next_attempt=str(r["next_attempt"]),
                )
                for r in wire["refused"]
            ),
            certificate=str(wire["certificate"]),
            calibration=str(wire["calibration"]),
            reused_original_result=bool(wire.get("reused_original_result", False)),
            original_executions=wire.get("original_executions"),
            program=wire.get("program"),
            _measurement=wire.get("measurement"),
        )


def _native_preparation(
    source: PreparedAnalysis[Any] | Outcome[Any] | ResultAPI,
    execution: Execution | None,
    name: str,
    operation: str,
) -> tuple[Any, Execution, bool]:
    """The native preparation, execution controls and completed flag of a follow-up operation
    on a canonical prepared study, on its retained outcome or on the result the outcome holds."""
    from .estimation import _PreparedEngine as Engine
    from .prepared import PreparedAnalysis
    from .results._execution import ResultAPI

    # A retained outcome or an unwrapped result knows its study and carries the native result.
    completed = isinstance(source, (Outcome, ResultAPI))
    if isinstance(source, Outcome):
        require_success(source)
        study = source.study
    elif isinstance(source, ResultAPI):
        study = source.study
    else:
        study = source
    if not isinstance(study, PreparedAnalysis):
        if completed:
            raise StructuredRefusal(
                {
                    "code": "route_not_supported",
                    "detail": "target_refutation.live_result_required",
                    "message": f"{operation} requires the retained native result, study and observations",
                }
            )
        raise CausalTypeError(
            f"{name} requires a canonical prepared study, a retained Outcome or its result"
        )
    if study._refused is not None:
        require_success(study._refused)
    controls = study.execution if execution is None else execution
    if not isinstance(controls, Execution):
        raise CausalTypeError("execution must be Execution or None")
    engine = study._engine
    if not isinstance(engine, Engine) or not isinstance(engine._native, _native.PreparedAnalysis):
        raise StructuredRefusal(
            {
                "code": "route_not_supported",
                "detail": "target_refutation.native_preparation_required",
                "message": "this scientific preparation has no target-native refit implementation",
            }
        )
    if completed:
        # Canonical estimation binds this exact immutable execution header to
        # both the published native-backed view and its retained study. A
        # program identity alone cannot distinguish another dataset or run.
        result = source.value if isinstance(source, Outcome) else source
        if getattr(result, "_execution", None) is not engine._native:
            raise StructuredRefusal(
                {
                    "code": "route_not_supported",
                    "detail": "target_refutation.producer_mismatch",
                    "message": "the supplied outcome is not the retained native result of this study",
                    "next_actions": ({"action": "use the outcome's original retained study"},),
                }
            )
    return engine._native, controls, completed


@outcome_operation
def refute_target(
    source: PreparedAnalysis[Any] | Outcome[Any] | ResultAPI,
    *,
    checks: TargetRefutationSpec | None = None,
    execution: Execution | None = None,
) -> TargetRefutation:
    """Explicitly refit a study's complete target under declared perturbations.

    ``source`` is a prepared study, its retained outcome or the result that outcome holds. A
    retained outcome or result reuses its exact original native result. A preparation
    executes its original target once before the suite. Neither operation changes
    the source. For different observations, first use :func:`antecedent.rebind`.
    """
    native, controls, completed = _native_preparation(
        source, execution, "refute_target", "refitting"
    )
    if checks is None:
        checks = TargetRefutationSpec()
    elif not isinstance(checks, TargetRefutationSpec):
        raise CausalTypeError("checks must be TargetRefutationSpec or None")
    report = TargetRefutation._from_json(
        controls._call(
            native.refute_target_bound,
            **asdict(checks),
            require_completed=completed,
            seed=controls.seed,
            threads=controls.threads,
            on_stage=controls.on_stage,
        )
    )
    if not report.reports:
        raise StructuredRefusal(
            {
                "code": "route_not_supported",
                "detail": "target_refutation.no_applicable_refuters",
                "message": "none of the declared target refuters can assess this target",
                "causes": tuple(
                    {"code": "refutation_not_applicable", "refuter": r.refuter, "message": r.reason}
                    for r in report.refused
                ),
                "next_actions": tuple(
                    {"refuter": r.refuter, "action": r.next_attempt} for r in report.refused
                ),
                "target": report.target.identity,
                "certificate": report.certificate,
            }
        )
    return replace(report, declaration=checks)


_SensitivityAnalysis = Literal[
    "evalue",
    "omitted_variable_bias",
    "mediation",
    "mediation_component",
    "mediation_path",
    "marginal_sensitivity",
    "evalue_posterior",
    "omitted_variable_bias_posterior",
    "mediation_posterior",
    "mediation_component_evalue_posterior",
    "mediation_component_ovb_posterior",
    "msm_parameters",
    "msm_parameter_evalue",
    "msm_parameters_refit",
    "msm_parameter_evalue_posterior",
    "msm_parameters_ovb_posterior",
]

_SensitivityVectorAnalysis = Literal[
    "evalue",
    "omitted_variable_bias",
    "mediation_component",
    "mediation_path",
    "mediation_component_evalue",
    "mediation_component_ovb",
]


def sensitivity_range(
    source: PreparedAnalysis[Any] | Outcome[Any] | ResultAPI,
    analysis: _SensitivityAnalysis,
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    kd: float = 1.0,
    ky: float | None = None,
    component: Literal["indirect", "direct"] = "indirect",
    path: Literal[
        "treatment_mediator", "mediator_outcome", "treatment_outcome", "indirect"
    ] = "indirect",
    lambda_max: float = 2.0,
    grid_points: int = 17,
    decision_threshold: float | None = None,
    tolerance: float = 1e-10,
    level: float = 0.95,
    draws: int = 1000,
    numerators: Sequence[Sequence[str]] | None = None,
    denominators: Sequence[Sequence[str]] | None = None,
    replicates: int = 200,
    execution: Execution | None = None,
) -> SensitivityResult:
    """One sensitivity analysis of a prepared study's own compiled result.

    ``source`` is a prepared study, its retained outcome or the result that outcome holds; a
    result knows its study.

    The analysis reads the treatment, outcome, mediator and adjustment set the compiled study
    identified, on the observations that produced the result, and the range is bound to the
    result's target (the identity of the compiled program). No estimate, standard error or
    column is supplied. A retained outcome or result reuses its exact native result; a
    preparation executes its target once first. For a summary computed outside the library,
    :func:`supplied_omitted_variable_bias` and :func:`supplied_evalue` run the same analyses.

    ``analysis`` is

    * ``"evalue"``: E-values of the result's effect and interval as a standardized mean
      difference, the effect over the residual standard deviation of the outcome regressed on
      the treatment and the adjustment set (VanderWeele and Ding 2017; a 0/1 outcome refuses);
    * ``"omitted_variable_bias"``: the partial-R2 analysis of the linear-adjustment coefficient
      with benchmarks against every adjustment covariate (Cinelli and Hazlett 2020; ``q``,
      ``alpha``, ``r2yz_extreme``, ``kd``, ``ky``);
    * ``"mediation"``: the indirect effect against the mediator-outcome error correlation
      (Imai, Keele and Yamamoto 2010);
    * ``"mediation_component"``: the ``component`` (indirect or direct) against the same
      correlation;
    * ``"mediation_path"``: the partial-R2 analysis of one ``path`` of the mediation;
    * ``"marginal_sensitivity"``: sharp bounds of a two-level average effect under the
      marginal sensitivity model on the empirical strata of the adjustment set
      (``lambda_max``, ``grid_points``, ``decision_threshold``, ``tolerance``);
    * ``"evalue_posterior"`` and ``"omitted_variable_bias_posterior"``: the same analyses on the
      posterior of a Bayesian average effect fitted under a Gaussian outcome model, each draw of
      the effect read with the residual standard deviation of the same draw (``level``);
    * ``"mediation_posterior"``, ``"mediation_component_evalue_posterior"`` and
      ``"mediation_component_ovb_posterior"``: the mediation analyses over the reference posterior
      of the linear working model, ``draws`` draws under the execution seed;
    * ``"msm_parameters"``, ``"msm_parameter_evalue"`` and ``"msm_parameters_refit"``: the period
      parameters of the marginal structural model a longitudinal regime study fitted, with its
      stabilized weights held fixed or with the weight models of ``numerators`` and
      ``denominators`` (column names per period) refitted in ``replicates`` bootstrap draws;
    * ``"msm_parameter_evalue_posterior"`` and ``"msm_parameters_ovb_posterior"``: the same period
      parameters over the conjugate posterior of the route's weighted design (its weighted
      likelihood with the weights normalized to the effective sample size, reference prior),
      ``draws`` draws under the execution seed; each parameter draw is read with the residual
      standard deviation of the same draw (``level``, ``r2yz_extreme``).

    The summary carries the keys of the direct function of the same analysis. Every number is an
    assumption range or a diagnostic; calibration is not measured.
    """
    native, controls, completed = _native_preparation(
        source, execution, "sensitivity_range", "a sensitivity range of an outcome"
    )

    def columns(blocks: Sequence[Sequence[str]] | None) -> list[list[str]] | None:
        return None if blocks is None else [[str(name) for name in block] for block in blocks]

    raw = controls._call(
        native.sensitivity_range_bound,
        analysis,
        q=float(q),
        alpha=float(alpha),
        r2yz_extreme=float(r2yz_extreme),
        kd=float(kd),
        ky=None if ky is None else float(ky),
        component=component,
        path=path,
        lambda_max=float(lambda_max),
        grid_points=int(grid_points),
        decision_threshold=None if decision_threshold is None else float(decision_threshold),
        tolerance=float(tolerance),
        level=float(level),
        draws=int(draws),
        numerators=columns(numerators),
        denominators=columns(denominators),
        replicates=int(replicates),
        require_completed=completed,
        seed=controls.seed,
        threads=controls.threads,
    )
    return _sensitivity(analysis, raw)


@dataclass(frozen=True)
class LocalPriorSensitivityPoint:
    """Posterior effect summary at one coefficient-prior variance multiplier."""

    multiplier: float
    mean: float
    lower: float
    upper: float
    method: Literal["base", "reweighted", "refit"]
    effective_draws: float | None
    max_weight: float | None


@dataclass(frozen=True)
class LocalPriorSensitivity:
    """Prior-posterior comparisons bound to the prepared study's causal target."""

    target: RefutationTarget
    points: tuple[LocalPriorSensitivityPoint, ...]


def local_prior_sensitivity(
    source: PreparedAnalysis[Any] | Outcome[Any] | ResultAPI,
    variance_multipliers: Sequence[float],
    *,
    execution: Execution | None = None,
) -> LocalPriorSensitivity:
    """Vary the resolved coefficient-prior variances of a checked conjugate Gaussian ATE.

    Each point uses the existing refit for the base or an unsuitable perturbation.
    A nearby point with reliable importance weights uses a weighted summary, and
    reports its effective draw count and maximum normalized weight. The summary
    is scoped to the unchanged result and its causal target.
    """
    native, controls, completed = _native_preparation(
        source, execution, "local_prior_sensitivity", "local prior sensitivity of an outcome"
    )
    raw = controls._call(
        native.local_prior_sensitivity_bound,
        [float(value) for value in variance_multipliers],
        require_completed=completed,
        seed=controls.seed,
        threads=controls.threads,
    )
    wire = json.loads(raw)
    return LocalPriorSensitivity(
        RefutationTarget._from_wire(wire["target"]),
        tuple(LocalPriorSensitivityPoint(**point) for point in wire["points"]),
    )


def retained_omitted_variable_bias_profile(
    source: PreparedAnalysis[Any] | Outcome[Any] | ResultAPI,
    *,
    treatment_grid: Sequence[float],
    outcome_grid: Sequence[float],
    benchmark_groups: Mapping[str, Sequence[str]] | None = None,
    multipliers: Sequence[tuple[float, float]] = ((1.0, 1.0),),
    alpha: float = 0.05,
    execution: Execution | None = None,
) -> OvbProfile:
    """Profile a prepared linear ATE on its original observations and adjustment set.

    Groups may name columns in the study's checked adjustment set. A retained outcome
    or result reuses its native producer result. Passing an unexecuted preparation runs
    its study once. Each interval uses the classical OLS working variance for the
    specified confounding strengths.
    """
    native, controls, completed = _native_preparation(
        source, execution, "retained_omitted_variable_bias_profile", "an OVB profile of an outcome"
    )
    raw = controls._call(
        native.retained_ovb_profile_bound,
        [(name, list(members)) for name, members in (benchmark_groups or {}).items()],
        multipliers,
        treatment_grid,
        outcome_grid,
        alpha=alpha,
        require_completed=completed,
        seed=controls.seed,
        threads=controls.threads,
    )
    return _decode_ovb_profile(json.loads(raw))


def sensitivity_vector_range(
    sources: Sequence[PreparedAnalysis[Any] | Outcome[Any] | ResultAPI],
    analysis: _SensitivityVectorAnalysis,
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    component: Literal["indirect", "direct"] = "indirect",
    path: Literal[
        "treatment_mediator", "mediator_outcome", "treatment_outcome", "indirect"
    ] = "indirect",
    execution: Execution | None = None,
) -> SensitivityResult:
    """Return one sensitivity analysis of several prepared studies as a vector target.

    The compiled results of ``sources`` are read as the coordinates of one vector target at the
    weakest coordinate.

    Each source is a canonical prepared study, its retained outcome or the result that outcome
    holds; each coordinate's summary
    is the one :func:`sensitivity_range` computes for that study, and the target is labelled by
    the coordinates' outcomes and defined by their compiled programs in order. ``analysis`` is
    ``"evalue"`` or ``"omitted_variable_bias"`` (average-effect studies, one per outcome), or
    ``"mediation_component"``, ``"mediation_path"``, ``"mediation_component_evalue"`` or
    ``"mediation_component_ovb"`` (mediation studies, one per outcome).
    """
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence) or not sources:
        raise CausalTypeError("sources must be a non-empty sequence of prepared studies")
    prepared = [
        _native_preparation(
            source, execution, "sensitivity_vector_range", "a sensitivity range of an outcome"
        )
        for source in sources
    ]
    natives = [native for native, _, _ in prepared]
    controls = prepared[0][1]
    raw = controls._call(
        _native.PreparedAnalysis.sensitivity_vector_range_bound,
        natives,
        analysis,
        q=float(q),
        alpha=float(alpha),
        r2yz_extreme=float(r2yz_extreme),
        component=component,
        path=path,
        seed=controls.seed,
        threads=controls.threads,
    )
    return _sensitivity(analysis, raw)


def evalue(
    estimate: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    standard_error: float | None = None,
    scale: str = "risk_ratio",
    target_source: str | None = None,
) -> SensitivityResult:
    """E-values of an estimate and of its confidence limit nearest the null.

    ``scale`` is ``risk_ratio``, ``odds_ratio_rare``, ``odds_ratio_common``,
    ``hazard_ratio_rare``, ``hazard_ratio_common`` or ``standardized_mean_difference`` (pass
    ``standard_error`` instead of limits). VanderWeele and Ding (2017).
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.evalue",
        "antecedent.validation.sensitivity_range(study, 'evalue') on the study's own "
        "average effect, which reads the standardized mean difference of its result; for an "
        "estimate computed outside the library, antecedent.validation.supplied_evalue",
    )
    return _sensitivity(
        "evalue",
        _sensitivity_evalue(
            float(estimate),
            lower=None if lower is None else float(lower),
            upper=None if upper is None else float(upper),
            standard_error=None if standard_error is None else float(standard_error),
            scale=scale,
            target_source=target_source,
        ),
    )


def omitted_variable_bias(
    estimate: float,
    standard_error: float,
    dof: float,
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    benchmarks: Sequence[tuple[str, float, float]] | None = None,
    kd: float = 1.0,
    ky: float | None = None,
    target_source: str | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of a linear-adjustment coefficient (Cinelli and Hazlett 2020).

    Reports the treatment's partial R2 with the outcome, the robustness values ``RV_q`` and
    ``RV_{q,alpha}``, bounds for confounders ``kd``/``ky`` times as strong as each benchmark
    ``(name, R2_{D~Xj|X-j}, R2_{Y~Xj|D,X-j})``, and the extreme-scenario curve as the range.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.omitted_variable_bias",
        "antecedent.validation.sensitivity_range(study, 'omitted_variable_bias') on the "
        "study's own average effect, which fits its linear adjustment and benchmarks; for a "
        "coefficient, standard error and degrees of freedom computed outside the library, "
        "antecedent.validation.supplied_omitted_variable_bias",
    )
    return _sensitivity(
        "omitted_variable_bias",
        _sensitivity_omitted_variable_bias(
            float(estimate),
            float(standard_error),
            float(dof),
            q=q,
            alpha=alpha,
            r2yz_extreme=r2yz_extreme,
            benchmarks=None
            if benchmarks is None
            else [(str(n), float(d), float(y)) for n, d, y in benchmarks],
            kd=kd,
            ky=ky,
            target_source=target_source,
        ),
    )


_FloatInput = NDArray[np.float64] | list[float]


def _float_input(values: Sequence[float]) -> _FloatInput:
    # Preserve the snapshot point even for iterators that reuse one scratch column.
    if type(values) is np.ndarray and values.ndim == 1 and values.dtype == np.float64:
        return values.copy()
    return [float(value) for value in values]


def _column(data: Mapping[str, Any], name: str) -> _FloatInput:
    return _float_input(data[name])


def omitted_variable_bias_from_data(
    data: Mapping[str, Any],
    *,
    outcome: str,
    treatment: str,
    covariates: Sequence[str],
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    kd: float = 1.0,
    ky: float | None = None,
    target_source: str | None = None,
) -> SensitivityResult:
    """Fit ``outcome ~ treatment + covariates`` and benchmark against every covariate."""
    _deprecation.direct_path_deprecated(
        "antecedent.validation.omitted_variable_bias_from_data",
        "antecedent.validation.sensitivity_range(study, 'omitted_variable_bias') on the "
        "study's own average effect, which fits the same regression on its adjustment set",
    )
    return _sensitivity(
        "omitted_variable_bias",
        _sensitivity_omitted_variable_bias_fit(
            _column(data, outcome),
            _column(data, treatment),
            [_column(data, c) for c in covariates],
            [str(c) for c in covariates],
            q=q,
            alpha=alpha,
            r2yz_extreme=r2yz_extreme,
            kd=kd,
            ky=ky,
            target_source=target_source,
        ),
    )


def rosenbaum_bounds(
    differences: Sequence[float],
    *,
    gammas: Sequence[float] | None = None,
    alpha: float = 0.05,
    target_source: str | None = None,
) -> SensitivityResult:
    """Wilcoxon signed-rank upper-bound p-values of matched pairs under hidden bias ``Gamma``,
    and the break-even ``Gamma`` (exact law up to 300 non-zero pairs)."""
    _deprecation.direct_path_deprecated(
        "antecedent.validation.rosenbaum_bounds",
        "antecedent.validation.matched_design_sensitivity(differences), which runs the same "
        "signed-rank bounds through a compiled program",
    )
    return _sensitivity(
        "rosenbaum",
        _sensitivity_rosenbaum(
            _float_input(differences),
            gammas=None if gammas is None else _float_input(gammas),
            alpha=alpha,
            target_source=target_source,
        ),
    )


def evalue_vector(
    estimates: Sequence[float],
    labels: Sequence[str],
    *,
    lowers: Sequence[float] | None = None,
    uppers: Sequence[float] | None = None,
    standard_errors: Sequence[float] | None = None,
    scale: str = "risk_ratio",
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
) -> SensitivityResult:
    """E-values of every coordinate of a vector target, read at its weakest coordinate.

    ``model="mediation"`` reads the coordinates as mediation components (the assumption is no
    unmeasured mediator-outcome confounding) and ``model="marginal_structural"`` as marginal
    structural model parameters (the assumption is sequential exchangeability); ``None`` is a
    plain effect vector.

    One estimate (and limits, or standard errors on the standardized scale) per label: a
    conditional effect's strata, a temporal effect's horizons or a joint contrast's components.
    The claim that every coordinate keeps its sign breaks at the smallest coordinate E-value,
    which is the range's ``break_even``.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.evalue_vector",
        "antecedent.validation.sensitivity_vector_range(studies, 'evalue') over one study "
        "per coordinate, or sensitivity_range(study, 'msm_parameter_evalue') for the "
        "parameters of a marginal structural model; for estimates computed outside the "
        "library, antecedent.validation.supplied_evalue_vector",
    )

    def floats(values: Sequence[float] | None) -> _FloatInput | None:
        return None if values is None else _float_input(values)

    return _sensitivity(
        "evalue_vector",
        _sensitivity_evalue_vector(
            _float_input(estimates),
            [str(label) for label in labels],
            lowers=floats(lowers),
            uppers=floats(uppers),
            standard_errors=floats(standard_errors),
            scale=scale,
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
        ),
    )


def evalue_posterior(
    draws: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    scale: str = "risk_ratio",
    level: float = 0.95,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
) -> SensitivityResult:
    """E-values of a posterior over a vector target.

    ``model`` binds the range to the assumption of a mediation analysis (``"mediation"``) or a
    marginal structural model (``"marginal_structural"``), as in :func:`evalue_vector`.

    ``draws[k]`` are the posterior draws of coordinate ``k`` on ``scale``. Each draw is
    bias-adjusted at every probed confounder strength; the range reports the weakest
    coordinate's posterior median and, as ``test``, the joint posterior probability that every
    coordinate keeps its reported side of the null. ``break_even`` is the smallest E-value of a
    posterior median and ``break_even_significance`` the smallest E-value of a credible limit.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.evalue_posterior",
        "antecedent.validation.sensitivity_range(study, 'evalue_posterior') on a Bayesian "
        "average effect, 'mediation_component_evalue_posterior' on a mediation study or "
        "'msm_parameter_evalue_posterior' on a marginal structural model; for draws computed "
        "outside the library, antecedent.validation.supplied_evalue_posterior",
    )
    return _sensitivity(
        "evalue_posterior",
        _sensitivity_evalue_posterior(
            [_float_input(column) for column in draws],
            [str(label) for label in labels],
            scale=scale,
            level=level,
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
        ),
    )


def omitted_variable_bias_vector(
    estimates: Sequence[float],
    standard_errors: Sequence[float],
    dofs: Sequence[float],
    labels: Sequence[str],
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of a vector of linear-adjustment coefficients.

    ``model`` binds the range to a mediation analysis (the coefficients are the mediator-outcome
    path) or a marginal structural model, as in :func:`evalue_vector`.

    The range is read at the weakest coordinate: its ``target`` is the smallest share of a
    reported estimate left, and ``break_even`` the smallest robustness value ``RV_q``.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.omitted_variable_bias_vector",
        "antecedent.validation.sensitivity_vector_range(studies, 'omitted_variable_bias') or "
        "'mediation_component_ovb' over one study per coordinate, or "
        "sensitivity_range(study, 'msm_parameters') for a marginal structural model; for "
        "summaries computed outside the library, "
        "antecedent.validation.supplied_omitted_variable_bias_vector",
    )
    return _sensitivity(
        "omitted_variable_bias_vector",
        _sensitivity_ovb_vector(
            _float_input(estimates),
            _float_input(standard_errors),
            _float_input(dofs),
            [str(label) for label in labels],
            q=q,
            alpha=alpha,
            r2yz_extreme=r2yz_extreme,
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
        ),
    )


def omitted_variable_bias_posterior(
    coefficients: Sequence[Sequence[float]],
    bias_scale: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    level: float = 0.95,
    r2yz_extreme: float = 1.0,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of a posterior over a vector of linear-adjustment coefficients.

    ``model`` binds the range to a mediation analysis or a marginal structural model, as in
    :func:`evalue_vector`.

    ``bias_scale[k][d]`` is ``sd(Y_k | D, X) / sd(D | X)`` in draw ``d``; each draw moves toward
    the null by ``bias_scale * sqrt(R2yz * R2dz / (1 - R2dz))`` (Cinelli and Hazlett 2020).
    ``test`` is the joint posterior probability that every coordinate keeps its side.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.omitted_variable_bias_posterior",
        "antecedent.validation.sensitivity_range(study, 'omitted_variable_bias_posterior') "
        "on a Bayesian average effect, 'mediation_component_ovb_posterior' on a mediation "
        "study or 'msm_parameters_ovb_posterior' on a marginal structural model; for draws "
        "computed outside the library, "
        "antecedent.validation.supplied_omitted_variable_bias_posterior",
    )
    return _sensitivity(
        "omitted_variable_bias_posterior",
        _sensitivity_ovb_posterior(
            [_float_input(column) for column in coefficients],
            [_float_input(column) for column in bias_scale],
            [str(label) for label in labels],
            level=level,
            r2yz_extreme=r2yz_extreme,
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
        ),
    )


def mediation_sensitivity_vector(
    treatment: Sequence[float],
    mediator: Sequence[float],
    outcomes: Sequence[Sequence[float]],
    covariates: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    component: str = "indirect",
    temporal: bool = False,
    target_source: str | None = None,
) -> SensitivityResult:
    """Mediation sensitivity of one mediator to several outcomes (or horizons).

    The assumption is no mediator-outcome confounding (sequential ignorability); the range
    probes the error correlation ``rho`` of Imai, Keele and Yamamoto (2010). ``component`` is
    ``"indirect"`` or ``"direct"`` (the total effect, identified without the mediator
    assumption, minus the indirect effect). The range is read at the weakest outcome: ``target``
    is the smallest share of the reported component left and ``break_even`` the correlation of
    smallest magnitude at which some outcome's component reaches zero.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.mediation_sensitivity_vector",
        "antecedent.validation.sensitivity_vector_range(studies, 'mediation_component', "
        "component=...) over one ant.MediationEffect study per outcome; for the regression "
        "summaries of each outcome computed outside the library, "
        "antecedent.validation.supplied_mediation_sensitivity_vector",
    )
    return _sensitivity(
        "mediation_vector",
        _sensitivity_mediation_vector(
            _float_input(treatment),
            _float_input(mediator),
            [_float_input(column) for column in outcomes],
            [_float_input(column) for column in covariates],
            [str(label) for label in labels],
            component=component,
            temporal=temporal,
            target_source=target_source,
        ),
    )


def mediation_path_sensitivity(
    treatment: Sequence[float],
    mediator: Sequence[float],
    outcomes: Sequence[Sequence[float]],
    covariates: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    path: str = "indirect",
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    temporal: bool = False,
    target_source: str | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of one path of a mediation analysis, per outcome.

    ``path`` is ``"treatment_mediator"`` (confounders of treatment and mediator),
    ``"mediator_outcome"`` (of mediator and outcome), ``"treatment_outcome"`` (of treatment and
    outcome given the mediator, the direct effect) or ``"indirect"`` (the product of the first
    two, both paths confounded at the tested strength). The range is read at the weakest
    outcome; for the indirect effect ``target`` is the product of the two paths' shares left,
    ``test`` the product of the shares of their adjusted limits, and ``break_even`` the smallest
    equal partial R2 at which the product falls to ``1 - q`` (at ``q = 1`` the smaller of the
    two paths' robustness values).
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.mediation_path_sensitivity",
        "antecedent.validation.sensitivity_vector_range(studies, 'mediation_path', path=...) "
        "over one ant.MediationEffect study per outcome; for the path coefficients of each "
        "outcome computed outside the library, "
        "antecedent.validation.supplied_mediation_sensitivity_paths",
    )
    return _sensitivity(
        "mediation_paths",
        _sensitivity_mediation_paths(
            _float_input(treatment),
            _float_input(mediator),
            [_float_input(column) for column in outcomes],
            [_float_input(column) for column in covariates],
            [str(label) for label in labels],
            path=path,
            q=q,
            alpha=alpha,
            r2yz_extreme=r2yz_extreme,
            temporal=temporal,
            target_source=target_source,
        ),
    )


def mediation_sensitivity_posterior(
    beta_mediator: Sequence[Sequence[float]],
    sigma_total: Sequence[Sequence[float]],
    sigma_mediator: Sequence[Sequence[float]],
    rho_tilde: Sequence[Sequence[float]],
    total_effect: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    component: str = "indirect",
    level: float = 0.95,
    temporal: bool = False,
    target_source: str | None = None,
) -> SensitivityResult:
    """Mediation sensitivity of a posterior over the regression summaries of several outcomes.

    Each argument is coordinate-major draws (``[k][d]``) of the mediator-regression treatment
    coefficient, the two residual standard deviations, their residual correlation and the
    total-effect coefficient. Every draw moves through the Imai-Keele-Yamamoto formula at each
    probed ``rho``; ``test`` is the joint posterior probability that every outcome keeps its
    side of zero, ``break_even`` the correlation of smallest magnitude at which a posterior
    median reaches zero and ``break_even_significance`` the same for the credible limit.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.mediation_sensitivity_posterior",
        "antecedent.validation.sensitivity_range(study, 'mediation_posterior') on an "
        "ant.MediationEffect study; for draws of the regression summaries computed outside the "
        "library, antecedent.validation.supplied_mediation_sensitivity_posterior",
    )
    return _sensitivity(
        "mediation_posterior",
        _sensitivity_mediation_posterior(
            [_float_input(column) for column in beta_mediator],
            [_float_input(column) for column in sigma_total],
            [_float_input(column) for column in sigma_mediator],
            [_float_input(column) for column in rho_tilde],
            [_float_input(column) for column in total_effect],
            [str(label) for label in labels],
            component=component,
            level=level,
            temporal=temporal,
            target_source=target_source,
        ),
    )


def msm_parameter_sensitivity(
    outcome: Sequence[float],
    exposures: Sequence[Sequence[float]],
    weights: Sequence[float],
    labels: Sequence[str],
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    temporal: bool = False,
    target_source: str | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of the exposure parameters of a marginal structural model.

    The model ``outcome ~ 1 + exposures`` is fitted by weighted least squares with the subject
    ``weights`` (for example stabilized inverse-probability weights), held fixed, and a robust
    (HC1) standard error with the effective degrees of freedom of the weights. The assumption is
    sequential exchangeability; the range is read at the weakest parameter.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.msm_parameter_sensitivity",
        "antecedent.validation.sensitivity_range(study, 'msm_parameters') on a longitudinal "
        "regime study fitted with the marginal structural model method; for weights computed "
        "outside the library, antecedent.validation.supplied_msm_parameter_sensitivity",
    )
    return _sensitivity(
        "msm_parameters",
        _sensitivity_msm_parameters(
            _float_input(outcome),
            [_float_input(column) for column in exposures],
            _float_input(weights),
            [str(label) for label in labels],
            q=q,
            alpha=alpha,
            r2yz_extreme=r2yz_extreme,
            temporal=temporal,
            target_source=target_source,
        ),
    )


def msm_parameter_sensitivity_refit(
    outcome: Sequence[float],
    exposures: Sequence[Sequence[float]],
    treatments: Sequence[Sequence[float]],
    numerators: Sequence[Sequence[Sequence[float]]],
    denominators: Sequence[Sequence[Sequence[float]]],
    labels: Sequence[str],
    *,
    replicates: int = 200,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of marginal structural model parameters with estimated weights.

    ``treatments[k]`` is the 0/1 treatment of time point ``k`` and ``numerators[k]`` /
    ``denominators[k]`` the covariate columns of its stabilized-weight models (an empty numerator
    is the marginal treatment probability; the denominator is the measured history). Each
    bootstrap replicate resamples subjects and refits every weight model and the weighted
    regression, so ``standard_error`` carries the cost of estimating the weights;
    ``fixed_weight_standard_error`` is the robust error that holds them fixed (conservative for
    an estimated denominator model).
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.msm_parameter_sensitivity_refit",
        "antecedent.validation.sensitivity_range(study, 'msm_parameters_refit', "
        "numerators=..., denominators=...) on a longitudinal regime study",
    )
    execution = Execution() if execution is None else execution
    return _sensitivity(
        "msm_parameters_refit",
        execution._call(
            _sensitivity_msm_parameters_refit,
            _float_input(outcome),
            [_float_input(column) for column in exposures],
            [_float_input(column) for column in treatments],
            [[[float(v) for v in column] for column in block] for block in numerators],
            [[[float(v) for v in column] for column in block] for block in denominators],
            [str(label) for label in labels],
            replicates=int(replicates),
            **native_controls(execution, seed="seed"),
            q=q,
            alpha=alpha,
            r2yz_extreme=r2yz_extreme,
            temporal=temporal,
            target_source=target_source,
        ),
    )


def rosenbaum_bounds_vector(
    differences: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    gammas: Sequence[float] | None = None,
    alpha: float = 0.05,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
) -> SensitivityResult:
    """Rosenbaum bounds of a vector of matched designs, read at the weakest coordinate.

    ``differences[k]`` are the matched-pair differences behind coordinate ``k``; ``test`` is the
    largest upper-bound p-value across coordinates and ``break_even_significance`` the smallest
    ``Gamma*`` (absent when some coordinate does not reject at ``Gamma = 1``).
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.rosenbaum_bounds_vector",
        "antecedent.validation.matched_design_sensitivity(differences, labels=labels), which "
        "runs the same vector bounds through a compiled program",
    )
    return _sensitivity(
        "rosenbaum_vector",
        _sensitivity_rosenbaum_vector(
            [_float_input(column) for column in differences],
            [str(label) for label in labels],
            gammas=None if gammas is None else _float_input(gammas),
            alpha=alpha,
            family=family,
            temporal=temporal,
            target_source=target_source,
        ),
    )


def matched_sets_sensitivity(
    sets: Sequence[tuple[Sequence[float], int]],
    *,
    score: str = "aligned_ranks",
    gammas: Sequence[float] | None = None,
    alpha: float = 0.05,
) -> SensitivityResult:
    """Rosenbaum bounds for matched sets ``(outcomes, treated_index)`` with several controls
    (separable approximation of Gastwirth, Krieger and Rosenbaum 2000)."""
    _deprecation.direct_path_deprecated(
        "antecedent.validation.matched_sets_sensitivity",
        "antecedent.validation.matched_design_sensitivity(sets=sets), which runs the same "
        "matched-set bounds through a compiled program",
    )
    return _sensitivity(
        "matched_sets",
        _sensitivity_matched_sets(
            [([float(y) for y in outcomes], int(treated)) for outcomes, treated in sets],
            score=score,
            gammas=None if gammas is None else _float_input(gammas),
            alpha=alpha,
        ),
    )


_Args = ParamSpec("_Args")
_Report = TypeVar("_Report", SensitivityResult, TargetCheck)


@dataclass(frozen=True, slots=True)
class PreparedSensitivity(Generic[_Report]):
    """A checked supplied-evidence program retaining a snapshot of its inputs."""

    _handle: _native.PreparedSensitivity
    _execution: Execution
    _method: str | None

    def run(self, *, execution: Execution | None = None) -> _Report:
        """Execute the native program and publish a fresh report."""
        policy = self._execution if execution is None else resolve_execution(execution)
        raw = policy._call(
            self._handle.run,
            **native_controls(policy, seed="seed", threads="threads", cancel="cancel"),
        )
        return _decode_sensitivity(self._method, raw)


def _decode_sensitivity(method: str | None, raw: str) -> Any:
    if method is not None:
        return _sensitivity(method, raw)
    wire = json.loads(raw)
    return replace(
        TargetCheck._from_wire(wire["report"]),
        _program=str(wire["program"]),
        _measurement=wire.get("measurement"),
    )


def _sensitivity_output(
    execution: Execution | None, method: str | None, output: str | _native.PreparedSensitivity
) -> Any:
    if isinstance(output, str):
        return _decode_sensitivity(method, output)
    return PreparedSensitivity(output, resolve_execution(execution), method)


def matched_design_sensitivity(
    differences: Sequence[float] | Sequence[Sequence[float]] | None = None,
    *,
    sets: Sequence[tuple[Sequence[float], int]] | None = None,
    labels: Sequence[str] | None = None,
    score: str = "aligned_ranks",
    gammas: Sequence[float] | None = None,
    alpha: float = 0.05,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Rosenbaum hidden-bias bounds of a matched design you supply, through a compiled program.

    Give exactly one design:

    * ``differences`` (treated minus control) of matched pairs: the Wilcoxon signed-rank
      upper-bound p-values under hidden bias ``Gamma`` and the break-even ``Gamma`` (method
      ``"rosenbaum"``); with ``labels``, ``differences[k]`` are the pairs behind coordinate ``k``
      of a vector target (``family``, ``temporal``) read at its weakest coordinate (method
      ``"rosenbaum_vector"``);
    * ``sets`` of ``(outcomes, treated_index)`` with several controls: the separable
      approximation of Gastwirth, Krieger and Rosenbaum (2000) on ``score`` (method
      ``"matched_sets"``).

    The summary carries the keys of :func:`rosenbaum_bounds`, :func:`rosenbaum_bounds_vector` or
    :func:`matched_sets_sensitivity`, with the same numbers, and ``program``, the identity of the
    compiled program. Calibration is not measured.
    """
    return _matched_design_sensitivity(
        False,
        differences,
        sets=sets,
        labels=labels,
        score=score,
        gammas=gammas,
        alpha=alpha,
        family=family,
        temporal=temporal,
        target_source=target_source,
        execution=execution,
    )


def _matched_design_sensitivity(
    prepare_only: bool,
    /,
    differences: Sequence[float] | Sequence[Sequence[float]] | None = None,
    *,
    sets: Sequence[tuple[Sequence[float], int]] | None = None,
    labels: Sequence[str] | None = None,
    score: str = "aligned_ranks",
    gammas: Sequence[float] | None = None,
    alpha: float = 0.05,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    if (differences is None) == (sets is None):
        raise CausalTypeError("give exactly one of differences and sets")
    gamma_grid = None if gammas is None else _float_input(gammas)
    controls = native_controls(execution, seed="seed", threads="threads")
    if sets is not None:
        if labels is not None:
            raise CausalTypeError("labels name the coordinates of matched-pair differences")
        return _sensitivity_output(
            execution,
            "matched_sets",
            _sensitivity_matched_sets_compiled(
                [([float(y) for y in outcomes], int(treated)) for outcomes, treated in sets],
                score=score,
                gammas=gamma_grid,
                alpha=alpha,
                prepare_only=prepare_only,
                **controls,
            ),
        )
    if labels is None:
        pairs: Sequence[Any] = differences if differences is not None else ()
        return _sensitivity_output(
            execution,
            "rosenbaum",
            _sensitivity_matched_pairs_compiled(
                _float_input(pairs),
                gammas=gamma_grid,
                alpha=alpha,
                target_source=target_source,
                prepare_only=prepare_only,
                **controls,
            ),
        )
    columns: Sequence[Any] = differences if differences is not None else ()
    return _sensitivity_output(
        execution,
        "rosenbaum_vector",
        _sensitivity_matched_pair_vector_compiled(
            [_float_input(column) for column in columns],
            [str(label) for label in labels],
            gammas=gamma_grid,
            alpha=alpha,
            family=family,
            temporal=temporal,
            target_source=target_source,
            prepare_only=prepare_only,
            **controls,
        ),
    )


def supplied_evalue(
    estimate: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    standard_error: float | None = None,
    scale: str = "risk_ratio",
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """E-values of an effect estimate computed outside the library, through a compiled program.

    The arguments and the summary are those of :func:`evalue` (VanderWeele and Ding 2017), with
    the same numbers, and ``program``, the identity of the compiled program. For a study the
    library estimated, :func:`sensitivity_range` reads the estimate from the study instead.
    """
    return _supplied_evalue(
        False,
        estimate,
        lower=lower,
        upper=upper,
        standard_error=standard_error,
        scale=scale,
        target_source=target_source,
        execution=execution,
    )


def _supplied_evalue(
    prepare_only: bool,
    /,
    estimate: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    standard_error: float | None = None,
    scale: str = "risk_ratio",
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "evalue",
        _sensitivity_supplied_evalue_compiled(
            float(estimate),
            lower=None if lower is None else float(lower),
            upper=None if upper is None else float(upper),
            standard_error=None if standard_error is None else float(standard_error),
            scale=scale,
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_evalue_vector(
    estimates: Sequence[float],
    labels: Sequence[str],
    *,
    lowers: Sequence[float] | None = None,
    uppers: Sequence[float] | None = None,
    standard_errors: Sequence[float] | None = None,
    scale: str = "risk_ratio",
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Return E-values for every coordinate of a vector of externally computed estimates.

    The vector is read at the weakest coordinate, through a compiled program.

    The arguments and the summary are those of :func:`evalue_vector`, with the same numbers, and
    ``program``, the identity of the compiled program.
    """
    return _supplied_evalue_vector(
        False,
        estimates,
        labels,
        lowers=lowers,
        uppers=uppers,
        standard_errors=standard_errors,
        scale=scale,
        family=family,
        temporal=temporal,
        target_source=target_source,
        model=model,
        execution=execution,
    )


def _supplied_evalue_vector(
    prepare_only: bool,
    /,
    estimates: Sequence[float],
    labels: Sequence[str],
    *,
    lowers: Sequence[float] | None = None,
    uppers: Sequence[float] | None = None,
    standard_errors: Sequence[float] | None = None,
    scale: str = "risk_ratio",
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> Any:

    def floats(values: Sequence[float] | None) -> _FloatInput | None:
        return None if values is None else _float_input(values)

    return _sensitivity_output(
        execution,
        "evalue_vector",
        _sensitivity_supplied_evalue_vector_compiled(
            _float_input(estimates),
            [str(label) for label in labels],
            lowers=floats(lowers),
            uppers=floats(uppers),
            standard_errors=floats(standard_errors),
            scale=scale,
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_evalue_posterior(
    draws: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    scale: str = "risk_ratio",
    level: float = 0.95,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """E-values of posterior draws computed outside the library, through a compiled program.

    The arguments and the summary are those of :func:`evalue_posterior`, with the same numbers,
    and ``program``, the identity of the compiled program.
    """
    return _supplied_evalue_posterior(
        False,
        draws,
        labels,
        scale=scale,
        level=level,
        family=family,
        temporal=temporal,
        target_source=target_source,
        model=model,
        execution=execution,
    )


def _supplied_evalue_posterior(
    prepare_only: bool,
    /,
    draws: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    scale: str = "risk_ratio",
    level: float = 0.95,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "evalue_posterior",
        _sensitivity_supplied_evalue_posterior_compiled(
            [_float_input(column) for column in draws],
            [str(label) for label in labels],
            scale=scale,
            level=level,
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_omitted_variable_bias(
    estimate: float,
    standard_error: float,
    dof: float,
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    benchmarks: Sequence[tuple[str, float, float]] | None = None,
    kd: float = 1.0,
    ky: float | None = None,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of a coefficient computed outside the library.

    The analysis runs through a compiled program.

    The arguments and the summary are those of :func:`omitted_variable_bias` (Cinelli and
    Hazlett 2020), with the same numbers, and ``program``, the identity of the compiled program.
    A non-positive ``standard_error`` or fewer than two ``dof`` is refused. For a study the
    library estimated, :func:`sensitivity_range` fits the adjustment and benchmarks from the
    study instead.
    """
    return _supplied_omitted_variable_bias(
        False,
        estimate,
        standard_error,
        dof,
        q=q,
        alpha=alpha,
        r2yz_extreme=r2yz_extreme,
        benchmarks=benchmarks,
        kd=kd,
        ky=ky,
        target_source=target_source,
        execution=execution,
    )


def _supplied_omitted_variable_bias(
    prepare_only: bool,
    /,
    estimate: float,
    standard_error: float,
    dof: float,
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    benchmarks: Sequence[tuple[str, float, float]] | None = None,
    kd: float = 1.0,
    ky: float | None = None,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "omitted_variable_bias",
        _sensitivity_supplied_ovb_compiled(
            float(estimate),
            float(standard_error),
            float(dof),
            q=float(q),
            alpha=float(alpha),
            r2yz_extreme=float(r2yz_extreme),
            benchmarks=None
            if benchmarks is None
            else [(str(n), float(d), float(y)) for n, d, y in benchmarks],
            kd=float(kd),
            ky=None if ky is None else float(ky),
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_omitted_variable_bias_vector(
    estimates: Sequence[float],
    standard_errors: Sequence[float],
    dofs: Sequence[float],
    labels: Sequence[str],
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of a vector of coefficients computed outside the library.

    The vector is read at the weakest coordinate, through a compiled program.

    The arguments and the summary are those of :func:`omitted_variable_bias_vector`, with the
    same numbers, and ``program``, the identity of the compiled program.
    """
    return _supplied_omitted_variable_bias_vector(
        False,
        estimates,
        standard_errors,
        dofs,
        labels,
        q=q,
        alpha=alpha,
        r2yz_extreme=r2yz_extreme,
        family=family,
        temporal=temporal,
        target_source=target_source,
        model=model,
        execution=execution,
    )


def _supplied_omitted_variable_bias_vector(
    prepare_only: bool,
    /,
    estimates: Sequence[float],
    standard_errors: Sequence[float],
    dofs: Sequence[float],
    labels: Sequence[str],
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "omitted_variable_bias_vector",
        _sensitivity_supplied_ovb_vector_compiled(
            _float_input(estimates),
            _float_input(standard_errors),
            _float_input(dofs),
            [str(label) for label in labels],
            q=float(q),
            alpha=float(alpha),
            r2yz_extreme=float(r2yz_extreme),
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_omitted_variable_bias_posterior(
    coefficients: Sequence[Sequence[float]],
    bias_scale: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    level: float = 0.95,
    r2yz_extreme: float = 1.0,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of coefficient draws computed outside the library.

    The draws are read through a compiled program.

    The arguments and the summary are those of :func:`omitted_variable_bias_posterior`, with the
    same numbers, and ``program``, the identity of the compiled program.
    """
    return _supplied_omitted_variable_bias_posterior(
        False,
        coefficients,
        bias_scale,
        labels,
        level=level,
        r2yz_extreme=r2yz_extreme,
        family=family,
        temporal=temporal,
        target_source=target_source,
        model=model,
        execution=execution,
    )


def _supplied_omitted_variable_bias_posterior(
    prepare_only: bool,
    /,
    coefficients: Sequence[Sequence[float]],
    bias_scale: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    level: float = 0.95,
    r2yz_extreme: float = 1.0,
    family: str = "conditional_effect",
    temporal: bool = False,
    target_source: str | None = None,
    model: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "omitted_variable_bias_posterior",
        _sensitivity_supplied_ovb_posterior_compiled(
            [_float_input(column) for column in coefficients],
            [_float_input(column) for column in bias_scale],
            [str(label) for label in labels],
            level=float(level),
            r2yz_extreme=float(r2yz_extreme),
            family=family,
            temporal=temporal,
            target_source=target_source,
            model=model,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_msm_parameter_sensitivity(
    outcome: Sequence[float],
    exposures: Sequence[Sequence[float]],
    weights: Sequence[float],
    labels: Sequence[str],
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of the exposure parameters of a marginal structural model.

    The model is fitted to the outcome, exposure columns and subject weights computed outside
    the library, through a compiled program.

    The arguments and the summary are those of :func:`msm_parameter_sensitivity`, with the same
    numbers, and ``program``, the identity of the compiled program. The weights are held fixed,
    so the standard error does not carry the cost of estimating them. For a longitudinal regime
    study the library fitted, :func:`sensitivity_range` reads the study's own design and weights.
    """
    return _supplied_msm_parameter_sensitivity(
        False,
        outcome,
        exposures,
        weights,
        labels,
        q=q,
        alpha=alpha,
        r2yz_extreme=r2yz_extreme,
        temporal=temporal,
        target_source=target_source,
        execution=execution,
    )


def _supplied_msm_parameter_sensitivity(
    prepare_only: bool,
    /,
    outcome: Sequence[float],
    exposures: Sequence[Sequence[float]],
    weights: Sequence[float],
    labels: Sequence[str],
    *,
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "msm_parameters",
        _sensitivity_supplied_msm_parameters_compiled(
            _float_input(outcome),
            [_float_input(column) for column in exposures],
            _float_input(weights),
            [str(label) for label in labels],
            q=float(q),
            alpha=float(alpha),
            r2yz_extreme=float(r2yz_extreme),
            temporal=temporal,
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_mediation_sensitivity_posterior(
    beta_mediator: Sequence[Sequence[float]],
    sigma_total: Sequence[Sequence[float]],
    sigma_mediator: Sequence[Sequence[float]],
    rho_tilde: Sequence[Sequence[float]],
    total_effect: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    component: str = "indirect",
    level: float = 0.95,
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Mediation sensitivity of regression-summary draws computed outside the library.

    The draws are read through a compiled program.

    The arguments and the summary are those of :func:`mediation_sensitivity_posterior`, with the
    same numbers, and ``program``, the identity of the compiled program. For a mediation study
    the library estimated, :func:`sensitivity_range` draws the summaries from the study instead.
    """
    return _supplied_mediation_sensitivity_posterior(
        False,
        beta_mediator,
        sigma_total,
        sigma_mediator,
        rho_tilde,
        total_effect,
        labels,
        component=component,
        level=level,
        temporal=temporal,
        target_source=target_source,
        execution=execution,
    )


def _supplied_mediation_sensitivity_posterior(
    prepare_only: bool,
    /,
    beta_mediator: Sequence[Sequence[float]],
    sigma_total: Sequence[Sequence[float]],
    sigma_mediator: Sequence[Sequence[float]],
    rho_tilde: Sequence[Sequence[float]],
    total_effect: Sequence[Sequence[float]],
    labels: Sequence[str],
    *,
    component: str = "indirect",
    level: float = 0.95,
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "mediation_posterior",
        _sensitivity_supplied_mediation_posterior_compiled(
            [_float_input(column) for column in beta_mediator],
            [_float_input(column) for column in sigma_total],
            [_float_input(column) for column in sigma_mediator],
            [_float_input(column) for column in rho_tilde],
            [_float_input(column) for column in total_effect],
            [str(label) for label in labels],
            component=component,
            level=float(level),
            temporal=temporal,
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_mediation_sensitivity_vector(
    beta_mediator: Sequence[float],
    sigma_total: Sequence[float],
    sigma_mediator: Sequence[float],
    rho_tilde: Sequence[float],
    total_effect: Sequence[float],
    labels: Sequence[str],
    *,
    component: str = "indirect",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Mediation sensitivity of regression summaries computed outside the library.

    One entry per outcome (or horizon) of ``labels``: the treatment coefficient of the mediator
    regression, the residual standard deviations of the total-effect and mediator regressions,
    their residual correlation and the total-effect coefficient. The range is read at the
    weakest outcome through a compiled program, as :func:`mediation_sensitivity_vector` reads
    summaries it fitted from columns (Imai, Keele and Yamamoto 2010), and the summary carries
    ``coordinates`` and ``program``, the identity of the compiled program.
    """
    return _supplied_mediation_sensitivity_vector(
        False,
        beta_mediator,
        sigma_total,
        sigma_mediator,
        rho_tilde,
        total_effect,
        labels,
        component=component,
        temporal=temporal,
        target_source=target_source,
        execution=execution,
    )


def _supplied_mediation_sensitivity_vector(
    prepare_only: bool,
    /,
    beta_mediator: Sequence[float],
    sigma_total: Sequence[float],
    sigma_mediator: Sequence[float],
    rho_tilde: Sequence[float],
    total_effect: Sequence[float],
    labels: Sequence[str],
    *,
    component: str = "indirect",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "mediation_vector",
        _sensitivity_supplied_mediation_vector_compiled(
            _float_input(beta_mediator),
            _float_input(sigma_total),
            _float_input(sigma_mediator),
            _float_input(rho_tilde),
            _float_input(total_effect),
            [str(label) for label in labels],
            component=component,
            temporal=temporal,
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_mediation_sensitivity_paths(
    treatment_mediator: Sequence[tuple[float, float, float]],
    mediator_outcome: Sequence[tuple[float, float, float]],
    treatment_outcome: Sequence[tuple[float, float, float]],
    labels: Sequence[str],
    *,
    path: str = "indirect",
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> SensitivityResult:
    """Partial-R2 sensitivity of a mediation path computed outside the library.

    Each argument has one ``(estimate, standard_error, dof)`` per outcome (or horizon) of
    ``labels``: the treatment coefficient of the mediator regression, the mediator coefficient
    of the outcome regression and the treatment coefficient of the outcome regression. The
    range is read at the weakest outcome through a compiled program, as
    :func:`mediation_path_sensitivity` reads coefficients it fitted from columns (Cinelli and
    Hazlett 2020), and the summary carries ``coordinates`` and ``program``, the identity of the
    compiled program. A non-positive standard error or fewer than two ``dof`` is refused.
    """
    return _supplied_mediation_sensitivity_paths(
        False,
        treatment_mediator,
        mediator_outcome,
        treatment_outcome,
        labels,
        path=path,
        q=q,
        alpha=alpha,
        r2yz_extreme=r2yz_extreme,
        temporal=temporal,
        target_source=target_source,
        execution=execution,
    )


def _supplied_mediation_sensitivity_paths(
    prepare_only: bool,
    /,
    treatment_mediator: Sequence[tuple[float, float, float]],
    mediator_outcome: Sequence[tuple[float, float, float]],
    treatment_outcome: Sequence[tuple[float, float, float]],
    labels: Sequence[str],
    *,
    path: str = "indirect",
    q: float = 1.0,
    alpha: float = 0.05,
    r2yz_extreme: float = 1.0,
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        "mediation_paths",
        _sensitivity_supplied_mediation_paths_compiled(
            [(float(e), float(s), float(d)) for e, s, d in treatment_mediator],
            [(float(e), float(s), float(d)) for e, s, d in mediator_outcome],
            [(float(e), float(s), float(d)) for e, s, d in treatment_outcome],
            [str(label) for label in labels],
            path=path,
            q=float(q),
            alpha=float(alpha),
            r2yz_extreme=float(r2yz_extreme),
            temporal=temporal,
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def amplify(gamma: float, lam: float) -> float | None:
    """Return the outcome effect an unobserved covariate needs to produce bias ``gamma``.

    The covariate has treatment effect ``lam``; the result is the outcome effect ``Delta`` it needs
    (Rosenbaum and Silber 2009), and ``None`` when ``lam <= gamma``."""
    return _sensitivity_amplify(float(gamma), float(lam))


def mediation_sensitivity(
    data: Mapping[str, Any],
    *,
    treatment: str,
    mediator: str,
    outcome: str,
    covariates: Sequence[str] = (),
    target_source: str | None = None,
) -> SensitivityResult:
    """Indirect effect as a function of the mediator-outcome error correlation ``rho``
    (Imai, Keele and Yamamoto 2010); the break-even ``rho`` explains it away.

    Deprecated: this direct path runs without the causal compiler. Prepare the study with an
    ``ant.MediationEffect`` query and call :func:`sensitivity_range` with ``"mediation"``; the
    range reports the break-even ``rho`` and the indirect effect as a function of ``rho`` from the
    same working model.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.mediation_sensitivity",
        'antecedent.validation.sensitivity_range(study, "mediation") on an ant.MediationEffect study',
    )
    return _sensitivity(
        "mediation",
        _sensitivity_mediation(
            _column(data, treatment),
            _column(data, mediator),
            _column(data, outcome),
            [_column(data, c) for c in covariates],
            target_source=target_source,
        ),
    )


def target_refutation_plan(
    family: str,
    *,
    temporal: bool = False,
    bayesian: bool = False,
    suite: str = "full",
) -> tuple[str, ...]:
    """The target-native refuter catalogue of a target family in one quadrant.

    ``family`` is ``scalar_average_effect``, ``conditional_effect``, ``response_derivative``,
    ``temporal_effect``, ``mediation``, ``world_valued``, ``joint_contrast`` or ``attribution``; ``suite`` is
    ``cheap``, ``placebo`` or ``full``.
    """
    wire = json.loads(
        _target_refutation_plan(family, temporal=temporal, bayesian=bayesian, suite=suite)
    )
    return tuple(str(k) for k in wire["refuters"])


def derivative_consistency(
    response: Callable[[float], float],
    points: Sequence[float],
    reported: Sequence[float],
    *,
    step: float = 1e-2,
    tolerance: float = 1e-4,
) -> TargetCheck:
    """Reported derivatives against Richardson-extrapolated central differences of the
    fitted ``response`` callable."""
    _deprecation.direct_path_deprecated(
        "antecedent.validation.derivative_consistency",
        "antecedent.PreparedAnalysis.refute_target(checks=TargetRefutationSpec(...))",
    )
    wire = json.loads(
        _target_derivative_consistency(
            response,
            _float_input(points),
            _float_input(reported),
            step=step,
            tolerance=tolerance,
        )
    )
    return TargetCheck._from_wire(wire["report"])


def local_linearity(
    response: Callable[[float], float],
    points: Sequence[float],
    *,
    step: float = 1e-1,
    tolerance: float = 0.1,
    slope_floor: float = 1e-12,
) -> TargetCheck:
    """How far the fitted ``response`` bends over ``step`` relative to its slope."""
    _deprecation.direct_path_deprecated(
        "antecedent.validation.local_linearity",
        "antecedent.PreparedAnalysis.refute_target(checks=TargetRefutationSpec(...))",
    )
    wire = json.loads(
        _target_local_linearity(
            response,
            _float_input(points),
            step=step,
            tolerance=tolerance,
            slope_floor=slope_floor,
        )
    )
    return TargetCheck._from_wire(wire["report"])


def _rows(draws: Any) -> NDArray[np.float64] | list[list[float]]:
    if type(draws) is np.ndarray and draws.ndim == 2 and draws.dtype == np.float64:
        return draws.copy(order="C")
    return [[float(v) for v in row] for row in draws]


def prior_sensitivity_target(
    labels: Sequence[str],
    baseline: Any,
    alternatives: Mapping[str, Any],
    *,
    tolerance: float = 0.5,
    family: str = "world_valued",
    temporal: bool = False,
) -> TargetCheck:
    """Shift of the posterior of the whole target vector under alternative priors, in
    baseline posterior standard deviations (draws are ``draws x coordinates``)."""
    _deprecation.direct_path_deprecated(
        "antecedent.validation.prior_sensitivity_target",
        "antecedent.validation.refute_target(study, checks=TargetRefutationSpec(suite='cheap', "
        "prior_scale_factors=...)) on a Bayesian study, which refits it under each prior; for "
        "draws computed outside the library, "
        "antecedent.validation.supplied_prior_sensitivity_target",
    )
    wire = json.loads(
        _target_prior_sensitivity(
            [str(label) for label in labels],
            _rows(baseline),
            [(str(name), _rows(draws)) for name, draws in alternatives.items()],
            tolerance=tolerance,
            family=family,
            temporal=temporal,
        )
    )
    return TargetCheck._from_wire(wire["report"])


def posterior_predictive_target(
    labels: Sequence[str],
    observed: Sequence[float],
    draws: Any,
    replicated: Any,
    *,
    alpha: float = 0.05,
    family: str = "world_valued",
    temporal: bool = False,
) -> TargetCheck:
    """Compare the observed target with targets recomputed from posterior replicates.

    The tail fraction is estimated from the supplied draws; zero means no exceedances
    were observed. The alpha threshold is a diagnostic convention, not a calibrated
    frequentist significance test, and the finite-draw uncertainty is not reported.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.validation.posterior_predictive_target",
        "antecedent.PreparedAnalysis.refute_target(checks=TargetRefutationSpec(...)) on a "
        "Bayesian study; for draws and replicated targets computed outside the library, "
        "antecedent.validation.supplied_posterior_predictive_target",
    )
    wire = json.loads(
        _target_posterior_predictive(
            [str(label) for label in labels],
            _float_input(observed),
            _rows(draws),
            _rows(replicated),
            alpha=alpha,
            family=family,
            temporal=temporal,
        )
    )
    return TargetCheck._from_wire(wire["report"])


def supplied_prior_sensitivity_target(
    labels: Sequence[str],
    baseline: Any,
    alternatives: Mapping[str, Any],
    *,
    tolerance: float = 0.5,
    family: str = "world_valued",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> TargetCheck:
    """Shift of a posterior computed outside the library under alternative priors.

    The arguments and the check are those of :func:`prior_sensitivity_target` (draws are
    ``draws x coordinates``), with the same numbers; ``program`` is the identity of the compiled
    program and ``measurement`` what the measurement records say about its unit. For a Bayesian
    study the library fits, :func:`refute_target` refits it under each prior instead.
    """
    return _supplied_prior_sensitivity_target(
        False,
        labels,
        baseline,
        alternatives,
        tolerance=tolerance,
        family=family,
        temporal=temporal,
        target_source=target_source,
        execution=execution,
    )


def _supplied_prior_sensitivity_target(
    prepare_only: bool,
    /,
    labels: Sequence[str],
    baseline: Any,
    alternatives: Mapping[str, Any],
    *,
    tolerance: float = 0.5,
    family: str = "world_valued",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        None,
        _target_supplied_prior_sensitivity_compiled(
            [str(label) for label in labels],
            _rows(baseline),
            [(str(name), _rows(draws)) for name, draws in alternatives.items()],
            tolerance=float(tolerance),
            family=family,
            temporal=temporal,
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


def supplied_posterior_predictive_target(
    labels: Sequence[str],
    observed: Sequence[float],
    draws: Any,
    replicated: Any,
    *,
    alpha: float = 0.05,
    family: str = "world_valued",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> TargetCheck:
    """Compare an observed target with targets replicated from supplied posterior draws.

    The check runs through a compiled program. The arguments and the check are those of
    :func:`posterior_predictive_target`, with the same numbers, the same diagnostic reading of
    the tail fraction and the same absence of calibration; ``program`` is the identity of the
    compiled program and ``measurement`` what the measurement records say about its unit. For a
    Bayesian study the library fits, :func:`refute_target` recomputes the replicates instead.
    """
    return _supplied_posterior_predictive_target(
        False,
        labels,
        observed,
        draws,
        replicated,
        alpha=alpha,
        family=family,
        temporal=temporal,
        target_source=target_source,
        execution=execution,
    )


def _supplied_posterior_predictive_target(
    prepare_only: bool,
    /,
    labels: Sequence[str],
    observed: Sequence[float],
    draws: Any,
    replicated: Any,
    *,
    alpha: float = 0.05,
    family: str = "world_valued",
    temporal: bool = False,
    target_source: str | None = None,
    execution: Execution | None = None,
) -> Any:
    return _sensitivity_output(
        execution,
        None,
        _target_supplied_posterior_predictive_compiled(
            [str(label) for label in labels],
            _float_input(observed),
            _rows(draws),
            _rows(replicated),
            alpha=float(alpha),
            family=family,
            temporal=temporal,
            target_source=target_source,
            prepare_only=prepare_only,
            **native_controls(execution, seed="seed", threads="threads"),
        ),
    )


_PREPARABLE: dict[Callable[..., Any], Callable[..., PreparedSensitivity[Any]]] = {
    matched_design_sensitivity: _matched_design_sensitivity,
    supplied_evalue: _supplied_evalue,
    supplied_evalue_vector: _supplied_evalue_vector,
    supplied_evalue_posterior: _supplied_evalue_posterior,
    supplied_omitted_variable_bias: _supplied_omitted_variable_bias,
    supplied_omitted_variable_bias_vector: _supplied_omitted_variable_bias_vector,
    supplied_omitted_variable_bias_posterior: _supplied_omitted_variable_bias_posterior,
    supplied_msm_parameter_sensitivity: _supplied_msm_parameter_sensitivity,
    supplied_mediation_sensitivity_posterior: _supplied_mediation_sensitivity_posterior,
    supplied_mediation_sensitivity_vector: _supplied_mediation_sensitivity_vector,
    supplied_mediation_sensitivity_paths: _supplied_mediation_sensitivity_paths,
    supplied_prior_sensitivity_target: _supplied_prior_sensitivity_target,
    supplied_posterior_predictive_target: _supplied_posterior_predictive_target,
}


def prepare(
    operation: Callable[_Args, _Report], /, *args: _Args.args, **kwargs: _Args.kwargs
) -> PreparedSensitivity[_Report]:
    """Compile matched-design or supplied-evidence sensitivity without evaluating it.

    Pass the function and its usual arguments, for example
    ``validation.prepare(validation.supplied_evalue, 2.0)``. Call ``run()`` on the
    returned handle. The operation must be ``matched_design_sensitivity`` or a
    ``supplied_*`` function from this module.
    """
    for supported, builder in _PREPARABLE.items():
        if operation is supported:
            execution = kwargs.get("execution")
            if execution is not None and not isinstance(execution, Execution):
                raise CausalTypeError("execution must be an antecedent.Execution")
            policy = resolve_execution(execution)
            return policy._call(builder, True, *args, **kwargs)
    raise CausalTypeError(
        "prepare requires a matched-design or supplied-evidence sensitivity operation"
    )


__all__ = [
    "PreparedSensitivity",
    "prepare",
    "AssumptionRange",
    "OvbBenchmark",
    "OvbContour",
    "OvbPoint",
    "OvbProfile",
    "LocalPriorSensitivity",
    "LocalPriorSensitivityPoint",
    "RangePoint",
    "RefutationTarget",
    "RefuterRefusal",
    "SensitivityResult",
    "TargetCheck",
    "TargetRefutation",
    "TargetRefutationSpec",
    "refute_target",
    "retained_omitted_variable_bias_profile",
    "amplify",
    "derivative_consistency",
    "evalue",
    "evalue_posterior",
    "evalue_vector",
    "local_prior_sensitivity",
    "local_linearity",
    "matched_design_sensitivity",
    "matched_sets_sensitivity",
    "mediation_path_sensitivity",
    "mediation_sensitivity",
    "mediation_sensitivity_posterior",
    "mediation_sensitivity_vector",
    "msm_parameter_sensitivity",
    "msm_parameter_sensitivity_refit",
    "omitted_variable_bias",
    "omitted_variable_bias_contour",
    "omitted_variable_bias_from_data",
    "omitted_variable_bias_posterior",
    "omitted_variable_bias_profile",
    "omitted_variable_bias_vector",
    "posterior_predictive_target",
    "prior_sensitivity_target",
    "rosenbaum_bounds",
    "rosenbaum_bounds_vector",
    "sensitivity_range",
    "sensitivity_vector_range",
    "supplied_evalue",
    "supplied_evalue_posterior",
    "supplied_evalue_vector",
    "supplied_mediation_sensitivity_paths",
    "supplied_mediation_sensitivity_posterior",
    "supplied_mediation_sensitivity_vector",
    "supplied_msm_parameter_sensitivity",
    "supplied_omitted_variable_bias",
    "supplied_omitted_variable_bias_posterior",
    "supplied_omitted_variable_bias_vector",
    "supplied_posterior_predictive_target",
    "supplied_prior_sensitivity_target",
    "target_refutation_plan",
    "validate_environment_holdout",
    "validate_pcmci_alpha_sensitivity",
    "validate_pcmci_block_bootstrap",
    "validate_pcmci_ci_sensitivity",
    "validate_pcmci_false_positive",
    "validate_pcmci_lag_sensitivity",
    "validate_pcmci_plus_orientation",
    "validate_regime_stability",
    "validate_synthetic_null_calibration",
    "validator",
]
