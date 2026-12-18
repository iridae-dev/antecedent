"""Supply observations or sufficient statistics for a posterior point calculation.

For example, prepare(NormalMean([1., 2., 4.], "refresh"), scale=2.).run()
returns the posterior mean under the independent normal prior. For a finite
law the scale parameter denotes the symmetric Dirichlet concentration.
Namespaces identify the scientific route, including support and refusals.
No interval, posterior draws or model-selection claim is implied.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple, TypeAlias

from . import _native
from ._prepared_request import PreparedRequest
from .errors import CausalTypeError
from .execution import Execution, resolve_execution
from .msm_sensitivity import MsmStratum

_Scalar = Literal["refresh", "constancy", "scenario_covariance"]
_Finite = Literal[
    "decision",
    "functional_inverse",
    "finite_action_inverse",
    "binary_recovery",
    "chain_recovery",
    "multi_source",
    "two_step_temporal",
    "admg_conditional",
    "initial_state",
    "msm",
]
_Columns = Sequence[tuple[str, Sequence[float]]]


class NormalMean(NamedTuple):
    """Observations of a normal mean, with the scalar route that reads them."""

    values: Sequence[float]
    namespace: _Scalar


class KnownVariance(NamedTuple):
    """A point estimate with its known sampling variance, with the scalar route that reads it."""

    point: float
    variance: float
    namespace: _Scalar


class CovarianceEntries(NamedTuple):
    """Covariance entries with their sampling variances."""

    entries: Sequence[float]
    sampling_variances: Sequence[float]


class DirichletMean(NamedTuple):
    """Category weights for a finite-law posterior mean, with the finite route that reads them."""

    weights: Sequence[float]
    namespace: _Finite


class DirichletSupported(NamedTuple):
    """Update within the declared support, preserving structural zeros."""

    probabilities: Sequence[float]
    namespace: _Finite


class LocalQuadratic(NamedTuple):
    """Dose and outcome observations for a local quadratic fit at one dose and bandwidth."""

    dose: Sequence[float]
    outcome: Sequence[float]
    at: float
    bandwidth: float
    namespace: Literal["quadratic_dose", "dose_grid"]


class ScoreContrast(NamedTuple):
    """Control and treated score values contrasted under a score route."""

    control: Sequence[float]
    treated: Sequence[float]
    namespace: Literal[
        "penalized", "clustered", "batch_retarget", "learned_continuous", "smoothed_dose"
    ]


class LearnedContinuous(NamedTuple):
    """Scores of a learned continuous treatment."""

    scores: Sequence[float]


class SmoothedDose(NamedTuple):
    """Dose grids of a smoothed dose-response contrast."""

    grids: Sequence[Sequence[float]]


class DesignSummary(NamedTuple):
    """OLS sufficient statistics, with a row-major Gram matrix."""

    n_rows: int
    first_treatment: int
    gram: Sequence[float]
    xty: Sequence[float]
    rss: float


class LatentClass(NamedTuple):
    """The design summaries of a latent-class mixture, one per class."""

    designs: Sequence[DesignSummary]


class MediationCoefficients(NamedTuple):
    """The mediator and outcome design summaries of a mediation analysis."""

    mediator: DesignSummary
    outcome: DesignSummary


class MarginalStructuralModel(NamedTuple):
    """The strata of a marginal structural model."""

    strata: Sequence[MsmStratum]


class MechanismCoefficients(NamedTuple):
    """Population summary with (name, unit) parents in design order."""

    label: str
    node: str
    node_unit: str
    parents: Sequence[tuple[str, str]]
    protocol_id: str
    n: int
    xtx: Sequence[float]
    xty: Sequence[float]
    yty: float


class Treatment(NamedTuple):
    """One named treatment with its values, adjustment set and row snapshot."""

    name: str
    values: Sequence[float]
    adjustment_set: Sequence[str]
    row_snapshot: str


class VectorTreatment(NamedTuple):
    """An outcome with a vector of treatments, over one row snapshot."""

    outcome: Sequence[float]
    row_snapshot: str
    adjustment: _Columns
    treatments: Sequence[Treatment]


class CategoricalTreatment(NamedTuple):
    """An outcome with a categorical treatment, over one row snapshot."""

    outcome: Sequence[float]
    row_snapshot: str
    adjustment: _Columns
    levels: Sequence[str]
    declared_levels: Sequence[str]
    ordered: bool
    reference: str
    min_level_rows: int = 1
    pairwise: Sequence[tuple[str, str]] = ()
    monotonicity: Literal["non_decreasing", "non_increasing"] | None = None
    covariance: Literal["model_based", "hc0", "hc1", "hc2", "hc3"] = "model_based"


Declaration: TypeAlias = (
    NormalMean
    | KnownVariance
    | CovarianceEntries
    | DirichletMean
    | DirichletSupported
    | LocalQuadratic
    | ScoreContrast
    | LearnedContinuous
    | SmoothedDose
    | LatentClass
    | MediationCoefficients
    | MarginalStructuralModel
    | MechanismCoefficients
    | VectorTreatment
    | CategoricalTreatment
)
Point: TypeAlias = float | list[float] | tuple[float, float] | tuple[list[float], list[float]]

_KINDS: dict[type, str] = {
    NormalMean: "normal_mean",
    KnownVariance: "known_variance",
    CovarianceEntries: "covariance_entries",
    DirichletMean: "dirichlet_mean",
    DirichletSupported: "dirichlet_supported",
    LocalQuadratic: "local_quadratic",
    ScoreContrast: "score_contrast",
    LearnedContinuous: "learned_continuous",
    SmoothedDose: "smoothed_dose",
    LatentClass: "latent_class",
    MediationCoefficients: "mediation_coefficients",
    MarginalStructuralModel: "marginal_structural_model",
    MechanismCoefficients: "mechanism_coefficients",
    VectorTreatment: "vector_treatment",
    CategoricalTreatment: "categorical_treatment",
}


def prepare(
    declaration: Declaration, *, scale: float, execution: Execution | None = None
) -> PreparedRequest[Point]:
    """Own a snapshot of the declaration and lower it without computing the mean."""
    kind = _KINDS.get(type(declaration))
    if kind is None:
        raise CausalTypeError("expected a posterior point declaration")
    if isinstance(scale, bool):
        raise CausalTypeError("scale must be a real number")
    inputs: object = declaration
    if isinstance(declaration, MarginalStructuralModel):
        if not all(isinstance(s, MsmStratum) for s in declaration.strata):
            raise CausalTypeError("expected MSM strata")
        inputs = [s._wire() for s in declaration.strata]
    elif isinstance(declaration, (LearnedContinuous, SmoothedDose, LatentClass)):
        inputs = declaration[0]
    policy = resolve_execution(execution)
    native = policy._call(_native.posterior_point_prepare, kind, inputs, scale)
    return PreparedRequest(native.run, lambda value: value, policy)
