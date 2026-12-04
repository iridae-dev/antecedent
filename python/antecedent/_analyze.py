"""One-call analyze: prepare then estimate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, cast, overload

from . import _retained
from ._api import attach_refusal_report, describe_refusal
from ._temporal_design import TemporalDesignQuery
from .descriptive import Association
from .errors import CausalError
from .experiment import ComplierEffect, RandomizedEffect, SwitchbackEffect, TreatmentOnTreated
from .extensibility import ProviderQuery
from .extensibility import providers as _providers
from .fallback import AnalysisWithFallback
from .graph import (
    Admg,
    Cpdag,
    Dag,
    Pag,
    TemporalAdmg,
    TemporalCpdag,
    TemporalDag,
    TemporalPag,
    TieredBackground,
)
from .ids import Estimator, Identifier, Latency, Refute
from .inference import Bayesian, ClassPrior, Frequentist
from .interference import InterferenceQuery
from .intervention_programs import PolicyProgramValue
from .missing import MissingPolicy
from .policy import ConditionalDoseResponse, MultiActionPolicyValue, PolicyValue
from .quasi import (
    AugmentedPanelDiD,
    CovariateAdjustedDiD,
    FuzzyRegressionDiscontinuity,
    IvBounds,
    PanelDifferenceInDifferences,
    PeriodHistoryMatch,
    RegressionKink,
    SharpRegressionDiscontinuity,
    StaggeredAdoption,
    StaggeredRollout,
    SyntheticControl,
    SyntheticDifferenceInDifferences,
)
from .query import (
    AnomalyAttribution,
    AverageDerivative,
    AverageEffect,
    ChangeAttribution,
    ConditionalEffect,
    Counterfactual,
    DirectionalDerivative,
    Elasticity,
    InterventionalDistribution,
    InterventionResponse,
    MediationEffect,
    NestedCounterfactual,
    PathSpecificEffect,
    PointDerivative,
    PulseEffect,
    ResponseCurve,
    ResponseJacobian,
    SemiElasticity,
    SustainedEffect,
    TemporalConditionalPulse,
    TemporalConditionalSustained,
    TemporalMediationEffect,
)
from .regimes import LongitudinalRegime, SequentialContrast
from .repair import StudyCandidate
from .results import Analysis, ProviderAnalysisResult
from .survival import CompetingRisksOutcome, SurvivalOutcome
from .transport import Transport, TransportInference
from .transport._impl.trial import _TransportLimits
from .transport.advanced import TransportQuery


class EstimatorConfigLike(Protocol):
    """A typed estimator config from :mod:`antecedent.estimators`."""

    @property
    def estimator_id(self) -> str: ...

    def _wire(self) -> dict[str, Any] | None: ...


@overload
def analyze(
    data: Mapping[str, Any] | Any | Sequence[Mapping[str, Any] | Any],
    *,
    query: (
        AverageEffect
        | ProviderQuery
        | RandomizedEffect
        | ComplierEffect
        | TreatmentOnTreated
        | SwitchbackEffect
        | PolicyValue
        | ConditionalDoseResponse
        | MultiActionPolicyValue
        | PanelDifferenceInDifferences
        | AugmentedPanelDiD
        | StaggeredAdoption
        | SyntheticControl
        | SyntheticDifferenceInDifferences
        | StaggeredRollout
        | CovariateAdjustedDiD
        | FuzzyRegressionDiscontinuity
        | RegressionKink
        | SharpRegressionDiscontinuity
        | SurvivalOutcome
        | CompetingRisksOutcome
        | PulseEffect
        | SustainedEffect
        | TemporalConditionalPulse
        | TemporalConditionalSustained
        | InterventionalDistribution
        | PathSpecificEffect
        | ConditionalEffect
        | MediationEffect
        | NestedCounterfactual
        | Counterfactual
        | TemporalMediationEffect
        | ResponseCurve
        | AverageDerivative
        | PointDerivative
        | Elasticity
        | SemiElasticity
        | DirectionalDerivative
        | ResponseJacobian
        | InterventionResponse
        | TransportQuery
        | Transport
        | InterferenceQuery
        | LongitudinalRegime
        | SequentialContrast
        | PeriodHistoryMatch
        | IvBounds
        | Association
        | AnomalyAttribution
        | ChangeAttribution
        | TemporalDesignQuery
    ),
    graph: (
        Dag
        | Cpdag
        | Pag
        | Admg
        | TemporalDag
        | TemporalCpdag
        | TemporalPag
        | TemporalAdmg
        | TieredBackground
        | Sequence[tuple[str, str]]
        | Sequence[tuple[str, int, str, int]]
        | None
    ) = None,
    discovery: Any | None = None,
    imputations: Sequence[Any] | None = None,
    inference: Frequentist | Bayesian | TransportInference | None = None,
    identifier: str | Identifier | None = None,
    estimator: str | Estimator | EstimatorConfigLike | None = None,
    learners: Any = None,
    refute: bool | Refute | Literal["full", "placebo", "none", "cheap"] | None = None,
    validators: Sequence[Any] | None = None,
    accept_discovered: bool = True,
    seed: int = 1,
    bootstrap: int | None = None,
    threads: int | None = None,
    regimes: Sequence[int] | None = None,
    population_registry: Any | None = None,
    estimator_config: Mapping[str, Any] | None = None,
    latency: Latency | Literal["interactive", "standard", "report"] | None = None,
    cancel: Any | None = None,
    on_progress: Any | None = None,
    on_stage: Any | None = None,
    provider: Any | None = None,
    controls: _TransportLimits | None = None,
    return_posterior_artifact: bool = False,
    class_prior: ClassPrior | None = None,
    max_completions: int | None = None,
    participant: str | None = None,
    missing: str | MissingPolicy | None = None,
    outcome_units: str | None = None,
    dose_units: str | None = None,
    quantity_population: str = "target",
    quantity_transform: str = "identity",
    sampling_design: Literal[
        "independent_subject_trajectories", "clustered_panel", "dependent_time_series"
    ]
    | None = None,
    on_refusal: Literal["raise"] = "raise",
    evidence_candidates: None = None,
) -> Analysis: ...


@overload
def analyze(
    data: Mapping[str, Any] | Any | Sequence[Mapping[str, Any] | Any],
    *,
    query: (
        AverageEffect
        | ProviderQuery
        | RandomizedEffect
        | ComplierEffect
        | TreatmentOnTreated
        | SwitchbackEffect
        | PolicyValue
        | ConditionalDoseResponse
        | MultiActionPolicyValue
        | PanelDifferenceInDifferences
        | AugmentedPanelDiD
        | StaggeredAdoption
        | SyntheticControl
        | SyntheticDifferenceInDifferences
        | StaggeredRollout
        | CovariateAdjustedDiD
        | FuzzyRegressionDiscontinuity
        | RegressionKink
        | SharpRegressionDiscontinuity
        | SurvivalOutcome
        | CompetingRisksOutcome
        | PulseEffect
        | SustainedEffect
        | TemporalConditionalPulse
        | TemporalConditionalSustained
        | InterventionalDistribution
        | PathSpecificEffect
        | ConditionalEffect
        | MediationEffect
        | NestedCounterfactual
        | Counterfactual
        | TemporalMediationEffect
        | ResponseCurve
        | AverageDerivative
        | PointDerivative
        | Elasticity
        | SemiElasticity
        | DirectionalDerivative
        | ResponseJacobian
        | InterventionResponse
        | TransportQuery
        | Transport
        | InterferenceQuery
        | LongitudinalRegime
        | SequentialContrast
        | PeriodHistoryMatch
        | IvBounds
        | Association
        | AnomalyAttribution
        | ChangeAttribution
        | TemporalDesignQuery
    ),
    graph: (
        Dag
        | Cpdag
        | Pag
        | Admg
        | TemporalDag
        | TemporalCpdag
        | TemporalPag
        | TemporalAdmg
        | TieredBackground
        | Sequence[tuple[str, str]]
        | Sequence[tuple[str, int, str, int]]
        | None
    ) = None,
    discovery: Any | None = None,
    imputations: Sequence[Any] | None = None,
    inference: Frequentist | Bayesian | TransportInference | None = None,
    identifier: str | Identifier | None = None,
    estimator: str | Estimator | EstimatorConfigLike | None = None,
    learners: Any = None,
    refute: bool | Refute | Literal["full", "placebo", "none", "cheap"] | None = None,
    validators: Sequence[Any] | None = None,
    accept_discovered: bool = True,
    seed: int = 1,
    bootstrap: int | None = None,
    threads: int | None = None,
    regimes: Sequence[int] | None = None,
    population_registry: Any | None = None,
    estimator_config: Mapping[str, Any] | None = None,
    latency: Latency | Literal["interactive", "standard", "report"] | None = None,
    cancel: Any | None = None,
    on_progress: Any | None = None,
    on_stage: Any | None = None,
    provider: Any | None = None,
    controls: _TransportLimits | None = None,
    return_posterior_artifact: bool = False,
    class_prior: ClassPrior | None = None,
    max_completions: int | None = None,
    participant: str | None = None,
    missing: str | MissingPolicy | None = None,
    outcome_units: str | None = None,
    dose_units: str | None = None,
    quantity_population: str = "target",
    quantity_transform: str = "identity",
    sampling_design: Literal[
        "independent_subject_trajectories", "clustered_panel", "dependent_time_series"
    ]
    | None = None,
    on_refusal: Literal["describe"],
    evidence_candidates: Sequence[StudyCandidate] | None = None,
) -> Analysis | AnalysisWithFallback: ...


@describe_refusal
def analyze(
    data: Mapping[str, Any] | Any | Sequence[Mapping[str, Any] | Any],
    *,
    query: (
        AverageEffect
        | ProviderQuery
        | RandomizedEffect
        | ComplierEffect
        | TreatmentOnTreated
        | SwitchbackEffect
        | PolicyValue
        | ConditionalDoseResponse
        | MultiActionPolicyValue
        | PanelDifferenceInDifferences
        | AugmentedPanelDiD
        | StaggeredAdoption
        | SyntheticControl
        | SyntheticDifferenceInDifferences
        | StaggeredRollout
        | CovariateAdjustedDiD
        | FuzzyRegressionDiscontinuity
        | RegressionKink
        | SharpRegressionDiscontinuity
        | SurvivalOutcome
        | CompetingRisksOutcome
        | PulseEffect
        | SustainedEffect
        | TemporalConditionalPulse
        | TemporalConditionalSustained
        | InterventionalDistribution
        | PathSpecificEffect
        | ConditionalEffect
        | MediationEffect
        | NestedCounterfactual
        | Counterfactual
        | TemporalMediationEffect
        | ResponseCurve
        | AverageDerivative
        | PointDerivative
        | Elasticity
        | SemiElasticity
        | DirectionalDerivative
        | ResponseJacobian
        | InterventionResponse
        | TransportQuery
        | Transport
        | InterferenceQuery
        | LongitudinalRegime
        | SequentialContrast
        | PeriodHistoryMatch
        | IvBounds
        | Association
        | AnomalyAttribution
        | ChangeAttribution
        | TemporalDesignQuery
    ),
    graph: (
        Dag
        | Cpdag
        | Pag
        | Admg
        | TemporalDag
        | TemporalCpdag
        | TemporalPag
        | TemporalAdmg
        | TieredBackground
        | Sequence[tuple[str, str]]
        | Sequence[tuple[str, int, str, int]]
        | None
    ) = None,
    discovery: Any | None = None,
    imputations: Sequence[Any] | None = None,
    inference: Frequentist | Bayesian | TransportInference | None = None,
    identifier: str | Identifier | None = None,
    estimator: str | Estimator | EstimatorConfigLike | None = None,
    learners: Any = None,
    refute: bool | Refute | Literal["full", "placebo", "none", "cheap"] | None = None,
    validators: Sequence[Any] | None = None,
    accept_discovered: bool = True,
    seed: int = 1,
    bootstrap: int | None = None,
    threads: int | None = None,
    regimes: Sequence[int] | None = None,
    population_registry: Any | None = None,
    estimator_config: Mapping[str, Any] | None = None,
    latency: Latency | Literal["interactive", "standard", "report"] | None = None,
    cancel: Any | None = None,
    on_progress: Any | None = None,
    on_stage: Any | None = None,
    provider: Any | None = None,
    controls: _TransportLimits | None = None,
    return_posterior_artifact: bool = False,
    class_prior: ClassPrior | None = None,
    max_completions: int | None = None,
    participant: str | None = None,
    missing: str | MissingPolicy | None = None,
    outcome_units: str | None = None,
    dose_units: str | None = None,
    quantity_population: str = "target",
    quantity_transform: str = "identity",
    sampling_design: Literal[
        "independent_subject_trajectories", "clustered_panel", "dependent_time_series"
    ]
    | None = None,
    on_refusal: Literal["raise", "describe"] = "raise",
    evidence_candidates: Sequence[StudyCandidate] | None = None,
) -> Analysis | AnalysisWithFallback:
    """Identify then estimate a causal effect.

    Runs the published interval once. The five-line second click reuses
    identification: ``result = analyze(...); estimate(rebind(result.study, data=new_data))``.
    A second ``analyze()`` still re-prepares.

    Parameters
    ----------
    data:
        Mapping of column name → 1-d float array, a pandas ``DataFrame``,
        an Arrow CDI / ``__arrow_c_stream__`` table (PyArrow, Polars, DuckDB),
        or an ``antecedent.data`` frame (``EventFrame`` / ``PanelFrame`` /
        ``MultiEnvFrame``). A path to a ``.parquet`` file, a directory of
        Parquet files, an Arrow IPC ``.arrow`` / ``.feather`` file or ``.arrows``
        stream, or a lazy handle from ``antecedent.data.from_parquet`` /
        ``from_arrow_ipc`` is read in bounded chunks, decoding only the columns
        the analysis needs. The library does not take a Polars or pandas
        dependency on the way out; tabular results speak Arrow.
        Arrow CDI / stream inputs may be borrowed without copying. Keep their
        exported buffers unchanged while a data or prepared handle retains them,
        including any writable NumPy aliases backing an Arrow array. Supply new
        buffers and call ``rebind(result.study, data=new_data)`` to bind other observations;
        ordinary mappings of NumPy columns are copied during ingest. Every retained copy is
        admitted against ``Execution(limits=ResourceLimits(memory_bytes=...))`` before it is made
        (``CausalResourceError`` when it cannot be funded) and stays charged until the retained
        table is dropped.
        For ``discovery=JPCMCIPlus(...)``, pass a sequence of environment frames
        or a ``MultiEnvFrame``.
    query:
        A typed query object. The graph-estimand queries live at the root:
        ``AverageEffect``, ``PulseEffect`` / ``SustainedEffect``,
        ``InterventionalDistribution``, ``PathSpecificEffect``, ``MediationEffect``,
        ``ConditionalEffect``, ``Counterfactual``, ``NestedCounterfactual``,
        ``TemporalMediationEffect``, the response family (``ResponseCurve`` /
        ``AverageDerivative`` / ...), ``AnomalyAttribution`` / ``ChangeAttribution``
        (on a ``Dag`` or edge list; GCM parametric / ``gcm.fit``), and
        ``InterferenceQuery`` (with its network and realized assignment).

        The specialized families are on their stage modules and carry their
        own design, so they take no ``graph=``:

        - ``experiment.RandomizedEffect`` / ``ComplierEffect`` / ``SwitchbackEffect``
          (randomized designs, CUPED, ANCOVA, factorial, multi-arm),
        - ``policy.PolicyValue`` / ``MultiActionPolicyValue`` / ``ConditionalDoseResponse``,
        - ``quasi.PanelDifferenceInDifferences`` / ``StaggeredAdoption`` /
          ``SyntheticControl`` / ``SyntheticDifferenceInDifferences`` /
          ``AugmentedPanelDiD`` / ``FuzzyRegressionDiscontinuity`` /
          ``SharpRegressionDiscontinuity`` / ``RegressionKink``,
        - ``survival.SurvivalOutcome`` / ``CompetingRisksOutcome``,
        - ``temporal_designs.TwoArmExcursion`` / ``MultiArmExcursion`` /
          ``FactorialExcursion`` / ``InterferenceExcursion`` / ``DoseExcursion`` /
          ``RegimeSurvivalContrast`` / ``ObservationalExcursion`` /
          ``ObservationalRegimeContrast`` (sequentially randomized unit-period designs, regime
          survival, the observational excursion and whole static regimes under time-varying
          confounding; ``result.temporal_design``),
        - ``regimes.LongitudinalRegime``.
        - ``regimes.SequentialContrast``, ``quasi.PeriodHistoryMatch`` and ``quasi.IvBounds``
          (an identified set; ``result.iv_bounds``).
        - ``descriptive.Association`` (a noncausal description of the observed law, picked by the
          declared selection rule; ``result.association``, ``result.answer.kind ==
          "associational"``; identification is not claimed and it ranks no action).

        Transport: ``transport.Transport`` (the compiler on an ``Admg``, with
        ``provider=`` / ``TransportInference`` / ``controls=``) and the supported
        ``transport.advanced.TransportQuery`` trial-IPW cell.
        ``extensibility.ProviderQuery`` dispatches ``data`` and its request mapping
        to a registered Python provider; its family-shaped output stays externally
        attested and is not translated into a native point or interval claim.

        ``analyze`` returns :data:`antecedent.Analysis`: consume
        ``result.answer`` / ``result.claim()``. ``as_point()`` / ``as_response()``
        narrow when the kind must be exact.
    graph:
        ``Dag`` / ``Cpdag`` / ``Pag`` / ``Admg`` / ``TemporalDag`` /
        ``TemporalCpdag`` / ``TemporalPag`` / ``TemporalAdmg``, or an edge list. Lagged edges
        ``(from, from_lag, to, to_lag)`` are required for temporal queries
        without ``discovery``. Incomplete ``Cpdag`` / ``TemporalCpdag`` /
        ``TemporalPag`` keep their class. Completing those graphs yourself is
        still the ``Dag`` / ``TemporalDag`` cell. ADMGs without bidirected
        edges coerce to DAGs; ADMGs with latents use general ID + functional
        effect. A ``TemporalAdmg`` serves ``PulseEffect`` / ``SustainedEffect`` /
        ``TemporalConditionalPulse`` / ``TemporalConditionalSustained`` over one series: the
        contrast is identified on the unrolled window of the template and evaluated on its
        lag-aligned window table, resampled in blocks of consecutive windows; it runs
        unsupported (``support_status`` ``"not_supported"``) and a window that holds a hedge is
        refused with the variables and periods that carry it.
    discovery:
        Static: ``PC`` / ``GES`` / ``LiNGAM`` / ``NOTEARS`` / ``FCI`` / ``RFCI``.
        Temporal: ``PCMCI`` / ``PCMCIPlus`` / ``LPCMCI`` / ``JPCMCIPlus`` / ``RPCMCI``.
        Graph-posterior cells also accept a constructed ``GraphPosterior``.
    imputations:
        Completed tables (completed series for ``DbnPosterior``), one per imputation of a
        measurement or missing-data model. With ``discovery=`` a posterior search
        (``ExactDagPosterior``, ``OrderMcmc``, ``StructureMcmc``, ``CiScreenedPosterior`` or
        ``DbnPosterior``), the search runs on every table, the equal-weight mixture of the
        posteriors is pooled in the engine, and the effect is mixed over it, so the data's
        uncertainty widens the structure uncertainty. Cannot be combined with ``graph=``.
        One-shot script convenience — discovery runs at compile time. For
        interactive / spreadsheet estimate clicks, discover once into
        :class:`antecedent.AcceptedGraph` (or hold a reviewed graph) and pass
        ``graph=`` with ``latency="interactive"`` instead. Combining
        ``discovery=`` with ``latency="interactive"`` raises
        :class:`CausalUnsupportedError`.
        Live discovery runs once and is accepted through its review gate
        (``accept_discovered=False`` raises ``ReviewRequired`` while anything is
        pending); ``RPCMCI`` uses ``regimes=`` or a regime-count policy, and ``JPCMCIPlus`` takes a
        ``MultiEnvFrame`` or a sequence of environment tables.
    participant:
        Optional name of a data column of participant (row-owner) labels, strings or whole
        numbers. The labels are read from the raw table, kept with their original rows and
        frozen in the prepared study: ``rebind`` refuses a table that holds other labels or
        other rows, and ``reprepare`` rebuilds them.
    missing:
        How rows with missing values are handled: a policy name (``"error"``,
        ``"complete_case"``, ``"inverse_probability"``, ``"balanced_panel"``,
        ``"available_case"``, ``"multiple_imputation"``) or an
        :class:`antecedent.missing.MissingPolicy`. Static adjustment routes (average,
        conditional, response, distribution and mediation) keep their complete-case selection
        by default and report the rows it dropped; they, the randomized routes and the
        single-series temporal routes execute multiple imputation with Rubin's-rules pooling
        (or a stacked posterior under Bayesian inference) when it is declared, pooling an
        answer with several coordinates jointly. Randomized, panel, temporal and NOTEARS
        routes refuse a missing value until a policy is declared, naming the first missing
        cell. A policy the route cell does not support is refused when the study is built.
        Every result carries ``missing_data``: the policy, the assumption it needs, the row
        accounting and, for multiple imputation, the pooled variance components, the joint
        pooling of the coordinates and the digest of the imputation's assumptions.
    latency:
        Optional compute tier (``interactive`` / ``standard`` / ``report``).
        The study builder maps it onto the omitted bootstrap / refute / draw
        budgets; an explicit ``bootstrap=`` / ``refute=`` is never rewritten.
        Interactive refuses inline ``discovery=`` (artifact-first UX).
    refute:
        ``False`` or a suite name (``"full"`` / ``"placebo"`` / ``"cheap"`` /
        ``"none"``) / :class:`antecedent.Refute` member. Leave unset (``None``)
        for the omitted-default suite the study builder applies (and downgrades
        on a cell that does not support it) — passing the literal ``True``
        raises ``TypeError`` (it carried no information beyond "unset" and was
        easy to confuse with an explicit choice). An omitted ``refute``
        resolves from the same omitted-default table for :func:`analyze`,
        :func:`antecedent.prepare` and the prepared-analysis constructor
        (``antecedent._native.omitted_defaults()``).
    cancel:
        Optional ``CancellationToken`` from ``antecedent.state``. Checked at the
        discovery boundary and honoured throughout identification and
        estimation; the retained study keeps it for later clicks.
    on_progress:
        Optional ``(fraction: float, stage: str) -> None`` callback, called
        through discovery, identification and estimation.
    on_stage:
        Optional ``(stage: str, payload: dict) -> None`` progressive stage
        callback (identify → estimate_point → uncertainty → validate). Routes
        that fit their point and uncertainty together, or mix identifications,
        have no such stages and refuse it
        (``reason=stage_stream_unavailable``).
    outcome_units:
        Declared outcome units for a response result. When supplied, populate
        ``result.quantities`` from the native response's variable, intervention,
        horizon and functional, using ``quantity_population`` and
        ``quantity_transform``. Unsupported response shapes refuse; units are
        never inferred or converted.
    dose_units:
        Optional physical dose-unit declaration, requiring ``outcome_units``.
        Retains a checked ``result.program_binding`` for later ``Contract.evaluate``.
        Without it, direct decision evaluation uses the original numeric intervention
        scale and makes no claim about physical dose units.
    on_refusal:
        What happens when the causal query is refused for want of identification
        (:class:`~antecedent.errors.EffectNotIdentified`). ``"raise"`` (default) raises the
        refusal, exactly as without the option. ``"describe"`` returns an
        :class:`antecedent.fallback.AnalysisWithFallback` instead: the unchanged refusal
        object beside a compiled associational result over the same outcome, treatment and
        adjustment variables (labelled noncausal, ``answer.kind == "associational"``, not an
        answer to the causal question, ranking no action) and the evidence that would resolve
        the refusal (obligations, next actions and, with ``evidence_candidates=``, a ranked
        plan). Each part is present or a typed :class:`~antecedent.fallback.FallbackUnavailable`.
        A query that succeeds returns the ordinary result. A search a budget stopped, a
        cancellation, a resource limit, an invalid argument and every data or estimation error
        are raised as they are.
    evidence_candidates:
        Studies the caller declares (``repair.StudyCandidate``; cost, timing, recruitment and
        sample size are the caller's) for ``on_refusal="describe"``: the evidence plan then
        ranks the options that would close the gap. Without ``on_refusal="describe"`` it is
        refused.
    return_posterior_artifact:
        When ``True`` and inference is Bayesian, attach full posterior draw
        bytes on ``result.posterior.artifact`` (for download / sequential-prior
        hydrate). Default ``False``: UI summaries only. A mixture over several
        identified completions has no single estimand to hydrate and refuses.
    """
    from .estimation import _PreparedEngine

    if on_refusal not in ("raise", "describe"):
        from .errors import CausalValueError

        raise CausalValueError("on_refusal must be 'raise' or 'describe'")
    if learners is not None:
        from .errors import CausalUnsupportedError
        from .execution import Execution
        from .outcomes import require_success
        from .prepared import analyze as study_analyze

        declined = []
        if bootstrap is not None:
            declined.append("bootstrap")
        if latency is not None:
            declined.append("latency")
        if controls is not None:
            declined.append("controls")
        if return_posterior_artifact:
            declined.append("return_posterior_artifact")
        if on_refusal != "raise":
            declined.append("on_refusal")
        if evidence_candidates is not None:
            declined.append("evidence_candidates")
        if declined:
            raise CausalUnsupportedError(
                "a learner study takes learners and estimator; "
                + ", ".join(declined)
                + " does not apply",
                reason_code="option_not_applicable",
            )
        # The legacy default ``accept_discovered=True`` names no pending review.
        # A discovery declaration is refused by the learner study.
        outcome = study_analyze(
            data,
            query=query,
            graph=graph,
            discovery=discovery,
            inference=inference,
            identifier=identifier,
            estimator=estimator,
            learners=learners,
            refute=refute,
            validators=validators,
            accept_discovered=False if discovery is None else accept_discovered,
            regimes=regimes,
            population_registry=population_registry,
            estimator_config=estimator_config,
            provider=provider,
            class_prior=class_prior,
            max_completions=max_completions,
            participant=participant,
            missing=missing,
            outcome_units=outcome_units,
            dose_units=dose_units,
            quantity_population=quantity_population,
            quantity_transform=quantity_transform,
            sampling_design=sampling_design,
            execution=Execution(
                seed=seed,
                threads=threads,
                cancel=cancel,
                on_progress=on_progress,
                on_stage=on_stage,
            ),
            imputations=imputations,
        )
        return require_success(outcome)
    if evidence_candidates is not None and on_refusal != "describe":
        from .errors import CausalUnsupportedError

        raise CausalUnsupportedError(
            "evidence_candidates rank the evidence plan of a descriptive fallback and apply "
            "only with on_refusal='describe'",
            reason_code="option_not_applicable",
        )

    if isinstance(query, ProviderQuery):
        if (
            any(
                value is not None
                for value in (
                    graph,
                    discovery,
                    inference,
                    identifier,
                    estimator,
                    refute,
                    validators,
                    bootstrap,
                    threads,
                    regimes,
                    population_registry,
                    estimator_config,
                    latency,
                    cancel,
                    on_progress,
                    on_stage,
                    provider,
                    controls,
                    class_prior,
                    max_completions,
                )
            )
            or participant is not None
            or missing is not None
            or on_refusal != "raise"
            or seed != 1
            or not accept_discovered
            or return_posterior_artifact
            or outcome_units is not None
            or quantity_population != "target"
            or quantity_transform != "identity"
        ):
            from .errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "ProviderQuery owns its request and execution; native graph, estimator, "
                "inference, validation, transport, and execution controls do not apply",
                reason_code="option_not_applicable",
            )
        if "data" in query.request:
            from .errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "ProviderQuery.request must not contain data; pass it as analyze(data, ...)",
                reason_code="invalid_argument",
            )
        registered = _providers.get(query.provider)
        request = {"data": data, **query.request}
        provider_result = _providers.execute(query.provider, request)
        return ProviderAnalysisResult(
            provider_name=query.provider,
            query_family=registered.spec.query_family,
            provider_result=provider_result,
            query=query,
        )

    if isinstance(query, PolicyProgramValue):
        from .errors import CausalUnsupportedError

        raise CausalUnsupportedError(
            "a policy-program question is posed through antecedent.prepare(...) and its "
            "retained handle, or answered once with intervention_programs.policy_value; "
            "analyze() returns identified-estimand results",
            reason_code="option_not_applicable",
        )

    if return_posterior_artifact:
        from .discovery import DbnPosterior, GraphPosterior
        from .errors import CausalUnsupportedError as _Unsupported

        if isinstance(discovery, (GraphPosterior, DbnPosterior)):
            raise _Unsupported(
                "return_posterior_artifact exports draws of one estimand under one structure; "
                "a graph-posterior mixture draws across structures, so its draws are not a "
                "transferable prior",
                reason_code="option_not_applicable",
            )

    if dose_units is not None:
        from .errors import CausalTypeError, CausalValueError

        if not isinstance(dose_units, str):
            raise CausalTypeError("dose_units must be a string")
        if not dose_units.strip() or len(dose_units.encode()) > 256 or outcome_units is None:
            raise CausalValueError(
                "dose_units must be non-empty, at most 256 bytes and requires outcome_units"
            )
        if not isinstance(query, ResponseCurve):
            raise CausalValueError("dose_units requires a static ResponseCurve query")

    if outcome_units is None and (
        quantity_population != "target" or quantity_transform != "identity"
    ):
        from .errors import CausalValueError

        raise CausalValueError(
            "quantity_population and quantity_transform require declared outcome_units"
        )

    if outcome_units is not None:
        from .errors import CausalTypeError, CausalValueError

        for name, value in (
            ("outcome_units", outcome_units),
            ("quantity_population", quantity_population),
            ("quantity_transform", quantity_transform),
        ):
            if not isinstance(value, str):
                raise CausalTypeError(f"{name} must be a string")
            if not value.strip():
                raise CausalValueError(f"{name} must be non-empty")

    try:
        prepared = _PreparedEngine.prepare(
            data,
            query=query,
            graph=graph,
            discovery=discovery,
            imputations=imputations,
            inference=inference,
            identifier=identifier,
            estimator=estimator,
            estimator_config=estimator_config,
            refute=refute,
            seed=seed,
            bootstrap=bootstrap,
            threads=threads,
            latency=latency,
            class_prior=class_prior,
            max_completions=max_completions,
            participant=participant,
            missing=missing,
            population_registry=population_registry,
            cancel=cancel,
            on_progress=on_progress,
            on_stage=on_stage,
            validators=validators,
            accept_discovered=accept_discovered,
            regimes=regimes,
            provider=provider,
            controls=controls,
            sampling_design=sampling_design,
            on_refusal="describe" if on_refusal == "describe" else "refuse",
            evidence_candidates=evidence_candidates,
        )
        result = prepared.estimate()
    except (CausalError, ValueError, TypeError) as error:
        if on_refusal != "describe":
            raise
        from . import fallback

        if not (isinstance(error, CausalError) and fallback.is_identification_refusal(error)):
            raise
        # The refusal is kept as it would have been raised: the report analyze attaches.
        call_kwargs: dict[str, Any] = {"query": query}
        if graph is not None:
            call_kwargs["graph"] = graph
        attach_refusal_report(analyze, (data,), call_kwargs, error)
        stage = getattr(error, "fallback", None)
        if stage is None:
            raise
        from ._names import table_names
        from .execution import Execution

        return fallback.from_native(
            error,
            stage,
            query=query,
            graph=graph,
            columns=table_names(data),
            execution=Execution(seed=seed, threads=threads),
        )
    if return_posterior_artifact:
        from .errors import CausalUnsupportedError as _Unsupported
        from .results import AnalysisResult
        from .results._report import copy_model

        if (
            not isinstance(result, AnalysisResult)
            or result.posterior is None
            or not isinstance(prepared, _PreparedEngine)
        ):
            raise _Unsupported(
                "return_posterior_artifact requires a scalar posterior",
                reason_code="option_not_applicable",
            )
        if result.structural_unidentified_mass is not None or result.structural_identified_set:
            raise _Unsupported(
                "return_posterior_artifact exports draws of one estimand for a later prior; "
                "this result mixes several identified completions, whose draws are not draws "
                "of a single estimand",
                reason_code="option_not_applicable",
            )
        result = copy_model(
            result,
            posterior=copy_model(result.posterior, artifact=prepared.export_artifact()),
        )
    if outcome_units is not None:
        from .errors import CausalUnsupportedError as _Unsupported
        from .results.response import CausalResponseView

        if not isinstance(result, CausalResponseView):
            raise _Unsupported(
                "outcome_units requires a response result with native scientific coordinates",
                reason_code="option_not_applicable",
            )
        from .results._report import copy_model

        result = copy_model(
            result,
            quantities=result.response_coordinates(
                outcome_units=outcome_units,
                population=quantity_population,
                transform=quantity_transform,
            ),
        )
        from . import artifacts
        from .results._execution import calibration_slot_of
        from .results._slots import ReasoningSlots

        # The descriptor-bearing body has a distinct sealed claim identity.
        # Project the native exported contract so view and portable claim agree.
        artifact = artifacts.loads(result.export(), retained_identity=_retained.ADMITTED)
        if artifact.contract is not None:
            slots = ReasoningSlots.from_result_section(
                artifact.contract,
                artifact.payload,
                answer=result.answer,
                calibration=calibration_slot_of(result),
            )
            result = copy_model(result, reasoning=slots, claim_id=slots.claim_id)
    if dose_units is not None:
        assert isinstance(result, CausalResponseView)
        assert outcome_units is not None
        from .program_claims import ProgramBinding
        from .results._report import copy_model

        result = copy_model(
            result,
            program_binding=ProgramBinding.from_response(
                result,
                outcome_units=outcome_units,
                dose_units=dose_units,
                population=quantity_population,
                transform=quantity_transform,
            ),
        )
    # This facade accepts only the legacy analysis query family.
    return cast(Analysis, result)
