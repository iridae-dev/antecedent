"""Design ranking: which study to run next, ranked on an explicit basis.

One entry point, :func:`rank_designs`, and one result, :class:`DesignRankingResult`, whose
``basis`` says what the order means:

* ``"identification"`` -- no decision declared: plans (:class:`Measurement`,
  :class:`Experiment`, :class:`Environment`, :class:`Sampling`) ranked by the probability that
  a query becomes identified under a :class:`StructurePrior`.
* ``"net_value"`` / ``"evsi"`` -- a :class:`DesignDecision` declared: studies
  (:class:`Candidate`) ranked by expected value of sample information, net of cost under a
  :class:`CostMap` (``"evsi"`` when no cost map is given). Identifiability is reported as a
  gate. The result exports a durable artifact that :func:`consume` replays::

    ranked = design.rank_designs(plans, prior=design.StructurePrior.uniform([True, False]))
    ranked = design.rank_designs(studies, decision=decision, signal=spec, cost_map=cost_map)
    print(ranked.explain())
    design.consume(ranked.export(), expected_identity=ranked.expectation())

* ``"structural_sufficiency_cost"`` -- :class:`StructuralCandidate` declarations, ordered
  by caller-declared sufficiency, cost units, budget and id. No score or probability is
  inferred. ``rank_structural`` remains a compatibility view of the same ranking.
* ``objective=`` -- :class:`GraphEntropy`, :class:`EffectWidth`, :class:`ModelDistinction`
  or :class:`DecisionRegret` selects an existing native scoring model and names its basis.
  Each entry retains the actual implemented functional and evaluation method.

:func:`evaluate_decision` scores one decision with a Python utility callback.

:func:`plan_experiment` (and the :mod:`antecedent.design.planning` module) plans the power,
sample size or minimum detectable effect of a randomized design; a plan's
``sampling_plan()`` / ``experiment_plan()`` carry its sample size into ``rank_designs``.
"""

from __future__ import annotations

from collections.abc import Callable as _Callable
from typing import Any as _Any
from typing import ParamSpec as _ParamSpec
from typing import overload as _overload

from .._native import DecisionEvaluation
from .._native import evaluate_decision_py as evaluate_decision
from ..errors import CausalTypeError as _CausalTypeError
from . import planning as planning
from ._declarations import (
    ARTIFACT_KIND,
    CALIBRATION,
    RESULT_LINK_ID,
    ActionUtility,
    BinomialSignal,
    Candidate,
    CandidateValue,
    ConsumedEntry,
    ConsumedRanking,
    CostMap,
    CostUnitsRefusal,
    DesignDecision,
    DesignRankingRefusal,
    DesignSearchReceipt,
    Expectation,
    ExternalLaw,
    ExternalSignal,
    GaussianMeanSignal,
    IntegrationReport,
    MonteCarlo,
    ProviderIdentity,
    RolloutResult,
    SignalProvider,
    SignalProviderRefusal,
    SignalSpec,
    SourceOverlapDiagnostics,
    SourceOverlapRefusal,
    StatePrior,
    consume,
    consume_rollout,
)
from .evidence import (
    ConfounderDecision,
    ConfounderPrior,
    EvidencePlan,
    EvidenceValue,
    OptionValue,
    PlanBasis,
    PlanOption,
    PlanOutcome,
    PlanRoute,
    PlanUnlocks,
    PreparedConfounderDecision,
    PreparedEvidencePlan,
    PreparedStudyRanking,
    RankedStudy,
    StudyRanking,
    StudyValue,
    UnverifiedRoute,
    UnverifiedStudy,
    _prepare_confounder,
    confounder_decision,
    consume_plan,
    evidence_plan,
    prepare_evidence_plan,
    prepare_study_ranking,
    rank_studies,
)
from .objectives import (
    DecisionRegret,
    DesignInformation,
    DesignObjective,
    EffectWidth,
    EnvironmentInformation,
    GraphEntropy,
    MeasurementColumn,
    ModelDistinction,
)
from .planning import PlanningResult, PreparedExperiment, plan_experiment
from .planning import planning_unit_support as planning_unit_support
from .plans import (
    DesignPlan,
    Environment,
    Experiment,
    Measurement,
    PreparedStructurePrior,
    Sampling,
    StructurePrior,
)
from .prior_signal import (
    CheckedPriorSignal,
    PreparedPriorSignal,
    PriorSignalSource,
    adapt_prior_to_signal,
)
from .prior_signal import prepare as _prepare_prior_signal
from .ranking import (
    Basis,
    ConstraintViolation,
    DesignRankingResult,
    GateEntry,
    IdentificationCandidate,
    IdentificationGate,
    ObjectiveCandidate,
    PreparedDesignRanking,
    RankingObligation,
    RankingPreview,
    evsi,
    prepare_ranking,
    preview_ranking,
    rank_designs,
)
from .structural import (
    StructuralCandidate,
    StructuralEntry,
    StructuralRanking,
    rank_structural,
)
from .winning_design import WinningDesign, project_winning_design

_P = _ParamSpec("_P")


@_overload
def prepare(
    operation: _Callable[_P, ConfounderDecision], /, *args: _P.args, **kwargs: _P.kwargs
) -> PreparedConfounderDecision: ...


@_overload
def prepare(
    operation: _Callable[_P, EvidencePlan], /, *args: _P.args, **kwargs: _P.kwargs
) -> PreparedEvidencePlan: ...


@_overload
def prepare(
    operation: _Callable[_P, DesignRankingResult], /, *args: _P.args, **kwargs: _P.kwargs
) -> PreparedDesignRanking: ...


@_overload
def prepare(
    operation: _Callable[_P, StructurePrior], /, *args: _P.args, **kwargs: _P.kwargs
) -> PreparedStructurePrior: ...


@_overload
def prepare(
    operation: _Callable[_P, StudyRanking], /, *args: _P.args, **kwargs: _P.kwargs
) -> PreparedStudyRanking: ...


@_overload
def prepare(
    operation: _Callable[_P, PlanningResult], /, *args: _P.args, **kwargs: _P.kwargs
) -> PreparedExperiment: ...


@_overload
def prepare(
    operation: _Callable[_P, CheckedPriorSignal], /, *args: _P.args, **kwargs: _P.kwargs
) -> PreparedPriorSignal: ...


def prepare(
    operation: _Callable[..., object], /, *args: _Any, **kwargs: _Any
) -> (
    PreparedConfounderDecision
    | PreparedEvidencePlan
    | PreparedDesignRanking
    | PreparedStructurePrior
    | PreparedStudyRanking
    | PreparedExperiment
    | PreparedPriorSignal
):
    """Bind a design question before scoring, identifying graphs or searching routes.

    Use the original operation and its arguments, for example
    ``design.prepare(design.rank_designs, candidates, prior=prior).run()``.
    """
    if operation is confounder_decision:
        return _prepare_confounder(*args, **kwargs)
    if operation is adapt_prior_to_signal:
        return _prepare_prior_signal(*args, **kwargs)
    if operation is plan_experiment:
        return planning.prepare(*args, **kwargs)
    if (
        operation is planning.sample_size
        or operation is planning.operating_characteristics
        or operation is planning.minimum_detectable_effect
    ):
        return planning._prepare_goal(operation, *args, **kwargs)
    if operation is evidence_plan:
        return prepare_evidence_plan(*args, **kwargs)
    if operation is rank_studies:
        return prepare_study_ranking(*args, **kwargs)
    if operation is rank_designs:
        return prepare_ranking(*args, **kwargs)
    if operation == StructurePrior.from_graphs:
        return StructurePrior.prepare(*args, **kwargs)
    raise _CausalTypeError(
        "expected design.confounder_decision, design.rank_designs, design.rank_studies, design.evidence_plan, StructurePrior.from_graphs, design.adapt_prior_to_signal or an experiment planning operation"
    )


__all__ = [
    "prepare",
    "prepare_evidence_plan",
    "prepare_ranking",
    "PreparedConfounderDecision",
    "PreparedEvidencePlan",
    "PreparedDesignRanking",
    "PreparedStructurePrior",
    "ARTIFACT_KIND",
    "CALIBRATION",
    "RESULT_LINK_ID",
    "ActionUtility",
    "Basis",
    "BinomialSignal",
    "Candidate",
    "CandidateValue",
    "ConfounderDecision",
    "ConfounderPrior",
    "ConstraintViolation",
    "ConsumedEntry",
    "ConsumedRanking",
    "CostMap",
    "CostUnitsRefusal",
    "DecisionEvaluation",
    "DecisionRegret",
    "DesignInformation",
    "DesignObjective",
    "EffectWidth",
    "EnvironmentInformation",
    "GraphEntropy",
    "MeasurementColumn",
    "ModelDistinction",
    "ObjectiveCandidate",
    "DesignDecision",
    "DesignPlan",
    "DesignRankingRefusal",
    "DesignRankingResult",
    "DesignSearchReceipt",
    "Environment",
    "EvidencePlan",
    "EvidenceValue",
    "Expectation",
    "Experiment",
    "ExternalLaw",
    "ExternalSignal",
    "GateEntry",
    "GaussianMeanSignal",
    "IdentificationCandidate",
    "IdentificationGate",
    "IntegrationReport",
    "Measurement",
    "MonteCarlo",
    "OptionValue",
    "PlanBasis",
    "PlanOption",
    "PlanOutcome",
    "PlanRoute",
    "PlanUnlocks",
    "PlanningResult",
    "ProviderIdentity",
    "RankedStudy",
    "RankingObligation",
    "RankingPreview",
    "Sampling",
    "SignalProvider",
    "SignalProviderRefusal",
    "SignalSpec",
    "SourceOverlapDiagnostics",
    "SourceOverlapRefusal",
    "StatePrior",
    "CheckedPriorSignal",
    "PriorSignalSource",
    "adapt_prior_to_signal",
    "StructuralCandidate",
    "StructuralEntry",
    "StructuralRanking",
    "StructurePrior",
    "StudyRanking",
    "StudyValue",
    "UnverifiedRoute",
    "UnverifiedStudy",
    "WinningDesign",
    "confounder_decision",
    "consume",
    "consume_plan",
    "consume_rollout",
    "RolloutResult",
    "evaluate_decision",
    "evidence_plan",
    "evsi",
    "plan_experiment",
    "preview_ranking",
    "project_winning_design",
    "rank_designs",
    "rank_structural",
    "rank_studies",
    "PreparedStudyRanking",
    "PreparedExperiment",
    "PreparedPriorSignal",
    "prepare_study_ranking",
]
