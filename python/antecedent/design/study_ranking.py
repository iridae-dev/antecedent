"""Value-of-information requests compiled against, and evaluated for, a study.

:func:`~antecedent.design.rank_designs` with a ``decision=`` ranks candidate studies by EVSI
over the decision's own state belief. These functions bind the same request to a **study**: a
binary average effect of ``treatment`` on ``outcome`` over named columns and a DAG, whose
inference publishes a parameter posterior. The study is compiled first, as the state belief of
the declared evaluation:

* :func:`compile_for_study` compiles and nothing more: no model is fitted and nothing is
  simulated. The lowered program carries the decision, the demanded carrier (a parameter
  posterior), the candidates in canonical order, the prior observations, the ranking schedule,
  the seed and tolerance, and the quoted Monte Carlo store. A study whose inference is a
  sampling realization is refused (a sampling law is not a state belief) and the refusal names
  the Bayesian realization; a store the admission pool cannot hold is refused before any
  allocation;
* :func:`compile_decision_for_study` compiles the study for a terminal decision (no value of
  information): the lowered program's decision layer carries the carrier the decision demands of
  the statistical program, the actions, the utility's affine form, the unit and the contract
  identity, and a carrier the route's realization cannot publish is refused with the next attempt
  named;
* :func:`prepare` retains the executable study and decision. Calling
  ``program.run(execution=policy)`` checks the current budget and reruns the
  valuation, artifact sealing and independent replay.
* :func:`evaluate_for_study` runs that compile first, then the evaluation, and binds the sealed
  ranking to the lowered program's identity.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _native
from .._refusal import raise_refusal
from ..errors import CausalTypeError, CausalValueError
from ..execution import Execution, native_controls
from ._declarations import (
    Candidate,
    CostMap,
    DesignDecision,
    MonteCarlo,
    SignalSpec,
    _candidate_from_wire,
    _cost_map,
    _refusal_type,
    _request_wire,
    _search,
)
from .ranking import DesignRankingResult, _ValueBody

__all__ = [
    "DecisionProgram",
    "RankingStudy",
    "StudyProgram",
    "StudyRanking",
    "compile_decision_for_study",
    "compile_for_study",
    "evaluate_for_study",
    "prepare",
    "PreparedStudyEvaluation",
]


def _call(execution: Execution | None, operation: Any, *args: Any, **kwargs: Any) -> Any:
    """Run one native entry under the execution's policy (default ``Execution()``)."""
    return (Execution() if execution is None else execution)._call(operation, *args, **kwargs)


@dataclass(frozen=True)
class RankingStudy:
    """The study a value-of-information request is compiled against.

    ``data`` maps column names to numeric arrays, ``edges`` are the DAG's directed edges as
    ``(cause, effect)`` names, and the query is the binary average effect of ``treatment`` on
    ``outcome``. ``posterior=True`` declares conjugate Bayesian inference (``n_draws`` draws under
    an isotropic prior of scale ``prior_scale``); ``posterior=False`` leaves the default sampling
    realization, which publishes no parameter posterior and is refused by the compile.
    """

    data: Mapping[str, Any]
    edges: tuple[tuple[str, str], ...]
    treatment: str
    outcome: str
    posterior: bool = True
    n_draws: int = 256
    prior_scale: float = 10.0

    def _arguments(self) -> tuple[list[str], list[list[float]], list[tuple[str, str]], str, str]:
        if not isinstance(self.data, Mapping) or not self.data:
            raise CausalTypeError("data must be a non-empty mapping of column name to array")
        names = [str(name) for name in self.data]
        columns = []
        for name in names:
            values = np.asarray(self.data[name], dtype=np.float64)
            if values.ndim != 1:
                raise CausalValueError(f"column {name!r} must be one-dimensional")
            columns.append([float(v) for v in values])
        return (
            names,
            columns,
            [(str(a), str(b)) for a, b in self.edges],
            str(self.treatment),
            str(self.outcome),
        )


@dataclass(frozen=True)
class StudyProgram:
    """The lowered program a study compiled for a value-of-information request."""

    program_identity: str
    carrier: str
    contract_identity: str | None
    utility_unit: str | None
    candidates: tuple[str, ...]
    prior_observations: tuple[str, ...]
    rng_seed: int
    mc_error_tolerance: float
    schedule: Mapping[str, int]
    """``min_batches``, ``max_batches``, ``batch_size`` and ``draws_per_candidate``."""
    store: Mapping[str, int]
    """The quoted Monte Carlo store: ``candidates``, ``draws``, ``tasks`` and ``total_bytes``."""


@dataclass(frozen=True)
class StudyRanking:
    """A value ranking bound to the lowered program of the study compiled for it."""

    result: DesignRankingResult
    lowered_program_identity: str


def _request(
    decision: DesignDecision,
    candidates: Sequence[Candidate],
    signal: SignalSpec | None,
    cost_map: CostMap | None,
    require_net_value: bool,
    prior_observations: Sequence[str],
    source_digests: Sequence[str],
    mc_error_tolerance: float | None,
    tie_tolerance: float | None,
    max_candidates: int | None,
    monte_carlo: MonteCarlo | None,
    rng_seed: int,
) -> str:
    if not isinstance(decision, DesignDecision):
        raise CausalTypeError("decision must be a design.DesignDecision")
    studies = list(candidates)
    if not studies or not all(isinstance(c, Candidate) for c in studies):
        raise CausalTypeError("candidates must be a non-empty sequence of design.Candidate")
    wire = _request_wire(
        decision,
        studies,
        signal=signal,
        cost_map=cost_map,
        require_net_value=require_net_value,
        prior_observations=prior_observations,
        source_digests=source_digests,
        rng_seed=rng_seed,
        mc_error_tolerance=mc_error_tolerance,
        tie_tolerance=tie_tolerance,
        max_candidates=max_candidates,
        monte_carlo=monte_carlo,
    )
    try:
        return json.dumps(wire, allow_nan=False)
    except ValueError as error:
        raise CausalValueError("a declaration contains a non-finite number") from error


def _study_options(study: RankingStudy) -> dict[str, Any]:
    if not isinstance(study, RankingStudy):
        raise CausalTypeError("study must be a RankingStudy")
    return {
        "posterior": bool(study.posterior),
        "n_draws": int(study.n_draws),
        "prior_scale": float(study.prior_scale),
    }


def compile_for_study(
    study: RankingStudy,
    decision: DesignDecision,
    candidates: Sequence[Candidate],
    *,
    signal: SignalSpec | None = None,
    cost_map: CostMap | None = None,
    require_net_value: bool = False,
    prior_observations: Sequence[str] = (),
    source_digests: Sequence[str] = (),
    mc_error_tolerance: float | None = None,
    tie_tolerance: float | None = None,
    max_candidates: int | None = None,
    monte_carlo: MonteCarlo | None = None,
    rng_seed: int = 0,
    execution: Execution | None = None,
) -> StudyProgram:
    """Compile ``study`` as the state belief of the declared EVSI evaluation.

    Nothing is fitted or simulated. Declaration order of the candidates does not change the
    compiled program; a new decision utility changes it.

    Raises:
        DesignRankingRefusal: the study publishes no parameter posterior
            (``distribution_meaning_mismatch``, naming the Bayesian realization), the request
            is incoherent, or the Monte Carlo store does not fit the execution's memory limit.
    """
    names, columns, edges, treatment, outcome = study._arguments()
    request = _request(
        decision,
        candidates,
        signal,
        cost_map,
        require_net_value,
        prior_observations,
        source_digests,
        mc_error_tolerance,
        tie_tolerance,
        max_candidates,
        monte_carlo,
        rng_seed,
    )
    text, refusal = _call(
        execution,
        _native.compile_design_ranking_for_study,
        request,
        names,
        columns,
        edges,
        treatment,
        outcome,
        checked_prior=decision.prior._checked,
        **native_controls(execution, memory="memory_bytes", cancel="cancel"),
        **_study_options(study),
    )
    raise_refusal(refusal, _refusal_type)
    assert text is not None
    wire = json.loads(text)
    return StudyProgram(
        program_identity=str(wire["program_identity"]),
        carrier=str(wire["carrier"]),
        contract_identity=wire["contract_identity"],
        utility_unit=wire["utility_unit"],
        candidates=tuple(wire["candidates"]),
        prior_observations=tuple(wire["prior_observations"]),
        rng_seed=int(wire["rng_seed"]),
        mc_error_tolerance=float(wire["mc_error_tolerance"]),
        schedule=dict(wire["schedule"]),
        store=dict(wire["store"]),
    )


def prepare(
    study: RankingStudy,
    decision: DesignDecision,
    candidates: Sequence[Candidate],
    *,
    signal: SignalSpec | None = None,
    cost_map: CostMap | None = None,
    require_net_value: bool = False,
    prior_observations: Sequence[str] = (),
    source_digests: Sequence[str] = (),
    mc_error_tolerance: float | None = None,
    tie_tolerance: float | None = None,
    max_candidates: int | None = None,
    artifact_id: str = "design-ranking",
    monte_carlo: MonteCarlo | None = None,
    rng_seed: int = 0,
    execution: Execution | None = None,
) -> PreparedStudyEvaluation:
    """Bind the study and decision once, before evaluating any candidates.

    Accepts the same inputs as :func:`evaluate_for_study`. The ranking seed
    belongs to the declaration and survives changes to the execution policy.
    """
    names, columns, edges, treatment, outcome = study._arguments()
    request = _request(
        decision,
        candidates,
        signal,
        cost_map,
        require_net_value,
        prior_observations,
        source_digests,
        mc_error_tolerance,
        tie_tolerance,
        max_candidates,
        monte_carlo,
        rng_seed,
    )
    program, refusal = _call(
        execution,
        _native.prepare_design_ranking_for_study,
        request,
        artifact_id,
        names,
        columns,
        edges,
        treatment,
        outcome,
        checked_prior=decision.prior._checked,
        **native_controls(execution, memory="memory_bytes", cancel="cancel"),
        **_study_options(study),
    )
    raise_refusal(refusal, _refusal_type)
    assert program is not None
    return PreparedStudyEvaluation(program, execution)


@dataclass(frozen=True, slots=True)
class PreparedStudyEvaluation:
    """A retained posterior study and its declared information-value program."""

    _program: _native.PreparedStudyValue
    _execution: Execution | None

    def run(self, *, execution: Execution | None = None) -> StudyRanking:
        """Admit the current budget, score, seal and independently replay the result."""
        policy = self._execution if execution is None else execution
        return _study_result(
            *_call(
                policy,
                self._program.run,
                **native_controls(policy, memory="memory_bytes", cancel="cancel"),
            )
        )


def evaluate_for_study(
    study: RankingStudy,
    decision: DesignDecision,
    candidates: Sequence[Candidate],
    *,
    signal: SignalSpec | None = None,
    cost_map: CostMap | None = None,
    require_net_value: bool = False,
    prior_observations: Sequence[str] = (),
    source_digests: Sequence[str] = (),
    mc_error_tolerance: float | None = None,
    tie_tolerance: float | None = None,
    max_candidates: int | None = None,
    artifact_id: str = "design-ranking",
    monte_carlo: MonteCarlo | None = None,
    rng_seed: int = 0,
    execution: Execution | None = None,
) -> StudyRanking:
    """Evaluate the request bound to the lowered program of ``study`` compiled for it.

    The compile runs first, so a study that cannot carry the request or a store the pool cannot
    hold refuses before any candidate is scored. The returned ranking was recomputed
    independently before it is handed back, exactly as for
    :func:`~antecedent.design.rank_designs`, and ``lowered_program_identity`` is the identity
    :func:`compile_for_study` reports for the same arguments.
    """
    names, columns, edges, treatment, outcome = study._arguments()
    request = _request(
        decision,
        candidates,
        signal,
        cost_map,
        require_net_value,
        prior_observations,
        source_digests,
        mc_error_tolerance,
        tie_tolerance,
        max_candidates,
        monte_carlo,
        rng_seed,
    )
    body, artifact, program, refusal = _call(
        execution,
        _native.evaluate_design_ranking_for_study,
        request,
        artifact_id,
        names,
        columns,
        edges,
        treatment,
        outcome,
        checked_prior=decision.prior._checked,
        **native_controls(execution, memory="memory_bytes", cancel="cancel"),
        **_study_options(study),
    )
    return _study_result(body, artifact, program, refusal)


def _study_result(
    body: str | None, artifact: bytes | None, program: str | None, refusal: str | None
) -> StudyRanking:
    raise_refusal(refusal, _refusal_type)
    assert body is not None and artifact is not None and program is not None
    wire = json.loads(body)
    data = bytes(artifact)
    consumed_text, consumed_refusal = _native.consume_design_ranking(data, None)
    raise_refusal(consumed_refusal, _refusal_type)
    assert consumed_text is not None
    replays = {e["semantic_id"]: e for e in json.loads(consumed_text)["entries"]}
    action_ids = tuple(wire["decision"]["action_ids"])
    result = DesignRankingResult(
        basis=wire["basis"],
        candidates=tuple(
            _candidate_from_wire(c, replays[c["semantic_id"]])
            for c in sorted(wire["candidates"], key=lambda c: int(c["rank"]))
        ),
        search=_search(wire["search"]),
        calibration=wire["calibration"],
        _measurement=wire.get("measurement"),
        _value=_ValueBody(
            decision_contract_identity=wire["decision"]["contract_identity"],
            utility_unit=wire["decision"]["utility_unit"],
            action_ids=action_ids,
            bayes_action=action_ids[int(wire["bayes_action"])],
            prior_expected_utility=float(wire["prior_expected_utility"]),
            evpi=float(wire["evpi"]),
            cost_map=_cost_map(wire["cost_map"]),
            rng_seed=int(wire["rng_seed"]),
            source_digests=tuple(sorted(set(wire["source_digests"]))),
            ties=tuple((a, b) for a, b in wire["ties"]),
            identity=wire["digest"],
            ranking_identity=wire["ranking_identity"],
        ),
        _bytes=data,
    )
    return StudyRanking(result=result, lowered_program_identity=str(program))


_CARRIERS = ("mean", "parameter_posterior", "outcome_law")


@dataclass(frozen=True)
class DecisionProgram:
    """The lowered program a study compiled for a terminal decision.

    ``program_identity`` differs from ``estimate_program_identity``, the identity of the same
    study compiled for its estimate alone: the decision is part of the program.
    ``utility_coefficients`` are the ``(intercept, slope)`` of each action in declaration order.
    """

    program_identity: str
    estimate_program_identity: str
    carrier: str
    actions: int
    constraints: int
    chance_threshold: float
    utility_unit: str | None
    contract_identity: str | None
    utility_coefficients: tuple[tuple[float, float], ...]


def compile_decision_for_study(
    study: RankingStudy,
    decision: DesignDecision,
    carrier: str = "parameter_posterior",
    *,
    chance_threshold: float = 1.0,
    execution: Execution | None = None,
) -> DecisionProgram:
    """Compile ``study`` for the terminal ``decision``, demanding ``carrier`` of its answer.

    ``carrier`` is what the decision needs the statistical program to publish: ``mean`` (an
    affine utility of the point estimate), ``parameter_posterior`` (expected utility over the
    parameter; only a Bayesian realization carries it) or ``outcome_law`` (risk of an individual
    outcome; only an interventional law carries it). Nothing is fitted. A different utility,
    threshold or carrier gives a different program identity.

    Raises:
        DesignRankingRefusal: the study's realization cannot publish ``carrier`` (a confidence
            interval is not a parameter posterior; the refusal names the realization and the next
            attempt, for example compiling under Bayesian inference).
        CausalValueError: a decision with no actions, a chance threshold outside ``[0, 1]`` or a
            utility that is not affine.
    """
    if not isinstance(decision, DesignDecision):
        raise CausalTypeError("decision must be a design.DesignDecision")
    if carrier not in _CARRIERS:
        raise CausalValueError(f"carrier must be one of {_CARRIERS}, got {carrier!r}")
    names, columns, edges, treatment, outcome = study._arguments()
    text, refusal = _call(
        execution,
        _native.compile_decision_for_study,
        carrier,
        decision._identity(),
        decision._units(),
        [float(a.intercept) for a in decision.actions],
        [float(a.slope) for a in decision.actions],
        names,
        columns,
        edges,
        treatment,
        outcome,
        chance_threshold=float(chance_threshold),
        **native_controls(execution, memory="memory_bytes", cancel="cancel"),
        **_study_options(study),
    )
    raise_refusal(refusal, _refusal_type)
    assert text is not None
    wire = json.loads(text)
    return DecisionProgram(
        program_identity=str(wire["program_identity"]),
        estimate_program_identity=str(wire["estimate_program_identity"]),
        carrier=str(wire["carrier"]),
        actions=int(wire["actions"]),
        constraints=int(wire["constraints"]),
        chance_threshold=float(wire["chance_threshold"]),
        utility_unit=wire["utility_unit"],
        contract_identity=wire["contract_identity"],
        utility_coefficients=tuple((float(a), float(b)) for a, b in wire["utility_coefficients"]),
    )
