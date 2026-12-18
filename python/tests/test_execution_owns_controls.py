"""Physical controls live on ``antecedent.Execution`` and nowhere else.

A public Python-defined callable never takes a loose seed, thread count, cancellation token,
memory limit or progress/stage observer: it takes ``execution: Execution | None = None`` and
translates it for the engine (``antecedent.execution.native_controls``). A seed that is a
declared scientific field of a spec or record stays, and each such exception is named in
``ALLOWLIST`` with its reason. The list holds the scientific seeds and the ``Execution``
constructors only.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re

import antecedent

PHYSICAL = re.compile(
    r"^(?:.*_)?(?:seed|threads|n_threads|num_threads|cancel|cancel_token|cancellation|"
    r"on_progress|on_stage|max_bytes|memory_bytes|memory_limit|memory_limit_bytes|"
    r"max_memory_bytes)$"
)

# "<defining module>.<qualified name>:<parameter>" -> reason.
ALLOWLIST: dict[str, str] = {
    "antecedent.choice_inference.ChoiceInferenceSession.rank_studies:seed": (
        "the scientific seed of the Monte Carlo EVSI beyond the exact enumeration bound"
    ),
    "antecedent.interference.evaluate_dependent_policies:seed": (
        "the scientific seed of the cluster bootstrap, bound into the receipt's declaration"
    ),
    "antecedent.nowcast.Reconciliation:seed": (
        "the scientific seed of the reconciled draw stream the result reports; draw i depends only "
        "on (seed, i) and the reconciled law's identity carries it"
    ),
    "antecedent.provider_law.ProbePlan:seed": (
        "the scientific seed of the probe draws, declared in the plan and bound into the "
        "verification record; a plan without one takes the seed of the execution"
    ),
    "antecedent.provider_law.ProbePlan.wire:default_seed": (
        "the seed a plan that states none falls back on: the caller passes the seed of its "
        "execution, so the plan's own seed stays the scientific one"
    ),
    # --- constructors and declarations of Execution itself ---------------------------------
    "antecedent.execution.Execution:seed": "Execution owns the seed",
    "antecedent.execution.Execution:threads": "Execution owns the thread count",
    "antecedent.execution.Execution:cancel": "Execution owns the cancellation token",
    "antecedent.execution.Execution:on_progress": "Execution owns the progress observer",
    "antecedent.execution.Execution:on_stage": "Execution owns the stage observer",
    "antecedent.execution.ResourceLimits:memory_bytes": "the memory limit Execution carries",
    "antecedent.execution.TemporalMaterializationLimits:max_bytes": (
        "the per-materialization byte bound Execution carries"
    ),
    "antecedent.execution.CachePolicy:max_bytes": "the cache bound Execution carries",
    "antecedent.execution.CachePolicy.bounded:max_bytes": "the cache bound Execution carries",
    "antecedent.execution.native_controls:seed": "names the native keyword that receives the seed",
    "antecedent.execution.native_controls:threads": "names the native keyword for threads",
    "antecedent.execution.native_controls:cancel": "names the native keyword for cancellation",
    "antecedent.execution.native_controls:on_progress": "names the native keyword for progress",
    # --- scientific seeds: declared fields of a spec, request or record ---------------------
    "antecedent.declared_law.DeclaredLaw.decide:seed": (
        "declared draw stream used to construct the decision's outcome law"
    ),
    "antecedent.declared_law.DeclaredLaw.to_distribution:seed": (
        "declared draw stream used to construct the retained distribution"
    ),
    "antecedent._preparation.Decide:seed": "draw stream encoded in the compiled DecideNode",
    "antecedent._preparation.LatentClasses:seed": (
        "the declaration's signature is latent_class.prepare's: its scientific seed, recorded on the "
        "result and replayed from the artifact"
    ),
    "antecedent._preparation.Mediate:seed": (
        "the declaration's signature is nonlinear_mediation.prepare's: its bootstrap seed, recorded "
        "on the result and artifact"
    ),
    "antecedent._preparation.DoseResponse:band_seed": (
        "the declaration's signature is dose_grid.prepare's: its declared simultaneous-band seed"
    ),
    "antecedent._preparation.RankDesigns:rng_seed": (
        "the declaration's signature is design.prepare_ranking's: its declared Monte Carlo stream"
    ),
    "antecedent.law_plan.DecideNode:seed": "draw stream encoded in the decision node declaration",
    "antecedent.design.planning.Simulation:seed": "declared simulation stream of the planned trial",
    "antecedent.design.planning.SimulatedCharacteristics:seed": "stream recorded on the result",
    "antecedent.design._declarations.SignalSpec:rng_seed": "declared Monte Carlo stream of a value",
    "antecedent.design._declarations.ConsumedRanking:rng_seed": "stream recorded on the ranking",
    "antecedent.design.evidence.EvidenceValue:rng_seed": "declared Monte Carlo stream of a value",
    "antecedent.design.evidence.prepare_study_ranking:rng_seed": "declared Monte Carlo stream retained across policy overrides",
    "antecedent.design.evidence.rank_studies:rng_seed": "declared Monte Carlo stream of the ranking",
    "antecedent.design.ranking.prepare_ranking:rng_seed": "declared Monte Carlo stream retained across policy overrides",
    "antecedent.design.ranking.rank_designs:rng_seed": "declared Monte Carlo stream, in the request",
    "antecedent.design.study_ranking.prepare:rng_seed": "declared stream of the retained EVSI request",
    "antecedent.design.study_ranking.StudyProgram:rng_seed": "stream recorded on the program",
    "antecedent.design.study_ranking.compile_for_study:rng_seed": "declared stream, in the program",
    "antecedent.design.study_ranking.evaluate_for_study:rng_seed": "declared stream, in the request",
    "antecedent._batch.SimultaneousInterval:seed": "draw seed recorded on the interval",
    "antecedent.adaptive_inference.WeightingProcedureReport:seed": "stream recorded on the report",
    "antecedent.decision_reliability.StreamId:run_seed": "identity of a declared draw stream",
    "antecedent.decision_reliability.CohortUtilityDraws:run_seed": "identity of a declared stream",
    "antecedent.decision_reliability.OffPolicyReturnDraws:run_seed": "identity of a declared stream",
    "antecedent.decision_reliability.RolloutUtilityDraws:seed": "identity of a declared stream",
    "antecedent.dose_grid.dose_functional:band_seed": "declared simultaneous-band seed",
    "antecedent.dose_grid.prepare:band_seed": "declared simultaneous-band seed",
    "antecedent.drift.StalenessPolicy:seed": "declared replay seed of the policy",
    "antecedent.graph_falsification.GraphFalsification:execution_seed": "seed recorded on the result",
    "antecedent.graph_falsification.GraphFalsification:permutation_seed": "declared permutation seed",
    "antecedent.graph_falsification.evaluate_graph:permutation_seed": "declared permutation seed",
    "antecedent._decision_compile.DesignLawPlan:seed": "seed of the design refits, on the plan",
    "antecedent._decision_compile.JointLawPlan:seed": "seed of the joint-law draws, on the plan",
    "antecedent._decision_tradeoff_results.ClassSampling:seed": (
        "stream of the sampled class members, recorded on the result"
    ),
    "antecedent.decision.Contract.prepare:seed": "the draw stream recorded by Contract.compile on the retained plan",
    "antecedent.decision.Contract.compile:seed": (
        "declared seed of the compiled program's draws, recorded on its plan (the Execution "
        "seed when omitted)"
    ),
    "antecedent.decision_learning.ChoiceModel:seed": "stream of the measure's draws, on the record",
    "antecedent.inference.ClassPrior.sample:seed": "declared sampling stream of the class prior",
    "antecedent.graph_falsification.falsify_study_graph:permutation_seed": (
        "declared permutation seed"
    ),
    "antecedent.latent_class.LatentClassEffects:seed": "seed recorded on the result",
    "antecedent.priors.SelectAlpha:seed": (
        "the cross-validation fold seed of power-prior alpha selection, recorded in provenance"
    ),
    "antecedent.priors.select_alpha_beta_binomial:seed": (
        "the cross-validation fold seed of power-prior alpha selection, recorded in provenance"
    ),
    "antecedent.priors.select_alpha_gamma_poisson:seed": (
        "the cross-validation fold seed of power-prior alpha selection, recorded in provenance"
    ),
    "antecedent.priors.select_alpha_linear:seed": (
        "the cross-validation fold seed of power-prior alpha selection, recorded in provenance"
    ),
    "antecedent.priors.select_alpha_prior_beta_binomial:seed": (
        "the cross-validation fold seed of power-prior alpha selection, recorded in provenance"
    ),
    "antecedent.priors.select_alpha_prior_gamma_poisson:seed": (
        "the cross-validation fold seed of power-prior alpha selection, recorded in provenance"
    ),
    "antecedent.measurement_models.ContinuousErrorData:seed": "declared seed of the error data",
    "antecedent.measurement_models.ContinuousMeasurementEstimate:seed": "seed recorded on the result",
    "antecedent.missing.ImputationSpec:seed": "declared imputation seed",
    "antecedent.missing.MissingPolicy.multiple_imputation:seed": "declared imputation seed",
    "antecedent.nonlinear_mediation.MediationBootstrap:seed": "declared bootstrap seed",
    "antecedent.observation_query.AggregateSampling:seed": (
        "declared draw stream of interval evidence, in the request and replayed from it"
    ),
    "antecedent.nowcast.ReconciliationPlan:seed": (
        "declared stream of the reconciled base draws, in the plan identity"
    ),
    "antecedent.nowcast.PreparedForecast.draws:seed": "the declared draw stream of the retained law and its draw alignment",
    "antecedent.nowcast.NowcastResult.draws:seed": (
        "declared draw stream of the predictive law, which names it in the draw alignment"
    ),
    "antecedent.mnar_sensitivity.mnar_ate_sensitivity:seed": "declared bootstrap seed of the sampling interval",
    "antecedent.provider_callbacks.CallbackContext:stream_seed": "stream handed to a callback",
    "antecedent.provider_callbacks.Request:seed": "declared seed of a callback request",
    "antecedent.recalc_bayesian.JointBayesianRequest:seed": "declared seed of the request",
    "antecedent.recalc_external.ExternalCallbackRequest:seed": "declared seed of the request",
    "antecedent.recalc_external.CallbackInputs:seed": "stream handed to an external callback",
    "antecedent.recalc_external.CallbackInputs:cancellation": "token handed to an external callback",
    "antecedent.recalc_temporal.CheckedTemporalIntervalConfig:bootstrap_seed": "declared bootstrap seed",
    "antecedent.recalc_temporal.CheckedTemporalIntervalIdentity:producing_seed": "producer seed in identity",
    "antecedent.repair.SearchReceipt:memory_limit_bytes": "limit recorded on a search receipt",
    "antecedent.results._views.EstimateView:crossfit_seed": "cross-fit seed recorded on the view",
    "antecedent.results._views.ImputationView:seed": "imputation seed recorded on the view",
    "antecedent.results._views.PerformanceView:peak_memory_bytes": "measured peak, not a control",
    "antecedent.results._views.PhysicalPlanView:estimated_peak_memory_bytes": "plan telemetry",
    "antecedent.results._views.PhysicalPlanView:worker_threads": "plan telemetry",
    "antecedent.selective_discovery.StaticContract:seed": "declared discovery seed",
    "antecedent.selective_discovery.TemporalContract:seed": "declared discovery seed",
    "antecedent.selective_discovery.SplitEffect:_seed": "split seed recorded on the effect",
    "antecedent.selective_discovery.ParentSetEffect:_seed": "split seed recorded on the effect",
    "antecedent.selective_discovery.discover_on_split:split_seed": "declared split seed",
    "antecedent.selective_discovery.prepare_split:split_seed": "declared split seed",
    "antecedent.selective_discovery.sample_split_effect:split_seed": "declared split seed",
    "antecedent.selective_discovery.sample_split_parent_set_effect:split_seed": "declared split seed",
    "antecedent.sequential_evaluation.RolloutEstimate:seed": "stream recorded on the estimate",
    "antecedent.sequential_evaluation.stream_uniform:seed": "declared stream of the rollout",
    "antecedent.transport._cpdag_scenarios.ScenarioCovarianceResult:seed": "seed recorded on the result",
    "antecedent.transport._learned_continuous.LearnedContinuousEstimate:seed": "seed recorded on the result",
    "antecedent.transport._smoothed_dose.SmoothedDoseEstimate:seed": "seed recorded on the result",
    "antecedent.transport.trial_compatible.TrialConfidenceSet:execution_seed": "seed recorded on the set",
    # --- scientific seeds: the stream or fold plan is recorded in the result or artifact ---
    "antecedent.adaptive_policy.search:seed": "declared search stream, recorded in the result identity and replayed from it",
    "antecedent.adaptive_policy.ModelSource:noise_seed": "declared noise stream of the response draws, recorded in the source identity",
    "antecedent._batch.BatchResult.retarget:simultaneous_seed": "draw seed of the band, recorded on the interval",
    "antecedent._batch.CandidateScreen.from_units:seed": "split seed, recorded in the screen id and receipt",
    "antecedent.adaptive_inference.ParticipantProcedure.simulate:seed": "declared simulation stream, recorded in the receipt",
    "antecedent.adaptive_inference.ParticipantProcedure.simulate_history:seed": "declared simulation stream of the history",
    "antecedent.adaptive_inference.RepeatedMeasuresProcedure.derive:seed": "declared simulation stream of the derivation",
    "antecedent.adaptive_inference.RepeatedMeasuresProcedure.derive_paradigm:seed": "declared simulation stream of the derivation",
    "antecedent.dose_grid.dose_grid_posterior:seed": "draw seed stored in the artifact and replayed from it",
    "antecedent.latent_class.latent_class_effects:seed": "seed recorded on the result and replayed from the artifact",
    "antecedent.latent_class.prepare:seed": "seed recorded on the result and replayed from the artifact",
    "antecedent.nonlinear_mediation.mediation_effects:seed": "bootstrap seed recorded on the result and artifact",
    "antecedent.nonlinear_mediation.prepare:seed": "bootstrap seed recorded on the result and artifact",
    "antecedent.scientific_bridge.PreparedDistributionBridge.derive:seed": "mapping seed recorded with the derived table",
    "antecedent.scientific_bridge.PreparedDistributionBridge.compile_sampling:seed": "mapping refit seed bound in the compiled bridge",
    "antecedent.scientific_bridge.PreparedDistributionBridge.shared_trial_bootstrap_source:seed": "bootstrap stream of the trial resample, recorded with the source",
    "antecedent.scientific_bridge.compile_trial_bridge_confidence_interval:seed": "refit stream of the trial experiment, bound in the compiled image",
    "antecedent.longitudinal_joint_sensitivity.LongitudinalSensitivityReport:seed": "stream recorded on the report",
    "antecedent._factory_learners.regressor:seed": "the learner's declared random_state, applied before every fit",
    "antecedent._factory_learners.classifier:seed": "the learner's declared random_state, applied before every fit",
    "antecedent.sequential_evaluation.rollout:seed": "stream recorded on the rollout estimate",
    "antecedent.decision_reliability.sequential_policy_reliability:seed": "declared rollout or bootstrap stream, in the program identity and replayed from the artifact",
    "antecedent.graph_imputation_decision.GaussianResidual:seed": (
        "declared residual stream of the Gaussian predictive worlds, in the program identity"
    ),
    "antecedent.graph_imputation_decision.TargetBootstrap:seed": (
        "declared target-resampling stream of the bootstrap decision, in the program identity"
    ),
    "antecedent.cyclic.SdeSimulation:seed": "declared Monte Carlo stream of the ensemble, in the request and replayed from it",
    "antecedent.cyclic.StochasticDifferentialEquation.fit:parameter_seed": "declared stream of the parameter draws, in the request and replayed from it",
    "antecedent.transport._joint_sensitivity.consume_joint_mechanism_sensitivity_artifact:max_memory_bytes": "consumer ceiling on the stored search envelope, not Execution memory",
    "antecedent.transport._joint_interval_artifact.JointSensitivityIntervalArtifact.replay:max_bytes": "hard artifact replay byte ceiling, distinct from the Execution memory pool",
    "antecedent.transport._joint_interval_artifact.JointSensitivityIntervalArtifact.replay:max_memory_bytes": "hard artifact replay memory ceiling, distinct from the Execution memory pool",
    "antecedent.transport._joint_interval_artifact.consume_joint_sensitivity_interval:max_bytes": "hard artifact replay byte ceiling, distinct from the Execution memory pool",
    "antecedent.transport._joint_interval_artifact.consume_joint_sensitivity_interval:max_memory_bytes": "hard artifact replay memory ceiling, distinct from the Execution memory pool",
    "antecedent.transport._joint_interval_artifact.export_joint_sensitivity_interval:seed": "scientific interval bootstrap seed recorded in the exported artifact",
}


def _public_modules() -> list[object]:
    modules = [antecedent]
    for info in pkgutil.walk_packages(antecedent.__path__, "antecedent."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        modules.append(importlib.import_module(info.name))
    return modules


def _callables(module: object):
    exported = getattr(module, "__all__", None)
    names = exported if exported is not None else [n for n in dir(module) if not n.startswith("_")]
    for name in names:
        try:
            obj = getattr(module, name)
        except AttributeError:
            continue
        if inspect.isclass(obj):
            if getattr(obj, "__module__", "").split(".")[0] != "antecedent":
                continue
            yield obj
            for member_name, member in vars(obj).items():
                if member_name.startswith("_"):
                    continue
                target = (
                    member.__func__ if isinstance(member, classmethod | staticmethod) else member
                )
                if isinstance(target, property):
                    continue
                if inspect.isfunction(target):
                    yield target
        elif inspect.isfunction(obj):
            yield obj


def _violations() -> dict[str, str]:
    found: dict[str, str] = {}
    seen: set[int] = set()
    for module in _public_modules():
        for obj in _callables(module):
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            try:
                parameters = inspect.signature(obj).parameters
            except (TypeError, ValueError):
                continue
            owner = f"{obj.__module__}.{obj.__qualname__}"
            for name, parameter in parameters.items():
                if parameter.kind is parameter.VAR_KEYWORD and name == "execution":
                    found[f"{owner}:**{name}"] = "a hidden loose-control forwarder"
                elif PHYSICAL.match(name):
                    found[f"{owner}:{name}"] = name
    return found


def test_no_public_callable_takes_a_loose_physical_control() -> None:
    found = _violations()
    unexplained = sorted(set(found) - set(ALLOWLIST))
    assert not unexplained, (
        "public callables take a loose physical control; take `execution: Execution | None` "
        "instead (or name a scientific seed in ALLOWLIST with its reason):\n  "
        + "\n  ".join(unexplained)
    )


def test_the_allowlist_names_only_live_entries_and_states_each_reason() -> None:
    found = _violations()
    stale = sorted(set(ALLOWLIST) - set(found))
    assert not stale, "migrated or removed entries still allow-listed:\n  " + "\n  ".join(stale)
    unexplained = sorted(entry for entry, reason in ALLOWLIST.items() if not reason.strip())
    assert not unexplained, "allow-listed entries without a reason:\n  " + "\n  ".join(unexplained)
