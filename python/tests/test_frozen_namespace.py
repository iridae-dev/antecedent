"""The deliberate root namespace: ``antecedent.__all__`` is an explicit contract.

``__init__.py`` keeps the root namespace deliberately small. Causal-response
queries sit on the root while their configuration and result helpers stay on
stage modules. This test spells out the resulting contract so future changes
remain conscious. Previously nothing
enforced that claim — ``test_notebook_api_surface.py`` only checked names the
example notebooks happened to use. That gap is exactly how
``antecedent.estimators`` went missing from the deliberate-but-unlisted
import block while every sibling stage module resolved fine (see the report
for this change): nothing asserted the unlisted-but-reachable set either.

This test hardcodes both sets in full so a future change to either one must
consciously edit this file rather than silently drift.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import antecedent
import numpy as np
import pytest

from _repo_text import read_text

# --- 1. The root `__all__` contract, spelled out in full. -------------------------

_EXPECTED_ALL = {
    # Verbs
    "analyze",
    "prepare",
    "load",
    "build_flavor",
    "identify",
    "estimate",
    "diagnose_data",
    "staleness",
    "rebind",
    "reconfigure",
    "Execution",
    "Checkpoint",
    "CheckpointRefusal",
    "ResourceLimits",
    "TemporalMaterializationLimits",
    "RandomizationTestLimits",
    "CachePolicy",
    "CancellationToken",
    "Outcome",
    "Refusal",
    "PreparedAnalysis",
    "TemporalQuery",
    # Structure and results
    "AcceptedGraph",
    "Identification",
    "Analysis",
    "AnalysisResult",
    "DataDiagnostics",
    # Queries
    "AnomalyAttribution",
    "AnomalyReference",
    "FeedbackMechanism",
    "AverageDerivative",
    "AverageEffect",
    "ChangeAttribution",
    "ConditionalEffect",
    "Counterfactual",
    "DirectionalDerivative",
    "Elasticity",
    "InterferenceQuery",
    "InterventionalDistribution",
    "InterventionResponse",
    "MediationEffect",
    "NestedCounterfactual",
    "PathSpecificEffect",
    "PulseEffect",
    "PointDerivative",
    "ResponseCurve",
    "ResponseJacobian",
    "SemiElasticity",
    "SustainedEffect",
    "TemporalConditionalPulse",
    "TemporalConditionalSustained",
    "TemporalMediationEffect",
    # Graphs (five graph classes)
    "Decide",
    "Forecast",
    "Reconcile",
    "Discover",
    "Estimate",
    "Dag",
    "Cpdag",
    "Pag",
    "Admg",
    "TemporalDag",
    # Selectors
    "Frequentist",
    "Bayesian",
    "ClassPrior",
    "UnitKey",
    "Identifier",
    "Estimator",
    "Latency",
    "Refute",
    # Errors
    "CausalError",
    "ReviewRequired",
    # Stage modules (eighteen)
    "attribution",
    "data",
    "design",
    "discovery",
    "errors",
    "experiment",
    "estimation",
    "extensibility",
    "factorial",
    "gcm",
    "graph",
    "policy",
    "quasi",
    "regimes",
    "survival",
    "priors",
    "state",
    "validation",
    # Version
    "__version__",
}

# --- 2. Reachable as `antecedent.<name>` but deliberately outside `__all__`. ------
#
# Their public content is re-exported on the root surface above (queries,
# inference selectors) or belongs to a narrower stage surface. `estimators`
# (the typed `estimator_config=` front-end) is included here as of this fix —
# see the module docstring above. `artifacts` and `intervention` were both
# missing from this set until this fix: `intervention` is load-bearing for
# `InterventionResponse` (`_analyze.py`) and documented in
# `docs/causal-responses.md`; `artifacts` backs the documented
# `antecedent.artifacts.dumps`/`.loads` surface (`docs/artifacts.md`). Neither
# omission was caught because nothing checked this set for completeness --
# see ``test_unlisted_but_reachable_set_matches_init_py`` below, which now
# derives the deliberate-import block from ``__init__.py`` itself so a future
# stage module cannot be silently added there without this set changing too.

_EXPECTED_UNLISTED_BUT_REACHABLE = {
    "accepted_graph",
    "artifacts",
    "counterfactual",
    "decision",
    "derived",
    "estimators",
    "external",
    "handoff",
    "ids",
    "inference",
    "interference",
    "intervention",
    "learners",
    "matched",
    "model",
    "observation",
    "population",
    "prediction",
    "query",
    "results",
    "temporal_panel",
    "transport",
}


# The root-exported stage modules are public surfaces too. Freezing only
# the package root would still let a refactor silently add or remove names from
# ``antecedent.discovery`` (or any sibling) while the root freeze continued
# to pass.  Keep these lists literal: changing one is an API decision.
_EXPECTED_STAGE_ALL = {
    "inference": {
        "MeasuredInference",
        "MeasuredInferenceIdentity",
        "MeasuredScalar",
        "Bayesian",
        "ClassPrior",
        "Frequentist",
        "PosteriorArtifact",
        "decode_posterior_artifact",
        "encode_posterior_artifact",
    },
    "attribution": {
        "AttributionWithUncertainty",
        "AttributionUncertainty",
        "attribute_root_causes",
        "PosteriorOverMechanisms",
        "attribution_uncertainty",
        "RefitBootstrap",
        "AnomalyScores",
        "ChangeAttributionResult",
        "Contribution",
        "FeatureRelevance",
        "MechanismChangeDetection",
        "anomaly_attribution",
        "attribute_distribution_change",
        "attribute_distribution_change_robust",
        "attribute_feature_relevance",
        "attribute_path_specific",
        "attribute_paths",
        "attribute_structure_change",
        "attribute_unit_change",
        "mechanism_change_detection",
        "rank_root_causes",
    },
    "data": {
        "ArrowLoadInfo",
        "ColumnCopy",
        "IngestionReceipt",
        "ingestion_receipt",
        "load_float64_panel_columns",
        "EventFrame",
        "GaussianSummary",
        "MemoryQuote",
        "MultiEnvFrame",
        "PanelFrame",
        "TableColumn",
        "TableFile",
        "event",
        "from_arrow_ipc",
        "from_parquet",
        "load_float64_arrow_c_columns",
        "load_float64_columns",
        "multi_env",
        "panel",
        "to_f64",
        "Table",
        "table",
    },
    "design": {
        "prepare",
        "prepare_evidence_plan",
        "prepare_study_ranking",
        "PreparedStudyRanking",
        "PreparedExperiment",
        "PreparedPriorSignal",
        "prepare_ranking",
        "PreparedConfounderDecision",
        "PreparedEvidencePlan",
        "PreparedDesignRanking",
        "PreparedStructurePrior",
        "RankedStudy",
        "RankingObligation",
        "RankingPreview",
        "StudyRanking",
        "UnverifiedStudy",
        "preview_ranking",
        "rank_studies",
        "ConfounderDecision",
        "ConfounderPrior",
        "EvidencePlan",
        "EvidenceValue",
        "OptionValue",
        "PlanBasis",
        "PlanOption",
        "PlanOutcome",
        "PlanRoute",
        "PlanUnlocks",
        "StudyValue",
        "UnverifiedRoute",
        "confounder_decision",
        "consume_plan",
        "evidence_plan",
        "CheckedPriorSignal",
        "PriorSignalSource",
        "adapt_prior_to_signal",
        "DecisionRegret",
        "DesignInformation",
        "DesignObjective",
        "EffectWidth",
        "EnvironmentInformation",
        "GraphEntropy",
        "MeasurementColumn",
        "ModelDistinction",
        "ObjectiveCandidate",
        "RolloutResult",
        "consume_rollout",
        "ARTIFACT_KIND",
        "CALIBRATION",
        "RESULT_LINK_ID",
        "ActionUtility",
        "Basis",
        "BinomialSignal",
        "Candidate",
        "CandidateValue",
        "ConstraintViolation",
        "ConsumedEntry",
        "ConsumedRanking",
        "CostMap",
        "CostUnitsRefusal",
        "DecisionEvaluation",
        "DesignDecision",
        "DesignPlan",
        "DesignRankingRefusal",
        "DesignRankingResult",
        "DesignSearchReceipt",
        "Environment",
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
        "PlanningResult",
        "ProviderIdentity",
        "Sampling",
        "SignalProvider",
        "SignalProviderRefusal",
        "SignalSpec",
        "SourceOverlapDiagnostics",
        "SourceOverlapRefusal",
        "StatePrior",
        "StructuralCandidate",
        "StructuralEntry",
        "StructuralRanking",
        "StructurePrior",
        "consume",
        "evaluate_decision",
        "evsi",
        "plan_experiment",
        "rank_designs",
        "rank_structural",
        "WinningDesign",
        "project_winning_design",
    },
    "experiment": {
        "ANCOVAEstimate",
        "ComplierEffect",
        "ComplierEffectEstimate",
        "CUPAC",
        "CUPEDEstimate",
        "EstimatedCUPED",
        "ExperimentDesign",
        "FactorialRandomization",
        "FixedCUPED",
        "MultiArmContrast",
        "MultiArmExperimentDesign",
        "RandomizedEffect",
        "RandomizedExperimentEstimate",
        "RandomizationTest",
        "StratifiedRandomization",
        "SwitchbackDesign",
        "SwitchbackEffect",
        "SwitchbackEstimate",
        "TreatmentOnTreated",
        "estimate_cuped_effect",
        "estimate_ancova_effect",
        "exact_randomization_test",
    },
    "discovery": {
        "PreparedDiscovery",
        "prepare",
        "BackgroundKnowledge",
        "BootstrapStability",
        "CiScreenedPosterior",
        "DbnPosterior",
        "DiscoveredLink",
        "DiscoveryResult",
        "EquivalenceClassPosterior",
        "ExactDagPosterior",
        "ExactPagPosterior",
        "FCI",
        "GES",
        "GraphEdge",
        "GraphPosterior",
        "JPCMCIPlus",
        "LPCMCI",
        "LiNGAM",
        "Link",
        "NOTEARS",
        "OrderMcmc",
        "PC",
        "PCMCI",
        "PCMCIPlus",
        "PagMcmc",
        "PcmciDiscoveryResult",
        "RFCI",
        "RPCMCI",
        "RpcmciDiscoverySummary",
        "StructureMcmc",
        "StructurePrior",
        "RegimeStabilityResult",
        "ScreenedExactMarginals",
        "StructureStabilityResult",
        "cpdag_oriented_edges",
        "discovery_algorithm",
        "discovery_to_dag",
        "graph_posterior_map_dag",
        "graph_posterior_map_edges",
        "pool_search_over_imputations",
        "run_static_discovery",
        "run_temporal_discovery",
        "two_regime_half_split",
        "ExactDagMarginals",
        "discover",
    },
    "errors": {
        "StrategyIncompatible",
        "ExternalRefusal",
        "CausalAttributionError",
        "CausalCancelled",
        "CausalCancelledError",
        "CausalCompileError",
        "CausalCounterfactualError",
        "CausalDataError",
        "CausalDesignError",
        "CausalDiscoveryError",
        "CausalEstimateError",
        "CausalError",
        "CausalGraphError",
        "CausalIdentifyError",
        "CausalModelError",
        "CausalResourceError",
        "CausalReviewError",
        "CausalSerializationError",
        "CausalStateError",
        "CausalTypeError",
        "CausalUnsupportedError",
        "CausalValidateError",
        "CausalValueError",
        "CallbackUnavailableRefusal",
        "CompositionBundleRefusal",
        "MnarSensitivityRefusal",
        "DecisionRefusal",
        "EdgeDigestMismatchRefusal",
        "ExpectedIdentityMismatchRefusal",
        "GraphOrSnapshotMismatchRefusal",
        "IncompatibleVersionRefusal",
        "MechanismDiscrepancyRefusal",
        "MsmSensitivityRefusal",
        "NodeNotFoundRefusal",
        "OversizedRefusal",
        "ProviderRequestChangedRefusal",
        "RecalcNoLiveState",
        "RecalcReceiptRefusal",
        "RecalcRefusal",
        "RecalcUnavailable",
        "RepairArtifactRefusal",
        "RepairBudgetRefusal",
        "RepairRefusal",
        "ScenarioInvarianceRefusal",
        "ScoreResumeRefusal",
        "ScoreResumeUnavailable",
        "SensitivityRefusal",
        "StructuredRefusal",
        "StudyCandidateRefusal",
        "SwappedEvidenceRefusal",
        "TamperedQuantityRefusal",
        "TransportedCounterfactualRefusal",
        "UnknownNodeKindRefusal",
        "UnsupportedLawRefusal",
        "EffectNotIdentified",
        "PendingEdge",
        "ReviewRequired",
        "build_review_error",
        "named_pending_edges",
        "next_action",
        "pending_edges",
        "resolve_display_name",
    },
    "estimation": {
        "RetargetCost",
        "AnalysisResult",
        "ConflictSummaryView",
        "EffectEnvelope",
        "EstimateView",
        "IdentificationView",
        "IdentifyResult",
        "MediationEffectsSummary",
        "MediationView",
        "PerformanceView",
        "PhysicalPlanView",
        "PlanView",
        "PosteriorView",
        "PredictiveCheckReport",
        "PreparedBatch",
        "ProgramPlanView",
        "BatchRetarget",
        "RetargetClaim",
        "RetargetContrast",
        "RetargetMember",
        "SimultaneousBandMember",
        "SimultaneousInterval",
        "SharedBatchDesign",
        "CandidateScreen",
        "PriorSensitivityReport",
        "RefutationReport",
        "ValidationView",
        "analyze_many",
        "identify",
        "mediation_effects_summary",
        "BatchResult",
        "CellFamily",
        "estimate_many",
        "prepare_many",
    },
    "extensibility": {
        "CiBatchTest",
        "CausalProvider",
        "CausalProviderSpec",
        "EffectValidator",
        "ExecutableProvider",
        "FoldPolicy",
        "MechanismWrapper",
        "ProviderCapability",
        "ProviderTrust",
        "ProviderExecution",
        "ProviderRegistry",
        "ProviderResult",
        "ProviderQuery",
        "ProviderRefusal",
        "ProviderValueRefusal",
        "ProviderVerificationFixture",
        "ProviderVerificationReceipt",
        "ProviderVerificationReport",
        "UncertaintySemantics",
        "UnknownProviderError",
        "UtilityFn",
        "connect_forecast",
        "connect_learner",
        "connect_to_decision",
        "forecast_quantity",
        "nuisance_quantity",
        "VerifiedRequest",
        "providers",
    },
    "gcm": {
        "SourcePosterior",
        "MechanismPosterior",
        "anomaly_attribution_discovered",
        "attribute_distribution_change_discovered",
        "attribute_paths_discovered",
        "fit_gcm_discovered",
        "GraphFalsification",
        "MarkovImplicationTest",
        "evaluate_graph",
        "ComponentUncertainty",
        "IntrinsicInfluence",
        "SourceInfluence",
        "intrinsic_influence",
        "fitted_intrinsic_influence",
    },
    "graph": {
        "Admg",
        "Cpdag",
        "Dag",
        "Pag",
        "PagCompletions",
        "TemporalAdmg",
        "TemporalCpdag",
        "TemporalDag",
        "TemporalPag",
        "cpdag_oriented_edges",
        "discovery_to_dag",
        "pag_completions",
        "TieredBackground",
        "WithinTier",
    },
    "policy": {
        "BinaryPolicy",
        "ConditionalDoseResponse",
        "ConditionalDoseResponseEstimate",
        "ConditionalDoseResponsePoint",
        "DoublyRobustPolicyEvaluation",
        "FiniteClassRegretEvaluation",
        "FixedDosePolicyValueEstimate",
        "MultiActionCatePoint",
        "MultiActionPolicy",
        "MultiActionPolicyValue",
        "PolicyEvaluation",
        "PolicyValue",
        "UpliftBin",
        "evaluate_policy_doubly_robust",
        "evaluate_multi_action_policy",
        "evaluate_policy",
        "uplift_by_score",
    },
    "factorial": {"FactorialDesign", "FactorialEstimate", "estimate"},
    "quasi": {
        "DifferenceInDifferences",
        "DifferenceInDifferencesEstimate",
        "FuzzyRegressionDiscontinuity",
        "GroupTimeATT",
        "IvBounds",
        "IvBoundsEstimate",
        "IvBoundsInterval",
        "IvBoundsPosterior",
        "LocalPolynomialRatioEstimate",
        "PanelDifferenceInDifferences",
        "PanelDifferenceInDifferencesEstimate",
        "PeriodHistoryMatch",
        "PeriodHistoryMatchEstimate",
        "RegressionKink",
        "SharpRegressionDiscontinuity",
        "ObservedWindowSupport",
        "StaggeredAdoption",
        "StaggeredAdoptionEstimate",
        "StaggeredEventStudyEstimate",
        "StaggeredEventTimeEffect",
        "SyntheticControl",
        "SyntheticControlEstimate",
        "SyntheticDifferenceInDifferences",
        "SyntheticDifferenceInDifferencesEstimate",
        "AugmentedPanelDiD",
        "AugmentedPanelDiDEstimate",
        "StaggeredRollout",
        "CovariateAdjustedDiD",
        "DesignEffect",
        "QuasiRolloutEstimate",
        "estimate_did",
        "estimate_group_time_att",
        "CategoricalDidContrast",
        "CategoricalDidEstimate",
        "CategoricalDidResult",
        "CategoricalDifferenceInDifferences",
        "estimate_categorical_did",
    },
    "temporal_designs": {
        "DoseExcursion",
        "FactorialExcursion",
        "InterferenceExcursion",
        "LocalQuadraticDoseGrid",
        "MultiArmExcursion",
        "ObservationalExcursion",
        "ObservationalRegimeContrast",
        "OutcomeMisclassification",
        "RegimeSurvivalContrast",
        "SmoothedDoseContrast",
        "SmoothedDoseCurve",
        "TemporalDesignEstimate",
        "TemporalDesignResult",
        "TwoArmExcursion",
        "estimate_temporal_design",
    },
    "temporal_panel": {
        "Event",
        "LongitudinalInputs",
        "Opportunity",
        "PanelRow",
        "PeriodGrid",
        "PreparedPanel",
        "prepare_panel",
    },
    "regimes": {
        "TrajectorySurvivalIntervals",
        "trajectory_hazard_credible_interval",
        "trajectory_survival_bootstrap",
        "trajectory_survival_contrast",
        "LongitudinalRegime",
        "LongitudinalRegimeEstimate",
        "SequentialContrast",
        "SequentialContrastEstimate",
        "DoublyRobustRegimeValue",
        "GFormulaValue",
        "HistoryPolicy",
        "Regime",
        "RegimeValue",
        "evaluate_regime_value",
        "evaluate_sequential_doubly_robust",
        "evaluate_sequential_gformula",
        "MarginalStructuralModelResult",
        "FittedRegimeQ",
        "FixedScheduleContrasts",
        "LearnedScheduleClass",
        "LongitudinalCalibrationDesign",
        "LongitudinalScheduleResult",
        "ScheduleContrast",
        "ScheduleLearningResult",
    },
    "survival": {
        "CompetingRisksOutcome",
        "CumulativeIncidenceEstimate",
        "IPCWCumulativeIncidenceEstimate",
        "IPCWSurvivalEstimate",
        "KnownCensoringSurvival",
        "SurvivalDifferenceBand",
        "SurvivalEstimate",
        "SurvivalOutcome",
        "estimate_cumulative_incidence_ipcw",
        "estimate_survival_ipcw",
        "StratifiedCensoringSurvival",
    },
    "priors": {
        "BandwidthSensitivityRow",
        "KernelFamily",
        "TargetOverlap",
        "TransportKernel",
        "compose_external_priors_for_target",
        "transport_bandwidth_sensitivity",
        "MappedPosteriorPrior",
        "mapped_posterior_transfer",
        "AlphaSensitivity",
        "BetaBinomialPosterior",
        "BetaHyperparameters",
        "CompatibilityReport",
        "ComposedPrior",
        "ConflictPolicy",
        "DesignVariable",
        "EstimandFingerprint",
        "ExternalPriorSourceSpec",
        "ExternalPriorWeight",
        "GammaHyperparameters",
        "GammaPoissonPosterior",
        "POPULATION_TAG_KEY",
        "PriorCatalog",
        "PriorMapping",
        "PriorSource",
        "PredictiveCounts",
        "PriorSourceMeta",
        "SelectAlpha",
        "SelectedAlpha",
        "TransportPolicy",
        "beta_binomial_posterior",
        "beta_from_mean_and_ess",
        "beta_from_moments",
        "compose_external_priors",
        "exceedance_posterior",
        "gamma_from_mean_and_ess",
        "gamma_from_moments",
        "gamma_poisson_posterior",
        "populations_from_prior_sources",
        "select_alpha_beta_binomial",
        "select_alpha_gamma_poisson",
        "select_alpha_linear",
        "BetaSource",
        "ComposedCountPrior",
        "GammaSource",
        "compose_count_priors",
        "count_prior_wire",
        "select_alpha_prior_beta_binomial",
        "select_alpha_prior_gamma_poisson",
        "select_alpha_prior_linear",
    },
    "state": {
        "CancellationToken",
        "CausalState",
        "GraphScoreCache",
        "RefreshMutation",
        "RefreshObservation",
        "RefreshSummary",
        "RetainedBootstrap",
        "RetainedRefresh",
        "RetentionPolicy",
        "RollingMechanismDiagnostics",
        "SpillRegistry",
        "SpilledBootstrap",
        "SpilledRefresh",
        "antecedent_state_append",
        "publish_recomputed_results",
        "result_lineage_fingerprint",
    },
    "validation": {
        "PreparedSensitivity",
        "prepare",
        "validator",
        "AssumptionRange",
        "LocalPriorSensitivity",
        "LocalPriorSensitivityPoint",
        "OvbBenchmark",
        "OvbContour",
        "OvbPoint",
        "OvbProfile",
        "RangePoint",
        "RefutationTarget",
        "RefuterRefusal",
        "SensitivityResult",
        "TargetCheck",
        "TargetRefutation",
        "amplify",
        "derivative_consistency",
        "evalue",
        "evalue_posterior",
        "evalue_vector",
        "local_linearity",
        "local_prior_sensitivity",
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
        "TargetRefutationSpec",
        "refute_target",
        "retained_omitted_variable_bias_profile",
    },
    "transport.advanced": {
        "PreparedCatalogInspection",
        "PreparedZEvidencePlan",
        "PreparedZFailureSnapshot",
        "PreparedStudyPlan",
        "prepare",
        "AdjustedContrast",
        "AugmentedResponseGrid",
        "ClassicalTransportIdentification",
        "CompiledAugmentedResponseGrid",
        "CompiledTransportScenarios",
        "CompletionCounts",
        "CompletionEvidence",
        "CompletionPoint",
        "CompletionReceipt",
        "ConditionalTransportQuery",
        "ConsumedPeriodRefresh",
        "CounterfactualEvent",
        "CounterfactualTransportDecision",
        "CounterfactualTransportDerivation",
        "CounterfactualTransportQuery",
        "CounterfactualTransportResult",
        "CounterfactualTransportSource",
        "CounterfactualWorld",
        "CpdagCompletion",
        "CpdagScenarioRefusal",
        "CpdagScenarioResult",
        "DirectFormula",
        "DoseBasis",
        "Environment",
        "EstimatorMenu",
        "EstimatorMenuEntry",
        "EvidenceCatalog",
        "EvidenceCatalogDelta",
        "EvidenceRegime",
        "ExactDiscreteLaw",
        "ExactTransportData",
        "ExactTransportDistribution",
        "ExactTransportQuery",
        "GaussianTransportPrior",
        "IDENTIFICATION_STATUSES",
        "InitialStateLaw",
        "JointCellsLearnersEstimate",
        "JointDeviation",
        "JointSensitivityIntervalArtifact",
        "JointTransportIdentity",
        "JointTransportPosterior",
        "JointTransportPriors",
        "JointTransportSource",
        "JointTransportTarget",
        "LEGACY_IDENTIFICATION_STATUSES",
        "LearnedContinuousEstimate",
        "LearnedContinuousOptions",
        "LearnedTrialEstimate",
        "LinearScore",
        "MeanEnvelope",
        "MissingEvidenceCertificate",
        "MixedSourceQuery",
        "MultiSourceZTransportQuery",
        "NestedFisherCandidate",
        "NestedMarkovPosteriorCandidate",
        "NestedMarkovPrior",
        "NonTransportableCertificate",
        "NotCertifiedCertificate",
        "ObservationRecoveryQuery",
        "PORTABLE_PREDICTION_MAP",
        "PartiallyObservedVariable",
        "PeriodPrior",
        "PeriodRefresh",
        "PeriodRefreshOutcome",
        "PeriodRefreshSummary",
        "PeriodRowCounts",
        "PeriodWindow",
        "PopulationFactor",
        "PreparedLearnedContinuous",
        "PreparedSmoothedDose",
        "RecursiveFactorizationFormula",
        "RegimeBinding",
        "RegimeSample",
        "RowTable",
        "SampledCountTable",
        "SampledCounterfactualTransportEstimate",
        "SampledRecoveryCandidate",
        "SampledRecoveryIdentity",
        "SampledTableKey",
        "SampledTransportLimits",
        "SamplingOverlap",
        "ScenarioCovarianceRefusal",
        "ScenarioCovarianceResult",
        "ScenarioEstimator",
        "ScoreTerm",
        "SelectionDiagram",
        "SelectionOverlap",
        "SmoothedDoseData",
        "SmoothedDoseEstimate",
        "SmoothedDoseGridPoint",
        "SmoothedDoseLearnersEstimate",
        "SmoothedDoseOptions",
        "SmoothedDosePosterior",
        "SmoothedDosePosteriorModel",
        "SmoothedDoseQuery",
        "StandardizationFormula",
        "StatisticalTransportData",
        "StatisticalTransportDistribution",
        "StatisticalTransportQuery",
        "StructuralEnvelope",
        "StudyCandidate",
        "TemporalExtensionRefusal",
        "TemporalInitialStateResult",
        "TemporalIntervalCandidate",
        "TemporalPremises",
        "TemporalRefreshResult",
        "TemporalSequenceSpec",
        "TemporalUnitPanel",
        "TemporalWindow",
        "TransportCertificate",
        "TransportIdentification",
        "TransportQuery",
        "TransportResponseGrid",
        "TransportResponseGridQuery",
        "TransportScenario",
        "TransportScenarioRefusal",
        "TransportScenarioSet",
        "TrialAipwData",
        "TrialAipwLearnersEstimate",
        "TrialAipwQuery",
        "TrialNuisanceDiagnostics",
        "TrialTransportEstimate",
        "UnrolledSequence",
        "UnseenCellRule",
        "VariableCoordinate",
        "ZTransportCandidate",
        "ZTransportQuery",
        "ZTransportSensitivityResult",
        "ZTransportSource",
        "analyze_joint_cells",
        "analyze_smoothed_dose",
        "analyze_trial_aipw",
        "binary_nested_markov",
        "binary_nested_markov_fisher_interval",
        "compile_augmented_response_grid",
        "compile_transport_scenarios",
        "consume_admg_conditional_obstruction_artifact",
        "consume_admg_conditional_transport_artifact",
        "consume_counterfactual_transport_artifact",
        "consume_cpdag_scenarios_artifact",
        "consume_exact",
        "consume_identification",
        "consume_joint_mechanism_sensitivity_artifact",
        "consume_joint_sensitivity_interval",
        "consume_joint_transport_posterior",
        "consume_learned_continuous",
        "consume_mixed_source_artifact",
        "consume_multi_source_z_transport_artifact",
        "consume_observation_recovery_artifact",
        "consume_period_refresh_artifact",
        "consume_response_grid",
        "consume_sampled_counterfactual_transport_artifact",
        "consume_scenario_covariance_artifact",
        "consume_smoothed_dose",
        "consume_smoothed_dose_posterior",
        "consume_statistical",
        "consume_temporal_initial_state_artifact",
        "consume_temporal_refresh_artifact",
        "consume_temporal_transport_artifact",
        "consume_transport_scenarios_artifact",
        "consume_z_transport_artifact",
        "consume_z_transport_sensitivity_artifact",
        "cpdag_completion_scenarios",
        "estimate_augmented_response_grid",
        "estimate_trial_effect",
        "estimator_menu",
        "evaluate_exact",
        "evaluate_statistical_grid",
        "export_joint_mechanism_sensitivity",
        "export_joint_sensitivity_interval",
        "identification_status",
        "identify",
        "identify_admg_conditional_transport",
        "identify_classical",
        "identify_counterfactual",
        "identify_meta",
        "identify_mixed_source_transport",
        "identify_multi_source_z_transport",
        "identify_observation_recovery",
        "identify_z_transport",
        "inspect_catalog",
        "inspect_proof_graph",
        "joint_bayesian_transport",
        "joint_mechanism_sensitivity",
        "joint_mechanism_sensitivity_interval",
        "learned_joint_transport",
        "plan_studies",
        "plan_z_transport_evidence",
        "prepare_learned_continuous",
        "prepare_smoothed_dose",
        "prepare_temporal_transport_sequence",
        "prepare_transport_scenarios",
        "reload_lowered_expression",
        "reload_lowered_program",
        "replay_study_plan",
        "replay_z_transport_proposal",
        "restore_lowered_program",
        "sampled_observation_recovery",
        "scenario_shared_covariance",
        "smoothed_dose_estimator_menu",
        "temporal_dependent_interval",
        "temporal_initial_state",
        "temporal_new_period_refresh",
        "unroll_two_slice",
    },
}


def test_root_all_is_the_documented_set_without_duplicates_and_every_name_resolves():
    assert set(antecedent.__all__) == _EXPECTED_ALL
    assert len(antecedent.__all__) == len(set(antecedent.__all__))
    for name in sorted(_EXPECTED_ALL):
        assert hasattr(antecedent, name), f"antecedent.{name} is in __all__ but does not resolve"


@pytest.mark.parametrize("name", sorted(_EXPECTED_UNLISTED_BUT_REACHABLE))
def test_every_deliberately_unlisted_name_still_resolves(name):
    """These stay off `__all__` on purpose, but must still be reachable.

    ``antecedent.estimators`` unreachable (defect this test file guards
    against) would fail silently here before this fix: ``import antecedent;
    antecedent.estimators`` raised ``AttributeError`` even though
    ``from antecedent.estimators import LinearAdjustment`` worked fine.
    """
    assert hasattr(antecedent, name), f"antecedent.{name} should be reachable but does not resolve"
    assert name not in antecedent.__all__, f"antecedent.{name} should not be in __all__"


def _deliberate_unlisted_reachable_imports_from_init_py() -> set[str]:
    """Parse ``__init__.py`` for its ``from . import X as X`` block.

    That self-aliased spelling (``as X`` repeating the imported name) is what
    marks a stage-module import as the deliberate "reachable but outside
    ``__all__``" family in this file -- as opposed to plain ``from . import
    (a, b, c)`` (the root-exported stage modules, no alias) or ``from
    ._native import name as name`` (re-exported constants/classes, not this
    package's own submodules). Deriving the set this way means a future
    ``from . import newmod as newmod`` line added to that block, without a
    matching update here, fails this test instead of silently drifting.
    """

    source = read_text(Path(antecedent.__file__))
    tree = ast.parse(source, filename=antecedent.__file__)
    names: set[str] = set()
    for node in ast.walk(
        ast.Module(
            body=[
                node
                for node in tree.body
                if not (
                    isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name)
                    and node.test.id == "_TYPE_CHECKING"
                )
            ],
            type_ignores=[],
        )
    ):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module is not None or node.level != 1:
            continue  # not a plain `from . import ...`
        for alias in node.names:
            if alias.asname == alias.name:
                names.add(alias.name)
    return names


def test_unlisted_but_reachable_set_matches_init_py():
    """Defects 3 & 4, guarded structurally: this set must track `__init__.py`.

    Before this fix, `_EXPECTED_UNLISTED_BUT_REACHABLE` was a hand-maintained
    list that had already drifted from `__init__.py` twice (missing both
    `intervention` and `artifacts`). This test makes that drift impossible to
    reintroduce silently: it derives the actual deliberate-import block from
    the source rather than trusting a second hand-copied list.
    """
    assert _deliberate_unlisted_reachable_imports_from_init_py() == _EXPECTED_UNLISTED_BUT_REACHABLE


@pytest.mark.parametrize("module_name", sorted(_EXPECTED_STAGE_ALL))
def test_stage_module_all_is_frozen(module_name):
    module = importlib.import_module(f"antecedent.{module_name}")
    actual = tuple(module.__all__)
    assert len(actual) == len(set(actual)), f"antecedent.{module_name}.__all__ has duplicates"
    assert set(actual) == _EXPECTED_STAGE_ALL[module_name]


@pytest.mark.parametrize(
    ("module_name", "name"),
    [
        ("interference", "InterferencePointwiseInterval"),
        ("handoff", "AdjustmentProviderAdapter"),
    ],
)
def test_public_result_types_are_listed_in_their_module_all(module_name, name):
    """A public type a result hands back is exported by its module's ``__all__``."""
    module = importlib.import_module(f"antecedent.{module_name}")
    assert name in module.__all__
    assert getattr(module, name) is not None


def test_handoff_econml_names_are_aliases():
    """Neutral names are the API; EconML names remain the same objects."""
    handoff = importlib.import_module("antecedent.handoff")
    assert handoff.adjustment is handoff.econml
    assert handoff.AdjustmentHandoff is handoff.EconMLSpec
    assert handoff.AdjustmentProviderAdapter is handoff.EconMLProviderAdapter
    for name in (
        "AdjustmentHandoff",
        "AdjustmentProviderAdapter",
        "adjustment",
        "EconMLSpec",
        "EconMLProviderAdapter",
        "econml",
    ):
        assert name in handoff.__all__


# --- 3. Retired-name migration signpost (`__getattr__` in `__init__.py`). ---------


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("prior_bank", "renamed to antecedent.priors"),
        ("discover_pc", "discovery config dataclasses"),
        ("this_name_was_never_a_thing", "no attribute 'this_name_was_never_a_thing'"),
    ],
    ids=["retired-module-rename", "retired-discover-function", "unknown-name-plain-error"],
)
def test_module_getattr_signposts_retired_names_and_rejects_unknown_ones(name, message):
    with pytest.raises(AttributeError, match=message):
        getattr(antecedent, name)


# --- 4. Defect 6 smoke test: GCM discovered-attribution helpers reuse the fit. ----
#
# `attribute_paths_discovered` / `anomaly_attribution_discovered` /
# `attribute_distribution_change_discovered` in `antecedent/gcm.py` used to
# call `fit_gcm_discovered` and discard the fitted model, then re-derive edges
# and call a native `attribute_*` free function that re-fits internally —
# silent double work, and none of the three had a caller or test. This is a
# smoke test for one of them (per the fix, they now call the fitted model's
# own method instead of the free function).


def test_attribute_paths_discovered_runs_end_to_end():
    n = 400
    rng = np.random.default_rng(7)
    # Non-Gaussian noise so LiNGAM can orient (matches test_gcm_discovered.py's pattern).
    z = rng.uniform(-1.0, 1.0, size=n)
    t = 0.8 * z + rng.uniform(-1.0, 1.0, size=n)
    y = 1.5 * t + 0.6 * z + rng.uniform(-1.0, 1.0, size=n)
    data = {"z": z, "t": t, "y": y}
    # A single source: `attribute_paths` rejects sources where one is a
    # directed ancestor of another (z -> t here), so ["z", "t"] would raise
    # CausalAttributionError — a pre-existing native constraint, not part of
    # what this smoke test is checking.
    result, edges = antecedent.gcm.attribute_paths_discovered(
        data,
        discovery=antecedent.discovery.LiNGAM(),
        sources=["z"],
        outcome="y",
        execution=antecedent.Execution(seed=1),
    )
    # The generating graph is z -> t -> y with the direct z -> y edge; LiNGAM recovers all three.
    assert set(edges) == {("z", "t"), ("z", "y"), ("t", "y")}
    assert len(edges) == 3
    assert np.isfinite(result.total_change)
    assert result.total_change != 0.0


def test_every_lazy_module_has_a_static_type_declaration():
    tree = ast.parse(read_text(Path(antecedent.__file__)))
    declarations = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "_TYPE_CHECKING"
        for statement in node.body
        if isinstance(statement, ast.ImportFrom)
        and statement.level == 1
        and statement.module is None
        for alias in statement.names
    }
    assert set(antecedent._LAZY_MODULES) <= declarations
