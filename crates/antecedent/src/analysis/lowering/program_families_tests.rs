//! Pins every program family's stable names, plan route and family, so a change to the
//! program-family table that would move an identity byte fails here.
//!
//! The literals are the names the hand-written arms carried before the table generated
//! them. `ProgramCell::as_str` and `PlanRoute::as_str` feed claim ids, contract seals and
//! evidence manifests: a literal here changes only with a re-earn of every record it names.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use crate::analysis::lowering::PlanRoute as R;
use crate::planner::lowered::ProgramCell as C;
use crate::planner::plan_view::RouteFamily as F;
use crate::support::units_generated::unit_of;

/// Every program family, in table order: its cell, its plan route, the stable name both
/// write (the two spellings agree for every family) and the family that lowers it.
const PINNED: &[(C, R, &str, F)] = &[
    (C::ObservationalPolicy, R::ObservationalPolicy, "ObservationalPolicy", F::DesignBased),
    (C::DeclaredObservation, R::DeclaredObservation, "DeclaredObservation", F::Structural),
    (
        C::ObservationPosteriorUpdate,
        R::ObservationPosteriorUpdate,
        "ObservationPosteriorUpdate",
        F::Structural,
    ),
    (
        C::ObservationEvidenceRequirement,
        R::ObservationEvidenceRequirement,
        "ObservationEvidenceRequirement",
        F::Structural,
    ),
    (
        C::JointMeasuredObservation,
        R::JointMeasuredObservation,
        "JointMeasuredObservation",
        F::Structural,
    ),
    (
        C::DependentMeasuredObservation,
        R::DependentMeasuredObservation,
        "DependentMeasuredObservation",
        F::Structural,
    ),
    (
        C::FittedDependentMeasuredObservation,
        R::FittedDependentMeasuredObservation,
        "FittedDependentMeasuredObservation",
        F::Structural,
    ),
    (
        C::CyclicActionWorldDecision,
        R::CyclicActionWorldDecision,
        "CyclicActionWorldDecision",
        F::Cyclic,
    ),
    (
        C::CyclicPosteriorActionDecision,
        R::CyclicPosteriorActionDecision,
        "CyclicPosteriorActionDecision",
        F::Cyclic,
    ),
    (
        C::CyclicTargetFeedbackDecision,
        R::CyclicTargetFeedbackDecision,
        "CyclicTargetFeedbackDecision",
        F::Cyclic,
    ),
    (
        C::BridgeTransportDecision,
        R::BridgeTransportDecision,
        "BridgeTransportDecision",
        F::Structural,
    ),
    (
        C::BridgeTransportPremiseAssessment,
        R::BridgeTransportPremiseAssessment,
        "BridgeTransportPremiseAssessment",
        F::Structural,
    ),
    (
        C::AssessedBridgeTransportDecision,
        R::AssessedBridgeTransportDecision,
        "AssessedBridgeTransportDecision",
        F::Structural,
    ),
    (
        C::AssessedBridgeRobustDecision,
        R::AssessedBridgeRobustDecision,
        "AssessedBridgeRobustDecision",
        F::Structural,
    ),
    (
        C::AssessedBridgePosteriorDecision,
        R::AssessedBridgePosteriorDecision,
        "AssessedBridgePosteriorDecision",
        F::Structural,
    ),
    (
        C::JointTransportEffectDecision,
        R::JointTransportEffectDecision,
        "JointTransportEffectDecision",
        F::Structural,
    ),
    (
        C::TrialIpwTransportDecision,
        R::TrialIpwTransportDecision,
        "TrialIpwTransportDecision",
        F::Structural,
    ),
    (
        C::TrialIpwPredictiveDecision,
        R::TrialIpwPredictiveDecision,
        "TrialIpwPredictiveDecision",
        F::Structural,
    ),
    (
        C::JointTransportPredictiveDecision,
        R::JointTransportPredictiveDecision,
        "JointTransportPredictiveDecision",
        F::Structural,
    ),
    (C::TemporalPathTransport, R::TemporalPathTransport, "TemporalPathTransport", F::Temporal),
    (
        C::SampledTemporalPathTransport,
        R::SampledTemporalPathTransport,
        "SampledTemporalPathTransport",
        F::Temporal,
    ),
    (
        C::ContinuousChainTransport,
        R::ContinuousChainTransport,
        "ContinuousChainTransport",
        F::Temporal,
    ),
    (
        C::SamplingAssumptionUnion,
        R::SamplingAssumptionUnion,
        "SamplingAssumptionUnion",
        F::PropagationChain,
    ),
    (
        C::IidSamplingAssumptionUnion,
        R::IidSamplingAssumptionUnion,
        "IidSamplingAssumptionUnion",
        F::PropagationChain,
    ),
    (
        C::ClusterSamplingAssumptionUnion,
        R::ClusterSamplingAssumptionUnion,
        "ClusterSamplingAssumptionUnion",
        F::PropagationChain,
    ),
    (
        C::MovingBlockSamplingAssumptionUnion,
        R::MovingBlockSamplingAssumptionUnion,
        "MovingBlockSamplingAssumptionUnion",
        F::PropagationChain,
    ),
    (
        C::StratifiedClusterSamplingAssumptionUnion,
        R::StratifiedClusterSamplingAssumptionUnion,
        "StratifiedClusterSamplingAssumptionUnion",
        F::PropagationChain,
    ),
    (
        C::StratifiedMovingBlockSamplingAssumptionUnion,
        R::StratifiedMovingBlockSamplingAssumptionUnion,
        "StratifiedMovingBlockSamplingAssumptionUnion",
        F::PropagationChain,
    ),
    (
        C::PanelBlockSamplingAssumptionUnion,
        R::PanelBlockSamplingAssumptionUnion,
        "PanelBlockSamplingAssumptionUnion",
        F::PropagationChain,
    ),
    (C::PolicySubsampling, R::PolicySubsampling, "PolicySubsampling", F::DesignBased),
    (
        C::SequentialPolicyReliability,
        R::SequentialPolicyReliability,
        "SequentialPolicyReliability",
        F::DesignBased,
    ),
    (C::BundleRecomputation, R::BundleRecomputation, "BundleRecomputation", F::PropagationChain),
    (
        C::BridgeIntervalThreshold,
        R::BridgeIntervalThreshold,
        "BridgeIntervalThreshold",
        F::PropagationChain,
    ),
    (
        C::TrialBridgePercentileInterval,
        R::TrialBridgePercentileInterval,
        "TrialBridgePercentileInterval",
        F::PropagationChain,
    ),
    (
        C::PosteriorAffineBridge,
        R::PosteriorAffineBridge,
        "PosteriorAffineBridge",
        F::PropagationChain,
    ),
    (C::JointOutcomeBridge, R::JointOutcomeBridge, "JointOutcomeBridge", F::PropagationChain),
    (C::IdentifiedSetBridge, R::IdentifiedSetBridge, "IdentifiedSetBridge", F::PropagationChain),
    (
        C::SamplingDistributionBridge,
        R::SamplingDistributionBridge,
        "SamplingDistributionBridge",
        F::PropagationChain,
    ),
    (
        C::BridgeBundleRecomputation,
        R::BridgeBundleRecomputation,
        "BridgeBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::CyclicPosteriorBundleRecomputation,
        R::CyclicPosteriorBundleRecomputation,
        "CyclicPosteriorBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::CyclicPosteriorNodeBundleRecomputation,
        R::CyclicPosteriorNodeBundleRecomputation,
        "CyclicPosteriorNodeBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::TrialIpwNodeBundleRecomputation,
        R::TrialIpwNodeBundleRecomputation,
        "TrialIpwNodeBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::GraphImputationTransportNodeBundleRecomputation,
        R::GraphImputationTransportNodeBundleRecomputation,
        "GraphImputationTransportNodeBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::JointTransportEffectNodeBundleRecomputation,
        R::JointTransportEffectNodeBundleRecomputation,
        "JointTransportEffectNodeBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::JointTransportPredictiveNodeDecisionBundleRecomputation,
        R::JointTransportPredictiveNodeDecisionBundleRecomputation,
        "JointTransportPredictiveNodeDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::TrialIpwPredictiveNodeDecisionBundleRecomputation,
        R::TrialIpwPredictiveNodeDecisionBundleRecomputation,
        "TrialIpwPredictiveNodeDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::CyclicTargetFeedbackNodeDecisionBundleRecomputation,
        R::CyclicTargetFeedbackNodeDecisionBundleRecomputation,
        "CyclicTargetFeedbackNodeDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::GraphImputationPredictiveNodeDecisionBundleRecomputation,
        R::GraphImputationPredictiveNodeDecisionBundleRecomputation,
        "GraphImputationPredictiveNodeDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::AssessedBridgePosteriorNodeDecisionBundleRecomputation,
        R::AssessedBridgePosteriorNodeDecisionBundleRecomputation,
        "AssessedBridgePosteriorNodeDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::SequentialPolicyReliabilityNodeBundleRecomputation,
        R::SequentialPolicyReliabilityNodeBundleRecomputation,
        "SequentialPolicyReliabilityNodeBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::JointComponentPosteriorDecision,
        R::JointComponentPosteriorDecision,
        "JointComponentPosteriorDecision",
        F::PropagationChain,
    ),
    (
        C::BoundedComponentPosteriorDecision,
        R::BoundedComponentPosteriorDecision,
        "BoundedComponentPosteriorDecision",
        F::PropagationChain,
    ),
    (
        C::PosteriorDecisionBundleRecomputation,
        R::PosteriorDecisionBundleRecomputation,
        "PosteriorDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::IntegratedScheduleDecision,
        R::IntegratedScheduleDecision,
        "IntegratedScheduleDecision",
        F::PropagationChain,
    ),
    (
        C::CohortDecisionBundleRecomputation,
        R::CohortDecisionBundleRecomputation,
        "CohortDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::CounterfactualTransportDecisionBundleRecomputation,
        R::CounterfactualTransportDecisionBundleRecomputation,
        "CounterfactualTransportDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::PatientSurrogateIdentification,
        R::PatientSurrogateIdentification,
        "PatientSurrogateIdentification",
        F::DesignBased,
    ),
    (
        C::LedgerPooledDecisionBundleRecomputation,
        R::LedgerPooledDecisionBundleRecomputation,
        "LedgerPooledDecisionBundleRecomputation",
        F::PropagationChain,
    ),
    (
        C::DirectPagIdentification,
        R::DirectPagIdentification,
        "DirectPagIdentification",
        F::Structural,
    ),
    (
        C::LongitudinalJointSensitivity,
        R::LongitudinalJointSensitivity,
        "LongitudinalJointSensitivity",
        F::PropagationChain,
    ),
    (C::GraphImputation, R::GraphImputation, "GraphImputation", F::GraphImputation),
    (
        C::GraphImputationEffectDecision,
        R::GraphImputationEffectDecision,
        "GraphImputationEffectDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationBernoulliPredictiveWorldDecision,
        R::GraphImputationBernoulliPredictiveWorldDecision,
        "GraphImputationBernoulliPredictiveWorldDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationGaussianTargetPredictiveWorldDecision,
        R::GraphImputationGaussianTargetPredictiveWorldDecision,
        "GraphImputationGaussianTargetPredictiveWorldDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationBernoulliPredictiveClusterBootstrapDecision,
        R::GraphImputationBernoulliPredictiveClusterBootstrapDecision,
        "GraphImputationBernoulliPredictiveClusterBootstrapDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationGaussianPredictiveClusterBootstrapDecision,
        R::GraphImputationGaussianPredictiveClusterBootstrapDecision,
        "GraphImputationGaussianPredictiveClusterBootstrapDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationTransportDecision,
        R::GraphImputationTransportDecision,
        "GraphImputationTransportDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationTransportClusterBootstrapDecision,
        R::GraphImputationTransportClusterBootstrapDecision,
        "GraphImputationTransportClusterBootstrapDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationConfoundedTransportDecision,
        R::GraphImputationConfoundedTransportDecision,
        "GraphImputationConfoundedTransportDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationConfoundedTransportClusterBootstrapDecision,
        R::GraphImputationConfoundedTransportClusterBootstrapDecision,
        "GraphImputationConfoundedTransportClusterBootstrapDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationKernelTransportDecision,
        R::GraphImputationKernelTransportDecision,
        "GraphImputationKernelTransportDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationKernelTransportClusterBootstrapDecision,
        R::GraphImputationKernelTransportClusterBootstrapDecision,
        "GraphImputationKernelTransportClusterBootstrapDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationConfoundedKernelTransportClusterBootstrapDecision,
        R::GraphImputationConfoundedKernelTransportClusterBootstrapDecision,
        "GraphImputationConfoundedKernelTransportClusterBootstrapDecision",
        F::GraphImputation,
    ),
    (
        C::GraphImputationMarTransportDecision,
        R::GraphImputationMarTransportDecision,
        "GraphImputationMarTransportDecision",
        F::GraphImputation,
    ),
    (
        C::CategoricalPosteriorCandidate,
        R::CategoricalPosteriorCandidate,
        "CategoricalPosteriorCandidate",
        F::CategoricalPosteriorCandidate,
    ),
    (C::MnarFixedShift, R::MnarFixedShift, "MnarFixedShift", F::DesignBased),
    (C::LatentSoftIntervention, R::LatentSoftIntervention, "LatentSoftIntervention", F::Structural),
    (C::EventProcess, R::EventProcess, "EventProcess", F::Structural),
    (C::JointPanelResponse, R::JointPanelResponse, "JointPanelResponse", F::JointPanel),
    (C::JointPanelTimeVarying, R::JointPanelTimeVarying, "JointPanelTimeVarying", F::JointPanel),
    (C::JointPanelImputation, R::JointPanelImputation, "JointPanelImputation", F::JointPanel),
    (
        C::JointPanelProgramSearch,
        R::JointPanelProgramSearch,
        "JointPanelProgramSearch",
        F::JointPanel,
    ),
    (
        C::JointPanelProgramSelection,
        R::JointPanelProgramSelection,
        "JointPanelProgramSelection",
        F::JointPanel,
    ),
    (C::JointPanelExperiment, R::JointPanelExperiment, "JointPanelExperiment", F::JointPanel),
    (C::JointDesign, R::JointDesign, "JointDesign", F::JointPanel),
    (C::DiscoveryValidation, R::DiscoveryValidation, "DiscoveryValidation", F::Discovery),
    (C::GraphFalsification, R::GraphFalsification, "GraphFalsification", F::Structural),
    (
        C::TransportedPathSpecific,
        R::TransportedPathSpecific,
        "TransportedPathSpecific",
        F::Structural,
    ),
    (C::FittedModelAttribution, R::FittedModelAttribution, "FittedModelAttribution", F::Structural),
    (C::FittedModelSimulation, R::FittedModelSimulation, "FittedModelSimulation", F::Structural),
    (C::LocalCyclicCallback, R::LocalCyclicCallback, "LocalCyclicCallback", F::Cyclic),
    (
        C::SuppliedClaimDecision,
        R::SuppliedClaimDecision,
        "SuppliedClaimDecision",
        F::PropagationChain,
    ),
    (
        C::IdentifiedSetDecision,
        R::IdentifiedSetDecision,
        "IdentifiedSetDecision",
        F::PropagationChain,
    ),
    (C::ContractLawDecision, R::ContractLawDecision, "ContractLawDecision", F::PropagationChain),
    (
        C::DecisionFunctionalValue,
        R::DecisionFunctionalValue,
        "DecisionFunctionalValue",
        F::PropagationChain,
    ),
    (
        C::SupportedInputDecision,
        R::SupportedInputDecision,
        "SupportedInputDecision",
        F::PropagationChain,
    ),
    (C::SensitivityDecision, R::SensitivityDecision, "SensitivityDecision", F::PropagationChain),
    (C::InverseQueryDecision, R::InverseQueryDecision, "InverseQueryDecision", F::PropagationChain),
    (C::DecisionDrawsRanking, R::DecisionDrawsRanking, "DecisionDrawsRanking", F::PropagationChain),
    (C::PriorSignalAdaptation, R::PriorSignalAdaptation, "PriorSignalAdaptation", F::Planning),
    (C::EvidenceObligations, R::EvidenceObligations, "EvidenceObligations", F::Planning),
    (C::FiniteActionDecision, R::FiniteActionDecision, "FiniteActionDecision", F::PropagationChain),
    (C::AdaptivePolicySearch, R::AdaptivePolicySearch, "AdaptivePolicySearch", F::Planning),
    (C::IdentificationRepair, R::IdentificationRepair, "IdentificationRepair", F::Planning),
    (C::StudyAdditionPlanning, R::StudyAdditionPlanning, "StudyAdditionPlanning", F::Planning),
    (
        C::ZTransportEvidencePlanning,
        R::ZTransportEvidencePlanning,
        "ZTransportEvidencePlanning",
        F::Planning,
    ),
    (C::DesignRanking, R::DesignRanking, "DesignRanking", F::Planning),
    (C::ChoiceStudyRanking, R::ChoiceStudyRanking, "ChoiceStudyRanking", F::Planning),
    (
        C::StructureIdentification,
        R::StructureIdentification,
        "StructureIdentification",
        F::Planning,
    ),
    (
        C::ClassicalTransportIdentification,
        R::ClassicalTransportIdentification,
        "ClassicalTransportIdentification",
        F::DesignBased,
    ),
    (
        C::ZTransportIdentification,
        R::ZTransportIdentification,
        "ZTransportIdentification",
        F::DesignBased,
    ),
    (
        C::MzTransportIdentification,
        R::MzTransportIdentification,
        "MzTransportIdentification",
        F::DesignBased,
    ),
    (
        C::MixedSourceIdentification,
        R::MixedSourceIdentification,
        "MixedSourceIdentification",
        F::DesignBased,
    ),
    (
        C::AdmgConditionalTransportIdentification,
        R::AdmgConditionalTransportIdentification,
        "AdmgConditionalTransportIdentification",
        F::DesignBased,
    ),
    (
        C::CounterfactualTransportIdentification,
        R::CounterfactualTransportIdentification,
        "CounterfactualTransportIdentification",
        F::DesignBased,
    ),
    (
        C::ObservationRecoveryIdentification,
        R::ObservationRecoveryIdentification,
        "ObservationRecoveryIdentification",
        F::DesignBased,
    ),
    (
        C::ChainRecoveryIdentification,
        R::ChainRecoveryIdentification,
        "ChainRecoveryIdentification",
        F::DesignBased,
    ),
    (C::DescriptiveComparison, R::DescriptiveComparison, "DescriptiveComparison", F::DesignBased),
    (C::MatchedCaseControl, R::MatchedCaseControl, "MatchedCaseControl", F::DesignBased),
    (
        C::TemporalLinearPrediction,
        R::TemporalLinearPrediction,
        "TemporalLinearPrediction",
        F::Associational,
    ),
    (C::SampleSplitEffect, R::SampleSplitEffect, "SampleSplitEffect", F::Structural),
    (
        C::SampleSplitParentSetEffect,
        R::SampleSplitParentSetEffect,
        "SampleSplitParentSetEffect",
        F::Structural,
    ),
    (
        C::NestedMarkovFisherInterval,
        R::NestedMarkovFisherInterval,
        "NestedMarkovFisherInterval",
        F::Structural,
    ),
    (C::NestedMarkovPosterior, R::NestedMarkovPosterior, "NestedMarkovPosterior", F::Structural),
    (C::LearnedJointTransport, R::LearnedJointTransport, "LearnedJointTransport", F::Structural),
    (C::JointBayesianTransport, R::JointBayesianTransport, "JointBayesianTransport", F::Structural),
    (
        C::SharedScenarioCovariance,
        R::SharedScenarioCovariance,
        "SharedScenarioCovariance",
        F::Structural,
    ),
    (
        C::ExternalFeedbackEquilibrium,
        R::ExternalFeedbackEquilibrium,
        "ExternalFeedbackEquilibrium",
        F::Cyclic,
    ),
    (
        C::SampledCounterfactualTransport,
        R::SampledCounterfactualTransport,
        "SampledCounterfactualTransport",
        F::Structural,
    ),
    (
        C::SampledCounterfactualTransportInterval,
        R::SampledCounterfactualTransportInterval,
        "SampledCounterfactualTransportInterval",
        F::Structural,
    ),
    (
        C::SampledObservationRecovery,
        R::SampledObservationRecovery,
        "SampledObservationRecovery",
        F::Structural,
    ),
    (
        C::MeasuredSampledObservationRecovery,
        R::MeasuredSampledObservationRecovery,
        "MeasuredSampledObservationRecovery",
        F::Structural,
    ),
    (
        C::ChainObservationRecovery,
        R::ChainObservationRecovery,
        "ChainObservationRecovery",
        F::Structural,
    ),
    (
        C::ExposureMisclassificationCorrection,
        R::ExposureMisclassificationCorrection,
        "ExposureMisclassificationCorrection",
        F::Associational,
    ),
    (
        C::SoftExposureCorrection,
        R::SoftExposureCorrection,
        "SoftExposureCorrection",
        F::Associational,
    ),
    (
        C::DetectionDependentPrevalenceCorrection,
        R::DetectionDependentPrevalenceCorrection,
        "DetectionDependentPrevalenceCorrection",
        F::Associational,
    ),
    (
        C::RepeatCodingsLatentClass,
        R::RepeatCodingsLatentClass,
        "RepeatCodingsLatentClass",
        F::Associational,
    ),
    (
        C::MeasuredExposureImputation,
        R::MeasuredExposureImputation,
        "MeasuredExposureImputation",
        F::PropagationChain,
    ),
    (
        C::MeasuredExposurePooling,
        R::MeasuredExposurePooling,
        "MeasuredExposurePooling",
        F::PropagationChain,
    ),
    (
        C::PowerPriorBetaSelection,
        R::PowerPriorBetaSelection,
        "PowerPriorBetaSelection",
        F::Associational,
    ),
    (
        C::PowerPriorGammaSelection,
        R::PowerPriorGammaSelection,
        "PowerPriorGammaSelection",
        F::Associational,
    ),
    (
        C::PowerPriorLinearSelection,
        R::PowerPriorLinearSelection,
        "PowerPriorLinearSelection",
        F::Associational,
    ),
    (C::ZTransportEstimate, R::ZTransportEstimate, "ZTransportEstimate", F::DesignBased),
    (
        C::ExternalPriorComposition,
        R::ExternalPriorComposition,
        "ExternalPriorComposition",
        F::Associational,
    ),
    (
        C::ExternalPriorTransport,
        R::ExternalPriorTransport,
        "ExternalPriorTransport",
        F::Associational,
    ),
    (C::TransportResponseGrid, R::TransportResponseGrid, "TransportResponseGrid", F::Structural),
    (C::TransportScenarioSet, R::TransportScenarioSet, "TransportScenarioSet", F::Structural),
    (
        C::MeasurementModelTransport,
        R::MeasurementModelTransport,
        "MeasurementModelTransport",
        F::Structural,
    ),
    (
        C::PooledDifferentialTransport,
        R::PooledDifferentialTransport,
        "PooledDifferentialTransport",
        F::Structural,
    ),
    (
        C::TransportedCohortEffect,
        R::TransportedCohortEffect,
        "TransportedCohortEffect",
        F::Structural,
    ),
    (C::DoseGridBiasAware, R::DoseGridBiasAware, "DoseGridBiasAware", F::DesignBased),
    (
        C::SmoothedDoseLearnerTransport,
        R::SmoothedDoseLearnerTransport,
        "SmoothedDoseLearnerTransport",
        F::DesignBased,
    ),
    (C::ExternalFeedbackFit, R::ExternalFeedbackFit, "ExternalFeedbackFit", F::Cyclic),
    (
        C::AdaptiveResultInterval,
        R::AdaptiveResultInterval,
        "AdaptiveResultInterval",
        F::DesignBased,
    ),
    (C::ChoiceResultInterval, R::ChoiceResultInterval, "ChoiceResultInterval", F::DesignBased),
    (C::CohortMeanInterval, R::CohortMeanInterval, "CohortMeanInterval", F::Structural),
    (C::CountFittedInterval, R::CountFittedInterval, "CountFittedInterval", F::Structural),
    (
        C::TemporalDependentInterval,
        R::TemporalDependentInterval,
        "TemporalDependentInterval",
        F::Temporal,
    ),
    (
        C::MatchedDesignSensitivity,
        R::MatchedDesignSensitivity,
        "MatchedDesignSensitivity",
        F::DesignBased,
    ),
    (
        C::SuppliedEstimateEValue,
        R::SuppliedEstimateEValue,
        "SuppliedEstimateEValue",
        F::PropagationChain,
    ),
    (
        C::ZTransportMechanismSensitivity,
        R::ZTransportMechanismSensitivity,
        "ZTransportMechanismSensitivity",
        F::Structural,
    ),
    (
        C::JointZTransportMechanismSensitivity,
        R::JointZTransportMechanismSensitivity,
        "JointZTransportMechanismSensitivity",
        F::Structural,
    ),
    (
        C::JointZTransportSensitivityInterval,
        R::JointZTransportSensitivityInterval,
        "JointZTransportSensitivityInterval",
        F::Structural,
    ),
    (
        C::DiscoveredClassTransport,
        R::DiscoveredClassTransport,
        "DiscoveredClassTransport",
        F::DesignBased,
    ),
    (
        C::PerPopulationStructureSearch,
        R::PerPopulationStructureSearch,
        "PerPopulationStructureSearch",
        F::Discovery,
    ),
    (
        C::TrialAipwLearnerTransport,
        R::TrialAipwLearnerTransport,
        "TrialAipwLearnerTransport",
        F::DesignBased,
    ),
    (C::JointCellsLearnerFit, R::JointCellsLearnerFit, "JointCellsLearnerFit", F::DesignBased),
    (C::MarkedEventProcess, R::MarkedEventProcess, "MarkedEventProcess", F::Structural),
    (C::HawkesExcitation, R::HawkesExcitation, "HawkesExcitation", F::Structural),
    (C::HawkesParameterBridge, R::HawkesParameterBridge, "HawkesParameterBridge", F::Structural),
    (C::TradeoffLawDecision, R::TradeoffLawDecision, "TradeoffLawDecision", F::PropagationChain),
    (
        C::TradeoffCertifiedLawDecision,
        R::TradeoffCertifiedLawDecision,
        "TradeoffCertifiedLawDecision",
        F::PropagationChain,
    ),
    (
        C::TradeoffStructuralDecision,
        R::TradeoffStructuralDecision,
        "TradeoffStructuralDecision",
        F::PropagationChain,
    ),
    (
        C::TradeoffCertifiedStructuralDecision,
        R::TradeoffCertifiedStructuralDecision,
        "TradeoffCertifiedStructuralDecision",
        F::PropagationChain,
    ),
    (
        C::PreferenceCompatibleSet,
        R::PreferenceCompatibleSet,
        "PreferenceCompatibleSet",
        F::Associational,
    ),
    (C::PreferenceChoiceModel, R::PreferenceChoiceModel, "PreferenceChoiceModel", F::Associational),
    (
        C::PreferenceAttachedDecision,
        R::PreferenceAttachedDecision,
        "PreferenceAttachedDecision",
        F::PropagationChain,
    ),
    (
        C::CertifiedPreferenceAttachedDecision,
        R::CertifiedPreferenceAttachedDecision,
        "CertifiedPreferenceAttachedDecision",
        F::PropagationChain,
    ),
    (
        C::ContractAttachedDecision,
        R::ContractAttachedDecision,
        "ContractAttachedDecision",
        F::PropagationChain,
    ),
    (
        C::JointScenarioAttachedDecision,
        R::JointScenarioAttachedDecision,
        "JointScenarioAttachedDecision",
        F::PropagationChain,
    ),
    (C::EvsiAttachedDecision, R::EvsiAttachedDecision, "EvsiAttachedDecision", F::PropagationChain),
    (
        C::CrossWorldFiniteExecution,
        R::CrossWorldFiniteExecution,
        "CrossWorldFiniteExecution",
        F::Structural,
    ),
    (
        C::GeneralTemporalCounterfactual,
        R::GeneralTemporalCounterfactual,
        "GeneralTemporalCounterfactual",
        F::Temporal,
    ),
    (
        C::SequentialPolicyEvaluation,
        R::SequentialPolicyEvaluation,
        "SequentialPolicyEvaluation",
        F::Structural,
    ),
    (
        C::DecisionReliabilityAssessment,
        R::DecisionReliabilityAssessment,
        "DecisionReliabilityAssessment",
        F::PropagationChain,
    ),
    (
        C::DecisionReliabilityDerivation,
        R::DecisionReliabilityDerivation,
        "DecisionReliabilityDerivation",
        F::PropagationChain,
    ),
    (
        C::TransportAssumptionRange,
        R::TransportAssumptionRange,
        "TransportAssumptionRange",
        F::PropagationChain,
    ),
    (
        C::DiscretizedLinearGaussianBridge,
        R::DiscretizedLinearGaussianBridge,
        "DiscretizedLinearGaussianBridge",
        F::Structural,
    ),
    (
        C::FittedMechanismTransport,
        R::FittedMechanismTransport,
        "FittedMechanismTransport",
        F::Structural,
    ),
    (
        C::TransportedPolicyEvaluation,
        R::TransportedPolicyEvaluation,
        "TransportedPolicyEvaluation",
        F::Structural,
    ),
    (
        C::TemporalPolicyEvaluation,
        R::TemporalPolicyEvaluation,
        "TemporalPolicyEvaluation",
        F::Structural,
    ),
    (C::AdaptiveTrialTransport, R::AdaptiveTrialTransport, "AdaptiveTrialTransport", F::Structural),
    (C::SynthesisPooling, R::SynthesisPooling, "SynthesisPooling", F::Structural),
    (C::SynthesisBorrowing, R::SynthesisBorrowing, "SynthesisBorrowing", F::Structural),
    (
        C::SynthesisTransportedPrior,
        R::SynthesisTransportedPrior,
        "SynthesisTransportedPrior",
        F::Structural,
    ),
    (C::SurrogateBridge, R::SurrogateBridge, "SurrogateBridge", F::Structural),
    (C::NativeCohortFit, R::NativeCohortFit, "NativeCohortFit", F::Structural),
    (C::CompactModelRefit, R::CompactModelRefit, "CompactModelRefit", F::Structural),
    (
        C::TransportedSourceDecision,
        R::TransportedSourceDecision,
        "TransportedSourceDecision",
        F::PropagationChain,
    ),
    (
        C::ComposedSourceInverse,
        R::ComposedSourceInverse,
        "ComposedSourceInverse",
        F::PropagationChain,
    ),
    (C::CohortSourceInverse, R::CohortSourceInverse, "CohortSourceInverse", F::PropagationChain),
    (
        C::TransportedSourceInverse,
        R::TransportedSourceInverse,
        "TransportedSourceInverse",
        F::PropagationChain,
    ),
    (C::FiniteActionInverse, R::FiniteActionInverse, "FiniteActionInverse", F::PropagationChain),
    (
        C::ObservationalScenarioInverse,
        R::ObservationalScenarioInverse,
        "ObservationalScenarioInverse",
        F::PropagationChain,
    ),
    (C::CrossWorldEdgeContrast, R::CrossWorldEdgeContrast, "CrossWorldEdgeContrast", F::Structural),
    (
        C::CounterfactualIdEvaluation,
        R::CounterfactualIdEvaluation,
        "CounterfactualIdEvaluation",
        F::Structural,
    ),
    (C::TypedMechanismFit, R::TypedMechanismFit, "TypedMechanismFit", F::Structural),
    (C::TypedMechanismRefit, R::TypedMechanismRefit, "TypedMechanismRefit", F::Structural),
    (
        C::TypedMechanismTransport,
        R::TypedMechanismTransport,
        "TypedMechanismTransport",
        F::Structural,
    ),
    (C::TypedTransportContrast, R::TypedTransportContrast, "TypedTransportContrast", F::Structural),
    (
        C::TypedTransportUncertainty,
        R::TypedTransportUncertainty,
        "TypedTransportUncertainty",
        F::Structural,
    ),
    (C::TypedTransportInterval, R::TypedTransportInterval, "TypedTransportInterval", F::Structural),
    (
        C::JointLawTransportedSpread,
        R::JointLawTransportedSpread,
        "JointLawTransportedSpread",
        F::PropagationChain,
    ),
    (C::JointLawTransported, R::JointLawTransported, "JointLawTransported", F::PropagationChain),
    (C::JointLawLinearSpread, R::JointLawLinearSpread, "JointLawLinearSpread", F::PropagationChain),
    (
        C::JointLawLinearMoments,
        R::JointLawLinearMoments,
        "JointLawLinearMoments",
        F::PropagationChain,
    ),
    (
        C::JointLawAlignedFunctional,
        R::JointLawAlignedFunctional,
        "JointLawAlignedFunctional",
        F::PropagationChain,
    ),
    (
        C::JointLawFunctionalSpread,
        R::JointLawFunctionalSpread,
        "JointLawFunctionalSpread",
        F::PropagationChain,
    ),
    (C::JointLawExceedance, R::JointLawExceedance, "JointLawExceedance", F::PropagationChain),
    (C::JointLawMixture, R::JointLawMixture, "JointLawMixture", F::PropagationChain),
    (
        C::JointLawDependenceEnvelope,
        R::JointLawDependenceEnvelope,
        "JointLawDependenceEnvelope",
        F::PropagationChain,
    ),
    (C::AdaptiveProcedureLaw, R::AdaptiveProcedureLaw, "AdaptiveProcedureLaw", F::PropagationChain),
    (
        C::AdaptiveWeightingSimulation,
        R::AdaptiveWeightingSimulation,
        "AdaptiveWeightingSimulation",
        F::PropagationChain,
    ),
    (
        C::AdaptiveBayesianMartingaleGap,
        R::AdaptiveBayesianMartingaleGap,
        "AdaptiveBayesianMartingaleGap",
        F::PropagationChain,
    ),
    (
        C::AdaptiveDecisionReport,
        R::AdaptiveDecisionReport,
        "AdaptiveDecisionReport",
        F::PropagationChain,
    ),
    (
        C::AdaptiveOrderedPValue,
        R::AdaptiveOrderedPValue,
        "AdaptiveOrderedPValue",
        F::PropagationChain,
    ),
    (
        C::AdaptiveAnytimeExclusion,
        R::AdaptiveAnytimeExclusion,
        "AdaptiveAnytimeExclusion",
        F::PropagationChain,
    ),
    (
        C::AdaptiveRepeatedMeasures,
        R::AdaptiveRepeatedMeasures,
        "AdaptiveRepeatedMeasures",
        F::PropagationChain,
    ),
    (
        C::AdaptiveParticipantProcedure,
        R::AdaptiveParticipantProcedure,
        "AdaptiveParticipantProcedure",
        F::PropagationChain,
    ),
    (C::SampleSplitDiscovery, R::SampleSplitDiscovery, "SampleSplitDiscovery", F::Discovery),
    (C::SampleSplitEffectHc3, R::SampleSplitEffectHc3, "SampleSplitEffectHc3", F::DesignBased),
    (C::SampleSplitEffectHc1, R::SampleSplitEffectHc1, "SampleSplitEffectHc1", F::DesignBased),
    (
        C::SampleSplitEffectCluster,
        R::SampleSplitEffectCluster,
        "SampleSplitEffectCluster",
        F::DesignBased,
    ),
    (C::LearnedRpcmciDiscovery, R::LearnedRpcmciDiscovery, "LearnedRpcmciDiscovery", F::Discovery),
    (
        C::EvidenceLedgerStatisticalPooling,
        R::EvidenceLedgerStatisticalPooling,
        "EvidenceLedgerStatisticalPooling",
        F::PropagationChain,
    ),
    (
        C::EvidenceLedgerEqualStudyGaussian,
        R::EvidenceLedgerEqualStudyGaussian,
        "EvidenceLedgerEqualStudyGaussian",
        F::PropagationChain,
    ),
    (
        C::EvidenceLedgerRandomEffects,
        R::EvidenceLedgerRandomEffects,
        "EvidenceLedgerRandomEffects",
        F::PropagationChain,
    ),
    (
        C::EvidenceLedgerHierarchicalBorrowing,
        R::EvidenceLedgerHierarchicalBorrowing,
        "EvidenceLedgerHierarchicalBorrowing",
        F::PropagationChain,
    ),
    (
        C::EvidenceLedgerDependenceRange,
        R::EvidenceLedgerDependenceRange,
        "EvidenceLedgerDependenceRange",
        F::PropagationChain,
    ),
    (
        C::CategoricalTreatmentDeclared,
        R::CategoricalTreatmentDeclared,
        "CategoricalTreatmentDeclared",
        F::DesignBased,
    ),
    (
        C::CounterfactualTransportEvaluation,
        R::CounterfactualTransportEvaluation,
        "CounterfactualTransportEvaluation",
        F::DesignBased,
    ),
    (
        C::RetainedDataDiagnostics,
        R::RetainedDataDiagnostics,
        "RetainedDataDiagnostics",
        F::Associational,
    ),
    (
        C::PreparedDataDiagnostics,
        R::PreparedDataDiagnostics,
        "PreparedDataDiagnostics",
        F::Associational,
    ),
    (C::BatchDataDiagnostics, R::BatchDataDiagnostics, "BatchDataDiagnostics", F::Associational),
    (
        C::DiscoveredTransportEnvelope,
        R::DiscoveredTransportEnvelope,
        "DiscoveredTransportEnvelope",
        F::Structural,
    ),
    (C::QuadraticDoseEstimate, R::QuadraticDoseEstimate, "QuadraticDoseEstimate", F::DesignBased),
    (
        C::DoseGridFunctionalEstimate,
        R::DoseGridFunctionalEstimate,
        "DoseGridFunctionalEstimate",
        F::DesignBased,
    ),
    (
        C::EffectConstancyConsumers,
        R::EffectConstancyConsumers,
        "EffectConstancyConsumers",
        F::Temporal,
    ),
    (
        C::FiniteDiscreteContrastEstimate,
        R::FiniteDiscreteContrastEstimate,
        "FiniteDiscreteContrastEstimate",
        F::StaticEffect,
    ),
    (
        C::HorizonCompositionFunctional,
        R::HorizonCompositionFunctional,
        "HorizonCompositionFunctional",
        F::PropagationChain,
    ),
    (C::MsmBoundsEstimate, R::MsmBoundsEstimate, "MsmBoundsEstimate", F::DesignBased),
    (C::MzTransportPoint, R::MzTransportPoint, "MzTransportPoint", F::DesignBased),
    (C::MzTransportEmpirical, R::MzTransportEmpirical, "MzTransportEmpirical", F::DesignBased),
    (C::RankDropEstimate, R::RankDropEstimate, "RankDropEstimate", F::StaticEffect),
    (
        C::ObservationRecoveryEstimate,
        R::ObservationRecoveryEstimate,
        "ObservationRecoveryEstimate",
        F::DesignBased,
    ),
    (C::CallerRepairRanking, R::CallerRepairRanking, "CallerRepairRanking", F::DesignBased),
    (C::RepairSearchReceipt, R::RepairSearchReceipt, "RepairSearchReceipt", F::DesignBased),
    (C::StalenessBaseline, R::StalenessBaseline, "StalenessBaseline", F::Associational),
    (
        C::PreparedStalenessReport,
        R::PreparedStalenessReport,
        "PreparedStalenessReport",
        F::Associational,
    ),
    (
        C::ArtifactStalenessReport,
        R::ArtifactStalenessReport,
        "ArtifactStalenessReport",
        F::Associational,
    ),
    (
        C::PooledImputationPosterior,
        R::PooledImputationPosterior,
        "PooledImputationPosterior",
        F::GraphImputation,
    ),
    (
        C::TransportGridEmpirical,
        R::TransportGridEmpirical,
        "TransportGridEmpirical",
        F::DesignBased,
    ),
    (C::TransportGridExact, R::TransportGridExact, "TransportGridExact", F::DesignBased),
    (
        C::MeasurementModelTransportEstimate,
        R::MeasurementModelTransportEstimate,
        "MeasurementModelTransportEstimate",
        F::Structural,
    ),
    (
        C::AdaptiveRegimeEvidence,
        R::AdaptiveRegimeEvidence,
        "AdaptiveRegimeEvidence",
        F::DesignBased,
    ),
    (C::PreparedPolicyValue, R::PreparedPolicyValue, "PreparedPolicyValue", F::DesignBased),
    (
        C::RetainedSensitivityEValue,
        R::RetainedSensitivityEValue,
        "RetainedSensitivityEValue",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityOmittedVariableBias,
        R::RetainedSensitivityOmittedVariableBias,
        "RetainedSensitivityOmittedVariableBias",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMediationCorrelation,
        R::RetainedSensitivityMediationCorrelation,
        "RetainedSensitivityMediationCorrelation",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMediationPathOvb,
        R::RetainedSensitivityMediationPathOvb,
        "RetainedSensitivityMediationPathOvb",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityEmpiricalMsm,
        R::RetainedSensitivityEmpiricalMsm,
        "RetainedSensitivityEmpiricalMsm",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityEValuePosterior,
        R::RetainedSensitivityEValuePosterior,
        "RetainedSensitivityEValuePosterior",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityOmittedVariableBiasPosterior,
        R::RetainedSensitivityOmittedVariableBiasPosterior,
        "RetainedSensitivityOmittedVariableBiasPosterior",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMediationCorrelationPosterior,
        R::RetainedSensitivityMediationCorrelationPosterior,
        "RetainedSensitivityMediationCorrelationPosterior",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMediationComponentEValuePosterior,
        R::RetainedSensitivityMediationComponentEValuePosterior,
        "RetainedSensitivityMediationComponentEValuePosterior",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMediationComponentOvbPosterior,
        R::RetainedSensitivityMediationComponentOvbPosterior,
        "RetainedSensitivityMediationComponentOvbPosterior",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMsmParametersOvb,
        R::RetainedSensitivityMsmParametersOvb,
        "RetainedSensitivityMsmParametersOvb",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMsmParametersEValue,
        R::RetainedSensitivityMsmParametersEValue,
        "RetainedSensitivityMsmParametersEValue",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMsmParametersRefitOvb,
        R::RetainedSensitivityMsmParametersRefitOvb,
        "RetainedSensitivityMsmParametersRefitOvb",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMsmParametersEValuePosterior,
        R::RetainedSensitivityMsmParametersEValuePosterior,
        "RetainedSensitivityMsmParametersEValuePosterior",
        F::DesignBased,
    ),
    (
        C::RetainedSensitivityMsmParametersOvbPosterior,
        R::RetainedSensitivityMsmParametersOvbPosterior,
        "RetainedSensitivityMsmParametersOvbPosterior",
        F::DesignBased,
    ),
    (
        C::AdaptiveLiveBayesianPosterior,
        R::AdaptiveLiveBayesianPosterior,
        "AdaptiveLiveBayesianPosterior",
        F::PropagationChain,
    ),
    (C::AdaptiveLiveStopping, R::AdaptiveLiveStopping, "AdaptiveLiveStopping", F::PropagationChain),
    (
        C::AdaptiveLiveRepeatedMeasuresWeighting,
        R::AdaptiveLiveRepeatedMeasuresWeighting,
        "AdaptiveLiveRepeatedMeasuresWeighting",
        F::PropagationChain,
    ),
    (
        C::AdaptiveLiveWeighting,
        R::AdaptiveLiveWeighting,
        "AdaptiveLiveWeighting",
        F::PropagationChain,
    ),
    (
        C::AdaptiveLiveConfidenceSequence,
        R::AdaptiveLiveConfidenceSequence,
        "AdaptiveLiveConfidenceSequence",
        F::PropagationChain,
    ),
    (
        C::AdaptiveLiveGroupSequential,
        R::AdaptiveLiveGroupSequential,
        "AdaptiveLiveGroupSequential",
        F::PropagationChain,
    ),
    (C::FileWeightedGaussian, R::FileWeightedGaussian, "FileWeightedGaussian", F::Associational),
    (C::FlagshipMixed, R::FlagshipMixed, "FlagshipMixed", F::PropagationChain),
    (
        C::FlagshipUtilityUpdate,
        R::FlagshipUtilityUpdate,
        "FlagshipUtilityUpdate",
        F::PropagationChain,
    ),
    (C::FlagshipPriorUpdate, R::FlagshipPriorUpdate, "FlagshipPriorUpdate", F::PropagationChain),
    (C::FlagshipPeriodUpdate, R::FlagshipPeriodUpdate, "FlagshipPeriodUpdate", F::PropagationChain),
    (
        C::DiscoveredTrialCompatibleEstimate,
        R::DiscoveredTrialCompatibleEstimate,
        "DiscoveredTrialCompatibleEstimate",
        F::DesignBased,
    ),
    (
        C::DiscoveredTrialConfidenceSet,
        R::DiscoveredTrialConfidenceSet,
        "DiscoveredTrialConfidenceSet",
        F::DesignBased,
    ),
    (C::FactorizedJointCells, R::FactorizedJointCells, "FactorizedJointCells", F::DesignBased),
    (
        C::CheckedStudyClaimComposition,
        R::CheckedStudyClaimComposition,
        "CheckedStudyClaimComposition",
        F::PropagationChain,
    ),
    (
        C::ObservationalSurvivalEffect,
        R::ObservationalSurvivalEffect,
        "ObservationalSurvivalEffect",
        F::DesignBased,
    ),
    (
        C::RecipeLogisticStandardization,
        R::RecipeLogisticStandardization,
        "RecipeLogisticStandardization",
        F::DesignBased,
    ),
    (
        C::SourceEvidenceResolution,
        R::SourceEvidenceResolution,
        "SourceEvidenceResolution",
        F::PropagationChain,
    ),
    (
        C::BinaryNestedMarkovPilot,
        R::BinaryNestedMarkovPilot,
        "BinaryNestedMarkovPilot",
        F::Discovery,
    ),
    (
        C::TemporalSelectiveExecution,
        R::TemporalSelectiveExecution,
        "TemporalSelectiveExecution",
        F::Temporal,
    ),
    (
        C::TemporalFixedPopulation,
        R::TemporalFixedPopulation,
        "TemporalFixedPopulation",
        F::Temporal,
    ),
    (C::VectorTreatmentFit, R::VectorTreatmentFit, "VectorTreatmentFit", F::DesignBased),
    (C::GcmContrastSet, R::GcmContrastSet, "GcmContrastSet", F::Structural),
    (
        C::CohortTransportFromResult,
        R::CohortTransportFromResult,
        "CohortTransportFromResult",
        F::DesignBased,
    ),
    (
        C::DesignRankingEvaluation,
        R::DesignRankingEvaluation,
        "DesignRankingEvaluation",
        F::Planning,
    ),
    (C::LearnedTrialAipwPoint, R::LearnedTrialAipwPoint, "LearnedTrialAipwPoint", F::DesignBased),
    (
        C::LearnedTrialAipwBootstrap,
        R::LearnedTrialAipwBootstrap,
        "LearnedTrialAipwBootstrap",
        F::DesignBased,
    ),
    (
        C::LearnedContinuousTrialPoint,
        R::LearnedContinuousTrialPoint,
        "LearnedContinuousTrialPoint",
        F::DesignBased,
    ),
    (
        C::LearnedContinuousTrialAnalytic,
        R::LearnedContinuousTrialAnalytic,
        "LearnedContinuousTrialAnalytic",
        F::DesignBased,
    ),
    (
        C::LearnedContinuousTrialBootstrap,
        R::LearnedContinuousTrialBootstrap,
        "LearnedContinuousTrialBootstrap",
        F::DesignBased,
    ),
    (
        C::JointDistributionMoments,
        R::JointDistributionMoments,
        "JointDistributionMoments",
        F::PropagationChain,
    ),
    (C::AlignedDrawMoments, R::AlignedDrawMoments, "AlignedDrawMoments", F::PropagationChain),
    (C::LoadedJointMoments, R::LoadedJointMoments, "LoadedJointMoments", F::PropagationChain),
    (
        C::InterventionalProbabilityAbove,
        R::InterventionalProbabilityAbove,
        "InterventionalProbabilityAbove",
        F::PropagationChain,
    ),
    (
        C::PosteriorIntervalAlignedDraws,
        R::PosteriorIntervalAlignedDraws,
        "PosteriorIntervalAlignedDraws",
        F::PropagationChain,
    ),
    (
        C::PosteriorIntervalMeaning,
        R::PosteriorIntervalMeaning,
        "PosteriorIntervalMeaning",
        F::PropagationChain,
    ),
    (
        C::ComposedForwardSource,
        R::ComposedForwardSource,
        "ComposedForwardSource",
        F::PropagationChain,
    ),
        C::ChoicePooledPosterior,
        R::ChoicePooledPosterior,
        "ChoicePooledPosterior",
        F::PropagationChain,
    ),
    (C::ChoicePooledStopping, R::ChoicePooledStopping, "ChoicePooledStopping", F::PropagationChain),
    (
        C::ChoiceHierarchicalPosterior,
        R::ChoiceHierarchicalPosterior,
        "ChoiceHierarchicalPosterior",
        F::PropagationChain,
    ),
    (
        C::ChoiceHierarchicalStopping,
        R::ChoiceHierarchicalStopping,
        "ChoiceHierarchicalStopping",
        F::PropagationChain,
    ),
    (
        C::ChoiceOperatingCharacteristics,
        R::ChoiceOperatingCharacteristics,
        "ChoiceOperatingCharacteristics",
        F::PropagationChain,
    ),
    (
        C::ChoicePooledStudyRanking,
        R::ChoicePooledStudyRanking,
        "ChoicePooledStudyRanking",
        F::PropagationChain,
    ),
    (
        C::ChoiceHierarchicalStudyRanking,
        R::ChoiceHierarchicalStudyRanking,
        "ChoiceHierarchicalStudyRanking",
        F::PropagationChain,
    ),
    (
        C::AdmgConditionalTransport,
        R::AdmgConditionalTransport,
        "AdmgConditionalTransport",
        F::Structural,
    ),
    (C::MixedSourcePoint, R::MixedSourcePoint, "MixedSourcePoint", F::Structural),
    (C::DoseGridPosteriorRow, R::DoseGridPosteriorRow, "DoseGridPosteriorRow", F::DesignBased),
    (C::CohortDeclaredShift, R::CohortDeclaredShift, "CohortDeclaredShift", F::Structural),
    (C::CohortMeanContrast, R::CohortMeanContrast, "CohortMeanContrast", F::Structural),
    (
        C::ContinuousOutcomeError,
        R::ContinuousOutcomeError,
        "ContinuousOutcomeError",
        F::DesignBased,
    ),
    (
        C::ContinuousRegressionCalibration,
        R::ContinuousRegressionCalibration,
        "ContinuousRegressionCalibration",
        F::DesignBased,
    ),
    (C::ContinuousSimex, R::ContinuousSimex, "ContinuousSimex", F::DesignBased),
    (
        C::CrossWorldFiniteScmResume,
        R::CrossWorldFiniteScmResume,
        "CrossWorldFiniteScmResume",
        F::Temporal,
    ),
    (
        C::CrossWorldWholePathSpread,
        R::CrossWorldWholePathSpread,
        "CrossWorldWholePathSpread",
        F::Temporal,
    ),
    (
        C::DiscretizedLinearGaussianScm,
        R::DiscretizedLinearGaussianScm,
        "DiscretizedLinearGaussianScm",
        F::Structural,
    ),
    (
        C::FixedGraphOutcomeKernelSensitivity,
        R::FixedGraphOutcomeKernelSensitivity,
        "FixedGraphOutcomeKernelSensitivity",
        F::DesignBased,
    ),
    (
        C::FixedGraphTreatmentLevelKernelSensitivity,
        R::FixedGraphTreatmentLevelKernelSensitivity,
        "FixedGraphTreatmentLevelKernelSensitivity",
        F::DesignBased,
    ),
    (
        C::FixedGraphRootMechanismSensitivity,
        R::FixedGraphRootMechanismSensitivity,
        "FixedGraphRootMechanismSensitivity",
        F::DesignBased,
    ),
    (
        C::FixedGraphConditionalMechanismSensitivity,
        R::FixedGraphConditionalMechanismSensitivity,
        "FixedGraphConditionalMechanismSensitivity",
        F::DesignBased,
    ),
    (C::ExactLawTransport, R::ExactLawTransport, "ExactLawTransport", F::Structural),
    (C::EvidencePlanOverRoutes, R::EvidencePlanOverRoutes, "EvidencePlanOverRoutes", F::Planning),
    (C::FallbackEvidenceNeeds, R::FallbackEvidenceNeeds, "FallbackEvidenceNeeds", F::Planning),
    (C::LatentClassEffects, R::LatentClassEffects, "LatentClassEffects", F::DesignBased),
    (
        C::ExposureMisclassificationDraws,
        R::ExposureMisclassificationDraws,
        "ExposureMisclassificationDraws",
        F::DesignBased,
    ),
    (C::SoftExposureDraws, R::SoftExposureDraws, "SoftExposureDraws", F::DesignBased),
    (
        C::DetectionDependentPrevalenceDraws,
        R::DetectionDependentPrevalenceDraws,
        "DetectionDependentPrevalenceDraws",
        F::DesignBased,
    ),
    (
        C::RepeatCodedExposureDraws,
        R::RepeatCodedExposureDraws,
        "RepeatCodedExposureDraws",
        F::DesignBased,
    ),
    (
        C::MeasuredExposureEffect,
        R::MeasuredExposureEffect,
        "MeasuredExposureEffect",
        F::DesignBased,
    ),
    (
        C::MeasuredExposureStructureEffect,
        R::MeasuredExposureStructureEffect,
        "MeasuredExposureStructureEffect",
        F::DesignBased,
    ),
    (
        C::TrajectorySurvivalBootstrap,
        R::TrajectorySurvivalBootstrap,
        "TrajectorySurvivalBootstrap",
        F::DesignBased,
    ),
    (
        C::PredictiveAssessmentSealedReport,
        R::PredictiveAssessmentSealedReport,
        "PredictiveAssessmentSealedReport",
        F::DesignBased,
    ),
    (
        C::JointLinearResponseWorlds,
        R::JointLinearResponseWorlds,
        "JointLinearResponseWorlds",
        F::StaticResponse,
    ),
    (
        C::TierDiagnosticsReading,
        R::TierDiagnosticsReading,
        "TierDiagnosticsReading",
        F::StaticEffect,
    ),
    (C::TargetRefutation, R::TargetRefutation, "TargetRefutation", F::DesignBased),
    (
        C::TargetRefutationRetained,
        R::TargetRefutationRetained,
        "TargetRefutationRetained",
        F::DesignBased,
    ),
    (C::RootCauseRanking, R::RootCauseRanking, "RootCauseRanking", F::Structural),
    (
        C::ContractBoundDesignRanking,
        R::ContractBoundDesignRanking,
        "ContractBoundDesignRanking",
        F::Planning,
    ),
    (
        C::RepairBoundDesignRanking,
        R::RepairBoundDesignRanking,
        "RepairBoundDesignRanking",
        F::Planning,
    ),
    (C::ProposalReceiptArrival, R::ProposalReceiptArrival, "ProposalReceiptArrival", F::Planning),
    (C::CpdagCompletionEstimate, R::CpdagCompletionEstimate, "CpdagCompletionEstimate", F::Structural),
    (C::DeclaredScenarioCovariance, R::DeclaredScenarioCovariance, "DeclaredScenarioCovariance", F::Structural),
    (C::ScenarioInvarianceReport, R::ScenarioInvarianceReport, "ScenarioInvarianceReport", F::Structural),
    (C::ScenarioEnvelopeEstimate, R::ScenarioEnvelopeEstimate, "ScenarioEnvelopeEstimate", F::Structural),
    (C::TwoStepTemporalEstimate, R::TwoStepTemporalEstimate, "TwoStepTemporalEstimate", F::Structural),
    (C::FittedMechanismQuery, R::FittedMechanismQuery, "FittedMechanismQuery", F::Structural),
    (C::DiscoveredStaticTransportEstimate, R::DiscoveredStaticTransportEstimate, "DiscoveredStaticTransportEstimate", F::DesignBased),
    (C::DiscoveredTemporalClassEnvelope, R::DiscoveredTemporalClassEnvelope, "DiscoveredTemporalClassEnvelope", F::Temporal),
    (C::DiscoveredTemporalTransportEstimate, R::DiscoveredTemporalTransportEstimate, "DiscoveredTemporalTransportEstimate", F::Temporal),
    (C::RandomizedQuantileGrid, R::RandomizedQuantileGrid, "RandomizedQuantileGrid", F::DesignBased),
    (C::MechanismDiscrepancyDiagnostic, R::MechanismDiscrepancyDiagnostic, "MechanismDiscrepancyDiagnostic", F::PropagationChain),
    (C::GeneralizedPropensityAipw, R::GeneralizedPropensityAipw, "GeneralizedPropensityAipw", F::DesignBased),
    (C::NonlinearMediationEstimate, R::NonlinearMediationEstimate, "NonlinearMediationEstimate", F::Structural),
    (C::ProposalArrival, R::ProposalArrival, "ProposalArrival", F::DesignBased),
    (C::JointBayesianRecalculation, R::JointBayesianRecalculation, "JointBayesianRecalculation", F::PropagationChain),
    (C::SplitEffectEstimate, R::SplitEffectEstimate, "SplitEffectEstimate", F::DesignBased),
    (C::StructureStabilityFrequencies, R::StructureStabilityFrequencies, "StructureStabilityFrequencies", F::Discovery),
    (C::ClassicalMeasurementError, R::ClassicalMeasurementError, "ClassicalMeasurementError", F::PropagationChain),
    (C::RepeatedMeasurementError, R::RepeatedMeasurementError, "RepeatedMeasurementError", F::PropagationChain),
    (C::BinaryMisclassification, R::BinaryMisclassification, "BinaryMisclassification", F::PropagationChain),
    (C::ProbabilisticCategoricalMeasurement, R::ProbabilisticCategoricalMeasurement, "ProbabilisticCategoricalMeasurement", F::PropagationChain),
    (C::ExternalLatentPosteriorMeasurement, R::ExternalLatentPosteriorMeasurement, "ExternalLatentPosteriorMeasurement", F::PropagationChain),
    (C::RetainedEValueRange, R::RetainedEValueRange, "RetainedEValueRange", F::PropagationChain),
    (C::RetainedOmittedVariableBiasRange, R::RetainedOmittedVariableBiasRange, "RetainedOmittedVariableBiasRange", F::PropagationChain),
    (C::RetainedMediationCorrelationRange, R::RetainedMediationCorrelationRange, "RetainedMediationCorrelationRange", F::PropagationChain),
    (C::RetainedMediationPathBiasRange, R::RetainedMediationPathBiasRange, "RetainedMediationPathBiasRange", F::PropagationChain),
    (C::RetainedMediationComponentEValueRange, R::RetainedMediationComponentEValueRange, "RetainedMediationComponentEValueRange", F::PropagationChain),
    (C::RetainedMediationComponentBiasRange, R::RetainedMediationComponentBiasRange, "RetainedMediationComponentBiasRange", F::PropagationChain),
    (C::SmoothedDoseSerialWeighted, R::SmoothedDoseSerialWeighted, "SmoothedDoseSerialWeighted", F::DesignBased),
    (C::SmoothedDoseSerial, R::SmoothedDoseSerial, "SmoothedDoseSerial", F::DesignBased),
    (C::SmoothedDoseClusteredWeighted, R::SmoothedDoseClusteredWeighted, "SmoothedDoseClusteredWeighted", F::DesignBased),
    (C::SmoothedDoseClustered, R::SmoothedDoseClustered, "SmoothedDoseClustered", F::DesignBased),
    (C::SmoothedDoseWeighted, R::SmoothedDoseWeighted, "SmoothedDoseWeighted", F::DesignBased),
    (C::SmoothedDoseResponse, R::SmoothedDoseResponse, "SmoothedDoseResponse", F::DesignBased),
    (C::ZTransportIndependentComponents, R::ZTransportIndependentComponents, "ZTransportIndependentComponents", F::Structural),
    (C::ZTransportFactorizedComponents, R::ZTransportFactorizedComponents, "ZTransportFactorizedComponents", F::Structural),
    (C::JointExcursionEvidence, R::JointExcursionEvidence, "JointExcursionEvidence", F::DesignBased),
    (C::JointStaticRegimeEvidence, R::JointStaticRegimeEvidence, "JointStaticRegimeEvidence", F::DesignBased),
    (C::JointStaticRegimeBootstrapEvidence, R::JointStaticRegimeBootstrapEvidence, "JointStaticRegimeBootstrapEvidence", F::DesignBased),
    (C::MatchedPairEvidence, R::MatchedPairEvidence, "MatchedPairEvidence", F::DesignBased),
    (C::SwitchbackEvidence, R::SwitchbackEvidence, "SwitchbackEvidence", F::DesignBased),
    (C::ClusterEvidence, R::ClusterEvidence, "ClusterEvidence", F::DesignBased),
];

#[test]
fn every_program_family_keeps_its_pinned_names_route_and_family() {
    for &(cell, route, name, family) in PINNED {
        assert_eq!(cell.as_str(), name, "program cell name of {cell:?}");
        assert_eq!(route.as_str(), name, "plan route name of {route:?}");
        assert_eq!(cell.plan_route(), route, "plan route of {cell:?}");
        assert_eq!(route.family(), family, "family of {route:?}");
        assert_eq!(cell.cyclic_family(), None, "{name} is not a cyclic family");
        assert_eq!(cell.planned_design(), None, "{name} is not an experiment plan");
        assert_eq!(cell.chain_reading(), None, "{name} is not a propagation chain");
    }
}

#[test]
fn the_generated_family_list_is_exactly_the_pinned_list() {
    let generated: Vec<C> = C::FAMILIES.iter().map(|&(cell, _)| cell).collect();
    let pinned: Vec<C> = PINNED.iter().map(|&(cell, ..)| cell).collect();
    assert_eq!(generated, pinned, "the table and the pinned list name the same families in order");

    let mut names = BTreeSet::new();
    for &(_, _, name, _) in PINNED {
        assert!(names.insert(name), "{name} names one program family");
    }
    for &(cell, unit) in C::FAMILIES {
        assert_eq!(unit, unit.trim(), "support unit key of {cell:?} carries no padding");
    }
}

#[test]
fn the_named_cells_keep_their_pinned_names_route_and_family() {
    let cyclic = C::CyclicFamily("system");
    assert_eq!(cyclic.as_str(), "CyclicFamily");
    assert_eq!(cyclic.plan_route(), R::CyclicFamily("system"));
    assert_eq!(R::CyclicFamily("system").as_str(), "CyclicFamily");
    assert_eq!(R::CyclicFamily("system").family(), F::Cyclic);
    assert_eq!(cyclic.cyclic_family(), Some("system"));
    assert_eq!(cyclic.planned_design(), None);
    assert_eq!(cyclic.chain_reading(), None);

    let planning = C::Planning("cluster");
    assert_eq!(planning.as_str(), "ExperimentPlanning");
    assert_eq!(planning.plan_route(), R::Planning("cluster"));
    assert_eq!(R::Planning("cluster").as_str(), "ExperimentPlanning");
    assert_eq!(R::Planning("cluster").family(), F::Planning);
    assert_eq!(planning.cyclic_family(), None);
    assert_eq!(planning.planned_design(), Some("cluster"));
    assert_eq!(planning.chain_reading(), None);

    let chain = C::PropagationChain("spread");
    assert_eq!(chain.as_str(), "PropagationChain");
    assert_eq!(chain.plan_route(), R::PropagationChain("spread"));
    assert_eq!(R::PropagationChain("spread").as_str(), "PropagationChain");
    assert_eq!(R::PropagationChain("spread").family(), F::PropagationChain);
    assert_eq!(chain.cyclic_family(), None);
    assert_eq!(chain.planned_design(), None);
    assert_eq!(chain.chain_reading(), Some("spread"));
}

#[test]
fn every_program_family_and_named_route_runs_under_a_unit() {
    let named = [C::CyclicFamily("system"), C::Planning("cluster"), C::PropagationChain("spread")];
    let families = C::FAMILIES.iter().map(|&(cell, column)| (cell.as_str(), Some(column)));
    let routes = families.chain(named.iter().map(|cell| (cell.as_str(), None)));
    for (route, column) in routes {
        let bound = unit_of(route).expect("compiled route has a support unit");
        if let Some(column) = column {
            assert_eq!(
                bound.as_str(),
                column,
                "{route}: the unit column and the generated table name the same unit"
            );
        }
    }
}

#[test]
fn bridge_decision_variants_keep_their_own_admission_units() {
    let expected = [
        (C::BridgeTransportDecision, "transport.bridge_decision"),
        (C::AssessedBridgeTransportDecision, "transport.bridge_decision.assessed"),
        (C::AssessedBridgeRobustDecision, "transport.bridge_decision.robust"),
        (C::AssessedBridgePosteriorDecision, "transport.bridge_decision.posterior"),
    ];
    let units: BTreeSet<_> = expected
        .iter()
        .map(|(cell, expected)| {
            let unit = unit_of(cell.as_str()).expect("bridge result has a declared owner");
            assert_eq!(unit.as_str(), *expected);
            unit.as_str()
        })
        .collect();
    assert_eq!(units.len(), expected.len());
}
