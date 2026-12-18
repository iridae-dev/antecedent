//! Standalone compiled programs over evidence a caller supplies.
//!
//! A decision over supplied claims, a ranking of candidate studies and a plan of the evidence that
//! would repair a failed identification read no data table: their inputs are declared claims,
//! laws, artifacts, graphs or candidates. Each such computation compiles here to a six-layer
//! program of its own program family, so it has a route, a support unit read from
//! `assurance/support/compiled_units.toml`, a program identity over every declared input, and a support gate
//! at execution. Execution calls the same kernel function as the direct path it replaces, on the
//! same inputs, so every number is the direct path's.
//!
//! [`TerminalSpec`] states the layers a family fills; [`lower`] seals them. The
//! `compiled_terminal!` macro declares a family's handle: the retained lowered program and the
//! declared inputs, with the shared plan view, identity and support gate.
//!
//! The program identity covers the declared inputs, written by
//! [`crate::analysis::supplied_identity::Declaration`] in the repository's canonical
//! length-prefixed encoding under a versioned tag per family. Nothing in it is a support
//! decision.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;
use std::sync::Arc;

use antecedent_contract::{ClaimKind, DataClassification};
use antecedent_core::{ExecutionContext, PhysicalEffect, PhysicalOperator};

use crate::analysis::program_handle::{CompiledProgramHandle, ProgramPublication, gate_program};
use crate::error::CausalError;
use crate::planner::lowered::{
    ClaimDemand, Composition, DecisionProgram, DesignShape, EvidenceDecisionProgram, EvidenceRole,
    EvidenceSourceRef, FunctionalKind, IdentificationLayer, LoweredProgram,
    NonGraphicalIdentification, PhysicalLayer, ProblemTarget, ProgramCell, ProgramIdentityScope,
    ScientificProblem, StandaloneCompositionLoweredParts, UncertaintyReading,
};
use crate::planner::statistical::{Realization, StatisticalProgram};

/// Why a supplied-evidence program quotes no design.
const NOT_DESIGN_BASED: &str =
    "a program over supplied evidence reads declared claims, laws or candidates, not a data table";

/// A refusal of a compiled program over supplied evidence.
///
/// The compiler refuses before the kernel runs (re-entry inside a lowered dispatch, or a
/// release build's support gate); otherwise a refusal is the kernel's own error, unchanged, so a
/// caller that matched the direct path's error matches it here. Cancellation is the kernel's to
/// refuse, with its own typed stop, as on the direct path.
#[derive(Debug)]
pub enum TerminalError<E> {
    /// The compiler refused the program.
    Refused(CausalError),
    /// The kernel the route calls refused, with its own error.
    Kernel(E),
}

impl<E> TerminalError<E> {
    /// The kernel's error, when the kernel refused.
    #[must_use]
    pub const fn kernel(&self) -> Option<&E> {
        match self {
            Self::Kernel(error) => Some(error),
            Self::Refused(_) => None,
        }
    }

    /// Map the kernel's error.
    pub fn map_kernel<F>(self, map: impl FnOnce(E) -> F) -> TerminalError<F> {
        match self {
            Self::Refused(error) => TerminalError::Refused(error),
            Self::Kernel(error) => TerminalError::Kernel(map(error)),
        }
    }
}

impl<E> From<CausalError> for TerminalError<E> {
    fn from(error: CausalError) -> Self {
        Self::Refused(error)
    }
}

impl<E: fmt::Display> fmt::Display for TerminalError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(error) => write!(formatter, "{error}"),
            Self::Kernel(error) => write!(formatter, "{error}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for TerminalError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Refused(error) => Some(error),
            Self::Kernel(error) => Some(error),
        }
    }
}

/// The layers a supplied-evidence family fills; [`lower`] seals them into a program.
pub(crate) struct TerminalSpec {
    /// The family's program cell.
    pub(crate) cell: ProgramCell,
    /// Versioned plan id of the family.
    pub(crate) plan_id: &'static str,
    /// What the program answers.
    pub(crate) functional: FunctionalKind,
    /// What structure the declared inputs carry.
    pub(crate) graph_class: &'static str,
    /// Identity of every declared input
    /// ([`crate::analysis::supplied_identity::Declaration::finish`]).
    pub(crate) question: [u8; 32],
    /// The kernel evaluator, by name.
    pub(crate) evaluator: &'static str,
    /// How the evaluator reads its inputs.
    pub(crate) reading: Reading,
    /// The role of the declared inputs.
    pub(crate) role: EvidenceRole,
    /// How the declared inputs combine.
    pub(crate) composition: Composition,
    /// The decision the program scores, when it scores one.
    pub(crate) decision: Option<DecisionProgram>,
    /// The kind of claim the result is.
    pub(crate) claim: Option<ClaimKind>,
}

/// How a supplied-evidence evaluator reads its inputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Reading {
    /// An exact evaluation of declared inputs; no uncertainty is propagated.
    Exact,
    /// A declared predictive law read draw by draw.
    Predictive,
    /// A declared parameter posterior read draw by draw.
    Posterior,
    /// A structural or identified-set envelope; no probability is read.
    Envelope,
    /// Monte Carlo over declared laws under a seeded stream.
    MonteCarlo,
    /// A fit to declared records whose own interval reads its sampling error.
    Sampling,
}

impl Reading {
    fn realization(self, evaluator: &'static str) -> Realization {
        let evaluator = Arc::<str>::from(evaluator);
        match self {
            Self::Exact | Self::Envelope | Self::MonteCarlo | Self::Sampling => {
                Realization::ExactPoint { evaluator }
            }
            Self::Predictive => Realization::DeclaredPredictive { evaluator },
            Self::Posterior => Realization::DeclaredPosterior { evaluator },
        }
    }

    const fn uncertainty(self) -> UncertaintyReading {
        match self {
            Self::Exact => UncertaintyReading::None,
            Self::Predictive => UncertaintyReading::Predictive,
            Self::Posterior => UncertaintyReading::Posterior,
            Self::Envelope => UncertaintyReading::Envelope,
            Self::MonteCarlo => UncertaintyReading::MonteCarlo,
            Self::Sampling => UncertaintyReading::Sampling,
        }
    }
}

/// Refuse a compile inside a lowered dispatch. A cancelled context compiles: the kernel refuses
/// it when the program runs, with the same typed stop the direct path returns.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch.
pub(crate) fn admit_compile(ctx: &ExecutionContext) -> Result<(), CausalError> {
    crate::analysis::lowering::refuse_reentry(ctx)?;
    Ok(())
}

/// Seal `spec` into a lowered program.
///
/// # Errors
/// A physical operator that cannot be declared.
pub(crate) fn lower(spec: TerminalSpec) -> Result<Arc<LoweredProgram>, CausalError> {
    let sources: Arc<[EvidenceSourceRef]> =
        Arc::from([EvidenceSourceRef { role: spec.role, digest: Some(spec.question) }]);
    lower_over(spec, sources)
}

/// Seal `spec` into a lowered program whose layer four reads `sources`: [`lower`] passes the one
/// declared source; a parent program over compiled child programs passes one source per child.
///
/// # Errors
/// A physical operator that cannot be declared.
pub(crate) fn lower_over(
    spec: TerminalSpec,
    sources: Arc<[EvidenceSourceRef]>,
) -> Result<Arc<LoweredProgram>, CausalError> {
    let operator = |effect: PhysicalEffect| {
        PhysicalOperator::declare(effect).build().map_err(|_| CausalError::Compile {
            message: format!("{}: the program's operator cannot be declared", spec.plan_id),
        })
    };
    let design = DesignShape::not_design_based(NOT_DESIGN_BASED);
    let scientific = ScientificProblem {
        runtime_query: None,
        identity_scope: ProgramIdentityScope::Semantic,
        target: ProblemTarget::QueryFunctional {
            kind: spec.functional,
            outcome: None,
            query: spec.question,
        },
        plan_id: Arc::from(spec.plan_id),
        data: DataClassification::Tabular,
        graph_class: spec.graph_class,
        query_variables: Arc::from(Vec::new()),
        source_digest: Some(spec.question),
        support_coordinate: None,
        supported: false,
        support_status: None,
    };
    let identification = IdentificationLayer::NonGraphical(Arc::new(
        NonGraphicalIdentification::SharedEvidenceContract { contract: spec.question },
    ));
    let statistical = StatisticalProgram {
        identifier: None,
        estimator: None,
        realization: spec.reading.realization(spec.evaluator),
        models: Arc::from([]),
        folds: None,
        resampling: None,
        posterior: None,
        design,
        operators: Arc::from([]),
    };
    let evidence = EvidenceDecisionProgram {
        sources,
        composition: spec.composition,
        decision: spec.decision,
        planning: None,
        chain: None,
    };
    let physical = PhysicalLayer {
        operators: Arc::from([
            operator(PhysicalEffect::Read)?,
            operator(PhysicalEffect::Condition)?,
        ]),
        design,
    };
    Ok(Arc::new(
        StandaloneCompositionLoweredParts {
            cell: spec.cell,
            scientific,
            identification,
            statistical,
            evidence,
            physical,
            claim: ClaimDemand { uncertainty: spec.reading.uncertainty(), kind: spec.claim },
        }
        .finish(),
    ))
}

/// Enter `handle`'s execution: scope the context to its program and pass the support gate of
/// its route. Cancellation is left to the kernel, which refuses it with its own typed stop.
///
/// # Errors
/// A release build's refusal of a route whose unit is not supported.
pub(crate) fn enter<H: CompiledProgramHandle>(
    ctx: &ExecutionContext,
    handle: &H,
) -> Result<(ExecutionContext, ProgramPublication), CausalError> {
    let scoped = ctx.enter_lowered_dispatch(handle.lowered().identity());
    let publication = gate_program(&scoped, handle).map_err(CausalError::from)?;
    Ok((scoped, publication))
}

/// Declare a supplied-evidence program handle: the retained lowered program and the declared
/// inputs, with the plan view, identity and support decision every family shares.
macro_rules! compiled_terminal {
    (
        $(#[$meta:meta])*
        $name:ident { $($(#[$field_meta:meta])* $field:ident : $ty:ty),* $(,)? }
    ) => {
        $(#[$meta])*
        pub struct $name {
            lowered: std::sync::Arc<crate::planner::lowered::LoweredProgram>,
            $($(#[$field_meta])* $field: $ty,)*
        }

        impl crate::analysis::program_handle::CompiledProgramHandle for $name {
            fn program(&self) -> &std::sync::Arc<crate::planner::lowered::LoweredProgram> {
                &self.lowered
            }
        }

        impl $name {
            /// Every layer of the compiled program.
            #[must_use]
            pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
                &self.lowered
            }

            /// The plan view of the compiled program, with its route and the support decision
            /// of the route's unit. Reading it runs nothing.
            #[must_use]
            pub fn plan_view(&self) -> crate::planner::PlanView {
                crate::analysis::program_handle::CompiledProgramHandle::plan_view(self)
            }

            /// Identity of the compiled program: the family, its version and every declared
            /// input.
            #[must_use]
            pub fn identity(&self) -> antecedent_core::SemanticDigest {
                self.lowered.identity()
            }

            /// Enter execution: scope the context and pass the support gate.
            #[allow(
                dead_code,
                reason = "a family whose refusals keep their own type gates through gate_program"
            )]
            fn enter(
                &self,
                ctx: &antecedent_core::ExecutionContext,
            ) -> Result<(antecedent_core::ExecutionContext, crate::analysis::program_handle::ProgramPublication), crate::error::CausalError> {
                crate::analysis::supplied_terminal::enter(ctx, self)
            }
        }
    };
}

pub(crate) use compiled_terminal;

/// Seal the program of one entry over declared inputs that reads no data table of the study:
/// one source, one point or posterior result, no decision layer.
///
/// # Errors
/// A physical operator that cannot be declared.
#[allow(clippy::too_many_arguments, reason = "each argument is one field of the program")]
pub(crate) fn lower_entry(
    cell: ProgramCell,
    plan_id: &'static str,
    functional: FunctionalKind,
    graph_class: &'static str,
    question: [u8; 32],
    evaluator: &'static str,
    reading: Reading,
) -> Result<Arc<LoweredProgram>, CausalError> {
    lower(TerminalSpec {
        cell,
        plan_id,
        functional,
        graph_class,
        question,
        evaluator,
        reading,
        role: EvidenceRole::ChainSource,
        composition: Composition::Single,
        decision: None,
        // A posterior reading publishes a mixture over its draws; every other entry a point.
        claim: Some(if reading == Reading::Posterior {
            ClaimKind::Mixture
        } else {
            ClaimKind::Point
        }),
    })
}

/// Seal the program of one entry of the family `cell` over its declared inputs (`question`): the
/// program [`enter_family`] runs the entry under, with the reading the family's evaluator has. A
/// prepared handle that lowers at preparation and an entry that lowers at execution seal the
/// same program for the same declared inputs.
///
/// # Errors
/// A physical operator that cannot be declared.
pub(crate) fn lower_family(
    cell: ProgramCell,
    evaluator: &'static str,
    question: [u8; 32],
) -> Result<Arc<LoweredProgram>, CausalError> {
    lower_entry(
        cell,
        cell.plan_route().as_str(),
        FunctionalKind::PropagatedChain,
        "declared_entry",
        question,
        evaluator,
        family_reading(cell),
    )
}

/// A family entry lowered once. Each run enters the original route under
/// its current execution context, including nested dispatch and publication.
#[derive(Clone, Debug)]
pub(crate) struct PreparedFamily {
    cell: ProgramCell,
    lowered: Arc<LoweredProgram>,
}

impl PreparedFamily {
    pub(crate) fn new(
        cell: ProgramCell,
        evaluator: &'static str,
        question: [u8; 32],
    ) -> Result<Self, CausalError> {
        Ok(Self { cell, lowered: lower_family(cell, evaluator, question)? })
    }

    pub(crate) fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    pub(crate) fn enter(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(ExecutionContext, FamilyPublication), antecedent_core::NotSupported> {
        enter_lowered_program(ctx, self.cell, &self.lowered)
    }
}

/// Lower a declared graph with one physical operator per node, in dependency order.
pub(crate) fn lower_family_graph(
    output: ProgramCell,
    evaluator: &'static str,
    question: [u8; 32],
    effects: Vec<PhysicalEffect>,
) -> Result<Arc<LoweredProgram>, CausalError> {
    let plan_id = output.plan_route().as_str();
    let spec = TerminalSpec {
        cell: output,
        plan_id,
        functional: FunctionalKind::PropagatedChain,
        graph_class: "declared_law_graph",
        question,
        evaluator,
        reading: family_reading(output),
        role: EvidenceRole::ChainSource,
        composition: Composition::Chained { stages: effects.len() },
        decision: None,
        // The chain publishes laws or a terminal report. Neither promises a point claim.
        claim: None,
    };
    let operators = effects
        .into_iter()
        .map(|effect| {
            let mut operator = PhysicalOperator::declare(effect);
            if let Some(point) = effect.required_cancellation_point() {
                operator = operator.cancellation_point(point);
            }
            operator.build().map_err(|_| CausalError::Compile {
                message: format!("{plan_id}: the graph operator cannot be declared"),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Arc::new(Arc::unwrap_or_clone(lower(spec)?).with_physical_schedule(operators)))
}

/// A family's publication inside or outside another compiled program.
pub(crate) struct FamilyPublication(
    ProgramPublication,
    Option<crate::support::unit::UnitDecision>,
    Option<antecedent_core::SemanticDigest>,
);

impl FamilyPublication {
    /// The support decision of the publishing unit, which results stamp as their status.
    /// `None` only for a route with no bound unit.
    pub(crate) fn decision(&self) -> Option<&crate::support::unit::UnitDecision> {
        self.1.as_ref()
    }

    /// Identity of the program the entry was lowered to. `None` for a step nested in an
    /// enclosing program, whose identity is the enclosing program's.
    #[allow(
        dead_code,
        reason = "the identity scopes the dispatch and is read by the lowering tests; no result stamps it"
    )]
    pub(crate) const fn identity(&self) -> Option<antecedent_core::SemanticDigest> {
        self.2
    }

    /// Record the result's publication and return it.
    pub(crate) fn finish<T, E>(self, result: Result<T, E>) -> Result<T, E> {
        self.0.finish(result)
    }

    /// Record the result's publication, with no interval, and return it.
    pub(crate) fn finish_without_interval<T, E>(self, result: Result<T, E>) -> Result<T, E> {
        self.0.finish_without_interval(result)
    }

    /// Record the result's publication, which carries no scorable product, and return it.
    pub(crate) fn finish_without_product<T, E>(self, result: Result<T, E>) -> Result<T, E> {
        self.0.finish_without_product(result)
    }

    /// Record that the entry returned its result.
    pub(crate) fn returned(self) {
        let _ = self.finish(Ok::<(), ()>(()));
    }

    /// Record that the entry returned its result with an interval produced by `method`.
    pub(crate) fn returned_interval(self, method: &str) {
        self.0.returned_interval(method);
    }
}

/// Reading of the program an entry of the family `cell` is lowered to: how the family's
/// evaluator reads its declared inputs. A family that publishes a posterior or predictive law,
/// an envelope, a seeded simulation or a resampled interval says so; a family that evaluates
/// its declared inputs without propagating uncertainty is exact.
///
/// The match is exhaustive and has no wildcard arm: a family added to the program-family table
/// does not compile until it is classified here by what its kernel computes.
#[allow(
    clippy::too_many_lines,
    clippy::match_same_arms,
    reason = "the classification is one exhaustive table with a group of arms per reading"
)]
const fn family_reading(cell: ProgramCell) -> Reading {
    match cell {
        // Not program families: a route cell, a cyclic family, a planning design or a chain
        // is lowered by its own compiler and never enters through a family entry.
        ProgramCell::Route(_)
        | ProgramCell::CyclicFamily(_)
        | ProgramCell::Planning(_)
        | ProgramCell::PropagationChain(_) => Reading::Exact,
        ProgramCell::ObservationPosteriorUpdate
        | ProgramCell::FittedDependentMeasuredObservation
        | ProgramCell::CyclicPosteriorActionDecision
        | ProgramCell::AssessedBridgePosteriorDecision
        | ProgramCell::JointTransportEffectDecision
        | ProgramCell::PosteriorAffineBridge
        | ProgramCell::CyclicPosteriorBundleRecomputation
        | ProgramCell::CyclicPosteriorNodeBundleRecomputation
        | ProgramCell::CyclicTargetFeedbackNodeDecisionBundleRecomputation
        | ProgramCell::AssessedBridgePosteriorNodeDecisionBundleRecomputation
        | ProgramCell::JointComponentPosteriorDecision
        | ProgramCell::BoundedComponentPosteriorDecision
        | ProgramCell::PosteriorDecisionBundleRecomputation
        | ProgramCell::GraphImputationEffectDecision
        | ProgramCell::CategoricalPosteriorCandidate
        | ProgramCell::PriorSignalAdaptation
        | ProgramCell::NestedMarkovPosterior
        | ProgramCell::LearnedJointTransport
        | ProgramCell::JointBayesianTransport
        | ProgramCell::ChoiceResultInterval
        | ProgramCell::CountFittedInterval
        | ProgramCell::AdaptiveBayesianMartingaleGap
        | ProgramCell::EvidenceLedgerHierarchicalBorrowing
        | ProgramCell::PooledImputationPosterior
        | ProgramCell::RetainedSensitivityEValuePosterior
        | ProgramCell::RetainedSensitivityOmittedVariableBiasPosterior
        | ProgramCell::RetainedSensitivityMediationCorrelationPosterior
        | ProgramCell::RetainedSensitivityMediationComponentEValuePosterior
        | ProgramCell::RetainedSensitivityMediationComponentOvbPosterior
        | ProgramCell::RetainedSensitivityMsmParametersEValuePosterior
        | ProgramCell::RetainedSensitivityMsmParametersOvbPosterior
        | ProgramCell::AdaptiveLiveBayesianPosterior
        | ProgramCell::AdaptiveLiveStopping
        | ProgramCell::FlagshipUtilityUpdate
        | ProgramCell::FlagshipPriorUpdate
        | ProgramCell::FlagshipPeriodUpdate
        | ProgramCell::PosteriorIntervalAlignedDraws
        | ProgramCell::PosteriorIntervalMeaning
        | ProgramCell::ChoicePooledPosterior
        | ProgramCell::ChoiceHierarchicalPosterior
        | ProgramCell::ChoiceStudyRanking
        | ProgramCell::ChoicePooledStudyRanking
        | ProgramCell::ChoiceHierarchicalStudyRanking
        | ProgramCell::DoseGridPosteriorRow
        | ProgramCell::MeasuredExposureStructureEffect
        | ProgramCell::JointBayesianRecalculation
        | ProgramCell::ExternalLatentPosteriorMeasurement
        | ProgramCell::OutcomePriorAlphaSelection
        | ProgramCell::MappedPosteriorTransfer
        | ProgramCell::StatisticalEmpiricalSupportPosterior
        | ProgramCell::StatisticalStateSpacePosterior
        | ProgramCell::QuadraticDoseBayesian
        | ProgramCell::DoseGridFunctionalBayesian
        | ProgramCell::PenalizedPropensityAipwBayesian
        | ProgramCell::ClusteredDmlAipwBayesian
        | ProgramCell::BatchRetargetCovarianceBayesian
        | ProgramCell::LearnedContinuousTrialBayesian
        | ProgramCell::SmoothedDoseResponseBayesian
        | ProgramCell::NewPeriodRefreshBayesian
        | ProgramCell::EffectConstancyBayesian
        | ProgramCell::SharedScenarioCovarianceBayesian
        | ProgramCell::DecisionFunctionalsBayesian
        | ProgramCell::FunctionalInverseBayesian
        | ProgramCell::FiniteActionInverseBayesian
        | ProgramCell::BinaryObservationRecoveryBayesian
        | ProgramCell::ChainObservationRecoveryBayesian
        | ProgramCell::MultiSourceLimitedExperimentBayesian
        | ProgramCell::TwoStepTemporalBayesian
        | ProgramCell::AdmgConditionalBayesian
        | ProgramCell::UncertainInitialStateBayesian
        | ProgramCell::MarginalStructuralModelBayesian
        | ProgramCell::VectorTreatmentBayesian
        | ProgramCell::CategoricalTreatmentBayesian
        | ProgramCell::MechanismDiscrepancyBayesian
        | ProgramCell::LatentClassEffectsBayesian
        | ProgramCell::NonlinearMediationBayesian
        | ProgramCell::SmoothedDoseOutcomePosterior
        | ProgramCell::ProviderCallbackLawPosteriorProtocol
        | ProgramCell::RecalculationBayesian
        | ProgramCell::FiniteJointObservationDecision
        | ProgramCell::JointParticipantInferenceDecision
        | ProgramCell::RecalculationHierarchicalUpdate
        | ProgramCell::RecalculationReweightedUpdate
        | ProgramCell::AdaptiveChoiceArrival
        | ProgramCell::AlignedArrivalPosterior
        | ProgramCell::AlignedPosteriorDecisions
        | ProgramCell::DesignExternalPosteriorRows
        | ProgramCell::GraphImputationMarTransportDecision
        | ProgramCell::MeasuredExposureImputation
        | ProgramCell::PowerPriorBetaSelection
        | ProgramCell::PowerPriorGammaSelection
        | ProgramCell::PowerPriorLinearSelection
        | ProgramCell::TrialIpwTransportDecision
        | ProgramCell::SuppliedPriorSensitivityTarget
        | ProgramCell::SuppliedPosteriorPredictiveTarget
        | ProgramCell::FiniteActionDecision => Reading::Posterior,
        ProgramCell::BridgeTransportDecision
        | ProgramCell::AssessedBridgeTransportDecision
        | ProgramCell::TrialIpwPredictiveDecision
        | ProgramCell::JointTransportPredictiveDecision
        | ProgramCell::JointTransportPredictiveNodeDecisionBundleRecomputation
        | ProgramCell::TrialIpwPredictiveNodeDecisionBundleRecomputation
        | ProgramCell::GraphImputationPredictiveNodeDecisionBundleRecomputation
        | ProgramCell::GraphImputationBernoulliPredictiveWorldDecision
        | ProgramCell::GraphImputationGaussianTargetPredictiveWorldDecision
        | ProgramCell::InterventionalProbabilityAbove
        | ProgramCell::PredictiveAssessmentSealedReport
        | ProgramCell::PredictiveProperScores
        | ProgramCell::PredictiveCalibrationDiagnostics
        | ProgramCell::PredictiveDistributionDrift
        | ProgramCell::MechanismRevisionStackedComposition
        | ProgramCell::CyclicActionWorldDecision
        | ProgramCell::CyclicTargetFeedbackDecision
        | ProgramCell::DecisionFunctionalValue
        | ProgramCell::ObservationalScenarioInverse
        | ProgramCell::SupportedInputDecision
        | ProgramCell::TransportedSourceDecision
        | ProgramCell::Nowcast
        | ProgramCell::DeclaredLawDecision => Reading::Predictive,
        ProgramCell::PatientSurrogateIdentification
        | ProgramCell::SensitivityDecision
        | ProgramCell::MatchedDesignSensitivity
        | ProgramCell::SuppliedEstimateEValue
        | ProgramCell::SuppliedOmittedVariableBias
        | ProgramCell::SuppliedMediationSensitivity
        | ProgramCell::SuppliedMsmParameterSensitivity
        | ProgramCell::ZTransportMechanismSensitivity
        | ProgramCell::JointZTransportMechanismSensitivity
        | ProgramCell::TransportAssumptionRange
        | ProgramCell::JointLawDependenceEnvelope
        | ProgramCell::EvidenceLedgerDependenceRange
        | ProgramCell::DiscoveredTransportEnvelope
        | ProgramCell::MsmBoundsEstimate
        | ProgramCell::RetainedSensitivityEValue
        | ProgramCell::RetainedSensitivityOmittedVariableBias
        | ProgramCell::RetainedSensitivityMediationCorrelation
        | ProgramCell::RetainedSensitivityMediationPathOvb
        | ProgramCell::RetainedSensitivityEmpiricalMsm
        | ProgramCell::RetainedSensitivityMsmParametersOvb
        | ProgramCell::RetainedSensitivityMsmParametersEValue
        | ProgramCell::RetainedSensitivityMsmParametersRefitOvb
        | ProgramCell::FixedGraphOutcomeKernelSensitivity
        | ProgramCell::FixedGraphTreatmentLevelKernelSensitivity
        | ProgramCell::FixedGraphRootMechanismSensitivity
        | ProgramCell::FixedGraphConditionalMechanismSensitivity
        | ProgramCell::ScenarioEnvelopeEstimate
        | ProgramCell::DiscoveredTemporalClassEnvelope
        | ProgramCell::RetainedEValueRange
        | ProgramCell::RetainedMediationComponentEValueRange
        | ProgramCell::DecisionReliabilitySelectionAwareEvaluation
        | ProgramCell::ChainRobustDecision
        | ProgramCell::MissingOutcomeDepartureSensitivity
        | ProgramCell::AssessedBridgeRobustDecision
        | ProgramCell::IdentifiedSetBridge
        | ProgramCell::IdentifiedSetDecision
        | ProgramCell::SuppliedClaimDecision
        | ProgramCell::PreferenceCompatibleSet => Reading::Envelope,
        ProgramCell::DeclaredObservation
        | ProgramCell::AggregateObservation
        | ProgramCell::FittedModelSimulation
        | ProgramCell::MarkedEventProcess
        | ProgramCell::DecisionReliabilityAssessment
        | ProgramCell::DecisionReliabilityDerivation
        | ProgramCell::TypedTransportContrast
        | ProgramCell::AdaptiveWeightingSimulation
        | ProgramCell::PriorPredictiveCheck
        | ProgramCell::PosteriorPredictiveCheck
        | ProgramCell::AdaptiveParticipantProcedure
        | ProgramCell::ContinuousSimex
        | ProgramCell::ExposureMisclassificationDraws
        | ProgramCell::SoftExposureDraws
        | ProgramCell::DetectionDependentPrevalenceDraws
        | ProgramCell::RepeatCodedExposureDraws
        | ProgramCell::AdaptivePolicySearch
        | ProgramCell::DecisionDrawsRanking
        | ProgramCell::DesignRanking
        | ProgramCell::ProviderComposition
        | ProgramCell::LawReconciliation
        | ProgramCell::ProviderCompositionInterval
        | ProgramCell::ProviderLawVerification => Reading::MonteCarlo,
        ProgramCell::ContinuousChainTransport
        | ProgramCell::SamplingAssumptionUnion
        | ProgramCell::IidSamplingAssumptionUnion
        | ProgramCell::ClusterSamplingAssumptionUnion
        | ProgramCell::MovingBlockSamplingAssumptionUnion
        | ProgramCell::StratifiedClusterSamplingAssumptionUnion
        | ProgramCell::StratifiedMovingBlockSamplingAssumptionUnion
        | ProgramCell::PanelBlockSamplingAssumptionUnion
        | ProgramCell::PolicySubsampling
        | ProgramCell::TrialBridgePercentileInterval
        | ProgramCell::SamplingDistributionBridge
        | ProgramCell::GraphImputationBernoulliPredictiveClusterBootstrapDecision
        | ProgramCell::GraphImputationGaussianPredictiveClusterBootstrapDecision
        | ProgramCell::GraphImputationTransportClusterBootstrapDecision
        | ProgramCell::GraphImputationConfoundedTransportClusterBootstrapDecision
        | ProgramCell::GraphImputationKernelTransportClusterBootstrapDecision
        | ProgramCell::GraphImputationConfoundedKernelTransportClusterBootstrapDecision
        | ProgramCell::NestedMarkovFisherInterval
        | ProgramCell::SampledCounterfactualTransportInterval
        | ProgramCell::SampledObservationRecovery
        | ProgramCell::MeasuredSampledObservationRecovery
        | ProgramCell::DoseGridBiasAware
        | ProgramCell::AdaptiveResultInterval
        | ProgramCell::CohortMeanInterval
        | ProgramCell::TemporalDependentInterval
        | ProgramCell::JointZTransportSensitivityInterval
        | ProgramCell::DiscoveredClassTransport
        | ProgramCell::PreferenceChoiceModel
        | ProgramCell::TypedTransportInterval
        | ProgramCell::JointLawTransportedSpread
        | ProgramCell::JointLawLinearSpread
        | ProgramCell::JointLawFunctionalSpread
        | ProgramCell::SampleSplitEffectHc3
        | ProgramCell::SampleSplitEffectHc1
        | ProgramCell::SampleSplitEffectCluster
        | ProgramCell::EvidenceLedgerRandomEffects
        | ProgramCell::AdaptiveLiveConfidenceSequence
        | ProgramCell::DiscoveredTrialConfidenceSet
        | ProgramCell::LearnedTrialAipwBootstrap
        | ProgramCell::LearnedContinuousTrialAnalytic
        | ProgramCell::LearnedContinuousTrialBootstrap
        | ProgramCell::CrossWorldWholePathSpread
        | ProgramCell::TrajectorySurvivalBootstrap
        | ProgramCell::DeclaredScenarioCovariance
        | ProgramCell::StructureStabilityFrequencies
        | ProgramCell::JointStaticRegimeBootstrapEvidence
        | ProgramCell::DecisionMarginIntervalCandidates
        | ProgramCell::DecisionReliabilityOptimalityConfidenceSet
        | ProgramCell::DecisionReliabilityRankingProbabilityInterval
        | ProgramCell::DecisionReliabilitySelectionCorrectedInterval
        | ProgramCell::CrossWorldSampledAndIntervalReadings
        | ProgramCell::ScientificBridgeInterval
        | ProgramCell::CompactExportEvaluation
        | ProgramCell::JointLawComposedInterval
        | ProgramCell::JointLawComposedIntervalCheck
        | ProgramCell::EvidenceLedgerPooledInterval
        | ProgramCell::EventCountInterval
        | ProgramCell::PredictiveScoreInterval
        | ProgramCell::PredictiveScoreDifferences
        | ProgramCell::BridgeTransportPremiseAssessment
        | ProgramCell::DetectionDependentPrevalenceCorrection
        | ProgramCell::ExposureMisclassificationCorrection
        | ProgramCell::SoftExposureCorrection
        | ProgramCell::RepeatCodingsLatentClass
        | ProgramCell::MeasuredExposurePooling
        | ProgramCell::IntegratedScheduleDecision
        | ProgramCell::LongitudinalJointSensitivity
        | ProgramCell::SampleSplitEffect
        | ProgramCell::SampleSplitParentSetEffect
        | ProgramCell::SampledCounterfactualTransport
        | ProgramCell::SampledTemporalPathTransport
        | ProgramCell::SharedScenarioCovariance
        | ProgramCell::ZTransportEstimate
        | ProgramCell::TypedMechanismFit
        | ProgramCell::TypedMechanismRefit
        | ProgramCell::TypedTransportUncertainty => Reading::Sampling,
        ProgramCell::ObservationalPolicy
        | ProgramCell::ObservationEvidenceRequirement
        | ProgramCell::JointMeasuredObservation
        | ProgramCell::DependentMeasuredObservation
        | ProgramCell::TemporalPathTransport
        | ProgramCell::SequentialPolicyReliability
        | ProgramCell::BundleRecomputation
        | ProgramCell::BridgeIntervalThreshold
        | ProgramCell::JointOutcomeBridge
        | ProgramCell::BridgeBundleRecomputation
        | ProgramCell::TrialIpwNodeBundleRecomputation
        | ProgramCell::GraphImputationTransportNodeBundleRecomputation
        | ProgramCell::JointTransportEffectNodeBundleRecomputation
        | ProgramCell::SequentialPolicyReliabilityNodeBundleRecomputation
        | ProgramCell::CohortDecisionBundleRecomputation
        | ProgramCell::CounterfactualTransportDecisionBundleRecomputation
        | ProgramCell::LedgerPooledDecisionBundleRecomputation
        | ProgramCell::DirectPagIdentification
        | ProgramCell::GraphImputation
        | ProgramCell::GraphImputationTransportDecision
        | ProgramCell::GraphImputationConfoundedTransportDecision
        | ProgramCell::GraphImputationKernelTransportDecision
        | ProgramCell::MnarFixedShift
        | ProgramCell::LatentSoftIntervention
        | ProgramCell::EventProcess
        | ProgramCell::JointPanelResponse
        | ProgramCell::JointPanelTimeVarying
        | ProgramCell::JointPanelImputation
        | ProgramCell::JointPanelProgramSearch
        | ProgramCell::JointPanelProgramSelection
        | ProgramCell::JointPanelExperiment
        | ProgramCell::JointDesign
        | ProgramCell::DiscoveryValidation
        | ProgramCell::GraphFalsification
        | ProgramCell::TransportedPathSpecific
        | ProgramCell::FittedModelAttribution
        | ProgramCell::LocalCyclicCallback
        | ProgramCell::ContractLawDecision
        | ProgramCell::InverseQueryDecision
        | ProgramCell::EvidenceObligations
        | ProgramCell::IdentificationRepair
        | ProgramCell::StudyAdditionPlanning
        | ProgramCell::ZTransportEvidencePlanning
        | ProgramCell::StructureIdentification
        | ProgramCell::ClassicalTransportIdentification
        | ProgramCell::ZTransportIdentification
        | ProgramCell::MzTransportIdentification
        | ProgramCell::MixedSourceIdentification
        | ProgramCell::AdmgConditionalTransportIdentification
        | ProgramCell::CounterfactualTransportIdentification
        | ProgramCell::ObservationRecoveryIdentification
        | ProgramCell::ChainRecoveryIdentification
        | ProgramCell::DescriptiveComparison
        | ProgramCell::MatchedCaseControl
        | ProgramCell::TemporalLinearPrediction
        | ProgramCell::ExternalFeedbackEquilibrium
        | ProgramCell::ChainObservationRecovery
        | ProgramCell::ExternalPriorComposition
        | ProgramCell::ExternalPriorTransport
        | ProgramCell::TransportResponseGrid
        | ProgramCell::TransportScenarioSet
        | ProgramCell::MeasurementModelTransport
        | ProgramCell::PooledDifferentialTransport
        | ProgramCell::TransportedCohortEffect
        | ProgramCell::SmoothedDoseLearnerTransport
        | ProgramCell::ExternalFeedbackFit
        | ProgramCell::PerPopulationStructureSearch
        | ProgramCell::ScopedStaticSearch
        | ProgramCell::TrialAipwLearnerTransport
        | ProgramCell::JointCellsLearnerFit
        | ProgramCell::HawkesExcitation
        | ProgramCell::HawkesParameterBridge
        | ProgramCell::TradeoffLawDecision
        | ProgramCell::TradeoffCertifiedLawDecision
        | ProgramCell::TradeoffStructuralDecision
        | ProgramCell::TradeoffCertifiedStructuralDecision
        | ProgramCell::PreferenceAttachedDecision
        | ProgramCell::CertifiedPreferenceAttachedDecision
        | ProgramCell::ContractAttachedDecision
        | ProgramCell::JointScenarioAttachedDecision
        | ProgramCell::EvsiAttachedDecision
        | ProgramCell::CrossWorldFiniteExecution
        | ProgramCell::GeneralTemporalCounterfactual
        | ProgramCell::SequentialPolicyEvaluation
        | ProgramCell::DiscretizedLinearGaussianBridge
        | ProgramCell::FittedMechanismTransport
        | ProgramCell::TransportedPolicyEvaluation
        | ProgramCell::TemporalPolicyEvaluation
        | ProgramCell::AdaptiveTrialTransport
        | ProgramCell::SynthesisPooling
        | ProgramCell::SynthesisBorrowing
        | ProgramCell::SynthesisTransportedPrior
        | ProgramCell::SurrogateBridge
        | ProgramCell::NativeCohortFit
        | ProgramCell::CompactModelRefit
        | ProgramCell::ComposedSourceInverse
        | ProgramCell::CohortSourceInverse
        | ProgramCell::TransportedSourceInverse
        | ProgramCell::FiniteActionInverse
        | ProgramCell::CrossWorldEdgeContrast
        | ProgramCell::CounterfactualIdEvaluation
        | ProgramCell::TypedMechanismTransport
        | ProgramCell::JointLawTransported
        | ProgramCell::JointLawLinearMoments
        | ProgramCell::JointLawAlignedFunctional
        | ProgramCell::JointLawExceedance
        | ProgramCell::AdaptiveProcedureLaw
        | ProgramCell::AdaptiveDecisionReport
        | ProgramCell::AdaptiveOrderedPValue
        | ProgramCell::AdaptiveAnytimeExclusion
        | ProgramCell::AdaptiveRepeatedMeasures
        | ProgramCell::SampleSplitDiscovery
        | ProgramCell::LearnedRpcmciDiscovery
        | ProgramCell::EvidenceLedgerStatisticalPooling
        | ProgramCell::EvidenceLedgerEqualStudyGaussian
        | ProgramCell::CategoricalTreatmentDeclared
        | ProgramCell::CounterfactualTransportEvaluation
        | ProgramCell::RetainedDataDiagnostics
        | ProgramCell::PreparedDataDiagnostics
        | ProgramCell::BatchDataDiagnostics
        | ProgramCell::QuadraticDoseEstimate
        | ProgramCell::DoseGridFunctionalEstimate
        | ProgramCell::EffectConstancyConsumers
        | ProgramCell::FiniteDiscreteContrastEstimate
        | ProgramCell::HorizonCompositionFunctional
        | ProgramCell::MzTransportPoint
        | ProgramCell::MzTransportEmpirical
        | ProgramCell::RankDropEstimate
        | ProgramCell::ObservationRecoveryEstimate
        | ProgramCell::CallerRepairRanking
        | ProgramCell::RepairSearchReceipt
        | ProgramCell::StalenessBaseline
        | ProgramCell::PreparedStalenessReport
        | ProgramCell::ArtifactStalenessReport
        | ProgramCell::TransportGridEmpirical
        | ProgramCell::TransportGridExact
        | ProgramCell::MeasurementModelTransportEstimate
        | ProgramCell::AdaptiveRegimeEvidence
        | ProgramCell::PreparedPolicyValue
        | ProgramCell::AdaptiveLiveRepeatedMeasuresWeighting
        | ProgramCell::AdaptiveLiveWeighting
        | ProgramCell::AdaptiveLiveGroupSequential
        | ProgramCell::FileWeightedGaussian
        | ProgramCell::FlagshipMixed
        | ProgramCell::DiscoveredTrialCompatibleEstimate
        | ProgramCell::FactorizedJointCells
        | ProgramCell::CheckedStudyClaimComposition
        | ProgramCell::ObservationalSurvivalEffect
        | ProgramCell::RecipeLogisticStandardization
        | ProgramCell::SourceEvidenceResolution
        | ProgramCell::BinaryNestedMarkovPilot
        | ProgramCell::TemporalSelectiveExecution
        | ProgramCell::TemporalFixedPopulation
        | ProgramCell::VectorTreatmentFit
        | ProgramCell::GcmContrastSet
        | ProgramCell::CohortTransportFromResult
        | ProgramCell::DesignRankingEvaluation
        | ProgramCell::LearnedTrialAipwPoint
        | ProgramCell::LearnedContinuousTrialPoint
        | ProgramCell::JointDistributionMoments
        | ProgramCell::LoadedJointMoments
        | ProgramCell::ComposedForwardSource
        | ProgramCell::ChoicePooledStopping
        | ProgramCell::ChoiceHierarchicalStopping
        | ProgramCell::ChoiceOperatingCharacteristics
        | ProgramCell::AdmgConditionalTransport
        | ProgramCell::MixedSourcePoint
        | ProgramCell::CohortDeclaredShift
        | ProgramCell::CohortMeanContrast
        | ProgramCell::ContinuousOutcomeError
        | ProgramCell::ContinuousRegressionCalibration
        | ProgramCell::CrossWorldFiniteScmResume
        | ProgramCell::DiscretizedLinearGaussianScm
        | ProgramCell::ExactLawTransport
        | ProgramCell::EvidencePlanOverRoutes
        | ProgramCell::FallbackEvidenceNeeds
        | ProgramCell::LatentClassEffects
        | ProgramCell::MeasuredExposureEffect
        | ProgramCell::JointLinearResponseWorlds
        | ProgramCell::TierDiagnosticsReading
        | ProgramCell::TargetRefutation
        | ProgramCell::TargetRefutationRetained
        | ProgramCell::RootCauseRanking
        | ProgramCell::ContractBoundDesignRanking
        | ProgramCell::RepairBoundDesignRanking
        | ProgramCell::ProposalReceiptArrival
        | ProgramCell::CpdagCompletionEstimate
        | ProgramCell::ScenarioInvarianceReport
        | ProgramCell::TwoStepTemporalEstimate
        | ProgramCell::FittedMechanismQuery
        | ProgramCell::DiscoveredStaticTransportEstimate
        | ProgramCell::DiscoveredTemporalTransportEstimate
        | ProgramCell::RandomizedQuantileGrid
        | ProgramCell::MechanismDiscrepancyDiagnostic
        | ProgramCell::GeneralizedPropensityAipw
        | ProgramCell::NonlinearMediationEstimate
        | ProgramCell::ProposalArrival
        | ProgramCell::SplitEffectEstimate
        | ProgramCell::ClassicalMeasurementError
        | ProgramCell::RepeatedMeasurementError
        | ProgramCell::BinaryMisclassification
        | ProgramCell::ProbabilisticCategoricalMeasurement
        | ProgramCell::RetainedOmittedVariableBiasRange
        | ProgramCell::RetainedMediationCorrelationRange
        | ProgramCell::RetainedMediationPathBiasRange
        | ProgramCell::RetainedMediationComponentBiasRange
        | ProgramCell::SmoothedDoseSerialWeighted
        | ProgramCell::SmoothedDoseSerial
        | ProgramCell::SmoothedDoseClusteredWeighted
        | ProgramCell::SmoothedDoseClustered
        | ProgramCell::SmoothedDoseWeighted
        | ProgramCell::SmoothedDoseResponse
        | ProgramCell::ZTransportIndependentComponents
        | ProgramCell::ZTransportFactorizedComponents
        | ProgramCell::JointExcursionEvidence
        | ProgramCell::JointStaticRegimeEvidence
        | ProgramCell::MatchedPairEvidence
        | ProgramCell::SwitchbackEvidence
        | ProgramCell::ClusterEvidence
        | ProgramCell::WeightedTargetEffect
        | ProgramCell::ClusteredDmlAipw
        | ProgramCell::PenalizedPropensityAipw
        | ProgramCell::ConditionalStudyRanking
        | ProgramCell::MechanismChangeDetection
        | ProgramCell::UnitChangeAttribution
        | ProgramCell::IntrinsicInfluenceAttribution
        | ProgramCell::DecisionStructuralPolicy
        | ProgramCell::DecisionRobustVerdicts
        | ProgramCell::DecisionScenarioClaims
        | ProgramCell::CompositionVerifiers
        | ProgramCell::CompositionMultiSource
        | ProgramCell::NativeResponseClaimSource
        | ProgramCell::ChainDecision
        | ProgramCell::ExcursionPanelBridge
        | ProgramCell::JointExcursionPanelBridge
        | ProgramCell::DesignExternalSignal
        | ProgramCell::DesignStudyCandidate
        | ProgramCell::RolloutStateConsumption
        | ProgramCell::MechanismCompositionAcyclicJointModel
        | ProgramCell::EffectConstancyTest
        | ProgramCell::RandomizedMissingOutcomesItt
        | ProgramCell::GcmMechanismSelection
        | ProgramCell::BatchRetargetCovariance
        | ProgramCell::DmlScoreCovariance
        | ProgramCell::PreparedAdjustedRecalculation
        | ProgramCell::PreparedScoreRetarget
        | ProgramCell::BatchJointFamilyInference
        | ProgramCell::SamplingWeightsEstimate
        | ProgramCell::OutcomeNuisancePrior
        | ProgramCell::ResponseGamDerivative
        | ProgramCell::SyntheticControlPoint
        | ProgramCell::StatisticalLearnedCategorical
        | ProgramCell::StatisticalPlugin
        | ProgramCell::GraphSelectionPerImputation
        | ProgramCell::TemporalUncertainInitialState
        | ProgramCell::ProviderCallbackReplayPolicy
        | ProgramCell::ProviderCallbackConsumers
        | ProgramCell::ProviderCallbackPortableResult
        | ProgramCell::RecalculationSelective
        | ProgramCell::RecalculationAdjusted
        | ProgramCell::RecalculationFrozenScoresArtifact
        | ProgramCell::RecalculationFrozenScores
        | ProgramCell::RecalculationDesignSpecific
        | ProgramCell::RecalculationDoublyRobust
        | ProgramCell::RecalculationTemporal
        | ProgramCell::RecalculationStaticResponse
        | ProgramCell::RecalculationComposite
        | ProgramCell::ScientificBridgeClaim
        | ProgramCell::JointLawRowPairing
        | ProgramCell::CyclicEvidenceJointLaw
        | ProgramCell::DependentPolicyEvaluation
        | ProgramCell::DesignConstrainedContinuousSignal
        | ProgramCell::MechanismPartialPooling
        | ProgramCell::MechanismJointPartialPooling
        | ProgramCell::MechanismRevisionDiscoveryProposals
        | ProgramCell::MechanismRevisionInterventionalStacking
        | ProgramCell::JointLawMixture
        | ProgramCell::AlignedDrawMoments
        | ProgramCell::ConformalSplitInterval
        | ProgramCell::ConformalRollingInterval
        | ProgramCell::ConformalWeightedInterval
        | ProgramCell::ConformalAdaptiveInterval
        | ProgramCell::ConformalizedQuantileInterval
        | ProgramCell::DeclaredLawStacking
        | ProgramCell::DeclaredLawAttribution
        | ProgramCell::DeclaredLawAggregate
        | ProgramCell::DeclaredLawModelInterval => Reading::Exact,
    }
}

/// Run an entry as the compiled program of its family `cell`: outside a lowered dispatch the
/// entry's declared inputs (`question`) are lowered into a program of the family, with the
/// reading the family's evaluator has, and the family's support gate is passed under the
/// program's scope; inside a lowered dispatch the entry is one step of the enclosing program
/// and passes its family unit's gate. Returns the context the entry computes under and its
/// publication.
///
/// Outside a lowered dispatch the returned context is scoped to the entry's program, so the
/// kernel runs as the program's dispatch and a public builder it reaches is refused as a
/// re-entry; the publication carries the program's identity ([`FamilyPublication::identity`]).
/// Inside a lowered dispatch the context is the enclosing program's.
///
/// # Errors
/// A release build's refusal of a family whose unit has no current verification pass.
pub(crate) fn enter_family(
    ctx: &ExecutionContext,
    cell: ProgramCell,
    evaluator: &'static str,
    question: [u8; 32],
) -> Result<(ExecutionContext, FamilyPublication), antecedent_core::NotSupported> {
    let route = cell.plan_route();
    let nested = |ctx: &ExecutionContext| {
        nested_family(Some(ctx), cell).map(|publication| (ctx.clone(), publication))
    };
    if ctx.lowered_dispatch().is_some() {
        return nested(ctx);
    }
    let lowered = lower_entry(
        cell,
        route.as_str(),
        FunctionalKind::PropagatedChain,
        "declared_entry",
        question,
        evaluator,
        family_reading(cell),
    );
    match lowered {
        Ok(lowered) => {
            let route = lowered.route();
            let decision = crate::support::unit::route_decision(route);
            let identity = lowered.identity();
            let computing = ctx.enter_lowered_dispatch(identity);
            crate::analysis::program_handle::gate_with_decision(&computing, route, decision.clone())
                .map(|publication| {
                    (computing, FamilyPublication(publication, decision, Some(identity)))
                })
        }
        // The program's operators are constants that always declare; were one to fail, the
        // entry still passes its family unit's gate.
        Err(_) => nested(ctx),
    }
}

/// Scope `ctx` to the program `lowered` and pass the support gate of its route.
fn enter_lowered(
    ctx: &ExecutionContext,
    lowered: &LoweredProgram,
) -> Result<(ExecutionContext, FamilyPublication), antecedent_core::NotSupported> {
    let route = lowered.route();
    let decision = crate::support::unit::route_decision(route);
    let identity = lowered.identity();
    let computing = ctx.enter_lowered_dispatch(identity);
    crate::analysis::program_handle::gate_with_decision(&computing, route, decision.clone())
        .map(|publication| (computing, FamilyPublication(publication, decision, Some(identity))))
}

/// Run an entry as `lowered`, a program of the family `cell` that the entry's own compiler
/// sealed: the program a producer of the same declared inputs runs, so the entry and its
/// producer share one program identity and one unit. Inside a lowered dispatch the entry is
/// one step of the enclosing program and passes its family unit's gate, as in
/// [`enter_family`].
///
/// # Errors
/// A release build's refusal of a family whose unit has no current verification pass.
pub(crate) fn enter_lowered_program(
    ctx: &ExecutionContext,
    cell: ProgramCell,
    lowered: &LoweredProgram,
) -> Result<(ExecutionContext, FamilyPublication), antecedent_core::NotSupported> {
    if ctx.lowered_dispatch().is_some() {
        return nested_family(Some(ctx), cell).map(|publication| (ctx.clone(), publication));
    }
    enter_lowered(ctx, lowered)
}

/// [`enter_family`], kept under its former name for the entries whose kernels run under the
/// context they are given.
///
/// # Errors
/// As [`enter_family`].
pub(crate) fn enter_family_dispatch(
    ctx: &ExecutionContext,
    cell: ProgramCell,
    evaluator: &'static str,
    question: [u8; 32],
) -> Result<(ExecutionContext, FamilyPublication), antecedent_core::NotSupported> {
    enter_family(ctx, cell, evaluator, question)
}

/// Identity of a table an entry reads: its typed contents, validity, mask and weights, and its
/// schema. For a declared input that must bind the data a result was computed from.
pub(crate) fn table_identity(data: &antecedent_data::TabularData) -> [u8; 32] {
    use antecedent_data::TableView;
    let storage = data.storage();
    let mut writer = antecedent_core::CanonicalWriter::new("antecedent.supplied_terminal.table.v1");
    writer.bytes(&storage.content_digest());
    writer.bytes(&antecedent_data::source::schema_digest(data.schema()));
    writer.finish()
}

/// The unit the program of the family `cell` publishes under: the unit its route names.
#[must_use]
pub(crate) const fn family_unit(cell: ProgramCell) -> crate::support::unit::UnitId {
    let route = cell.plan_route();
    crate::support::unit::UnitId::new(match route.unit() {
        Some(unit) => unit,
        None => route.as_str(),
    })
}

/// What the measurement records say about the products of the unit the family `cell` publishes
/// under.
#[must_use]
pub(crate) fn family_measurement(cell: ProgramCell) -> crate::support::Measurement {
    crate::support::capability_measurement(family_unit(cell))
}

/// The context an entry that takes none runs under: the workflow context of the calling
/// thread (its budget and cancellation, as the numerical kernels read them through
/// `numerical_admission`), or the production default when the thread carries none.
pub(crate) fn ambient_context() -> ExecutionContext {
    antecedent_core::numerical_admission::context()
        .unwrap_or_else(|| ExecutionContext::production_default(0))
}

/// [`enter_family`] under [`ambient_context`], for an entry that takes no [`ExecutionContext`]
/// and has no variant that does. Returns the scoped context the kernel computes under; a
/// kernel that reads its context only through `numerical_admission` runs inside
/// `numerical_admission::with_context(&scoped, ..)`.
///
/// # Errors
/// A release build's refusal of a family whose unit has no current verification pass.
pub(crate) fn enter_family_ambient(
    cell: ProgramCell,
    evaluator: &'static str,
    question: [u8; 32],
) -> Result<(ExecutionContext, FamilyPublication), antecedent_core::NotSupported> {
    enter_family(&ambient_context(), cell, evaluator, question)
}

/// Publish one unit of a program that is already running: the family `cell` names the unit,
/// derived from the family's route, and the publication is nested in the enclosing program.
/// `ctx` is the enclosing program's context; `None` records what a release build refuses in
/// the calling thread's log.
///
/// # Errors
/// A release build's refusal of a family whose unit has no current verification pass.
pub(crate) fn nested_family(
    ctx: Option<&ExecutionContext>,
    cell: ProgramCell,
) -> Result<FamilyPublication, antecedent_core::NotSupported> {
    let route = cell.plan_route();
    let key = crate::support::unit::SupportKey::Unit(crate::support::unit::UnitId::new(
        route.unit().unwrap_or(route.as_str()),
    ));
    crate::support::unit::begin_publication(ctx, &key, route.as_str()).map(|publication| {
        let decision = publication.decision().clone();
        FamilyPublication(
            ProgramPublication::family_step(route.as_str(), &decision.unit),
            Some(decision),
            None,
        )
    })
}

#[cfg(test)]
mod family_dispatch_tests {
    use super::*;

    fn question(tag: &str) -> [u8; 32] {
        crate::analysis::supplied_identity::Declaration::new(tag).finish()
    }

    #[test]
    fn a_dispatch_entry_computes_under_its_program_scope() {
        let ctx = ExecutionContext::for_tests(7);
        let cell = ProgramCell::GcmMechanismSelection;
        let (scoped, publication) =
            enter_family_dispatch(&ctx, cell, "scoped entry", question("scope"))
                .expect("a development build passes the family gate");
        assert!(scoped.lowered_dispatch().is_some(), "the entry runs as its program's dispatch");
        assert!(ctx.lowered_dispatch().is_none());
        publication.returned();
    }

    #[test]
    fn an_entry_inside_a_dispatch_is_a_step_of_it() {
        let ctx = ExecutionContext::for_tests(7);
        let cell = ProgramCell::GcmMechanismSelection;
        let (outer, _) = enter_family_dispatch(&ctx, cell, "outer entry", question("outer"))
            .expect("a development build passes the family gate");
        let (inner, _) = enter_family_dispatch(&outer, cell, "inner entry", question("inner"))
            .expect("a step passes its family unit's gate");
        assert_eq!(inner.lowered_dispatch(), outer.lowered_dispatch());
    }

    #[test]
    fn an_entry_carries_its_program_identity_and_scope() {
        let ctx = ExecutionContext::for_tests(7);
        let cell = ProgramCell::GcmMechanismSelection;
        let (scoped, publication) = enter_family(&ctx, cell, "entry", question("entry"))
            .expect("a development build passes the family gate");
        assert!(ctx.lowered_dispatch().is_none());
        assert_eq!(scoped.lowered_dispatch(), publication.identity());
        publication.returned();
    }

    /// The declared reading of each cell, written down independently of `family_reading`: what
    /// the entry's own doc line in the program-family table says its kernel publishes.
    #[test]
    fn family_readings_follow_what_each_entry_declares() {
        let declared = [
            (ProgramCell::PredictiveProperScores, Reading::Predictive),
            (ProgramCell::PredictiveScoreInterval, Reading::Sampling),
            (ProgramCell::PredictiveScoreDifferences, Reading::Sampling),
            (ProgramCell::PredictiveCalibrationDiagnostics, Reading::Predictive),
            (ProgramCell::PredictiveDistributionDrift, Reading::Predictive),
            (ProgramCell::ScientificBridgeInterval, Reading::Sampling),
            (ProgramCell::JointLawComposedInterval, Reading::Sampling),
            (ProgramCell::JointLawComposedIntervalCheck, Reading::Sampling),
            (ProgramCell::JointLawMixture, Reading::Exact),
            (ProgramCell::JointLawDependenceEnvelope, Reading::Envelope),
            (ProgramCell::AlignedDrawMoments, Reading::Exact),
            (ProgramCell::EvidenceLedgerRandomEffects, Reading::Sampling),
            (ProgramCell::EvidenceLedgerPooledInterval, Reading::Sampling),
            (ProgramCell::DecisionMarginIntervalCandidates, Reading::Sampling),
            (ProgramCell::AdaptiveWeightingSimulation, Reading::MonteCarlo),
            (ProgramCell::GcmMechanismSelection, Reading::Exact),
        ];
        for (cell, reading) in declared {
            assert_eq!(family_reading(cell), reading, "{cell:?}");
        }
    }

    /// The doc line each program family declares in the table is independent data: a family that
    /// says it publishes a bootstrap, a posterior mean or an envelope reads that way.
    #[test]
    fn family_readings_agree_with_the_table_doc_lines() {
        let table = include_str!("lowering/program_families.rs");
        let mut doc = String::new();
        let mut checked = 0;
        for line in table.lines().map(str::trim) {
            if let Some(text) = line.strip_prefix("///") {
                doc.push_str(text);
                doc.push(' ');
                continue;
            }
            if let Some((name, _)) = line.split_once(" => ") {
                let lower = doc.to_lowercase();
                let expected = if lower.contains("bootstrap") && !lower.contains("posterior") {
                    Some(Reading::Sampling)
                } else if lower.contains("publishes the posterior mean") {
                    Some(Reading::Posterior)
                } else {
                    None
                };
                if let (Some(expected), Some(&(cell, _))) =
                    (expected, ProgramCell::FAMILIES.iter().find(|(cell, _)| cell.as_str() == name))
                {
                    assert_eq!(family_reading(cell), expected, "{name}: {doc}");
                    checked += 1;
                }
            }
            doc.clear();
        }
        assert!(checked > 20, "the doc lines name at least twenty bootstrap or posterior families");
    }

    /// The readings the entries themselves declare, found in the crate's sources: the `cell`
    /// of each program literal paired with the `uncertainty` or `reading` it declares.
    fn declared_entry_readings() -> std::collections::BTreeMap<String, Vec<Reading>> {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("the source tree reads") {
                let path = entry.expect("a directory entry").path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    out.push(path);
                }
            }
        }
        fn word_starts(text: &str, key: &str) -> Vec<usize> {
            text.match_indices(key)
                .map(|(at, _)| at)
                .filter(|&at| {
                    !text[..at].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_')
                })
                .collect()
        }
        fn path_ident(text: &str, anchor: &str) -> Option<String> {
            let rest = text.trim_start();
            let rest = rest.strip_prefix("crate::planner::lowered::").unwrap_or(rest);
            let rest = rest.strip_prefix("crate::analysis::supplied_terminal::").unwrap_or(rest);
            let rest = rest.strip_prefix(anchor)?;
            let name: String =
                rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            (!name.is_empty()).then_some(name)
        }
        let mut files = Vec::new();
        walk(
            &std::path::Path::new(
                std::env::var("CARGO_MANIFEST_DIR")
                    .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                    .leak() as &'static str,
            )
            .join("src"),
            &mut files,
        );
        let mut declared = std::collections::BTreeMap::<String, Vec<Reading>>::new();
        for file in files {
            let text = std::fs::read_to_string(&file).expect("a source file reads");
            let starts = word_starts(&text, "cell:");
            for (i, &at) in starts.iter().enumerate() {
                let Some(cell) = path_ident(&text[at + 5..], "ProgramCell::") else { continue };
                let mut end = starts.get(i + 1).copied().unwrap_or(text.len()).min(at + 2500);
                while !text.is_char_boundary(end) {
                    end -= 1;
                }
                let window = &text[at..end];
                let found = word_starts(window, "uncertainty:")
                    .into_iter()
                    .map(|w| (w + 12, "UncertaintyReading::"))
                    .chain(
                        word_starts(window, "reading:").into_iter().map(|w| (w + 8, "Reading::")),
                    );
                for (from, anchor) in found {
                    let Some(name) = path_ident(&window[from..], anchor) else { continue };
                    let reading = match name.as_str() {
                        "None" | "Exact" => Reading::Exact,
                        "Predictive" => Reading::Predictive,
                        "Posterior" => Reading::Posterior,
                        "Envelope" | "AssumptionEnvelope" => Reading::Envelope,
                        "MonteCarlo" => Reading::MonteCarlo,
                        "Sampling" => Reading::Sampling,
                        _ => continue,
                    };
                    let readings = declared.entry(cell.clone()).or_default();
                    if !readings.contains(&reading) {
                        readings.push(reading);
                    }
                }
            }
        }
        declared
    }

    /// The entries' own declarations are the oracle: a family whose entries declare exactly one
    /// reading reads that way. Cells whose entries declare several readings (a family with an
    /// exact and an empirical form) are not covered by this rule, and the exemptions below are
    /// the cells whose declaration is not the reading the family publishes.
    #[test]
    fn family_readings_equal_what_the_entries_declare() {
        let exempt = [
            // The kernel runs exact or envelope worlds depending on the declared request.
            "CrossWorldFiniteExecution",
            // The kernel is exact or predictive depending on the declared query.
            "InverseQueryDecision",
            // The entry evaluates the declared assumption values exactly; the family publishes
            // the range over them, an envelope.
            "TransportAssumptionRange",
        ];
        let declared = declared_entry_readings();
        let mut checked = 0;
        for &(cell, _) in ProgramCell::FAMILIES {
            let name = cell.as_str();
            let Some(readings) = declared.get(name) else { continue };
            if readings.len() != 1 || exempt.contains(&name) {
                continue;
            }
            assert_eq!(family_reading(cell), readings[0], "{name}");
            checked += 1;
        }
        assert!(checked > 50, "the entries declare a reading for most families ({checked})");
    }

    #[test]
    fn every_family_lowers_to_the_claim_its_reading_declares() {
        for &(cell, _) in ProgramCell::FAMILIES {
            let reading = family_reading(cell);
            let lowered = lower_entry(
                cell,
                cell.plan_route().as_str(),
                FunctionalKind::PropagatedChain,
                "declared_entry",
                question("reading"),
                "reading entry",
                reading,
            )
            .expect("the family's operators declare");
            assert_eq!(lowered.claim().uncertainty, reading.uncertainty(), "{cell:?}");
            assert_eq!(
                lowered.claim().kind == Some(ClaimKind::Mixture),
                reading == Reading::Posterior,
                "{cell:?}"
            );
        }
    }

    #[test]
    fn a_table_identity_follows_the_table() {
        let data = |values: Vec<f64>| {
            antecedent_data::TabularData::from_f64_columns([("x", values.as_slice())])
                .expect("one column")
        };
        assert_eq!(table_identity(&data(vec![1.0, 2.0])), table_identity(&data(vec![1.0, 2.0])));
        assert_ne!(table_identity(&data(vec![1.0, 2.0])), table_identity(&data(vec![1.0, 2.5])));
    }
}
