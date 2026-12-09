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
    #[allow(dead_code, reason = "read by the lowering tests and by results that stamp it")]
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
/// an envelope, a seeded simulation or a resampled interval says so; every other family is an
/// exact evaluation of its declared inputs.
const fn family_reading(cell: ProgramCell) -> Reading {
    match cell {
        ProgramCell::AdaptiveLiveBayesianPosterior
        | ProgramCell::AlignedArrivalPosterior
        | ProgramCell::DoseGridPosteriorRow
        | ProgramCell::JointBayesianRecalculation
        | ProgramCell::PooledImputationPosterior
        | ProgramCell::PosteriorIntervalAlignedDraws
        | ProgramCell::PosteriorIntervalMeaning
        | ProgramCell::StatisticalEmpiricalSupportPosterior
        | ProgramCell::FlagshipPriorUpdate
        | ProgramCell::FlagshipPeriodUpdate
        | ProgramCell::FlagshipUtilityUpdate
        | ProgramCell::EvidenceLedgerHierarchicalBorrowing
        | ProgramCell::OutcomePriorAlphaSelection => Reading::Posterior,
        ProgramCell::PredictiveAssessmentSealedReport => Reading::Predictive,
        ProgramCell::DiscoveredTemporalClassEnvelope
        | ProgramCell::DiscoveredTransportEnvelope
        | ProgramCell::ScenarioEnvelopeEstimate
        | ProgramCell::EvidenceLedgerDependenceRange
        | ProgramCell::MissingOutcomeDepartureSensitivity => Reading::Envelope,
        ProgramCell::AdaptiveWeightingSimulation => Reading::MonteCarlo,
        ProgramCell::JointStaticRegimeBootstrapEvidence
        | ProgramCell::LearnedContinuousTrialBootstrap
        | ProgramCell::LearnedTrialAipwBootstrap
        | ProgramCell::TrajectorySurvivalBootstrap
        | ProgramCell::DiscoveredTrialConfidenceSet
        | ProgramCell::StructureStabilityFrequencies
        | ProgramCell::SamplingDistributionBridge => Reading::Sampling,
        _ => Reading::Exact,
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

/// The context an entry that takes none runs under: the workflow context of the calling
/// thread (its budget and cancellation, as the numerical kernels read them through
/// `numerical_admission`), or the production default when the thread carries none.
pub(crate) fn ambient_context() -> ExecutionContext {
    antecedent_core::numerical_admission::context()
        .unwrap_or_else(|| ExecutionContext::production_default(0))
}

/// [`enter_family`] under the workflow context of the calling thread, or one seeded from
/// `question` when it carries none, for an entry that takes no [`ExecutionContext`]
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
    // Outside a workflow the entry runs under a context seeded from the question's identity, so a
    // draw that reached the context's stream would be tied to the request and never to a shared
    // constant seed. Every entry here draws from the seed its request declares; the context only
    // scopes the support gate, the budgets and the cancellation.
    let ctx = antecedent_core::numerical_admission::context().unwrap_or_else(|| {
        let mut seed = [0u8; 8];
        seed.copy_from_slice(&question[..8]);
        ExecutionContext::production_default(u64::from_le_bytes(seed))
    });
    enter_family(&ctx, cell, evaluator, question)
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
    fn the_ambient_entry_never_falls_back_to_the_shared_zero_seed() {
        let cell = ProgramCell::GcmMechanismSelection;
        let (first, publication) = enter_family_ambient(cell, "ambient entry", question("one"))
            .expect("a development build passes the family gate");
        publication.returned();
        let (second, publication) = enter_family_ambient(cell, "ambient entry", question("two"))
            .expect("a development build passes the family gate");
        publication.returned();
        assert_ne!(first.rng.master_seed(), 0);
        assert_ne!(first.rng.master_seed(), second.rng.master_seed());
        // A workflow context's own seed is kept.
        let workflow = ExecutionContext::for_tests(41);
        let scoped = antecedent_core::numerical_admission::with_context(&workflow, || {
            let (scoped, publication) =
                enter_family_ambient(cell, "ambient entry", question("one")).unwrap();
            publication.returned();
            scoped.rng.master_seed()
        });
        assert_eq!(scoped, 41);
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

    #[test]
    fn every_non_exact_reading_lowers_to_the_claim_it_declares() {
        let cells = [
            ProgramCell::AdaptiveLiveBayesianPosterior,
            ProgramCell::PosteriorIntervalMeaning,
            ProgramCell::FlagshipPriorUpdate,
            ProgramCell::PredictiveAssessmentSealedReport,
            ProgramCell::ScenarioEnvelopeEstimate,
            ProgramCell::AdaptiveWeightingSimulation,
            ProgramCell::LearnedTrialAipwBootstrap,
            ProgramCell::GcmMechanismSelection,
        ];
        for cell in cells {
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
            assert!(
                ProgramCell::FAMILIES.iter().any(|(listed, _)| *listed == cell),
                "{cell:?} is a program family"
            );
            let (uncertainty, kind) = (lowered.claim().uncertainty, lowered.claim().kind);
            assert_eq!(uncertainty, reading.uncertainty(), "{cell:?}");
            let mixture = reading == Reading::Posterior;
            assert_eq!(kind == Some(ClaimKind::Mixture), mixture, "{cell:?}");
        }
    }

    #[test]
    fn a_family_reads_its_inputs_as_its_evaluator_does() {
        assert_eq!(family_reading(ProgramCell::PosteriorIntervalMeaning), Reading::Posterior);
        assert_eq!(
            family_reading(ProgramCell::PredictiveAssessmentSealedReport),
            Reading::Predictive
        );
        assert_eq!(family_reading(ProgramCell::GcmMechanismSelection), Reading::Exact);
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
