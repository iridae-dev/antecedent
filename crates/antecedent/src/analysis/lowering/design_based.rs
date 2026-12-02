//! Lowering of the design-based and specialist cells: transport, interference, randomized
//! effects, policy value, dose response, difference-in-differences, synthetic control,
//! local-polynomial ratio, survival, longitudinal regimes, sequential contrasts and
//! history matching.
//!
//! A design identifies its target, not a graph. Layer two therefore retains the design's
//! own identification product: the assumption set of the assignment mechanism (known
//! randomization, parallel trends, overlap, carryover, the interference exposure model,
//! regime support), built once by the operation that executes the design and bound to the
//! scientific target when the target is world-indexed. The prepare-time caches compile
//! retains beside it are exactly the ones preparation would install, so preparation does
//! not identify again.
//!
//! Layer one is a world-indexed target where the design intervenes on a schema variable
//! (the sequential regimes, the local ratio at its cutoff, the dose grid, the transported
//! contrast) and a typed functional otherwise. Layer three carries the realization the
//! study declares and, for a frequentist study, whether its sampling law is design-based
//! (over the assignment of fixed units) or superpopulation (over sampled units); the model
//! slots, folds and randomization test the design fits. Layer five quotes the one design
//! matrix a cell fits (an ANCOVA randomized effect) and states for every other cell what
//! it fits instead.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Compile `study`: a study whose route cell is design-based is lowered by [`lower`]. A fuzz
/// target reaches this lowering through [`crate::analysis::fuzzing`] with studies built from
/// its bytes.
///
/// # Errors
///
/// The compile refusal of `study`.
#[cfg(feature = "fuzzing")]
pub fn fuzz_design_based_lowering(
    study: &crate::Study,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<(), CausalError> {
    study.compile(ctx).map(|_| ())
}

#[cfg(test)]
#[path = "design_based_tests.rs"]
mod tests;

use std::collections::BTreeSet;
use std::sync::Arc;

use antecedent_contract::ClaimKind;
use antecedent_core::{
    AssumptionRecord, AssumptionScope, AssumptionSource, AssumptionStatus, Conditioning,
    ContinuousDoseResponseQuery, GraphFamily, HistoryMatchQuery, IdentificationStatus,
    InferenceSelection, InterferenceQuery, Intervention, InterventionContrast, InterventionWorld,
    IvBoundsQuery, LocalPolynomialRatioQuery, LongitudinalRegimeQuery, ModelAssumptions,
    ObservationUnit, OrderedFloatBits, OutcomeQuantity, PanelDidQuery, PolicyValueQuery,
    QuantityUnits, RandomizedEffectQuery, ScientificTarget, ScientificWorldId, ScoreFrequentist,
    ScoreModel, SequentialContrastQuery, SurvivalQuery, SyntheticControlQuery, TargetForm,
    TargetPopulation, TemporalDesignQuery, TimeFrame, TransportQuery, Value, VariableId,
    WorldAction, WorldBinding, WorldCollection,
};
use antecedent_data::TableView;
use antecedent_data::TabularData;
use antecedent_identify::compiled_product::IdentificationObligation;
use antecedent_identify::{
    CompiledIdentificationProduct, CompiledProductParts, IdentificationClaimClass,
    IdentificationOutcome, IdentificationResult,
};

use super::{LoweringContext, RD_IDENTIFIES_PER_EXECUTION};
use crate::accepted::GraphClass;
use crate::analysis::IdentificationCache;
use crate::analysis::execute::{
    CheckedContinuousDoseOperation, CheckedHistoryMatchOperation, CheckedInterferenceOperation,
    CheckedIvBoundsOperation, CheckedLongitudinalRegimeOperation, CheckedPolicyValueOperation,
    CheckedSequentialContrastOperation, CheckedTemporalDesignOperation, RouteInput,
    local_polynomial_ratio_identification, panel_did_identification, randomized_identification,
    survival_identification, synthetic_control_identification,
};
use crate::error::CausalError;
use crate::planner::lowered::{
    ClaimDemand, DesignShape, FunctionalKind, IdentificationLayer, LoweredParts, LoweredProgram,
    LoweringDepth, PhysicalLayer, ProblemTarget, RetainedIdentification, ScientificProblem,
    UncertaintyReading, WidthSource,
};
use crate::planner::plan_view::RouteFamily;
use crate::planner::statistical::{
    DeclaredProgram, FoldPlan, ModelRole, ModelSlot, Realization, ResampleUnit, ResamplingMethod,
    ResamplingPlan, StatisticalProgram,
};
use crate::{EstimatorId, IdentifierId, InferenceMode, Study};

/// Replicates of a randomization test that enumerates every admissible reassignment
/// rather than sampling a fixed number of them.
const EXHAUSTIVE_REASSIGNMENT: u32 = 0;
/// World ids of a two-world contrast.
const CONTROL_WORLD: u32 = 0;
const ACTIVE_WORLD: u32 = 1;
/// Declaration name used when the route record names no estimator.
const UNNAMED_ESTIMATOR: &str = "unnamed";
/// Why an ANCOVA design with a categorical covariate is not quoted.
const UNCODED_ANCOVA_COVARIATE: &str = "an ANCOVA covariate is categorical without a declared \
                                        contrast coding; the fit sizes the design at execution";
/// Why a design cell without a quotable design is not quoted.
const UNQUOTED_DESIGN: &str = "the design is sized at execution";

/// Which population a frequentist sampling law speaks for.
#[derive(Clone, Copy)]
enum SamplingBasis {
    /// Randomization law over the assignment of the fixed units in the study.
    DesignBased,
    /// Sampling law over units drawn from a population.
    Superpopulation,
}

impl SamplingBasis {
    const fn as_str(self) -> &'static str {
        match self {
            Self::DesignBased => "design_based",
            Self::Superpopulation => "superpopulation",
        }
    }
}

/// What one design cell contributes beyond the declared program.
struct DesignCell {
    target: ProblemTarget,
    identification: IdentificationResult,
    models: Vec<ModelSlot>,
    folds: Option<FoldPlan>,
    /// A randomization test, or the design's own whole-procedure resample (a rollout's
    /// whole-unit bootstrap, a synthetic panel's placebo or conformal permutations, a
    /// calendar-time block bootstrap), that the design runs in place of the declared resampling.
    randomization_test: Option<ResamplingPlan>,
    basis: SamplingBasis,
    width: WidthSource,
    claim: ClaimKind,
}

impl DesignCell {
    /// A cell with no fold plan or own resampling and the superpopulation sampling law;
    /// the `with_*` methods set what a design declares beyond that.
    const fn new(
        target: ProblemTarget,
        identification: IdentificationResult,
        models: Vec<ModelSlot>,
        width: WidthSource,
        claim: ClaimKind,
    ) -> Self {
        Self {
            target,
            identification,
            models,
            folds: None,
            randomization_test: None,
            basis: SamplingBasis::Superpopulation,
            width,
            claim,
        }
    }

    const fn with_basis(mut self, basis: SamplingBasis) -> Self {
        self.basis = basis;
        self
    }

    const fn with_folds(mut self, folds: Option<FoldPlan>) -> Self {
        self.folds = folds;
        self
    }

    const fn with_randomization_test(mut self, test: Option<ResamplingPlan>) -> Self {
        self.randomization_test = test;
        self
    }
}

/// Lower one cell of this family.
pub(super) fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    let Some(input) = cx.input.filter(|_| cx.cell.family() == RouteFamily::DesignBased) else {
        return Err(not_lowered(cx));
    };
    let study = cx.study;
    let plan = cx.plan;
    let record = &plan.logical.record;
    let identifier =
        record.identifier.as_deref().and_then(|name| name.parse::<IdentifierId>().ok());
    let estimator = record.estimator.as_deref().and_then(|name| name.parse::<EstimatorId>().ok());
    // A plan offered the program of an earlier compile of the same identification inputs
    // (a one-shot run stamping its executed contract) reads that program's products and
    // does not identify again.
    let offered = plan
        .lowered()
        .and_then(LoweredProgram::retained_identification)
        .filter(|retained| retained.key.is_some() && retained.key == super::retention_key(study));
    let caches = match offered {
        Some(retained) => retained.caches.to_vec(),
        None => study.identify_caches(plan, cx.ctx)?,
    };
    let cell = design_cell(cx, input, &caches)?;
    let identification =
        if matches!(estimator, Some(EstimatorId::RdSharp | EstimatorId::BayesianRdLocalLinear)) {
            IdentificationLayer::PerExecution { reason: RD_IDENTIFIES_PER_EXECUTION }
        } else {
            IdentificationLayer::Retained(Arc::new(RetainedIdentification::new(
                Some(retain_product(&cell.identification, &cell.target)?),
                caches,
                super::retention_key(study),
            )?))
        };
    let design = design_shape(cx, input, cell.width);
    let statistical = statistical_program(study, identifier, estimator, design, &cell)?;
    let scientific = ScientificProblem {
        runtime_query: super::has_runtime_callback(&study.query).then(|| study.query.clone()),
        identity_scope: if super::has_runtime_callback(&study.query) {
            crate::planner::lowered::ProgramIdentityScope::RuntimeCallbackDeclarationOnly
        } else {
            crate::planner::lowered::ProgramIdentityScope::Semantic
        },
        target: cell.target,
        plan_id: Arc::clone(&record.plan_id),
        data: record.data_classification,
        graph_class: study.graph.class().as_str(),
        query_variables: Arc::clone(&record.query_variables),
        source_digest: None,
        support_coordinate: crate::analysis::contract::matrix_coordinate(study).map(Arc::from),
        supported: matches!(study.support_status(), Some(crate::support::CellStatus::Supported)),
        support_status: study.support_status,
    };
    // An identified set is read as an envelope under frequentist inference: the sampling
    // interval is about the set, not a replacement for it.
    let envelope = cell.claim == ClaimKind::Bounds && !study.settings.inference.is_bayesian();
    let claim = ClaimDemand {
        uncertainty: if envelope {
            UncertaintyReading::Envelope
        } else {
            uncertainty(&study.settings.inference)
        },
        kind: Some(cell.claim),
    };
    let evidence = super::decision::evidence_program(cx, None, &statistical)?;
    Ok(LoweredParts {
        cell: cx.cell,
        depth: LoweringDepth::Complete,
        scientific,
        identification,
        statistical,
        evidence,
        physical: PhysicalLayer { operators: Arc::from(Vec::new()), design },
        claim,
    }
    .finish())
}

/// Layer five. An ANCOVA randomized effect quotes its design `[1 | assignment |
/// covariates]` from the data; the assignment is the query's vector, not a source
/// column, so the design is never gathered directly. Every other cell states what it
/// fits instead and carries no rows or columns.
fn design_shape(
    cx: &LoweringContext<'_>,
    input: RouteInput<'_>,
    width: WidthSource,
) -> DesignShape {
    match (input, width) {
        (RouteInput::RandomizedEffect { query, .. }, WidthSource::Quoted) => {
            super::quote_adjustment_width(cx, &query.ancova_covariates, &[]).map_or_else(
                |_| DesignShape::not_design_based(UNCODED_ANCOVA_COVARIATE),
                DesignShape::materialized,
            )
        }
        // Only the ANCOVA design is quoted; a cell that names `Quoted` without one is
        // stated as unquoted rather than carrying the planner's sizing as a quote.
        (_, WidthSource::Quoted) => DesignShape::not_design_based(UNQUOTED_DESIGN),
        (_, WidthSource::NotDesignBased(reason)) => DesignShape::not_design_based(reason),
    }
}

fn not_lowered(cx: &LoweringContext<'_>) -> CausalError {
    crate::compile_reason!(
        "route_not_lowered",
        "the design-based lowering does not lower {} without its parsed design route",
        cx.cell.as_str()
    )
}

/// What every design lowering reads beside its own query.
struct DesignEnv<'a> {
    study: &'a Study,
    data: &'a TabularData,
    inference: InferenceSelection,
    caches: &'a [IdentificationCache],
}

impl<'a> DesignEnv<'a> {
    fn new(study: &'a Study, data: &'a TabularData, caches: &'a [IdentificationCache]) -> Self {
        Self { study, data, inference: inference_selection(&study.settings.inference), caches }
    }
}

/// One design route's contribution to the lowered program: its target, the identification
/// its operation records and the statistical facts the cell declares.
trait DesignLowering {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError>;
}

/// The target, design identification and statistical facts of one parsed design route.
fn design_cell(
    cx: &LoweringContext<'_>,
    input: RouteInput<'_>,
    caches: &[IdentificationCache],
) -> Result<DesignCell, CausalError> {
    let study = cx.study;
    match input {
        RouteInput::TransportMixed { data, query, class } => {
            TransportRoute { query, class }.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::InterferenceDag { data, query, .. } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::RandomizedEffect { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::PolicyValue { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::PanelDid { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::SyntheticControl { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::ContinuousDoseResponse { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::LocalPolynomialRatio { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::Survival { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::LongitudinalRegime { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::SequentialContrast { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::HistoryMatch { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::TemporalDesign { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        RouteInput::IvBounds { data, query } => {
            query.design_cell(&DesignEnv::new(study, data, caches))
        }
        _ => Err(not_lowered(cx)),
    }
}

/// A trial-to-target transport with the graph class its selection diagram is stated under.
struct TransportRoute<'a> {
    query: &'a TransportQuery,
    class: GraphClass,
}

impl DesignLowering for TransportRoute<'_> {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self.query;
        let single = env.caches.iter().find_map(|cache| match cache {
            IdentificationCache::Transport(identified) => Some(Arc::clone(identified)),
            _ => None,
        });
        let identification = match single {
            Some(identified) => Study::transport_design_identification(query, &identified)?.0,
            // A Cpdag or Pag names no single selection diagram: the identification is the
            // class envelope of the sID outcomes of its members.
            None => env
                .caches
                .iter()
                .find_map(|cache| match cache {
                    IdentificationCache::Cpdag(class) if class.transport.is_some() => {
                        Some(class.identification.clone())
                    }
                    IdentificationCache::Pag(class) if class.transport.is_some() => {
                        Some(class.identification.clone())
                    }
                    _ => None,
                })
                .ok_or_else(|| CausalError::Compile {
                    message: "transport compile retained no transport identification".into(),
                })?,
        };
        let (treatment, outcome) =
            query.response.functional.primary_pair().ok_or_else(|| CausalError::Compile {
                message: "transport response names no treatment/outcome pair".into(),
            })?;
        let mut assumptions = identification.required_assumptions.clone();
        assumptions.push(declared(
            "transport.populations",
            format!(
                "the response is transported from population {} to population {}",
                query.source_population, query.target_population
            ),
        ));
        let family = graph_family_of(self.class);
        let binding = binding(env.data, query.response.target_population.clone(), "row", outcome)?;
        let target = binary_contrast(
            &binding,
            vec![set(treatment, 1.0)],
            vec![set(treatment, 0.0)],
            ModelAssumptions::new(family, assumptions),
            env.inference,
        )?;
        let mut models =
            vec![slot(ModelRole::Outcome, "trial_to_target_ipw", &[treatment], Some(outcome))];
        if let Some(trial) = env.study.transport_trial.as_ref() {
            models.push(slot(
                ModelRole::Nuisance,
                "supplied_selection_probability",
                &[trial.trial],
                Some(trial.selection_probability),
            ));
            models.push(slot(
                ModelRole::Propensity,
                "supplied_treatment_probability",
                &[treatment],
                Some(trial.treatment_probability),
            ));
        }
        if let Some(regressions) = env.study.declared.transport_outcome_regressions.as_ref() {
            models.push(slot(
                ModelRole::Nuisance,
                "supplied_outcome_regression_control",
                &[treatment],
                Some(regressions.control),
            ));
            models.push(slot(
                ModelRole::Nuisance,
                "supplied_outcome_regression_treated",
                &[treatment],
                Some(regressions.treated),
            ));
        }
        Ok(DesignCell::new(
            ProblemTarget::Target(target),
            identification,
            models,
            WidthSource::NotDesignBased(
                "trial-to-target weighting of outcome means fits no design matrix",
            ),
            ClaimKind::Point,
        ))
    }
}

impl DesignLowering for InterferenceQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let partial = matches!(
            query.assignment,
            antecedent_core::AssignmentDesign::ClusterRandomization { .. }
                | antecedent_core::AssignmentDesign::TwoStageSaturation { .. }
                | antecedent_core::AssignmentDesign::ObservedExposure { .. }
        );
        // Dispatch runs the checked operation for these assignments and the
        // one-shot exposure route for the others; record the identification it runs.
        let (identification, _) = if partial {
            CheckedInterferenceOperation::design_identification(
                query,
                &env.study.settings.inference,
            )
        } else {
            Study::interference_route_identification(
                query,
                env.study.settings.inference.is_bayesian(),
            )
        };
        let antecedent_core::InterferenceFunctional::ExposureContrast { outcome, .. } =
            query.functional;
        let observed =
            matches!(query.assignment, antecedent_core::AssignmentDesign::ObservedExposure { .. });
        let mut models = vec![slot(ModelRole::Outcome, "exposure_contrast", &[], Some(outcome))];
        if observed {
            models.push(slot(ModelRole::Propensity, "supplied_exposure_probability", &[], None));
        }
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::ExposureContrast, outcome),
            identification,
            models,
            WidthSource::NotDesignBased(
                "exposure-weighted outcome means over a fixed network fit no design matrix",
            ),
            ClaimKind::Point,
        )
        .with_basis(if observed {
            SamplingBasis::Superpopulation
        } else {
            SamplingBasis::DesignBased
        }))
    }
}

impl DesignLowering for RandomizedEffectQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let adjustment = env.study.declared.randomized_adjustment.as_ref();
        let (identification, _) = randomized_identification(query, adjustment);
        let (_, _, method, assignment_unit, _) =
            crate::analysis::randomized_adjustment::graphless_coordinate(query, adjustment);
        // A declared independent-factor 2x2 reading of a four-cell multi-arm design fits its
        // own method; every other study keeps the query's.
        let method = if env.study.declared.estimator
            == Some(crate::EstimatorId::RandomizedFactorialBernoulliHt)
        {
            antecedent_io::graphless_support::FACTORIAL_BERNOULLI_KEY.method
        } else {
            method
        };
        let mut covariates: Vec<VariableId> = query.ancova_covariates.to_vec();
        covariates.extend(query.fixed_cuped.map(|(covariate, _)| covariate));
        // A declared same-sample CUPED adjustment names its covariate in the outcome slot, as
        // a fixed coefficient's covariate is named, so the adjustment enters the program.
        covariates.extend(
            adjustment.map(crate::analysis::randomized_adjustment::RandomizedAdjustment::covariate),
        );
        let ancova = !query.ancova_covariates.is_empty();
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::AssignmentContrast, query.outcome),
            identification,
            vec![slot(ModelRole::Outcome, method, &covariates, Some(query.outcome))],
            // An ANCOVA fit is the design [1 | assignment | covariates], quoted from the
            // data in `design_shape`; the attached program re-plans the record from it.
            if ancova {
                WidthSource::Quoted
            } else {
                WidthSource::NotDesignBased("a difference of arm means fits no design matrix")
            },
            ClaimKind::Point,
        )
        .with_randomization_test(query.exact_randomization_test.then_some(ResamplingPlan {
            method: ResamplingMethod::Permutation,
            replicates: EXHAUSTIVE_REASSIGNMENT,
            unit: assignment_resample_unit(assignment_unit),
        }))
        .with_basis(if ancova {
            SamplingBasis::Superpopulation
        } else {
            SamplingBasis::DesignBased
        }))
    }
}

impl DesignLowering for PolicyValueQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = CheckedPolicyValueOperation::design_identification(query)?;
        let ipw = query.mu0.is_empty();
        let (_, method, _) = antecedent_core::policy_graphless_coordinate(
            query.multi_action.is_some(),
            ipw,
            query.uplift_bin_count > 0,
            query.multi_action.as_ref().is_some_and(|policy| !policy.cate_groups.is_empty()),
            query.regret.is_some(),
            !ipw && query.crossfit_fold_ownership_valid && !query.disjoint_training_subjects,
        );
        let mut models = vec![
            slot(ModelRole::Outcome, method, &[], Some(query.outcome)),
            slot(ModelRole::Propensity, "known_randomized_propensity", &[], None),
        ];
        if !ipw {
            models.push(slot(
                ModelRole::Nuisance,
                "frozen_conditional_outcome_predictions",
                &[],
                Some(query.outcome),
            ));
        }
        if let Some(constraints) = env.study.declared.binary_policy_constraints.as_ref() {
            // Declared policy limits are checked by the point-only kernel. The program names
            // them by the digest of every limit, so its identity changes only when they are
            // declared and differs whenever a limit differs.
            models.push(slot(ModelRole::Nuisance, &constraints.program_family(), &[], None));
        }
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::PolicyValue, query.outcome),
            identification,
            models,
            WidthSource::NotDesignBased("a weighted policy value score fits no design matrix"),
            ClaimKind::PolicyValue,
        ))
    }
}

/// The outcome model a panel design without a declared rollout fits: the frequentist method
/// of the design's route, and `unsupported` for a design without one.
fn panel_fit(design: antecedent_core::DidSamplingDesign) -> &'static str {
    use antecedent_core::DidSamplingDesign;
    match design {
        DidSamplingDesign::BalancedPanel => "cluster_change_scores_cr1",
        DidSamplingDesign::RepeatedCrossSection => "four_cell_cluster_scores_cr1",
        DidSamplingDesign::StaggeredEventStudy => "never_treated_event_study_cluster_cr1",
        DidSamplingDesign::StaggeredGroupTime
        | DidSamplingDesign::AugmentedPanel
        | DidSamplingDesign::StaggeredHeterogeneityRobust
        | DidSamplingDesign::CovariateAdjustedTwoPeriod => "unsupported",
    }
}

impl DesignLowering for PanelDidQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = panel_did_identification(query);
        let mut models = match &query.robust {
            Some(robust) => rollout_did_models(robust, query.outcome),
            None => {
                vec![slot(ModelRole::Outcome, panel_fit(query.design), &[], Some(query.outcome))]
            }
        };
        if let Some(augmented) = &query.augmented {
            models.push(slot(
                ModelRole::Propensity,
                "supplied_treatment_propensity",
                &[augmented.outcome_pre],
                Some(augmented.propensity),
            ));
            models.push(slot(
                ModelRole::Nuisance,
                "supplied_untreated_change_prediction",
                &[augmented.outcome_pre],
                Some(augmented.untreated_change_prediction),
            ));
        }
        let unit = if env.study.declared.sampling_design
            == Some(antecedent_core::DeclaredSamplingDesign::IndependentSubjectTrajectories)
        {
            ResampleUnit::Subject
        } else {
            ResampleUnit::Cluster
        };
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::EffectOnTreated, query.outcome),
            identification,
            models,
            WidthSource::NotDesignBased(
                "a difference of cluster outcome changes fits no design matrix",
            ),
            ClaimKind::Point,
        )
        .with_randomization_test(query.resampling.map(|resampling| ResamplingPlan {
            method: ResamplingMethod::Bootstrap,
            replicates: resampling.replicates,
            unit,
        })))
    }
}

impl DesignLowering for SyntheticControlQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = synthetic_control_identification(query);
        let family = match (query.method, query.augmentation_ridge.is_some()) {
            (antecedent_core::SyntheticPanelMethod::Control, false) => "simplex_donor_weights",
            (antecedent_core::SyntheticPanelMethod::Control, true) => {
                "simplex_donor_weights_ridge_augmented"
            }
            (antecedent_core::SyntheticPanelMethod::DifferenceInDifferences, false) => {
                "synthetic_did_unit_and_period_weights"
            }
            (antecedent_core::SyntheticPanelMethod::DifferenceInDifferences, true) => {
                "synthetic_did_unit_and_period_weights_ridge_augmented"
            }
        };
        let rollout_plan = query.rollout.as_ref().map(|rollout| match rollout.interval {
            antecedent_core::SyntheticInterval::Conformal => ResamplingPlan {
                method: ResamplingMethod::Permutation,
                replicates: EXHAUSTIVE_REASSIGNMENT,
                unit: ResampleUnit::CalendarBlock,
            },
            antecedent_core::SyntheticInterval::PlaceboVariance => ResamplingPlan {
                method: ResamplingMethod::Permutation,
                replicates: rollout.replicates,
                unit: ResampleUnit::Subject,
            },
        });
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::EffectOnTreated, query.outcome),
            identification,
            vec![slot(ModelRole::Outcome, family, &[], Some(query.outcome))],
            WidthSource::NotDesignBased(
                "simplex donor weights are fit on the pre-period panel, not a design matrix",
            ),
            ClaimKind::Point,
        )
        .with_randomization_test(rollout_plan.or_else(|| {
            query.uniform_unit_randomization.then_some(ResamplingPlan {
                method: ResamplingMethod::Permutation,
                replicates: EXHAUSTIVE_REASSIGNMENT,
                unit: ResampleUnit::Subject,
            })
        }))
        .with_basis(if query.uniform_unit_randomization {
            SamplingBasis::DesignBased
        } else {
            SamplingBasis::Superpopulation
        }))
    }
}

impl DesignLowering for ContinuousDoseResponseQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = CheckedContinuousDoseOperation::design_identification(query);
        let target = if query.target_doses.is_empty() {
            functional(env.study, FunctionalKind::PolicyValue, query.outcome)
        } else {
            let binding = binding(env.data, TargetPopulation::AllObserved, "row", query.outcome)?;
            let worlds = query
                .target_doses
                .iter()
                .enumerate()
                .map(|(index, dose)| {
                    world(
                        u32::try_from(index).map_err(|_| CausalError::Compile {
                            message: "the dose grid has more points than a world id holds".into(),
                        })?,
                        vec![set(query.dose, *dose)],
                        false,
                        &binding,
                    )
                })
                .collect::<Result<Vec<_>, CausalError>>()?;
            ProblemTarget::Target(ScientificTarget::new(
                TargetForm::Worlds(
                    WorldCollection::new(worlds).map_err(|error| target_error(&error))?,
                ),
                ModelAssumptions::new(
                    GraphFamily::Graphless,
                    identification.required_assumptions.clone(),
                ),
                env.inference,
            ))
        };
        let claim = if query.target_doses.is_empty() {
            ClaimKind::PolicyValue
        } else {
            ClaimKind::Response
        };
        Ok(DesignCell::new(
            target,
            identification,
            vec![
                slot(
                    ModelRole::Propensity,
                    "supplied_conditional_dose_density",
                    &[query.dose],
                    Some(query.dose_density),
                ),
                slot(ModelRole::Outcome, "epanechnikov_kernel", &[query.dose], Some(query.outcome)),
            ],
            WidthSource::NotDesignBased(
                "a local kernel average per baseline group fits no design matrix",
            ),
            claim,
        ))
    }
}

impl DesignLowering for LocalPolynomialRatioQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = local_polynomial_ratio_identification(query);
        let population = TargetPopulation::LocalAtCutoff {
            running: query.running,
            cutoff: OrderedFloatBits::from_f64(query.cutoff),
        };
        let binding = binding(env.data, population, "row", query.outcome)?;
        let target = binary_contrast(
            &binding,
            vec![set(query.treatment, 1.0)],
            vec![set(query.treatment, 0.0)],
            ModelAssumptions::new(
                GraphFamily::Graphless,
                identification.required_assumptions.clone(),
            ),
            env.inference,
        )?;
        let family = if query.kink { "local_linear_slope_change" } else { "local_linear_jump" };
        let temporal_replicates =
            query.options.as_ref().and_then(|options| options.temporal_replicates);
        Ok(DesignCell::new(
            ProblemTarget::Target(target),
            identification,
            vec![
                slot(ModelRole::Outcome, family, &[query.running], Some(query.outcome)),
                slot(ModelRole::Instrument, family, &[query.running], Some(query.treatment)),
            ],
            WidthSource::NotDesignBased(
                "two one-sided local fits inside the bandwidth, not one adjustment design",
            ),
            ClaimKind::Point,
        )
        .with_randomization_test(temporal_replicates.map(|replicates| ResamplingPlan {
            method: ResamplingMethod::BlockBootstrap,
            replicates,
            unit: ResampleUnit::CalendarBlock,
        })))
    }
}

impl DesignLowering for SurvivalQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = survival_identification(query);
        let mut inputs = vec![query.treatment];
        inputs.extend(query.delayed_entry);
        let family = if let Some(fit) = &query.stratified_censoring {
            inputs.extend([fit.entry_stratum, fit.censoring_stratum]);
            "ipcw_entry_stratum_standardization"
        } else if query.known_censoring.is_some() {
            "ipcw_product_limit"
        } else {
            "product_limit"
        };
        let mut models = vec![slot(ModelRole::Outcome, family, &inputs, Some(query.duration))];
        if let Some(known) = &query.known_censoring {
            models.push(slot(
                ModelRole::Nuisance,
                "known_censoring_survival",
                &known.columns,
                None,
            ));
        }
        let resampling = query.stratified_censoring.as_ref().and_then(|fit| {
            models.push(slot(
                ModelRole::Nuisance,
                "stratified_reverse_product_limit_same_subject",
                &[query.treatment, fit.entry_stratum, fit.censoring_stratum],
                Some(query.event),
            ));
            let replicates = env.study.settings.bootstrap_replicates;
            (replicates > 0).then_some(ResamplingPlan {
                method: ResamplingMethod::Bootstrap,
                replicates,
                unit: ResampleUnit::Subject,
            })
        });
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::SurvivalContrast, query.duration),
            identification,
            models,
            WidthSource::NotDesignBased("arm product-limit estimators fit no design matrix"),
            ClaimKind::Response,
        )
        .with_randomization_test(resampling))
    }
}

impl DesignLowering for LongitudinalRegimeQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = CheckedLongitudinalRegimeOperation::design_identification(query);
        let mut models = vec![slot(
            ModelRole::Propensity,
            "supplied_sequential_treatment_probabilities",
            &[],
            None,
        )];
        let outcome_family = match query.method {
            antecedent_core::LongitudinalRegimeMethod::Ipw
            | antecedent_core::LongitudinalRegimeMethod::ScheduleFamily(_)
            | antecedent_core::LongitudinalRegimeMethod::FittedGFormula(_) => None,
            antecedent_core::LongitudinalRegimeMethod::GFormula => Some("supplied_period_rewards"),
            antecedent_core::LongitudinalRegimeMethod::SequentialDoublyRobust => {
                Some("supplied_sequential_q_scores")
            }
            antecedent_core::LongitudinalRegimeMethod::MarginalStructuralModel => {
                Some("stabilized_iptw_additive_msm")
            }
        };
        models.extend(
            outcome_family.map(|family| slot(ModelRole::Outcome, family, &[], Some(query.outcome))),
        );
        let resampling =
            if let antecedent_core::LongitudinalRegimeMethod::FittedGFormula(fit) = query.method {
                models.push(slot(
                    ModelRole::Outcome,
                    "baseline_stratified_regime_cell_mean",
                    &[fit.baseline],
                    Some(query.outcome),
                ));
                Some(ResamplingPlan {
                    method: ResamplingMethod::Bootstrap,
                    replicates: fit.bootstrap_replicates,
                    unit: ResampleUnit::Subject,
                })
            } else if let antecedent_core::LongitudinalRegimeMethod::ScheduleFamily(family) =
                query.method
            {
                Some(ResamplingPlan {
                    method: ResamplingMethod::Bootstrap,
                    replicates: family.draws,
                    unit: ResampleUnit::Subject,
                })
            } else {
                None
            };
        let folds = query.fold_ids.iter().collect::<BTreeSet<_>>().len();
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::RegimeValue, query.outcome),
            identification,
            models,
            WidthSource::NotDesignBased(
                "sequentially weighted subject values fit no design matrix",
            ),
            ClaimKind::Point,
        )
        .with_randomization_test(resampling)
        .with_folds((folds > 0).then_some(FoldPlan {
            folds,
            unit: ResampleUnit::Subject,
            embargo: None,
        })))
    }
}

impl DesignLowering for SequentialContrastQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = CheckedSequentialContrastOperation::design_identification(query);
        let binding = binding(env.data, TargetPopulation::AllObserved, "subject", query.outcome)?;
        let regime = |actions: [u8; 2]| {
            vec![
                set(query.first_treatment, f64::from(actions[0])),
                set(query.second_treatment, f64::from(actions[1])),
            ]
        };
        let target = binary_contrast(
            &binding,
            regime(query.active),
            regime(query.control),
            ModelAssumptions::new(
                GraphFamily::Graphless,
                identification.required_assumptions.clone(),
            ),
            env.inference,
        )?;
        let mut second_history: Vec<VariableId> = query.baseline.to_vec();
        second_history.push(query.first_treatment);
        second_history.extend(query.intermediate.iter().copied());
        let mut outcome_history = second_history.clone();
        outcome_history.push(query.second_treatment);
        Ok(DesignCell::new(
            ProblemTarget::Target(target),
            identification,
            vec![
                slot(
                    ModelRole::Propensity,
                    "crossfit_first_decision_propensity",
                    &query.baseline,
                    Some(query.first_treatment),
                ),
                slot(
                    ModelRole::Propensity,
                    "crossfit_second_decision_propensity",
                    &second_history,
                    Some(query.second_treatment),
                ),
                slot(
                    ModelRole::Outcome,
                    "crossfit_sequential_outcome_regression",
                    &outcome_history,
                    Some(query.outcome),
                ),
            ],
            WidthSource::NotDesignBased(
                "augmented sequential scores average per-subject nuisance fits",
            ),
            ClaimKind::Point,
        )
        .with_folds(Some(FoldPlan {
            folds: query.fold_count as usize,
            unit: ResampleUnit::Subject,
            embargo: None,
        })))
    }
}

impl DesignLowering for HistoryMatchQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = CheckedHistoryMatchOperation::design_identification(query);
        let mut match_inputs = vec![query.treated];
        match_inputs.extend(query.period);
        // A Bayesian request is the outcome-model estimator: one Gaussian regression of the
        // outcome on period effects, the history-mean score and the treated-centred
        // interaction. The matching estimator has no posterior.
        let bayesian = env.study.settings.inference.is_bayesian();
        let mut model_inputs = match_inputs.clone();
        model_inputs.extend(query.history.iter().copied());
        let models = if bayesian {
            vec![slot(
                ModelRole::Outcome,
                "gaussian_period_history_outcome_model",
                &model_inputs,
                Some(query.outcome),
            )]
        } else {
            vec![
                slot(ModelRole::Nuisance, "history_mean_score", &query.history, None),
                slot(
                    ModelRole::Outcome,
                    "within_period_nearest_neighbor",
                    &match_inputs,
                    Some(query.outcome),
                ),
            ]
        };
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::HistoryMatch, query.outcome),
            identification,
            models,
            WidthSource::NotDesignBased(if bayesian {
                "the Gaussian outcome model's posterior is the model-based effect on the treated, not a design-based width"
            } else {
                "nearest-neighbor matching on a history score fits no design matrix"
            }),
            ClaimKind::Point,
        ))
    }
}

impl DesignLowering for IvBoundsQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = CheckedIvBoundsOperation::design_identification(query);
        let mut inputs = vec![query.treatment, query.instrument];
        inputs.extend(query.weight);
        Ok(DesignCell::new(
            functional(env.study, FunctionalKind::IdentifiedSet, query.outcome),
            identification,
            vec![slot(
                ModelRole::Outcome,
                "binary_instrument_response_types",
                &inputs,
                Some(query.outcome),
            )],
            WidthSource::NotDesignBased(
                "the observed cell law of a binary instrument fits no design matrix",
            ),
            ClaimKind::Bounds,
        ))
    }
}

// The cell of a sequentially randomized unit-period design or of regime survival: the
// recorded assignment law (or the fitted treatment and censoring laws) and the outcome
// functional the excursion or the regime contrast reads.
impl DesignLowering for TemporalDesignQuery {
    fn design_cell(&self, env: &DesignEnv<'_>) -> Result<DesignCell, CausalError> {
        let query = self;
        let (identification, _) = CheckedTemporalDesignOperation::design_identification(query);
        let (kind, claim) = temporal_functional(&query.assignment);
        Ok(DesignCell::new(
            functional(env.study, kind, query.outcome),
            identification,
            temporal_models(query),
            WidthSource::NotDesignBased(
                "unit-clustered weighted ratios and pooled logistic fits are sized at execution",
            ),
            claim,
        ))
    }
}

/// The functional kind and claim a temporal design's assignment reads.
fn temporal_functional(
    assignment: &antecedent_core::TemporalAssignment,
) -> (FunctionalKind, ClaimKind) {
    use antecedent_core::{TemporalAssignment, TemporalDoseTarget};
    match assignment {
        TemporalAssignment::Interference { .. } => {
            (FunctionalKind::ExposureContrast, ClaimKind::Point)
        }
        TemporalAssignment::RegimeSurvival { .. } => {
            (FunctionalKind::SurvivalContrast, ClaimKind::Point)
        }
        TemporalAssignment::Dose {
            target:
                TemporalDoseTarget::SmoothedCurve { .. } | TemporalDoseTarget::LocalQuadratic { .. },
            ..
        } => (FunctionalKind::AssignmentContrast, ClaimKind::Response),
        _ => (FunctionalKind::AssignmentContrast, ClaimKind::Point),
    }
}

/// The model slots a temporal design fits for its assignment.
fn temporal_models(query: &antecedent_core::TemporalDesignQuery) -> Vec<ModelSlot> {
    use antecedent_core::TemporalAssignment;
    match &query.assignment {
        TemporalAssignment::RegimeSurvival { treatment, censored, confounders, .. } => {
            let mut history: Vec<VariableId> = confounders.to_vec();
            let mut models = vec![slot(
                ModelRole::Propensity,
                "pooled_logistic_treatment",
                &history,
                Some(*treatment),
            )];
            history.push(*treatment);
            models.push(slot(
                ModelRole::Nuisance,
                "pooled_logistic_censoring",
                &history,
                Some(*censored),
            ));
            models.push(slot(
                ModelRole::Outcome,
                "pooled_logistic_hazard",
                &history,
                Some(query.outcome),
            ));
            models
        }
        TemporalAssignment::ObservationalExcursion { treatment, history } => vec![
            slot(
                ModelRole::Propensity,
                "pooled_logistic_assignment_history",
                history,
                Some(*treatment),
            ),
            slot(ModelRole::Outcome, "horvitz_thompson_excursion", &[], Some(query.outcome)),
        ],
        TemporalAssignment::ObservationalRegime { treatment, confounders, method, .. } => {
            let mut history: Vec<VariableId> = confounders.to_vec();
            history.push(*treatment);
            vec![
                slot(
                    ModelRole::Propensity,
                    "per_period_logistic_treatment_history",
                    &history,
                    Some(*treatment),
                ),
                slot(ModelRole::Outcome, method.name(), &history, Some(query.outcome)),
            ]
        }
        _ => vec![
            slot(ModelRole::Propensity, "recorded_sequential_assignment_law", &[], None),
            slot(ModelRole::Outcome, "horvitz_thompson_excursion", &[], Some(query.outcome)),
        ],
    }
}

/// The model slots of a heterogeneity-robust or covariate-adjusted rollout: the estimator's
/// outcome model and, for a covariate-adjusted 2x2, its nuisance models.
fn rollout_did_models(
    robust: &antecedent_core::HeterogeneityRobustDid,
    outcome: VariableId,
) -> Vec<ModelSlot> {
    use antecedent_core::{DidNuisanceMethod, RolloutDidEstimator};
    let family = match robust.estimator {
        RolloutDidEstimator::CallawaySantAnna => "group_time_two_by_two_comparisons",
        RolloutDidEstimator::SunAbraham => "interaction_weighted_cohort_event_time_contrasts",
        RolloutDidEstimator::Imputation => "untreated_two_way_fixed_effects_imputation",
    };
    let mut models = vec![slot(ModelRole::Outcome, family, &robust.covariates, Some(outcome))];
    if !robust.covariates.is_empty() {
        if matches!(
            robust.nuisance,
            DidNuisanceMethod::OutcomeRegression | DidNuisanceMethod::DoublyRobust
        ) {
            models.push(slot(
                ModelRole::Nuisance,
                "linear_untreated_change_regression",
                &robust.covariates,
                Some(outcome),
            ));
        }
        if matches!(
            robust.nuisance,
            DidNuisanceMethod::InverseProbabilityWeighting | DidNuisanceMethod::DoublyRobust
        ) {
            models.push(slot(
                ModelRole::Propensity,
                "logistic_cohort_propensity",
                &robust.covariates,
                None,
            ));
        }
    }
    models
}

/// The declared program, with the design's models, folds, randomization test and the
/// sampling basis of a frequentist realization.
fn statistical_program(
    study: &Study,
    identifier: Option<IdentifierId>,
    estimator: Option<EstimatorId>,
    design: DesignShape,
    cell: &DesignCell,
) -> Result<StatisticalProgram, CausalError> {
    let mut statistical = StatisticalProgram::declared(DeclaredProgram {
        identifier,
        estimator,
        inference: &study.settings.inference,
        bootstrap_replicates: study.settings.bootstrap_replicates,
        sampling_design: study.declared.sampling_design,
        design,
        operators: Vec::new(),
    })?;
    if cell.claim == ClaimKind::Bounds
        && matches!(statistical.realization, Realization::Frequentist(_))
    {
        let name = estimator.map_or(UNNAMED_ESTIMATOR, |estimator| estimator.as_str());
        statistical.realization = Realization::Envelope(
            antecedent_core::PartialIdentificationEnvelope::new(format!("identified_set.{name}"))
                .map_err(|error| CausalError::Compile { message: error.to_string() })?,
        );
    } else if matches!(statistical.realization, Realization::Frequentist(_)) {
        let name = estimator.map_or(UNNAMED_ESTIMATOR, |estimator| estimator.as_str());
        let score = ScoreModel::new(format!("{name}.{}", cell.basis.as_str()))
            .map_err(|error| CausalError::Compile { message: error.to_string() })?;
        statistical.realization = Realization::Frequentist(ScoreFrequentist::new(score));
    }
    statistical.models = Arc::from(cell.models.clone());
    statistical.folds = cell.folds;
    if let Some(test) = cell.randomization_test {
        statistical.resampling = Some(test);
    }
    Ok(statistical)
}

/// Retain the design identification, bound to a world-indexed target.
fn retain_product(
    identification: &IdentificationResult,
    target: &ProblemTarget,
) -> Result<CompiledIdentificationProduct, CausalError> {
    let (outcome, class) = identification_claim(identification.status);
    let mut parts = CompiledProductParts::new(outcome, class);
    let retained = match target {
        ProblemTarget::Target(target) => {
            let (worlds, assembled) = match target.form() {
                TargetForm::Contrast(contrast) => (contrast.worlds().worlds(), true),
                TargetForm::Worlds(worlds) => (worlds.worlds(), false),
                _ => {
                    return Err(CausalError::Compile {
                        message: "a design lowers only a world collection or a contrast".into(),
                    });
                }
            };
            parts.world_obligations = worlds
                .iter()
                .map(|world| {
                    IdentificationObligation::for_world(
                        world.id(),
                        outcome,
                        class,
                        Vec::new(),
                        None,
                    )
                })
                .collect();
            if assembled {
                parts.assembled =
                    Some(IdentificationObligation::assembled(outcome, class, Vec::new(), None));
            }
            CompiledIdentificationProduct::retain_for_target(identification, parts, target)
        }
        ProblemTarget::Targets(_) | ProblemTarget::QueryFunctional { .. } => {
            CompiledIdentificationProduct::retain(identification, parts)
        }
    };
    retained.map_err(|refusal| CausalError::Compile { message: refusal.to_string() })
}

/// Identified under the design alone is an identified claim; under a parametric model or a
/// prior it is evaluated inside that model.
const fn identification_claim(
    status: IdentificationStatus,
) -> (IdentificationOutcome, IdentificationClaimClass) {
    match status {
        IdentificationStatus::NonparametricallyIdentified => {
            (IdentificationOutcome::Identified, IdentificationClaimClass::IdentifiedClaim)
        }
        IdentificationStatus::IdentifiedUnderParametricRestrictions
        | IdentificationStatus::IdentifiedUnderPriorRestrictions => {
            (IdentificationOutcome::Identified, IdentificationClaimClass::ModelConditional)
        }
        IdentificationStatus::PartiallyIdentified
        | IdentificationStatus::GraphDependent
        | IdentificationStatus::NotIdentified => {
            (IdentificationOutcome::Unidentified, IdentificationClaimClass::ModelConditional)
        }
    }
}

const fn uncertainty(inference: &InferenceMode) -> UncertaintyReading {
    match inference {
        InferenceMode::Frequentist => UncertaintyReading::Sampling,
        InferenceMode::Bayesian(_) => UncertaintyReading::Posterior,
    }
}

const fn inference_selection(inference: &InferenceMode) -> InferenceSelection {
    match inference {
        InferenceMode::Frequentist => InferenceSelection::Frequentist,
        InferenceMode::Bayesian(_) => InferenceSelection::Bayesian,
    }
}

/// The resample unit of a randomized design's assignment unit.
fn assignment_resample_unit(assignment_unit: &str) -> ResampleUnit {
    match assignment_unit {
        "cluster" => ResampleUnit::Cluster,
        "sequence" => ResampleUnit::Subject,
        _ => ResampleUnit::Row,
    }
}

/// The typed functional `kind` on `outcome`, keyed by the canonical digest of the
/// study's query so two designs of one kind lower to different programs.
fn functional(study: &Study, kind: FunctionalKind, outcome: VariableId) -> ProblemTarget {
    super::query_functional(study, kind, Some(outcome))
}

fn slot(
    role: ModelRole,
    family: &str,
    inputs: &[VariableId],
    output: Option<VariableId>,
) -> ModelSlot {
    ModelSlot { role, family: Arc::from(family), inputs: Arc::from(inputs), output }
}

fn set(variable: VariableId, value: f64) -> Intervention {
    Intervention::Set { variable, value: Value::Float64(value) }
}

/// A design premise recorded beside the design's own identification assumptions.
fn declared(id: &str, description: String) -> AssumptionRecord {
    AssumptionRecord {
        assumption: antecedent_core::Assumption::Custom {
            id: Arc::from(id),
            description: Arc::from(description),
        },
        source: AssumptionSource::UserDeclared,
        scope: AssumptionScope::Identification,
        status: AssumptionStatus::Declared,
    }
}

/// The unconditional mean of `outcome` per `unit` over `population`.
fn binding(
    data: &TabularData,
    population: TargetPopulation,
    unit: &str,
    outcome: VariableId,
) -> Result<WorldBinding, CausalError> {
    let spec = data.schema().get(outcome)?;
    let units = QuantityUnits::new(spec.unit.as_deref().unwrap_or("unspecified"))
        .map_err(|error| target_error(&error))?;
    WorldBinding::new(
        population,
        ObservationUnit::new(unit).map_err(|error| target_error(&error))?,
        OutcomeQuantity::mean(outcome, units).map_err(|error| target_error(&error))?,
        Conditioning::unconditional(),
    )
    .map_err(|error| target_error(&error))
}

fn world(
    raw: u32,
    interventions: Vec<Intervention>,
    reference: bool,
    binding: &WorldBinding,
) -> Result<InterventionWorld, CausalError> {
    InterventionWorld::new(
        ScientificWorldId::from_raw(raw),
        WorldAction::at_decision(interventions).map_err(|error| target_error(&error))?,
        reference,
        binding.clone(),
        TimeFrame::static_decision(),
    )
    .map_err(|error| target_error(&error))
}

/// `E[Y(active)] − E[Y(control)]`, with the control world as the reference.
fn binary_contrast(
    binding: &WorldBinding,
    active: Vec<Intervention>,
    control: Vec<Intervention>,
    assumptions: ModelAssumptions,
    inference: InferenceSelection,
) -> Result<ScientificTarget, CausalError> {
    let worlds = WorldCollection::new([
        world(CONTROL_WORLD, control, true, binding)?,
        world(ACTIVE_WORLD, active, false, binding)?,
    ])
    .map_err(|error| target_error(&error))?;
    let contrast = InterventionContrast::difference(
        worlds,
        ScientificWorldId::from_raw(ACTIVE_WORLD),
        ScientificWorldId::from_raw(CONTROL_WORLD),
        ScientificWorldId::from_raw(CONTROL_WORLD),
    )
    .map_err(|error| target_error(&error))?;
    Ok(ScientificTarget::new(TargetForm::Contrast(contrast), assumptions, inference))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "the error is consumed by map_err at every call site"
)]
fn target_error(error: &antecedent_core::ScientificTargetError) -> CausalError {
    CausalError::Compile { message: error.to_string() }
}

/// The design assumptions a lowered program retained, for inspection.
#[cfg(test)]
pub(super) fn retained_assumptions(
    program: &LoweredProgram,
) -> Option<antecedent_core::AssumptionSet> {
    program
        .retained_identification()
        .and_then(|retained| retained.product.as_ref())
        .map(|product| product.assumptions().clone())
}

/// The graph family a target is stated under for an accepted graph class. Exhaustive, so a new
/// class must choose its family here.
const fn graph_family_of(class: GraphClass) -> GraphFamily {
    match class {
        GraphClass::Dag => GraphFamily::Dag,
        GraphClass::Admg => GraphFamily::Admg,
        GraphClass::Cpdag => GraphFamily::Cpdag,
        GraphClass::Pag => GraphFamily::Pag,
        GraphClass::TemporalDag => GraphFamily::TemporalDag,
        GraphClass::TemporalCpdag => GraphFamily::TemporalCpdag,
        GraphClass::TemporalPag => GraphFamily::TemporalPag,
        GraphClass::TemporalAdmg => GraphFamily::TemporalAdmg,
        GraphClass::RandomizedTrial => GraphFamily::Graphless,
    }
}

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::ADAPTIVE_INFERENCE_UNSUPPORTED_GUARANTEES,
    estimand: "The treatment arm's success probability (Thompson credible interval), the \
        treatment-minus-control contrast (epsilon-greedy weighted contrast and confidence \
        sequence) or the treatment arm's mean (confidence sequence), each at 95% for a measured \
        procedure cell; every other request is refused.",
    applies: "As the adaptive_inference records.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Adjacent interval route of every adaptive_inference record. An interval is read \
        only through measured_interval, for three measured procedure cells and bound to a \
        currently attesting whole-procedure coverage record: the Beta credible interval of the \
        second arm under Thompson sampling with a uniform prior and a posterior-probability \
        stopping rule (prior-predictive calibration, planned horizon 100 to 400), the Wald \
        interval of the epsilon-greedy repeated-measures weighted contrast with one final \
        analysis (300 to 1,200 subjects), and the time-uniform confidence sequence of an arm mean \
        or the contrast, valid at every look. The fixed-sample interval is not supported by logic \
        (adaptive_design_ignored), and a fixed-level Wald interval read at a data-dependent \
        stopping look is not supported by measurement (a named boundary). For every other cell no \
        guarantee is supported: none has measured whole-procedure coverage under the represented \
        assignment, outcome structure, monitoring strategy and stopping rule, including delayed \
        outcomes, stopping boundaries and exploration failure. A fixed-sample interval at the \
        final n, a component estimator's coverage, or a time-uniform theorem for a component does \
        not substitute, and a guarantee for two components does not support their pairing. The \
        request is refused with a typed reason; point values ship with uncalibrated diagnostics.",
    reference: "assurance/verification/provenance/adaptive_inference.unsupported_guarantees.toml",
    guarantee: "measured_interval_for_three_procedure_cells_fixed_sample_and_stopped_wald_not_supported",
    graph_class: "As the adaptive_inference records.",
    question: "Can an interval, credible interval, error rate or coverage statement be reported \
        for an adaptive procedure's result?",
}

crate::support::statement! {
    operation: crate::support::units_generated::CHOICE_INFERENCE_INTERVAL_CANDIDATES,
    estimand: "First option's population choice share in the declared choice set.",
    applies: "Respondents are exchangeable draws from the declared population; repeated choices \
        remain grouped by respondent.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "The pooled and hierarchical equal-tailed intervals of the first option's choice \
        share are reported with the calibration status of the matching whole-method candidate \
        coverage record (calibrated, outside_measured_scope, measured_below_nominal or \
        not_measured); calibration annotates the interval and never withholds it. The registered \
        studies evaluate prior-predictive coverage and do not imply causal or behavioral outcomes.",
    reference: "assurance/verification/provenance/choice_inference.contract.toml",
    guarantee: "equal_tailed_choice_share_interval_reported_with_calibration_status",
    graph_class: "Not applicable: categorical choice is descriptive.",
    question: "Can a choice-share posterior interval be reported with a measured coverage claim?",
}

crate::support::statement! {
    operation: crate::support::units_generated::COUNTERFACTUAL_TRANSPORT_GENERAL,
    estimand: "P*(event | conditioning) for a conjunction of events over worlds with hard \
        interventions and edge routes (nested counterfactuals, natural direct and indirect \
        effects, effect of treatment on the treated), as an exact finite probability of the \
        target population.",
    applies: "One target population and up to 4 source populations; each source declares the \
        variables whose mechanism may differ from the target and the variables it can experiment \
        on. Regimes are labelled by population and intervention set; evidence of one population \
        never stands in for another.",
    states: "Exact finite-law arithmetic. No sample interval, posterior or calibration is \
        supported; sampled counterfactual transport is a separate route that evaluates this \
        derivation on estimated tables. Consumption by other cells: a transported counterfactual \
        probability is a point-only result. The inverse-outcome query and the decision contract \
        do not accept it as a forward source today: REFUSED by absence (no API takes a \
        CounterfactualTransportResult), with ADAPTER consumption scheduled for the inverse-query \
        and decision-consumption work, whose first step is a typed adapter that carries the \
        point-only label and refuses a request that needs a law or an interval.",
    theorem: "Counterfactual transportability (Correa, Lee and Bareinboim, ICML 2022, PMLR 162): \
        a counterfactual distribution of the target is expressed through counterfactual factors \
        that are single-world interventional laws, each either invariant across populations (no \
        selection node into its variables) or identified from target evidence. Implemented as a \
        sound, bounded decision procedure of that shape, not the published algorithm: ID* \
        counterfactual graph and district decomposition (Shpitser and Pearl 2007, 2008); closure \
        of single-world c-factors under ancestral marginalization and c-component extraction \
        (Tian and Pearl 2002, Lemma 1 and the product formula) with transfer of a source factor \
        when no selection target lies in it (Bareinboim and Pearl 2013); the IDC* reduction of a \
        conditioning atom separated from the event; a binary consistency complement. Soundness \
        holds in the finite-discrete induced-diagram class in which selection flags mechanisms \
        and exogenous laws are shared; completeness is NOT claimed. A refusal to derive is not an \
        obstruction. Non-transportability is claimed only through a two-model witness \
        (response-function mixtures over a bidirected clique, identical laws on every declared \
        regime, different query value) re-verified by exact rational enumeration; the witness \
        search is a bounded heuristic, so a non-transportable query it does not find is \
        not_certified.",
    reference: "assurance/verification/provenance/counterfactual.transport_general.toml",
    guarantee: "sound_incomplete",
    graph_class: "Static finite-discrete acyclic semi-Markovian ADMG over at most 8 observed \
        variables with at most 4 declared levels each; one selection diagram per source over the \
        shared graph.",
    question: "What is a nested or conditional counterfactual probability in a target population, \
        given labelled observational and interventional laws from the target and from source \
        populations whose mechanisms may differ at declared variables?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_ADAPTIVE_REGIME,
    estimand: "Adaptive-regime arm means and joint covariance.",
    applies: "The population, regimes and horizon from the native design.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Adaptive-regime arm means and joint covariance under the checked Rust design and \
        identification premises.",
    reference: "assurance/verification/provenance/estimate.joint_design.toml",
    guarantee: "decision_evidence_adaptive_regime",
    graph_class: "The checked native design retained by the decision evidence.",
    question: "Adaptive-regime arm means and joint covariance for the declared experiment or \
        policy.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_CLUSTER,
    estimand: "Cluster-randomized arm means and covariance.",
    applies: "The population, regimes and horizon from the native design.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Cluster-randomized arm means and covariance under the checked Rust design and \
        identification premises.",
    reference: "assurance/verification/provenance/estimate.joint_design.toml",
    guarantee: "decision_evidence_cluster",
    graph_class: "The checked native design retained by the decision evidence.",
    question: "Cluster-randomized arm means and covariance for the declared experiment or policy.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_EXCURSION,
    estimand: "Joint lagged excursion means and covariance.",
    applies: "The population, regimes and horizon from the native design.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Joint lagged excursion means and covariance under the checked Rust design and \
        identification premises.",
    reference: "assurance/verification/provenance/estimate.joint_design.toml",
    guarantee: "decision_evidence_excursion",
    graph_class: "The checked native design retained by the decision evidence.",
    question: "Joint lagged excursion means and covariance for the declared experiment or policy.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_EXCURSION_PANEL_BRIDGE,
    estimand: "Model-conditional scalar panel update using one retained excursion component.",
    applies: "The exact panel quantities and retained experiment population declared in the \
        bridge.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Model-conditional scalar panel update using one retained excursion component under \
        an explicit likelihood assumption with verified source and ledger bindings.",
    reference: "assurance/verification/provenance/decision_evidence.excursion_panel_bridge.toml",
    guarantee: "decision_evidence_excursion_panel_bridge",
    graph_class: "A retained panel posterior and a checked experiment-to-panel translation.",
    question: "Model-conditional scalar panel update using one retained excursion component.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_JOINT_EXCURSION_PANEL_BRIDGE,
    estimand: "Model-conditional joint panel update using the retained experiment covariance.",
    applies: "The exact panel quantities and retained experiment population declared in the \
        bridge.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Model-conditional joint panel update using the retained experiment covariance under \
        an explicit likelihood assumption with verified source and ledger bindings.",
    reference: "assurance/verification/provenance/decision_evidence.joint_excursion_panel_bridge.toml",
    guarantee: "decision_evidence_joint_excursion_panel_bridge",
    graph_class: "A retained panel posterior and a checked experiment-to-panel translation.",
    question: "Model-conditional joint panel update using the retained experiment covariance.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_MATCHED_PAIRS,
    estimand: "Matched-pair arm means and joint covariance.",
    applies: "The population, regimes and horizon from the native design.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Matched-pair arm means and joint covariance under the checked Rust design and \
        identification premises.",
    reference: "assurance/verification/provenance/estimate.joint_design.toml",
    guarantee: "decision_evidence_matched_pairs",
    graph_class: "The checked native design retained by the decision evidence.",
    question: "Matched-pair arm means and joint covariance for the declared experiment or policy.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_STATIC_REGIME,
    estimand: "Whole-history static-regime arm means.",
    applies: "The population, regimes and horizon from the native design.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Whole-history static-regime arm means under the checked Rust design and \
        identification premises.",
    reference: "assurance/verification/provenance/estimate.joint_design.toml",
    guarantee: "decision_evidence_static_regime",
    graph_class: "The checked native design retained by the decision evidence.",
    question: "Whole-history static-regime arm means for the declared experiment or policy.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_STATIC_REGIME_BOOTSTRAP,
    estimand: "Whole-subject bootstrap joint decision evidence.",
    applies: "The population, regimes and horizon from the native design.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Whole-subject bootstrap joint decision evidence under the checked Rust design and \
        identification premises.",
    reference: "assurance/verification/provenance/estimate.joint_design.toml",
    guarantee: "decision_evidence_static_regime_bootstrap",
    graph_class: "The checked native design retained by the decision evidence.",
    question: "Whole-subject bootstrap joint decision evidence for the declared experiment or \
        policy.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_EVIDENCE_SWITCHBACK,
    estimand: "Switchback arm means and sequence-cluster covariance.",
    applies: "The population, regimes and horizon from the native design.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Switchback arm means and sequence-cluster covariance under the checked Rust design \
        and identification premises.",
    reference: "assurance/verification/provenance/estimate.joint_design.toml",
    guarantee: "decision_evidence_switchback",
    graph_class: "The checked native design retained by the decision evidence.",
    question: "Switchback arm means and sequence-cluster covariance for the declared experiment \
        or policy.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_RELIABILITY_SAMPLED_DECISION,
    estimand: "standard error and effective sample size of E[U], P(U > t), the p-quantile and \
        CVaR_alpha of a candidate, and of their difference to the decided candidate; spread of U \
        under the supplied law",
    applies: "Whatever population and horizon the producer computed the utilities for; this \
        record reasons about the draws and their stream identities, never about the population.",
    states: "Standard errors are labelled uncalibrated numerical diagnostics under the supplied \
        law. No interval, posterior or coverage statement is made, and a Monte Carlo standard \
        error does not cover the selected decision.",
    theorem: "Standard Monte Carlo output analysis over a supplied finite carrier. Means and \
        indicator means use the sample variance (serially independent draws), non-overlapping \
        batch means (dependent streams) or the self-normalized delta method with Kish's effective \
        sample size (importance weights). A quantile uses the exact bootstrap variance of the \
        order statistic x_(ceil(n p)) from incomplete-beta weights (Maritz-Jarrett). Conditional \
        value at risk uses the variance of its influence function min(u, q)/alpha at the sample \
        quantile. A difference under common random numbers uses the variance of the paired \
        influence series; independent streams add variances. Source spread is the standard \
        deviation of the utility under the supplied law and is not a precision. The three \
        components are never summed.",
    reference: "assurance/verification/provenance/decision_reliability.sampled_decision.toml",
    guarantee: "numerical_standard_error_and_effective_sample_size_uncalibrated_no_interval",
    graph_class: "No graph. A finite candidate set of per-draw utilities supplied by a producer \
        that declares the draws source, coupling and serial dependence.",
    question: "How reliable is the numerical value of a decision computed from draws of a \
        supplied law: what are the Monte Carlo standard error and effective sample size of a \
        utility, a utility difference, a threshold probability or a risk measure, and what is the \
        spread of the utility under the source law, reported separately?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DECISION_RELIABILITY_SELECTION_AWARE_EVALUATION,
    estimand: "upper bound on the expected overstatement of the in-sample maximum; held-out value \
        of the selected candidate and the realized optimism",
    applies: "Whatever population and horizon the producer computed the utilities for; this \
        record reasons about the draws and their stream identities, never about the population.",
    states: "The bound is an expectation over repetitions of the selection under Gaussian-error \
        assumptions, not an interval for the realized decision; the held-out value is a point \
        estimate with its numerical standard error. No selection-corrected interval is published.",
    theorem: "For Gaussian Monte Carlo errors e_j with standard errors s_j, the selected \
        candidate's error satisfies e_selected <= max_j e_j, so the expected upward bias is at \
        most E[max_j e_j], evaluated by exact quadrature for independent errors (or nonnegatively \
        correlated ones, by the Sudakov-Fernique comparison) and bounded for any dependence by \
        s_max sqrt(2 ln N). A re-evaluation of the selected candidate on draws independent of \
        every selection draw is unbiased for its value; a split selects on one segment and \
        validates on a disjoint one separated by a gap. The unadjusted value is labelled \
        in_sample; streams that selected and validated are recorded by semantic coordinates.",
    reference: "assurance/verification/provenance/decision_reliability.selection_aware_evaluation.toml",
    guarantee: "winners_curse_bound_and_held_out_reevaluation_point_only_no_interval",
    graph_class: "No graph. A finite candidate set of per-draw utilities supplied by a producer \
        that declares the draws source, coupling and serial dependence.",
    question: "When the reported decision was chosen among many noisy candidates, how far does \
        its in-sample value overstate its value, and what does an independent re-evaluation of \
        the selected decision give?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_CALLER_REPAIR_RANKING,
    estimand: "Conditional classifications and ranking for evaluated candidate subsets, together \
        with the search receipt.",
    applies: "Population, regime and evidence obligations are interpreted by the caller's family \
        checker.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "The bounded search evaluates subsets with the caller's family and ranks its \
        accepted subsets by the declared objective. Sufficiency is conditional on the caller's \
        checker.",
    reference: "assurance/verification/provenance/design.caller_repair_ranking.toml",
    guarantee: "bounded_subset_search_and_ordering_under_a_caller_supplied_checker",
    graph_class: "The facade accepts a caller-supplied repair family.",
    question: "Which bounded subsets did the supplied repair checker classify as sufficient and \
        in what order?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_PROPOSAL_ARRIVAL,
    estimand: "target interventional finite empirical atom law and scalar mean on actual arrived \
        counts",
    applies: "Original source/target, intervention worlds and full measured joint domain \
        preserved, real source snapshot bound and actual count total reconciled to original \
        planned independent study size.",
    states: "Empirical_point_only/not_measured; no exact-population, posterior, interval, \
        coverage, rank or provider/native-execution authentication support is created.",
    theorem: "Actual-arrival coordinate: one independent unweighted joint delivered study, with \
        counts for disjoint intervention worlds summing to the original planned sample size. \
        Original repair and ranking consumers reconstruct the proposal; descriptor-only \
        on_arrival remains a structural check. Actual Available catalog bindings and complete \
        empirically reconciled count tables then bind the original checked SID or frozen \
        z-transport proof and compile/evaluate its original expression through \
        ExactEvaluationPlan. Full atom probabilities and scalar mean are empirical_point_only, \
        calibration not_measured, with no interval. The artifact retains every original \
        artifact/provider/count/world/snapshot plus proof/program/full law and measured executing \
        work; a fresh consumer reruns all original consumers and numerical engines against \
        separately retained proposal identity. Independent SCM Y=I(U<.2+.6X), selection \
        onlyrootX, gives arm means .2/.8 and contrast .6; the z coordinate has additional X↔Y so \
        its frozen proof actually requires the delivered source experiment. Clustered, selected, \
        weighted, conditioned, marginal, unsupported family or multiple-study arrival shapes \
        remain explicit refusals. These metadata declarations do not authenticate physical data \
        collection or grant new provider/native-execution authority.",
    reference: "original checked SID/z proof and finite evaluator plus \
        assurance/verification/conformance/proposals/arrival/expected.json",
    guarantee: "original_checked_transport_program_executes_actual_count_laws_and_replays_all_raw_providers_point_only",
    graph_class: "Original failed classical catalog transport or checked missing-evidence \
        z-transport selection ADMG; no new graph identifier or arbitrary analysis callback.",
    question: "Can an actual independent finite study arrival, tied to the planned sample size \
        and original physical/proof coordinates, execute the original checked \
        transport/z-transport evaluator and independently replay from original artifacts and \
        complete raw count providers?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DESIGN_REPAIR_SEARCH_RECEIPT,
    estimand: "repair search receipt replay",
    applies: "Populations, regimes and candidate identities are stored and replayed unchanged.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "A repair_search_receipt_v1 artifact stores the contract family, the candidates with \
        their semantic ids, the obligations, per-subset hypothetical evidence deltas, the checker \
        derivation, the classification and the SearchReceipt. A consumer trusts nothing stored: \
        it rebuilds the family, re-runs the family's own checker on each stored delta and accepts \
        only an identical classification, derivation, obligation set and receipt. A truncated \
        search is stored as unevaluated and a beyond-depth region as not examined, never as \
        impossible. This record alone grants no causal or interval support.",
    reference: "prerequisite record design.identification_repair",
    guarantee: "replayable_repair_search_receipt_recomputed_by_the_family_checker_from_the_stored_delta_no_claim",
    graph_class: "A back-door or classical transport contract over a graph on dense static \
        variables 0..n; other graphs are not exportable.",
    question: "Can a stored repair search receipt be replayed by a fresh consumer under its own \
        bounds?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_ANALYSIS_EFFECT_CLUSTER,
    estimand: "Split analysis effect point and grouped-score cluster covariance",
    applies: "Conditional on the population and interpretation declared by the input.",
    states: "Current scientific evidence is owed for this exact covariance construction.",
    theorem: "Estimate the declared linear contrast using only the bound analysis partition, and \
        calculate grouped-score cluster covariance on its retained observations.",
    reference: "assurance/verification/provenance/discovery.sample_split_analysis_effect_cluster.toml",
    guarantee: "Estimate the declared linear contrast using only the bound analysis partition, \
        and calculate grouped-score cluster covariance on its retained observations.",
    graph_class: "The graph and outcome domain declared by the validated request.",
    question: "What does this checked Rust execution return?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_ANALYSIS_EFFECT_HC1,
    estimand: "Split analysis effect point and historical HC1 degrees-of-freedom covariance",
    applies: "Conditional on the population and interpretation declared by the input.",
    states: "Current scientific evidence is owed for this exact covariance construction.",
    theorem: "Estimate the declared linear contrast using only the bound analysis partition, and \
        calculate historical HC1 degrees-of-freedom covariance on its retained observations.",
    reference: "assurance/verification/provenance/discovery.sample_split_analysis_effect_hc1.toml",
    guarantee: "Estimate the declared linear contrast using only the bound analysis partition, \
        and calculate historical HC1 degrees-of-freedom covariance on its retained observations.",
    graph_class: "The graph and outcome domain declared by the validated request.",
    question: "What does this checked Rust execution return?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_ANALYSIS_EFFECT_HC3,
    estimand: "Split analysis effect point and HC3 leverage-corrected covariance",
    applies: "Conditional on the population and interpretation declared by the input.",
    states: "Current scientific evidence is owed for this exact covariance construction.",
    theorem: "Estimate the declared linear contrast using only the bound analysis partition, and \
        calculate HC3 leverage-corrected covariance on its retained observations.",
    reference: "assurance/verification/provenance/discovery.sample_split_analysis_effect_hc3.toml",
    guarantee: "Estimate the declared linear contrast using only the bound analysis partition, \
        and calculate HC3 leverage-corrected covariance on its retained observations.",
    graph_class: "The graph and outcome domain declared by the validated request.",
    question: "What does this checked Rust execution return?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_BATCH_JOINT_FAMILY,
    estimand: "The jointly evaluated level or contrast family.",
    applies: "The declared batch family and its common row universe.",
    states: "Joint level and contrast covariance, simultaneous intervals, adjusted p-values and \
        posterior families require independent evidence for their exact constructions.",
    theorem: "Embed centered influences on the common rows, compute the cross-claim covariance, \
        and construct simultaneous intervals and multiplicity adjustments for the declared family.",
    reference: "crates/antecedent/src/analysis/batch/family_inference.rs",
    guarantee: "joint_family_requires_own_evidence",
    graph_class: "The structures of the contributing compiled claims.",
    question: "Which joint summaries does a batch of fitted claims support?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_BATCH_RETARGET_COVARIANCE,
    estimand: "theta_k = E_Q[mu_a(X)] contrasts of retargeted claims and their linear \
        combinations, with the joint plug-in covariance of the claims.",
    applies: "The caller-declared target populations of the claims, each a fixed row weighting of \
        one common complete-case row snapshot; claims on different complete-case rows are refused \
        as a mixed snapshot. AllObserved iid or declared cluster-DML score tables only.",
    states: "Points and a plug-in score covariance alone are not an interval. For a complete \
        family BatchRetargetReport::simultaneous_interval (Python \
        BatchRetarget.simultaneous_interval) returns the asymptotic max-t band point +- c * se on \
        that covariance (Monte-Carlo critical value, deterministic in seed and draws); a partial \
        or point-only family refuses not_supported. Its 95% coverage record was measured through \
        crates/antecedent/tests/batch_retarget_measurement.rs \
        (batch_retarget_max_t_simultaneous_band), registered in \
        assurance/measurement/measurement_groups.toml and the suite facets of \
        scripts/calibration_surface.list; a fixed-seed repeated-sampling known-truth TEST \
        (crates/antecedent/tests/batch_retarget_known_truth.rs) asserts family-wise coverage \
        within a stated Monte-Carlo tolerance of nominal and a band strictly wider than each \
        marginal band; it is a test, not a coverage record. The public band is supported for \
        complete families at the measured coordinate; other coordinates remain \
        scope_not_assessed. A penalized-propensity table retains the plug-in score covariance and \
        can join a complete family. A partial family (any failed or point-only member) lists \
        every member and is never a complete-family claim.",
    theorem: "Derived in-repo (docs/guides/batch-retarget.md). Claim k reweights a cross-fitted \
        score table phi_k under fixed declared row weights w_k: theta_k = sum_r w_kr phi_kr / \
        sum_r w_kr. With a_kr = w_kr / sum_s w_ks, the weighted influence value is xi_kr = \
        sqrt(n/(n-1)) a_kr (phi_kr - theta_k) and the family covariance is the Gram matrix \
        Sigma_kl = sum_r xi_kr xi_lr. Its diagonal is exactly the plug-in variance of a \
        single-claim retarget; the cross-claim terms exist only because every claim's scores are \
        indexed by the same rows, so the claims must share one row snapshot. The iid Sigma is \
        symmetric and positive semidefinite (a Gram matrix); the cluster-summed and two-way \
        covariance is computed by its own sandwich rule and must pass the correlation check \
        before a band. A contrast sum_k c_k theta_k has value c'theta and plug-in variance \
        c'Sigma c. Validity as a sampling covariance needs iid rows or the declared independent \
        cluster units, fixed weights that are functions of certified covariates, positivity and \
        nuisance convergence (the single-claim retarget contract); selection and \
        weight-estimation uncertainty are excluded. A family-level simultaneous (max-t) band \
        point_j +- c se_j, with c = q_level(max_j |Z_j|) for Z ~ N(0, R) and R the correlation of \
        Sigma, is implemented as a public evaluator (antecedent::max_t_critical_value, a \
        Monte-Carlo quantile on the library's one max-t sampler, deterministic in the seed, draws \
        at least level / (1 - level) and within the context memory budget, cancellation polled \
        every 1024 draws). Its critical value is checked against oracles that need no simulation \
        to state: one claim is the two-sided normal quantile, k independent claims solve (2 \
        Phi(c) - 1)^k = level, perfectly correlated claims reduce to one claim, c is monotone in \
        k and level. For cluster-DML claims the Gaussian vector has one shared Student-t scale \
        with the declared cluster reference degrees of freedom, giving the two-sided Student-t \
        critical for one claim. The max-t coverage record has been measured; the complete-family \
        95% interval route is supported at its measured iid coordinate .",
    reference: "docs/guides/batch-retarget.md",
    guarantee: "plug_in_score_covariance_with_measured_max_t_band",
    graph_class: "The back-door adjustment DAG of each plan's cross-fitted AIPW or cell-AIPW \
        score table; the cell adds no graph class and takes each plan's identification as \
        prepared.",
    question: "For a family of retargeted claims over one data snapshot (the same plan reweighted \
        to several declared populations, or several plans), what are the points, their joint \
        covariance, and named contrasts such as route A minus route B, and what may be said about \
        the family as a whole?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_BATCH_RETARGET_COVARIANCE_BAYESIAN,
    estimand: "posterior mean of the cross-fitted score contrast the batch reads",
    applies: "One common complete-case row snapshot.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal prior on the mean of the cross-fitted score contrast the \
        retarget reads, with the plug-in score variance. A wide scale stays at that score mean. \
        The frequentist covariance interval is not reused. No coverage is claimed.",
    reference: "assurance/verification/provenance/estimate.batch_retarget_covariance.bayesian.toml",
    guarantee: "batch_score_mean_posterior_point_only",
    graph_class: "The back-door adjustment DAG of the score table the batch reads.",
    question: "Can the posterior mean of the cross-fitted score a batch retarget reads be \
        consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_CATEGORICAL_TREATMENT,
    estimand: "level-versus-reference and pairwise contrasts of a categorical treatment, an \
        omnibus Wald test and an ordered monotonicity test",
    applies: "One row snapshot, one declared level set (ordered or unordered, with a declared \
        reference) and one shared adjustment block. The level scale (ordered versus unordered) \
        and the reference are part of the estimand and of the identity.",
    states: "Claim policy (calibration is not_measured): the supported claim is the POINT level \
        coefficients and contrast estimates. Every standard error, Wald, raw and Holm p-value and \
        the monotonicity statistic and p-value is a reported diagnostic labelled calibration \
        'not_measured'; Type I error and power are not collected and no coverage record is \
        allocated (the registry accepts coverage_records only for a calibrated claim). The \
        monotonicity p-value is a conservative bound, stated as such.",
    theorem: "Dummy-coded regression of the outcome on a declared categorical treatment \
        (optionally with a shared adjustment block) built on the joint vector-treatment fit. With \
        reference level a the level coefficients are group-mean differences and their covariance \
        is the dummy block of sigma^2 (X'X)^-1; contrasts take variances w'Vw from the full \
        covariance and Holm adjustment is applied across the declared family. Hand-derived \
        anchor: a = [1,3], b = [4,6,5], c = [9,7,11,9] give b_b = 3, b_c = 7, sigma^2 = 2 and V = \
        [[5/3, 1],[1, 3/2]]. For ordered levels the declared monotonicity test has null that the \
        effect is non-decreasing (or non-increasing) in the declared order, rejected \
        conservatively only when every adjacent step is in the opposite direction beyond its \
        one-sided test (a union-intersection / intersection-union construction); a constant \
        effect is never rejected (p = 1). A declared level with no rows or fewer than the \
        declared minimum rows refuses by name; nothing is dropped or merged. Unordered levels \
        give identical contrasts under level permutation. This record grants no causal or \
        interval support.",
    reference: "Holm (1979), Berger (1982), Wald (1943); prerequisite estimate.vector_treatment; \
        assurance/verification/provenance/estimate.categorical_treatment.toml",
    guarantee: "categorical_treatment_level_and_pairwise_contrasts_point_only_tests_and_standard_errors_not_measured_diagnostics",
    graph_class: "No graph is identified or checked: the caller owns that the declared adjustment \
        set is valid for the categorical treatment.",
    question: "Can level-versus-reference and pairwise contrasts of a categorical (ordered or \
        unordered) treatment, with an omnibus test and a declared monotonicity test, be consumed \
        under a checked semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_CATEGORICAL_TREATMENT_BAYESIAN,
    estimand: "posterior mean of the non-reference level coefficients",
    applies: "One declared categorical treatment and one shared adjustment block.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal priors on the dummy-coded level coefficients, plug-in residual \
        variance. The wide-prior mean stays at the group-mean differences (3, 7). A mapped prior, \
        an external power prior, and a not_measured band refuse.",
    reference: "assurance/verification/provenance/estimate.categorical_treatment.bayesian.toml",
    guarantee: "categorical_coefficient_posterior_mean_point_only",
    graph_class: "No graph is identified.",
    question: "Can the posterior mean of the dummy-coded categorical coefficients be consumed \
        without an interval?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_CLUSTERED_DML_AIPW,
    estimand: "theta = E[mu1(X) - mu0(X)], the average treatment effect over the observed \
        population, estimated by the cross-fitted AIPW score mean under whole-cluster folds.",
    applies: "All observed complete-case rows; the untrimmed AllObserved population only, with \
        the caller declaring the cluster label of every row. Trimmed fits, ATT/ATC, predicate and \
        custom-weight populations, and non-mean functionals are refused. A dyadic declaration \
        additionally needs a second endpoint label per row in a namespace disjoint from the \
        first; an entity in both endpoint roles and one giant connected component are not \
        described.",
    states: "The point and standard error are available; the one-way 95% t interval is supported \
        at its measured cluster coordinate (300–800 rows), and other coordinates make no coverage \
        claim. The cluster-sandwich standard error of the scores is published as se_analytic \
        (se_kind cluster, or multiway for a dyadic unit) and as the named ClusterDmlReceipt \
        value; the iid row-level covariance and influence values stay withheld; a retarget \
        reports the cluster-summed covariance and its declared Student-t reference. A requested \
        bootstrap or other SE kind is refused with cluster_interval_not_supported. The standard \
        error is a variance of the stored scores under the declared independence unit; a \
        fixed-seed repeated-sampling known-truth test \
        (crates/antecedent-estimate/tests/cluster_dml_known_truth.rs) checks the t_(G-1) Wald \
        coverage against nominal and the iid standard error's undercoverage, and is a test, not a \
        coverage record. The Wald interval estimate +- t_(G-1) se (t_(min(G_a,G_b)-1) two-way; \
        EffectEstimate.se_reference_df, PublishedScalarUncertainty::interval) is published, and a \
        retarget (single or batch) carries the cluster-summed covariance and the same reference. \
        The one-way interval route is supported  at the measured coordinate; the dyadic interval \
        has no matching coverage record. A row bootstrap would split clusters, so that \
        alternative method is not supported. The two-way receipt carries n_clusters, \
        n_clusters_second, n_components and reference_df = min(G_a,G_b)-1. The measured coverage \
        construction is one-way cluster; the dyadic interval has a different multiway coordinate \
        and cannot inherit that coverage record.",
    theorem: "Derived in-repo (docs/guides/clustered-dml.md). Folds own whole clusters, so for \
        fold k the held-out clusters are independent of nuisances eta_k fit on the other clusters \
        when clusters are independent. theta_hat - theta0 = n^-1 sum_g S_g + R with S_g = sum_{i \
        in g}(psi_i(eta0) - theta0) independent and mean zero across clusters, so Var(n^-1 sum_g \
        S_g) = n^-2 sum_g v_g, estimated by (G/(G-1)) n^-2 sum_g S_hat_g^2 with S_hat_g the \
        cluster sum of psi_i - theta_hat; the G/(G-1) factor is a stated convention (exactly \
        unbiased only for exchangeable equal-size clusters). Two-way (dyadic) declaration: rows \
        carry two endpoint labels in separate namespaces, folds own whole connected components of \
        the endpoint graph (so no endpoint is shared across folds), and with cluster sums S_a \
        (first endpoint), S_b (second endpoint) and S_ab (endpoint pair) of the centered scores \
        the Cameron-Gelbach-Miller construction gives V = c_a sum S_a^2 + c_b sum S_b^2 - c_ab \
        sum S_ab^2 over n^2 with c_G = G/(G-1) per term (the pair sum removes the double count of \
        rows sharing both endpoints); a materially negative V is an error, never truncated to \
        zero, and min(G_a,G_b)-1 is the reference degrees-of-freedom convention (the published \
        candidate interval uses this reference; coverage is not yet measured). The remainder R is \
        negligible only under a rate condition on nuisances fit on dependent clusters (effective \
        sample size nearer G than n) and a no-dominant-cluster condition, neither certified by \
        the data, and the one-way interval is supported at its measured coordinate; the dyadic \
        interval has no matching record.",
    reference: "docs/guides/clustered-dml.md",
    guarantee: "cluster_sandwich_point_with_measured_one_way_t_interval",
    graph_class: "Back-door adjustment DAG: the adjustment set of one identified AllObserved mean \
        ATE with binary treatment; the route takes the identification the AIPW route already \
        holds and adds no graph class.",
    question: "When rows come in independent clusters (sites, households, patients), what \
        cross-fitted AIPW point estimate follows from whole-cluster folds, and with what \
        cluster-sandwich standard error of the scores, without calling an IID cross-fit with a \
        cluster standard error 'clustered DML'?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_CLUSTERED_DML_AIPW_BAYESIAN,
    estimand: "posterior mean of the clustered cross-fitted score contrast",
    applies: "The observed complete-case rows under whole-cluster folds.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal prior on the mean of the cross-fitted score contrast from the \
        cluster-DML table, with the plug-in score variance. A wide scale stays at the score mean. \
        The frequentist interval is not reused. No coverage is claimed.",
    reference: "assurance/verification/provenance/estimate.clustered_dml_aipw.bayesian.toml",
    guarantee: "clustered_score_mean_posterior_point_only",
    graph_class: "The back-door adjustment DAG of the frequentist clustered DML route.",
    question: "Can the posterior mean of a clustered DML score contrast be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_COMPACT_RUNTIME_EXPORT,
    estimand: "point prediction b'phi(x) of a declared linear-in-coefficients basis with its \
        model-based standard error",
    applies: "The response and every input are scientific quantities with units, population, \
        regime and horizon; support and mask are declared per input and are part of the identity. \
        A query outside them is never extrapolated.",
    states: "Claim policy (calibration is not_measured): the supported claim is the POINT \
        prediction. The model-based standard error sqrt(phi'V phi) is a reported diagnostic \
        labelled calibration 'not_measured'; it is not an interval, not a coverage claim, and \
        carries no extrapolation or misspecification uncertainty. No coverage record is allocated \
        (the registry accepts coverage_records only for a calibrated claim).",
    theorem: "A compact export stores a finite basis phi (intercept, linear, polynomial and \
        one-hot terms of named quantities), a coefficient vector b, a covariance V, the declared \
        support of every input and a refusal mask. Evaluation returns the point prediction f(x) = \
        b'phi(x) and the model-based standard error sqrt(phi'V phi), refuses a query outside the \
        support or inside a mask region, and nothing else. Hand-derived anchor: y = 1 + 2x - 0.5 \
        x^2 on [0,10] with V = [[0.04,0,-0.002],[0,0.01,0],[-0.002,0,0.0004]] gives f(2) = 3 with \
        se = 0.08 sqrt(11), f(0) = 1 with se 0.2 and f(10) = -29 with se sqrt(4.64). A consumer \
        verifies one BLAKE3 identity over every semantic field even when the container is \
        resealed. This record grants no causal or interval support.",
    reference: "textbook variance of a linear combination; \
        assurance/verification/provenance/estimate.compact_runtime_export.toml (papers = [] by \
        explicit judgment)",
    guarantee: "compact_export_point_prediction_inside_declared_support_point_only_model_based_se_not_measured_diagnostic",
    graph_class: "No graph is identified: the export carries whatever coefficients and covariance \
        it is given and only checks their shape, finiteness and positive semidefiniteness.",
    question: "Can a fitted linear-in-coefficients effect model be exported as a compact, \
        identity-bound runtime object that evaluates a point prediction only inside its declared \
        support and outside its refusal mask?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_DESCRIPTIVE_COMPARISON,
    estimand: "Descriptive: raw minus adjusted difference of means; and the declared transforms \
        (mean_difference, risk_difference, log_risk_ratio, log_odds_ratio) of a mean-outcome \
        pair. Not a causal decomposition.",
    applies: "The raw contrast averages over all complete observed rows; the adjusted estimate \
        must target the all-observed population with a 1-versus-0 difference-of-means coding, \
        else the comparison is refused. A transform is of the mean pair as supplied.",
    states: "The delta-method covariance is exact algebra of a first-order approximation and is \
        published only when the source carries Sigma. A level adds the equal-tailed delta-method \
        Wald interval of each transformed scale; it rests on asymptotic normality and a \
        linearization away from the boundary of the scale, is reported with its calibration \
        annotation and is not withheld, and is checked against the hand-derived gradient in the \
        construction fixture. The raw-minus-adjusted gap carries no interval: the covariance of \
        the raw and the adjusted estimate is not carried and not assumed zero.",
    theorem: "Descriptive arithmetic plus the delta method, derived in-repo \
        (docs/guides/descriptive-comparison.md). The raw contrast is mean(Y | T=1) - mean(Y | \
        T=0) with Welch variance s1^2/n1 + s0^2/n0 for disjoint arms of one sample. The gap raw - \
        adjusted is a difference of two numbers computed on the same rows: it mixes confounding, \
        the adjustment model's form, estimator differences and sampling noise, and has no causal \
        reading. For theta = g(mu) with mu the pair of arm means, Sigma its covariance and J the \
        k x 2 Jacobian of a family g_1..g_k, the first-order covariance is J Sigma J'; the \
        gradients are (1, -1) for the mean and risk difference, (1/mu1, -1/mu0) for ln(mu1/mu0) \
        and (1/(mu1(1-mu1)), -1/(mu0(1-mu0))) for the log odds ratio. The adjusted estimate is \
        not an additive function of the adjustment columns, so a leave-one-out difference depends \
        on order and form and is refused.",
    reference: "docs/guides/descriptive-comparison.md",
    guarantee: "descriptive_arithmetic_and_first_order_delta_method_point_only",
    graph_class: "None: the cell takes no causal graph and adds no identification claim. It \
        reports on estimates the caller already holds.",
    question: "How far is the unadjusted treated-versus-control contrast from an adjusted \
        estimate of the same estimand coding, and what are a mean-outcome pair's risk difference, \
        log risk ratio and log odds ratio with their first-order covariance when the source \
        carries the pair's joint covariance?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_DML_SCORE_COVARIANCE,
    estimand: "theta_k = weighted mean of mu1 - mu0 under declared row weights, with the joint \
        plug-in covariance of the retargeted claims; uniform weights return the estimator's own \
        ATE.",
    applies: "All observed complete-case rows of the untrimmed AllObserved mean ATE; claims \
        retarget that table to caller-declared fixed row weightings over one row snapshot.",
    states: "Point only: values and a plug-in score covariance (a standard error is not an \
        interval). No interval is published and no coverage record exists or was run. A DML fit \
        with the partially linear score or with trimming keeps no table and refuses retarget with \
        score_table_unavailable; DR-Learner CATE profiles and CausalForest CATE intervals are \
        separate cells and are not extended.",
    theorem: "Derived in-repo (docs/guides/dml-scores.md). With out-of-fold mu_a(x) and e(x) the \
        per-arm scores phi1_i = mu1_i + T_i (Y_i - mu1_i)/e_i and phi0_i = mu0_i + (1 - T_i)(Y_i \
        - mu0_i)/(1 - e_i) are the formulas of the supported AIPW table, so phi1 - phi0 is the \
        DML AIPW score mu1 - mu0 + T(Y - mu1)/e - (1 - T)(Y - mu0)/(1 - e) row by row and the \
        mean of the contrast is the fitted untrimmed ATE. A retargeted claim is the weighted mean \
        of the contrast under fixed declared weights; its plug-in covariance is the Gram matrix \
        of weighted influence values. The covariance is a sampling covariance only under iid \
        rows, positivity, cross-fitting with each row scored by nuisances fit on other folds, an \
        outcome-propensity error product o_p(n^-1/2) and fixed weights; flexible learners are not \
        shown to meet the rate, so the claim is point only. The partially linear (Robinson) score \
        has no per-arm score and trimming redefines the population, so those fits keep no table. \
        No score is derived from a CATE prediction.",
    reference: "docs/guides/dml-scores.md",
    guarantee: "cross_fitted_aipw_scores_point_only_no_interval",
    graph_class: "Back-door adjustment DAG of the identified AllObserved mean ATE with binary \
        treatment; the route takes the identification the estimator already holds.",
    question: "For a DML, DR-Learner or CausalForest average effect, what are the row-identified \
        cross-fitted scores behind the reported ATE, and what point and plug-in score covariance \
        do declared retargeted populations of that estimate have?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_DOSE_GRID_BIAS_AWARE,
    estimand: "The dose response m(d), its derivative m'(d) at each grid dose, or m(to) - \
        m(from), with the worst-case smoothing bias of each coordinate under the declared bound.",
    applies: "One population and one snapshot of (dose, outcome) rows, independent or with \
        declared sampling weights, one-way clusters or a serial lag.",
    states: "Bias-aware pointwise intervals and a Gaussian multiplier sup-t band, both widened by \
        the worst-case smoothing bias; nominal level 0.95. Coverage is measured for the estimator \
        dose_grid_bias_aware (the coverage records listed here) and annotates the intervals; it \
        never withholds them.",
    theorem: "For a randomized continuous dose (E[Y(d)] = E[Y | D = d]), the Gaussian-kernel \
        local quadratic at a fixed declared bandwidth is a linear smoother with weights l_i; its \
        error at d is the sum of l_i times the third-order Taylor remainder at the rows, bounded \
        in absolute value by M/6 times the sum of |l_i| |D_i - d|^3 when |m^(3)| <= M (for a \
        contrast, the sum of the two doses' bounds). Each pointwise interval is the bias-aware \
        interval of Armstrong and Kolesar at that worst-case bias (folded-normal critical value \
        at bias/se), and the band adds the bias to a Gaussian multiplier sup-t half-width. On a \
        noise-free cubic (M = 6) every coordinate's error is within the bound, so every interval \
        and the band contain the truth; a quadratic (M = 0) is reproduced exactly.",
    reference: "assurance/verification/provenance/estimate.dose_grid_bias_aware.toml",
    guarantee: "worst_case_bias_bound_under_a_declared_third_derivative_bound_pointwise_and_simultaneous_coverage_annotated",
    graph_class: "A randomized dose, attested by the caller; an observational dose is refused \
        (dose_grid.graph_not_certified). No graph is re-derived.",
    question: "Under a declared bound on the absolute third derivative of a randomized-dose \
        response, what are the level, derivative or contrast of the response at named doses, with \
        pointwise intervals and a simultaneous band over the grid that both account for the \
        worst-case smoothing bias?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_DOSE_GRID_FUNCTIONAL,
    estimand: "The smoother's dose-response level m_h(d), derivative m_h'(d) or contrast m_h(to) \
        - m_h(from), at named doses, with a per-dose support label (Supported, WeakOverlap, \
        OutsideEmpiricalSupport).",
    applies: "One population and one row snapshot of independent (dose, outcome) rows; clustered, \
        serial or linked rows are outside the row. Support is judged per requested dose.",
    states: "Point values and HC0 residual sandwich estimates are reported; nominal pointwise \
        normal candidates do not include smoothing bias and imply no coverage. A general \
        smooth-mean bias-aware inference construction and its exact targets/design must be \
        implemented before a coverage allocation. The restricted exact-quadratic row has its own \
        frozen candidate harness. A simultaneous band is a separate unimplemented method with an \
        existing typed refusal.",
    theorem: "For a randomized continuous dose D (the empty adjustment set is valid, so E[Y(d)] = \
        E[Y | D = d]), the Gaussian-kernel local quadratic smoother at a caller-declared fixed \
        bandwidth h reproduces a quadratic response exactly on noise-free rows, so its level, \
        first derivative and contrast equal the closed form (m(d) = 1 + d/2 + d^2/4, m'(d) = 1/2 \
        + d/2, m(3) - m(1) = 3). Exactly one named functional (Level, Derivative or Contrast \
        between two named doses) is evaluated per call, each with its own typed claim; the \
        simultaneous band is a different claim and is not supported. The smoothing bias m_h - m \
        is neither estimated nor included in any interval. This is the smoother's value, not an \
        inherited asymptotic theorem.",
    reference: "assurance/verification/provenance/estimate.dose_grid_functional.toml",
    guarantee: "randomized_dose_gaussian_local_quadratic_named_functional_point_values_with_per_dose_support_pointwise_calibration_not_measured_no_band_method",
    graph_class: "A randomized dose, attested by the caller: the dose is independent of the \
        potential-outcome process, so no adjustment is needed. An observational dose is refused \
        (dose_grid.graph_not_certified); this row does not adjust and re-derives no graph.",
    question: "What are the level, derivative or contrast of a randomized-dose response curve at \
        named doses, and where is the data too thin to say?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_DOSE_GRID_FUNCTIONAL_BAYESIAN,
    estimand: "posterior mean of the dose-grid level and derivative",
    applies: "The observed dose sample at the requested grid point.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "The same local-quadratic posterior mean as the quadratic-dose sibling, evaluated on \
        the dose grid's point. No interval. A mapped prior, an external power prior, and a \
        not_measured band refuse.",
    reference: "assurance/verification/provenance/estimate.dose_grid_functional.bayesian.toml",
    guarantee: "dose_grid_posterior_mean_point_only",
    graph_class: "No graph is identified.",
    question: "Can the posterior mean of a dose-grid local quadratic be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_DOSE_GRID_POSTERIOR,
    estimand: "The dose response m(d) = E[Y(d)] at each grid dose, its derivative, or the \
        contrast m(to) - m(from), under the declared polynomial mean; pointwise equal-tailed 95% \
        posterior interval of each.",
    applies: "One population and one snapshot of independent (dose, outcome) rows. A dose outside \
        the observed dose range is refused, never extrapolated.",
    states: "The interval is the equal-tailed 0.025 and 0.975 quantiles of the retained joint \
        draws, pointwise per grid dose; no simultaneous band over the grid is claimed. The \
        coverage harness (three groups, one per functional) uses a degree-two polynomial on an \
        exactly quadratic mean, prior scale 10 on every rescaled coefficient, an inverse-gamma(1, \
        1) residual prior, 2,000 draws, Uniform[0, 4] doses with unit Gaussian errors and 250, \
        500 and 1,000 rows. The three coverage ids are allocated and not yet measured. A \
        polynomial that does not contain the true mean, tighter priors, fewer draws or rows, \
        non-Gaussian or dependent errors and other levels are outside the claim. The result and \
        its artifact label calibration not_measured and supported false whatever the request: the \
        record is the unit, and nothing at run time states this scope.",
    theorem: "Caller attests a randomized dose (independent of the potential-outcome process) and \
        independent Gaussian rows y = m(d) + e with m a polynomial of the declared degree in the \
        dose rescaled to [-1, 1] on the declared support. With independent Gaussian coefficient \
        priors N(0, sigma^2 s_j^2) and a known or inverse-gamma residual variance, the \
        coefficient posterior is the conjugate Normal or Normal-Inverse-Gamma law, and a level, a \
        derivative or a two-dose contrast is a linear map of it, so every draw gives the whole \
        grid at once and the joint covariance is kept. The equal-tailed interval of the draws is \
        a posterior statement under the declared prior and likelihood; its repeated-sampling \
        coverage is measured, not derived, and only where the declared polynomial contains the \
        true mean. The prior supplies no identifying premise: identification is the randomization \
        the caller attests.",
    reference: "assurance/verification/provenance/estimate.dose_grid_functional.bayesian.toml",
    guarantee: "conjugate_polynomial_dose_posterior_pointwise_95_interval_measured_under_a_correct_quadratic_model_from_250_rows",
    graph_class: "A randomized dose, attested by the caller; an observational dose is refused \
        (dose_grid.graph_not_certified). No graph is derived.",
    question: "What is the joint posterior of a randomized-dose response level, derivative or \
        contrast under a declared polynomial mean and prior, and what pointwise 95% credible \
        interval does it publish?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_FACTORIZED_JOINT_CELLS,
    estimand: "mu_c = E[Y^do(T = c)] for each supported joint cell c by cross-fitted AIPW; point \
        contrasts cell-minus-control and, for two components with four supported cells, the 2x2 \
        interaction mu_00 - mu_10 - mu_01 + mu_11.",
    applies: "The complete-case rows as an empirical population; mu_c = E[Y^do(T=c)] for each \
        cell c averaged over the empirical adjustment-set distribution. Positivity is reported \
        per cell (in-cell weight ESS, propensity range, clipped share) and enforced only as a \
        declared minimum ESS, never assumed.",
    states: "Point only. No interval or covariance: the conditional propensities are \
        ridge-penalized and no coverage record measures them, so a requested interval is refused \
        with penalized_interval_not_supported. A declared learner nuisance (random_forest, \
        gradient_boosted_trees) runs under its own cross-fitting contract (out-of-fold \
        predictions only, per-fold failure refuses the cells that need it, no ridge fallback, \
        identity and seeds on the score-table provenance) and is point-only: an interval or \
        covariance over it is refused with ml_nuisance_not_supported because a flexible nuisance \
        needs its own remainder and coverage support. Lasso is refused with \
        selection_inference_not_supported and an undeclared machine-learning name with \
        ml_nuisance_not_supported. Ordering disagreement and cell positivity are receipts about \
        this table, never verdicts. No calibration is run.",
    theorem: "Derived in-repo (docs/guides/joint-cells.md). For any ordering o of k components \
        the chain rule gives P(T = c | Z) = prod_j P(T_oj = c_oj | earlier components, Z), an \
        identity for every ordering; the ordering matters only through how each binary \
        conditional is estimated. Each conditional is a ridge-logistic model in Z fit inside each \
        observed prefix stratum on cross-fit training rows (penalty chosen on those rows only), \
        so the cell propensity of a row is the product of out-of-fold conditionals and the \
        enumerated cell propensities of a row sum to one up to rounding because each conditional \
        is a probability and its complement. With per-cell OLS outcome models the cell score \
        mu_c(Z) + 1{T = c} (Y - mu_c(Z)) / max(e_c, clip) has conditional mean mu_c(Z) when \
        either e_c is correct or mu_c is correct and the clip is not active (the standard AIPW \
        identity); the cell estimate is the mean score. A prefix stratum whose training rows are \
        one class has a constant conditional (0 or 1), counted and reported. No variance or \
        interval is derived: the nuisance remainder of a penalized propensity is not shown \
        negligible (docs/guides/penalized-aipw.md), so the route publishes points and an aligned \
        score table only. A declared antecedent-learn learner (random forest or gradient-boosted \
        trees) replaces the ridge conditionals and the OLS outcome models under the same folds; \
        each of its predictions is out of fold because a fold's model is fit on the training rows \
        and predicts that fold's rows only (the fold plan partitions the rows), so the cell score \
        keeps the same AIPW identity with learned mu_c and e_c. Its remainder (the product of \
        nuisance errors) is not shown negligible, so the learner route is point-only too: an \
        interval or covariance is refused with ml_nuisance_not_supported. The factorization \
        identity is verified independently by direct counting on hand-built 2- and 3-component \
        laws (docs/guides/joint-cells.md).",
    reference: "docs/guides/joint-cells.md",
    guarantee: "cross_fitted_point_only_per_cell_refusal",
    graph_class: "A caller-certified static adjustment set for a joint set-intervention on \
        discrete binary components; the cell takes no graph of its own and does not certify the \
        adjustment set. The derived-treatment declaration checks only role classification, \
        measurement-time consistency, leakage by name and by exact copy, tracking, legal values \
        and numerical rank.",
    question: "For up to three jointly intervened binary treatment components, what is the mean \
        outcome under each joint cell, which cells does the data support, how sensitive is the \
        family to the declared factorization order, and does a derived-treatment construction \
        leak its own constituents into the adjustment set?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_GENERALIZED_PROPENSITY_AIPW,
    estimand: "active-minus-control contrast of a multi-level treatment over the declared target \
        population, with the standardized mean of every declared level for the full-population \
        target",
    applies: "The target is declared and never inferred. Pairwise subpopulation: rows at the \
        active or the control level, with rows at other levels excluded and counted. Full \
        population: all complete-case rows, every one at a declared level.",
    states: "The full-population three-level, five-fold contrast has its own 95% normal-interval \
        coverage record at 1500 / 3000 / 6000 rows. The facade always reports the interval \
        estimate +/- z * se and annotates it with calibration status: calibrated when the exact \
        construction and scope are covered by a currently attesting record, otherwise \
        outside_measured_scope or not_measured. Pairwise contrasts, other level/fold \
        configurations and separate level-mean intervals have no inherited coverage. Reported \
        standard errors outside the measured contrast remain diagnostics.",
    theorem: "With T taking K declared levels and a valid adjustment set Z, the full-population \
        target standardizes every level over the whole complete-case population: the cross-fitted \
        score phi_k = m_k(Z) + 1{T = k}(Y - m_k(Z)) / e_k(Z), with e_k the multinomial-logit \
        generalized propensity and m_k the level-k outcome regression fitted on training folds, \
        has mean E[Y(k)] when either nuisance is consistent (Imbens 2000; Cattaneo 2010), so any \
        two levels contrast over the same population. The pairwise target is binary cross-fitted \
        AIPW on the rows with T in {a, b} and estimates E[Y(a) - Y(b) | T in {a, b}]. When the \
        effect varies with Z the two targets are different numbers; in the three-level simulation \
        E[Y(k) | z] = (0, 1, 3)_k + (1, 1, 2)_k z with multinomial logits (0, 0.4 + 0.8z, -0.3 - \
        0.6z) the full-population effect of level 2 against level 0 is exactly 3 and the pairwise \
        one is 3 + E[z | T in {0, 2}] about 2.60 by numerical integration. Causal identification \
        still depends on the declared adjustment set. A 95% normal interval is available only \
        when the full-population contrast construction is covered by a currently attesting \
        record; the pairwise target and separate level-mean intervals remain not_measured.",
    reference: "Imbens (2000) Biometrika 87:706; Cattaneo (2010) J. Econometrics 155:138; \
        Chernozhukov et al. (2018); \
        assurance/verification/provenance/estimate.generalized_propensity_aipw.toml",
    guarantee: "multi_level_treatment_contrast_with_stated_target_population_interval_at_exact_measured_full_population_scope",
    graph_class: "No graph is identified or checked: the caller owns that the declared adjustment \
        columns are a valid adjustment set for the multi-level treatment.",
    question: "Can the contrast between two levels of a multi-level observational treatment be \
        consumed with the population it speaks for stated, either the whole population \
        (generalized-propensity standardization) or the subpopulation at the two levels \
        (pairwise)?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_JOINT_CELLS_CALLER_LEARNERS,
    estimand: "mu_c = E[Y^do(T = c)] for each supported joint cell by cross-fitted AIPW, with \
        each cell's in-cell ESS, propensity range and clipped share, the normalization checks, \
        the ordering sensitivity and the aligned scores.",
    applies: "The complete-case rows as an empirical population; mu_c = E[Y^do(T=c)] for each \
        supported cell c averaged over the empirical adjustment-set distribution, as \
        estimate.factorized_joint_cells.",
    states: "Point-only, as every factorized joint-cell fit: no interval or covariance; \
        calibration is reported as not_measured and the run carries the calibration label of the \
        declared learners (learners=caller_factory:<digest>).",
    theorem: "The chain-rule factorized cross-fitted AIPW cell means of \
        estimate.factorized_joint_cells (docs/guides/joint-cells.md): P(T = c | Z) = prod_j \
        P(T_oj = c_oj | earlier components, Z) for every ordering, each binary conditional and \
        each per-cell outcome regression fitted out of fold by the caller's factories in place of \
        the library learners. With the library learners handed over as caller factories the route \
        reproduces the built-in declared-learner route; with other learners it evaluates the same \
        score on their predictions, which the library does not verify.",
    reference: "assurance/verification/provenance/estimate.joint_cells_caller_learners.toml",
    guarantee: "cross_fitted_point_only_per_cell_refusal_on_unverified_caller_learners",
    graph_class: "A caller-declared static adjustment set for a joint set-intervention on binary \
        components; the route takes no graph and does not certify the adjustment set (as \
        estimate.factorized_joint_cells).",
    question: "For a few jointly intervened binary treatment components under a declared \
        adjustment set, what is the mean outcome under each joint cell when the cell outcome \
        models and the factorized propensity conditionals are fitted by the caller's own learners?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_LATENT_CLASS_EFFECTS,
    estimand: "per-latent-class treatment effects and their mixture-weighted average",
    applies: "One row snapshot of a single population; class membership is latent and estimated \
        and the number of classes K is declared, never selected; rows per class and design \
        support bound estimability. Effects are per class and for the weighted mixture.",
    states: "Claim policy (calibration is not_measured): the supported claim is the POINT \
        per-class effects, weights and mixture-average effect. Class and mixture-average standard \
        errors and any bootstrap SE are reported diagnostics labelled calibration 'not_measured'; \
        no interval is produced and no coverage record is allocated (the registry accepts \
        coverage_records only for a calibrated claim). EM finds a local maximum from seeded \
        restarts, not a certified global one.",
    theorem: "A K-class Gaussian mixture of linear outcome models y = alpha_k + tau_k a + \
        x'beta_k + e_k, e_k ~ N(0, s_k^2), fitted by seeded multi-restart EM with a \
        non-decreasing likelihood. Classes are put in canonical order by (tau, alpha, weight); \
        the mixture-average effect is sum_k pi_k tau_k. Hand-derived anchor: class P (24 rows, y \
        = a + 0.5x + e) and class Q (16 rows, y = 20 - 2a - 0.5x + e) with noise points \
        {+0.5,-0.5,+0.25,-0.25} are so far apart that every responsibility is exactly 0 or 1, so \
        EM returns the within-class regressions: canonical order Q then P, tau = (-2, 1), weights \
        (0.4, 0.6), mixture-average effect -0.2, residual variance 0.15625. Treatment must be \
        declared as-if randomized within class given the covariates; a class below the minimum \
        weight, a degenerate or single-class fit, a constant treatment or outcome, or a \
        non-monotone likelihood refuses. A per-class effect is a mixture-model quantity, not an \
        individual treatment effect. This record grants no interval support.",
    reference: "Dempster, Laird and Rubin (1977), McLachlan and Peel (2000); \
        assurance/verification/provenance/estimate.latent_class_effects.toml",
    guarantee: "latent_class_effects_point_only_local_em_maximum_standard_errors_not_measured_diagnostics",
    graph_class: "Treatment is as-if randomized within each latent class given the measured \
        covariates; this is a declared premise, recorded as declared and never verified. No graph \
        is identified.",
    question: "Can per-class treatment effects of a K-class finite mixture of linear outcome \
        models be consumed under a checked semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_LATENT_CLASS_EFFECTS_BAYESIAN,
    estimand: "posterior mean of each class treatment coefficient",
    applies: "One row snapshot. Responsibilities are the weights of the class design.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "A normal posterior mean of each class effect from the weighted design the EM fit \
        already computed. The treatment coefficient is the first slope. The published numbers are \
        those posterior means. Draws are not an interval. A wide prior stays at the class effects \
        -2 and 1. A mapped coefficient prior, an external power prior, and a request for a \
        not_measured band refuse. Not calibrated. Not TemporalAdmg.",
    reference: "assurance/verification/provenance/estimate.latent_class_effects.bayesian.toml",
    guarantee: "latent_class_effect_posterior_mean_point_only",
    graph_class: "The same two-class mixture as the frequentist record. No new graph.",
    question: "Can the posterior mean of each latent class's treatment effect be consumed as a \
        point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_MATCHED_CASE_CONTROL_ODDS_RATIO,
    estimand: "theta = exp(beta), the conditional odds ratio of exposure between cases and \
        controls within matched sets, by conditional maximum likelihood.",
    applies: "The population the matched sets were drawn from, under outcome-dependent sampling; \
        the odds ratio is common across sets and invariant to the sampling. Absolute risks, risk \
        differences and risk ratios are not defined here: the case fraction is fixed by design \
        and no prevalence or selection information is taken.",
    states: "Conditional-likelihood odds ratio with an optional Wald interval on the log scale \
        from the observed information over the informative sets (level strictly between 0 and 1, \
        otherwise invalid_level). The interval relies on asymptotic conditions (informative sets \
        growing with bounded set size, a fixed beta, independent sets given the matching); it is \
        reported with its calibration annotation, not_measured here, and is not withheld. The \
        one-to-one case is checked against the closed form 1/b + 1/c. The information is used \
        inside the solver and is not reported as a standard error.",
    theorem: "Derived in-repo (docs/guides/matched-case-control.md). Under logit P(case | set i, \
        x) = alpha_i + beta x with unrestricted alpha_i, conditioning each set on (size n, cases \
        k, exposed total t) removes alpha_i: the exposed-case count A is noncentral \
        hypergeometric, P(A = a) proportional to C(k, a) C(n-k, t-a) e^(beta a). The conditional \
        log likelihood is strictly concave with score sum(a_i - E_i) and information sum V_i; \
        sets with no case, no control or one exposure value have a single possible A and \
        contribute zero. The MLE exists iff the exposed-case total lies strictly inside the sets \
        bounds. With 1:1 matching it is the discordant-pair ratio b/c (Breslow and Day, \
        Statistical Methods in Cancer Research Vol. 1, 1980: paper-inherited, not read here; the \
        closed form is re-derived and tested in-repo). Outcome-dependent sampling changes only \
        alpha_i, so beta is invariant to it.",
    reference: "docs/guides/matched-case-control.md",
    guarantee: "exact_conditional_likelihood_point_only",
    graph_class: "None: the cell takes no causal graph. It states a conditional association \
        parameter among declared matched sets; no confounding beyond the declared matching is \
        identified and none is claimed.",
    question: "From matched case-control sets sampled on the outcome, what is the conditional \
        odds ratio of a binary exposure, and which sets informed it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_OBSERVATIONAL_POLICY_VALUE,
    estimand: "mean outcome if every unit were given the action a declared or learned policy \
        picks from its covariates, with the value of each declared action given to everyone and \
        an optional paired reference comparison",
    applies: "The complete-case rows that are scored: all rows for a prespecified policy and \
        cross-fitted learning, the seeded held-out rows (stratified by treatment level) for a \
        held-out evaluation. Rows with a missing cell are dropped and counted.",
    states: "Claim policy (calibration is not_measured): the supported claim is the POINT \
        estimate. The influence-function standard error is a reported diagnostic labelled \
        calibration not_measured; no interval is produced and no coverage record is allocated. \
        Whole-route coverage designs are written as ignored tests in \
        crates/antecedent-estimate/tests/observational_effects_measurement.rs and measured at the \
        end of the release.",
    theorem: "With actions A in a declared support, covariates Z that make A conditionally \
        exchangeable, positive propensities e_a(Z), consistency and no interference, the value \
        V(pi) = E[Y(pi(Z))] of a policy pi fixed independently of the scored rows is identified, \
        and the cross-fitted doubly robust scores psi = m_pi(Z) + 1{A = pi(Z)}(Y - \
        m_pi(Z))/e_pi(Z) have mean V(pi) when either the per-action outcome regressions m_a or \
        the multinomial propensities e_a are consistent. For a policy learned on a held-out \
        learning part the same score on the independent scored rows is unbiased for the value of \
        the learned rule conditional on it; for a policy learned fold by fold on the other folds \
        each score uses a policy that never saw its row, so the mean is the value of the learning \
        procedure. A policy chosen on the scored rows has an upward-biased value, which the route \
        refuses. This record grants no causal or interval support.",
    reference: "Athey and Wager (2021) Econometrica 89:133; Dudik et al. (2014) Statistical \
        Science 29:485; Chernozhukov et al. (2018); \
        assurance/verification/provenance/estimate.observational_policy_value.toml",
    guarantee: "observational_policy_value_under_declared_support_and_evaluation_point_only_standard_error_not_measured",
    graph_class: "No graph is identified or checked: the caller owns that the declared adjustment \
        columns are a valid adjustment set for the treatment.",
    question: "Can the value of a treatment policy be estimated from observational data over a \
        declared treatment support, with the policy evaluated on rows independent of its \
        learning, or by cross-fitted learning when it is learned on the same data?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_OBSERVATIONAL_POLICY_VALUE_SUBSAMPLING,
    estimand: "Measure the cross-fitted value of an observational policy using its declared \
        subsample schedule.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Measure the cross-fitted value of an observational policy using its declared \
        subsample schedule.",
    reference: "assurance/verification/provenance/estimate.observational_policy_value.toml",
    guarantee: "estimate_observational_policy_value_subsampling",
    graph_class: "A checked binary-treatment policy graph with declared observed adjustment and \
        information sets.",
    question: "Measure the cross-fitted value of an observational policy using its declared \
        subsample schedule.",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_OBSERVATIONAL_SURVIVAL_EFFECT,
    estimand: "survival probability difference S_active(t*) - S_control(t*) and restricted mean \
        survival time difference through t*, at a caller-declared horizon, with arm-level \
        standardized values",
    applies: "All complete-case rows, standardized over the declared covariates; both arms must \
        have positive propensity and follow-up reaching the horizon. Rows with a missing cell are \
        dropped and counted.",
    states: "Claim policy (calibration is not_measured): the supported claim is the POINT \
        estimate. The influence-function standard error is a reported diagnostic labelled \
        calibration not_measured; no interval is produced and no coverage record is allocated. \
        Whole-route coverage designs are written as ignored tests in \
        crates/antecedent-estimate/tests/observational_effects_measurement.rs and measured at the \
        end of the release.",
    theorem: "With a binary treatment A, declared covariates Z that make A conditionally \
        exchangeable, positive propensities, and coarsening at random (the censoring hazard given \
        the arm and Z does not depend on the event time), the survival probability S_a(t*) = \
        E[S(t* | a, Z)] and the restricted mean R_a(t*) = integral_0^{t*} S_a(u) du are \
        identified. The cross-fitted scores psi_S = S(t*|a,Z) - 1{A = a}/e_a(Z) S(t*|a,Z) \
        integral_0^{t*} dM(u)/(S(u|a,Z) G(u-|a,Z)) and psi_R = R(a,Z) - 1{A = a}/e_a(Z) \
        integral_0^{t*} [integral_u^{t*} S(s|a,Z) ds] dM(u)/(S(u|a,Z) G(u-|a,Z)) have means \
        S_a(t*) and R_a(t*) when either the Cox event model, or the multinomial propensity and \
        the censoring model, are consistent (Westling et al. 2023). With no censoring psi_R \
        reduces to R + 1{A = a}/e_a (min(T, t*) - R), the doubly robust restricted-mean score, \
        and psi_S to the doubly robust indicator score. This record grants no causal or interval \
        support.",
    reference: "Westling et al. (2023) JASA; Chernozhukov et al. (2018); Robins and Rotnitzky \
        (1995) JASA 90:122; \
        assurance/verification/provenance/estimate.observational_survival_effect.toml",
    guarantee: "observational_survival_effect_at_declared_horizon_with_declared_censoring_assumption_point_only_standard_error_not_measured",
    graph_class: "No graph is identified or checked: the caller owns that the declared adjustment \
        columns are a valid adjustment set for the binary treatment.",
    question: "Can the effect of an observed binary treatment on a right-censored event time, as \
        a survival-probability difference and a restricted-mean-survival-time difference at a \
        declared horizon, be consumed with its censoring assumption and positivity stated?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_OUTCOME_NUISANCE_PRIOR,
    estimand: "theta = E[mu1(X) - mu0(X)], the average treatment effect over the observed \
        population, estimated by the cross-fitted AIPW score mean.",
    applies: "All observed complete-case rows; the untrimmed AllObserved mean ATE under IID \
        analytic inference. ATT/ATC, trimmed fits, predicate and custom-weight populations, \
        quantile and exceedance functionals, the partially linear score, whole-cluster \
        cross-fitting and bootstrap are refused. DRLearner and CausalForest take no prior.",
    states: "The normal interval estimate +/- 1.96 se_analytic of the influence-function standard \
        error is measured under a weak, an informative and a misspecified prior on both the DML \
        and the AIPW routes; coverage records for the exact constructions are earned by the \
        dml_outcome_prior_measurement groups. The prior-regularized fit keeps no score table, so \
        a retarget refuses score_table_unavailable.",
    theorem: "Under the Gaussian linear model with conjugate coefficient prior beta ~ N(m, \
        sigma^2 V0), the posterior mode on a fold's training rows of an arm is (X'WX + V0^-1)^-1 \
        (X'Wy + V0^-1 m); an absolute-scale prior is converted with the training rows' \
        unpenalized residual variance. The cross-fitted AIPW score psi = mu1 - mu0 + T(Y - mu1)/e \
        - (1 - T)(Y - mu0)/(1 - e) uses these out-of-fold mu_a, so the estimator is consistent \
        whenever the propensity e is, whatever the prior; the prior has fixed strength, so it \
        shapes efficiency only, and the influence-function standard error is that of the scores.",
    reference: "docs/guides/dml-scores.md",
    guarantee: "doubly_robust_point_with_prior_regularized_outcome_nuisance_and_measured_interval",
    graph_class: "Back-door adjustment DAG: the adjustment set of one identified AllObserved mean \
        ATE with binary treatment; a prior never upgrades identification.",
    question: "Can a fitted posterior regularize the outcome-regression nuisance of the \
        cross-fitted AIPW score, shaping efficiency while the doubly robust correction and the \
        influence-function interval keep their form and identification is untouched?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_PENALIZED_PROPENSITY_AIPW,
    estimand: "theta = E[mu1(X) - mu0(X)], the average treatment effect over the observed \
        population, estimated by the cross-fitted AIPW score mean.",
    applies: "All observed complete-case rows; the untrimmed AllObserved population only. Trimmed \
        fits, ATT/ATC, predicate and custom-weight populations, and non-mean functionals are \
        refused (a lasso there with selection_inference_not_supported).",
    states: "Two interval constructions on the cross-fitted scores, both conditional on the \
        stated remainder condition: the cross-fitted influence-function SE (se_analytic, iid \
        joint covariance, influence values and the retarget covariance as for the unpenalized \
        route) and, with bootstrap > 0, a refit bootstrap whose every replicate repeats the fold \
        plan, penalty (and lasso support) selection and nuisance fits, recorded per replicate. \
        The four ridge/lasso analytic/bootstrap 95% coverage records are measured and bind to the \
        facade key's exact nuisance label, grid, interval method, sample-size range and bootstrap \
        count; other coordinates are scope_not_assessed. A declared GLM-to-ridge/lasso fallback \
        re-runs the whole route with the destination and records the failed fit, but its distinct \
        calibration key has no coverage record, so its interval remains scope_not_assessed.",
    theorem: "Derived in-repo (docs/guides/penalized-aipw.md). With nuisances eta_k fit without \
        fold k (the penalty, and for a lasso the support, chosen on that complement), theta_hat - \
        theta0 = n^-1 sum psi(W; eta0) - theta0 plus a remainder; conditional on the complement \
        the held-out rows are independent of eta_k, which training-only tuning and selection \
        protect. The conditional-mean part of the remainder equals E[(e_hat - e0) ((mu1_hat - \
        mu1)/e_hat + (mu0_hat - mu0)/(1 - e_hat))], so under the remainder condition ||e_k - e0|| \
        ||mu_k - mu|| = o_p(n^-1/2) (assumed, not checked: ridge with a fixed grid when p = \
        o(n^1/2); lasso when s p log p = o(n) under compatibility) the influence-function \
        variance applies and its plug-in, the sample variance of the stored scores, is the \
        published SE; the refit bootstrap repeats the fold plan, penalty and support selection \
        and every nuisance fit on each resample and rests on the same condition. Neither recovers \
        a penalty bias that violates the condition. The point is the mean of the stored \
        out-of-fold scores exactly.",
    reference: "docs/guides/penalized-aipw.md",
    guarantee: "cross_fitted_aipw_scores_with_conditional_influence_and_refit_bootstrap_intervals",
    graph_class: "Back-door adjustment DAG: the adjustment set of one identified AllObserved mean \
        ATE with binary treatment; the route takes the identification the AIPW route already \
        holds and adds no graph class.",
    question: "With adjustment covariates and a propensity the plain logistic cannot fit \
        (separation, collinearity) or fits badly, what cross-fitted AIPW estimate and standard \
        error does an explicit ridge- or lasso-logistic propensity give, with the score table \
        kept for retargeting, and what does a failed GLM propensity fit fall back to?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_PENALIZED_PROPENSITY_AIPW_BAYESIAN,
    estimand: "posterior mean of the cross-fitted AIPW score contrast",
    applies: "The observed complete-case rows of that route.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal prior on the mean of the cross-fitted score contrast, with the \
        plug-in score variance. A wide scale stays at the score mean, which is the AIPW point. \
        The frequentist interval is not reused. No coverage is claimed.",
    reference: "assurance/verification/provenance/estimate.penalized_propensity_aipw.bayesian.toml",
    guarantee: "penalized_score_mean_posterior_point_only",
    graph_class: "The back-door adjustment DAG of the frequentist penalized AIPW route.",
    question: "Can the posterior mean of a penalized AIPW score contrast be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_QUADRATIC_DOSE,
    estimand: "Conditional quadratic mean level, derivative or named-dose contrast under \
        caller-attested randomized design.",
    applies: "One population and one row snapshot of independent (dose, outcome) rows; clustered, \
        serial or linked rows are outside the row. Support is judged per requested dose.",
    states: "Zero smoothing bias is a declared exact-quadratic model premise, and the interval \
        claim holds only under it. The pointwise 95% HC0 normal intervals of the level, the \
        derivative and the covariance-aware contrast are three distinct claims, each with a \
        measured coverage record on randomized independent rows: Uniform[0, 4] dose, unit \
        Gaussian errors, fixed bandwidth 0.6, 250 to 1,000 rows, evaluated at dose 2 and for the \
        contrast from 1 to 3. Fewer rows, other levels, heteroskedastic or dependent rows, a \
        bandwidth chosen from the data and a mean that is not exactly quadratic are outside the \
        claim. The result itself still labels its calibration not_measured: the record is the \
        unit, and nothing at run time checks the row count or the premise beyond the caller's \
        declaration. A simultaneous band remains an unimplemented adjacent method.",
    theorem: "Caller attests randomized IID dose rows and E[Y|D]=beta0+beta1 D+beta2 D^2. For any \
        admissible fixed Gaussian bandwidth and full-rank local quadratic design, weighted least \
        squares reproduces the conditional mean polynomial and its derivative exactly in \
        conditional expectation. Contrasts inherit this zero smoothing bias. This is a structural \
        mean-model assumption, not authenticated by residuals or by a successful fit. With the \
        smoothing bias zero under that premise, the pointwise interval is the estimate plus or \
        minus the normal quantile times the HC0 residual sandwich standard error of the linear \
        smoother (the contrast uses the shared-row influence covariance); its repeated-sampling \
        coverage is measured at the level, the derivative and a two-dose contrast, not derived. \
        Under any other mean function the interval leaves the smoothing bias out and is outside \
        this record.",
    reference: "assurance/verification/provenance/estimate.quadratic_dose.toml; \
        assurance/verification/conformance/transport/quadratic_dose/README.md",
    guarantee: "declared_exact_quadratic_mean_zero_smoothing_bias_pointwise_95_interval_measured_from_250_rows",
    graph_class: "A randomized dose, attested by the caller: the dose is independent of the \
        potential-outcome process, so no adjustment is needed. An observational dose is refused \
        (dose_grid.graph_not_certified); this row does not adjust and re-derives no graph.",
    question: "What is the randomized-dose level, derivative or contrast under a declared exact \
        quadratic conditional mean, with zero smoothing bias at fixed bandwidth, and what \
        pointwise 95% interval surrounds it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_QUADRATIC_DOSE_BAYESIAN,
    estimand: "posterior mean of the local quadratic level and derivative",
    applies: "The observed dose sample at one evaluation point.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal priors on the local linear and quadratic coefficients, intercept \
        unpenalized, plug-in weighted residual variance. On a line the wide-prior level and \
        derivative stay at the line. A mapped prior, an external power prior, and a not_measured \
        band refuse.",
    reference: "assurance/verification/provenance/estimate.quadratic_dose.bayesian.toml",
    guarantee: "local_quadratic_posterior_mean_point_only",
    graph_class: "No graph is identified.",
    question: "Can the posterior mean of a local quadratic dose response be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_RANDOMIZED_MISSING_OUTCOMES,
    estimand: "arm-wise mean outcomes and their contrast among all assigned participants, or the \
        change-score contrast of the retained units, or the lagged regression effect on intact \
        windows, under the declared missing-data policy",
    applies: "Inverse-probability weighting speaks for the whole randomized population including \
        non-responders. Complete case, balanced panel and available case speak for the retained \
        rows and for the full population only under the stated assumption; the retained rows are \
        always counted and identified by a digest.",
    states: "This declaration and point-route record owns missingness assumptions and row \
        accounting. Complete-case MCAR and responder-weighted MAR normal endpoint constructions \
        have their own collected records under estimate.uncertainty, with exact scope and current \
        attestation required. These records do not support other missingness assumptions, \
        arbitrary variance fields or the policy declaration helper as an interval producer.",
    theorem: "In a two-arm randomized trial with outcome Y, arm A, baseline covariates X and \
        response indicator R, if P(R = 1 | A, X, Y(a)) = pi_a(X) > 0 (missing at random given arm \
        and the declared covariates) then within arm a the Hajek ratio sum_i R_i Y_i / pi_a(X_i) \
        over sum_i R_i / pi_a(X_i) estimates E[Y(a)] consistently, since E[R Y / pi_a(X) | A = a] \
        = E[Y(a)] and E[R / pi_a(X) | A = a] = 1 (Robins, Rotnitzky and Zhao 1994). With pi_a \
        fitted by logistic regression the estimator is an M-estimator in (mu_a, theta_a) and its \
        influence function is phi_i = (R_i (Y_i - mu_a) / pi_i - h' I^{-1} s_i) / mean(R / pi), \
        with score s_i = (R_i - pi_i) x_i, information I = mean(pi (1 - pi) x x') and h = mean(R \
        (Y - mu)(1 - pi) / pi x), so the variance of mu_a is estimated by sum(phi^2) / (n_a (n_a \
        - 1)) with every assigned participant in the denominator. With X empty and pi_a constant \
        this reduces to the responder mean, which needs outcomes missing completely at random \
        within arm. A panel restricted to units observed in every period, or a contrast \
        restricted to units observed in its own two periods, estimates the same change-score \
        contrast when a unit's chance of being observed is independent of its outcome change \
        within cohort; a lag window that reads a missing time point carries no information about \
        the regression of the outcome on its lagged regressors, so the regression on intact \
        windows at their own times is consistent when missingness is independent of the outcome \
        innovation given the regressors; NOTEARS on complete rows learns the structure of the \
        complete-row distribution.",
    reference: "Robins, Rotnitzky and Zhao (1994) JASA 89:846; Seaman and White (2013) Stat. \
        Methods Med. Res. 22:278; Callaway and Sant'Anna (2021) J. Econometrics 225:200; \
        assurance/verification/provenance/estimate.randomized_missing_outcomes.toml",
    guarantee: "declared_missing_data_policy_with_stated_assumption_and_row_accounting_point_only_variance_not_measured",
    graph_class: "No graph is identified or checked for the randomized and panel designs; the \
        caller owns the declared observation covariates and, for temporal estimation, the lagged \
        graph.",
    question: "Can the intention-to-treat contrast of a randomized trial, a panel \
        difference-in-differences, a lagged temporal effect or a NOTEARS graph be consumed when \
        some values are missing, with the policy that handled them, the assumption it needs and \
        the rows it dropped or reweighted stated?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_RANDOMIZED_QUANTILE,
    estimand: "tau-quantile of the treated outcome law minus the tau-quantile of the control \
        outcome law.",
    applies: "The finite rows are an iid draw from the population the randomized trial speaks \
        for; the effect is the difference of the arm quantiles of that population.",
    states: "The interval is the first-order normal interval and is annotated with calibration \
        status; the whole-method coverage design is the randomized_quantile_interval_measurement \
        test and its record is owed to the calibration measurement, so the annotation is \
        not_measured until it exists. Calibration annotates and never withholds the interval.",
    theorem: "With an empty adjustment set and a binary treatment independent of the potential \
        outcomes, each arm's distribution function is estimated by its empirical distribution \
        function on a strictly increasing grid and the quantile at level tau by piecewise-linear \
        inversion; the quantile treatment effect is the difference of the arm quantiles. Its \
        influence function is minus the arm distribution-function influence over the local \
        finite-difference density, so the standard error is the iid standard error of the row \
        difference of the two quantile influences and the interval is the normal interval around \
        the difference. Inference conditions on the grid; grid selection and interpolation bias \
        are excluded.",
    reference: "assurance/verification/provenance/estimate.randomized_quantile.toml",
    guarantee: "first_order_normal_interval_of_the_quantile_treatment_effect_of_a_randomized_two_arm_trial",
    graph_class: "A supplied or accepted Dag with the treatment and outcome and an empty \
        adjustment set; a confounded treatment is refused and answered by the cross-fitted \
        quantile route.",
    question: "What is the effect of an unconfounded randomized binary treatment on a quantile of \
        the outcome, and how uncertain is it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_RECIPE_LOGISTIC_STANDARDIZATION,
    estimand: "Logistic plug-in contrast under the declared covariate standardization.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Logistic plug-in contrast under the declared covariate standardization.",
    reference: "assurance/verification/provenance/estimate.recipe_logistic_standardization.toml",
    guarantee: "estimate_recipe_logistic_standardization",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Logistic plug-in contrast under the declared covariate standardization.",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_SAMPLING_WEIGHTS,
    estimand: "average treatment effect (or intention-to-treat, or panel change contrast) in the \
        weighted population the declared sampling weights represent",
    applies: "The weighted population the declared weights represent, never the sampled units: \
        with informative sampling the two differ. A target-population declaration multiplies the \
        sampling weights row by row, so its law is reweighted within the weighted population. \
        Weights belong to the original rows; a row dropped as incomplete or outside the \
        population takes its weight with it. The sum of the weights is never read as a population \
        size and no finite-population correction is made.",
    states: "This record owns weighted point estimates, declared populations, raw variance \
        diagnostics and input validation. Exact collected normal endpoint constructions are owned \
        by estimate.uncertainty and require their own currently attesting records; this helper \
        record grants no blanket interval support. Changed Student and explicit Gaussian \
        population-score methods require distinct method identities and formal evidence. Not \
        measured targets, nuisance settings and temporal constructions remain diagnostics.",
    theorem: "With rows i = 1..n carrying sampling weights s_i >= 0 (inverse inclusion \
        probabilities) the weighted-population mean functional is sum s_i phi_i / sum s_i, and \
        each route estimates its effect as the root of the s-weighted estimating equation: \
        weighted least squares (sum s_i x_i (y_i - x_i'b) = 0), a weighted logistic propensity \
        (sum s_i x_i (t_i - e_i) = 0) composed with Hajek means whose row weights carry s_i, \
        weighted arm means of a randomized trial with row weight s_i / P(arm_i), weighted group \
        means of subject change scores, and weighted least squares on lag windows. Under the \
        with-replacement design the Taylor linearization has per-unit contributions u_i = s_i * \
        d(estimator)/d(mass_i), so the variance is the sum of squared u_i (summed within a \
        declared cluster before squaring, with the G/(G-1) factor; Binder 1983; Lumley and Scott \
        2017). The estimates and standard errors depend on the weights only through their ratios, \
        rows of weight zero contribute nothing, and the Kish size (sum s)^2 / sum s^2 states the \
        information the unequal weights leave. When the effect varies with the covariates and \
        inclusion depends on them, the weighted and unweighted estimands differ: in the tested \
        super-population (unit effect 1 + z/2, inclusion probability rising with z) the \
        population effect is exactly 1 and the unweighted estimators of the same routes estimate \
        about 1.3.",
    reference: "Binder (1983) Int. Stat. Rev. 51:279; Lumley and Scott (2017) Stat. Sci. 32:265; \
        Solon, Haider and Wooldridge (2015) J. Human Resources 50:301; Ridgeway et al. (2015) J. \
        Causal Inference 3:237; assurance/verification/provenance/estimate.sampling_weights.toml",
    guarantee: "weighted_population_effect_with_with_replacement_linearized_standard_error_point_only_interval_not_measured",
    graph_class: "No graph is identified or checked beyond what each route already requires: the \
        caller owns that the declared adjustment columns are a valid adjustment set, that a \
        randomized assignment mechanism is as declared and that parallel untreated trends hold \
        for a panel.",
    question: "Can an effect be estimated in the population that declared sampling weights \
        represent, with the estimand, the normalization, the uncertainty construction and the \
        effective sample size stated, for the linear, propensity, augmented, matching, \
        randomized-trial, panel difference-in-differences and temporal routes?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_TRAJECTORY_SURVIVAL,
    estimand: "Active minus control horizon survival and unit-period restricted mean under the \
        supplied weights.",
    applies: "Independent subjects with aligned discrete-time treatment, event, at-risk and \
        weight trajectories.",
    states: "The pointwise 95% percentile intervals condition on the supplied treatment and \
        censoring weights. Repeated-sampling calibration is owed.",
    theorem: "The weighted product-limit multiplies the period survivor shares among subjects who \
        follow each regime. Each period's weight is the product of supplied censoring factors and \
        inverse observed treatment probabilities along the history. Whole-subject resampling \
        preserves the joint trajectory and yields conditional percentile intervals.",
    reference: "assurance/verification/provenance/estimate.trajectory_survival.toml",
    guarantee: "supplied_weight_trajectory_product_limit_conditional_percentile_interval",
    graph_class: "Caller-supplied longitudinal adjustment and positivity premises. No graph is \
        derived.",
    question: "What is the weighted survival and restricted-mean difference between two \
        prescribed treatment trajectories, and what variation does resampling whole subjects \
        imply when their supplied weights are retained?",
    closed_question: "Current scientific evidence is owed for the exact Rust product.",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_VECTOR_TREATMENT,
    estimand: "joint treatment coefficients b of one shared-adjustment regression and declared \
        linear contrasts of them",
    applies: "One row snapshot and one shared adjustment set bind every treatment; a treatment \
        declaring a different snapshot, adjustment set or row count refuses. Population, regime \
        and horizon remain the caller's declared estimand context.",
    states: "Claim policy (calibration is not_measured): the supported claim is the POINT \
        coefficients and contrast estimates. Every standard error, covariance entry, Wald \
        statistic, raw and Holm p-value is a reported diagnostic labelled calibration \
        'not_measured'; its coverage, Type I error and power are not collected and no coverage \
        record is allocated (the registry accepts coverage_records only for a calibrated claim).",
    theorem: "One ordinary-least-squares regression y = b0 + A g + T b + e over k >= 2 treatment \
        columns T with ONE shared adjustment block A and ONE row snapshot. The reported vector is \
        b in the declared order, with the full k x k covariance V taken from the (X'X)^-1 block \
        (model-based sigma^2 (X'X)^-1 with sigma^2 = RSS/(n-p), or the HC0 to HC3 sandwiches), a \
        declared contrast w has variance w'Vw using the off-diagonals, the joint Wald statistic \
        tests that every treatment coefficient is zero, and raw contrast p-values get a Holm \
        step-down adjustment across the declared family. Hand-derived anchor: n = 6, t1 = \
        [1,0,1,0,0,1], t2 = [1,1,1,0,0,0], y = [3,2,5,1,0,4] give b = (2.75, 0.75), RSS = 3.25 \
        and a treatment covariance (3.25/36) [[9,-3],[-3,9]]; the contrast b1 - b2 = 2 has \
        variance 24 s against the naive independent 18 s (s = 3.25/36). A treatment that declares \
        a different adjustment set, row snapshot or row count, a constant or collinear treatment, \
        or a rank-deficient adjustment block refuses. This record grants no causal or interval \
        support: it is a regression-coefficient estimate, not an identification statement.",
    reference: "White (1980) and MacKinnon and White (1985) for the sandwich covariances, Wald \
        (1943), Holm (1979); assurance/verification/provenance/estimate.vector_treatment.toml",
    guarantee: "joint_ols_treatment_coefficients_with_full_covariance_point_only_standard_errors_and_p_values_not_measured_diagnostics",
    graph_class: "No graph is identified or checked: the caller owns that the shared adjustment \
        set is valid for every treatment. The route reports regression coefficients of the \
        declared design.",
    question: "Can the joint coefficients of several treatments estimated together on one \
        adjustment set and one row snapshot be consumed with their full covariance under a \
        checked semantic contract?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_VECTOR_TREATMENT_BAYESIAN,
    estimand: "posterior mean of the joint treatment coefficients",
    applies: "One row snapshot and one shared adjustment set, as the frequentist joint fit.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Independent normal priors on every non-intercept column of the joint treatment \
        regression, with the ordinary-least-squares residual variance plugged in. The published \
        coefficients are the ridge posterior mean. A wide prior stays at the hand-solved pin \
        (2.75, 0.75). A mapped coefficient prior, an external power prior, and a request for a \
        not_measured band refuse. No interval is produced.",
    reference: "assurance/verification/provenance/estimate.vector_treatment.bayesian.toml",
    guarantee: "joint_coefficient_posterior_mean_point_only",
    graph_class: "No graph is identified. The caller owns the shared adjustment set.",
    question: "Can the posterior mean of the joint treatment coefficients be consumed without \
        treating draws as an interval?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_WEIGHTED_TARGET_EFFECT,
    estimand: "theta_Q = E_Q[mu_1(X) - mu_0(X)] with Q the declared weighted target, as a point \
        with the influence-function standard error.",
    applies: "A target declared as a weighting of the analysed rows: explicit per-row weights, or \
        a declared kernel (gaussian, epanechnikov or tricube, with its bandwidth) over the scaled \
        distance of declared covariates to a declared centre. The target is a reweighting of the \
        source rows, so it differs from them only through the declared covariates; a target \
        needing rows the source lacks is refused by the overlap check. Tag-defined targets keep \
        their own path.",
    states: "The interval is the cross-fitted influence-function Wald interval of the weighted \
        score contrast under fixed declared weights (the single-claim retarget contract); \
        selection of the weights or their estimation from the data is excluded. Its 95% coverage \
        across kernel bandwidths and overlap levels is wired to \
        crates/antecedent/tests/weighted_target_effect_measurement.rs (registered in \
        assurance/measurement/measurement_groups.toml) and, for the structure-posterior mixture, \
        to crates/antecedent/tests/graph_posterior_weighted_target_measurement.rs, and is not yet \
        measured, so the interval carries calibration not_measured until the record exists. A \
        weighting without support, below the Kish ESS floor of 20 effective rows or the declared \
        ESS fraction, or failing the per-arm weighted overlap gate is refused with a next \
        attempt, never reported with an interval.",
    theorem: "Derived in-repo (docs/guides/transport/weighted-target-population.md). With target \
        weights w = w(X) a function of the certified adjustment covariates, the effect for the \
        target is E_Q[tau(X)] = E[w(X) tau(X)] / E[w(X)], tau(X) = mu_1(X) - mu_0(X); the \
        cross-fitted AIPW score contrast phi is an unbiased score for tau, so theta = sum_r w_r \
        phi_r / sum_r w_r estimates it, with the weighted influence variance of the \
        batch-retarget theorem. The weights must depend only on the certified adjustment set \
        (never the treatment or its descendants), which the engine checks from the declared \
        depends_on. Validity needs iid rows, fixed declared weights, positivity of the weighted \
        target on both arms and nuisance convergence; weight-estimation uncertainty and a target \
        outside the source support are excluded and refused.",
    reference: "docs/guides/transport/weighted-target-population.md",
    guarantee: "plug_in_weighted_influence_interval_with_overlap_gate",
    graph_class: "The back-door adjustment DAG or ADMG of the AverageEffect AIPW (or \
        propensity-weighting) study; the weighted target adds no graph class and takes the \
        study's identification as prepared.",
    question: "For a target population given as row weights or as a kernel neighbourhood over a \
        covariate distance (not a population tag), what is the average effect for that \
        population, how much of the analysed rows does the target actually rest on, and when must \
        the answer be refused?",
}

crate::support::statement! {
    operation: crate::support::units_generated::GCM_PREPARED_POLICY_VALUE,
    estimand: "Monte Carlo policy outcome mean under the retained compiled policy and model \
        binding.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Monte Carlo policy outcome mean under the retained compiled policy and model \
        binding.",
    reference: "assurance/verification/provenance/gcm.prepared_policy_value.toml",
    guarantee: "gcm_prepared_policy_value",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Monte Carlo policy outcome mean under the retained compiled policy and model \
        binding.",
}

crate::support::statement! {
    operation: crate::support::units_generated::IDENTIFY_MIXED_SOURCE_PROOF_SEARCH,
    estimand: "Target interventional distribution P(outcomes | do(treatments)) of the target \
        population.",
    applies: "Every catalog entry names its study, population, selection/sampling context and \
        snapshot. The generic search uses only target-population, whole-population studies; \
        regimes of other populations, selected samples, model artifacts, conditioned projections, \
        unavailable evidence and value-restricted (per-level) experiments are excluded and listed \
        with their reason. Other populations are the business of the theorem-scoped z/mz routes \
        that run first.",
    states: "Exact laws only; no interval, no counted-law plug-in (prepare_empirical refuses with \
        not_supported). The estimator_grid_not_measured status is never used. Completeness is \
        measured only on the single-study reference (complete ID on one observational study of \
        the whole joint, generic rule search alone): sound, and identifies 97.4% or more of \
        ID-identifiable queries on at most 5-node ADMGs (see theorem); no multi-study \
        completeness figure exists because no complete oracle for several studies (generalized \
        ID) is implemented.",
    theorem: "Bounded do-calculus (rules 1-3) and probability-rule (marginalize, condition, \
        product) forward chaining over an explicit set of input distributions (do-search style), \
        theorem-scoped sID, z, mz and (for unrestricted declared sources) meta routes first, each \
        candidate replayed by an independent proof checker. The frozen rule set \
        mixed_source_proof_rules.v1 contains the two deletion rules and the checker accepts them, \
        but the search does not attempt them: they cannot add a quantity within this rule set \
        (measured over 1479 random closures, none did). Sound; incomplete under the frozen rule \
        set and the bound: identifies 100% of ID-identifiable single-study queries on 3-node \
        ADMGs (612/612, every ADMG), 99.9993% on 4-node (142,826/142,827, every ADMG) and 97.4% \
        on 5-node (16,238/16,676, seeded sample), never identifying a query complete ID refutes \
        (230,468 queries). These figures describe the benchmark under its original search budget \
        and rule widths. Live search widens the intervention and move sets within the caller’s \
        budget.",
    reference: "https://www.jstatsoft.org/article/view/v099i05",
    guarantee: "sound_incomplete",
    graph_class: "Finite discrete ADMG over observed variables (the generic search encodes up to \
        63 in its variable mask); inputs are the target population's whole-population, available, \
        measured, unconditioned joint laws of catalog regimes (observational, or experimental \
        families that supply every level of their intervention set). A regime restricted to named \
        levels is excluded as restricted_levels: the search states identification for every level \
        of the treatments.",
    question: "Can complementary distributions from different studies of one population identify \
        a query that no named theorem route covers, and which leaf is missing when they cannot?",
}

crate::support::statement! {
    operation: crate::support::units_generated::IDENTIFY_PATIENT_SURROGATE,
    estimand: "P(Y(1)>Y(0) | S(1)>S(0)) for a positive monotone surrogate-improver stratum.",
    applies: "The same declared patient population under the two fixed treatment interventions. \
        Exact arm masses describe population laws, while finite randomized patient records supply \
        empirical plug-in frequencies.",
    states: "The exact population interval is an identified set. Plug-in sample endpoints are \
        descriptive and carry no sampling coverage or population-decision authority.",
    theorem: "For consistency, positive randomized exchangeability, complete joint endpoint \
        follow-up and monotone binary surrogate response, the observed joint arm margins fix the \
        mass d of the surrogate-improver stratum. The joint cell for terminal benefit and \
        surrogate improvement has sharp extrema max(0, r00+c11-1) and min(r00,c11,d). Divide \
        those extrema by d when it is positive.",
    reference: "assurance/verification/provenance/identify.patient_surrogate.toml",
    guarantee: "sharp_binary_principal_surrogate_identification_under_monotonicity",
    graph_class: "Parallel individually randomized trial with complete joint observations of the \
        ordered endpoints.",
    question: "What probability of terminal benefit is compatible with a randomized trial among \
        patients whose binary surrogate would improve with treatment?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_CONTINUOUS_OUTCOME_ERROR,
    estimand: "Return the ordinary slope for declared additive error in the outcome under a \
        linear link.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Return the ordinary slope for declared additive error in the outcome under a linear \
        link.",
    reference: "assurance/verification/provenance/measurement.continuous_outcome_error.toml",
    guarantee: "measurement_continuous_outcome_error",
    graph_class: "Continuous nondifferential additive outcome error with a linear outcome model.",
    question: "Return the ordinary slope for declared additive error in the outcome under a \
        linear link.",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_CONTINUOUS_REGRESSION_CALIBRATION,
    estimand: "Correct the coefficient of interest by replacing a treatment or covariate measured \
        with classical additive error with its calibrated conditional expectation.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Correct the coefficient of interest by replacing a treatment or covariate measured \
        with classical additive error with its calibrated conditional expectation.",
    reference: "assurance/verification/provenance/measurement.continuous_regression_calibration.toml",
    guarantee: "measurement_continuous_regression_calibration",
    graph_class: "Declared classical or replicate-identified continuous error with a linear or \
        logistic outcome model.",
    question: "Correct the coefficient of interest by replacing a treatment or covariate measured \
        with classical additive error with its calibrated conditional expectation.",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_CONTINUOUS_SIMEX,
    estimand: "Estimate the continuous-error coefficient by fitting at multiple added error \
        levels and extrapolating to the declared zero-error limit.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Estimate the continuous-error coefficient by fitting at multiple added error levels \
        and extrapolating to the declared zero-error limit.",
    reference: "assurance/verification/provenance/measurement.continuous_simex.toml",
    guarantee: "measurement_continuous_simex",
    graph_class: "Declared classical or replicate-identified continuous regressor error and a \
        declared SIMEX extrapolant.",
    question: "Estimate the continuous-error coefficient by fitting at multiple added error \
        levels and extrapolating to the declared zero-error limit.",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_MEASURED_EXPOSURE_STRUCTURE_EFFECT,
    estimand: "Run the declared study with the pooled structure posterior on each completed \
        exposure table and combine the results using Rubin pooling.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Run the declared study with the pooled structure posterior on each completed \
        exposure table and combine the results using Rubin pooling.",
    reference: "assurance/verification/provenance/measurement.measured_exposure_structure_effect.toml",
    guarantee: "measurement_measured_exposure_structure_effect",
    graph_class: "A retained measured-exposure imputation problem, a declared structure search \
        and per-table effect procedure.",
    question: "Run the declared study with the pooled structure posterior on each completed \
        exposure table and combine the results using Rubin pooling.",
}

crate::support::statement! {
    operation: crate::support::units_generated::MNAR_FIXED_SHIFT_COMPILED_CANDIDATE,
    estimand: "Model-conditional average effect at treated-arm missing-pattern shift one.",
    applies: "The caller-declared population and independent randomized-arm sampling premise.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Declared independent randomized arms and a fixed treated-arm missing-pattern shift \
        yield a model-conditional point construction. The declared sampling and missingness \
        assumptions are untested.",
    reference: "assurance/verification/provenance/mnar_fixed_shift.compiled_candidate.toml",
    guarantee: "compiled_candidate_point_and_interval_with_calibration_annotation",
    graph_class: "Design-based; no graph is inferred from the rows.",
    question: "Can a fixed-shift MNAR computation be compiled and replayed from its original \
        source?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREDICTIVE_ASSESSMENT_CALIBRATION_DIAGNOSTICS,
    estimand: "PIT histogram, reliability table, empirical interval coverage and sharpness of \
        each predictor",
    applies: "The diagnostics describe the assessed observations only; they say nothing about \
        other populations or horizons.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Probabilistic calibration is uniformity of the probability integral transform F(Y) \
        of the realized outcome under its predictive law (Dawid 1984; Gneiting, Balabdaoui and \
        Raftery 2007). For discrete and ensemble laws the transform is the interval [F(y-), F(y)] \
        and the histogram spreads each case's unit mass over it (the non-randomized PIT of Czado, \
        Gneiting and Held 2009), so no randomness enters. Reliability is binned forecast \
        probability against observed frequency of a binary event; coverage is the fraction of \
        outcomes inside the central prediction interval at a declared level; sharpness is the \
        mean predictive standard deviation and mean interval width. These describe how a law \
        behaved on these observations. No coordinate of this route has measured calibration, so \
        every output is labelled diagnostic with calibration not_measured; no test, significance \
        level or guarantee is attached.",
    reference: "assurance/verification/provenance/predictive_assessment.calibration_diagnostics.toml",
    guarantee: "labelled_not_measured_diagnostics_no_calibration_guarantee_no_interval",
    graph_class: "No graph. Predictive laws and realized observations; the assessment is \
        model-independent.",
    question: "How did a predictive law behave on the realized observations: is its PIT uniform, \
        are its forecasts reliable, do its prediction intervals cover at their level, and how \
        sharp is it?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREDICTIVE_ASSESSMENT_DISTRIBUTION_DRIFT,
    estimand: "KS distance and population stability index of the PIT between two windows",
    applies: "The two windows are declared by the caller; the route compares them and does not \
        choose them.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "A separate labelled route that compares the PIT values of two windows: the \
        two-sample Kolmogorov-Smirnov distance sup |F_a - F_b| of the mid-PIT values and the \
        population stability index sum (p_b - p_a) ln(p_b/p_a) of their equal-width histograms \
        with a half-count pseudocount per bin. It says whether the distribution of the law's \
        probabilistic errors moved, not by how much a decision should change. The PSI is an \
        industry convention with no introducing paper; no significance level, p-value or \
        threshold is attached, and no calibration is measured.",
    reference: "assurance/verification/provenance/predictive_assessment.distribution_drift.toml",
    guarantee: "labelled_not_measured_drift_diagnostic_no_significance_level",
    graph_class: "No graph. Predictive laws and realized observations; the assessment is \
        model-independent.",
    question: "Did the distribution of a law's probabilistic errors move between two windows of \
        the assessed observations?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREDICTIVE_ASSESSMENT_PROPER_SCORES,
    estimand: "mean log score, CRPS, Brier score and energy score of each predictor over the \
        assessed observations",
    applies: "The population is the one the observations and the laws declare; a law and the \
        observations naming different quantity, horizon, population or units are refused, never \
        converted.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Strictly proper scoring rules (Gneiting and Raftery 2007; Brier 1950; Matheson and \
        Winkler 1976): a loss S(F, y) is proper when the true law minimizes E S(F, Y) and \
        strictly proper when it is the unique minimizer. The log score -ln p(y), the CRPS \
        integral of (F(t) - 1{t >= y})^2, the Brier score sum_k (p_k - 1{y = k})^2 and the energy \
        score E|X - y| - E|X - X'|/2 are strictly proper on the laws they are defined for. Closed \
        forms used as oracles: the Gaussian CRPS sigma (z (2 Phi(z) - 1) + 2 phi(z) - \
        1/sqrt(pi)); the Bernoulli Brier (p - y)^2, equal to its CRPS; the exact finite-law CRPS \
        as a sum of non-negative terms between breakpoints. A sample is scored as the empirical \
        law it is (proper for that law); the fair ensemble form (Ferro 2014) is offered as an \
        estimator of the generating law's CRPS and is not proper for the empirical law. Scores \
        are means over cases formed in a canonical case order. The result is a point value: no \
        interval or calibration is claimed, and exact finite-law expected scores have no sampling \
        interval.",
    reference: "assurance/verification/provenance/predictive_assessment.proper_scores.toml",
    guarantee: "exact_closed_form_or_finite_law_scores_point_only_no_interval",
    graph_class: "No graph. Predictive laws and realized observations; the assessment is \
        model-independent.",
    question: "What do the log score, the CRPS, the Brier score and the energy score of a \
        predictive law say about realized observations, with exact values for known laws and a \
        recomputing consumer?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREDICTIVE_ASSESSMENT_SCORE_DIFFERENCES,
    estimand: "mean paired score difference between named predictors and its dependence-aware \
        standard error",
    applies: "Cases are the realized observations common to both predictors; a predictor missing \
        a case is refused, never imputed.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "For predictors A and B scored on the same cases, the object of interest is the mean \
        of the per-case differences d_i = S_A,i - S_B,i; its variance is formed from the \
        differences (the predictors' errors share the observations and are correlated), not from \
        the two predictors' separate variances. The standard error uses the declared dependence: \
        iid s^2/n; serial the Bartlett-kernel long-run variance with the declared truncation lag \
        (Newey and West 1987), the Diebold-Mariano (1995) statistic with a positive semidefinite \
        kernel; cluster the cluster-robust variance G/(G-1) sum_g (S_g - n_g mean)^2/n^2. \
        Independence is never a default: an iid declaration is refused for rolling-origin and \
        blocked designs, a truncation lag shorter than horizon minus one is refused, one cluster \
        has no variance, and with no declaration the standard error is withheld. The statistic is \
        a labelled diagnostic: no p-value, interval or coverage statement is made.",
    reference: "assurance/verification/provenance/predictive_assessment.score_differences.toml",
    guarantee: "paired_difference_with_declared_dependence_standard_error_diagnostic_no_interval",
    graph_class: "No graph. Predictive laws and realized observations; the assessment is \
        model-independent.",
    question: "Does one named predictor score better than another on the same realized \
        observations, with the dependence from the shared observations and the cases stated and \
        not assumed independent?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREDICTIVE_ASSESSMENT_SCORE_INTERVAL,
    estimand: "The expected score of one predictor's fixed law (or the expected difference of two \
        predictors' scores) under the declared sampling design, as a 95% Student-t interval.",
    applies: "Not applicable.",
    states: "Measured against closed-form expected scores of fixed Gaussian forecasts: iid \
        outcomes (400 to 1600 cases), clusters of five (800 to 3200 cases) and a stationary AR(1) \
        series with phi 0.5 (1600 to 6400 cases, Bartlett lag floor(n^(1/3)), Student-t with \
        n/(L+1)-1 degrees of freedom). The serial CRPS mean interval was measured as a named \
        boundary and is not supported; a heavy-tailed truth (Student-t with 3 degrees of freedom) \
        is a named boundary of the iid log score. Any other design, law family, score, level or \
        number of cases resolves to no record and refuses.",
    theorem: "Adjacent variant of the proper_scores, score_differences and \
        calibration_diagnostics records. The report states point scores, paired differences and a \
        labelled Diebold-Mariano style statistic and carries no interval. The interval of one \
        predictor's expected score (or of the expected difference of two) is a different, scoped \
        statement: for a fixed law that was verified held out of the cases (or never fitted), a \
        declared dependence (iid, serial with its truncation lag, or cluster) makes the mean case \
        score a mean with a variance, and its Student-t interval is published only where a \
        current attesting coverage record measured that construction at the design, score, law \
        family, level and number of cases; the record is resolved from the shipped coverage \
        table, never declared by a caller. The interval is about the expected score under the \
        declared sampling design, not about the assessed cases alone, and is not causal validity. \
        An unscoped request (no predictor, score or level), an in-sample or unverified predictor, \
        an undeclared dependence and any design outside a measured record are refused with a \
        typed reason; exact finite-law scoring supplies no sampling interval at all.",
    reference: "assurance/verification/provenance/predictive_assessment.score_interval.toml",
    guarantee: "expected_score_interval_resolved_from_current_coverage_record_unscoped_and_not_measured_requests_refused",
    graph_class: "No graph. Predictive laws and realized observations; the assessment is \
        model-independent.",
    question: "Can an interval or significance level be reported for a score or a score \
        difference?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREDICTIVE_ASSESSMENT_SEALED_REPORT,
    estimand: "Checked predictive scores and diagnostics under the declared law and validation \
        evidence.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Checked predictive scores and diagnostics under the declared law and validation \
        evidence.",
    reference: "assurance/verification/provenance/predictive_assessment.sealed_report.toml",
    guarantee: "predictive_assessment_sealed_report",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Checked predictive scores and diagnostics under the declared law and validation \
        evidence.",
}

crate::support::statement! {
    operation: crate::support::units_generated::RECALCULATION_PREPARED_ADJUSTED,
    estimand: "Fixed-target active-minus-control standardized mean contrast.",
    applies: "AllObserved source complete-case rows, reweighted by a fixed declared target law.",
    states: "Original estimator-specific delta standard error and existing normal-interval \
        construction are retained, conditional on fixed Q. Nonconstant target weights select the \
        row_weights.mean calibration coordinate, which has no coverage record; calibration \
        remains not_measured. Independent mean and Fisher covariance assertion remains owed.",
    theorem: "Additive OLS contrasts are constant across rows. Unpenalized GLM mean contrasts are \
        averaged under the declared fixed target weights; their delta covariance uses the \
        original fitted coefficient covariance and the weighted contrast gradient. This is \
        conditional standardization, not doubly robust estimation.",
    reference: "assurance/verification/provenance/recalculation.prepared_adjusted.toml",
    guarantee: "same_row_fitted_mean_standardization_original_covariance_conditional_on_fixed_target",
    graph_class: "Explicit or accepted Dag with certified adjustment roles.",
    question: "Can a compatible retained adjusted fit standardize the same frozen rows through \
        common prepared retargeting without refitting?",
}

crate::support::statement! {
    operation: crate::support::units_generated::RECALCULATION_PREPARED_SCORE_RETARGET,
    estimand: "The declared weighted average of the retained row contrast scores.",
    applies: "Weights change the retained-row target. The separately validated prerequisite is \
        the prepared input and its score construction.",
    states: "The live per-estimator transformed results and their distinct uncertainty \
        constructions still owe independently scoped science and performance evidence.",
    theorem: "Reweight the retained row scores, normalize by the observed weight total, and \
        report the weighted contrast with the uncertainty reference of the exact score \
        construction. An original estimate does not establish the retargeted product.",
    reference: "crates/antecedent/src/analysis/prepared/retarget.rs",
    guarantee: "prepared_score_retarget_requires_own_evidence",
    graph_class: "The graph and the retained identification of the prepared score operation.",
    question: "What effect does the prepared frozen-score operation return under a declared \
        replacement target?",
}

crate::support::statement! {
    operation: crate::support::units_generated::RECOVERY_BINARY_OBSERVATION,
    estimand: "The recovered full law P(X(1), O), and optionally a downstream interventional \
        distribution P(y | do(t)) identified by the ordinary target ID stage of sID on the causal \
        restriction of the m-graph.",
    applies: "One population. The observed pattern law is the population's law of (R, X*, O) \
        under item non-response (no unit is absent); selected-sample laws are refused. The \
        recovered law is a derived law of the same population: its catalog descriptor carries \
        LawOrigin::Recovered provenance and its exact table's snapshot identity is \
        recovered:<derivation identity> (never the observed snapshot, so it is refused if offered \
        back as the observed law); the table keeps the observed regime id it was derived from and \
        the SuppliedExact provider tag, which antecedent_expr has no derived-law alternative for.",
    states: "Exact laws only; no interval. A sampled or empirical provider is refused as \
        route_not_supported (recovery.empirical_not_supported).",
    theorem: "Full-law identification in missing-data DAGs (Nabi, Bhattacharya and Shpitser, ICML \
        2020): no self-censoring edge X_i -> R_i and no colluder X_j -> R_i <- R_j is necessary \
        and sufficient under positivity. PAPER-INHERITED: only the abstract was read; theorem \
        numbers, the colluder definition and the odds-ratio formula are unverified. This cell \
        does not rely on the paper for its own claims: within its bounded class (binary DAG \
        m-graph, response indicators with parents among the substantive variables only, no R -> R \
        edges, deterministic proxies) the recovery formula P(x, o) = P(R = 1, X* = x, O = o) / \
        prod_i p(R_i = 1 | pa(R_i)), each propensity a ratio of observed pattern margins P(R_i = \
        1, R_S = 1, X*_S = x_S, O_pa) / P(R_S = 1, X*_S = x_S, O_pa) with S the partially \
        observed parents of R_i, is derived in-repo from the m-graph factorization and local \
        Markov property and checked against enumerated SCM truth (soundness), and every \
        self-censoring graph gets an exact-arithmetic self-certifying witness (two positive \
        models Markov to the graph that agree on the observed law and differ on the target), so \
        the in-class decision is complete by in-repo proof over every model Markov to the \
        m-graph. The witness models are degenerate (every other mechanism an independent fair \
        coin, not faithful to the graph), so a nonrecoverable verdict means not recoverable for \
        every model Markov to the m-graph; it claims nothing under faithful or generic \
        parameters, where some self-censoring graphs (for example a shadow-variable graph Z -> X \
        -> R_X with Z not a parent of R_X) are generically identified, an assumption this cell \
        does not make. The colluder obstruction concerns the full law including the response \
        mechanism; for the target P(X(1), O) the colluder archetype is not an obstruction (the \
        target is recoverable there), so R -> R edges are refused as an unsupported mechanism, \
        never as nonrecoverable.",
    reference: "https://arxiv.org/abs/2004.04872",
    guarantee: "sound_incomplete",
    graph_class: "Binary DAG m-graph over fully observed O and partially observed X(1), with role \
        counts governed by the shared search budget, one response indicator R_i and one proxy \
        X*_i (domain {0, 1, ?}) per partially observed variable. R_i parents are substantive \
        variables (X, O) only; X*_i has exactly the parents X_i and R_i and no children; \
        substantive variables have substantive parents only. Selection nodes, bidirected edges, \
        non-binary variables and R -> R edges are refused as unsupported mechanisms.",
    question: "When some binary variables are item-missing (explicit response indicators and \
        proxies), can the full law of the complete data P(X(1), O) be recovered from one named \
        observed pattern law, and then feed an ordinary identifier for a causal effect?",
}

crate::support::statement! {
    operation: crate::support::units_generated::RECOVERY_BINARY_OBSERVATION_BAYESIAN,
    estimand: "exact binary recovery of the Dirichlet posterior mean",
    applies: "One observed pattern table.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "The exact recovery formula applied to the Dirichlet posterior mean of the observed \
        pattern table, with structural zeros held at zero. A tiny concentration stays at the \
        frequentist recovery. A sampled provider that is not this update still refuses. No \
        interval.",
    reference: "assurance/verification/provenance/recovery.binary_observation.bayesian.toml",
    guarantee: "binary_recovery_of_dirichlet_mean_point_only",
    graph_class: "The observation graph the frequentist recovery already uses.",
    question: "Can binary observation recovery of a Dirichlet posterior mean be consumed as a \
        point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::RECOVERY_CHAIN_OBSERVATION,
    estimand: "The recovered law P(X1, X2) on the four cells, or a verified witness that it is \
        not recoverable.",
    applies: "One population and one exact observed pattern law over the nine proxy cells; a \
        fabricated observed law supplied consistently is not detected, and the m-graph's \
        untestable premises are declared, not verified.",
    states: "Recovered cells are exact-law point values, with no sampling interval. The named \
        chain-law route has no sampled-row/law-level uncertainty workflow. A checked row-sampling \
        binding and law-level joint uncertainty construction are implementation prerequisites \
        before an owning whole-method calibration design; existing scalar recovered-effect \
        bootstrap does not itself support this joint-law route.",
    theorem: "In an m-graph over binary X1, X2, response indicators R1, R2 and deterministic \
        proxies with exactly one response edge R_h -> R_t (optionally X_h -> R_t), the \
        factorization p(x) p(r_h) p(r_t | r_h, [x_h]) gives P(R_h=1, R_t=1, X*_h=x_h, X*_t=x_t) = \
        p(x_h, x_t) P(R_h=1) q(x_h), with q a ratio of observed pattern margins, so p(x) is the \
        complete-case cell divided by P(R_h=1) q(x_h); positivity of those cells is required. A \
        self-censoring edge X_i -> R_i is refused with a two-model witness (every mechanism a \
        fair coin except X_i ~ Bern(1/2), P(R_i=1|X_i) = (2/5, 3/5) against X_i ~ Bern(2/5), \
        (1/3, 3/4)) that agree on all nine observed cells and differ on P(X_i), verified by exact \
        integer enumeration over 60^4. Graphs outside the class are route_not_supported, never \
        nonrecoverable. This is an exact-law evaluation; it is not complete-case analysis.",
    reference: "prerequisite recovery.binary_observation; \
        assurance/verification/provenance/recovery.chain_observation.toml",
    guarantee: "exact_ordered_response_recovery_of_a_two_variable_binary_mgraph_with_a_verified_nonrecoverability_witness_point_values_only",
    graph_class: "A two-variable binary m-graph: optional X1-X2 edge, proxy wiring X_i -> X*_i <- \
        R_i, exactly one response edge R_h -> R_t and optionally X_h -> R_t; no bidirected edge \
        and no other edge. A self-censoring edge is nonrecoverable with a witness; every other \
        graph is route_not_supported. The existing row, which refuses every R -> R edge, is \
        unchanged.",
    question: "Is the full law P(X1, X2) of two binary variables recoverable from the observed \
        pattern law when one response indicator causes the other, and if self-censoring forbids \
        it, is there an exact witness?",
}

crate::support::statement! {
    operation: crate::support::units_generated::RECOVERY_CHAIN_OBSERVATION_BAYESIAN,
    estimand: "exact chain recovery of the Dirichlet posterior mean",
    applies: "One observed chain pattern table.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "The chain recovery formula applied to the Dirichlet posterior mean of the observed \
        pattern table. A tiny concentration stays at the frequentist recovery. No interval.",
    reference: "assurance/verification/provenance/recovery.chain_observation.bayesian.toml",
    guarantee: "chain_recovery_of_dirichlet_mean_point_only",
    graph_class: "The observation graph the frequentist chain recovery already uses.",
    question: "Can chain observation recovery of a Dirichlet posterior mean be consumed as a \
        point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_FIXED_GRAPH_CONDITIONAL_MECHANISM,
    estimand: "Finite target mean contrast, its assumption-range endpoints, and a tipping \
        fraction when one exists.",
    applies: "Source kernel and target parent laws under explicitly bound populations, regimes \
        and snapshots.",
    states: "The exact Rust publisher and known-answer protocol are implemented. Current release \
        evidence has not been earned.",
    theorem: "Only a checked categorical conditional parent mechanism is perturbed, separately \
        for each of its parent strata. The finite linear functional attains each allowed extremum \
        at a replacement-law vertex.",
    reference: "assurance/verification/provenance/sensitivity.fixed_graph.conditional_mechanism.toml",
    guarantee: "finite_fixed_graph_conditional_mechanism_assumption_range",
    graph_class: "Fixed fully observed DAG with discrete outcome and its measured parents.",
    question: "How far can this finite-population transported contrast move under bounded \
        contamination of the declared mechanism?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_FIXED_GRAPH_OUTCOME_KERNEL,
    estimand: "Finite target mean contrast, its assumption-range endpoints, and a tipping \
        fraction when one exists.",
    applies: "Source kernel and target parent laws under explicitly bound populations, regimes \
        and snapshots.",
    states: "The exact Rust publisher and known-answer protocol are implemented. Current release \
        evidence has not been earned.",
    theorem: "Shared outcome-kernel contamination applies one replacement kernel per parent \
        stratum to both treatment arms. The finite linear functional attains each allowed \
        extremum at a replacement-law vertex.",
    reference: "assurance/verification/provenance/sensitivity.fixed_graph.outcome_kernel.toml",
    guarantee: "finite_fixed_graph_outcome_kernel_assumption_range",
    graph_class: "Fixed fully observed DAG with discrete outcome and its measured parents.",
    question: "How far can this finite-population transported contrast move under bounded \
        contamination of the declared mechanism?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_FIXED_GRAPH_ROOT_MECHANISM,
    estimand: "Finite target mean contrast, its assumption-range endpoints, and a tipping \
        fraction when one exists.",
    applies: "Source kernel and target parent laws under explicitly bound populations, regimes \
        and snapshots.",
    states: "The exact Rust publisher and known-answer protocol are implemented. Current release \
        evidence has not been earned.",
    theorem: "An isolated non-treatment root parent is perturbed through its target marginal. \
        Dependent outcome parents are refused. The finite linear functional attains each allowed \
        extremum at a replacement-law vertex.",
    reference: "assurance/verification/provenance/sensitivity.fixed_graph.root_mechanism.toml",
    guarantee: "finite_fixed_graph_root_mechanism_assumption_range",
    graph_class: "Fixed fully observed DAG with discrete outcome and its measured parents.",
    question: "How far can this finite-population transported contrast move under bounded \
        contamination of the declared mechanism?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_FIXED_GRAPH_TREATMENT_LEVEL_KERNEL,
    estimand: "Finite target mean contrast, its assumption-range endpoints, and a tipping \
        fraction when one exists.",
    applies: "Source kernel and target parent laws under explicitly bound populations, regimes \
        and snapshots.",
    states: "The exact Rust publisher and known-answer protocol are implemented. Current release \
        evidence has not been earned.",
    theorem: "Only the declared treatment-level slice is contaminated. The other treatment arm is \
        held fixed. The finite linear functional attains each allowed extremum at a \
        replacement-law vertex.",
    reference: "assurance/verification/provenance/sensitivity.fixed_graph.treatment_level_kernel.toml",
    guarantee: "finite_fixed_graph_treatment_level_kernel_assumption_range",
    graph_class: "Fixed fully observed DAG with discrete outcome and its measured parents.",
    question: "How far can this finite-population transported contrast move under bounded \
        contamination of the declared mechanism?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_MARGINAL_STRUCTURAL_MODEL,
    estimand: "sharp assumption range of the stratified average treatment effect under the \
        marginal sensitivity model over a Lambda grid, with a bisection tipping Lambda against a \
        declared threshold",
    applies: "The strata are exact population quantities of one target population; the ATE is \
        averaged over the supplied strata. One Lambda is shared by every stratum and both arms, \
        and the unobserved laws of the two arms are separate free parameters. The effect and any \
        point quantities carry declared scientific coordinates (units, population, regime, \
        horizon). The from_analysis/ResultAPI.msm_sensitivity convenience workflow instead \
        accepts an explicit supplemental finite-stratum sample, labels input_basis \
        empirical_plugin and separately hashes it; it does not certify equality with the original \
        analyzed snapshot. The same finite optimizer yields sharp bounds for that empirical \
        distribution, not supported population confidence bounds.",
    states: "Claim policy (calibration is not_measured): the supported claim is the exact \
        population-level assumption range and the identified value at Lambda = 1; nothing is \
        estimated, so no standard error, p-value or power is produced. The range is never a \
        confidence interval, no sampling interval is produced because the inputs are exact \
        population quantities, and any sampling uncertainty carried by a caller's strata \
        estimates is outside this record. No coverage record is allocated (the registry accepts \
        coverage_records only for a calibrated claim). In the separately labeled empirical-plugin \
        workflow, masses, propensities and finite outcome laws are sample estimates; the output \
        estimates population bounds and withholds sampling uncertainty. Exact population \
        guarantees above never transfer to those estimates.",
    theorem: "Derived in-repo \
        (assurance/verification/provenance/sensitivity.marginal_structural_model.toml), in the \
        family of Tan (2006) and Zhao, Small and Bhattacharya (2019). Binary treatment T, finite \
        strata x with exact masses P(x) summing to one, propensities e(x) strictly inside (0,1) \
        and exact finite outcome laws f1(.|x) and f0(.|x); nothing is estimated. Under the \
        marginal sensitivity model with scale Lambda >= 1 the odds of treatment given (x, Y(t)) \
        differ from the odds given x by a factor in [1/Lambda, Lambda]. Per stratum and arm the \
        feasible set is {rho : 1/Lambda <= rho <= Lambda, E_f[rho] = 1} with the EXACT population \
        normalization (not the Hajek renormalization, which drops the constraint and gives weakly \
        wider, non-sharp population bounds), and E[Y(1)|x] = e m1 + (1 - e) E_{rho f1}[y]. The \
        optimum of this linear program is a fractional knapsack solved greedily: rho = Lambda on \
        the top (bottom) probability mass tau = 1/(Lambda + 1) of the outcome law and 1/Lambda \
        elsewhere, giving U = m + h (Lambda - 1/Lambda)(T_top - tau m) with h = 1 - e for the \
        treated arm and e for the control arm; the ATE bounds are sum_x P(x)(L1 - U0) and sum_x \
        P(x)(U1 - L0), sharp for the declared set because the arm and stratum parameters are free \
        independently, and nested in Lambda, so the bounds widen monotonically and Lambda = 1 \
        reproduces the identified stratified ATE. Anchors (hand-derived): strata (mass 0.5, e \
        0.5, r1 0.8, r0 0.4) and (mass 0.5, e 0.25, r1 0.5, r0 0.3) give identified ATE 0.3 and \
        bounds [0.04375, 0.4875] at Lambda 2; one stratum with e 1/2 and both laws on {0,1,2} \
        with probabilities {1/4,1/2,1/4} gives [-0.375, 0.375] at Lambda 2 and [-2/3, 2/3] at \
        Lambda 3; the tipping Lambda of the lower bound against threshold 0 is (2 + sqrt(193))/7 \
        = 2.27035, found by bisection with a certified bracket (not reached at its lower end, \
        reached at its upper end) and a status (bracketed, reached at origin, not reached in the \
        box). The grid range is an ASSUMPTION RANGE, never a confidence interval. The sampling \
        interval has no method (sampling interval: not reported; route_not_supported / \
        msm_sensitivity.no_interval_method) and a requested composition of a sampling interval \
        with the range refuses (route_not_supported / msm_sensitivity.composition_not_supported). \
        The adapter turns a result into the SensitivityArtifact over the Lambda coordinate (scale \
        odds_ratio_bound, range [1, lambda_max]) so that the sensitivity decision composition \
        classifies the actions as an invariant action, an assumption-dependent switch or no \
        robust action. Calibration is not_measured and no coverage is claimed.",
    reference: "Tan (2006) JASA marginal sensitivity model; Zhao, Small and Bhattacharya (2019) \
        JRSSB; Dorn and Guo (2022) JASA quantile balancing; \
        assurance/verification/provenance/sensitivity.marginal_structural_model.toml",
    guarantee: "msm_sharp_assumption_range_exact_population_inputs_lambda_one_identified_no_sampling_interval_method_point_only",
    graph_class: "No graph is identified: the caller supplies an adjustment set as finite strata \
        with exact masses, propensities and outcome laws, and the sensitivity model perturbs the \
        treatment odds given the strata and the potential outcome.",
    question: "How far can the stratified average treatment effect move if unmeasured confounding \
        shifts the odds of treatment by a factor within [1/Lambda, Lambda], at which Lambda does \
        it cross a decision threshold, and which action does the sensitivity decision composition \
        choose over the declared Lambda range, with the sampling interval kept withheld?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_MARGINAL_STRUCTURAL_MODEL_BAYESIAN,
    estimand: "identified average treatment effect of the Dirichlet posterior mean at Lambda 1",
    applies: "Exact finite stratum laws of one target population.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "A Dirichlet posterior mean of the stratum masses and of each arm's finite outcome \
        law, pushed through the existing marginal-structural-model engine at Lambda 1. The \
        published number is that identified posterior mean. Draws are not an interval. A tiny \
        concentration stays at the identified average treatment effect 0.3. Structural zeros stay \
        zero. A mapped coefficient prior, an external power prior, and a request for a \
        not_measured band refuse. Not calibrated. Not TemporalAdmg.",
    reference: "assurance/verification/provenance/sensitivity.marginal_structural_model.bayesian.toml",
    guarantee: "msm_dirichlet_identified_ate_point_only",
    graph_class: "No graph is identified. The caller supplies the same finite strata as the \
        frequentist record.",
    question: "Can a Dirichlet posterior mean of the finite stratum laws, pushed through the \
        marginal structural model at Lambda 1, be consumed as a point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_MATCHED_HIDDEN_BIAS,
    estimand: "The upper-bound one-sided p-value of the randomization test at each Gamma of the \
        grid and the break-even Gamma, as an assumption range over Gamma bound to the caller's \
        target.",
    applies: "The supplied matched pairs or matched sets, each treated as one stratum of the \
        randomization; a vector target has one matched design per coordinate.",
    states: "An assumption range of the supplied design: the bound is exact for matched pairs \
        while the dynamic program fits its work limit (reported as exact) and the tie-corrected \
        normal approximation beyond it; the matched-set bound is the separable normal \
        approximation. No interval, posterior or calibration is computed or claimed. The program \
        reads the execution context's cancellation and the admission of the exact table.",
    theorem: "Rosenbaum's sensitivity model (Rosenbaum 1987; Rosenbaum 2002, Observational \
        Studies, ch. 4): within a matched set the odds of treatment of two units differ by at \
        most a factor Gamma >= 1. For matched pairs the Wilcoxon signed-rank statistic T+ (ranks \
        of |d| over the non-zero differences, average ranks for ties) is then stochastically at \
        most sum_i rank_i B_i with independent B_i ~ Bernoulli(Gamma / (1 + Gamma)), so the upper \
        tail of that law bounds the one-sided p-value under every assignment law the model \
        allows; at Gamma = 1 it is the exact randomization (sign-flip) p-value. The break-even \
        Gamma is the largest Gamma whose bound is at most alpha. For matched sets with several \
        controls the separable approximation of Gastwirth, Krieger and Rosenbaum (2000) puts odds \
        Gamma on the a highest scores of each set (a maximizing the set's expectation, then its \
        variance) and refers the sum statistic to the normal law with the summed worst-case \
        moments. A vector target is read at its weakest coordinate (largest bound, smallest \
        break-even Gamma; repository-defined).",
    reference: "assurance/verification/provenance/sensitivity.matched_hidden_bias.toml",
    guarantee: "exact_signed_rank_bound_or_separable_normal_bound_assumption_range_of_supplied_matched_design",
    graph_class: "None: the program reads no graph. The caller supplies a matched design; the \
        matching, the claim it supports and the assumption that within-set assignment is as if \
        randomized up to Gamma are the caller's.",
    question: "For a matched design I supply (matched-pair differences, one design per coordinate \
        of a vector target, or matched sets with several controls), how large may hidden bias \
        Gamma in the odds of treatment within a matched set be before the randomization test no \
        longer rejects, and what is the upper-bound p-value at each Gamma?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_MECHANISM_DISCREPANCY_BAYESIAN,
    estimand: "posterior mean of the mechanism coefficients",
    applies: "One source population's normal equations.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "A normal posterior mean of the coefficients from the mechanism summary the \
        discrepancy fit already stored. The published vector includes the intercept. It is not a \
        posterior of the Wald statistic. Draws are not an interval. A wide prior stays at the \
        hand coefficients 1.3 and 0.8. A mapped coefficient prior, an external power prior, and a \
        request for a not_measured band refuse. Not calibrated. Not TemporalAdmg.",
    reference: "assurance/verification/provenance/sensitivity.mechanism_discrepancy.bayesian.toml",
    guarantee: "mechanism_coefficient_posterior_mean_point_only",
    graph_class: "The same comparable linear mechanism as the frequentist record. No new graph.",
    question: "Can the posterior mean of a population's mechanism coefficients be consumed as a \
        point?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_MISSING_OUTCOME_DEPARTURE,
    estimand: "average treatment effect on the full assigned population re-run by the declared \
        estimator across a bounded grid of an outcome-missingness departure from missing at \
        random, with tipping points of its sign and of declared point-based decisions; \
        interval-derived conclusions are withheld",
    applies: "The estimand is the contrast of the arms' full-population mean outcomes over every \
        assigned unit, observed or not. The departure is declared per arm by a loading in [-1, 1] \
        on one shared parameter; the range must be finite and contain zero.",
    states: "Claim policy (calibration is not_measured): the supported claim is the assumption \
        range of the effect over the declared departure; it is never a confidence interval and \
        never empirically established. Per-point sampling intervals and interval-derived tipping \
        are reported conditional on the sensitivity parameter and annotated by calibration, never \
        withheld by it; the fixed-shift delta-method coverage candidate is registered. A sampling \
        interval is never composed with the assumption range.",
    theorem: "Derived in-repo \
        (assurance/verification/provenance/sensitivity.missing_outcome_departure.toml). Binary \
        treatment, an outcome with missing entries and, for the adjusted estimators, covariates. \
        Pattern-mixture shift: E[Y | R=0, arm a] = E[Y | R=1, arm a] + l_a delta, so the \
        full-population arm mean is ybar_a + l_a delta f_a with f_a the missing fraction, the \
        effect is linear in delta with slope l_1 f_1 - l_0 f_0 and delta = 0 is the \
        missing-at-random estimate. Selection model: logit P(R=1 | y, a) = alpha - l_a theta y \
        gives f(y | R=0, a) proportional to f_obs(y | a) exp(l_a theta y) by Bayes on the \
        selection mechanism, with alpha dropping out; on the empirical observed outcomes the \
        missing-pattern mean is sum w y / sum w with w = exp(l_a theta y). Sampling variance of \
        the difference in means conditional on the parameter: (ybar - g)^2 pi (1 - pi) / n + \
        Var_obs(pi y_i + (1 - pi) psi_i) / n_obs per arm. Adjusted estimators complete the table \
        by the arm outcome regression plus the shift (or the tilted-weight mean residual) and \
        re-run regression adjustment, Hajek inverse-propensity weighting or augmented weighting; \
        with a saturated covariate model all three equal the stratified contrast. Anchors \
        (hand-derived): treated outcomes 1..6 observed and 4 missing against control 0..4 \
        observed and 5 missing give MAR effect 1.5, effect(delta) = 1.5 + delta (l1 0.4 - l0 \
        0.5), sign tipping 15 (common) and -3.75 (treated only), decision tipping -1.25; binary \
        tilt effect 0.05 + 0.4 expit(theta) with decision tipping ln(5/3); the stratified example \
        gives 1.5 + 0.25 delta for all three adjusted estimators. The range over the declared \
        parameters is an ASSUMPTION RANGE, never a confidence interval and never empirically \
        established; the departure is an untestable assumption; the per-point sampling interval \
        is conditional on the parameter and never combined with the range (route_not_supported / \
        mnar_sensitivity.composition_not_supported).",
    reference: "Little (1993) pattern-mixture models; Rotnitzky, Robins and Scharfstein (1998) \
        selection-model sensitivity; Kim and Yu (2011) exponential tilting; Cro et al. (2020) \
        delta-based tipping-point analysis; \
        assurance/verification/provenance/sensitivity.missing_outcome_departure.toml",
    guarantee: "mnar_departure_assumption_range_untestable_assumption_no_sampling_interval_method_point_only",
    graph_class: "No graph is identified: the study's treatment assignment is taken as ignorable \
        (randomized or given the declared adjustment set) and only the outcome-missingness \
        mechanism is varied.",
    question: "How does the average treatment effect, and the decision resting on it, move if the \
        missing outcomes depart from missing at random by a declared bounded amount, where does \
        the conclusion tip, and which declared decisions change?",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_EMPIRICAL_MSM,
    estimand: "Extrema of the binary-treatment stratified marginal-sensitivity model on empirical \
        adjustment strata from the checked retained observations.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Extrema of the binary-treatment stratified marginal-sensitivity model on empirical \
        adjustment strata from the checked retained observations.",
    reference: "assurance/verification/provenance/sensitivity.retained_empirical_msm.toml",
    guarantee: "sensitivity_retained_empirical_msm_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Extrema of the binary-treatment stratified marginal-sensitivity model on empirical \
        adjustment strata from the checked retained observations.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_EVALUE,
    estimand: "E-values and confounding strength of continuous retained effect coordinates \
        standardized by their residual outcome scales.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "E-values and confounding strength of continuous retained effect coordinates \
        standardized by their residual outcome scales.",
    reference: "assurance/verification/provenance/sensitivity.retained_evalue.toml",
    guarantee: "sensitivity_retained_evalue_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "E-values and confounding strength of continuous retained effect coordinates \
        standardized by their residual outcome scales.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_EVALUE_POSTERIOR,
    estimand: "E-value sensitivity of Gaussian fitted-effect posterior draws using the residual \
        outcome scale from the same draw.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "E-value sensitivity of Gaussian fitted-effect posterior draws using the residual \
        outcome scale from the same draw.",
    reference: "assurance/verification/provenance/sensitivity.retained_evalue_posterior.toml",
    guarantee: "sensitivity_retained_evalue_posterior_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "E-value sensitivity of Gaussian fitted-effect posterior draws using the residual \
        outcome scale from the same draw.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MEDIATION_COMPONENT_EVALUE_POSTERIOR,
    estimand: "E-values of a mediation component standardized on aligned draws from the retained \
        linear working model's reference posterior.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "E-values of a mediation component standardized on aligned draws from the retained \
        linear working model's reference posterior.",
    reference: "assurance/verification/provenance/sensitivity.retained_mediation_component_evalue_posterior.toml",
    guarantee: "sensitivity_retained_mediation_component_evalue_posterior_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "E-values of a mediation component standardized on aligned draws from the retained \
        linear working model's reference posterior.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MEDIATION_COMPONENT_OVB_POSTERIOR,
    estimand: "Partial-R² sensitivity of mediator–outcome coefficient draws from the retained \
        linear working model's reference posterior.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Partial-R² sensitivity of mediator–outcome coefficient draws from the retained \
        linear working model's reference posterior.",
    reference: "assurance/verification/provenance/sensitivity.retained_mediation_component_ovb_posterior.toml",
    guarantee: "sensitivity_retained_mediation_component_ovb_posterior_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Partial-R² sensitivity of mediator–outcome coefficient draws from the retained \
        linear working model's reference posterior.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MEDIATION_CORRELATION,
    estimand: "Indirect and direct mediation components under declared mediator–outcome residual \
        correlation in the retained linear working model.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Indirect and direct mediation components under declared mediator–outcome residual \
        correlation in the retained linear working model.",
    reference: "assurance/verification/provenance/sensitivity.retained_mediation_correlation.toml",
    guarantee: "sensitivity_retained_mediation_correlation_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Indirect and direct mediation components under declared mediator–outcome residual \
        correlation in the retained linear working model.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MEDIATION_CORRELATION_POSTERIOR,
    estimand: "Mediation sensitivity to mediator–outcome residual correlation under the retained \
        linear working model's reference posterior.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Mediation sensitivity to mediator–outcome residual correlation under the retained \
        linear working model's reference posterior.",
    reference: "assurance/verification/provenance/sensitivity.retained_mediation_correlation_posterior.toml",
    guarantee: "sensitivity_retained_mediation_correlation_posterior_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Mediation sensitivity to mediator–outcome residual correlation under the retained \
        linear working model's reference posterior.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MEDIATION_PATH_OVB,
    estimand: "Partial-R² sensitivity of a named path of the retained linear mediation fits.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Partial-R² sensitivity of a named path of the retained linear mediation fits.",
    reference: "assurance/verification/provenance/sensitivity.retained_mediation_path_ovb.toml",
    guarantee: "sensitivity_retained_mediation_path_ovb_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Partial-R² sensitivity of a named path of the retained linear mediation fits.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MSM_PARAMETERS_EVALUE,
    estimand: "E-values of longitudinal model period parameters standardized by the fitted \
        weighted residual scale.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "E-values of longitudinal model period parameters standardized by the fitted \
        weighted residual scale.",
    reference: "assurance/verification/provenance/sensitivity.retained_msm_parameters_evalue.toml",
    guarantee: "sensitivity_retained_msm_parameters_evalue_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "E-values of longitudinal model period parameters standardized by the fitted \
        weighted residual scale.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MSM_PARAMETERS_EVALUE_POSTERIOR,
    estimand: "E-values of aligned posterior draws of stabilized-weight longitudinal period \
        parameters and residual scales.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "E-values of aligned posterior draws of stabilized-weight longitudinal period \
        parameters and residual scales.",
    reference: "assurance/verification/provenance/sensitivity.retained_msm_parameters_evalue_posterior.toml",
    guarantee: "sensitivity_retained_msm_parameters_evalue_posterior_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "E-values of aligned posterior draws of stabilized-weight longitudinal period \
        parameters and residual scales.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MSM_PARAMETERS_OVB,
    estimand: "Partial-R² sensitivity of longitudinal model period parameters under its retained \
        stabilized weights.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Partial-R² sensitivity of longitudinal model period parameters under its retained \
        stabilized weights.",
    reference: "assurance/verification/provenance/sensitivity.retained_msm_parameters_ovb.toml",
    guarantee: "sensitivity_retained_msm_parameters_ovb_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Partial-R² sensitivity of longitudinal model period parameters under its retained \
        stabilized weights.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MSM_PARAMETERS_OVB_POSTERIOR,
    estimand: "Partial-R² sensitivity of longitudinal period parameter draws and their treatment \
        and outcome residual scales.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Partial-R² sensitivity of longitudinal period parameter draws and their treatment \
        and outcome residual scales.",
    reference: "assurance/verification/provenance/sensitivity.retained_msm_parameters_ovb_posterior.toml",
    guarantee: "sensitivity_retained_msm_parameters_ovb_posterior_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Partial-R² sensitivity of longitudinal period parameter draws and their treatment \
        and outcome residual scales.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_MSM_PARAMETERS_REFIT_OVB,
    estimand: "Partial-R² sensitivity of the longitudinal period parameters with unit bootstrap \
        refits of the stabilized-weight models.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Partial-R² sensitivity of the longitudinal period parameters with unit bootstrap \
        refits of the stabilized-weight models.",
    reference: "assurance/verification/provenance/sensitivity.retained_msm_parameters_refit_ovb.toml",
    guarantee: "sensitivity_retained_msm_parameters_refit_ovb_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Partial-R² sensitivity of the longitudinal period parameters with unit bootstrap \
        refits of the stabilized-weight models.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_OMITTED_VARIABLE_BIAS,
    estimand: "Partial-R² sensitivity of treatment coefficients in checked retained \
        linear-adjustment fits, with benchmarks on the scalar route.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Partial-R² sensitivity of treatment coefficients in checked retained \
        linear-adjustment fits, with benchmarks on the scalar route.",
    reference: "assurance/verification/provenance/sensitivity.retained_omitted_variable_bias.toml",
    guarantee: "sensitivity_retained_omitted_variable_bias_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Partial-R² sensitivity of treatment coefficients in checked retained \
        linear-adjustment fits, with benchmarks on the scalar route.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::SENSITIVITY_RETAINED_OMITTED_VARIABLE_BIAS_POSTERIOR,
    estimand: "Partial-R² sensitivity of retained Gaussian fitted-effect draws with their \
        draw-specific outcome scale and checked residual treatment scale.",
    applies: "The retained table and the matching compiled results, with one bound target per \
        requested coordinate.",
    states: "The reported range is conditional on its declared sensitivity model and data. \
        Repeated-sampling performance evidence is owed.",
    theorem: "Partial-R² sensitivity of retained Gaussian fitted-effect draws with their \
        draw-specific outcome scale and checked residual treatment scale.",
    reference: "assurance/verification/provenance/sensitivity.retained_omitted_variable_bias_posterior.toml",
    guarantee: "sensitivity_retained_omitted_variable_bias_posterior_assumption_range",
    graph_class: "The checked retained model and scientific target selected for the request.",
    question: "Partial-R² sensitivity of retained Gaussian fitted-effect draws with their \
        draw-specific outcome scale and checked residual treatment scale.",
    closed_question: "Current scientific evidence is owed for this exact Rust output.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_ADMG_CONDITIONAL,
    estimand: "Target conditional interventional distribution P*(y | do(x), w) of the outcomes at \
        requested treatment and conditioning levels, and its outcome means.",
    applies: "One source population that holds the complete experimental family (its law under \
        do(Z) for every subset Z of the observed variables) and one target population that holds \
        its observational law; both share the causal graph and differ only in the mechanisms of \
        the selection targets. The query is about the target population.",
    states: "Exact laws only: a point, no interval. Counted laws (an empirical plug-in and any \
        interval around it) are refused as not_supported; no coverage record exists or is \
        allocated.",
    theorem: "Conditional transport by reduction to the supported classical sID row; no new \
        completeness is claimed. Step 1 (IDC line 1 of Shpitser and Pearl 2006, as \
        crates/antecedent-identify/src/idc.rs implements it, re-implemented under the shared \
        budget): while some w in W has Y independent of w given X and W minus w in G with edges \
        into X and out of w removed, w moves into the intervention set. Do-calculus rule 2 \
        applied in the target population, whose SCM has the causal graph G (a selection node is a \
        parentless cause that is conditioned in the target, so it opens no path), gives P*(y | \
        do(x), w) = P*(y | do(x, w'), w''). Step 2: the joint P*(y, w'' | do(x, w')) is decided \
        by the classical sID engine (Bareinboim and Pearl 2013, Fig. 5) over the complete source \
        experimental family and the target observational law, and the conditional is that joint \
        normalized over y at the requested w''. Soundness: every decision re-checks its own \
        reduction before returning any outcome (each move's rule-2 premise and the maximality of \
        the moved set, by an independent augmented-graph separation test distinct from the \
        search's path test, each test charged to the one budget), the joint is built only through \
        the sID engine's verified-derivation path, a stored record re-runs both checks at \
        preparation and at artifact consumption, and the conditional truth is enumerated from \
        latent SCMs. The moved set is selection-independent (selection nodes are parentless and \
        conditioned on in the target, so they neither open nor keep open a path). Obstruction (no \
        completeness theorem used): when sID does not certify the reduced joint, a bounded \
        deterministic search looks for two finite latent models compatible with the selection \
        diagram (binary observed variables, one discrete latent per bidirected edge, source and \
        target sharing every latent law and every mechanism except those of the selection \
        targets, every parameter an exact rational strictly inside (0, 1)) that agree on EVERY \
        source experimental law P(v \\ z | do(z)) and on the target observational law P*(v) but \
        give different values of P*(y | do(x), w) at a level whose conditioning event has \
        positive mass; verify_conditional_witness checks all of this by exact enumeration. Such a \
        pair refutes every formula over those laws, i.e. the query is not transportable by \
        definition (Lee, Correa and Bareinboim, General Transportability, AAAI 2020, Definition 3 \
        and Lemma 2, text read in causalai.net r53), so a verified pair is \
        proven_non_transportable. The search perturbs one mechanism block of a seeded positive \
        base model inside the null space of that block's (linear) law map, found modulo a prime \
        and lifted by rational reconstruction; only the exact verifier certifies. It is \
        incomplete: no verified pair, or a diagram above its work bound, stays not_certified with \
        the inspection-only candidate (the reduced joint's verified s-hedge). The paper's Theorem \
        1 (under conditional minimality, P*_x(y | w) is g-transportable iff P*_x(y, w) is; proof \
        via Theorem 2 and appendix Proposition 4, an XOR construction, read but not verified \
        here) is the completeness statement for this class; it is NOT used, so the row stays \
        sound_incomplete. Measured: on every three-node selection ADMG and query every \
        reduced-joint s-hedge (984 of 12288 decisions) carries a verified witness.",
    reference: "https://arxiv.org/abs/1312.7485v1",
    guarantee: "sound_incomplete",
    graph_class: "Finite discrete selection ADMG (directed and bidirected edges over static \
        observed variables) with no decision-time variable-count ceiling; one parentless \
        selection node per selection target (population-difference semantics of \
        MutilatedSelection); outcomes, treatments and conditioned variables are pairwise \
        disjoint. Stored artifacts retain their separate parsing bounds. Selection-bias (S = 1 \
        sampling) semantics, soft interventions and gID/g-transportability with surrogate or \
        heterogeneous experiments are excluded; gID is not supportedA.",
    question: "Is the target population's conditional interventional distribution P*(y | do(x), \
        w) transportable from a source that can run every experiment, over a latent-confounded \
        selection ADMG, and what is its value?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_CLASSICAL_IDENTIFICATION,
    estimand: "The target interventional distribution P*(outcomes | do(treatments)) as a checked \
        functional of source and target laws.",
    applies: "A target population and source populations whose mechanisms may differ exactly at \
        the declared selection targets.",
    states: "Identification only; the functional is evaluated by the route that consumes it. No \
        uncertainty is claimed. The search is bounded by SidLimits (operations and depth), the \
        execution memory limit and cancellation; a stop is inconclusive, never a verdict.",
    theorem: "Classical sID (Bareinboim and Pearl 2013, Figure 5) on a selection diagram, \
        complete in the paper experimental-information family, with ordinary target ID attempted \
        first; a finite evidence catalog is searched by deterministic bounded alternatives and a \
        derivation is bound to the catalog it cites (sound, incomplete); meta-transport \
        (Bareinboim and Pearl 2013, AISTATS, Figure 5) over a collection of source populations \
        with negative claims as a common s-hedge checked against every declared source. A \
        positive verdict carries a checked derivation, a negative verdict an s-hedge verified \
        independently of the search; a budget stop or a catalog gap is inconclusive, never a \
        witness.",
    reference: "assurance/verification/provenance/transport.classical_identification.toml; \
        assurance/verification/provenance/identify.transport_sid.toml; \
        assurance/verification/provenance/identify.transport_meta_sid.toml",
    guarantee: "sound_complete_in_the_experimental_family_sound_incomplete_for_finite_catalogs",
    graph_class: "Selection ADMG over finite discrete variables; meta-transport: one ADMG with a \
        selection set per declared source.",
    question: "Is the target population's interventional distribution transportable from the \
        declared source experiments, a finite evidence catalog or a collection of source \
        populations, and by which checked formula or which obstruction?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_CPDAG_CLASS_ENVELOPE,
    estimand: "The structural transport verdict and expression of the query in each member of the \
        class, summarized as a structural envelope; and the target mean response at each \
        treatment level estimated in each member, summarized as a point or a labelled structural \
        range.",
    applies: "One source and one target population named by the transport query, with selection \
        targets declared by the caller; no population is inferred from the discovery run.",
    states: "The structural envelope and raw conditional intervals do not establish graph \
        recovery or whole-procedure coverage. The original point/refusal trial-compatible API is \
        preserved; its failed whole-procedure candidate is superseded by the distinct \
        bounded-outcome confidence-set method. Three- and six-variable temporal procedures own \
        their exact collected full-family Holm/block-bootstrap records and require current \
        attestation. The static bounded-outcome confidence set owns its distinct collected \
        complete-procedure record at source 70f19b82ccb1d18cf94c1e288e0d802fc447e4c4 and requires \
        current attestation; logical support is a caller potential-outcome assumption, not an \
        empirically learned bound.",
    theorem: "A CPDAG with causal sufficiency stands for a finite set of DAGs (its Markov \
        equivalence class). For a declared set of selection targets each member is a DAG, so the \
        structural transport identifier's verdict on it is an exact structural statement. The \
        envelope is the per-member verdict and expression, with the status every / none / \
        disagree / partial over the enumerated members; no member is preferred, weighted or \
        averaged and no point or interval is produced. The members of a PAG's class are maximal \
        ancestral graphs: each is read as the most-confounded ADMG it is compatible with (every \
        directed and bidirected edge kept, and a bidirected edge beside every directed edge that \
        is not visible), so a circle endpoint is enumerated and never read as the absence of \
        confounding, and a functional derived on that graph holds in every causal model the \
        member represents. A temporal class is unrolled over the window of a declared horizon \
        with the process before the window projected to bidirected edges among the window nodes \
        it reaches. A estimate over the class summarises the members: a point when every member \
        is identified and they agree, a labelled structural range (smallest and largest member \
        estimate, no probability, no interval) when they differ, and a refusal naming the members \
        that are not identified or cannot be estimated. When the expressions differ across \
        members the class does not determine the estimand's expression, and that is reported. A \
        class that cannot be enumerated within the member bound is a partial statement only; an \
        exhausted search bound, an orientation conflict, an unknown selection target, an \
        over-large class, an empty class, a zero member bound, marks that admit more than one \
        Markov class and a selection-bias edge are refused with the unresolved pairs named.",
    reference: "assurance/verification/provenance/transport.cpdag_class_envelope.toml",
    guarantee: "structural_envelope_over_enumerated_equivalence_class_members_no_point_no_interval",
    graph_class: "A static CPDAG with causal sufficiency, a static PAG, or a lagged DAG, temporal \
        CPDAG or temporal PAG at a declared horizon, with at most the declared member bound of \
        enumerated members and a completion walk under its operation budget.",
    question: "Is a transport query identified in every member of the Markov equivalence class a \
        discovery run returned, and by which expressions?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_DISCOVERED_STATIC_ESTIMATE,
    estimand: "Evaluate each member of a checked static equivalence class against source and \
        target tables, reporting an agreed mean or a structural range. A returned bootstrap \
        interval is conditional on the discovered class.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Evaluate each member of a checked static equivalence class against source and \
        target tables, reporting an agreed mean or a structural range. A returned bootstrap \
        interval is conditional on the discovered class.",
    reference: "assurance/verification/provenance/transport.discovered_static_estimate.toml",
    guarantee: "transport_discovered_static_estimate",
    graph_class: "Checked static CPDAG or PAG completion envelope under declared population \
        selection.",
    question: "Evaluate each member of a checked static equivalence class against source and \
        target tables, reporting an agreed mean or a structural range. A returned bootstrap \
        interval is conditional on the discovered class.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_DISCOVERED_TRIAL_COMPATIBLE_ESTIMATE,
    estimand: "Evaluate the target effect refined by randomized trial outcomes across the \
        admissible class routes.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Evaluate the target effect refined by randomized trial outcomes across the \
        admissible class routes.",
    reference: "assurance/verification/provenance/transport.cpdag_class_envelope.toml",
    guarantee: "transport_discovered_trial_compatible_estimate",
    graph_class: "A finite class of compatible, checked selection graphs under the declared \
        randomized trial.",
    question: "Evaluate the target effect refined by randomized trial outcomes across the \
        admissible class routes.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_DISCOVERED_TRIAL_CONFIDENCE_SET,
    estimand: "Report a trial-sampling confidence set across verified class branches or the \
        logical bounds when a branch cannot be resolved.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Report a trial-sampling confidence set across verified class branches or the \
        logical bounds when a branch cannot be resolved.",
    reference: "assurance/verification/provenance/transport.cpdag_class_envelope.toml",
    guarantee: "transport_discovered_trial_confidence_set",
    graph_class: "A finite class of compatible, checked selection graphs under the declared \
        randomized trial.",
    question: "Report a trial-sampling confidence set across verified class branches or the \
        logical bounds when a branch cannot be resolved.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_GRID_EMPIRICAL,
    estimand: "Fit empirical finite laws for the retained transport grid and evaluate every \
        executable coordinate in request order, retaining joint replicate indices where inference \
        is requested.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Fit empirical finite laws for the retained transport grid and evaluate every \
        executable coordinate in request order, retaining joint replicate indices where inference \
        is requested.",
    reference: "assurance/verification/provenance/transport.grid_empirical.toml",
    guarantee: "transport_grid_empirical",
    graph_class: "Checked transport proof and declared source and target providers on a finite \
        grid.",
    question: "Fit empirical finite laws for the retained transport grid and evaluate every \
        executable coordinate in request order, retaining joint replicate indices where inference \
        is requested.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_GRID_EXACT,
    estimand: "Evaluate the retained transport formula at each requested intervention using \
        supplied exact laws, preserving the position and reason of unsupported coordinates.",
    applies: "Population identities are those named in the retained Rust input.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Evaluate the retained transport formula at each requested intervention using \
        supplied exact laws, preserving the position and reason of unsupported coordinates.",
    reference: "assurance/verification/provenance/transport.grid_exact.toml",
    guarantee: "transport_grid_exact",
    graph_class: "Checked transport proof and supplied source and target laws on a finite grid.",
    question: "Evaluate the retained transport formula at each requested intervention using \
        supplied exact laws, preserving the position and reason of unsupported coordinates.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_LEARNED_CONTINUOUS_TRIAL,
    estimand: "psi = E_target[ E(Y | X, A=1, S=1) - E(Y | X, A=0, S=1) ].",
    applies: "Target is the overlap-supported target population; nested-cohort (trial \
        participants plus nonparticipants from one IID cohort, target = nonparticipants) and \
        independent-samples (separate IID trial and representative target samples) are distinct \
        declared designs.",
    states: "The pointwise analytic influence Wald interval passed the six-point 95% coverage \
        grid for IID nested cohort and independent fixed-size samples (2000 datasets per point). \
        It treats nuisance estimation as second order under cross-fitting product-rate conditions \
        and requires the declared support. No CATE-wide or simultaneous claim. \
        PreparedLearnedContinuous.interval computes it when bootstrap=0; version 2 artifacts \
        replay its standard error and limits from stored predictions. The old percentile \
        bootstrap failed coverage and is not supported. The existing prepare_trial nominal \
        interval keeps its existing status.",
    theorem: "Trial-to-target transport of the conditional-mean functional under mean \
        exchangeability over the certified standardizers and positivity of trial participation; \
        augmented inverse-odds estimator is model doubly robust (outcome regression or \
        participation model correct) with known randomization probabilities. No efficiency claim.",
    reference: "https://doi.org/10.1002/sim.8426",
    guarantee: "model_double_robustness_of_point_and_pointwise_analytic_interval_under_iid_nuisance_rate_conditions",
    graph_class: "Certified direct or baseline-standardization transport derivation (existing \
        prepare_trial graph contract).",
    question: "What is the mean effect of a randomized binary treatment on a continuous outcome \
        in an overlap-supported target population, and which graph-specific estimators are \
        eligible?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_LEARNED_CONTINUOUS_TRIAL_ANALYTIC_INTERVAL,
    estimand: "Report the learned continuous contrast interval from the influence variance of the \
        declared trial sampling design.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Report the learned continuous contrast interval from the influence variance of the \
        declared trial sampling design.",
    reference: "assurance/verification/provenance/transport.learned_continuous_trial.toml",
    guarantee: "transport_learned_continuous_trial_analytic_interval",
    graph_class: "A causally certified direct or baseline-standardization graph with IID source \
        and target sampling.",
    question: "Report the learned continuous contrast interval from the influence variance of the \
        declared trial sampling design.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_LEARNED_CONTINUOUS_TRIAL_BOOTSTRAP_INTERVAL,
    estimand: "Report empirical quantiles of the retained joint outer-refit replicates.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Report empirical quantiles of the retained joint outer-refit replicates.",
    reference: "assurance/verification/provenance/transport.learned_continuous_trial.toml",
    guarantee: "transport_learned_continuous_trial_bootstrap_interval",
    graph_class: "A causally certified direct or baseline-standardization graph with IID source \
        and target sampling.",
    question: "Report empirical quantiles of the retained joint outer-refit replicates.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_LEARNED_TRIAL_AIPW_BOOTSTRAP,
    estimand: "Refit learned trial nuisances on the declared resamples and score the percentile \
        endpoints of the contrast.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Refit learned trial nuisances on the declared resamples and score the percentile \
        endpoints of the contrast.",
    reference: "assurance/verification/provenance/transport.trial_aipw_caller_learners.toml",
    guarantee: "transport_learned_trial_aipw_bootstrap",
    graph_class: "A causally certified direct or baseline-standardization graph with IID source \
        and target sampling.",
    question: "Refit learned trial nuisances on the declared resamples and score the percentile \
        endpoints of the contrast.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_LEARNED_TRIAL_AIPW_POINT,
    estimand: "Fit and return the learned trial mean contrast with no resampled interval.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Fit and return the learned trial mean contrast with no resampled interval.",
    reference: "assurance/verification/provenance/transport.trial_aipw_caller_learners.toml",
    guarantee: "transport_learned_trial_aipw_point",
    graph_class: "A causally certified direct or baseline-standardization graph with IID source \
        and target sampling.",
    question: "Fit and return the learned trial mean contrast with no resampled interval.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_MULTI_SOURCE_LIMITED_EXPERIMENT,
    estimand: "Target interventional outcome distribution P*(y | do(x)) and its numeric \
        means/contrasts.",
    applies: "One target population with observational evidence only; each source is a separate \
        population with its own selection targets, controllable set, and supplied catalog. \
        Theoretical experimental availability (controllable set) is kept distinct from the \
        regimes actually supplied.",
    states: "Exact laws are point_only; counted laws give the empirical plug-in point and a \
        nominal pointwise joint percentile-bootstrap interval (independent studies resampled \
        independently under one replicate id; regimes of one forwarded dataset resampled as one \
        table, margins projected from it within each replicate), seeded by the execution. \
        Calibration annotates the interval with calibrated / outside_measured_scope / \
        measured_below_nominal / not_measured and never withholds it; undeclared or unsupported \
        sampling dependence reports the point with the no interval method for the stated \
        dependence_reason. The artifact carries the interval and every consumer (io consume, \
        facade, Python) recomputes it bit for bit before accepting it.",
    theorem: "mz-transportability: TR^mz (Bareinboim, Lee, Honavar and Pearl, NeurIPS 2013; \
        pseudocode is Fig. 3 of R-443). Checked against R-443 (Bareinboim and Pearl, NeurIPS \
        2014, Completeness Results): Theorem 4 says a TR^mz failure at line 12 yields C-forests \
        F, F' spanning an mz*-shedge for some P_x'(y'); Theorem 5 says TR^mz is complete; \
        Corollary 1 says P_x(y) is mz-transportable iff there is no mz*-shedge for any X' in X, \
        Y' in Y (Theorem 3: an mz*-shedge precludes mz-transportability). The completeness claim \
        is over the power-set information family of Def. 2 (per source P(v|do(z')) for every Z' \
        in Z_i with all of V measured, a distinct Z_i per source, passive target) for all models \
        inducing the selection diagrams, so it covers this bounded slice as a special case; the \
        implementation requires at least two sources and nonempty controllable sets and bounds \
        search with shared operation, depth and memory limits; these implementation limits are \
        not restrictions the theorem needs. Inherited: the obstruction is certified only at a \
        line-12 failure reached with no active experiment (I empty) at which no source can \
        exchange (line-10 test: S_i separated from Y given X in D_Xbar and Z_i meets X), a strict \
        subset of the paper's FAILs, so it is sound under Theorems 3-5. NOT inherited: the search \
        is incomplete as an obstruction decider, because failures reached after an exchange (I \
        nonempty; e.g. R-443 Fig. 1(e,f) with Z2 in one source and Z1 in another, which the paper \
        states is not transportable) are reported not_certified, as are catalog-bound formulas \
        with an unsupplied regime and budget stops. Departures from Fig. 3, each pinned by an \
        executed test: (1) R-443 Fig. 1(e,f) split across two sources, which the paper states is \
        not transportable, is deliberately not certified (not_certified, \
        mz_transport.fabricated_joint, never an obstruction: \
        fig_1ef_split_is_non_transportable_in_the_paper_but_deliberately_not_certified_here); (2) \
        R-443 Fig. 2(a,b) exactly (X -> Y <- Z with X <-> Y and Z <-> Y; S_a into Z with an \
        X-experiment in a, S_b into Y with a Z-experiment in b), which the paper states is not \
        mz-transportable, is a forced line-11 terminal replayed as a checked obstruction in \
        either source order, and the paper's own two models M1, M2 (its Eqs. 3-4, fair coins \
        U1..U6) agree on every supplied law while giving P*(y | do(x)) = 1/2 and 1/4 \
        (fig_2_with_an_x_experiment_and_a_z_experiment_is_a_replayed_obstruction, \
        fig_2_obstruction_is_real_the_papers_two_models_agree_on_every_experiment); the \
        three-node analogue Z -> X -> Y with X <-> Y (S_a into Y, S_b into X) is kept as a second \
        obstruction with its own two-model witness \
        (fig_2_analogue_with_an_x_experiment_and_a_z_experiment_is_a_replayed_obstruction, \
        fig_2_analogue_obstruction_is_real_two_models_agree_on_every_experiment); (3) Fig. 3 line \
        10 fires only when I is empty (one exchange per branch) whereas this search may exchange \
        the active source's remaining controllables again, but a differential test against a \
        literal one-exchange reference of TR^mz over R-443 Fig. 1 variants and 6000 seeded \
        two-source ADMGs finds the extension structurally unreachable: at a line-10 state V minus \
        X is one c-component inside An(Y) in D_Xbar, an exchange removes only treatments, so \
        lines 3 and 4 cannot add a controllable of the active source to X afterwards, the search \
        never identifies where the literal reference fails and agrees with it on every fixture, \
        and do(Z_cum) is always the single joint of one exchange \
        (the_search_never_identifies_where_the_one_exchange_reference_fails, \
        an_exchange_of_two_controllables_cites_the_one_cumulative_joint_regime); (4) a paper FAIL \
        reached after an exchange with every candidate branch failing is not_certified with \
        mz_transport.search_incomplete, never an obstruction \
        (a_paper_fail_after_exchanges_is_search_incomplete_never_an_obstruction); (5) Fig. 3 line \
        11 returns a weighted combination of all certifying sources whereas this search returns \
        the first in canonical source order without retaining the others, and both sources give \
        the enumerated truth and the same number in either declaration order \
        (two_sources_certifying_one_factor_yield_the_first_canonical_source_in_any_order, \
        two_sources_certifying_one_factor_give_the_same_truth_either_way); (6) the line-10 \
        separation is tested in the graph with edges into X removed and needs Z_i to meet X, with \
        fixtures separated only after the mutilation, into a non-ancestor of Y, not separated, \
        and separated without a treatment to exchange \
        (the_line_10_separation_is_tested_in_the_graph_with_edges_into_x_removed); (7) target \
        experiments (Z* nonempty) are supported by the paper and refused here by design as \
        mz_transport.invalid_catalog before any search \
        (target_experiments_are_refused_by_design_though_the_paper_supports_them).",
    reference: "https://ftp.cs.ucla.edu/pub/stat_ser/r443.pdf",
    guarantee: "sound_incomplete",
    graph_class: "Finite discrete selection ADMG shared by target and sources; one selection \
        diagram per source over the same named observed variables.",
    question: "Can a catalog of limited experiments spread across several source populations \
        identify the target effect when no single source can?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_MZ_EMPIRICAL,
    estimand: "Evaluate the target point from empirical laws and report the nominal joint \
        percentile bootstrap when sampling dependence supports it.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Evaluate the target point from empirical laws and report the nominal joint \
        percentile bootstrap when sampling dependence supports it.",
    reference: "assurance/verification/provenance/transport.multi_source_limited_experiment.bayesian.toml",
    guarantee: "transport_mz_empirical",
    graph_class: "Finite selection ADMG and nonempty catalog of limited experiments from \
        complementary sources.",
    question: "Evaluate the target point from empirical laws and report the nominal joint \
        percentile bootstrap when sampling dependence supports it.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_MZ_EXACT_POINT,
    estimand: "Evaluate both exact target intervention laws and their contrast against the \
        enumerated complementary-source SCM.",
    applies: "The target and source populations are as declared by the checked transport request.",
    states: "Inference claim point_only; nothing beyond the estimand and scope is claimed.",
    theorem: "Evaluate both exact target intervention laws and their contrast against the \
        enumerated complementary-source SCM.",
    reference: "assurance/verification/provenance/transport.multi_source_limited_experiment.bayesian.toml",
    guarantee: "transport_mz_exact_point",
    graph_class: "Finite selection ADMG and nonempty catalog of limited experiments from \
        complementary sources.",
    question: "Evaluate both exact target intervention laws and their contrast against the \
        enumerated complementary-source SCM.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SINGLE_SOURCE_Z_TRANSPORT,
    estimand: "The target interventional outcome distribution P*(y | do(x)) at the requested \
        treatment levels.",
    applies: "The target population named by the query; the source population supplies \
        experimental joints under the declared interventions on the controllable variables, and \
        the target's observational joint where the formula cites it.",
    states: "Exact laws are point-only. A counted table attaches a nominal equal-tail percentile \
        bootstrap or a finite-discrete posterior interval around the plug-in point whose reason \
        is not measured; no coverage is claimed and no interval support is granted.",
    theorem: "Bareinboim and Pearl (2013) call P*(y | do(x)) z-transportable from a source with \
        experiments on Z when it is computable from the source's interventional laws P(v | \
        do(z')) and the target's observational law, and give the sound procedure TRz. The bounded \
        derivation of antecedent-identify returns a checked formula (the registered surrogate \
        factorization sum_w P(y | w, x, do(z)) P(w | do(z)), a direct source joint, or a \
        recursive TRz formula of cited source and target factors) bound to the catalog regimes it \
        cites; this route evaluates the formula exactly over the cited finite laws, so the result \
        is the target interventional law whenever the cited laws are those of the source and the \
        target. Sound and incomplete; a failure to derive is not a proof of non-transportability.",
    reference: "assurance/verification/provenance/transport.single_source_z_transport.toml",
    guarantee: "exact_target_law_of_a_checked_sound_incomplete_z_transport_formula",
    graph_class: "Finite discrete selection ADMG shared by the source and the target, within the \
        z-transport contract's bounds (at most 4 controllable variables, the search budget).",
    question: "Given a selection diagram, a source population's experiments on a set of \
        controllable variables and the target's observational law, what is the target \
        interventional outcome law P*(y | do(x)) when a checked single-source z-transport formula \
        identifies it, evaluated exactly or as an empirical plug-in over counted tables?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_CALLER_LEARNERS,
    estimand: "psi_h(a) at each declared grid dose, for the declared bandwidth and kernel, with \
        the plug-in, augmentation, influence standard error diagnostic, local support and \
        membership overlap of each point.",
    applies: "Nested-cohort or independent-samples trial and target rows, as \
        transport.smoothed_dose_response; time-ordered rows are refused for caller learners.",
    states: "Point-only: caller learners run no bootstrap; the influence standard error is a \
        diagnostic, and calibration is reported as not_measured.",
    theorem: "The cross-fitted smoothed transport score of transport.smoothed_dose_response, \
        psi_h(a) = E_target[ integral K_h(a - t) mu(t, X) dt ] augmented by the odds-weighted \
        kernel residual with the known dose density, evaluated with caller-fitted out-of-fold \
        outcome and membership models in place of the library learners. With the library learners \
        handed over as caller factories the route reproduces the 50-digit reference of the \
        library route; with other learners it evaluates the same score on their predictions, \
        which the library does not verify.",
    reference: "assurance/verification/provenance/transport.smoothed_dose_caller_learners.toml",
    guarantee: "cross_fitted_smoothed_transport_score_on_unverified_caller_learners_point_only",
    graph_class: "Certified direct or baseline-standardization transport derivation with one \
        continuous dose variable as the single source experiment (as \
        transport.smoothed_dose_response).",
    question: "What is the kernel-smoothed transported mean response of a randomized continuous \
        dose at a few declared doses when the outcome curve and source membership are fitted by \
        the caller's own learners?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE,
    estimand: "psi_h(a) = E_target[ integral K_h(a - t) mu(t, X) dt ], mu(t, x) = E(Y | X=x, A=t, \
        S=1), K_h(u) = K(u/h)/h, K(u) = 0.75 (1 - u^2) on [-1, 1], for each declared grid dose a \
        with [a - h, a + h] inside the declared dose support. psi_h is a distinct estimand for \
        each h; smoothing bias psi_h - psi_0 is a separate diagnostic (plug-in psi_h - \
        psi_{h/2}), never added to the estimate or an interval.",
    applies: "Target is the overlap-supported target population; nested-cohort (trial \
        participants plus nonparticipants from one IID cohort, target = nonparticipants) and \
        independent-samples (separate IID trial and representative target samples) are distinct \
        declared designs.",
    states: "Exactly one interval method: the pointwise joint outer refit percentile bootstrap of \
        the whole cross-fitted composed estimator \
        (antecedent_estimate::smoothed_dose_interval_internal, measurement-internal feature \
        only), grouped per design, replicate floor 199, cap 2000; pointwise for psi_h at each \
        grid dose; no simultaneous band. Smoothing bias is excluded from the claim; the \
        smoothing-bias diagnostic is a plug-in from the fitted curve only (zero for a fit linear \
        in the dose whatever the true curvature). Quadrature (numerical) error is kept apart from \
        sampling error: windows are split at the basis knots so a linear-family fit is integrated \
        exactly, and for any other fit the largest target-row Q-vs-2Q difference is recorded and \
        gated as an estimate, not a bound. The analytic influence-function standard error is a \
        diagnostic only, never a supported claim. The interval route reports the bootstrap \
        interval for a request of at least 199 replicates, or the stated reason none was \
        produced, and annotates it with calibration (calibrated / outside_measured_scope / \
        measured_below_nominal / not_measured) without ever withholding it; the point result \
        records the request and carries no interval, and the artifact has no interval field.",
    theorem: "Trial-to-target transport of the fixed-bandwidth kernel-smoothed dose-response \
        functional psi_h(a) = E_target[ integral K_h(a - t) E(Y | X, A=t, S=1) dt ] under mean \
        exchangeability over the certified standardizers, positivity of trial participation and a \
        randomized source dose with a known conditional density pi(t | x) positive on the \
        declared dose support; the composed augmented inverse-odds, inverse-density score is \
        model doubly robust (outcome regression or participation model correct, pi known). \
        Derived in-repo (docs/architecture/smoothed-dose-response-transport.md) and verified \
        numerically against closed-form SCM truth and exact integration; the transport \
        composition and the score are paper-inherited from no single source (the kernel-smoothed \
        doubly robust form is related to Kennedy et al. and Colangelo and Lee, whose theorem text \
        was not read; their unsmoothed-curve pseudo-outcome needs the marginal dose density m(A), \
        which the known-pi smoothed target does not). No efficiency, rate, asymptotic-normality \
        or bandwidth-selection claim.",
    reference: "https://arxiv.org/abs/1507.00747",
    guarantee: "model_double_robustness_of_point_only",
    graph_class: "Certified direct or baseline-standardization transport derivation (the existing \
        prepare_trial graph contract) with one continuous dose variable as the single source \
        experiment.",
    question: "What is the kernel-smoothed mean response of a randomized continuous dose, at each \
        of a few declared doses and one declared bandwidth, in an overlap-supported target \
        population?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE_CLUSTERED,
    estimand: "The Epanechnikov-smoothed target mean at each declared grid dose under the \
        declared populations, weights and dependence.",
    applies: "Trial and target populations under a nested-cohort or independent-samples design \
        using unweighted rows with declared whole clusters.",
    states: "Pointwise percentile endpoints where the declared design can produce them. \
        Calibration for this construction is owed.",
    theorem: "The fixed-bandwidth known-density augmented score uses cluster-preserving \
        cross-fitting, cluster-robust score diagnostic and whole-cluster resampling.",
    reference: "docs/architecture/smoothed-dose-response-transport.md",
    guarantee: "clustered_smoothed_transport_response_and_its_declared_resampling",
    graph_class: "Certified direct or baseline-standardization transport with one continuous \
        source dose and known density.",
    question: "What is the smoothed transported dose response for unweighted rows with declared \
        whole clusters?",
    closed_question: "Current scientific evidence and calibration for the exact declared-row Rust \
        publishers are owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE_CLUSTERED_WEIGHTED,
    estimand: "The Epanechnikov-smoothed target mean at each declared grid dose under the \
        declared populations, weights and dependence.",
    applies: "Trial and target populations under a nested-cohort or independent-samples design \
        using weighted rows with declared whole clusters.",
    states: "Pointwise percentile endpoints where the declared design can produce them. \
        Calibration for this construction is owed.",
    theorem: "The fixed-bandwidth known-density augmented score uses weighted targets and \
        learners with cluster-preserving cross-fitting and whole-cluster resampling.",
    reference: "docs/architecture/smoothed-dose-response-transport.md",
    guarantee: "clustered_weighted_smoothed_transport_response_and_its_declared_resampling",
    graph_class: "Certified direct or baseline-standardization transport with one continuous \
        source dose and known density.",
    question: "What is the smoothed transported dose response for weighted rows with declared \
        whole clusters?",
    closed_question: "Current scientific evidence and calibration for the exact declared-row Rust \
        publishers are owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE_OUTCOME_POSTERIOR,
    estimand: "Joint model-conditional posterior of the fixed-bandwidth Epanechnikov-smoothed \
        outcome mean standardized over the observed target covariates.",
    applies: "Independent source and target samples or the supported nested cohort design, with \
        target standardization over the supplied target rows.",
    states: "Pointwise equal-tailed 95% posterior draw quantiles under the fitted model. \
        Repeated-sampling calibration is owed. The v1 artifact retains its historical support and \
        calibration fields.",
    theorem: "Under the certified transport premises and the declared Gaussian source outcome \
        model, the source outcome fit has a conjugate coefficient posterior. The target-sample \
        average of each kernel-integrated dose basis is a linear contrast in those coefficients. \
        Each joint coefficient draw therefore gives the whole grid, with pointwise equal-tailed \
        credible intervals and exact conjugate moments.",
    reference: "assurance/verification/provenance/transport.smoothed_dose_response.outcome_posterior.toml",
    guarantee: "declared_gaussian_outcome_posterior_smoothed_transport_grid",
    graph_class: "Certified direct trial-to-target transport or baseline standardization, with \
        one continuous randomized source dose.",
    question: "What joint posterior does a declared Gaussian source outcome model imply for the \
        kernel-smoothed target mean at the requested doses?",
    closed_question: "Current scientific evidence is owed for the exact outcome posterior.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE_SERIAL,
    estimand: "The Epanechnikov-smoothed target mean at each declared grid dose under the \
        declared populations, weights and dependence.",
    applies: "Trial and target populations under a nested-cohort or independent-samples design \
        using unweighted ordered rows with a declared lag.",
    states: "Pointwise percentile endpoints where the declared design can produce them. \
        Calibration for this construction is owed.",
    theorem: "The fixed-bandwidth known-density augmented score uses contiguous block folds, the \
        declared Newey–West score diagnostic and block resampling.",
    reference: "docs/architecture/smoothed-dose-response-transport.md",
    guarantee: "serial_smoothed_transport_response_and_its_declared_resampling",
    graph_class: "Certified direct or baseline-standardization transport with one continuous \
        source dose and known density.",
    question: "What is the smoothed transported dose response for unweighted ordered rows with a \
        declared lag?",
    closed_question: "Current scientific evidence and calibration for the exact declared-row Rust \
        publishers are owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE_SERIAL_WEIGHTED,
    estimand: "The Epanechnikov-smoothed target mean at each declared grid dose under the \
        declared populations, weights and dependence.",
    applies: "Trial and target populations under a nested-cohort or independent-samples design \
        using weighted ordered rows with a declared lag.",
    states: "Pointwise percentile endpoints where the declared design can produce them. \
        Calibration for this construction is owed.",
    theorem: "The fixed-bandwidth known-density augmented score uses weighted targets and \
        learners with contiguous block folds and block resampling.",
    reference: "docs/architecture/smoothed-dose-response-transport.md",
    guarantee: "serial_weighted_smoothed_transport_response_and_its_declared_resampling",
    graph_class: "Certified direct or baseline-standardization transport with one continuous \
        source dose and known density.",
    question: "What is the smoothed transported dose response for weighted ordered rows with a \
        declared lag?",
    closed_question: "Current scientific evidence and calibration for the exact declared-row Rust \
        publishers are owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_SMOOTHED_DOSE_RESPONSE_WEIGHTED,
    estimand: "The Epanechnikov-smoothed target mean at each declared grid dose under the \
        declared populations, weights and dependence.",
    applies: "Trial and target populations under a nested-cohort or independent-samples design \
        using a table with declared row weights and independent rows.",
    states: "Pointwise percentile endpoints where the declared design can produce them. \
        Calibration for this construction is owed.",
    theorem: "The fixed-bandwidth known-density augmented score uses weighted target mean, \
        weighted learner fits and resampling within the requested sampling design.",
    reference: "docs/architecture/smoothed-dose-response-transport.md",
    guarantee: "weighted_smoothed_transport_response_and_its_declared_resampling",
    graph_class: "Certified direct or baseline-standardization transport with one continuous \
        source dose and known density.",
    question: "What is the smoothed transported dose response for a table with declared row \
        weights and independent rows?",
    closed_question: "Current scientific evidence and calibration for the exact declared-row Rust \
        publishers are owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_TRIAL_AIPW_CALLER_LEARNERS,
    estimand: "The target nonparticipant contrast E_target[Y(1) - Y(0)] with its per-row scores, \
        out-of-fold nuisances, held-out losses and overlap diagnostics.",
    applies: "Nested-cohort or independent-samples trial and representative target rows; the \
        estimand is the target nonparticipant contrast.",
    states: "Point-only: caller learners run no joint outer bootstrap; calibration is reported as \
        not_measured and the run carries the calibration label of the declared learners \
        (learners=caller_factory:<digest>), so the learned_trial_aipw coverage records never \
        annotate it.",
    theorem: "The cross-fitted augmented inverse-odds score of transport.learned_continuous_trial \
        (Dahabreh et al. 2020, DR1) for the target nonparticipant contrast E_target[mu1(X) - \
        mu0(X)], evaluated with caller-fitted out-of-fold source outcome and membership models in \
        place of the library learners, with the known randomization probabilities. With the \
        library learners handed over as caller factories the route reproduces the library route; \
        with other learners it evaluates the same score on their predictions, which the library \
        does not verify.",
    reference: "assurance/verification/provenance/transport.trial_aipw_caller_learners.toml",
    guarantee: "cross_fitted_trial_transport_score_on_unverified_caller_learners_point_only",
    graph_class: "Certified direct or baseline-standardization transport derivation of a binary \
        [0, 1] mean contrast with the randomized source trial as the single source experiment (as \
        the learned trial transport).",
    question: "What is the binary treatment contrast of a randomized source trial transported to \
        the target nonparticipants when the source outcome regression and the source membership \
        probability are fitted by the caller's own learners?",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_Z_IDENTIFICATION,
    estimand: "The target interventional distribution P*(outcomes | do(treatments)) as a checked \
        functional of the cited source experimental laws.",
    applies: "A target population and one or two source populations whose mechanisms may differ \
        at the declared selection targets; each source experiments only on its controllable \
        variables.",
    states: "Identification only; the functional is evaluated by the route that consumes it. No \
        uncertainty is claimed. The search is bounded by SidLimits (operations and depth), the \
        execution memory limit and cancellation; a stop is inconclusive, never a verdict.",
    theorem: "TRz (Bareinboim and Pearl, Causal Transportability with Limited Experiments, R-408) \
        on a selection diagram with experiments restricted to the declared controllable set, \
        sound and incomplete within the bounded search; a line-11 obstruction is structural in \
        the declared controllable set. Two sources are each searched separately and combined only \
        under two factorizations (disconnected graph components, intervention-separated outcome \
        groups); a factor needing one joint law over both sources' interventions is refused, \
        never fabricated. A derivation binds only to cited joint laws of its own source.",
    reference: "assurance/verification/provenance/transport.z_identification.toml",
    guarantee: "sound_incomplete",
    graph_class: "Selection ADMG over finite discrete variables with at most four controllable \
        variables; two-source: one ADMG with a selection diagram per source.",
    question: "Is the target population's interventional distribution transportable from a source \
        that can run experiments only on a declared set of controllable variables, or from two \
        such sources combined, and by which checked formula or which obstruction?",
}

crate::support::statement! {
    operation: crate::support::units_generated::VALIDATE_TARGET_REFUTATION,
    estimand: "Completed target-native diagnostic reports, typed unavailable checks and target \
        certificate.",
    applies: "The retained execution target or specified transport population under its original \
        scope.",
    states: "Diagnostic statements under the declared perturbations, target and exact producing \
        data. Sampling performance for this operation is unmeasured.",
    theorem: "Binds the actual execution snapshot and lowered program to the target and refits \
        the producing scientific target over the declared perturbations. Certifies only completed \
        checks against that same target.",
    reference: "assurance/verification/provenance/validate.target_refutation.toml",
    guarantee: "conditional_model_or_target_diagnostic",
    graph_class: "The original prepared program's declared graph and supported target and modality",
    question: "What stability results and diagnostics do refits of the supplied result's exact \
        target produce?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::VALIDATE_TARGET_REFUTATION_RETAINED,
    estimand: "Completed retained-data diagnostic reports with bound target identity and typed \
        unavailable checks.",
    applies: "The retained execution target or specified transport population under its original \
        scope.",
    states: "Diagnostic statements under the declared perturbations, target and exact producing \
        data. Sampling performance for this operation is unmeasured.",
    theorem: "Reads the exact retained data modality and executes checked target refits and \
        certification against the verified producing program.",
    reference: "assurance/verification/provenance/validate.target_refutation_retained.toml",
    guarantee: "conditional_model_or_target_diagnostic",
    graph_class: "The original prepared program's declared graph and supported target and modality",
    question: "What target-native diagnostic reports follow from refitting the original retained \
        study and executed result?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}

// What each route cell this module lowers states, on the coordinates it holds on (ADR 0034).

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    states: "The contrast is identified by the known assignment mechanism and the exposure \
        mapping on the fixed network (the assignment is independent of the potential outcomes by \
        design), so no edge of the structure enters the identification: a latent confounder or an \
        unresolved orientation cannot move it, and the structure binds only the unit schema (its \
        width must equal the unit table's).",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Admg],
    states: "An InterferenceQuery on an Admg states the exposure contrast under that structure \
        class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Cpdag],
    states: "An InterferenceQuery on a Cpdag states the exposure contrast under that structure \
        class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Pag],
    states: "An InterferenceQuery on a Pag states the exposure contrast under that structure \
        class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::TemporalAdmg],
    states: "An InterferenceQuery on a TemporalAdmg read as its contemporaneous projection states \
        the exposure contrast under that structure class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportValidation::Full],
    states: "Full validation adds a re-randomization test that the contrast is unbiased around \
        zero under the sharp null with the outcomes held fixed (the enumerated two-unit design \
        has re-drawn contrasts of mean zero and variance 18); the Gaussian posterior has no \
        re-randomization.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Accepted],
    states: "An InterferenceQuery on an Admg supplied as an accepted structure states the \
        exposure contrast under that structure class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportStructure::Accepted],
    states: "An InterferenceQuery on a Cpdag supplied as an accepted structure states the \
        exposure contrast under that structure class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian],
    states: "Analytic conjugate Gaussian backend, variance fixed to one, and independent \
        Normal(0, prior_sd²) coefficient prior. The estimand is the finite-network average \
        to-minus-from contrast; inference conditions on the realized assignment and is model \
        based, with no superpopulation or design-based randomization guarantee. Refresh refits \
        outcomes under the frozen network and assignment.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist],
    states: "Design-based Horvitz–Thompson / Hájek exposure contrast. The Dag binds \
        schema/outcome; it does not identify the contrast. Variance is the conservative Young \
        bound, not Aronow–Samii. A custom exposure mapping, and a cluster assignment with a \
        mapping other than NeighborFraction, refuse with construction_not_supported; under \
        Bayesian inference only Bernoulli assignment with NeighborCount exposure is admitted. The \
        network and realized assignment freeze at prepare; the unit table is the data, so a \
        refresh executes on new outcomes under the frozen design.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportStructure::Accepted],
    states: "An InterferenceQuery on an explicit Dag supplied as an accepted structure states the \
        exposure contrast under that structure class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportStructure::Explicit],
    states: "An InterferenceQuery on an explicit Dag states the exposure contrast under that \
        structure class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Pag, crate::support::SupportStructure::Accepted],
    states: "An InterferenceQuery on a Pag supplied as an accepted structure states the exposure \
        contrast under that structure class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportStructure::Accepted],
    states: "An InterferenceQuery on a TemporalAdmg read as its contemporaneous projection \
        supplied as an accepted structure states the exposure contrast under that structure class.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Finite-network posterior for the supplied units and fixed graph under \
        Y_i(z,g)=alpha+beta*z+gamma*g+epsilon_i, with the same unit disturbance shared across \
        exposure-specific potential outcomes.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Bayesian, crate::support::SupportValidation::None],
    states: "Requires a full-rank observed intercept/own-treatment/neighbor-count design and both \
        queried exposure levels represented in the realized assignment.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "Observational network-exposure contrasts with supplied exposure propensities and \
        explicit network-exchangeability assumptions also execute on this query through a \
        separate off-axis estimator.",
}

crate::support::statement! {
    operation: super::RouteCell::InterferenceDag,
    when: [crate::support::SupportGraphClass::Dag, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Python analyze(data, graph=Dag or edges, query=InterferenceQuery(..., network=, \
        realized_assignment=)) and the Rust Study API run this cell and retain a study; retarget \
        refuses with population_not_estimable and a second-click refuter suite with \
        option_not_applicable.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    states: "The contrast is estimated by the trial-to-target weighting of the supplied selection \
        and treatment probabilities (binary Dahabreh IPW from caller-supplied trial membership \
        and known probabilities). RecursiveFactorization and NotCertified refuse.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Admg],
    states: "A TransportQuery on an accepted Admg reads the supplied selection diagram \
        (identified by the implemented sID subset: Direct, or an S-admissible standardization) \
        exactly as the explicit one.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Pag],
    states: "A TransportQuery reads a selection diagram, which is an ADMG. A Cpdag or Pag stands \
        for several diagrams that can disagree on the transport formula, so sID decides every \
        member on its own selection diagram with the declared selection targets: each DAG \
        completion of a Cpdag (read as the ADMG with no bidirected edge), and every ADMG that \
        shares the m-separation model of each MAG completion of a Pag. Members that certify the \
        same formula identify the transported quantity by it; members that certify different \
        formulas leave it partially identified, one case per distinct formula (the open chain a - \
        y - z with z as the selection target has three completions, two direct and one \
        standardizing); a member sID does not certify is unidentified mass. Every certified case \
        is estimated by the one trial-to-target weighting, which reads a formula only through its \
        certificate, so the identified set over the evaluated cases is the one transported \
        contrast and the full bootstrap reports one range for it; a certified recursive \
        factorization the weighting cannot evaluate is unevaluable mass. Completion weights are \
        enumeration weights, not posterior probabilities.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Dag],
    states: "A TransportQuery on a Dag reads the Dag as the selection diagram of a model with no \
        latent confounding: its ADMG embedding (every edge directed, no bidirected edge) with the \
        declared selection nodes, identified by the implemented sID subset (Direct, or an \
        S-admissible standardization).",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::TemporalAdmg],
    states: "A TransportQuery on an accepted TemporalAdmg reads the supplied selection diagram \
        (identified by the implemented sID subset: Direct, or an S-admissible standardization) \
        exactly as the explicit one. The TemporalAdmg functional is the static ADMG functional \
        after the contemporaneous projection: each variable appears once, at lag 0, with the same \
        directed and bidirected edges. general.id and the static estimator run on that \
        projection. A variable at more than one lag is refused rather than retargeted onto a \
        different estimand. The rows are read as the consecutive times of one series. A declared \
        independent-subject or clustered-panel design refuses the draw with a typed reason naming \
        the next attempt (a row-level draw is not allowed under either, and the table has no \
        subject or cluster labels); without replicates the frequentist point stands.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportValidation::Cheap, crate::support::SupportValidation::Full],
    states: "ATE-shaped contrast refuters do not apply.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportValidation::Full],
    states: "Full validation adds to the cheap transport-native suite a whole-procedure bootstrap \
        of the transported contrast (rows, or circular blocks on one series) whose 95% percentile \
        range must contain the published value; replicates whose resampled table has no trial \
        row, no target row or a single arm are failed and not counted.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportInference::Frequentist],
    states: "Identification is the implemented sID subset (Direct or S-admissible standardize). A \
        derivative or non-mean inner response, an embedded population, observation mechanism or \
        temporal attachment, and RecursiveFactorization refuse with construction_not_supported; \
        NotCertified refuses at identification.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Cpdag, crate::support::SupportGraphClass::Dag, crate::support::SupportGraphClass::Pag, crate::support::SupportStructure::Accepted],
    states: "The structure is supplied as an accepted graph.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::TemporalAdmg, crate::support::SupportStructure::Explicit],
    states: "Frequentist: the whole projected plug-in is refit on circular blocks of consecutive \
        rows (block length the structural rule for a lag span of one; IntervalMethod \
        CircularBlockSe, dependence circular_block:row_block), and the trial-to-target IPW SE is \
        the Newey-West long-run variance of its per-row influence at that length. Bayesian: the \
        Bayesian bootstrap shares one Dirichlet weight per block of consecutive rows (trial rows \
        of a transport share their block's weight).",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Bayesian],
    states: "Single-source direct or S-admissible standardize identification, binary \
        trial-to-target IPW, explicit Admg, complete all-observed mean response. \
        Dirichlet(1,...,1) posterior over observed trial rows conditions on the supplied \
        selection and treatment probabilities, the selected trial sample size, and the target \
        sample size; no uncertainty from fitted probability models or target sampling. The \
        backend and coefficient-prior settings do not define this nonparametric posterior; \
        supplied coefficient and transferred priors refuse.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist],
    states: "Single-source selection diagram on an explicit Admg. This cell estimates the binary \
        trial-to-target ATE via Dahabreh IPW from caller-supplied trial membership and known \
        selection/treatment probabilities, with the delta-method SE of that ratio-of-means over \
        iid rows; the inner ResponseCurve names treatment/outcome only and is not a dose-response \
        estimate. Selection diagram and trial column bindings freeze at prepare; each execution \
        reads the trial columns from its own data.",
}

crate::support::statement! {
    operation: super::RouteCell::TransportMixed,
    when: [crate::support::SupportGraphClass::Admg, crate::support::SupportStructure::Explicit, crate::support::SupportInference::Frequentist, crate::support::SupportValidation::None],
    states: "Python analyze(data, graph=Admg, query=TransportQuery(..., trial=, \
        selection_probability=, treatment_probability=)) and the Rust Study API run this cell and \
        retain a study; retarget refuses with population_not_estimable and a second-click refuter \
        suite with option_not_applicable.",
}
