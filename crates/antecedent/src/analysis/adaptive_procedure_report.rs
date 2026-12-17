//! Derived uncertainty of an adaptive procedure, one report per paradigm.
//!
//! The uncertainty of an adaptively collected result is not the uncertainty
//! of a fixed-sample analysis of the final data: the stopping time, the
//! outcome delay and loss, the exposure failures and the policy's selection
//! are part of the data-generating process. This module routes a declared
//! [`AdaptiveProcedure`] to the derivations in
//! `antecedent_stats::adaptive_inference` and adds no rule of its own:
//!
//! * [`AdaptiveProcedure::law`]: the exact law of the terminal state under a
//!   hypothesized truth, by dynamic programming over the observed state.
//! * [`AdaptiveProcedure::simulate`]: the whole procedure run end to end, for
//!   the order-dependent weighted estimator.
//! * [`AdaptiveProcedure::report`]: one paradigm's statement. Each paradigm
//!   has a validity premise the declared procedure must meet; when it does
//!   not the request is refused with `adaptive_assumption_violated` and the premise's
//!   `adaptive_inference.*` detail, and nothing is computed.
//!
//! Every result is labelled `derived_not_measured`: the numbers are exact (or
//! simulated with a reported Monte Carlo error) under the stated model, and no
//! interval or coverage support follows until the whole-procedure coverage is
//! measured.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_stats::adaptive_inference::{
    AdaptiveInferenceError, AnalysisEstimator, AnytimeReport, AssignmentRule, BayesianReport,
    BetaPrior, CellLabel, DERIVED_NOT_MEASURED, DecisionReport, Estimand, EstimandStatement,
    EstimatorLaw, Functional, GaussianMixtureLaw, InversionGrid, InversionInterval,
    ObservedTerminal, OrderingPValues, OutcomeKernel, PosteriorMeanGap, ProcedureLaw,
    RepeatedMeasuresDeclaration, RepeatedMeasuresDerivation, RepeatedMeasuresRequest,
    RepeatedMeasuresSpec, ResourceBudget, ResourceReceipt, SimulatedLaw, SimulationRequest,
    SimulationSummary, StagewiseInference, StagewiseLook, StoppingRule, UncertaintyParadigm,
    UnitAssignment, admit, admit_repeated_measures, anytime_exclusion_probability_in,
    anytime_valid_report, bayesian_report, decision_report_in, derive_repeated_measures_within,
    enumerate_law_in, exact_fixed_contrast_law, inversion_interval_in, ordering_p_values,
    posterior_mean_gaps_in, simulate_procedure_within, stagewise_inference,
};

use super::adaptive_inference::{AdaptiveInferenceRefusal, result_support_refusal};
use super::adaptive_procedure_declaration::{AdaptiveProcedure, gap_refusal};
use crate::analysis::supplied_identity::{Canonical, Declaration};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;

fn encode_prior(out: &mut CanonicalWriter, prior: &BetaPrior) {
    out.real(prior.alpha).real(prior.beta);
}

fn encode_terminal(out: &mut CanonicalWriter, terminal: &ObservedTerminal) {
    out.word(terminal.look as u64).word(u64::from(terminal.rule_stopped));
    out.opt_word(terminal.decision.map(|arm| arm as u64)).real(terminal.estimate);
}

fn encode_counts(out: &mut CanonicalWriter, counts: Option<&Vec<u16>>) {
    match counts {
        Some(counts) => {
            out.presence(true).word(counts.len() as u64);
            for count in counts {
                out.word(u64::from(*count));
            }
        }
        None => {
            out.presence(false);
        }
    }
}

fn encode_truth(out: &mut CanonicalWriter, truth: Option<&Vec<f64>>) {
    match truth {
        Some(truth) => {
            out.presence(true).reals(truth);
        }
        None => {
            out.presence(false);
        }
    }
}

fn encode_estimand(out: &mut CanonicalWriter, estimand: &Estimand) {
    match estimand {
        Estimand::ArmMean(arm) => {
            out.text("arm_mean").word(*arm as u64);
        }
        Estimand::Contrast { plus, minus } => {
            out.text("contrast").word(*plus as u64).word(*minus as u64);
        }
    }
}

fn encode_simulation(out: &mut CanonicalWriter, request: &SimulationRequest) {
    out.word(u64::from(request.replications)).word(request.seed);
    encode_estimand(out, &request.estimand);
    out.text(request.scheme.as_str());
    out.real(request.outcome_prior.mean).real(request.outcome_prior.strength);
    out.real(request.probability_floor);
}

/// A procedure report request, as the identity of a question.
struct ReportRequestIdentity<'a>(&'a ProcedureReportRequest);

impl Canonical for ReportRequestIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self.0 {
            ProcedureReportRequest::BayesianPosterior { prior, observed } => {
                out.text("bayesian_posterior");
                encode_prior(out, prior);
                encode_counts(out, observed.as_ref());
            }
            ProcedureReportRequest::DecisionTheoretic { truth } => {
                out.text("decision_theoretic").reals(truth);
            }
            ProcedureReportRequest::FixedSample { truth, plus, minus, observed } => {
                out.text("fixed_sample").reals(truth).word(*plus as u64).word(*minus as u64);
                match observed {
                    Some(terminal) => {
                        out.presence(true);
                        encode_terminal(out, terminal);
                    }
                    None => {
                        out.presence(false);
                    }
                }
            }
            ProcedureReportRequest::GroupSequential { truth, level, observed } => {
                out.text("group_sequential").reals(truth).real(*level);
                match observed {
                    Some(look) => {
                        out.presence(true).word(look.look as u64).real(look.statistic);
                    }
                    None => {
                        out.presence(false);
                    }
                }
            }
            ProcedureReportRequest::AdaptiveWeighting { truth, simulation, z } => {
                out.text("adaptive_weighting").reals(truth);
                encode_simulation(out, simulation);
                out.real(*z);
            }
            ProcedureReportRequest::AnytimeValid { alpha, tuning_samples, observed, truth } => {
                out.text("anytime_valid").real(*alpha).real(*tuning_samples);
                encode_counts(out, observed.as_ref());
                encode_truth(out, truth.as_ref());
            }
            ProcedureReportRequest::WholeProcedureInversion { observed, grid, alpha } => {
                out.text("whole_procedure_inversion");
                encode_terminal(out, observed);
                out.reals(&grid.contrasts).reals(&grid.baselines).real(*alpha);
            }
        }
    }
}

/// A repeated-measures report request, as the identity of a question.
struct RepeatedMeasuresRequestIdentity<'a>(&'a RepeatedMeasuresReportRequest);

impl Canonical for RepeatedMeasuresRequestIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self.0 {
            RepeatedMeasuresReportRequest::ClosedForm { arm_means } => {
                out.text("closed_form").reals(arm_means);
            }
            RepeatedMeasuresReportRequest::Derived { arm_means, simulation, z } => {
                out.text("derived").reals(arm_means);
                out.word(u64::from(simulation.replications)).word(simulation.seed).real(*z);
            }
            RepeatedMeasuresReportRequest::Paradigm { paradigm, arm_means, simulation, z } => {
                out.text("paradigm").text(paradigm.as_str()).reals(arm_means);
                out.word(u64::from(simulation.replications)).word(simulation.seed).real(*z);
            }
            RepeatedMeasuresReportRequest::CellTransfer { cell_id, paradigm } => {
                out.text("cell_transfer").text(cell_id).text(paradigm);
            }
        }
    }
}

fn law_question(identity: &str, truth: &[f64]) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.adaptive_procedure.law.v2");
    declaration.field("procedure", identity).field("truth", &TruthIdentity(truth));
    declaration.finish()
}

fn simulation_question(identity: &str, truth: &[f64], request: &SimulationRequest) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.adaptive_procedure.simulation.v2");
    declaration.field("procedure", identity).field("truth", &TruthIdentity(truth));
    declaration.field("request", &SimulationIdentity(request));
    declaration.finish()
}

fn report_question(identity: &str, request: &ProcedureReportRequest) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.adaptive_procedure.report.v2");
    declaration.field("procedure", identity).field("request", &ReportRequestIdentity(request));
    declaration.finish()
}

fn repeated_measures_question(identity: &str, request: &RepeatedMeasuresReportRequest) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.adaptive_procedure.repeated_measures.v2");
    declaration
        .field("procedure", identity)
        .field("request", &RepeatedMeasuresRequestIdentity(request));
    declaration.finish()
}

struct TruthIdentity<'a>(&'a [f64]);

impl Canonical for TruthIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.reals(self.0);
    }
}

struct SimulationIdentity<'a>(&'a SimulationRequest);

impl Canonical for SimulationIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        encode_simulation(out, self.0);
    }
}

/// A paradigm's request: what to compute and the hypothesized truth or
/// observed terminal state it needs.
///
/// `truth` is one success probability per arm-by-context cell, context-major
/// (`context * arms + arm`).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ProcedureReportRequest {
    /// The posterior at observed counts (when given) and the exact gap of the
    /// terminal posterior mean from a martingale of the whole procedure.
    BayesianPosterior {
        /// Prior of every cell.
        prior: BetaPrior,
        /// Success and failure counts per cell at the terminal state.
        observed: Option<Vec<u16>>,
    },
    /// Stopping-time law, expected sample size, decision law and regret of an
    /// expected-loss rule under a truth.
    DecisionTheoretic {
        /// Hypothesized success probability of each arm.
        truth: Vec<f64>,
    },
    /// The exact sampling law of the fixed design's contrast and, with an
    /// observed estimate, its ordering p-values.
    FixedSample {
        /// Hypothesized truth.
        truth: Vec<f64>,
        /// Cell with a plus sign.
        plus: usize,
        /// Cell with a minus sign.
        minus: usize,
        /// The observed terminal state, if any.
        observed: Option<ObservedTerminal>,
    },
    /// The actual crossing probabilities of the declared boundaries under a
    /// truth and, with an observed stopped statistic, the stagewise-ordered
    /// p-value, median-unbiased estimate and limits.
    GroupSequential {
        /// Hypothesized truth.
        truth: Vec<f64>,
        /// Two-sided confidence level of the stagewise limits.
        level: f64,
        /// The observed stopped statistic, if any.
        observed: Option<StagewiseLook>,
    },
    /// Distribution of the adaptively weighted estimate under the whole
    /// procedure, by simulation.
    AdaptiveWeighting {
        /// Hypothesized truth.
        truth: Vec<f64>,
        /// Replications, seed and estimator options.
        simulation: SimulationRequest,
        /// Wald half-width multiplier for the measured containment.
        z: f64,
    },
    /// Simultaneous time-uniform bounds at observed counts (when given) and
    /// the exact probability, under a truth (when given), that the bounds at
    /// the stopping time exclude it.
    AnytimeValid {
        /// Miscoverage level shared over the cells.
        alpha: f64,
        /// Sample size the mixture is tuned for.
        tuning_samples: f64,
        /// Counts at the terminal state, if any.
        observed: Option<Vec<u16>>,
        /// Hypothesized truth, if any.
        truth: Option<Vec<f64>>,
    },
    /// A confidence set from inverting the whole-procedure law over a
    /// declared grid. Not an inferential paradigm of the procedure matrix.
    WholeProcedureInversion {
        /// The observed terminal state.
        observed: ObservedTerminal,
        /// Contrast and nuisance grids.
        grid: InversionGrid,
        /// Miscoverage level.
        alpha: f64,
    },
}

/// What a paradigm's report holds.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ProcedureReportBody {
    /// Bayesian posterior and posterior-mean martingale gaps.
    Bayesian {
        /// The posterior at the observed counts.
        posterior: Option<BayesianReport>,
        /// Expected terminal posterior mean against the prior mean, per cell.
        mean_gaps: Vec<PosteriorMeanGap>,
    },
    /// Stopping and decision quality.
    DecisionTheoretic(DecisionReport),
    /// Sampling law of the fixed design's contrast.
    FixedSample {
        /// Law of the contrast.
        law: EstimatorLaw,
        /// Ordering p-values of the observed estimate.
        ordering: Option<OrderingPValues>,
    },
    /// Group-sequential boundaries under a truth, and stagewise inference.
    GroupSequential {
        /// The declared critical values.
        critical: Vec<f64>,
        /// Information fraction of each look.
        information_fractions: Vec<f64>,
        /// Probability of stopping at each look.
        stop_probabilities: Vec<f64>,
        /// Probability the horizon is run without a stop.
        horizon_probability: f64,
        /// Expected units enrolled at the end.
        expected_enrolled: f64,
        /// Stagewise-ordered inference for an observed stopped statistic.
        stagewise: Option<StagewiseInference>,
    },
    /// Simulated law of the weighted estimate.
    AdaptiveWeighting {
        /// Bias, spread, Monte Carlo error and measured Wald containment.
        summary: SimulationSummary,
        /// The estimand's value under the truth and the declared exposure
        /// attribution.
        truth_value: f64,
        /// Mean units enrolled at the end.
        mean_enrolled: f64,
        /// Fraction of replications ended by the stopping rule.
        rule_stop_fraction: f64,
        /// Replications run.
        replications: u32,
    },
    /// Time-uniform bounds and their exact exclusion probability.
    AnytimeValid {
        /// Bounds at the observed counts.
        report: Option<AnytimeReport>,
        /// Probability, over the whole procedure, that the bounds exclude
        /// the truth.
        exclusion_probability: Option<f64>,
    },
    /// Whole-procedure test inversion.
    WholeProcedureInversion(InversionInterval),
}

/// One paradigm's derived statement about the procedure.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcedureReport {
    /// The paradigm.
    pub paradigm: UncertaintyParadigm,
    /// Identity (hex) of the declared procedure.
    pub procedure_identity: String,
    /// Identity (hex) of the retained contract, when the procedure was built
    /// from one.
    pub contract_identity: Option<String>,
    /// What the arm-level quantity is.
    pub estimand: EstimandStatement,
    /// Always `derived_not_measured`.
    pub calibration: &'static str,
    /// The numbers.
    pub body: ProcedureReportBody,
    /// The work a simulated report was admitted for and did; `None` for a report that ran no
    /// simulation.
    pub receipt: Option<ResourceReceipt>,
}

/// The exact law of the terminal state under a truth.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcedureLawReport {
    /// Identity (hex) of the declared procedure.
    pub procedure_identity: String,
    /// Always `derived_not_measured`.
    pub calibration: &'static str,
    /// The terminal atoms and work accounting.
    pub law: ProcedureLaw,
}

/// A simulated law with the identity of the procedure it ran.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcedureSimulationReport {
    /// Identity (hex) of the declared procedure.
    pub procedure_identity: String,
    /// Always `derived_not_measured`.
    pub calibration: &'static str,
    /// The replicates.
    pub law: SimulatedLaw,
}

fn premise_remedy(detail: &str) -> &'static str {
    match detail {
        antecedent_core::reason_details::adaptive_inference::POSTERIOR_PREMISE_OUTCOME_DEPENDENT_DELAY => {
            "model the outcome-dependent loss explicitly (a selection model) or use a route that does not condition on observed counts alone"
        }
        antecedent_core::reason_details::adaptive_inference::FIXED_SAMPLE_DESIGN_ADAPTIVE => {
            "analyse an adaptive procedure with the posterior, adaptive-weighting or anytime-valid paradigm"
        }
        antecedent_core::reason_details::adaptive_inference::FIXED_SAMPLE_DATA_DEPENDENT_STOPPING => {
            "analyse a stopped procedure with a paradigm that accounts for the stopping time"
        }
        antecedent_core::reason_details::adaptive_inference::GROUP_SEQUENTIAL_ASSIGNMENT_ADAPTIVE => {
            "use a fixed assignment with pre-specified boundaries, or a paradigm valid under adaptive assignment"
        }
        antecedent_core::reason_details::adaptive_inference::OUTCOME_DEPENDENT_DELAY => {
            "declare an ignorable delay and loss, or model the dependence of loss on the outcome"
        }
        antecedent_core::reason_details::adaptive_inference::ANYTIME_PREMISE_CONTEXTS => {
            "analyse one context at a time with a fixed within-context assignment, or use a paradigm for contextual assignment"
        }
        antecedent_core::reason_details::adaptive_inference::INVERSION_PREMISE_CONTEXTS => "declare a single-context procedure",
        antecedent_core::reason_details::adaptive_inference::INDEPENDENCE_ASSUMED_FOR_DEPENDENT_MEASUREMENTS => {
            "analyse the unit-level summaries with a cluster-robust variance, or declare the within-unit dependence as zero if the measurements are independent"
        }
        antecedent_core::reason_details::adaptive_inference::REPEATED_MEASURES_PARADIGM_NOT_DERIVED => {
            "request the fixed-sample paradigm for a fixed assignment or the adaptive-weighting paradigm for an adaptive one; other paradigms are separate cells that are not derived for repeated measures"
        }
        antecedent_core::reason_details::adaptive_inference::PARADIGM_RULE_MISMATCH => {
            "declare the stopping rule the paradigm presumes: boundaries over the looks for group-sequential inference, a posterior expected-loss or futility rule for decision-theoretic stopping"
        }
        antecedent_core::reason_details::adaptive_inference::ANALYSIS_ROUTE_MISMATCH => {
            "declare the final analysis whose route is the requested paradigm's"
        }
        antecedent_core::reason_details::adaptive_inference::GUARANTEE_NOT_TRANSFERABLE => {
            "derive the guarantee for the cell in question; evidence for one cell is not evidence for another"
        }
        antecedent_core::reason_details::adaptive_inference::EXACT_LAW_UNAVAILABLE => {
            "use the simulated whole-procedure law, which has no closed form for an adaptive assignment or a weighted score"
        }
        antecedent_core::reason_details::adaptive_inference::BORROWING_FIXED_AFTER_FIRST_LOOK => {
            "declare the borrowing before recruitment and keep it: a new borrowing plan is a new declaration, not an amendment of a procedure that has made a look"
        }
        antecedent_core::reason_details::adaptive_inference::ASSIGNMENT_NOT_REPLAYED => {
            "retain the allocation probabilities the declared procedure computed, or declare the priors, correlation, exploration floor and decisions the procedure actually ran under"
        }
        antecedent_core::reason_details::adaptive_inference::STOPPING_NOT_REPLAYED => {
            "retain the looks the declared decisions performed, or declare the decisions the procedure actually ran under"
        }
        antecedent_core::reason_details::adaptive_inference::BATCH_INCOMPLETE => {
            "retain the responses of every participant of a batch whose follow-up has elapsed, or end the history at the last batch whose participants all completed"
        }
        antecedent_core::reason_details::adaptive_inference::SELECTION_NOT_IGNORABLE => {
            "model the selection jointly with the outcome, or randomize independently of unobserved quantities"
        }
        antecedent_core::reason_details::adaptive_inference::ARM_NOT_OBSERVED => {
            "observe a completed unit in both contrast arms; a prior alone does not identify the contrast"
        }
        antecedent_core::reason_details::adaptive_inference::STRUCTURE_INCOMPLETE => {
            "declare the within-unit variance and a valid correlation or hierarchy"
        }
        _ => {
            "declare a procedure that meets the paradigm's premise, or choose the paradigm the procedure meets"
        }
    }
}

/// Details whose premise is an assumption of the retained history or of a
/// frozen declaration, not the support of a cell.
const ASSUMPTION_DETAILS: [&str; 4] = [
    antecedent_core::reason_details::adaptive_inference::BORROWING_FIXED_AFTER_FIRST_LOOK,
    antecedent_core::reason_details::adaptive_inference::ASSIGNMENT_NOT_REPLAYED,
    antecedent_core::reason_details::adaptive_inference::STOPPING_NOT_REPLAYED,
    antecedent_core::reason_details::adaptive_inference::BATCH_INCOMPLETE,
];

/// Map a numerical refusal to the facade's coded refusal.
pub(super) fn refusal_of(error: &AdaptiveInferenceError) -> AdaptiveInferenceRefusal {
    match error {
        AdaptiveInferenceError::PremiseFailed { detail, message } => AdaptiveInferenceRefusal {
            code: if ASSUMPTION_DETAILS.contains(detail) {
                antecedent_stats::adaptive_inference::participant_procedure::premise_reason_code()
            } else {
                antecedent_stats::adaptive_inference::procedure_uncertainty::premise_reason_code()
            },
            detail: (*detail).to_owned(),
            message: format!("{message}; remedy: {}", premise_remedy(detail)),
        },
        AdaptiveInferenceError::Capacity(capacity) => AdaptiveInferenceRefusal {
            code: capacity.reason_code(),
            detail: capacity.detail().to_owned(),
            message: format!("{capacity}; remedy: {}", capacity.remedy()),
        },
        AdaptiveInferenceError::Positivity { unit, arm, probability, floor } => {
            AdaptiveInferenceRefusal {
                code: antecedent_core::reason_code!("adaptive_assumption_violated"),
                detail: antecedent_core::reason_details::adaptive_inference::POSITIVITY_FLOOR
                    .to_owned(),
                message: format!(
                    "arm {arm} had assignment probability {probability} below the floor {floor} at unit {unit} of the simulated procedure: the weighted estimator is not supported under a deterministic or near-deterministic rule; use a randomized assignment"
                ),
            }
        }
        AdaptiveInferenceError::Limit(what) => AdaptiveInferenceRefusal {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: antecedent_core::reason_details::adaptive_inference::PROCEDURE_LIMIT_EXCEEDED
                .to_owned(),
            message: format!(
                "{what}; reduce the units, looks, cells or delay of the declared procedure, or use the simulation route"
            ),
        },
        AdaptiveInferenceError::Numerical(what) => AdaptiveInferenceRefusal {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: antecedent_core::reason_details::adaptive_inference::NUMERICAL_FAILURE
                .to_owned(),
            message: format!("{what}; no value is reported"),
        },
        AdaptiveInferenceError::Cancelled => AdaptiveInferenceRefusal {
            code: antecedent_core::reason_code!("cancelled_no_claim"),
            detail: antecedent_core::reason_details::adaptive_inference::CANCELLED.to_owned(),
            message: "cancelled before a result was formed; this is not a verdict on the data"
                .to_owned(),
        },
        AdaptiveInferenceError::Budget { receipt, summary } => AdaptiveInferenceRefusal {
            code: if receipt.stop == antecedent_core::SearchStop::Cancelled {
                antecedent_core::reason_code!("cancelled_no_claim")
            } else {
                antecedent_core::reason_code!("execution_resource_limit")
            },
            detail: receipt.stop.code().to_owned(),
            message: summary.clone(),
        },
        other => AdaptiveInferenceRefusal {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: antecedent_core::reason_details::adaptive_inference::INPUT_INVALID.to_owned(),
            message: other.to_string(),
        },
    }
}

impl AdaptiveProcedure {
    /// The exact law of the terminal state under `truth`.
    ///
    /// # Errors
    /// A truth of the wrong shape, a state or work bound exceeded, or
    /// cancellation.
    pub fn law(
        &self,
        truth: &[f64],
        ctx: &ExecutionContext,
    ) -> Result<ProcedureLawReport, AdaptiveInferenceRefusal> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::AdaptiveProcedureLaw,
            "adaptive_design::enumerate_law_in",
            law_question(self.identity(), truth),
        )
        .map_err(result_support_refusal)?;
        let ctx = &scoped;
        let cancelled = || ctx.cancellation.is_cancelled();
        let law = enumerate_law_in(
            &self.spec,
            &OutcomeKernel::Fixed { success_probabilities: truth.to_vec() },
            &cancelled,
            ctx,
        )
        .map_err(|e| refusal_of(&e))?;
        publication.finish(Ok(ProcedureLawReport {
            procedure_identity: self.identity().to_owned(),
            calibration: DERIVED_NOT_MEASURED,
            law,
        }))
    }

    /// Run the whole procedure `request.replications` times under `truth`.
    ///
    /// Replicate streams are keyed by the seed and the replicate index, so a
    /// replicate does not depend on how many others are run.
    ///
    /// # Errors
    /// The `adaptive_weighting` premise failing, a truth of the wrong shape,
    /// a request outside bounds, a positivity failure or cancellation.
    pub fn simulate(
        &self,
        truth: &[f64],
        request: &SimulationRequest,
        ctx: &ExecutionContext,
    ) -> Result<ProcedureSimulationReport, AdaptiveInferenceRefusal> {
        admit(&self.spec, UncertaintyParadigm::FrequentistAdaptiveWeighting)
            .map_err(|e| refusal_of(&e))?;
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::AdaptiveWeightingSimulation,
            "adaptive_design::simulate_procedure_within",
            simulation_question(self.identity(), truth, request),
        )
        .map_err(result_support_refusal)?;
        let ctx = &scoped;
        let cancelled = || ctx.cancellation.is_cancelled();
        let budget = ResourceBudget::from_context(ctx);
        let law = simulate_procedure_within(&self.spec, truth, request, &budget, &cancelled)
            .map_err(|e| refusal_of(&e))?;
        publication.finish(Ok(ProcedureSimulationReport {
            procedure_identity: self.identity().to_owned(),
            calibration: DERIVED_NOT_MEASURED,
            law,
        }))
    }

    /// One paradigm's derived statement.
    ///
    /// # Errors
    /// `adaptive_assumption_violated` with the premise's detail when the declared
    /// procedure does not meet the paradigm's premise; otherwise the shape,
    /// limit, positivity or cancellation refusal of the derivation.
    pub fn report(
        &self,
        request: &ProcedureReportRequest,
        ctx: &ExecutionContext,
    ) -> Result<ProcedureReport, AdaptiveInferenceRefusal> {
        let cell = match request {
            ProcedureReportRequest::BayesianPosterior { .. } => {
                ProgramCell::AdaptiveBayesianMartingaleGap
            }
            ProcedureReportRequest::DecisionTheoretic { .. } => ProgramCell::AdaptiveDecisionReport,
            ProcedureReportRequest::FixedSample { .. }
            | ProcedureReportRequest::GroupSequential { .. }
            | ProcedureReportRequest::WholeProcedureInversion { .. } => {
                ProgramCell::AdaptiveOrderedPValue
            }
            ProcedureReportRequest::AdaptiveWeighting { .. } => {
                ProgramCell::AdaptiveWeightingSimulation
            }
            ProcedureReportRequest::AnytimeValid { .. } => ProgramCell::AdaptiveAnytimeExclusion,
        };
        let (scoped, publication) = enter_family(
            ctx,
            cell,
            "AdaptiveProcedure::derive_report",
            report_question(self.identity(), request),
        )
        .map_err(result_support_refusal)?;
        publication.finish(self.derive_report(request, &scoped))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one arm per paradigm keeps each premise gate next to its derivation"
    )]
    fn derive_report(
        &self,
        request: &ProcedureReportRequest,
        ctx: &ExecutionContext,
    ) -> Result<ProcedureReport, AdaptiveInferenceRefusal> {
        let cancelled = || ctx.cancellation.is_cancelled();
        let spec = &self.spec;
        let fail = |e: AdaptiveInferenceError| refusal_of(&e);
        let mut receipt = None;
        let (paradigm, body) = match request {
            ProcedureReportRequest::BayesianPosterior { prior, observed } => {
                let posterior = if let Some(counts) = observed {
                    Some(bayesian_report(spec, *prior, counts, &cancelled).map_err(fail)?)
                } else {
                    admit(spec, UncertaintyParadigm::BayesianPosterior).map_err(fail)?;
                    None
                };
                let priors = vec![*prior; spec.cells()];
                let mean_gaps =
                    posterior_mean_gaps_in(spec, &priors, &cancelled, ctx).map_err(fail)?;
                (
                    UncertaintyParadigm::BayesianPosterior,
                    ProcedureReportBody::Bayesian { posterior, mean_gaps },
                )
            }
            ProcedureReportRequest::DecisionTheoretic { truth } => {
                let report = decision_report_in(spec, truth, &cancelled, ctx).map_err(fail)?;
                (
                    UncertaintyParadigm::DecisionTheoreticStopping,
                    ProcedureReportBody::DecisionTheoretic(report),
                )
            }
            ProcedureReportRequest::FixedSample { truth, plus, minus, observed } => {
                admit(spec, UncertaintyParadigm::FrequentistFixedSample).map_err(fail)?;
                let law = enumerate_law_in(
                    spec,
                    &OutcomeKernel::Fixed { success_probabilities: truth.clone() },
                    &cancelled,
                    ctx,
                )
                .map_err(fail)?;
                let contrast = law
                    .estimator_law(Functional::Contrast { plus: *plus, minus: *minus })
                    .map_err(fail)?;
                let ordering = observed
                    .as_ref()
                    .map(|o| ordering_p_values(&law, *plus, *minus, o))
                    .transpose()
                    .map_err(fail)?;
                (
                    UncertaintyParadigm::FrequentistFixedSample,
                    ProcedureReportBody::FixedSample { law: contrast, ordering },
                )
            }
            ProcedureReportRequest::GroupSequential { truth, level, observed } => {
                admit(spec, UncertaintyParadigm::FrequentistGroupSequential).map_err(fail)?;
                let StoppingRule::WaldBoundaries { critical, sidedness } = spec.stopping() else {
                    return Err(refusal_of(&AdaptiveInferenceError::PremiseFailed {
                        detail: antecedent_core::reason_details::adaptive_inference::PARADIGM_RULE_MISMATCH,
                        message: "group-sequential inference needs declared boundaries over the looks",
                    }));
                };
                let total = f64::from(*spec.cumulative_enrolment().last().unwrap_or(&1));
                let fractions: Vec<f64> =
                    spec.cumulative_enrolment().iter().map(|&n| f64::from(n) / total).collect();
                let law = enumerate_law_in(
                    spec,
                    &OutcomeKernel::Fixed { success_probabilities: truth.clone() },
                    &cancelled,
                    ctx,
                )
                .map_err(fail)?;
                let stagewise = observed
                    .as_ref()
                    .map(|o| {
                        stagewise_inference(
                            &fractions, critical, *sidedness, *o, *level, &cancelled,
                        )
                    })
                    .transpose()
                    .map_err(fail)?;
                (
                    UncertaintyParadigm::FrequentistGroupSequential,
                    ProcedureReportBody::GroupSequential {
                        critical: critical.clone(),
                        information_fractions: fractions,
                        stop_probabilities: law.rule_stop_probabilities(),
                        horizon_probability: law.horizon_probability(),
                        expected_enrolled: law.expected_enrolled(),
                        stagewise,
                    },
                )
            }
            ProcedureReportRequest::AdaptiveWeighting { truth, simulation, z } => {
                admit(spec, UncertaintyParadigm::FrequentistAdaptiveWeighting).map_err(fail)?;
                let budget = ResourceBudget::from_context(ctx);
                let simulated =
                    simulate_procedure_within(spec, truth, simulation, &budget, &cancelled)
                        .map_err(fail)?;
                let truth_value = self.estimand_value(simulation.estimand, truth)?;
                let summary = simulated.summarize(truth_value, *z).map_err(fail)?;
                let body = ProcedureReportBody::AdaptiveWeighting {
                    summary,
                    truth_value,
                    mean_enrolled: simulated.mean_enrolled(),
                    rule_stop_fraction: simulated.rule_stop_fraction(),
                    replications: simulation.replications,
                };
                receipt = Some(simulated.receipt);
                (UncertaintyParadigm::FrequentistAdaptiveWeighting, body)
            }
            ProcedureReportRequest::AnytimeValid { alpha, tuning_samples, observed, truth } => {
                admit(spec, UncertaintyParadigm::AnytimeValidFrequentist).map_err(fail)?;
                let report = observed
                    .as_ref()
                    .map(|counts| anytime_valid_report(spec, counts, *alpha, *tuning_samples))
                    .transpose()
                    .map_err(fail)?;
                let exclusion_probability = truth
                    .as_ref()
                    .map(|t| {
                        anytime_exclusion_probability_in(
                            spec,
                            t,
                            *alpha,
                            *tuning_samples,
                            &cancelled,
                            ctx,
                        )
                    })
                    .transpose()
                    .map_err(fail)?;
                (
                    UncertaintyParadigm::AnytimeValidFrequentist,
                    ProcedureReportBody::AnytimeValid { report, exclusion_probability },
                )
            }
            ProcedureReportRequest::WholeProcedureInversion { observed, grid, alpha } => {
                let interval = inversion_interval_in(spec, observed, grid, *alpha, &cancelled, ctx)
                    .map_err(fail)?;
                (
                    UncertaintyParadigm::WholeProcedureInversion,
                    ProcedureReportBody::WholeProcedureInversion(interval),
                )
            }
        };
        let estimand = admit(spec, paradigm).map_err(fail)?;
        Ok(ProcedureReport {
            paradigm,
            procedure_identity: self.identity().to_owned(),
            contract_identity: self.contract_identity().map(str::to_owned),
            estimand,
            calibration: DERIVED_NOT_MEASURED,
            body,
            receipt,
        })
    }

    /// The value of a weighted-estimator estimand under `truth`: the arm
    /// quantity of the declared exposure attribution, pooled over contexts by
    /// their probabilities.
    fn estimand_value(
        &self,
        estimand: Estimand,
        truth: &[f64],
    ) -> Result<f64, AdaptiveInferenceRefusal> {
        let spec = &self.spec;
        let arms = spec.arms();
        let in_range = |a: usize| a < arms;
        let arm_value = |arm: usize| -> f64 {
            spec.contexts()
                .iter()
                .enumerate()
                .map(|(context, &p)| {
                    let mean = |a: usize| truth[context * arms + a];
                    let value = match spec.exposure().attribution {
                        antecedent_stats::adaptive_inference::Attribution::Delivered => mean(arm),
                        antecedent_stats::adaptive_inference::Attribution::Assigned => {
                            let failure = spec.exposure().failure_probability[arm];
                            let fallback = spec.exposure().fallback_arm;
                            (1.0 - failure) * mean(arm) + failure * mean(fallback)
                        }
                    };
                    p * value
                })
                .sum()
        };
        match estimand {
            Estimand::ArmMean(a) if in_range(a) && truth.len() == spec.cells() => Ok(arm_value(a)),
            Estimand::Contrast { plus, minus }
                if in_range(plus) && in_range(minus) && truth.len() == spec.cells() =>
            {
                Ok(arm_value(plus) - arm_value(minus))
            }
            _ => Err(refusal_of(&AdaptiveInferenceError::Shape(
                "an estimand names an arm outside the procedure, or the truth has the wrong shape",
            ))),
        }
    }

    /// Whether the declared assignment adapts to the observed history.
    #[must_use]
    pub fn is_adaptive(&self) -> bool {
        self.spec.assignment().is_adaptive()
    }

    /// Whether the assignment rule is a fixed randomization.
    #[must_use]
    pub fn is_fixed_randomization(&self) -> bool {
        matches!(self.spec.assignment(), AssignmentRule::Fixed { .. })
    }
}

// -- Repeated measures and clustered outcomes -------------------------------------------------------

/// Version word of the canonical repeated-measures procedure identity. Bump
/// when the encoding in [`RepeatedMeasuresProcedure::identity`] changes.
pub const REPEATED_MEASURES_PROCEDURE_VERSION: u64 = 1;

const REPEATED_MEASURES_DOMAIN: &str = "antecedent.adaptive_procedure.repeated_measures";

/// What to derive for a repeated-measures or clustered procedure.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum RepeatedMeasuresReportRequest {
    /// The exact closed forms only: the variance and design effect of the
    /// unit summary and, for a fixed two-arm allocation, the exact contrast
    /// law. No simulation is run.
    ClosedForm {
        /// Mean of each arm.
        arm_means: Vec<f64>,
    },
    /// The whole-procedure simulation under the paradigm of the declared
    /// analysis, with its exact closed forms where they exist.
    Derived {
        /// Mean of each arm.
        arm_means: Vec<f64>,
        /// Replications and seed.
        simulation: RepeatedMeasuresRequest,
        /// Wald half-width multiplier for the measured containment.
        z: f64,
    },
    /// The same as `Derived`, naming the paradigm asked for; a paradigm the
    /// declared procedure does not meet is refused.
    Paradigm {
        /// The paradigm the caller wants a statement in.
        paradigm: UncertaintyParadigm,
        /// Mean of each arm.
        arm_means: Vec<f64>,
        /// Replications and seed.
        simulation: RepeatedMeasuresRequest,
        /// Wald half-width multiplier for the measured containment.
        z: f64,
    },
    /// Ask whether the guarantee of this procedure's cell may be stated for
    /// another cell; it never may unless the cells are the same.
    CellTransfer {
        /// Identifier `family/outcome/monitoring/stopping` of the target.
        cell_id: String,
        /// Paradigm of the target.
        paradigm: String,
    },
}

/// What a repeated-measures report holds.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum RepeatedMeasuresReportBody {
    /// Exact closed forms.
    ClosedForm {
        /// Variance of one measurement.
        marginal_variance: f64,
        /// Variance of one unit's summary.
        unit_summary_variance: f64,
        /// Variance inflation over independent measurements.
        design_effect: f64,
        /// Measurements per unit.
        measurements: usize,
        /// Units whose summary reaches the final analysis.
        revealed_units: u32,
        /// The contrast under the arm means.
        contrast_value: f64,
        /// Exact contrast law, when it has a closed form.
        exact_law: Option<GaussianMixtureLaw>,
    },
    /// Closed forms and the simulated whole-procedure law.
    Derived(Box<RepeatedMeasuresDerivation>),
    /// The transfer was accepted (the cells are the same).
    CellTransfer {
        /// The cell both statements are about.
        cell_id: String,
    },
}

/// A derived statement about a repeated-measures or clustered procedure.
#[derive(Clone, Debug, PartialEq)]
pub struct RepeatedMeasuresReport {
    /// Identity (hex) of the declared procedure.
    pub procedure_identity: String,
    /// The matrix cell the statement is about.
    pub cell: CellLabel,
    /// Name of the analysis route (cluster-robust, pooled, weighted).
    pub route: &'static str,
    /// Always `derived_not_measured`.
    pub calibration: &'static str,
    /// The numbers.
    pub body: RepeatedMeasuresReportBody,
}

impl RepeatedMeasuresReport {
    /// What the measurement records say about the products of
    /// `propagation_chain.adaptive_repeated_measures`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_ADAPTIVE_REPEATED_MEASURES,
        )
    }
}

/// A declared repeated-measures or clustered adaptive procedure.
#[derive(Clone, Debug)]
pub struct RepeatedMeasuresProcedure {
    spec: RepeatedMeasuresSpec,
    identity: String,
}

/// The identity tag of a unit summary; a variant with no arm is recorded, never tagged.
fn summary_name(
    summary: antecedent_stats::adaptive_inference::UnitSummary,
    unrecognized: &mut Option<&'static str>,
) -> &'static str {
    match summary {
        antecedent_stats::adaptive_inference::UnitSummary::Gls => "gls",
        antecedent_stats::adaptive_inference::UnitSummary::Mean => "mean",
        _ => {
            unrecognized.get_or_insert("unit summary");
            "unrecognized"
        }
    }
}

fn repeated_measures_identity(
    spec: &RepeatedMeasuresSpec,
) -> Result<String, AdaptiveInferenceRefusal> {
    use antecedent_stats::adaptive_inference::{OutcomeStructure, WithinUnitCorrelation};
    // A variant added to a foreign enum has no arm here; it is never written under a shared tag.
    let mut unrecognized: Option<&'static str> = None;
    let mut writer = CanonicalWriter::new(REPEATED_MEASURES_DOMAIN);
    writer.word(REPEATED_MEASURES_PROCEDURE_VERSION);
    writer.word(spec.arms() as u64);
    match spec.assignment() {
        UnitAssignment::Fixed { probabilities } => {
            writer.text("fixed").reals(probabilities);
        }
        UnitAssignment::EpsilonGreedy { epsilon, prior } => {
            writer.text("epsilon_greedy").real(*epsilon).real(prior.mean).real(prior.strength);
        }
        _ => {
            unrecognized.get_or_insert("rule");
        }
    }
    writer.word(spec.enrolment().len() as u64);
    for &batch in spec.enrolment() {
        writer.word(u64::from(batch));
    }
    writer.word(spec.lag_looks() as u64);
    match spec.structure() {
        OutcomeStructure::RepeatedMeasures { measurements, variance, correlation } => {
            writer.text("repeated_measures").word(u64::from(*measurements)).real(*variance);
            match correlation {
                Some(WithinUnitCorrelation::CompoundSymmetric { rho }) => {
                    writer.text("compound_symmetric").real(*rho);
                }
                Some(WithinUnitCorrelation::Autoregressive { rho }) => {
                    writer.text("autoregressive").real(*rho);
                }
                _ => {
                    unrecognized.get_or_insert("correlation");
                }
            }
        }
        OutcomeStructure::Hierarchical { members, between_variance, within_variance } => {
            writer
                .text("hierarchical")
                .word(u64::from(*members))
                .real(between_variance.unwrap_or(f64::NAN))
                .real(within_variance.unwrap_or(f64::NAN));
        }
        _ => {
            unrecognized.get_or_insert("structure");
        }
    }
    let analysis = spec.analysis();
    writer.word(analysis.plus as u64).word(analysis.minus as u64);
    match analysis.estimator {
        AnalysisEstimator::ClusterRobust { summary } => {
            writer.text("cluster_robust").text(summary_name(summary, &mut unrecognized));
        }
        AnalysisEstimator::PooledIndependent => {
            writer.text("pooled_independent");
        }
        AnalysisEstimator::AdaptivelyWeighted { summary, scheme, prior, probability_floor } => {
            writer
                .text("adaptively_weighted")
                .text(summary_name(summary, &mut unrecognized))
                .text(scheme.as_str())
                .real(prior.mean)
                .real(prior.strength)
                .real(probability_floor);
        }
        _ => {
            unrecognized.get_or_insert("estimator");
        }
    }
    if let Some(what) = unrecognized {
        return Err(AdaptiveInferenceRefusal {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: antecedent_core::reason_details::adaptive_inference::INPUT_INVALID.to_owned(),
            message: format!(
                "the procedure's {what} is a variant the identity encoding has no arm for, so \
                 the procedure cannot be bound"
            ),
        });
    }
    Ok(writer.finish_hex())
}

impl RepeatedMeasuresProcedure {
    /// Declare the procedure.
    ///
    /// # Errors
    /// One refusal per missing element (`adaptive_contract_incomplete` with
    /// its own `adaptive_inference.*` detail, including the within-unit
    /// correlation, or the between and within variances) and per invalid
    /// element (`invalid_argument`); nothing is defaulted.
    pub fn declare(
        declaration: RepeatedMeasuresDeclaration,
    ) -> Result<Self, Vec<AdaptiveInferenceRefusal>> {
        let spec = RepeatedMeasuresSpec::new(declaration)
            .map_err(|error| error.gaps.into_iter().map(gap_refusal).collect::<Vec<_>>())?;
        let identity = repeated_measures_identity(&spec).map_err(|refusal| vec![refusal])?;
        Ok(Self { spec, identity })
    }

    /// The validated procedure.
    #[must_use]
    pub const fn spec(&self) -> &RepeatedMeasuresSpec {
        &self.spec
    }

    /// Canonical identity (hex) of the declared procedure.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The matrix cell of the declared procedure.
    #[must_use]
    pub fn cell(&self) -> CellLabel {
        self.spec.cell()
    }

    /// One statement about the procedure.
    ///
    /// # Errors
    /// `adaptive_assumption_violated` with the premise's detail (a fixed-sample analysis
    /// after adaptive assignment, an independence assumption for dependent
    /// measurements, an undeclared paradigm, a cell transfer), or the
    /// derivation's shape, limit, positivity or cancellation refusal.
    pub fn report(
        &self,
        request: &RepeatedMeasuresReportRequest,
        ctx: &ExecutionContext,
    ) -> Result<RepeatedMeasuresReport, AdaptiveInferenceRefusal> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::AdaptiveRepeatedMeasures,
            "adaptive_design::derive_repeated_measures_within",
            repeated_measures_question(self.identity(), request),
        )
        .map_err(result_support_refusal)?;
        let ctx = &scoped;
        let cancelled = || ctx.cancellation.is_cancelled();
        let spec = &self.spec;
        let fail = |e: AdaptiveInferenceError| refusal_of(&e);
        let budget = ResourceBudget::from_context(ctx);
        let derive = |arm_means: &[f64], simulation: &RepeatedMeasuresRequest, z: f64| {
            derive_repeated_measures_within(spec, arm_means, simulation, z, &budget, &cancelled)
                .map(Box::new)
                .map(RepeatedMeasuresReportBody::Derived)
                .map_err(fail)
        };
        let body = match request {
            RepeatedMeasuresReportRequest::ClosedForm { arm_means } => {
                admit_repeated_measures(spec, spec.declared_paradigm()).map_err(fail)?;
                if arm_means.len() != spec.arms() || arm_means.iter().any(|m| !m.is_finite()) {
                    return Err(fail(AdaptiveInferenceError::Shape("one finite mean per arm")));
                }
                RepeatedMeasuresReportBody::ClosedForm {
                    marginal_variance: spec.marginal_variance(),
                    unit_summary_variance: spec.unit_summary_variance(),
                    design_effect: spec.design_effect(),
                    measurements: spec.measurements(),
                    revealed_units: spec.revealed_units(),
                    contrast_value: arm_means[spec.analysis().plus]
                        - arm_means[spec.analysis().minus],
                    exact_law: exact_fixed_contrast_law(spec, arm_means).ok(),
                }
            }
            RepeatedMeasuresReportRequest::Derived { arm_means, simulation, z } => {
                derive(arm_means, simulation, *z)?
            }
            RepeatedMeasuresReportRequest::Paradigm { paradigm, arm_means, simulation, z } => {
                admit_repeated_measures(spec, *paradigm).map_err(fail)?;
                derive(arm_means, simulation, *z)?
            }
            RepeatedMeasuresReportRequest::CellTransfer { cell_id, paradigm } => {
                spec.cell().transfer_to_named(cell_id, paradigm).map_err(fail)?;
                RepeatedMeasuresReportBody::CellTransfer { cell_id: spec.cell().id() }
            }
        };
        publication.finish(Ok(RepeatedMeasuresReport {
            procedure_identity: self.identity.clone(),
            cell: spec.cell(),
            route: spec.route_name(),
            calibration: DERIVED_NOT_MEASURED,
            body,
        }))
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    #[test]
    fn anytime_report_question_keeps_optional_truth_and_count_roles() {
        let mut cases = Vec::new();
        for truth in [None, Some(vec![0.2_f64, 0.8]), Some(vec![0.8, 0.2])] {
            for observed in [None, Some(vec![1_u16, 0, 0, 1])] {
                let key = (
                    truth
                        .as_ref()
                        .map(|values| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                    observed.clone(),
                );
                let request = ProcedureReportRequest::AnytimeValid {
                    alpha: 0.2,
                    tuning_samples: 5.0,
                    observed,
                    truth: truth.clone(),
                };
                cases.push((key, report_question("procedure", &request)));
            }
        }
        for (a, left) in &cases {
            for (b, right) in &cases {
                assert_eq!(a == b, left == right, "adaptive_optional_truth_identity");
            }
        }
    }

    #[test]
    fn report_question_keeps_truth_coordinates_and_level() {
        let mut cases = Vec::new();
        for first in [0.2_f64, 0.4] {
            for second in [0.3_f64, 0.5] {
                for level in [0.9_f64, 0.95] {
                    cases.push((first, second, level));
                }
            }
        }
        crate::identity_laws::injective(
            &cases,
            |(a, b, level)| (a.to_bits(), b.to_bits(), level.to_bits()),
            |&(a, b, level)| {
                Some(report_question(
                    "p",
                    &ProcedureReportRequest::GroupSequential {
                        truth: vec![a, b],
                        level,
                        observed: None,
                    },
                ))
            },
        );
    }

    #[test]
    fn law_and_simulation_questions_bind_indexed_truth_and_simulation_request() {
        use antecedent_stats::adaptive_inference::{OutcomeModelPrior, WeightScheme};
        let mut cases = Vec::new();
        for truth in [[0.2_f64, 0.8_f64], [0.8, 0.2]] {
            for seed in [1_u64, 2] {
                let request = SimulationRequest {
                    replications: 20,
                    seed,
                    estimand: Estimand::Contrast { plus: 1, minus: 0 },
                    scheme: WeightScheme::Uniform,
                    outcome_prior: OutcomeModelPrior { mean: 0.5, strength: 2.0 },
                    probability_floor: 0.01,
                };
                cases.push((
                    (truth[0].to_bits(), truth[1].to_bits(), seed),
                    simulation_question("p", &truth, &request),
                ));
            }
        }
        for (key, digest) in &cases {
            for (other_key, other_digest) in &cases {
                assert_eq!(key == other_key, digest == other_digest);
            }
        }
        assert_ne!(law_question("p", &[0.2, 0.8]), law_question("p", &[0.8, 0.2]));
    }

    #[test]
    fn a_law_question_binds_the_procedure_and_every_truth_probability() {
        assert_eq!(law_question("p", &[0.2, 0.4]), law_question("p", &[0.2, 0.4]));
        assert_ne!(law_question("p", &[0.2, 0.4]), law_question("p", &[0.2, 0.5]));
        assert_ne!(law_question("p", &[0.2, 0.4]), law_question("q", &[0.2, 0.4]));
    }

    #[test]
    fn a_report_question_binds_the_request_fields() {
        let request = |level: f64| ProcedureReportRequest::GroupSequential {
            truth: vec![0.3, 0.5],
            level,
            observed: None,
        };
        assert_eq!(report_question("p", &request(0.95)), report_question("p", &request(0.95)));
        assert_ne!(report_question("p", &request(0.95)), report_question("p", &request(0.9)));
    }

    #[test]
    fn a_repeated_measures_question_binds_the_request_fields() {
        let request = |z: f64| RepeatedMeasuresReportRequest::Derived {
            arm_means: vec![0.0, 1.0],
            simulation: RepeatedMeasuresRequest { replications: 10, seed: 1 },
            z,
        };
        assert_eq!(
            repeated_measures_question("p", &request(1.96)),
            repeated_measures_question("p", &request(1.96))
        );
        assert_ne!(
            repeated_measures_question("p", &request(1.96)),
            repeated_measures_question("p", &request(2.58))
        );
    }

    #[test]
    fn fa7_repeated_measures_keeps_arm_allocation_and_enrolment_order() {
        use antecedent_stats::adaptive_inference::{
            FinalAnalysis, OutcomeStructure, UnitSummary, WithinUnitCorrelation,
        };
        let cases = [
            (vec![10_u32, 20], vec![0.25_f64, 0.75], 2_u32, 0.2_f64, (1_usize, 0_usize)),
            (vec![20, 10], vec![0.25, 0.75], 2, 0.2, (1, 0)),
            (vec![10, 20], vec![0.75, 0.25], 2, 0.2, (1, 0)),
            (vec![10, 20], vec![0.25, 0.75], 3, 0.2, (1, 0)),
            (vec![10, 20], vec![0.25, 0.75], 2, 0.3, (1, 0)),
            (vec![10, 20], vec![0.25, 0.75], 2, 0.2, (0, 1)),
            (vec![10, 10], vec![0.25, 0.75], 2, 0.2, (1, 0)),
        ];
        let key =
            |(schedule, probs, n, rho, arms): &(Vec<u32>, Vec<f64>, u32, f64, (usize, usize))| {
                (
                    schedule.clone(),
                    probs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    *n,
                    rho.to_bits(),
                    *arms,
                )
            };
        let identity =
            |(schedule, probs, n, rho, arms): &(Vec<u32>, Vec<f64>, u32, f64, (usize, usize))| {
                let declaration = RepeatedMeasuresDeclaration {
                    arms: 2,
                    assignment: Some(UnitAssignment::Fixed { probabilities: probs.clone() }),
                    enrolment: Some(schedule.clone()),
                    lag_looks: 0,
                    structure: Some(OutcomeStructure::RepeatedMeasures {
                        measurements: *n,
                        variance: 2.0,
                        correlation: Some(WithinUnitCorrelation::CompoundSymmetric { rho: *rho }),
                    }),
                    analysis: Some(FinalAnalysis {
                        estimator: AnalysisEstimator::ClusterRobust { summary: UnitSummary::Mean },
                        plus: arms.0,
                        minus: arms.1,
                    }),
                    stopping: Some(StoppingRule::NoStopping),
                };
                let spec = RepeatedMeasuresSpec::new(declaration).unwrap();
                repeated_measures_identity(&spec).unwrap()
            };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), identity(a) == identity(b));
            }
        }
    }
}
