//! Compiled sensitivity ranges of evidence a caller supplies: matched designs and effect
//! estimates computed outside the library.
//!
//! A Rosenbaum analysis of matched pairs or matched sets, an E-value of an effect estimate,
//! interval or posterior reported by another analysis, and a partial-R² omitted-variable-bias
//! analysis of a regression summary or posterior reported by another analysis, a
//! mediator-outcome correlation or path partial-R² analysis of mediation summaries or posterior
//! draws reported by another analysis, a partial-R² analysis of the exposure parameters of a
//! marginal structural model fitted to supplied outcomes, exposure columns and subject weights,
//! and a prior-sensitivity or posterior-predictive check of
//! posterior draws of a target another analysis drew, read no data table
//! the library holds: the caller supplies the pair differences, the matched sets, the estimate or
//! the summary. Each compiles here to a
//! six-layer program of its own family on the supplied-terminal lowering, so it has a route, a
//! support unit read from `assurance/support/compiled_units.toml`, a program identity over every declared
//! input (written by [`crate::analysis::supplied_identity::Declaration`], never through `Debug`)
//! and a support gate at execution. Execution calls the same kernel function as the direct path
//! it replaces, on the same inputs, so every number is the direct path's:
//!
//! | entry | family | kernel |
//! |---|---|---|
//! | [`compile_matched_design_sensitivity`] | `MatchedDesignSensitivity` | `rosenbaum_range`, `rosenbaum_vector_range`, `matched_sets_upper_p` per `Γ` then `matched_sets_break_even` |
//! | [`compile_supplied_estimate_evalue`] | `SuppliedEstimateEValue` | `evalue_range`, `evalue_vector_range` or `component_evalue_range`, `evalue_posterior_range` or `component_evalue_posterior_range` |
//! | [`compile_supplied_omitted_variable_bias`] | `SuppliedOmittedVariableBias` | `ovb_range` with `benchmark_bound`, `ovb_vector_range` or `component_ovb_range`, `ovb_posterior_range` or `component_ovb_posterior_range` |
//! | [`compile_supplied_mediation_sensitivity`] | `SuppliedMediationSensitivity` | `mediation_posterior_range`, `mediation_vector_range` or `mediation_path_ovb_range` |
//! | [`compile_supplied_msm_parameter_sensitivity`] | `SuppliedMsmParameterSensitivity` | `msm_parameter_fit` then `component_ovb_range` under the marginal structural setting |
//! | [`compile_supplied_prior_sensitivity_target`] | `SuppliedPriorSensitivityTarget` | `prior_sensitivity_target_check` |
//! | [`compile_supplied_posterior_predictive_target`] | `SuppliedPosteriorPredictiveTarget` | `posterior_predictive_target_check` |
//!
//! The matched-pair kernels read the execution context of the program (cancellation and the
//! admission of the exact signed-rank table); the direct Python path passed none. A refusal of a
//! kernel is returned unchanged as [`TerminalError::Kernel`]; the compiler's own refusals
//! (re-entry, a release build's support gate) are [`TerminalError::Refused`]. Every number is an
//! assumption range or a diagnostic of the supplied evidence; calibration is not measured.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::ClaimKind;
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_validate::target_native::{
    PosteriorPredictiveTarget, PriorSensitivityTarget, RefutationTarget, TargetRefutationReport,
    posterior_predictive_target_check, prior_sensitivity_target_check,
};
use antecedent_validate::{
    AssumptionRange, BenchmarkBound, ComponentModel, EValueBounds, EffectInterval, EffectScale,
    LinearAdjustmentSummary, MatchedSet, MatchedSetBound, MatchedSetScore, MediationComponent,
    MediationComponents, MediationPath, MediationPaths, MediationPosterior, OvbPosterior,
    PosteriorEValue, SignedRankSensitivity, ValidationError, benchmark_bound,
    component_evalue_posterior_range, component_evalue_range, component_ovb_posterior_range,
    component_ovb_range, evalue_posterior_range, evalue_range, evalue_vector_range,
    matched_sets_break_even, matched_sets_upper_p, mediation_path_ovb_range,
    mediation_posterior_range, mediation_vector_range, msm_parameter_fit, ovb_posterior_range,
    ovb_range, ovb_vector_range, rosenbaum_range, rosenbaum_vector_range,
};

use crate::analysis::supplied_identity::{Canonical, Declaration, variant};
pub use crate::analysis::supplied_terminal::TerminalError;
use crate::analysis::supplied_terminal::{
    Reading, TerminalSpec, compiled_terminal, family_measurement, lower,
};
use crate::error::CausalError;
use crate::planner::lowered::{Composition, EvidenceRole, FunctionalKind, ProgramCell};

/// Refusal detail of a matched-design sensitivity compiled inside another program's lowered
/// dispatch (reason code `public_builder_reentry`).
pub const MATCHED_REENTRY_DETAIL: &str =
    antecedent_core::reason_details::matched_design_sensitivity::REENTRY;

/// Refusal detail of a supplied-estimate E-value compiled inside another program's lowered
/// dispatch (reason code `public_builder_reentry`).
pub const EVALUE_REENTRY_DETAIL: &str =
    antecedent_core::reason_details::supplied_estimate_evalue::REENTRY;

/// Refusal detail of a supplied omitted-variable-bias analysis compiled inside another program's
/// lowered dispatch (reason code `public_builder_reentry`).
pub const OVB_REENTRY_DETAIL: &str =
    antecedent_core::reason_details::supplied_omitted_variable_bias::REENTRY;

/// Refusal detail of a supplied mediation sensitivity analysis compiled inside another program's
/// lowered dispatch (reason code `public_builder_reentry`).
pub const MEDIATION_REENTRY_DETAIL: &str =
    antecedent_core::reason_details::supplied_mediation_sensitivity::REENTRY;

/// Refusal detail of a supplied marginal-structural-model parameter sensitivity analysis
/// compiled inside another program's lowered dispatch (reason code `public_builder_reentry`).
pub const MSM_PARAMETER_REENTRY_DETAIL: &str =
    antecedent_core::reason_details::supplied_msm_parameter_sensitivity::REENTRY;

/// Refusal detail of a supplied prior-sensitivity check compiled inside another program's
/// lowered dispatch (reason code `public_builder_reentry`).
pub const PRIOR_SENSITIVITY_REENTRY_DETAIL: &str =
    antecedent_core::reason_details::supplied_prior_sensitivity_target::REENTRY;

/// Refusal detail of a supplied posterior-predictive check compiled inside another program's
/// lowered dispatch (reason code `public_builder_reentry`).
pub const POSTERIOR_PREDICTIVE_REENTRY_DETAIL: &str =
    antecedent_core::reason_details::supplied_posterior_predictive_target::REENTRY;

// --- matched designs -------------------------------------------------------------------------

/// A matched design a caller supplies, with the hidden-bias grid and level it is read at.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum MatchedDesign {
    /// Matched-pair differences (treated minus control), read by the Wilcoxon signed-rank
    /// statistic under hidden bias at most `Γ` (Rosenbaum 2002, ch. 4).
    Pairs {
        /// The target the range is bound to.
        target: RefutationTarget,
        /// Pair differences; zeros are dropped by the statistic.
        differences: Vec<f64>,
        /// The `Γ` grid of the reported upper-bound p-values.
        gammas: Vec<f64>,
        /// Level of the break-even `Γ`.
        alpha: f64,
    },
    /// Matched-pair differences behind every coordinate of a vector target, read at the
    /// weakest coordinate.
    PairVector {
        /// The vector target the range is bound to (one label per coordinate).
        target: RefutationTarget,
        /// Pair differences of each coordinate, in the target's label order.
        differences: Vec<Vec<f64>>,
        /// The `Γ` grid.
        gammas: Vec<f64>,
        /// Level of the break-even `Γ`.
        alpha: f64,
    },
    /// Matched sets with one treated unit and several controls, read by the separable
    /// approximation of Gastwirth, Krieger and Rosenbaum (2000).
    Sets {
        /// The matched sets.
        sets: Vec<MatchedSet>,
        /// The within-set score the statistic sums.
        score: MatchedSetScore,
        /// The `Γ` grid.
        gammas: Vec<f64>,
        /// Level of the break-even `Γ`.
        alpha: f64,
    },
}

impl MatchedDesign {
    /// Stable name of the analysis.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Pairs { .. } => "matched_pairs",
            Self::PairVector { .. } => "matched_pair_vector",
            Self::Sets { .. } => "matched_sets",
        }
    }

    const fn evaluator(&self) -> &'static str {
        match self {
            Self::Pairs { .. } => "rosenbaum::rosenbaum_range",
            Self::PairVector { .. } => "vector_sensitivity::rosenbaum_vector_range",
            Self::Sets { .. } => "rosenbaum::matched_sets_upper_p",
        }
    }

    fn composition(&self) -> Composition {
        match self {
            Self::PairVector { differences, .. } => {
                Composition::ScenarioSet { scenarios: differences.len() }
            }
            Self::Pairs { .. } | Self::Sets { .. } => Composition::Single,
        }
    }
}

/// The hidden-bias analysis of a supplied matched design.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum MatchedSensitivityOutcome {
    /// [`MatchedDesign::Pairs`]: the signed-rank analysis and its range on the target.
    Pairs {
        /// Upper-bound p-values on the grid and the break-even `Γ`.
        analysis: SignedRankSensitivity,
        /// The range over `Γ`.
        range: AssumptionRange,
    },
    /// [`MatchedDesign::PairVector`]: each coordinate's analysis and the range at the weakest.
    PairVector {
        /// One analysis per coordinate.
        analyses: Vec<SignedRankSensitivity>,
        /// The range over `Γ`.
        range: AssumptionRange,
    },
    /// [`MatchedDesign::Sets`]: the bound at every `Γ` of the grid and the break-even `Γ`.
    Sets {
        /// One bound per `Γ`, in grid order.
        grid: Vec<MatchedSetBound>,
        /// Largest `Γ` whose upper-bound p-value is at most the level; `None` when the test
        /// does not reject at `Γ = 1`.
        gamma_break_even: Option<f64>,
    },
}

impl MatchedSensitivityOutcome {
    /// What the measurement records say about the products of the unit this analysis ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(ProgramCell::MatchedDesignSensitivity)
    }
}

compiled_terminal! {
    /// A compiled Rosenbaum hidden-bias analysis of a supplied matched design.
    #[derive(Clone, Debug)]
    CompiledMatchedDesignSensitivity {
        design: MatchedDesign,
    }
}

/// Compile the hidden-bias analysis of `design`.
///
/// Nothing is ranked or bounded at compile; the program's identity covers the design, the grid
/// and the level.
///
/// # Errors
/// `public_builder_reentry` (detail [`MATCHED_REENTRY_DETAIL`]) inside a lowered dispatch.
pub fn compile_matched_design_sensitivity(
    design: MatchedDesign,
    ctx: &ExecutionContext,
) -> Result<CompiledMatchedDesignSensitivity, CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            detail = MATCHED_REENTRY_DETAIL,
            "a lowered dispatch executes its retained program; it does not compile another \
             matched-design sensitivity analysis"
        ));
    }
    let question = Declaration::new("antecedent.matched_design_sensitivity.v1")
        .field("design", &design)
        .finish();
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::MatchedDesignSensitivity,
        plan_id: "supplied.matched_design_sensitivity.v1",
        functional: FunctionalKind::IdentifiedSet,
        graph_class: "supplied_matched_design",
        question,
        evaluator: design.evaluator(),
        reading: Reading::Envelope,
        role: EvidenceRole::Observations,
        composition: design.composition(),
        decision: None,
        claim: Some(ClaimKind::Bounds),
    })?;
    Ok(CompiledMatchedDesignSensitivity { lowered, design })
}

impl CompiledMatchedDesignSensitivity {
    /// The declared design.
    #[must_use]
    pub const fn design(&self) -> &MatchedDesign {
        &self.design
    }

    /// Bound the design's randomization test under every hidden bias of the grid.
    ///
    /// # Errors
    /// The kernel's own refusals (a non-finite or all-zero difference, a malformed set, `Γ`
    /// below one, `alpha` outside `(0, 1)`, a coordinate count other than the target's, a
    /// cancelled context, an exact table the context does not admit), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<MatchedSensitivityOutcome, TerminalError<ValidationError>> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(match &self.design {
            MatchedDesign::Pairs { target, differences, gammas, alpha } => {
                let (analysis, range) =
                    rosenbaum_range(target.clone(), differences, gammas, *alpha, Some(&scoped))
                        .map_err(TerminalError::Kernel)?;
                Ok(MatchedSensitivityOutcome::Pairs { analysis, range })
            }
            MatchedDesign::PairVector { target, differences, gammas, alpha } => {
                let (analyses, range) = rosenbaum_vector_range(
                    target.clone(),
                    differences,
                    gammas,
                    *alpha,
                    Some(&scoped),
                )
                .map_err(TerminalError::Kernel)?;
                Ok(MatchedSensitivityOutcome::PairVector { analyses, range })
            }
            MatchedDesign::Sets { sets, score, gammas, alpha } => {
                let grid = gammas
                    .iter()
                    .map(|&gamma| matched_sets_upper_p(sets, *score, gamma))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(TerminalError::Kernel)?;
                let gamma_break_even =
                    matched_sets_break_even(sets, *score, *alpha).map_err(TerminalError::Kernel)?;
                Ok(MatchedSensitivityOutcome::Sets { grid, gamma_break_even })
            }
        })
    }
}

// --- supplied estimates ----------------------------------------------------------------------

/// An effect estimate a caller supplies, computed outside the library, and how its E-values are
/// read (`VanderWeele` and Ding 2017).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SuppliedEstimate {
    /// One estimate and its interval on `scale`.
    Scalar {
        /// The target the range is bound to.
        target: RefutationTarget,
        /// The estimate and its limits (a ratio scale) or standard error (a standardized mean
        /// difference).
        interval: EffectInterval,
        /// The scale of the estimate.
        scale: EffectScale,
    },
    /// One estimate per coordinate of a vector target, read at the weakest coordinate; under a
    /// component model the range is bound to that model's assumption.
    Vector {
        /// The vector target (one label per coordinate).
        target: RefutationTarget,
        /// One estimate and interval per coordinate, in the target's label order.
        coordinates: Vec<EffectInterval>,
        /// The scale of every estimate.
        scale: EffectScale,
        /// The setting the coordinates are read in, when they are mediation components or
        /// marginal structural model parameters.
        model: Option<ComponentModel>,
    },
    /// Posterior draws of every coordinate of a vector target.
    Posterior {
        /// The vector target (one label per coordinate).
        target: RefutationTarget,
        /// `draws[k]` are the draws of coordinate `k` on `scale`, aligned across coordinates.
        draws: Vec<Vec<f64>>,
        /// The scale of the draws.
        scale: EffectScale,
        /// Credible level of the limit E-values.
        level: f64,
        /// The setting the coordinates are read in.
        model: Option<ComponentModel>,
    },
}

impl SuppliedEstimate {
    /// Stable name of the analysis.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Scalar { .. } => "estimate",
            Self::Vector { .. } => "estimate_vector",
            Self::Posterior { .. } => "estimate_posterior",
        }
    }

    const fn evaluator(&self) -> &'static str {
        match self {
            Self::Scalar { .. } => "evalue_scales::evalue_range",
            Self::Vector { model: None, .. } => "vector_sensitivity::evalue_vector_range",
            Self::Vector { model: Some(_), .. } => "component_sensitivity::component_evalue_range",
            Self::Posterior { model: None, .. } => "vector_sensitivity::evalue_posterior_range",
            Self::Posterior { model: Some(_), .. } => {
                "component_sensitivity::component_evalue_posterior_range"
            }
        }
    }

    const fn reading(&self) -> Reading {
        match self {
            Self::Scalar { .. } | Self::Vector { .. } => Reading::Envelope,
            Self::Posterior { .. } => Reading::Posterior,
        }
    }

    fn composition(&self) -> Composition {
        match self {
            Self::Scalar { .. } => Composition::Single,
            Self::Vector { coordinates, .. } => {
                Composition::ScenarioSet { scenarios: coordinates.len() }
            }
            Self::Posterior { draws, .. } => Composition::ScenarioSet { scenarios: draws.len() },
        }
    }
}

/// The E-values of a supplied estimate.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SuppliedEValueOutcome {
    /// [`SuppliedEstimate::Scalar`].
    Scalar {
        /// The risk ratio, its limit nearest the null and their E-values.
        bounds: EValueBounds,
        /// The range over confounder strengths.
        range: AssumptionRange,
    },
    /// [`SuppliedEstimate::Vector`].
    Vector {
        /// Per coordinate E-values.
        bounds: Vec<EValueBounds>,
        /// The range, read at the weakest coordinate.
        range: AssumptionRange,
    },
    /// [`SuppliedEstimate::Posterior`].
    Posterior {
        /// Posterior medians, credible limits, E-values and retention probabilities.
        summary: PosteriorEValue,
        /// The range.
        range: AssumptionRange,
    },
}

impl SuppliedEValueOutcome {
    /// What the measurement records say about the products of the unit this analysis ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(ProgramCell::SuppliedEstimateEValue)
    }
}

compiled_terminal! {
    /// A compiled E-value analysis of an effect estimate a caller supplies.
    #[derive(Clone, Debug)]
    CompiledSuppliedEstimateEValue {
        estimate: SuppliedEstimate,
    }
}

/// Compile the E-value analysis of `estimate`.
///
/// # Errors
/// `public_builder_reentry` (detail [`EVALUE_REENTRY_DETAIL`]) inside a lowered dispatch.
pub fn compile_supplied_estimate_evalue(
    estimate: SuppliedEstimate,
    ctx: &ExecutionContext,
) -> Result<CompiledSuppliedEstimateEValue, CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            detail = EVALUE_REENTRY_DETAIL,
            "a lowered dispatch executes its retained program; it does not compile another \
             E-value analysis"
        ));
    }
    let question = Declaration::new("antecedent.supplied_estimate_evalue.v1")
        .field("estimate", &estimate)
        .finish();
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::SuppliedEstimateEValue,
        plan_id: "supplied.supplied_estimate_evalue.v1",
        functional: FunctionalKind::IdentifiedSet,
        graph_class: "supplied_effect_estimate",
        question,
        evaluator: estimate.evaluator(),
        reading: estimate.reading(),
        role: EvidenceRole::ChainSource,
        composition: estimate.composition(),
        decision: None,
        claim: Some(ClaimKind::Bounds),
    })?;
    Ok(CompiledSuppliedEstimateEValue { lowered, estimate })
}

impl CompiledSuppliedEstimateEValue {
    /// The declared estimate.
    #[must_use]
    pub const fn estimate(&self) -> &SuppliedEstimate {
        &self.estimate
    }

    /// The E-values of the estimate and the range over confounder strengths.
    ///
    /// # Errors
    /// The kernel's own refusals (a non-positive ratio, limits that do not bracket the estimate,
    /// a coordinate count other than the target's, misaligned or too few draws, a level outside
    /// `(0, 1)`), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<SuppliedEValueOutcome, TerminalError<ValidationError>> {
        let (_scoped, publication) = self.enter(ctx)?;
        publication.finish(match &self.estimate {
            SuppliedEstimate::Scalar { target, interval, scale } => {
                let (bounds, range) = evalue_range(target.clone(), *interval, *scale)
                    .map_err(TerminalError::Kernel)?;
                Ok(SuppliedEValueOutcome::Scalar { bounds, range })
            }
            SuppliedEstimate::Vector { target, coordinates, scale, model } => {
                let (bounds, range) = match model {
                    Some(model) => {
                        component_evalue_range(target.clone(), coordinates, *scale, *model)
                    }
                    None => evalue_vector_range(target.clone(), coordinates, *scale),
                }
                .map_err(TerminalError::Kernel)?;
                Ok(SuppliedEValueOutcome::Vector { bounds, range })
            }
            SuppliedEstimate::Posterior { target, draws, scale, level, model } => {
                let (summary, range) = match model {
                    Some(model) => component_evalue_posterior_range(
                        target.clone(),
                        draws,
                        *scale,
                        *level,
                        *model,
                    ),
                    None => evalue_posterior_range(target.clone(), draws, *scale, *level),
                }
                .map_err(TerminalError::Kernel)?;
                Ok(SuppliedEValueOutcome::Posterior { summary, range })
            }
        })
    }
}

// --- supplied omitted-variable-bias summaries ------------------------------------------------

/// A benchmark covariate's partial R²s, from which the strength of a confounder `kd` and `ky`
/// times as strong is bounded (Cinelli and Hazlett 2020).
#[derive(Clone, Debug, PartialEq)]
pub struct OvbBenchmark {
    /// The covariate's name.
    pub covariate: String,
    /// `R²_{D~Xj|X-j}`: the covariate's partial R² with the treatment.
    pub r2_treatment: f64,
    /// `R²_{Y~Xj|D,X-j}`: the covariate's partial R² with the outcome.
    pub r2_outcome: f64,
}

/// A regression summary a caller supplies, computed outside the library, and how its
/// omitted-variable bias is read (Cinelli and Hazlett 2020).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SuppliedOvb {
    /// One treatment coefficient with its standard error and residual degrees of freedom.
    Scalar {
        /// The target the range is bound to.
        target: RefutationTarget,
        /// The coefficient, its standard error and the residual degrees of freedom. The kernel
        /// refuses a non-finite estimate, a non-positive standard error and fewer than two
        /// degrees of freedom when the program runs.
        summary: LinearAdjustmentSummary,
        /// The share of the estimate to be explained away, at which the robustness value is read.
        q: f64,
        /// Level of the adjusted limit and of `RV_{q,α}`.
        alpha: f64,
        /// The share of residual outcome variance the extreme-scenario curve lets a confounder
        /// explain.
        r2yz_extreme: f64,
        /// Observed covariates the confounder's strength is compared with.
        benchmarks: Vec<OvbBenchmark>,
        /// How many times as strongly as a benchmark the confounder is related to the treatment.
        kd: f64,
        /// How many times as strongly as a benchmark the confounder is related to the outcome;
        /// `kd` when absent.
        ky: Option<f64>,
    },
    /// One coefficient per coordinate of a vector target, read at the weakest coordinate; under a
    /// component model the range is bound to that model's assumption.
    Vector {
        /// The vector target (one label per coordinate).
        target: RefutationTarget,
        /// One summary per coordinate, in the target's label order.
        summaries: Vec<LinearAdjustmentSummary>,
        /// The share of each estimate to be explained away.
        q: f64,
        /// Level of the adjusted limits.
        alpha: f64,
        /// The extreme outcome partial R².
        r2yz_extreme: f64,
        /// The setting the coordinates are read in, when they are mediation components or
        /// marginal structural model parameters.
        model: Option<ComponentModel>,
    },
    /// Posterior draws of every coefficient of a vector target with the scale of their bias.
    Posterior {
        /// The vector target (one label per coordinate).
        target: RefutationTarget,
        /// `coefficients[k][d]`: draw `d` of coordinate `k`.
        coefficients: Vec<Vec<f64>>,
        /// `bias_scale[k][d]`: `sd(Y_k | D, X) / sd(D | X)` in draw `d`.
        bias_scale: Vec<Vec<f64>>,
        /// Credible level of the limits.
        level: f64,
        /// The extreme outcome partial R².
        r2yz_extreme: f64,
        /// The setting the coordinates are read in.
        model: Option<ComponentModel>,
    },
}

impl SuppliedOvb {
    /// Stable name of the analysis.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Scalar { .. } => "summary",
            Self::Vector { .. } => "summary_vector",
            Self::Posterior { .. } => "summary_posterior",
        }
    }

    const fn evaluator(&self) -> &'static str {
        match self {
            Self::Scalar { .. } => "omitted_variable_bias::ovb_range",
            Self::Vector { model: None, .. } => "vector_sensitivity::ovb_vector_range",
            Self::Vector { model: Some(_), .. } => "component_sensitivity::component_ovb_range",
            Self::Posterior { model: None, .. } => "vector_sensitivity::ovb_posterior_range",
            Self::Posterior { model: Some(_), .. } => {
                "component_sensitivity::component_ovb_posterior_range"
            }
        }
    }

    const fn reading(&self) -> Reading {
        match self {
            Self::Scalar { .. } | Self::Vector { .. } => Reading::Envelope,
            Self::Posterior { .. } => Reading::Posterior,
        }
    }

    fn composition(&self) -> Composition {
        match self {
            Self::Scalar { .. } => Composition::Single,
            Self::Vector { summaries, .. } => {
                Composition::ScenarioSet { scenarios: summaries.len() }
            }
            Self::Posterior { coefficients, .. } => {
                Composition::ScenarioSet { scenarios: coefficients.len() }
            }
        }
    }
}

/// The coefficient adjusted for a confounder bounded by one benchmark covariate.
#[derive(Clone, Debug, PartialEq)]
pub struct OvbBenchmarkAdjustment {
    /// The covariate's name.
    pub covariate: String,
    /// The confounder's bounded partial R²s and the multipliers they came from.
    pub bound: BenchmarkBound,
    /// The coefficient adjusted for a confounder at the bound.
    pub adjusted_estimate: f64,
    /// The standard error adjusted for a confounder at the bound.
    pub adjusted_standard_error: f64,
}

/// The omitted-variable-bias analysis of a supplied summary.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SuppliedOvbOutcome {
    /// [`SuppliedOvb::Scalar`].
    Scalar {
        /// The validated summary.
        summary: LinearAdjustmentSummary,
        /// One adjustment per benchmark, in order.
        benchmarks: Vec<OvbBenchmarkAdjustment>,
        /// The extreme-scenario range and its break-even robustness values.
        range: AssumptionRange,
    },
    /// [`SuppliedOvb::Vector`].
    Vector {
        /// The validated summaries, one per coordinate.
        summaries: Vec<LinearAdjustmentSummary>,
        /// The range, read at the weakest coordinate.
        range: AssumptionRange,
    },
    /// [`SuppliedOvb::Posterior`].
    Posterior {
        /// The range.
        range: AssumptionRange,
    },
}

impl SuppliedOvbOutcome {
    /// What the measurement records say about the products of the unit this analysis ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(ProgramCell::SuppliedOmittedVariableBias)
    }
}

compiled_terminal! {
    /// A compiled omitted-variable-bias analysis of a regression summary a caller supplies.
    #[derive(Clone, Debug)]
    CompiledSuppliedOmittedVariableBias {
        summary: SuppliedOvb,
    }
}

/// Compile the omitted-variable-bias analysis of `summary`.
///
/// # Errors
/// `public_builder_reentry` (detail [`OVB_REENTRY_DETAIL`]) inside a lowered dispatch.
pub fn compile_supplied_omitted_variable_bias(
    summary: SuppliedOvb,
    ctx: &ExecutionContext,
) -> Result<CompiledSuppliedOmittedVariableBias, CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            detail = OVB_REENTRY_DETAIL,
            "a lowered dispatch executes its retained program; it does not compile another \
             omitted-variable-bias analysis"
        ));
    }
    let question = Declaration::new("antecedent.supplied_omitted_variable_bias.v1")
        .field("summary", &summary)
        .finish();
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::SuppliedOmittedVariableBias,
        plan_id: "supplied.supplied_omitted_variable_bias.v1",
        functional: FunctionalKind::IdentifiedSet,
        graph_class: "supplied_regression_summary",
        question,
        evaluator: summary.evaluator(),
        reading: summary.reading(),
        role: EvidenceRole::Observations,
        composition: summary.composition(),
        decision: None,
        claim: Some(ClaimKind::Bounds),
    })?;
    Ok(CompiledSuppliedOmittedVariableBias { lowered, summary })
}

impl CompiledSuppliedOmittedVariableBias {
    /// The declared summary.
    #[must_use]
    pub const fn summary(&self) -> &SuppliedOvb {
        &self.summary
    }

    /// The partial-R² range of the summary and, for a scalar summary, the coefficient adjusted
    /// for each benchmark.
    ///
    /// # Errors
    /// The kernel's own refusals (a non-finite estimate, a non-positive standard error, fewer
    /// than two degrees of freedom, `q` not positive, `alpha` outside `(0, 1)`, an extreme
    /// outcome partial R² outside `(0, 1]`, a benchmark partial R² outside `[0, 1)`, a
    /// non-positive multiplier, a coordinate count other than the target's, misaligned or
    /// non-finite draws, a level outside `(0, 1)`), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<SuppliedOvbOutcome, TerminalError<ValidationError>> {
        let (_scoped, publication) = self.enter(ctx)?;
        publication.finish(match &self.summary {
            SuppliedOvb::Scalar { target, summary, q, alpha, r2yz_extreme, benchmarks, kd, ky } => {
                let summary = LinearAdjustmentSummary::new(
                    summary.estimate,
                    summary.standard_error,
                    summary.dof,
                )
                .map_err(TerminalError::Kernel)?;
                let range = ovb_range(target.clone(), &summary, *q, *alpha, *r2yz_extreme)
                    .map_err(TerminalError::Kernel)?;
                let ky = ky.unwrap_or(*kd);
                let mut adjustments = Vec::with_capacity(benchmarks.len());
                for benchmark in benchmarks {
                    let bound =
                        benchmark_bound(benchmark.r2_treatment, benchmark.r2_outcome, *kd, ky)
                            .map_err(TerminalError::Kernel)?;
                    adjustments.push(OvbBenchmarkAdjustment {
                        covariate: benchmark.covariate.clone(),
                        bound,
                        adjusted_estimate: summary.adjusted_estimate(bound.r2dz, bound.r2yz),
                        adjusted_standard_error: summary
                            .adjusted_standard_error(bound.r2dz, bound.r2yz),
                    });
                }
                Ok(SuppliedOvbOutcome::Scalar { summary, benchmarks: adjustments, range })
            }
            SuppliedOvb::Vector { target, summaries, q, alpha, r2yz_extreme, model } => {
                let summaries: Vec<LinearAdjustmentSummary> = summaries
                    .iter()
                    .map(|s| LinearAdjustmentSummary::new(s.estimate, s.standard_error, s.dof))
                    .collect::<Result<_, _>>()
                    .map_err(TerminalError::Kernel)?;
                let range = match model {
                    Some(model) => component_ovb_range(
                        target.clone(),
                        &summaries,
                        *q,
                        *alpha,
                        *r2yz_extreme,
                        *model,
                    ),
                    None => ovb_vector_range(target.clone(), &summaries, *q, *alpha, *r2yz_extreme),
                }
                .map_err(TerminalError::Kernel)?;
                Ok(SuppliedOvbOutcome::Vector { summaries, range })
            }
            SuppliedOvb::Posterior {
                target,
                coefficients,
                bias_scale,
                level,
                r2yz_extreme,
                model,
            } => {
                let posterior = OvbPosterior { coefficients, bias_scale };
                let range = match model {
                    Some(model) => component_ovb_posterior_range(
                        target.clone(),
                        &posterior,
                        *level,
                        *r2yz_extreme,
                        *model,
                    ),
                    None => ovb_posterior_range(target.clone(), &posterior, *level, *r2yz_extreme),
                }
                .map_err(TerminalError::Kernel)?;
                Ok(SuppliedOvbOutcome::Posterior { range })
            }
        })
    }
}

// --- supplied mediation summaries -------------------------------------------------------------

/// Mediation summaries a caller supplies, computed outside the library, and how their
/// sensitivity is read (Imai, Keele and Yamamoto 2010; Cinelli and Hazlett 2020).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SuppliedMediation {
    /// Posterior draws of the regression summaries of every coordinate (an outcome or a
    /// horizon): the mediator-regression coefficient, the two residual standard deviations,
    /// their residual correlation and the total-effect coefficient, coordinate-major
    /// (`[k][d]`), read through the mediator-outcome error correlation.
    Posterior {
        /// The vector target the range is bound to (one label per coordinate).
        target: RefutationTarget,
        /// `beta_mediator[k][d]`: the treatment coefficient of the mediator regression.
        beta_mediator: Vec<Vec<f64>>,
        /// `sigma_total[k][d]`: the residual standard deviation of the total-effect regression.
        sigma_total: Vec<Vec<f64>>,
        /// `sigma_mediator[k][d]`: the residual standard deviation of the mediator regression.
        sigma_mediator: Vec<Vec<f64>>,
        /// `rho_tilde[k][d]`: the correlation of the two residuals.
        rho_tilde: Vec<Vec<f64>>,
        /// `total_effect[k][d]`: the treatment coefficient of the total-effect regression.
        total_effect: Vec<Vec<f64>>,
        /// The component the range is about.
        component: MediationComponent,
        /// Credible level of the limit break-even.
        level: f64,
    },
    /// The regression summaries and total effect of every coordinate, read through the
    /// mediator-outcome error correlation at the weakest coordinate.
    Components {
        /// The vector target (one label per coordinate).
        target: RefutationTarget,
        /// One set of summaries per coordinate, in the target's label order. The kernel refuses
        /// a non-finite value, a non-positive residual standard deviation and a residual
        /// correlation outside `(-1, 1)` when the program runs.
        coordinates: Vec<MediationComponents>,
        /// The component the range is about.
        component: MediationComponent,
    },
    /// The three path coefficients of every coordinate, read through the partial R² of a
    /// confounder of the path at the weakest coordinate.
    Paths {
        /// The vector target (one label per coordinate).
        target: RefutationTarget,
        /// One set of path summaries per coordinate, in the target's label order.
        coordinates: Vec<MediationPaths>,
        /// The path the range is about.
        path: MediationPath,
        /// The share of each estimate to be explained away.
        q: f64,
        /// Level of the adjusted limits.
        alpha: f64,
        /// The extreme outcome partial R².
        r2yz_extreme: f64,
    },
}

impl SuppliedMediation {
    /// Stable name of the analysis.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Posterior { .. } => "mediation_posterior",
            Self::Components { .. } => "mediation_components",
            Self::Paths { .. } => "mediation_paths",
        }
    }

    const fn evaluator(&self) -> &'static str {
        match self {
            Self::Posterior { .. } => "component_sensitivity::mediation_posterior_range",
            Self::Components { .. } => "component_sensitivity::mediation_vector_range",
            Self::Paths { .. } => "component_sensitivity::mediation_path_ovb_range",
        }
    }

    const fn reading(&self) -> Reading {
        match self {
            Self::Posterior { .. } => Reading::Posterior,
            Self::Components { .. } | Self::Paths { .. } => Reading::Envelope,
        }
    }

    fn composition(&self) -> Composition {
        match self {
            Self::Posterior { beta_mediator, .. } => {
                Composition::ScenarioSet { scenarios: beta_mediator.len() }
            }
            Self::Components { coordinates, .. } => {
                Composition::ScenarioSet { scenarios: coordinates.len() }
            }
            Self::Paths { coordinates, .. } => {
                Composition::ScenarioSet { scenarios: coordinates.len() }
            }
        }
    }
}

/// The mediation sensitivity analysis of supplied summaries.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SuppliedMediationOutcome {
    /// [`SuppliedMediation::Posterior`].
    Posterior {
        /// The range, read at the weakest coordinate.
        range: AssumptionRange,
    },
    /// [`SuppliedMediation::Components`].
    Components {
        /// The validated summaries, one set per coordinate.
        coordinates: Vec<MediationComponents>,
        /// The range, read at the weakest coordinate.
        range: AssumptionRange,
    },
    /// [`SuppliedMediation::Paths`].
    Paths {
        /// The validated path summaries, one set per coordinate.
        coordinates: Vec<MediationPaths>,
        /// The range, read at the weakest coordinate.
        range: AssumptionRange,
    },
}

impl SuppliedMediationOutcome {
    /// The assumption range.
    #[must_use]
    pub const fn range(&self) -> &AssumptionRange {
        match self {
            Self::Posterior { range }
            | Self::Components { range, .. }
            | Self::Paths { range, .. } => range,
        }
    }

    /// What the measurement records say about the products of the unit this analysis ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(ProgramCell::SuppliedMediationSensitivity)
    }
}

compiled_terminal! {
    /// A compiled mediation sensitivity analysis of summaries a caller supplies.
    #[derive(Clone, Debug)]
    CompiledSuppliedMediationSensitivity {
        mediation: SuppliedMediation,
    }
}

/// Compile the mediation sensitivity analysis of `mediation`.
///
/// # Errors
/// `public_builder_reentry` (detail [`MEDIATION_REENTRY_DETAIL`]) inside a lowered dispatch.
pub fn compile_supplied_mediation_sensitivity(
    mediation: SuppliedMediation,
    ctx: &ExecutionContext,
) -> Result<CompiledSuppliedMediationSensitivity, CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            detail = MEDIATION_REENTRY_DETAIL,
            "a lowered dispatch executes its retained program; it does not compile another \
             mediation sensitivity analysis"
        ));
    }
    let question = Declaration::new("antecedent.supplied_mediation_sensitivity.v1")
        .field("mediation", &mediation)
        .finish();
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::SuppliedMediationSensitivity,
        plan_id: "supplied.supplied_mediation_sensitivity.v1",
        functional: FunctionalKind::IdentifiedSet,
        graph_class: "supplied_mediation_summary",
        question,
        evaluator: mediation.evaluator(),
        reading: mediation.reading(),
        role: EvidenceRole::Observations,
        composition: mediation.composition(),
        decision: None,
        claim: Some(ClaimKind::Bounds),
    })?;
    Ok(CompiledSuppliedMediationSensitivity { lowered, mediation })
}

impl CompiledSuppliedMediationSensitivity {
    /// The declared summaries.
    #[must_use]
    pub const fn mediation(&self) -> &SuppliedMediation {
        &self.mediation
    }

    /// The range of the summaries over the mediator-outcome error correlation or the partial R²
    /// of a path confounder, read at the weakest coordinate.
    ///
    /// # Errors
    /// The kernel's own refusals (a non-finite summary, a non-positive residual standard
    /// deviation, a residual correlation outside `(-1, 1)`, a coordinate count other than the
    /// target's, misaligned or too few draws, a level outside `(0, 1)`, a coordinate whose
    /// component is zero at no error correlation, `q` not positive, `alpha` outside `(0, 1)`, an
    /// extreme outcome partial R² outside `(0, 1]`, a non-positive standard error or fewer than
    /// two degrees of freedom), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<SuppliedMediationOutcome, TerminalError<ValidationError>> {
        let (_scoped, publication) = self.enter(ctx)?;
        publication.finish(match &self.mediation {
            SuppliedMediation::Posterior {
                target,
                beta_mediator,
                sigma_total,
                sigma_mediator,
                rho_tilde,
                total_effect,
                component,
                level,
            } => {
                let posterior = MediationPosterior {
                    beta_mediator,
                    sigma_total,
                    sigma_mediator,
                    rho_tilde,
                    total_effect,
                };
                let range =
                    mediation_posterior_range(target.clone(), &posterior, *component, *level)
                        .map_err(TerminalError::Kernel)?;
                Ok(SuppliedMediationOutcome::Posterior { range })
            }
            SuppliedMediation::Components { target, coordinates, component } => {
                let coordinates: Vec<MediationComponents> = coordinates
                    .iter()
                    .map(|c| MediationComponents::new(c.mediation, c.total_effect))
                    .collect::<Result<_, _>>()
                    .map_err(TerminalError::Kernel)?;
                let range = mediation_vector_range(target.clone(), &coordinates, *component)
                    .map_err(TerminalError::Kernel)?;
                Ok(SuppliedMediationOutcome::Components { coordinates, range })
            }
            SuppliedMediation::Paths { target, coordinates, path, q, alpha, r2yz_extreme } => {
                let checked = |s: &LinearAdjustmentSummary| {
                    LinearAdjustmentSummary::new(s.estimate, s.standard_error, s.dof)
                };
                let coordinates: Vec<MediationPaths> = coordinates
                    .iter()
                    .map(|paths| {
                        Ok(MediationPaths {
                            treatment_mediator: checked(&paths.treatment_mediator)?,
                            mediator_outcome: checked(&paths.mediator_outcome)?,
                            treatment_outcome: checked(&paths.treatment_outcome)?,
                        })
                    })
                    .collect::<Result<_, ValidationError>>()
                    .map_err(TerminalError::Kernel)?;
                let range = mediation_path_ovb_range(
                    target.clone(),
                    &coordinates,
                    *path,
                    *q,
                    *alpha,
                    *r2yz_extreme,
                )
                .map_err(TerminalError::Kernel)?;
                Ok(SuppliedMediationOutcome::Paths { coordinates, range })
            }
        })
    }
}

// --- supplied marginal structural model rows --------------------------------------------------

/// The outcome, the exposure columns and the subject weights of a marginal structural model,
/// computed outside the library, with the confounding strength its exposure parameters are read
/// at (Cinelli and Hazlett 2020).
///
/// The model `outcome ~ 1 + exposures` is fitted by weighted least squares with the subject
/// `weights` held fixed, and a heteroskedasticity-robust (HC1) standard error with the effective
/// degrees of freedom of the weights.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SuppliedMsmParameters {
    /// The target the range is bound to (one label per exposure column).
    pub target: RefutationTarget,
    /// One outcome per subject.
    pub outcome: Vec<f64>,
    /// `exposures[j]`: the `j`-th exposure column of the model, one entry per subject.
    pub exposures: Vec<Vec<f64>>,
    /// One non-negative weight per subject (for example a stabilized inverse-probability weight).
    pub weights: Vec<f64>,
    /// The share of each parameter to be explained away, at which the robustness value is read.
    pub q: f64,
    /// Level of the adjusted limits and of `RV_{q,α}`.
    pub alpha: f64,
    /// The share of residual outcome variance the extreme-scenario curve lets a confounder
    /// explain.
    pub r2yz_extreme: f64,
}

impl SuppliedMsmParameters {
    /// The rows of a marginal structural model and the strength the parameters are read at.
    #[must_use]
    pub const fn new(
        target: RefutationTarget,
        outcome: Vec<f64>,
        exposures: Vec<Vec<f64>>,
        weights: Vec<f64>,
        q: f64,
        alpha: f64,
        r2yz_extreme: f64,
    ) -> Self {
        Self { target, outcome, exposures, weights, q, alpha, r2yz_extreme }
    }
}

/// The partial-R² analysis of the exposure parameters of a supplied marginal structural model.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SuppliedMsmParametersOutcome {
    /// The weighted least-squares summary of each exposure parameter, in column order.
    pub summaries: Vec<LinearAdjustmentSummary>,
    /// The extreme-scenario range, read at the weakest parameter.
    pub range: AssumptionRange,
}

impl SuppliedMsmParametersOutcome {
    /// What the measurement records say about the products of the unit this analysis ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(ProgramCell::SuppliedMsmParameterSensitivity)
    }
}

compiled_terminal! {
    /// A compiled partial-R² sensitivity analysis of the exposure parameters of a marginal
    /// structural model whose rows and weights a caller supplies.
    #[derive(Clone, Debug)]
    CompiledSuppliedMsmParameterSensitivity {
        rows: SuppliedMsmParameters,
    }
}

/// Compile the partial-R² sensitivity analysis of the exposure parameters of `rows`.
///
/// # Errors
/// `public_builder_reentry` (detail [`MSM_PARAMETER_REENTRY_DETAIL`]) inside a lowered
/// dispatch.
pub fn compile_supplied_msm_parameter_sensitivity(
    rows: SuppliedMsmParameters,
    ctx: &ExecutionContext,
) -> Result<CompiledSuppliedMsmParameterSensitivity, CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            detail = MSM_PARAMETER_REENTRY_DETAIL,
            "a lowered dispatch executes its retained program; it does not compile another \
             marginal structural model parameter sensitivity analysis"
        ));
    }
    let question = Declaration::new("antecedent.supplied_msm_parameter_sensitivity.v1")
        .field("rows", &rows)
        .finish();
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::SuppliedMsmParameterSensitivity,
        plan_id: "supplied.supplied_msm_parameter_sensitivity.v1",
        functional: FunctionalKind::IdentifiedSet,
        graph_class: "supplied_msm_rows",
        question,
        evaluator: "component_sensitivity::msm_parameter_fit",
        reading: Reading::Envelope,
        role: EvidenceRole::Observations,
        composition: Composition::ScenarioSet { scenarios: rows.exposures.len() },
        decision: None,
        claim: Some(ClaimKind::Bounds),
    })?;
    Ok(CompiledSuppliedMsmParameterSensitivity { lowered, rows })
}

impl CompiledSuppliedMsmParameterSensitivity {
    /// The declared rows.
    #[must_use]
    pub const fn rows(&self) -> &SuppliedMsmParameters {
        &self.rows
    }

    /// The weighted least-squares fit of the marginal structural model and the partial-R² range
    /// of its exposure parameters, read at the weakest.
    ///
    /// # Errors
    /// The kernels' own refusals (misaligned or non-finite rows, a negative weight or none
    /// positive, no exposure column, a rank-deficient design, fewer than two effective residual
    /// degrees of freedom, a parameter count other than the target's, `q` not positive, `alpha`
    /// outside `(0, 1)`, an extreme outcome partial R² outside `(0, 1]`), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<SuppliedMsmParametersOutcome, TerminalError<ValidationError>> {
        let (_scoped, publication) = self.enter(ctx)?;
        let rows = &self.rows;
        let result = msm_parameter_fit(&rows.outcome, &rows.exposures, &rows.weights).and_then(
            |summaries| {
                let range = component_ovb_range(
                    rows.target.clone(),
                    &summaries,
                    rows.q,
                    rows.alpha,
                    rows.r2yz_extreme,
                    ComponentModel::MarginalStructural,
                )?;
                Ok(SuppliedMsmParametersOutcome { summaries, range })
            },
        );
        publication.finish(result.map_err(TerminalError::Kernel))
    }
}

// --- supplied posterior-draw target checks ----------------------------------------------------

/// Posterior draws of a target vector under a baseline prior and under alternative priors, which
/// a caller supplies; the check measures how far the posterior moves.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SuppliedPriorSensitivity {
    /// The target the draws are of.
    pub target: RefutationTarget,
    /// Baseline posterior draws of the target (`s × k`, row-major).
    pub baseline: Vec<f64>,
    /// Posterior draws of the target under each alternative prior, with the alternative's label
    /// (each `s_a × k`, row-major).
    pub alternatives: Vec<(Arc<str>, Vec<f64>)>,
    /// Largest shift the caller accepts, in baseline posterior standard deviations.
    pub tolerance: f64,
}

impl SuppliedPriorSensitivity {
    /// The draws of `target` under the baseline and the alternative priors.
    #[must_use]
    pub const fn new(
        target: RefutationTarget,
        baseline: Vec<f64>,
        alternatives: Vec<(Arc<str>, Vec<f64>)>,
        tolerance: f64,
    ) -> Self {
        Self { target, baseline, alternatives, tolerance }
    }
}

/// The observed target, posterior draws of the target and the target recomputed on data
/// replicated from each draw, which a caller supplies; the check compares them.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SuppliedPosteriorPredictive {
    /// The target the draws are of.
    pub target: RefutationTarget,
    /// The target recomputed on the observed data (`k`).
    pub observed: Vec<f64>,
    /// Posterior draws of the target (`s × k`, row-major).
    pub draws: Vec<f64>,
    /// For each draw, the target recomputed on data replicated from that draw (`s × k`).
    pub replicated: Vec<f64>,
    /// Diagnostic threshold of the sampled posterior-predictive tail fraction; not a calibrated
    /// significance level.
    pub alpha: f64,
}

impl SuppliedPosteriorPredictive {
    /// The observed target with the draws and replicates compared with it.
    #[must_use]
    pub const fn new(
        target: RefutationTarget,
        observed: Vec<f64>,
        draws: Vec<f64>,
        replicated: Vec<f64>,
        alpha: f64,
    ) -> Self {
        Self { target, observed, draws, replicated, alpha }
    }
}

compiled_terminal! {
    /// A compiled prior-sensitivity check of posterior draws a caller supplies.
    #[derive(Clone, Debug)]
    CompiledSuppliedPriorSensitivityTarget {
        draws: SuppliedPriorSensitivity,
    }
}

/// Compile the prior-sensitivity check of `draws`.
///
/// # Errors
/// `public_builder_reentry` (detail [`PRIOR_SENSITIVITY_REENTRY_DETAIL`]) inside a lowered
/// dispatch.
pub fn compile_supplied_prior_sensitivity_target(
    draws: SuppliedPriorSensitivity,
    ctx: &ExecutionContext,
) -> Result<CompiledSuppliedPriorSensitivityTarget, CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            detail = PRIOR_SENSITIVITY_REENTRY_DETAIL,
            "a lowered dispatch executes its retained program; it does not compile another \
             prior-sensitivity check"
        ));
    }
    let question = Declaration::new("antecedent.supplied_prior_sensitivity_target.v1")
        .field("draws", &draws)
        .finish();
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::SuppliedPriorSensitivityTarget,
        plan_id: "supplied.supplied_prior_sensitivity_target.v1",
        functional: FunctionalKind::InterventionalDistribution,
        graph_class: "supplied_posterior_draws",
        question,
        evaluator: "bayesian::prior_sensitivity_target_check",
        reading: Reading::Posterior,
        role: EvidenceRole::Observations,
        composition: Composition::ScenarioSet { scenarios: draws.alternatives.len() },
        decision: None,
        claim: None,
    })?;
    Ok(CompiledSuppliedPriorSensitivityTarget { lowered, draws })
}

impl CompiledSuppliedPriorSensitivityTarget {
    /// The declared draws.
    #[must_use]
    pub const fn draws(&self) -> &SuppliedPriorSensitivity {
        &self.draws
    }

    /// What the measurement records say about the products of the unit this check runs under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(ProgramCell::SuppliedPriorSensitivityTarget)
    }

    /// The largest shift of an alternative posterior of the whole target from the baseline, in
    /// baseline posterior standard deviations, and whether it is within the declared tolerance.
    ///
    /// # Errors
    /// The kernel's own refusals (no alternative, too few baseline draws for a covariance,
    /// mismatched dimensions, a non-positive tolerance, non-finite draws), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<TargetRefutationReport, TerminalError<ValidationError>> {
        let (_scoped, publication) = self.enter(ctx)?;
        publication.finish(
            prior_sensitivity_target_check(&PriorSensitivityTarget {
                target: &self.draws.target,
                baseline: &self.draws.baseline,
                alternatives: &self.draws.alternatives,
                tolerance: self.draws.tolerance,
            })
            .map_err(TerminalError::Kernel),
        )
    }
}

compiled_terminal! {
    /// A compiled posterior-predictive check of posterior draws and replicates a caller supplies.
    #[derive(Clone, Debug)]
    CompiledSuppliedPosteriorPredictiveTarget {
        draws: SuppliedPosteriorPredictive,
    }
}

/// Compile the posterior-predictive check of `draws`.
///
/// # Errors
/// `public_builder_reentry` (detail [`POSTERIOR_PREDICTIVE_REENTRY_DETAIL`]) inside a lowered
/// dispatch.
pub fn compile_supplied_posterior_predictive_target(
    draws: SuppliedPosteriorPredictive,
    ctx: &ExecutionContext,
) -> Result<CompiledSuppliedPosteriorPredictiveTarget, CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            detail = POSTERIOR_PREDICTIVE_REENTRY_DETAIL,
            "a lowered dispatch executes its retained program; it does not compile another \
             posterior-predictive check"
        ));
    }
    let question = Declaration::new("antecedent.supplied_posterior_predictive_target.v1")
        .field("draws", &draws)
        .finish();
    let target_dimension = draws.target.dimension().max(1);
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::SuppliedPosteriorPredictiveTarget,
        plan_id: "supplied.supplied_posterior_predictive_target.v1",
        functional: FunctionalKind::InterventionalDistribution,
        graph_class: "supplied_posterior_draws",
        question,
        evaluator: "bayesian::posterior_predictive_target_check",
        reading: Reading::Posterior,
        role: EvidenceRole::Observations,
        composition: Composition::ScenarioSet { scenarios: draws.draws.len() / target_dimension },
        decision: None,
        claim: None,
    })?;
    Ok(CompiledSuppliedPosteriorPredictiveTarget { lowered, draws })
}

impl CompiledSuppliedPosteriorPredictiveTarget {
    /// The declared draws.
    #[must_use]
    pub const fn draws(&self) -> &SuppliedPosteriorPredictive {
        &self.draws
    }

    /// What the measurement records say about the products of the unit this check runs under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(ProgramCell::SuppliedPosteriorPredictiveTarget)
    }

    /// The share of posterior draws whose replicated target is at least as far from the draw as
    /// the observed target is, and whether it reaches the diagnostic threshold.
    ///
    /// # Errors
    /// The kernel's own refusals (mismatched dimensions, too few draws, a degenerate replicate
    /// covariance, `alpha` outside `(0, 1)`, non-finite values), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<TargetRefutationReport, TerminalError<ValidationError>> {
        let (_scoped, publication) = self.enter(ctx)?;
        publication.finish(
            posterior_predictive_target_check(&PosteriorPredictiveTarget {
                target: &self.draws.target,
                observed: &self.draws.observed,
                draws: &self.draws.draws,
                replicated: &self.draws.replicated,
                alpha: self.draws.alpha,
            })
            .map_err(TerminalError::Kernel),
        )
    }
}

// --- canonical identity of the declared inputs -----------------------------------------------

/// A target is its canonical identity: the digest of its family, quadrant, labels and source.
struct Target<'a>(&'a RefutationTarget);

impl Canonical for Target<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.bytes(self.0.identity());
    }
}

/// A matched set: its outcomes in order (the treated index points into them), then the index.
struct Set<'a>(&'a MatchedSet);

impl Canonical for Set<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.0.outcomes.encode(out);
        out.word(self.0.treated as u64);
    }
}

/// The within-set score.
fn score_tag(score: MatchedSetScore) -> &'static str {
    match score {
        MatchedSetScore::Outcomes => "outcomes",
        MatchedSetScore::AlignedRanks => "aligned_ranks",
    }
}

impl Canonical for MatchedDesign {
    fn encode(&self, out: &mut CanonicalWriter) {
        // Differences, coordinates and sets are ordered: the ranks, the coordinates' labels and
        // the aligned ranks follow their order. The grid is ordered: results follow it.
        match self {
            Self::Pairs { target, differences, gammas, alpha } => {
                variant(out, "pairs");
                Target(target).encode(out);
                differences.encode(out);
                gammas.encode(out);
                alpha.encode(out);
            }
            Self::PairVector { target, differences, gammas, alpha } => {
                variant(out, "pair_vector");
                Target(target).encode(out);
                differences.encode(out);
                gammas.encode(out);
                alpha.encode(out);
            }
            Self::Sets { sets, score, gammas, alpha } => {
                variant(out, "sets").text(score_tag(*score));
                out.word(sets.len() as u64);
                for set in sets {
                    Set(set).encode(out);
                }
                gammas.encode(out);
                alpha.encode(out);
            }
        }
    }
}

/// An effect interval: its form, the estimate, then the limits or the standard error.
struct Interval<'a>(&'a EffectInterval);

impl Canonical for Interval<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self.0 {
            EffectInterval::Ratio { estimate, lower, upper } => {
                variant(out, "ratio");
                estimate.encode(out);
                lower.encode(out);
                upper.encode(out);
            }
            EffectInterval::Standardized { estimate, standard_error } => {
                variant(out, "standardized");
                estimate.encode(out);
                standard_error.encode(out);
            }
        }
    }
}

/// The setting the coordinates are read in, or none.
fn model_tag(model: Option<ComponentModel>) -> &'static str {
    match model {
        None => "effect",
        Some(ComponentModel::Mediation) => "mediation",
        Some(ComponentModel::MarginalStructural) => "marginal_structural",
    }
}

impl Canonical for SuppliedEstimate {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Scalar { target, interval, scale } => {
                variant(out, "scalar").text(scale.as_str());
                Target(target).encode(out);
                Interval(interval).encode(out);
            }
            Self::Vector { target, coordinates, scale, model } => {
                // Ordered: one coordinate per target label, in label order.
                variant(out, "vector").text(scale.as_str()).text(model_tag(*model));
                Target(target).encode(out);
                out.word(coordinates.len() as u64);
                for coordinate in coordinates {
                    Interval(coordinate).encode(out);
                }
            }
            Self::Posterior { target, draws, scale, level, model } => {
                // Ordered: draws are aligned across coordinates, and the joint retention
                // probability reads them draw by draw.
                variant(out, "posterior").text(scale.as_str()).text(model_tag(*model));
                Target(target).encode(out);
                draws.encode(out);
                level.encode(out);
            }
        }
    }
}

/// A regression summary: the coefficient, its standard error, then the degrees of freedom.
struct Summary<'a>(&'a LinearAdjustmentSummary);

impl Canonical for Summary<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.0.estimate.encode(out);
        self.0.standard_error.encode(out);
        self.0.dof.encode(out);
    }
}

impl Canonical for SuppliedOvb {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Scalar { target, summary, q, alpha, r2yz_extreme, benchmarks, kd, ky } => {
                variant(out, "scalar");
                Target(target).encode(out);
                Summary(summary).encode(out);
                q.encode(out);
                alpha.encode(out);
                r2yz_extreme.encode(out);
                // Ordered: results follow the benchmark order.
                out.word(benchmarks.len() as u64);
                for benchmark in benchmarks {
                    benchmark.covariate.encode(out);
                    benchmark.r2_treatment.encode(out);
                    benchmark.r2_outcome.encode(out);
                }
                kd.encode(out);
                ky.encode(out);
            }
            Self::Vector { target, summaries, q, alpha, r2yz_extreme, model } => {
                // Ordered: one summary per target label, in label order.
                variant(out, "vector").text(model_tag(*model));
                Target(target).encode(out);
                out.word(summaries.len() as u64);
                for summary in summaries {
                    Summary(summary).encode(out);
                }
                q.encode(out);
                alpha.encode(out);
                r2yz_extreme.encode(out);
            }
            Self::Posterior { target, coefficients, bias_scale, level, r2yz_extreme, model } => {
                // Ordered: draws are aligned across coordinates and with the bias scale.
                variant(out, "posterior").text(model_tag(*model));
                Target(target).encode(out);
                coefficients.encode(out);
                bias_scale.encode(out);
                level.encode(out);
                r2yz_extreme.encode(out);
            }
        }
    }
}

/// The component of a mediation analysis a range is about.
const fn component_tag(component: MediationComponent) -> &'static str {
    match component {
        MediationComponent::Indirect => "indirect",
        MediationComponent::Direct => "direct",
    }
}

/// The path of a mediation analysis a range is about.
const fn path_tag(path: MediationPath) -> &'static str {
    match path {
        MediationPath::TreatmentMediator => "treatment_mediator",
        MediationPath::MediatorOutcome => "mediator_outcome",
        MediationPath::TreatmentOutcome => "treatment_outcome",
        MediationPath::Indirect => "indirect",
    }
}

/// The mediation summaries of one coordinate: the mediator-regression coefficient, the two
/// residual standard deviations, their correlation, then the total effect.
struct Components<'a>(&'a MediationComponents);

impl Canonical for Components<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.0.mediation.beta_mediator.encode(out);
        self.0.mediation.sigma_total.encode(out);
        self.0.mediation.sigma_mediator.encode(out);
        self.0.mediation.rho_tilde.encode(out);
        self.0.total_effect.encode(out);
    }
}

impl Canonical for SuppliedMediation {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Posterior {
                target,
                beta_mediator,
                sigma_total,
                sigma_mediator,
                rho_tilde,
                total_effect,
                component,
                level,
            } => {
                // Ordered: draws are aligned across the five summaries and, within a summary,
                // across coordinates in label order; the joint retention reads them draw by draw.
                variant(out, "posterior").text(component_tag(*component));
                Target(target).encode(out);
                beta_mediator.encode(out);
                sigma_total.encode(out);
                sigma_mediator.encode(out);
                rho_tilde.encode(out);
                total_effect.encode(out);
                level.encode(out);
            }
            Self::Components { target, coordinates, component } => {
                // Ordered: one set of summaries per target label, in label order.
                variant(out, "components").text(component_tag(*component));
                Target(target).encode(out);
                out.word(coordinates.len() as u64);
                for coordinate in coordinates {
                    Components(coordinate).encode(out);
                }
            }
            Self::Paths { target, coordinates, path, q, alpha, r2yz_extreme } => {
                // Ordered: one set of path summaries per target label, in label order.
                variant(out, "paths").text(path_tag(*path));
                Target(target).encode(out);
                out.word(coordinates.len() as u64);
                for paths in coordinates {
                    Summary(&paths.treatment_mediator).encode(out);
                    Summary(&paths.mediator_outcome).encode(out);
                    Summary(&paths.treatment_outcome).encode(out);
                }
                q.encode(out);
                alpha.encode(out);
                r2yz_extreme.encode(out);
            }
        }
    }
}

impl Canonical for SuppliedMsmParameters {
    fn encode(&self, out: &mut CanonicalWriter) {
        // Ordered: row `i` of the outcome, of every exposure column and of the weights is one
        // subject; the exposure columns follow the target's label order.
        Target(&self.target).encode(out);
        self.outcome.encode(out);
        self.exposures.encode(out);
        self.weights.encode(out);
        self.q.encode(out);
        self.alpha.encode(out);
        self.r2yz_extreme.encode(out);
    }
}

impl Canonical for SuppliedPriorSensitivity {
    fn encode(&self, out: &mut CanonicalWriter) {
        // Ordered: draws are rows of the target's coordinates; the alternatives are read in
        // order and a tie in the shift is resolved by the first.
        Target(&self.target).encode(out);
        self.baseline.encode(out);
        out.word(self.alternatives.len() as u64);
        for (label, draws) in &self.alternatives {
            label.encode(out);
            draws.encode(out);
        }
        self.tolerance.encode(out);
    }
}

impl Canonical for SuppliedPosteriorPredictive {
    fn encode(&self, out: &mut CanonicalWriter) {
        // Ordered: the replicated target of draw `d` is paired with draw `d`.
        Target(&self.target).encode(out);
        self.observed.encode(out);
        self.draws.encode(out);
        self.replicated.encode(out);
        self.alpha.encode(out);
    }
}

#[cfg(test)]
mod site_tests {
    use antecedent_core::SemanticDigest;
    use antecedent_validate::target_native::{TargetFamily, TargetQuadrant};

    use super::*;
    use crate::identity_laws::{all_distinct, bit_exact, ordered_laws};

    fn target(labels: &[&str]) -> RefutationTarget {
        RefutationTarget::new(
            TargetFamily::ConditionalEffect,
            TargetQuadrant::STATIC_FREQUENTIST,
            labels.iter().copied(),
            [7_u8; 32],
        )
        .unwrap()
    }

    fn matched(design: MatchedDesign) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        compile_matched_design_sensitivity(design, &ctx).unwrap().lowered().identity()
    }

    fn pairs(differences: &[f64], gammas: &[f64], alpha: f64) -> MatchedDesign {
        MatchedDesign::Pairs {
            target: target(&["effect"]),
            differences: differences.to_vec(),
            gammas: gammas.to_vec(),
            alpha,
        }
    }

    fn set(outcomes: &[f64], treated: usize) -> MatchedSet {
        MatchedSet { outcomes: outcomes.to_vec(), treated }
    }

    /// `compile_matched_design_sensitivity`: the differences, the matched sets (and the
    /// outcomes inside a set, which the treated index points into) and the Gamma grid are ordered
    /// and count-framed; the design and the score are tagged; reals by their bits.
    #[test]
    fn site_supplied_sensitivity_matched_design_is_ordered_and_tagged() {
        let grid = [1.0, 1.5, 2.0];
        ordered_laws(&[0.5, -0.25, 1.0], |differences| {
            Some(matched(pairs(differences, &grid, 0.05)))
        });
        ordered_laws(&grid, |gammas| Some(matched(pairs(&[0.5, -0.25], gammas, 0.05))));
        let sets = |sets: &[MatchedSet], score: MatchedSetScore| MatchedDesign::Sets {
            sets: sets.to_vec(),
            score,
            gammas: grid.to_vec(),
            alpha: 0.05,
        };
        ordered_laws(&[set(&[1.0, 0.0], 0), set(&[2.0, 1.0, 0.0], 1), set(&[0.5, 0.0], 1)], |s| {
            Some(matched(sets(s, MatchedSetScore::Outcomes)))
        });
        let vector = MatchedDesign::PairVector {
            target: target(&["a", "b"]),
            differences: vec![vec![0.5, -0.25], vec![1.0]],
            gammas: grid.to_vec(),
            alpha: 0.05,
        };
        all_distinct(&[
            matched(pairs(&[0.5, -0.25], &grid, 0.05)),
            matched(pairs(&[0.5], &[-0.25, 1.0, 1.5, 2.0], 0.05)),
            matched(sets(&[set(&[1.0, 0.0], 0)], MatchedSetScore::Outcomes)),
            matched(sets(&[set(&[1.0, 0.0], 0)], MatchedSetScore::AlignedRanks)),
            matched(sets(&[set(&[1.0, 0.0], 1)], MatchedSetScore::Outcomes)),
            matched(vector),
        ]);
        bit_exact(|alpha| Some(matched(pairs(&[0.5, -0.25], &grid, alpha))));
    }

    #[test]
    fn fa7_supplied_coordinates_keep_roles_and_alignment() {
        let cases: Vec<_> = (0..4).flat_map(|x| (0..4).map(move |y| (x, y))).collect();
        let pair = |i: i32| vec![1.0 + f64::from(i & 1), 1.0 + f64::from(i >> 1)];
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(x, y)| {
                let a = pair(x);
                let b = pair(y);
                Some(evalue(SuppliedEstimate::Posterior {
                    target: target(&["a", "b"]),
                    draws: vec![a, b],
                    scale: EffectScale::RiskRatio,
                    level: 0.9,
                    model: None,
                }))
            },
        );
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(x, y)| {
                Some(ovb(SuppliedOvb::Posterior {
                    target: target(&["a"]),
                    coefficients: vec![pair(x)],
                    bias_scale: vec![pair(y)],
                    level: 0.9,
                    r2yz_extreme: 1.0,
                    model: None,
                }))
            },
        );
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(x, y)| {
                Some(mediation(SuppliedMediation::Posterior {
                    target: target(&["a"]),
                    beta_mediator: vec![pair(x)],
                    total_effect: vec![pair(y)],
                    sigma_total: vec![vec![1.0; 2]],
                    sigma_mediator: vec![vec![1.0; 2]],
                    rho_tilde: vec![vec![0.3; 2]],
                    component: MediationComponent::Indirect,
                    level: 0.9,
                }))
            },
        );
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(x, y)| {
                Some(matched(MatchedDesign::Sets {
                    sets: vec![set(&pair(x), 0), set(&pair(y), 1)],
                    score: MatchedSetScore::Outcomes,
                    gammas: vec![1.0, 1.5],
                    alpha: 0.05,
                }))
            },
        );
        let labelled: Vec<_> =
            cases.iter().flat_map(|&p| [false, true].map(|swap| (p, swap))).collect();
        crate::identity_laws::injective(
            &labelled,
            |x| *x,
            |&((x, y), swap)| {
                let labels = if swap { ["b", "a"] } else { ["a", "b"] };
                Some(prior_sensitivity(
                    &[1.0, 2.0],
                    &[(labels[0], &pair(x)), (labels[1], &pair(y))],
                    0.5,
                ))
            },
        );
    }

    fn evalue(estimate: SuppliedEstimate) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        compile_supplied_estimate_evalue(estimate, &ctx).unwrap().lowered().identity()
    }

    fn ratio(estimate: f64, lower: Option<f64>) -> EffectInterval {
        EffectInterval::Ratio { estimate, lower, upper: None }
    }

    /// `compile_supplied_estimate_evalue`: the coordinates are ordered (one per target label,
    /// in label order) and the posterior draws are ordered (aligned across coordinates); the
    /// estimate form, the interval form, the scale and the component model are tagged, and the
    /// optional limits carry presence words.
    #[test]
    fn site_supplied_sensitivity_evalue_coordinates_are_ordered() {
        let vector = |coordinates: &[f64]| SuppliedEstimate::Vector {
            target: target(&["a", "b", "c"]),
            coordinates: coordinates.iter().map(|&estimate| ratio(estimate, None)).collect(),
            scale: EffectScale::RiskRatio,
            model: None,
        };
        ordered_laws(&[1.5, 2.0, 3.0], |coordinates| Some(evalue(vector(coordinates))));
        let posterior = |draws: &[f64]| SuppliedEstimate::Posterior {
            target: target(&["a"]),
            draws: draws.iter().map(|&draw| vec![draw]).collect(),
            scale: EffectScale::RiskRatio,
            level: 0.9,
            model: None,
        };
        ordered_laws(&[1.5, 2.0, 3.0], |draws| Some(evalue(posterior(draws))));
        let scalar = |interval: EffectInterval| SuppliedEstimate::Scalar {
            target: target(&["a"]),
            interval,
            scale: EffectScale::RiskRatio,
        };
        all_distinct(&[
            evalue(scalar(ratio(2.0, None))),
            evalue(scalar(ratio(2.0, Some(1.5)))),
            evalue(scalar(EffectInterval::Standardized {
                estimate: 2.0,
                standard_error: Some(0.5),
            })),
            evalue(SuppliedEstimate::Scalar {
                target: target(&["a"]),
                interval: ratio(2.0, None),
                scale: EffectScale::OddsRatio { common_outcome: false },
            }),
            evalue(SuppliedEstimate::Vector {
                target: target(&["a", "b", "c"]),
                coordinates: vec![ratio(1.5, None), ratio(2.0, None), ratio(3.0, None)],
                scale: EffectScale::RiskRatio,
                model: Some(ComponentModel::Mediation),
            }),
            evalue(vector(&[1.5, 2.0, 3.0])),
        ]);
        bit_exact(|x| Some(evalue(scalar(ratio(2.0, Some(x))))));
    }

    fn ovb(summary: SuppliedOvb) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        compile_supplied_omitted_variable_bias(summary, &ctx).unwrap().lowered().identity()
    }

    fn scalar_ovb(estimate: f64, benchmarks: &[OvbBenchmark], ky: Option<f64>) -> SuppliedOvb {
        SuppliedOvb::Scalar {
            target: target(&["coefficient"]),
            summary: LinearAdjustmentSummary { estimate, standard_error: 0.2, dof: 100.0 },
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
            benchmarks: benchmarks.to_vec(),
            kd: 1.0,
            ky,
        }
    }

    /// `compile_supplied_omitted_variable_bias`: the benchmarks, the vector's summaries and the
    /// posterior's draws are ordered; the form, the component model and the optional `ky` are
    /// tagged; reals by their bits.
    #[test]
    fn site_supplied_sensitivity_omitted_variable_bias_is_ordered_and_tagged() {
        let benchmark = |name: &str, r2d: f64| OvbBenchmark {
            covariate: name.to_string(),
            r2_treatment: r2d,
            r2_outcome: 0.1,
        };
        ordered_laws(&[benchmark("a", 0.05), benchmark("b", 0.1), benchmark("c", 0.2)], |items| {
            Some(ovb(scalar_ovb(0.5, items, None)))
        });
        let vector = |model: Option<ComponentModel>, estimates: &[f64]| SuppliedOvb::Vector {
            target: target(&["a", "b", "c"]),
            summaries: estimates
                .iter()
                .map(|&estimate| LinearAdjustmentSummary {
                    estimate,
                    standard_error: 0.2,
                    dof: 100.0,
                })
                .collect(),
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
            model,
        };
        ordered_laws(&[0.5, 0.7, 0.9], |estimates| Some(ovb(vector(None, estimates))));
        let posterior = |draws: &[f64]| SuppliedOvb::Posterior {
            target: target(&["a"]),
            coefficients: vec![draws.to_vec()],
            bias_scale: vec![vec![1.0; draws.len()]],
            level: 0.9,
            r2yz_extreme: 1.0,
            model: None,
        };
        ordered_laws(&[0.5, 0.7, 0.9], |draws| Some(ovb(posterior(draws))));
        all_distinct(&[
            ovb(scalar_ovb(0.5, &[], None)),
            ovb(scalar_ovb(0.5, &[], Some(2.0))),
            ovb(scalar_ovb(0.6, &[], None)),
            ovb(vector(None, &[0.5, 0.7, 0.9])),
            ovb(vector(Some(ComponentModel::Mediation), &[0.5, 0.7, 0.9])),
            ovb(vector(Some(ComponentModel::MarginalStructural), &[0.5, 0.7, 0.9])),
            ovb(posterior(&[0.5, 0.7, 0.9])),
        ]);
        bit_exact(|estimate| Some(ovb(scalar_ovb(estimate, &[], None))));
    }

    fn mediation(summary: SuppliedMediation) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        compile_supplied_mediation_sensitivity(summary, &ctx).unwrap().lowered().identity()
    }

    fn components(beta_mediator: f64, total_effect: f64) -> MediationComponents {
        MediationComponents {
            mediation: antecedent_validate::MediationSensitivitySummary {
                beta_mediator,
                sigma_total: 1.0,
                sigma_mediator: 1.0,
                rho_tilde: 0.3,
            },
            total_effect,
        }
    }

    fn paths(estimate: f64) -> MediationPaths {
        let summary = LinearAdjustmentSummary { estimate, standard_error: 0.2, dof: 100.0 };
        MediationPaths {
            treatment_mediator: summary,
            mediator_outcome: summary,
            treatment_outcome: summary,
        }
    }

    /// `compile_supplied_mediation_sensitivity`: the coordinates and the draws of each summary
    /// are ordered (one per target label, in label order; aligned across the summaries); the
    /// form, the component, the path and the reals are tagged by their bits.
    #[test]
    fn site_supplied_sensitivity_mediation_is_ordered_and_tagged() {
        let components_of =
            |component: MediationComponent, betas: &[f64]| SuppliedMediation::Components {
                target: target(&["a", "b", "c"]),
                coordinates: betas.iter().map(|&beta| components(beta, 0.8)).collect(),
                component,
            };
        ordered_laws(&[0.5, 0.7, 0.9], |betas| {
            Some(mediation(components_of(MediationComponent::Indirect, betas)))
        });
        let paths_of = |path: MediationPath, estimates: &[f64]| SuppliedMediation::Paths {
            target: target(&["a", "b", "c"]),
            coordinates: estimates.iter().map(|&estimate| paths(estimate)).collect(),
            path,
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
        };
        ordered_laws(&[0.5, 0.7, 0.9], |estimates| {
            Some(mediation(paths_of(MediationPath::Indirect, estimates)))
        });
        let posterior = |component: MediationComponent, draws: &[f64]| {
            let column = |value: f64| vec![draws.iter().map(|_| value).collect::<Vec<f64>>()];
            SuppliedMediation::Posterior {
                target: target(&["a"]),
                beta_mediator: vec![draws.to_vec()],
                sigma_total: column(1.0),
                sigma_mediator: column(1.0),
                rho_tilde: column(0.3),
                total_effect: column(0.8),
                component,
                level: 0.9,
            }
        };
        ordered_laws(&[0.5, 0.7, 0.9], |draws| {
            Some(mediation(posterior(MediationComponent::Indirect, draws)))
        });
        all_distinct(&[
            mediation(components_of(MediationComponent::Indirect, &[0.5, 0.7, 0.9])),
            mediation(components_of(MediationComponent::Direct, &[0.5, 0.7, 0.9])),
            mediation(paths_of(MediationPath::Indirect, &[0.5, 0.7, 0.9])),
            mediation(paths_of(MediationPath::MediatorOutcome, &[0.5, 0.7, 0.9])),
            mediation(posterior(MediationComponent::Indirect, &[0.5, 0.7, 0.9])),
            mediation(posterior(MediationComponent::Direct, &[0.5, 0.7, 0.9])),
        ]);
        bit_exact(|beta| {
            Some(mediation(components_of(MediationComponent::Indirect, &[beta, 0.7, 0.9])))
        });
    }

    fn msm(rows: SuppliedMsmParameters) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        compile_supplied_msm_parameter_sensitivity(rows, &ctx).unwrap().lowered().identity()
    }

    fn msm_rows(
        outcome: &[f64],
        exposures: &[&[f64]],
        weights: &[f64],
        q: f64,
    ) -> SuppliedMsmParameters {
        SuppliedMsmParameters::new(
            target(&["a", "b"]),
            outcome.to_vec(),
            exposures.iter().map(|column| column.to_vec()).collect(),
            weights.to_vec(),
            q,
            0.05,
            1.0,
        )
    }

    /// `compile_supplied_msm_parameter_sensitivity`: the outcome, the exposure columns and the
    /// weights are ordered and count-framed (row `i` of each is one subject); reals by their
    /// bits.
    #[test]
    fn site_supplied_sensitivity_msm_parameter_sensitivity_is_ordered_and_tagged() {
        let columns: [&[f64]; 2] = [&[0.0, 1.0, 0.5], &[1.0, 0.0, 2.0]];
        ordered_laws(&[0.5, -0.25, 1.0], |outcome| {
            Some(msm(msm_rows(outcome, &columns, &[1.0, 1.0, 1.0], 1.0)))
        });
        ordered_laws(&[0.5, 1.5, 1.0], |weights| {
            Some(msm(msm_rows(&[0.5, -0.25, 1.0], &columns, weights, 1.0)))
        });
        let swapped: [&[f64]; 2] = [columns[1], columns[0]];
        all_distinct(&[
            msm(msm_rows(&[0.5, -0.25, 1.0], &columns, &[1.0, 1.0, 1.0], 1.0)),
            msm(msm_rows(&[0.5, -0.25, 1.0], &swapped, &[1.0, 1.0, 1.0], 1.0)),
            msm(msm_rows(&[0.5, -0.25, 1.0], &columns[..1], &[1.0, 1.0, 1.0], 1.0)),
            msm(msm_rows(&[0.5, -0.25, 1.0], &columns, &[1.0, 1.0, 2.0], 1.0)),
        ]);
        bit_exact(|q| Some(msm(msm_rows(&[0.5, -0.25, 1.0], &columns, &[1.0, 1.0, 1.0], q))));
    }

    fn prior_sensitivity(
        baseline: &[f64],
        alternatives: &[(&str, &[f64])],
        tolerance: f64,
    ) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        let draws = SuppliedPriorSensitivity::new(
            target(&["a"]),
            baseline.to_vec(),
            alternatives.iter().map(|(label, d)| (Arc::<str>::from(*label), d.to_vec())).collect(),
            tolerance,
        );
        compile_supplied_prior_sensitivity_target(draws, &ctx).unwrap().lowered().identity()
    }

    /// `compile_supplied_prior_sensitivity_target`: the baseline draws are ordered, the
    /// alternatives are ordered and count-framed with their labels, and the tolerance is read by
    /// its bits.
    #[test]
    fn site_supplied_sensitivity_prior_sensitivity_target_is_ordered_and_tagged() {
        ordered_laws(&[0.5, -0.25, 1.0], |baseline| {
            Some(prior_sensitivity(baseline, &[("wide", &[0.1, 0.2, 0.3])], 0.5))
        });
        ordered_laws(&[0.5, -0.25, 1.0], |alternative| {
            Some(prior_sensitivity(&[0.1, 0.2, 0.3], &[("wide", alternative)], 0.5))
        });
        all_distinct(&[
            prior_sensitivity(&[0.1, 0.2], &[("wide", &[0.3, 0.4])], 0.5),
            prior_sensitivity(&[0.1, 0.2], &[("narrow", &[0.3, 0.4])], 0.5),
            prior_sensitivity(&[0.1, 0.2], &[("wide", &[0.3]), ("wide", &[0.4])], 0.5),
            prior_sensitivity(&[0.1, 0.2], &[("wide", &[0.3, 0.4]), ("narrow", &[0.3, 0.4])], 0.5),
            prior_sensitivity(&[0.1, 0.2], &[("narrow", &[0.3, 0.4]), ("wide", &[0.3, 0.4])], 0.5),
        ]);
        bit_exact(|tolerance| {
            Some(prior_sensitivity(&[0.1, 0.2], &[("wide", &[0.3, 0.4])], tolerance))
        });
    }

    fn posterior_predictive(
        observed: &[f64],
        draws: &[f64],
        replicated: &[f64],
        alpha: f64,
    ) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        let draws = SuppliedPosteriorPredictive::new(
            target(&["a"]),
            observed.to_vec(),
            draws.to_vec(),
            replicated.to_vec(),
            alpha,
        );
        compile_supplied_posterior_predictive_target(draws, &ctx).unwrap().lowered().identity()
    }

    /// `compile_supplied_posterior_predictive_target`: the draws and the replicates are ordered
    /// (draw `d` is paired with replicate `d`) and the level is read by its bits.
    #[test]
    fn site_supplied_sensitivity_posterior_predictive_target_is_ordered_and_tagged() {
        ordered_laws(&[0.5, -0.25, 1.0], |draws| {
            Some(posterior_predictive(&[0.4], draws, &[0.1, 0.2, 0.3], 0.05))
        });
        ordered_laws(&[0.5, -0.25, 1.0], |replicated| {
            Some(posterior_predictive(&[0.4], &[0.1, 0.2, 0.3], replicated, 0.05))
        });
        all_distinct(&[
            posterior_predictive(&[0.4], &[0.1, 0.2], &[0.3, 0.4], 0.05),
            posterior_predictive(&[0.5], &[0.1, 0.2], &[0.3, 0.4], 0.05),
            posterior_predictive(&[0.4], &[0.3, 0.4], &[0.1, 0.2], 0.05),
        ]);
        bit_exact(|alpha| Some(posterior_predictive(&[0.4], &[0.1, 0.2], &[0.3, 0.4], alpha)));
    }
}
