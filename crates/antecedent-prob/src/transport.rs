//! Transport policy for cross-population prior transfer.
//!
//! Population identity is a caller convention (`tags["population"]`). When
//! source and target populations differ, an explicit [`TransportPolicy`] is
//! required; the library never invents identification from transport claims.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write as _;
use std::sync::Arc;

use thiserror::Error;

use antecedent_core::PriorAssumption;

use crate::error::ProbError;
use crate::external_prior::{
    ComposedPrior, ExternalPriorSource, compose_external_priors_with_alphas_kernel,
};
use crate::prior::{GaussianCoefficientPrior, PriorSet, PriorSpec};

/// Stable assumption id recorded for each applied transport claim.
pub(crate) const TRANSPORT_ASSUMPTION_ID: &str = "external_transport_prior";

/// Caller-convention tag key for population identity on prior-source meta.
pub const POPULATION_TAG_KEY: &str = "population";

/// Floor on reweighted variance.
const REWEIGHT_VAR_FLOOR: f64 = 1e-12;

/// Kish effective-sample-size floor for a transport reweight.
///
/// Below this many effective units the reweighted mean rests on too few
/// target-aligned units to be transported, so the source's trust weight α is
/// forced to 0 (with a recorded reason) instead of moving the prior mean. The
/// value matches the Kish-ESS floor the workspace already uses for importance
/// weights (`minimum_local_ess = 20` in the response-curve support diagnostics).
pub const TRANSPORT_MIN_KISH_ESS: f64 = 20.0;

/// Explicit invariance claim for cross-population prior transfer.
///
/// Never inferred silently — callers must declare which mechanism is assumed
/// stable across populations.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TransportPolicy {
    /// `P(Y | do(T), X)` is invariant across populations.
    InvariantConditionalOutcome,
    /// Effect-modifier relationships are invariant across populations.
    InvariantEffectModifiers,
    /// Propensity mechanism is invariant; requires target-alignment weights
    /// (or α is forced to 0).
    InvariantPropensity,
}

impl TransportPolicy {
    /// Stable string id for assumptions / wire formats.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::InvariantConditionalOutcome => "invariant_conditional_outcome",
            Self::InvariantEffectModifiers => "invariant_effect_modifiers",
            Self::InvariantPropensity => "invariant_propensity",
        }
    }

    /// Parse from a wire / Python string.
    ///
    /// # Errors
    ///
    /// Unknown policy name.
    pub fn parse(s: &str) -> Result<Self, TransportError> {
        match s {
            "invariant_conditional_outcome" | "InvariantConditionalOutcome" => {
                Ok(Self::InvariantConditionalOutcome)
            }
            "invariant_effect_modifiers" | "InvariantEffectModifiers" => {
                Ok(Self::InvariantEffectModifiers)
            }
            "invariant_propensity" | "InvariantPropensity" => Ok(Self::InvariantPropensity),
            other => Err(TransportError::UnknownPolicy { name: Arc::from(other) }),
        }
    }
}

/// Optional unit-level reweight toward the target population.
///
/// `unit_effects` and `target_weights` must share length; weights are
/// non-negative and finite with positive total mass (same spirit as
/// `TargetPopulation::CustomDistribution`).
#[derive(Clone, Debug, PartialEq)]
pub struct TransportAdjustment {
    /// Unit-level scalar effect (or treatment-coef) contributions.
    pub unit_effects: Arc<[f64]>,
    /// Non-negative weights aligning those units to the target population.
    pub target_weights: Arc<[f64]>,
}

impl TransportAdjustment {
    /// Construct with validation.
    ///
    /// # Errors
    ///
    /// Length mismatch, empty, non-finite, negative weights, or zero mass.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn new(
        unit_effects: impl Into<Arc<[f64]>>,
        target_weights: impl Into<Arc<[f64]>>,
    ) -> Result<Self, TransportError> {
        let unit_effects = unit_effects.into();
        let target_weights = target_weights.into();
        if unit_effects.is_empty() || target_weights.is_empty() {
            return Err(TransportError::InvalidWeights {
                message: "transport adjustment requires non-empty effects and weights",
            });
        }
        if unit_effects.len() != target_weights.len() {
            return Err(TransportError::InvalidWeights {
                message: "unit_effects and target_weights length mismatch",
            });
        }
        let mut mass = 0.0;
        for (&e, &w) in unit_effects.iter().zip(target_weights.iter()) {
            if !e.is_finite() {
                return Err(TransportError::InvalidWeights {
                    message: "unit_effects must be finite",
                });
            }
            if !w.is_finite() || w < 0.0 {
                return Err(TransportError::InvalidWeights {
                    message: "target_weights must be finite and >= 0",
                });
            }
            mass += w;
        }
        if !(mass > 0.0) {
            return Err(TransportError::InvalidWeights {
                message: "target_weights must have positive total mass",
            });
        }
        Ok(Self { unit_effects, target_weights })
    }

    fn weighted_mean(&self, mass: f64) -> f64 {
        let sum = self
            .unit_effects
            .iter()
            .zip(self.target_weights.iter())
            .map(|(&effect, &weight)| weight * effect)
            .sum::<f64>();
        if mass.is_finite() && sum.is_finite() {
            sum / mass
        } else {
            antecedent_kernels::scalar::weighted_mean(&self.unit_effects, &self.target_weights)
                .ok()
                .flatten()
                .unwrap_or(f64::NAN)
        }
    }

    /// Importance-weighted mean and variance of `unit_effects`.
    ///
    /// An unrepresentable variance is positive infinity.
    #[must_use]
    pub fn weighted_moments(&self) -> (f64, f64) {
        let mass: f64 = self.target_weights.iter().sum();
        let mean = self.weighted_mean(mass);
        let var = self
            .unit_effects
            .iter()
            .zip(self.target_weights.iter())
            .map(|(&e, &w)| {
                let d = e - mean;
                w * d * d
            })
            .sum::<f64>()
            / mass;
        let var = if mass.is_finite() && var.is_finite() {
            var
        } else {
            self.scaled_central_variance(mass, mean, false)
        };
        (mean, var.max(REWEIGHT_VAR_FLOOR))
    }

    /// Sampling variance of the importance-weighted mean:
    /// `Σ w²(e − ē)² / (Σ w)²` (absolute effect units).
    ///
    /// This is the uncertainty the reweight adds to the transported mean; it is
    /// large when weights concentrate on a few heterogeneous units. An unrepresentable
    /// variance is positive infinity and is refused when constructing the reweighted prior.
    #[must_use]
    pub fn reweighted_mean_variance(&self) -> f64 {
        let mass: f64 = self.target_weights.iter().sum();
        let mean = self.weighted_mean(mass);
        let num: f64 = self
            .unit_effects
            .iter()
            .zip(self.target_weights.iter())
            .map(|(&e, &w)| {
                let d = e - mean;
                w * w * d * d
            })
            .sum();
        let mass_sq = mass * mass;
        if num.is_finite() && mass_sq.is_finite() && mass_sq > 0.0 {
            num / mass_sq
        } else {
            self.scaled_central_variance(mass, mean, true)
        }
    }

    #[cold]
    fn scaled_central_variance(&self, mass: f64, mean: f64, sampling: bool) -> f64 {
        let (scale, mass) = if mass.is_finite() {
            (1.0, mass)
        } else {
            let max = self.target_weights.iter().copied().fold(0.0_f64, f64::max);
            (max, self.target_weights.iter().map(|w| w / max).sum())
        };
        self.unit_effects
            .iter()
            .zip(self.target_weights.iter())
            .map(|(&effect, &weight)| {
                let factor = if sampling {
                    (weight / scale) / mass
                } else {
                    // Form the square roots before dividing: tiny positive weights can
                    // still contribute to a finite scatter in large effect units.
                    (weight.sqrt() / scale.sqrt()) / mass.sqrt()
                };
                antecedent_kernels::scalar::weighted_deviation(factor, effect, mean).powi(2)
            })
            .sum()
    }

    /// Kish effective sample size for diagnostics.
    ///
    /// Delegates to [`crate::external_prior::kish_ess`] — the same
    /// concentration-of-trust formula, shared rather than duplicated.
    #[must_use]
    pub fn kish_ess(&self) -> f64 {
        crate::external_prior::kish_ess(&self.target_weights)
    }
}

/// Inputs for applying transport to one or more external sources.
#[derive(Clone, Debug)]
pub struct TransportContext<'a> {
    /// Per-source population tags (`None` = untaged / unknown).
    pub source_populations: &'a [Option<&'a str>],
    /// Target analysis population tag (`None` = untaged).
    pub target_population: Option<&'a str>,
    /// Declared invariance claim (required when populations differ).
    pub policy: Option<TransportPolicy>,
    /// Optional unit-level reweight (applied to every mismatched source).
    pub adjustment: Option<&'a TransportAdjustment>,
    /// Coefficient index to rewrite under reweight (default: last / treatment).
    pub coef_index: Option<usize>,
}

/// Per-source outcome of [`apply_transport`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransportOutcome {
    /// Source artifact id.
    pub source_id: Arc<str>,
    /// Whether populations differed for this source.
    pub required: bool,
    /// Alpha override when transport forces trust to zero (`Some(0.0)`).
    pub alpha_override: Option<f64>,
    /// Human-readable reason when α was forced to zero.
    pub zero_reason: Option<Arc<str>>,
}

/// Structured transport errors (stable `code()` for conformance).
#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum TransportError {
    /// Populations differ and no [`TransportPolicy`] was supplied.
    #[error(
        "{code}: population mismatch source={source_population:?} \
         target={target_population:?} requires TransportPolicy",
        code = self.code()
    )]
    PolicyRequired {
        /// Source population tag (empty if absent).
        source_population: Arc<str>,
        /// Target population tag (empty if absent).
        target_population: Arc<str>,
    },
    /// Source / target population vector length mismatch.
    #[error(
        "{code}: source_populations len {n_populations} != sources len {n_sources}",
        code = self.code()
    )]
    SourceCountMismatch {
        /// Number of sources.
        n_sources: usize,
        /// Number of population tags.
        n_populations: usize,
    },
    /// Invalid reweight weights / effects.
    #[error("{code}: {message}", code = self.code())]
    InvalidWeights {
        /// Context.
        message: &'static str,
    },
    /// Unknown policy wire name.
    #[error("{code}: unknown TransportPolicy `{name}`", code = self.code())]
    UnknownPolicy {
        /// Provided name.
        name: Arc<str>,
    },
    /// Coefficient index out of range for reweight.
    #[error(
        "{code}: coef_index {index} out of range for n_coef={n_coef}",
        code = self.code()
    )]
    CoefIndexOutOfRange {
        /// Requested index.
        index: usize,
        /// Prior dimension.
        n_coef: usize,
    },
    /// Refused under a registered reason code whose namespaced detail leads the message, such
    /// as the support-gate refusal of a compiled route that runs a transport.
    #[error("{code}: {message}")]
    Refused {
        /// Registered reason code (for a support-gate refusal, `not_supported`).
        code: &'static str,
        /// The namespaced detail, then the explanation.
        message: String,
    },
}

impl TransportError {
    /// Stable machine-readable code (pinned in conformance JSON).
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::PolicyRequired { .. } => "transport_policy_required",
            Self::SourceCountMismatch { .. } => "transport_source_count_mismatch",
            Self::InvalidWeights { .. } => "transport_invalid_weights",
            Self::UnknownPolicy { .. } => "transport_unknown_policy",
            Self::CoefIndexOutOfRange { .. } => "transport_coef_index_out_of_range",
            Self::Refused { code, .. } => code,
        }
    }
}

impl From<TransportError> for ProbError {
    fn from(e: TransportError) -> Self {
        match e {
            // The detail already leads the message; the code is the refusal's own.
            TransportError::Refused { code, message } => ProbError::Refused { code, message },
            other => ProbError::Refused { code: other.code(), message: other.to_string() },
        }
    }
}

/// Whether any source population differs from the target (both sides tagged).
///
/// Untagged (`None`) on either side alone does not require transport. Differing
/// concrete tags do. A concrete target with an untagged source (or vice versa)
/// also requires transport — the library will not silently assume equality.
#[must_use]
pub(crate) fn populations_require_transport(
    source_population: Option<&str>,
    target_population: Option<&str>,
) -> bool {
    match (source_population, target_population) {
        (None, None) => false,
        (Some(a), Some(b)) => a != b,
        // One side tagged, the other not: treat as a shift that needs a claim.
        (Some(_), None) | (None, Some(_)) => true,
    }
}

fn pop_label(p: Option<&str>) -> Arc<str> {
    Arc::from(p.unwrap_or(""))
}

fn transport_assumption(
    policy: TransportPolicy,
    source_id: &str,
    source_pop: Option<&str>,
    target_pop: Option<&str>,
    extra: &str,
) -> PriorAssumption {
    PriorAssumption {
        id: Arc::from(TRANSPORT_ASSUMPTION_ID),
        description: Arc::from(format!(
            "TransportPolicy {} for source={source_id} source_pop={} target_pop={}{extra}",
            policy.id(),
            source_pop.unwrap_or(""),
            target_pop.unwrap_or(""),
        )),
    }
}

/// Residual `σ²` used to convert an absolute variance into the source prior's
/// conjugate `V0` units: the known residual variance, else the Inv-Gamma mean
/// `β/(α−1)` when it exists, else `1` (the no-residual-scale GLM convention of
/// [`GaussianCoefficientPrior::absolute_variance`]).
pub(crate) fn source_residual_sigma2(prior: &PriorSet) -> f64 {
    if let Some(v) = prior.known_residual_variance() {
        return v;
    }
    match prior.residual_inv_gamma() {
        Some(ig) if ig.shape > 1.0 => ig.scale / (ig.shape - 1.0),
        _ => 1.0,
    }
}

pub(crate) fn replace_coef_moments(
    prior: &mut PriorSet,
    coef_index: usize,
    mean: f64,
    variance: f64,
) -> Result<(), TransportError> {
    let Some(coef) = prior.gaussian_coefficients() else {
        return Err(TransportError::InvalidWeights {
            message: "source prior missing GaussianCoefficients for transport reweight",
        });
    };
    if coef_index >= coef.len() {
        return Err(TransportError::CoefIndexOutOfRange { index: coef_index, n_coef: coef.len() });
    }
    let mut mean_v = coef.mean.to_vec();
    let mut var_v = coef.variance.to_vec();
    mean_v[coef_index] = mean;
    var_v[coef_index] = variance;
    let new_coef = GaussianCoefficientPrior { mean: Arc::from(mean_v), variance: Arc::from(var_v) };
    new_coef.validate().map_err(|_| TransportError::InvalidWeights {
        message: "reweighted coefficient moments invalid",
    })?;
    // Replace GaussianCoefficients entry; keep other specs / restrictions.
    let mut specs = Vec::with_capacity(prior.specs.len());
    let mut replaced = false;
    for s in &prior.specs {
        match s {
            PriorSpec::GaussianCoefficients(_) if !replaced => {
                specs.push(PriorSpec::GaussianCoefficients(new_coef.clone()));
                replaced = true;
            }
            other => specs.push(other.clone()),
        }
    }
    if !replaced {
        specs.push(PriorSpec::GaussianCoefficients(new_coef));
    }
    prior.specs = specs;
    Ok(())
}

/// Apply transport gate / adjustment to cloned sources; return prepared sources
/// and per-source outcomes.
///
/// # Errors
///
/// [`TransportError::PolicyRequired`] when populations differ without a policy,
/// length mismatches, or invalid adjustment weights.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per transport kind over the same posterior draws"
)]
pub fn apply_transport(
    sources: &[ExternalPriorSource],
    ctx: &TransportContext<'_>,
) -> Result<(Vec<ExternalPriorSource>, Vec<TransportOutcome>), TransportError> {
    if ctx.source_populations.len() != sources.len() {
        return Err(TransportError::SourceCountMismatch {
            n_sources: sources.len(),
            n_populations: ctx.source_populations.len(),
        });
    }

    let any_required = sources
        .iter()
        .zip(ctx.source_populations.iter())
        .any(|(_, &sp)| populations_require_transport(sp, ctx.target_population));
    if any_required && ctx.policy.is_none() {
        // Report the first mismatched pair for a stable error payload.
        for &sp in ctx.source_populations {
            if populations_require_transport(sp, ctx.target_population) {
                return Err(TransportError::PolicyRequired {
                    source_population: pop_label(sp),
                    target_population: pop_label(ctx.target_population),
                });
            }
        }
    }

    let policy = ctx.policy;
    let mut out_sources = Vec::with_capacity(sources.len());
    let mut outcomes = Vec::with_capacity(sources.len());

    for (src, &sp) in sources.iter().zip(ctx.source_populations.iter()) {
        let required = populations_require_transport(sp, ctx.target_population);
        let mut prepared = src.clone();
        let mut alpha_override = None;
        let mut zero_reason = None;

        if required {
            let policy = policy.expect("gated above");
            let mut extra = String::new();

            match (policy, ctx.adjustment) {
                (TransportPolicy::InvariantPropensity, None) => {
                    alpha_override = Some(0.0);
                    zero_reason = Some(Arc::from(
                        "invariant_propensity requires target_weights; alpha forced to 0",
                    ));
                    extra.push_str("; alpha_forced=0 reason=missing_propensity_weights");
                }
                (_, Some(adj)) if adj.kish_ess() < TRANSPORT_MIN_KISH_ESS => {
                    let ess = adj.kish_ess();
                    alpha_override = Some(0.0);
                    zero_reason = Some(Arc::from(format!(
                        "transport reweight Kish ESS {ess:.3} is below the floor \
                         {TRANSPORT_MIN_KISH_ESS}; alpha forced to 0"
                    )));
                    let _ = write!(
                        extra,
                        "; alpha_forced=0 reason=reweight_ess_below_floor ess={ess:.3}"
                    );
                }
                (_, Some(adj)) => {
                    let (mean, _het_var) = adj.weighted_moments();
                    let coef = prepared
                        .prior
                        .gaussian_coefficients()
                        .ok_or(TransportError::InvalidWeights {
                            message: "source prior missing GaussianCoefficients for transport reweight",
                        })?;
                    let n_coef = coef.len();
                    let idx = ctx.coef_index.unwrap_or(n_coef.saturating_sub(1));
                    if idx >= n_coef {
                        return Err(TransportError::CoefIndexOutOfRange { index: idx, n_coef });
                    }
                    // Heterogeneity updates the prior *mean* under the invariance.
                    // The source posterior V0 is kept (never replaced by the weighted
                    // unit-effect variance, which collapses to the 1e-12 floor when
                    // effects are homogeneous) and widened by the sampling variance
                    // of the reweighted mean, converted from absolute units to V0.
                    let sigma2 = source_residual_sigma2(&prepared.prior);
                    let reweight_v0 = adj.reweighted_mean_variance() / sigma2;
                    let source_v0 = coef.variance[idx];
                    let v0 = source_v0 + reweight_v0;
                    replace_coef_moments(&mut prepared.prior, idx, mean, v0)?;
                    let _ = write!(
                        extra,
                        "; reweighted mean={mean:.6} source_v0={source_v0:.6} \
                         reweight_v0={reweight_v0:.6} ess={:.3}",
                        adj.kish_ess()
                    );
                }
                (
                    TransportPolicy::InvariantConditionalOutcome
                    | TransportPolicy::InvariantEffectModifiers,
                    None,
                ) => {
                    // Claim-only transfer under the invariance declaration.
                }
            }

            prepared.prior.restrictions.push(transport_assumption(
                policy,
                src.id.as_ref(),
                sp,
                ctx.target_population,
                &extra,
            ));

            if let Some(a) = alpha_override {
                prepared.weight.alpha = a;
            }
        }

        outcomes.push(TransportOutcome {
            source_id: Arc::clone(&src.id),
            required,
            alpha_override,
            zero_reason,
        });
        out_sources.push(prepared);
    }

    Ok((out_sources, outcomes))
}

/// Apply transport then compose (power / mixture path).
///
/// When transport forces α overrides, those override the source weights for
/// composition while preserving the original requested alphas.
///
/// # Errors
///
/// Transport gate / adjustment failures or composition failures.
pub fn compose_with_transport(
    sources: &[ExternalPriorSource],
    baseline: &PriorSet,
    ctx: &TransportContext<'_>,
) -> Result<(ComposedPrior, Vec<TransportOutcome>), ProbError> {
    let (prepared, outcomes) = apply_transport(sources, ctx)?;
    let requested: Vec<f64> = sources.iter().map(|s| s.weight.alpha).collect();
    let applied: Vec<f64> = prepared
        .iter()
        .zip(outcomes.iter())
        .map(|(s, o)| o.alpha_override.unwrap_or(s.weight.alpha))
        .collect();
    // Ensure prepared weights match applied for mixture path consistency.
    let prepared: Vec<ExternalPriorSource> = prepared
        .into_iter()
        .zip(applied.iter())
        .map(|(mut s, &a)| {
            s.weight.alpha = a;
            s
        })
        .collect();
    let composed =
        compose_external_priors_with_alphas_kernel(&prepared, &requested, &applied, baseline)?;
    Ok((composed, outcomes))
}

#[cfg(test)]
mod refused_tests {
    use super::*;

    #[test]
    fn a_refused_transport_keeps_its_code_and_variant_through_the_probability_error() {
        let refused = TransportError::Refused {
            code: "not_supported",
            message: "route.unit_detail: the unit is not supported".into(),
        };
        assert_eq!(refused.code(), "not_supported");
        match ProbError::from(refused) {
            ProbError::Refused { code, .. } => assert_eq!(code, "not_supported"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        // The other variants keep their own code.
        let invalid = TransportError::InvalidWeights { message: "empty weights" };
        match ProbError::from(invalid) {
            ProbError::Refused { code, .. } => assert_eq!(code, "transport_invalid_weights"),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::external_prior::ExternalPriorWeight;

    #[test]
    fn transport_moments_keep_scientific_units_under_extreme_weight_scales() {
        for weight in [8e153, 1e308, 1e-300] {
            let adj = TransportAdjustment::new(vec![2.0, 4.0], vec![weight; 2]).unwrap();
            let (mean, var) = adj.weighted_moments();
            assert!((mean - 3.0).abs() <= 4.0 * f64::EPSILON);
            assert!((var - 1.0).abs() <= 4.0 * f64::EPSILON);
            assert!((adj.reweighted_mean_variance() - 0.5).abs() <= 4.0 * f64::EPSILON);
        }
        let adj = TransportAdjustment::new(vec![-1e308, 1e308], vec![1e-310, 1.0]).unwrap();
        let (mean, var) = adj.weighted_moments();
        assert_eq!(mean.to_bits(), 1e308_f64.to_bits());
        assert!((var / 4e306 - 1.0).abs() < 1e-12);
        assert!((adj.reweighted_mean_variance() / 4e-4 - 1.0).abs() < 1e-12);

        let enormous = TransportAdjustment::new(vec![-f64::MAX, f64::MAX], vec![1.0; 2]).unwrap();
        assert!(enormous.weighted_moments().1.is_infinite());
        assert!(enormous.reweighted_mean_variance().is_infinite());
    }

    fn gauss(mean: f64, var: f64) -> PriorSet {
        let mut p = PriorSet::new();
        p.push(PriorSpec::GaussianCoefficients(
            GaussianCoefficientPrior::shared(1, mean, var).unwrap(),
        ));
        p
    }

    fn source(id: &str, mean: f64, alpha: f64) -> ExternalPriorSource {
        ExternalPriorSource {
            id: Arc::from(id),
            prior: gauss(mean, 1.0),
            weight: ExternalPriorWeight::power(alpha).unwrap(),
            ess: None,
        }
    }

    #[test]
    fn same_population_or_untagged_populations_skip_transport() {
        // Same tagged population: no transport, alpha unchanged.
        {
            let sources = [source("a", 1.0, 0.8)];
            let ctx = TransportContext {
                source_populations: &[Some("us")],
                target_population: Some("us"),
                policy: None,
                adjustment: None,
                coef_index: None,
            };
            let (out, outcomes) = apply_transport(&sources, &ctx).unwrap();
            assert!(!outcomes[0].required);
            assert!(out[0].prior.restrictions.is_empty());
            assert!((out[0].weight.alpha - 0.8).abs() < 1e-12);
        }

        // Untagged on both sides: no transport and no policy needed.
        {
            let sources = [source("a", 1.0, 1.0)];
            let ctx = TransportContext {
                source_populations: &[None],
                target_population: None,
                policy: None,
                adjustment: None,
                coef_index: None,
            };
            let (out, outcomes) = apply_transport(&sources, &ctx).unwrap();
            assert!(!outcomes[0].required);
            assert!(outcomes[0].alpha_override.is_none());
            assert!(outcomes[0].zero_reason.is_none());
            assert!(out[0].prior.restrictions.is_empty());
            assert_eq!(out[0].weight.alpha.to_bits(), 1.0_f64.to_bits());
            let coef = out[0].prior.gaussian_coefficients().unwrap();
            assert_eq!(coef.mean[0].to_bits(), 1.0_f64.to_bits());
            assert_eq!(coef.variance[0].to_bits(), 1.0_f64.to_bits());
        }
    }

    #[test]
    fn population_mismatch_without_policy_is_a_typed_policy_refusal_at_every_layer() {
        // Transport layer: the policy-required error code.
        {
            let sources = [source("a", 1.0, 1.0)];
            let ctx = TransportContext {
                source_populations: &[Some("us")],
                target_population: Some("eu"),
                policy: None,
                adjustment: None,
                coef_index: None,
            };
            let err = apply_transport(&sources, &ctx).unwrap_err();
            assert_eq!(err.code(), "transport_policy_required");
        }

        // Probability-error layer: a typed refusal, not a numerical failure.
        {
            let sources = [source("a", 1.0, 1.0)];
            let ctx = TransportContext {
                source_populations: &[Some("us")],
                target_population: Some("eu"),
                policy: None,
                adjustment: None,
                coef_index: None,
            };
            let err: ProbError = apply_transport(&sources, &ctx).unwrap_err().into();
            match err {
                ProbError::Refused { code, .. } => assert_eq!(code, "transport_policy_required"),
                other => panic!("a policy refusal surfaced as {other:?}"),
            }
        }

        // Composition layer: the refusal keeps its typed code.
        {
            let sources = [source("a", 1.0, 1.0)];
            let baseline = gauss(0.0, 4.0);
            let ctx = TransportContext {
                source_populations: &[Some("us")],
                target_population: Some("eu"),
                policy: None,
                adjustment: None,
                coef_index: None,
            };
            let err = compose_with_transport(&sources, &baseline, &ctx).unwrap_err();
            match err {
                ProbError::Refused { code, .. } => assert_eq!(code, "transport_policy_required"),
                other => panic!("expected ProbError::Refused, got {other:?}"),
            }
        }
    }

    #[test]
    fn every_transport_refusal_code_is_in_the_vocabulary_and_a_runtime_refusal() {
        let vocabulary = include_str!("../../../contract/reason_codes.toml");
        for error in [
            TransportError::PolicyRequired {
                source_population: Arc::from("a"),
                target_population: Arc::from("b"),
            },
            TransportError::SourceCountMismatch { n_sources: 1, n_populations: 2 },
            TransportError::InvalidWeights { message: "x" },
            TransportError::UnknownPolicy { name: Arc::from("x") },
            TransportError::CoefIndexOutOfRange { index: 3, n_coef: 1 },
        ] {
            assert!(
                vocabulary.contains(&format!("id = \"{}\"", error.code())),
                "{} is not in contract/reason_codes.toml",
                error.code()
            );
            assert!(
                antecedent_core::reason_code::is_runtime_refusal(error.code()),
                "{} is not a registered runtime-refusal code",
                error.code()
            );
        }
    }

    #[test]
    fn claim_only_records_assumption() {
        let sources = [source("a", 2.0, 1.0)];
        let baseline = gauss(0.0, 4.0);
        let ctx = TransportContext {
            source_populations: &[Some("us")],
            target_population: Some("eu"),
            policy: Some(TransportPolicy::InvariantConditionalOutcome),
            adjustment: None,
            coef_index: None,
        };
        let (composed, outcomes) = compose_with_transport(&sources, &baseline, &ctx).unwrap();
        assert!(outcomes[0].required);
        assert!(outcomes[0].alpha_override.is_none());
        assert!(
            composed.prior.restrictions.iter().any(|r| r.id.as_ref() == TRANSPORT_ASSUMPTION_ID)
        );
        assert!((composed.alphas_applied[0] - 1.0).abs() < 1e-12);
        let coef = composed.prior.gaussian_coefficients().unwrap();
        assert!(coef.mean[0].is_finite());
        assert!(coef.variance[0].is_finite() && coef.variance[0] > 0.0);
    }

    #[test]
    fn propensity_without_weights_forces_alpha_zero() {
        let sources = [source("a", 2.0, 0.9)];
        let baseline = gauss(0.0, 4.0);
        let ctx = TransportContext {
            source_populations: &[Some("us")],
            target_population: Some("eu"),
            policy: Some(TransportPolicy::InvariantPropensity),
            adjustment: None,
            coef_index: None,
        };
        let (composed, outcomes) = compose_with_transport(&sources, &baseline, &ctx).unwrap();
        assert_eq!(outcomes[0].alpha_override, Some(0.0));
        assert!((composed.alphas_requested[0] - 0.9).abs() < 1e-12);
        assert!((composed.alphas_applied[0] - 0.0).abs() < 1e-12);
        assert!(
            composed.prior.restrictions.iter().any(|r| r.id.as_ref() == TRANSPORT_ASSUMPTION_ID)
        );
    }

    #[test]
    fn weighted_moments_shift_mean() {
        // Units: effects 0, 0, 10 with weights concentrating on the last.
        let adj = TransportAdjustment::new([0.0, 0.0, 10.0], [0.0, 0.0, 1.0]).unwrap();
        let (mean, var) = adj.weighted_moments();
        assert!((mean - 10.0).abs() < 1e-12);
        // Heterogeneity variance floors when weights concentrate — diagnostic only.
        assert!((var - REWEIGHT_VAR_FLOOR).abs() < 1e-18, "var {var}");
        assert!((adj.kish_ess() - 1.0).abs() < 1e-12);

        // One effective unit is below the Kish floor: the reweighted mean is not
        // transported and the source contributes nothing (α forced to 0).
        let sources = [source("a", 0.0, 1.0)];
        let ctx = TransportContext {
            source_populations: &[Some("us")],
            target_population: Some("eu"),
            policy: Some(TransportPolicy::InvariantConditionalOutcome),
            adjustment: Some(&adj),
            coef_index: Some(0),
        };
        let baseline = gauss(0.0, 100.0);
        let (composed, outcomes) = compose_with_transport(&sources, &baseline, &ctx).unwrap();
        assert_eq!(outcomes[0].alpha_override, Some(0.0));
        let ccoef = composed.prior.gaussian_coefficients().unwrap();
        assert!(ccoef.mean[0].abs() < 1e-12, "composed mean {}", ccoef.mean[0]);
        assert!(
            (ccoef.variance[0] - 100.0).abs() < 1e-9,
            "composed variance {}",
            ccoef.variance[0]
        );
    }

    #[test]
    fn homogeneous_reweight_does_not_dogmatize_v0() {
        let adj = TransportAdjustment::new(vec![2.0; 30], vec![1.0; 30]).unwrap();
        let (mean, het) = adj.weighted_moments();
        assert!((mean - 2.0).abs() < 1e-12);
        assert!((het - REWEIGHT_VAR_FLOOR).abs() < 1e-18);

        let sources = [source("a", 0.5, 1.0)]; // V0 = 1
        let ctx = TransportContext {
            source_populations: &[Some("us")],
            target_population: Some("eu"),
            policy: Some(TransportPolicy::InvariantConditionalOutcome),
            adjustment: Some(&adj),
            coef_index: Some(0),
        };
        let (prepared, _) = apply_transport(&sources, &ctx).unwrap();
        let coef = prepared[0].prior.gaussian_coefficients().unwrap();
        assert!((coef.mean[0] - 2.0).abs() < 1e-12);
        assert!(
            (coef.variance[0] - 1.0).abs() < 1e-12,
            "homogeneous effects must not replace V0 with REWEIGHT_VAR_FLOOR; got {}",
            coef.variance[0]
        );
    }

    #[test]
    fn concentrated_weights_force_alpha_zero_below_kish_floor() {
        // 30 units, almost all mass on one: Kish ESS ~ 1, far below the floor.
        let mut effects = vec![0.0; 30];
        effects[29] = 10.0;
        let mut weights = vec![1e-3; 30];
        weights[29] = 1.0;
        let adj = TransportAdjustment::new(effects, weights).unwrap();
        assert!(adj.kish_ess() < TRANSPORT_MIN_KISH_ESS);
        let sources = [source("a", 0.0, 0.8)];
        let ctx = TransportContext {
            source_populations: &[Some("us")],
            target_population: Some("eu"),
            policy: Some(TransportPolicy::InvariantConditionalOutcome),
            adjustment: Some(&adj),
            coef_index: Some(0),
        };
        let (prepared, outcomes) = apply_transport(&sources, &ctx).unwrap();
        assert_eq!(outcomes[0].alpha_override, Some(0.0));
        assert!(outcomes[0].zero_reason.as_deref().unwrap().contains("Kish ESS"));
        assert_eq!(prepared[0].weight.alpha.abs().to_bits(), 0.0_f64.to_bits());
        let baseline = gauss(0.0, 4.0);
        let (composed, _) = compose_with_transport(&sources, &baseline, &ctx).unwrap();
        assert!((composed.alphas_requested[0] - 0.8).abs() < 1e-12);
        assert_eq!(composed.alphas_applied[0].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn reweighting_variance_widens_source_v0() {
        // 40 units, two effect levels, unequal but not concentrated weights.
        let effects: Vec<f64> = (0..40).map(|i| if i % 2 == 0 { 0.0 } else { 4.0 }).collect();
        let weights: Vec<f64> = (0..40).map(|i| if i % 2 == 0 { 1.0 } else { 3.0 }).collect();
        let adj = TransportAdjustment::new(effects.clone(), weights.clone()).unwrap();
        assert!(adj.kish_ess() >= TRANSPORT_MIN_KISH_ESS);
        let mass: f64 = weights.iter().sum();
        let mean: f64 = effects.iter().zip(&weights).map(|(e, w)| e * w).sum::<f64>() / mass;
        let expected_abs: f64 =
            effects.iter().zip(&weights).map(|(e, w)| w * w * (e - mean) * (e - mean)).sum::<f64>()
                / (mass * mass);
        assert!((adj.reweighted_mean_variance() - expected_abs).abs() < 1e-15);

        // Known sigma^2 = 2 on the source: the absolute reweighting variance is
        // converted to V0 units (divide by sigma^2) and added to the source V0.
        let mut prior = gauss(0.0, 1.0);
        prior.push(PriorSpec::KnownResidualVariance(2.0));
        let sources = [ExternalPriorSource {
            id: Arc::from("a"),
            prior,
            weight: ExternalPriorWeight::power(1.0).unwrap(),
            ess: None,
        }];
        let ctx = TransportContext {
            source_populations: &[Some("us")],
            target_population: Some("eu"),
            policy: Some(TransportPolicy::InvariantConditionalOutcome),
            adjustment: Some(&adj),
            coef_index: Some(0),
        };
        let (prepared, outcomes) = apply_transport(&sources, &ctx).unwrap();
        assert!(outcomes[0].alpha_override.is_none());
        let coef = prepared[0].prior.gaussian_coefficients().unwrap();
        assert!((coef.mean[0] - mean).abs() < 1e-12);
        assert!(
            (coef.variance[0] - (1.0 + expected_abs / 2.0)).abs() < 1e-12,
            "V0 {}",
            coef.variance[0]
        );
    }

    #[test]
    fn rejects_invalid_weights() {
        assert!(TransportAdjustment::new([1.0], [-0.1]).is_err());
        assert!(TransportAdjustment::new([1.0, 2.0], [1.0]).is_err());
        assert!(TransportAdjustment::new([1.0], [0.0]).is_err());
    }
}
