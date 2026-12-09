//! Producer-side replay for an adaptively allocated participant trial.
//!
//! This helper does not authorize an arrival: its plan must come from the
//! independently authenticated proposal. It can return a point estimate or,
//! an aligned finite approximation to the posterior arm rates and contrast.
//! The participant source is caller-attested, not independently
//! verified against the external world.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::CanonicalWriter;
use antecedent_design::proposal_receipt::{ArrivalRepresentation, ArrivalRequirement};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_stats::adaptive_inference::participant_procedure::LookDecision;

use super::adaptive_inference::consume_bound_adaptive_monitoring_contract_artifact_expecting;

/// Premises read from a checked proposal, never from an unauthenticated arrival.
pub(crate) struct AdaptiveArrivalPlan<'a> {
    pub procedure_identity: &'a str,
    pub participant_namespace: &'a str,
    pub participant_cap: u32,
    pub control_arm: usize,
    pub active_arm: usize,
    pub quantity: &'a ScientificQuantity,
    pub active_quantity: Option<&'a ScientificQuantity>,
    pub control_quantity: Option<&'a ScientificQuantity>,
    pub include_contrast: bool,
}

impl AdaptiveArrivalPlan<'_> {
    /// Canonical native identity for the proposal's protocol binding.
    pub fn identity(&self) -> Result<String, String> {
        self.quantity.validate().map_err(|error| format!("invalid quantity: {error:?}"))?;
        if self.procedure_identity.len() != 64
            || !self
                .procedure_identity
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            || self.participant_namespace.is_empty()
            || self.participant_cap == 0
            || self.control_arm != 0
            || self.active_arm == self.control_arm
            || self.quantity.role != QuantityRole::Outcome
            || self.quantity.functional_id != "mean_difference"
            || self.quantity.transform_id != "identity"
            || self.quantity.horizon != 0
            || !self.quantity.conditioning.is_empty()
        {
            return Err("invalid adaptive arrival plan".into());
        }
        let mut writer = CanonicalWriter::new("antecedent.adaptive_arrival.plan.v1");
        writer
            .text(self.procedure_identity)
            .text(self.participant_namespace)
            .word(u64::from(self.participant_cap))
            .word(self.control_arm as u64)
            .word(self.active_arm as u64);
        self.quantity.write_canonical(&mut writer);
        let old_identity = writer.finish_hex();
        match (self.active_quantity, self.control_quantity) {
            (None, None) if self.include_contrast => Ok(old_identity),
            (Some(active), Some(control)) => {
                for q in [active, control] {
                    q.validate().map_err(|error| format!("invalid arm quantity: {error:?}"))?;
                    if q.role != QuantityRole::Outcome
                        || q.functional_id != "mean"
                        || q.variable_id != self.quantity.variable_id
                        || q.variable_name != self.quantity.variable_name
                        || q.population_id != self.quantity.population_id
                        || q.units != self.quantity.units
                        || q.horizon != 0
                        || q.transform_id != "identity"
                        || !q.conditioning.is_empty()
                    {
                        return Err("invalid adaptive arm-rate quantity".into());
                    }
                }
                if active.regime_id == control.regime_id {
                    return Err("adaptive arm regimes must differ".into());
                }
                let mut writer = CanonicalWriter::new("antecedent.adaptive_arrival.plan.v2");
                writer.text(&old_identity).word(u64::from(self.include_contrast));
                active.write_canonical(&mut writer);
                control.write_canonical(&mut writer);
                Ok(writer.finish_hex())
            }
            _ => Err("adaptive arm rates must be declared together".into()),
        }
    }
}

/// The replayed posterior contrast and optional finite posterior approximation.
pub(crate) struct ReplayedAdaptiveArrival {
    pub mean: f64,
    pub quantities: Vec<ScientificQuantity>,
    pub snapshot: String,
    pub enrolled: u32,
    pub posterior: Option<AdaptiveArrivalPosterior>,
}

#[doc(hidden)]
/// Decision-facing row support and the resources retained with it.
pub struct AdaptiveArrivalPosterior {
    /// Row-major draws, one value per declared coordinate in each row.
    pub draws: Vec<f64>,
    /// Posterior mass of each row, or equal weights when absent.
    pub weights: Option<Vec<f64>>,
    /// Name of the finite integration that produced the rows.
    pub integration: &'static str,
    /// Admission held while the rows are retained.
    pub lease: Option<std::sync::Arc<antecedent_core::execution::AdmissionLease>>,
}

#[doc(hidden)]
/// Refusal while replaying an adaptive participant source.
pub enum AdaptiveReplayError {
    /// A source, protocol or numerical refusal.
    Artifact(String),
    /// A refusal under a registered detail id.
    Refused {
        /// Registered refusal detail id.
        detail: &'static str,
        /// What was refused.
        message: String,
    },
    /// The memory limit was exceeded.
    Resource,
    /// Cancellation was requested.
    Cancelled,
}

impl From<String> for AdaptiveReplayError {
    fn from(error: String) -> Self {
        Self::Artifact(error)
    }
}

impl From<&str> for AdaptiveReplayError {
    fn from(error: &str) -> Self {
        Self::Artifact(error.into())
    }
}

#[doc(hidden)]
#[derive(Clone, Copy)]
/// The arms and coordinates an aligned posterior is read for.
pub struct AlignedArms {
    /// Active arm index.
    pub active: usize,
    /// Control arm index.
    pub control: usize,
    /// Declared coordinates in each row; two for the arm rates when requested plus one for the
    /// contrast when requested, and at least one.
    pub coordinates: usize,
    /// Whether each row starts with the active and control rates.
    pub with_arm_rates: bool,
    /// Whether each row ends with the active-minus-control contrast.
    pub with_contrast: bool,
}

/// The identity of the question an aligned arrival posterior answers: the participant spec, every
/// outcome row, and the arms and coordinates the posterior is read for.
fn aligned_arrival_question(
    spec_identity: &str,
    outcomes: &[(usize, u32)],
    arms: AlignedArms,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::Declaration;
    let mut d = Declaration::new("antecedent.design.aligned_arrival_posterior.v2");
    d.field("spec", spec_identity)
        .field("outcomes", outcomes)
        .field("active", &arms.active)
        .field("control", &arms.control)
        .field("coordinates", &arms.coordinates)
        .field("with_arm_rates", &arms.with_arm_rates)
        .field("with_contrast", &arms.with_contrast);
    d.finish()
}

/// The finite aligned posterior of the active and control arm rates under the retained
/// procedure's response-correlation model, entered as one compiled program.
///
/// # Errors
/// A numerical refusal, a participant row outside the procedure's count table, the memory limit
/// or cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "One sequential posterior construction with a zero-correlation branch and a joint-support branch sharing one row appender."
)]
pub fn aligned_arrival_posterior(
    spec: &antecedent_stats::adaptive_inference::participant_procedure::ParticipantSpec,
    outcomes: &[(usize, u32)],
    arms: AlignedArms,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<AdaptiveArrivalPosterior, AdaptiveReplayError> {
    use crate::analysis::supplied_terminal::enter_family;
    const N: usize = 32;
    let publication = enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::AlignedArrivalPosterior,
        "antecedent.analysis.adaptive_arrival_adapter.aligned_arrival_posterior",
        aligned_arrival_question(&spec.identity(), outcomes, arms),
    )
    .map(|(_, publication)| publication)
    .map_err(|refusal| AdaptiveReplayError::Artifact(refusal.message().to_string()))?;
    publication.finish((|| -> Result<AdaptiveArrivalPosterior, AdaptiveReplayError> {
        let arm_count = spec.priors().len();
        if arms.active >= arm_count || arms.control >= arm_count || arms.active == arms.control {
            return Err(AdaptiveReplayError::Refused {
                detail: antecedent_core::reason_details::aligned_arrival::INVALID_ARMS,
                message: "the aligned arms must be two distinct declared arms".into(),
            });
        }
        let width = 2 * usize::from(arms.with_arm_rates) + usize::from(arms.with_contrast);
        if width == 0 || arms.coordinates != width {
            return Err(AdaptiveReplayError::Refused {
                detail: antecedent_core::reason_details::aligned_arrival::COORDINATE_MISMATCH,
                message:
                    "the declared coordinates differ from the arm rates and contrast the rows carry"
                        .into(),
            });
        }
        if outcomes.iter().any(|&(arm, n)| arm >= arm_count || n > spec.responses()) {
            return Err(AdaptiveReplayError::Refused {
                detail: antecedent_core::reason_details::aligned_arrival::OUTCOME_OUT_OF_RANGE,
                message: "an outcome row names an undeclared arm or exceeds its responses".into(),
            });
        }
        let append_row = |rows: &mut Vec<f64>, a: f64, c: f64| {
            if arms.with_arm_rates {
                rows.extend([a, c]);
            }
            if arms.with_contrast {
                rows.push(a - c);
            }
        };
        let posterior = if spec.correlation() == Some(0.0) {
            // Keep the original equal-weight construction and receipt identity for zero correlation.
            let shapes = |arm: usize| -> Result<(f64, f64), String> {
                let prior = &spec.priors()[arm].prior;
                let mut successes = 0u64;
                let mut failures = 0u64;
                for &(_, n) in outcomes.iter().filter(|(row_arm, _)| *row_arm == arm) {
                    successes += u64::from(n);
                    failures += u64::from(spec.responses() - n);
                }
                Ok((prior.alpha + successes as f64, prior.beta + failures as f64))
            };
            let (aa, ab) = shapes(arms.active)?;
            let (ca, cb) = shapes(arms.control)?;
            // A fixed two-dimensional midpoint product quadrature. Each row is a
            // paired support point of the independent joint posterior; finite rows
            // approximate the continuous law and are replayed deterministically.
            let quantiles = |a, b| {
                (0..N)
                    .map(|i| {
                        antecedent_stats::special::beta_quantile((i as f64 + 0.5) / N as f64, a, b)
                    })
                    .collect::<Vec<_>>()
            };
            let active = quantiles(aa, ab);
            let control = quantiles(ca, cb);
            let mut rows = Vec::with_capacity(N * N * arms.coordinates);
            for a in &active {
                for c in &control {
                    append_row(&mut rows, *a, *c);
                }
            }
            AdaptiveArrivalPosterior {
                draws: rows,
                weights: None,
                integration: "none:adaptive_beta_product_midpoint_32_v1",
                lease: None,
            }
        } else {
            use antecedent_stats::adaptive_inference::AdaptiveInferenceError;
            use antecedent_stats::adaptive_inference::participant_posterior::MAX_JOINT_RATE_POINTS;

            // Reserve both the native support and the retained projected rows and weights.
            let bytes = (MAX_JOINT_RATE_POINTS as u64) * (4 + arms.coordinates as u64) * 8;
            let lease = ctx.acquire_admission(0, bytes).map_err(|_| {
                if ctx.cancellation.is_cancelled() {
                    AdaptiveReplayError::Cancelled
                } else {
                    AdaptiveReplayError::Resource
                }
            })?;
            let mut counts = vec![vec![0u64; spec.responses() as usize + 1]; spec.arms()];
            for (i, &(arm, successes)) in outcomes.iter().enumerate() {
                if i % 1024 == 0 && ctx.cancellation.is_cancelled() {
                    return Err(AdaptiveReplayError::Cancelled);
                }
                let count = counts
                    .get_mut(arm)
                    .and_then(|arm| arm.get_mut(successes as usize))
                    .ok_or_else(|| AdaptiveReplayError::Refused {
                        detail:
                            antecedent_core::reason_details::aligned_arrival::OUTCOME_OUT_OF_RANGE,
                        message: "replayed participant row is outside the procedure's count table"
                            .into(),
                    })?;
                *count += 1;
            }
            let support = spec
                .joint_rate_support_within(&counts, arms.active, arms.control, ctx)
                .map_err(|error| match error {
                AdaptiveInferenceError::Cancelled => AdaptiveReplayError::Cancelled,
                AdaptiveInferenceError::Limit(_) => AdaptiveReplayError::Resource,
                error => AdaptiveReplayError::Artifact(error.to_string()),
            })?;
            let mut draws = Vec::with_capacity(support.points.len() * arms.coordinates);
            let mut weights = Vec::with_capacity(support.points.len());
            for point in support.points {
                append_row(&mut draws, point.first, point.second);
                weights.push(point.weight);
            }
            AdaptiveArrivalPosterior {
                draws,
                weights: Some(weights),
                integration: "none:adaptive_beta_binomial_conditional_bins_v1",
                lease: Some(std::sync::Arc::new(lease)),
            }
        };
        Ok(posterior)
    })())
}

/// Bind all retained identities and replay the monitoring procedure. The
/// authenticated proposal owns the scientific mapping to the binary outcome;
/// the monitoring artifact itself does not attest an outcome name or units.
#[allow(
    clippy::too_many_arguments,
    reason = "the replay keeps each independent expectation and its execution context explicit"
)]
pub(crate) fn replay_adaptive_arrival(
    bytes: &[u8],
    artifact_identity: &str,
    source_identity: &str,
    retained: &RetainedArtifactIdentity,
    plan: &AdaptiveArrivalPlan<'_>,
    requirement: &ArrivalRequirement,
    planned_sample_count: u64,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ReplayedAdaptiveArrival, AdaptiveReplayError> {
    let coordinates = requirement.coordinates().map_err(str::to_owned)?;
    let mut declared = Vec::new();
    if let (Some(active), Some(control)) = (plan.active_quantity, plan.control_quantity) {
        declared.push(active.clone());
        declared.push(control.clone());
    }
    if plan.include_contrast {
        declared.push(plan.quantity.clone());
    }
    if plan.identity()? != requirement.protocol_identity
        || !matches!(
            requirement.representation,
            ArrivalRepresentation::Mean | ArrivalRepresentation::JointDraws
        )
        || coordinates.len() != declared.len()
        || coordinates.iter().zip(&declared).any(|(a, b)| a.require_same_coordinate(b).is_err())
        || (plan.active_quantity.is_some()
            && requirement.representation != ArrivalRepresentation::JointDraws)
        || planned_sample_count != u64::from(plan.participant_cap)
    {
        return Err("adaptive plan differs from the proposal protocol".into());
    }
    let consumed = consume_bound_adaptive_monitoring_contract_artifact_expecting(
        bytes,
        artifact_identity,
        source_identity,
        retained,
    )
    .map_err(|error| error.to_string())?;
    let record = consumed.procedure_record().ok_or("missing participant procedure")?;
    let spec = record.spec();
    if spec.identity() != plan.procedure_identity
        || spec.decisions().participant_cap != Some(plan.participant_cap)
        || plan.participant_cap == 0
        || plan.control_arm != 0
        || plan.active_arm == plan.control_arm
        || plan.active_arm >= spec.arms()
    {
        return Err(
            "participant procedure, cap, or arm mapping differs from the planned trial".into()
        );
    }
    let reading = record.readings().last().ok_or("no completed look")?;
    let source = consumed.contract().participant_source().ok_or("missing participant source")?;
    requirement
        .check_sample_count(planned_sample_count, u64::from(reading.enrolled))
        .map_err(str::to_owned)?;
    if source.namespace != plan.participant_namespace
        || reading.enrolled == 0
        || reading.enrolled > plan.participant_cap
        || usize::try_from(reading.enrolled).ok() != Some(source.rows.len())
        || source.rows.iter().any(|row| row.successes.is_none())
        || reading.completed.iter().map(|&n| u64::from(n)).sum::<u64>()
            != u64::from(reading.enrolled)
        || (matches!(reading.decision, LookDecision::Continue)
            && reading.look + 1 != spec.enrolment().len())
    {
        return Err("trial is incomplete, exceeds its cap, or has pending follow-up".into());
    }
    let arm_mean = |arm: usize| {
        reading
            .posterior
            .mean
            .get(arm)
            .copied()
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
            .filter(|_| reading.completed.get(arm).copied().unwrap_or(0) > 0)
            .ok_or("an arm has no completed finite mean")
    };
    let mean = arm_mean(plan.active_arm)? - arm_mean(plan.control_arm)?;
    let outcomes = source
        .rows
        .iter()
        .map(|row| row.successes.map(|successes| (row.arm as usize, successes)))
        .collect::<Option<Vec<_>>>()
        .ok_or("pending outcome")?;
    let posterior = if requirement.representation == ArrivalRepresentation::JointDraws {
        Some(aligned_arrival_posterior(
            spec,
            &outcomes,
            AlignedArms {
                active: plan.active_arm,
                control: plan.control_arm,
                coordinates: declared.len(),
                with_arm_rates: plan.active_quantity.is_some(),
                with_contrast: plan.include_contrast,
            },
            ctx,
        )?)
    } else {
        None
    };
    Ok(ReplayedAdaptiveArrival {
        mean,
        quantities: declared,
        snapshot: source.snapshot.clone(),
        enrolled: reading.enrolled,
        posterior,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_contract::QuantityRole;

    fn quantity() -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "response".into(),
            variable_name: "response".into(),
            role: QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "participants".into(),
            regime_id: "contrast:active-control".into(),
            horizon: 0,
            functional_id: "mean_difference".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    #[test]
    fn protocol_binds_procedure_namespace_arms_cap_and_quantity() {
        let quantity = quantity();
        let plan = AdaptiveArrivalPlan {
            procedure_identity: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            participant_namespace: "trial",
            participant_cap: 10,
            control_arm: 0,
            active_arm: 1,
            quantity: &quantity,
            active_quantity: None,
            control_quantity: None,
            include_contrast: true,
        };
        let original = plan.identity().unwrap();
        let changed_namespace = AdaptiveArrivalPlan { participant_namespace: "other", ..plan };
        assert_ne!(original, changed_namespace.identity().unwrap());
        let changed_cap = AdaptiveArrivalPlan { participant_cap: 11, ..changed_namespace };
        assert_ne!(changed_namespace.identity().unwrap(), changed_cap.identity().unwrap());
        let changed_arm = AdaptiveArrivalPlan { active_arm: 2, ..changed_cap };
        assert_ne!(changed_cap.identity().unwrap(), changed_arm.identity().unwrap());
        let invalid = AdaptiveArrivalPlan { active_arm: 0, ..changed_arm };
        assert!(invalid.identity().is_err());
    }

    #[test]
    fn aligned_arrival_question_is_deterministic_and_binds_every_input() {
        let arms = AlignedArms {
            active: 1,
            control: 0,
            coordinates: 3,
            with_arm_rates: true,
            with_contrast: true,
        };
        let base = aligned_arrival_question("spec", &[(0, 1), (1, 2)], arms);
        assert_eq!(base, aligned_arrival_question("spec", &[(0, 1), (1, 2)], arms));
        assert_ne!(base, aligned_arrival_question("spec2", &[(0, 1), (1, 2)], arms));
        assert_ne!(base, aligned_arrival_question("spec", &[(0, 1), (1, 3)], arms));
        assert_ne!(
            base,
            aligned_arrival_question("spec", &[(0, 1), (1, 2)], AlignedArms { active: 2, ..arms })
        );
        assert_ne!(
            base,
            aligned_arrival_question(
                "spec",
                &[(0, 1), (1, 2)],
                AlignedArms { with_contrast: false, ..arms }
            )
        );
    }
}
