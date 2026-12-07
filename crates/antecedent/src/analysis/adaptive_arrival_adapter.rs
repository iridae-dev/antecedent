//! Producer-side replay for an adaptively allocated participant trial.
//!
//! This helper does not authorize an arrival: its plan must come from the
//! independently authenticated proposal. It can return a point estimate or,
//! for declared zero correlation, an approximate joint posterior contrast law.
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
    pub posterior_draws: Option<Vec<f64>>,
}

/// Bind all retained identities and replay the monitoring procedure. The
/// authenticated proposal owns the scientific mapping to the binary outcome;
/// the monitoring artifact itself does not attest an outcome name or units.
pub(crate) fn replay_adaptive_arrival(
    bytes: &[u8],
    artifact_identity: &str,
    source_identity: &str,
    retained: &RetainedArtifactIdentity,
    plan: &AdaptiveArrivalPlan<'_>,
    requirement: &ArrivalRequirement,
    planned_sample_count: u64,
) -> Result<ReplayedAdaptiveArrival, String> {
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
    // Under declared zero correlation the likelihood factorizes into independent
    // Bernoulli observations, giving independent conjugate arm posteriors.
    // These are posterior parameter draws, not realized future outcomes.
    let posterior_draws = if requirement.representation == ArrivalRepresentation::JointDraws {
        if spec.correlation() != Some(0.0) {
            return Err("joint adaptive posterior requires declared zero correlation".into());
        }
        let shapes = |arm: usize| -> Result<(f64, f64), String> {
            let prior = &spec.priors()[arm].prior;
            let mut successes = 0u64;
            let mut failures = 0u64;
            for row in source.rows.iter().filter(|row| row.arm as usize == arm) {
                let n = row.successes.ok_or("pending outcome")?;
                successes += u64::from(n);
                failures += u64::from(spec.responses() - n);
            }
            Ok((prior.alpha + successes as f64, prior.beta + failures as f64))
        };
        let (aa, ab) = shapes(plan.active_arm)?;
        let (ca, cb) = shapes(plan.control_arm)?;
        // A fixed two-dimensional midpoint product quadrature. Each row is a
        // paired support point of the independent joint posterior; finite rows
        // approximate the continuous law and are replayed deterministically.
        const N: usize = 32;
        let quantiles = |a, b| {
            (0..N)
                .map(|i| {
                    antecedent_stats::special::beta_quantile((i as f64 + 0.5) / N as f64, a, b)
                })
                .collect::<Vec<_>>()
        };
        let active = quantiles(aa, ab);
        let control = quantiles(ca, cb);
        let mut rows = Vec::with_capacity(N * N * declared.len());
        for a in &active {
            for c in &control {
                if plan.active_quantity.is_some() {
                    rows.extend([*a, *c]);
                }
                if plan.include_contrast {
                    rows.push(a - c);
                }
            }
        }
        Some(rows)
    } else {
        None
    };
    Ok(ReplayedAdaptiveArrival {
        mean,
        quantities: declared,
        snapshot: source.snapshot.clone(),
        enrolled: reading.enrolled,
        posterior_draws,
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
}
