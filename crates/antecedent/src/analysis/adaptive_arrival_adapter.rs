//! Producer-side replay for an adaptively allocated participant trial.
//!
//! This helper does not authorize an arrival: its plan must come from the
//! independently authenticated proposal, and its result is only a point
//! estimate. The participant source is caller-attested, not independently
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
        Ok(writer.finish_hex())
    }
}

/// The replayed posterior-mean contrast; no interval or outcome law.
pub(crate) struct ReplayedAdaptiveArrival {
    pub mean: f64,
    pub quantity: ScientificQuantity,
    pub snapshot: String,
    pub enrolled: u32,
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
    if plan.identity()? != requirement.protocol_identity
        || requirement.representation != ArrivalRepresentation::Mean
        || coordinates.len() != 1
        || coordinates[0].require_same_coordinate(plan.quantity).is_err()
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
    Ok(ReplayedAdaptiveArrival {
        mean,
        quantity: plan.quantity.clone(),
        snapshot: source.snapshot.clone(),
        enrolled: reading.enrolled,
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
