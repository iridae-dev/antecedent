//! Proposal-bound replay of a finite-history longitudinal joint posterior.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_design::proposal_receipt::{ArrivalRepresentation, ArrivalRequirement};
use antecedent_estimate::joint_design::compiled::{
    JointDesignInference, JointDesignLaw, JointDesignRecipe, JointNativeDesignLaw,
};
use antecedent_estimate::joint_design::longitudinal::{
    LongitudinalDirichletPrior, LongitudinalJointDesign,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_io::{RetainedArtifactIdentity, bind_retained_artifact};
use antecedent_stats::result_law::LawEvidence;
use serde::{Deserialize, Serialize};

use super::joint_panel::designs::{DesignArtifactLimits, replay_native_joint_design_execution};

/// Replay a retained longitudinal execution and return its independent episode IDs.
/// The caller declares the ledger namespace for these IDs separately.
///
/// # Errors
/// An empty or oversized namespace, a changed retained identity, or a replay refusal.
pub fn replay_longitudinal_observation_ids_expecting(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    namespace: &str,
    ctx: &ExecutionContext,
) -> Result<Vec<String>, String> {
    if namespace.trim().is_empty() || namespace.len() > 1024 {
        return Err("longitudinal observation namespace is empty or exceeds bounds".into());
    }
    bind_retained_artifact(bytes, retained).map_err(|e| e.to_string())?;
    let replayed =
        replay_native_joint_design_execution(bytes, ctx, DesignArtifactLimits::default())
            .map_err(|e| e.to_string())?;
    let JointDesignRecipe::Longitudinal { episodes, .. } = replayed.prepared().recipe() else {
        return Err("producer is not a compiled longitudinal episode design".into());
    };
    let ids = episodes
        .iter()
        .map(|episode| {
            super::evidence_ledger::ObservationId::from_key(namespace, episode.id.as_bytes())
                .to_hex()
        })
        .collect::<Vec<_>>();
    if ids.iter().collect::<std::collections::BTreeSet<_>>().len() != ids.len() {
        return Err("longitudinal episode identities are not unique".into());
    }
    Ok(ids)
}

/// The producer declaration fixed before the new episode data arrive.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LongitudinalArrivalPlan {
    /// Schema name of the treatment represented by each joint assignment code.
    pub treatment_variable: String,
    /// Schema names whose jointly observed states form each time's history.
    pub history_variables: Vec<String>,
    /// History schedules and declared sequential premises.
    pub design: LongitudinalJointDesign,
    /// Full fixed-support posterior prior and reproducible draw stream.
    pub prior: LongitudinalDirichletPrior,
    /// Ordered scientific meanings of the world means. The outcome name and
    /// units are caller-attested because the numeric source does not name them.
    pub quantities: Vec<ScientificQuantityWire>,
    /// Ledger namespace for the original episode IDs, when current use is intended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_namespace: Option<String>,
}

impl LongitudinalArrivalPlan {
    /// Exact pre-data plan identity, independent of delivered episodes.
    ///
    /// # Errors
    /// An invalid plan or a coordinate that cannot be encoded.
    pub fn identity(&self) -> Result<String, String> {
        self.coordinates()?;
        let bytes = antecedent_io::to_cbor(self).map_err(|e| e.to_string())?;
        Ok(CanonicalWriter::new("antecedent.longitudinal_arrival.plan.v1")
            .bytes(&bytes)
            .finish_hex())
    }

    fn coordinates(&self) -> Result<Vec<ScientificQuantity>, String> {
        if self.treatment_variable.trim().is_empty()
            || self
                .observation_namespace
                .as_ref()
                .is_some_and(|namespace| namespace.trim().is_empty() || namespace.len() > 1024)
            || self.history_variables.is_empty()
            || self.history_variables.iter().any(|name| name.trim().is_empty())
            || self
                .design
                .worlds
                .iter()
                .any(|(_, schedule)| schedule.len() != self.history_variables.len())
        {
            return Err("longitudinal treatment mapping is missing".into());
        }
        let quantities = self
            .quantities
            .iter()
            .cloned()
            .map(ScientificQuantity::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(std::string::ToString::to_string)?;
        if quantities.len() != self.design.worlds.len() || quantities.is_empty() {
            return Err("longitudinal plan requires one coordinate per ordered world".into());
        }
        for (q, (world, schedule)) in quantities.iter().zip(&self.design.worlds) {
            if q.role != QuantityRole::Outcome
                || q.population_id != self.design.sampling_population
                || q.regime_id != format!("schedule:{world}")
                || q.functional_id != "mean"
                || q.horizon as usize != schedule.len()
                || q.transform_id != "identity"
                || !q.conditioning.is_empty()
            {
                return Err(
                    "longitudinal quantity does not name its ordered world, population and mean"
                        .into(),
                );
            }
        }
        Ok(quantities)
    }
}

/// Replay real episodes and all shared mechanism draws. Only this owned native
/// producer can issue the resulting law; currentness is still not established.
pub(crate) fn replay_longitudinal_arrival(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    plan: &LongitudinalArrivalPlan,
    requirement: &ArrivalRequirement,
    planned_count: u64,
    ctx: &ExecutionContext,
) -> Result<DistributionArtifact, String> {
    let coordinates = plan.coordinates()?;
    let expected = requirement.coordinates().map_err(str::to_owned)?;
    if requirement.protocol_identity != plan.identity()?
        || requirement.representation != ArrivalRepresentation::JointDraws
        || expected.len() != coordinates.len()
        || expected.iter().zip(&coordinates).any(|(a, b)| a.require_same_coordinate(b).is_err())
    {
        return Err("longitudinal plan, ordered coordinates or joint representation differ from the proposal".into());
    }
    bind_retained_artifact(bytes, retained).map_err(|e| e.to_string())?;
    let replayed =
        replay_native_joint_design_execution(bytes, ctx, DesignArtifactLimits::default())
            .map_err(|e| e.to_string())?;
    let JointDesignRecipe::Longitudinal { design, episodes } = replayed.prepared().recipe() else {
        return Err("producer is not a compiled longitudinal episode design".into());
    };
    let JointDesignInference::LongitudinalDirichlet { prior } = replayed.inference() else {
        return Err("producer did not retain the joint longitudinal posterior".into());
    };
    // This producer retains no enrollment stopping rule. Do not treat an
    // abbreviated history as authorized merely because it lies below the cap.
    if episodes.len() as u64 != planned_count {
        return Err("longitudinal source does not establish a valid early stop".into());
    }
    if design != &plan.design || prior != &plan.prior {
        return Err("replayed history design or posterior differs from the planned protocol".into());
    }
    requirement.check_sample_count(planned_count, episodes.len() as u64).map_err(str::to_owned)?;
    let JointNativeDesignLaw::Moments(JointDesignLaw::Bayesian(posterior)) = replayed.law() else {
        return Err("replayed source does not carry aligned posterior rows".into());
    };
    if posterior.estimate.worlds
        != design.worlds.iter().map(|(key, _)| key.clone()).collect::<Vec<_>>()
    {
        return Err("replayed posterior worlds differ from the declared order".into());
    }
    let rows = posterior.draws.iter().flatten().copied().collect::<Vec<_>>();
    let source = replayed.dependency_identity().to_hex();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::CausalFunctionalPosterior,
        &coordinates,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: source.clone(),
            provider_id: replayed.program_identity().to_hex(),
            rng_id: format!("longitudinal_dirichlet:{}:{}", prior.seed, prior.draws),
            snapshot_id: source,
            causal_contract_id: format!(
                "native_joint_design:{}",
                replayed.program_identity().to_hex()
            ),
        },
    )
    .map_err(|e| e.to_string())?;
    // Episode ids are ledger observations only inside the plan's namespace. Without one,
    // the same raw id in two studies need not be the same unit, so overlap is undecidable.
    let evidence = match plan.observation_namespace.as_deref() {
        Some(namespace) => LawEvidence::declared(
            episodes
                .iter()
                .map(|episode| {
                    super::evidence_ledger::ObservationId::from_key(
                        namespace,
                        episode.id.as_bytes(),
                    )
                    .digest()
                })
                .collect(),
        ),
        None => LawEvidence::undeclared(),
    };
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [posterior.draws.len(), coordinates.len()],
            weights: None,
            supported: Some(vec![true; coordinates.len()]),
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::NativeSupported,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        rows,
    )
    .map_err(|e| e.to_string())
    .map(|artifact| artifact.with_evidence(evidence))
}
