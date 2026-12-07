//! Lower contract utilities on an independently retained, aligned prior.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_contract::ScientificQuantity;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionIdentity, DrawAlignment,
};
use antecedent_io_core::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_io_core::retained_artifact::RetainedArtifactIdentity;
use serde::{Deserialize, Serialize};

use super::{DesignRankingArtifactError as Error, MAX_RANKING_CELLS, MAX_RANKING_STATES};
use crate::decision_contract::DecisionCriterion;

const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;
const MAX_CONTRACT_BYTES: usize = 256 * 1024;

/// Joint prior and unchanged terminal decision retained by a ranking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlignedDecisionPriorWire {
    /// Full terminal decision, in canonical contract JSON.
    pub contract: String,
    /// Retained draw artifact bytes.
    pub artifact: Vec<u8>,
    /// Independently retained draw artifact byte identity.
    pub retained_identity: String,
    /// Expected scientific identity and ordered quantities.
    pub identity: DistributionIdentity,
}

impl AlignedDecisionPriorWire {
    /// Recalculate every action's utility on the original rows. The signal sees
    /// only its declared coordinate and keeps the same latent row index.
    ///
    /// # Errors
    /// A foreign contract, unsupported belief, missing coordinate, nonfinite
    /// utility, incompatible action set, or oversized table.
    pub fn lower(
        &self,
        contract_identity: &str,
        units: &str,
        action_ids: &[String],
        signal_state: &ScientificQuantityWire,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        let invalid = Error::InvalidWire;
        if self.contract.len() > MAX_CONTRACT_BYTES || self.artifact.len() > MAX_SOURCE_BYTES {
            return Err(Error::Bounds("aligned prior"));
        }
        let contract = crate::decision_artifact::contract_from_json(&self.contract)
            .map_err(|_| invalid("aligned prior terminal contract"))?;
        if contract.identity().map_err(|_| invalid("aligned prior terminal contract"))?
            != contract_identity
            || contract.utility_units != units
            || !matches!(contract.criterion, DecisionCriterion::PosteriorExpectedUtility)
            || !contract.constraints.is_empty()
            || !contract.actions.iter().map(|action| &action.id).eq(action_ids)
        {
            return Err(invalid("aligned prior differs from the terminal contract"));
        }
        let retained = RetainedArtifactIdentity::from_hex(&self.retained_identity)
            .map_err(|_| invalid("aligned prior retained identity"))?;
        let law =
            DistributionArtifact::from_bytes_expecting(&self.artifact, &self.identity, &retained)
                .map_err(|_| invalid("aligned prior retained artifact"))?;
        let [draws, width] = law.shape();
        if draws > MAX_RANKING_STATES || draws.saturating_mul(action_ids.len()) > MAX_RANKING_CELLS
        {
            return Err(Error::Bounds("aligned prior utility table"));
        }
        let meta = law.metadata();
        if meta.identity.alignment != DrawAlignment::Joint
            || !matches!(
                law.semantic(),
                DistributionMeaningWire::ParameterPosterior
                    | DistributionMeaningWire::CausalFunctionalPosterior
                    | DistributionMeaningWire::PosteriorPredictive
                    | DistributionMeaningWire::InterventionalPredictive
            )
            || meta.supported.as_ref().is_some_and(|mask| mask.iter().any(|value| !value))
            || meta.weights.as_ref().is_some_and(|weights| {
                weights
                    .first()
                    .is_none_or(|first| *first <= 0.0 || weights.iter().any(|w| w != first))
            })
        {
            return Err(invalid(
                "aligned prior requires supported, equally weighted joint belief draws",
            ));
        }
        let coordinates = law
            .quantities()
            .iter()
            .cloned()
            .map(ScientificQuantity::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| invalid("aligned prior quantity"))?;
        let coordinate_index = |quantity: &ScientificQuantity| {
            coordinates
                .iter()
                .position(|q| q.require_same_coordinate(quantity).is_ok())
                .ok_or_else(|| invalid("aligned prior misses a terminal or signal quantity"))
        };
        let signal = ScientificQuantity::try_from(signal_state.clone())
            .map_err(|_| invalid("aligned prior signal quantity"))?;
        let signal_index = coordinate_index(&signal)?;
        let states = law.draws().chunks_exact(width).map(|row| row[signal_index]).collect();
        let mut utilities = Vec::with_capacity(action_ids.len());
        for action in &contract.actions {
            let indexes =
                action.inputs.iter().map(coordinate_index).collect::<Result<Vec<_>, _>>()?;
            let mut input = vec![0.0; indexes.len()];
            let mut values = Vec::with_capacity(draws);
            for row in law.draws().chunks_exact(width) {
                for (value, &index) in input.iter_mut().zip(&indexes) {
                    *value = row[index];
                }
                let value = action
                    .utility
                    .evaluate(&input)
                    .map_err(|_| invalid("aligned prior utility"))?;
                if !value.is_finite() {
                    return Err(invalid("aligned prior utility"));
                }
                values.push(value);
            }
            utilities.push(values);
        }
        Ok((states, utilities))
    }
}
