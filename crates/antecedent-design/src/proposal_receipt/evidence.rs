//! Evidence required by a ranked study before a producer can enter its decision.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
use antecedent_core::CanonicalWriter;
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use serde::{Deserialize, Serialize};

use crate::decision_contract::SourceRepresentation;

pub(crate) const PREFIX: &str = "antecedent.arrival_requirement.v1:";
const MAX_BYTES: usize = 64 * 1024;
const MAX_QUANTITIES: usize = 64;

/// Whether delivery must reach the planned sample size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrivalSampleCount {
    /// Delivery has exactly the planned count.
    #[default]
    Exact,
    /// The planned count is a cap. A producer must independently validate its stopping rule.
    UpToPlanned,
}

/// The scientific representation the proposal expects from the producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrivalRepresentation {
    /// Point means.
    Mean,
    /// Separate marginal draws.
    MarginalDraws,
    /// Aligned joint draws.
    JointDraws,
}

impl ArrivalRepresentation {
    /// Representation checked by the existing decision compiler.
    #[must_use]
    pub const fn source(self) -> SourceRepresentation {
        match self {
            Self::Mean => SourceRepresentation::Mean,
            Self::MarginalDraws => SourceRepresentation::MarginalDraws,
            Self::JointDraws => SourceRepresentation::JointDraws,
        }
    }
}

/// An immutable producer protocol, ordered outcome coordinates, and delivery requirements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArrivalRequirement {
    /// Native identity of the declared producer protocol, including its scientific mapping.
    pub protocol_identity: String,
    /// Ordered coordinates offered to the decision.
    pub quantities: Vec<ScientificQuantityWire>,
    /// Required representation.
    pub representation: ArrivalRepresentation,
    /// Planned enrollment interpretation.
    #[serde(default)]
    pub sample_count: ArrivalSampleCount,
}

impl ArrivalRequirement {
    /// Check the declaration and convert its ordered coordinates.
    ///
    /// # Errors
    /// Invalid protocol identity, invalid or repeated coordinates, or too many coordinates.
    pub fn coordinates(&self) -> Result<Vec<ScientificQuantity>, &'static str> {
        if self.protocol_identity.len() != 64
            || !self.protocol_identity.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err("the arrival protocol identity must be 64 lowercase hex characters");
        }
        if self.quantities.is_empty() || self.quantities.len() > MAX_QUANTITIES {
            return Err("the arrival requirement needs between 1 and 64 coordinates");
        }
        let quantities = self
            .quantities
            .iter()
            .cloned()
            .map(ScientificQuantity::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let mut identities = std::collections::BTreeSet::new();
        for quantity in &quantities {
            let mut writer = CanonicalWriter::new("antecedent.arrival.quantity.v1");
            quantity.write_canonical(&mut writer);
            if !identities.insert(writer.finish_hex()) {
                return Err("the arrival requirement repeats a scientific coordinate");
            }
        }
        Ok(quantities)
    }

    /// Check realized enrollment against the predeclared rule.
    ///
    /// # Errors
    /// Zero, over-cap, or a count different from a fixed sample requirement.
    pub fn check_sample_count(&self, planned: u64, realized: u64) -> Result<(), &'static str> {
        if realized == 0
            || realized > planned
            || (self.sample_count == ArrivalSampleCount::Exact && realized != planned)
        {
            return Err("arrived sample count differs from the planned enrollment requirement");
        }
        Ok(())
    }

    pub(crate) fn note(&self) -> Result<String, &'static str> {
        self.coordinates()?;
        let encoded = serde_json::to_string(self).map_err(|_| "invalid arrival requirement")?;
        if encoded.len() > MAX_BYTES {
            return Err("arrival requirement exceeds its byte limit");
        }
        Ok(format!("{PREFIX}{encoded}"))
    }

    pub(crate) fn read<'a>(
        notes: impl IntoIterator<Item = &'a str>,
    ) -> Result<Option<Self>, &'static str> {
        let mut notes = notes.into_iter().filter_map(|note| note.strip_prefix(PREFIX));
        let Some(encoded) = notes.next() else { return Ok(None) };
        if notes.next().is_some() || encoded.len() > MAX_BYTES {
            return Err("duplicate or oversized arrival requirement");
        }
        let requirement: Self =
            serde_json::from_str(encoded).map_err(|_| "invalid arrival requirement")?;
        let canonical = requirement.note()?;
        if canonical.strip_prefix(PREFIX) != Some(encoded) {
            return Err("arrival requirement must use its canonical encoding");
        }
        Ok(Some(requirement))
    }
}
