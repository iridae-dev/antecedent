//! Canonical settings for a named action on a declared finite grid.
// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};

use super::{MAX_LABEL_BYTES, SequentialResult};

const PREFIX: &str = "antecedent:action-setting:v1:";

/// A point in a named action family's declared numeric domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionSetting {
    /// Name of the category of intervention.
    pub family: String,
    /// Meaning of the numeric parameter, such as dose or duration.
    pub parameter: String,
    /// Units of the parameter and bounds.
    pub units: String,
    /// The closed interval on which the parameter is declared.
    pub bounds: (f64, f64),
    /// The fixed setting for this action.
    pub value: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SettingWire {
    family: String,
    parameter: String,
    units: String,
    bounds_bits: [u64; 2],
    value_bits: u64,
}

fn invalid(message: &str) -> super::SequentialEvaluationError {
    refusal!(
        "invalid_argument",
        antecedent_core::reason_details::sequential_evaluation::ACTION_LABEL,
        message,
        "declare one finite in-range value per named action setting with consistent parameter units and bounds",
    )
}

impl ActionSetting {
    /// Lower the setting to the retained label used by the finite policy compiler.
    /// # Errors
    /// Blank declarations, non-finite or out-of-range values, or a label above the wire bound.
    pub fn to_label(&self) -> SequentialResult<String> {
        let (lo, hi) = self.bounds;
        if [&self.family, &self.parameter, &self.units]
            .iter()
            .any(|text| text.trim().is_empty() || text.len() > MAX_LABEL_BYTES)
            || !(lo.is_finite() && hi.is_finite() && self.value.is_finite())
            || !(lo <= self.value && self.value <= hi)
        {
            return Err(invalid("invalid action setting or bounds"));
        }
        // A signed zero denotes the same parameter value and cannot name two settings.
        let bits = |value: f64| if value == 0.0 { 0 } else { value.to_bits() };
        let canonical = SettingWire {
            family: self.family.clone(),
            parameter: self.parameter.clone(),
            units: self.units.clone(),
            bounds_bits: [bits(lo), bits(hi)],
            value_bits: bits(self.value),
        };
        let wire =
            serde_json::to_string(&canonical).map_err(|_| invalid("invalid action setting"))?;
        let label = format!("{PREFIX}{wire}");
        if label.len() > MAX_LABEL_BYTES {
            return Err(invalid("action setting label exceeds its byte limit"));
        }
        Ok(label)
    }

    /// Read and validate a retained setting. An ordinary categorical label has no setting.
    /// # Errors
    /// A label with the reserved prefix is malformed, noncanonical or out of bounds.
    pub fn from_label(label: &str) -> SequentialResult<Option<Self>> {
        let Some(wire) = label.strip_prefix(PREFIX) else { return Ok(None) };
        if label.len() > MAX_LABEL_BYTES {
            return Err(invalid("action setting label exceeds its byte limit"));
        }
        let wire: SettingWire =
            serde_json::from_str(wire).map_err(|_| invalid("invalid action setting"))?;
        let setting = Self {
            family: wire.family,
            parameter: wire.parameter,
            units: wire.units,
            bounds: (f64::from_bits(wire.bounds_bits[0]), f64::from_bits(wire.bounds_bits[1])),
            value: f64::from_bits(wire.value_bits),
        };
        if setting.to_label()? != label {
            return Err(invalid("noncanonical action setting label"));
        }
        Ok(Some(setting))
    }

    pub(super) fn same_domain(&self, other: &Self) -> bool {
        self.parameter == other.parameter
            && self.units == other.units
            && self.bounds == other.bounds
    }
}

pub(super) fn check_domains(actions: &[super::ActionSpec]) -> SequentialResult<()> {
    let mut families = std::collections::BTreeMap::<String, ActionSetting>::new();
    for action in actions {
        if let Some(setting) = ActionSetting::from_label(&action.label)? {
            if let Some(previous) = families.get(&setting.family) {
                if !previous.same_domain(&setting) {
                    return Err(invalid(
                        "action family settings declare different parameter domains",
                    ));
                }
            } else {
                families.insert(setting.family.clone(), setting);
            }
        }
    }
    if actions.iter().any(|action| families.contains_key(&action.label)) {
        return Err(invalid("an action family cannot be both categorical and parameterized"));
    }
    Ok(())
}
