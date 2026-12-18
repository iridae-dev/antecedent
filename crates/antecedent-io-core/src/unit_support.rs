//! Shared support decisions for exact named scientific publishers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(antecedent_trace_attribution)]
use std::sync::OnceLock;

use antecedent_core::{ExecutionContext, NotSupported};

#[cfg(not(antecedent_trace_attribution))]
struct NamedUnit {
    id: &'static str,
    candidate: bool,
    admitted: bool,
    missing: &'static [&'static str],
}

#[cfg(not(antecedent_trace_attribution))]
include!("../data/unit_admission.rs");

/// Whether this build admits a unit, and the evidence a release build lacks for it.
///
/// A release build admits a unit whose compile recipe is admitted and whose records are
/// current. A development build admits every unit with an admitted compile recipe, whatever
/// the currency of its records, and still lists what a release build lacks: a gate that passes
/// such a unit records that list as its would-refuse entry. A unit a release build refuses
/// lists at least its own id.
#[cfg(not(antecedent_trace_attribution))]
fn compiled_admission(
    rows: &'static [NamedUnit],
    id: &str,
) -> Option<(bool, &'static [&'static str])> {
    let position = rows.binary_search_by(|row| row.id.cmp(id)).ok()?;
    let row = &rows[position];
    let admitted = if cfg!(feature = "development") { row.candidate } else { row.admitted };
    let missing: &'static [&'static str] = if row.admitted {
        &[]
    } else if row.missing.is_empty() {
        std::slice::from_ref(&row.id)
    } else {
        row.missing
    };
    Some((admitted, missing))
}

/// One named unit's derived status.
#[cfg(any(test, antecedent_trace_attribution))]
#[derive(serde::Deserialize)]
struct SnapshotUnit {
    id: String,
    status: String,
    candidate: Option<bool>,
    #[serde(default)]
    missing_evidence: Vec<String>,
}

#[cfg(any(test, antecedent_trace_attribution))]
impl SnapshotUnit {
    fn admitted(&self) -> bool {
        crate::graphless_support::admits_snapshot_row(&self.status, self.candidate)
    }

    fn missing(&self) -> Vec<&str> {
        if crate::graphless_support::release_admits_snapshot_row(&self.status, self.candidate) {
            Vec::new()
        } else if self.missing_evidence.is_empty() {
            vec![self.id.as_str()]
        } else {
            self.missing_evidence.iter().map(String::as_str).collect()
        }
    }
}

#[cfg(any(test, antecedent_trace_attribution))]
#[derive(serde::Deserialize)]
struct UnitStatus {
    capabilities: Vec<SnapshotUnit>,
    #[serde(default)]
    constructions: Vec<SnapshotUnit>,
}

#[cfg(any(test, antecedent_trace_attribution))]
impl UnitStatus {
    fn parse(snapshot: &str) -> Option<Self> {
        let mut units: Self = serde_json::from_str(snapshot).ok()?;
        for rows in [&mut units.capabilities, &mut units.constructions] {
            rows.sort_unstable_by(|left, right| left.id.cmp(&right.id));
            if rows.windows(2).any(|pair| pair[0].id == pair[1].id) {
                return None;
            }
        }
        Some(units)
    }
}

#[cfg(any(test, antecedent_trace_attribution))]
fn named_unit<'a>(rows: &'a [SnapshotUnit], id: &str) -> Option<&'a SnapshotUnit> {
    let index = rows.binary_search_by(|row| row.id.as_str().cmp(id)).ok()?;
    rows.get(index)
}

/// The embedded units, or `None` when the snapshot does not decode, so that every
/// gated route refuses rather than runs on a misread status.
#[cfg(antecedent_trace_attribution)]
fn embedded_units() -> Option<&'static UnitStatus> {
    static UNITS: OnceLock<Option<UnitStatus>> = OnceLock::new();
    UNITS.get_or_init(|| UnitStatus::parse(crate::graphless_support::UNIT_STATUS)).as_ref()
}

#[cfg(antecedent_trace_attribution)]
fn capability_unit(id: &str) -> Option<&'static SnapshotUnit> {
    named_unit(&embedded_units()?.capabilities, id)
}

/// Whether this build admits one capability, and the evidence a release build lacks for it
/// (empty exactly when a release build admits it; see `compiled_admission`). An absent row or
/// invalid embedded snapshot yields `None`.
#[must_use]
pub fn capability_status(id: &str) -> Option<(bool, Vec<&'static str>)> {
    #[cfg(not(antecedent_trace_attribution))]
    return compiled_admission(CAPABILITIES, id)
        .map(|(admitted, missing)| (admitted, missing.to_vec()));
    #[cfg(antecedent_trace_attribution)]
    {
        let row = capability_unit(id)?;
        Some((row.admitted(), row.missing()))
    }
}

/// What a release build lacks, because of its measurement, to run the unit `kind` /
/// `record_id` (as `assurance/unit_index.json` names it): its missing or flagged measurement
/// record. Read from constants generated into the build; empty when it lacks none. The entry
/// points reaching the unit whose fuzz or adversarial records are not current are not listed
/// here: the facade appends them. What a current measurement says is never listed.
#[doc(hidden)]
#[must_use]
pub fn unit_measurement_refusals(kind: &str, record_id: &str) -> Vec<&'static str> {
    crate::release_standing::unit_measurement_refusals(kind, record_id)
}

/// Whether this build admits one construction, independently of its parent, and the evidence
/// a release build lacks for it, as [`capability_status`].
#[must_use]
pub fn construction_status(id: &str) -> Option<(bool, Vec<&'static str>)> {
    #[cfg(not(antecedent_trace_attribution))]
    return compiled_admission(CONSTRUCTIONS, id)
        .map(|(admitted, missing)| (admitted, missing.to_vec()));
    #[cfg(antecedent_trace_attribution)]
    {
        let row = named_unit(&embedded_units()?.constructions, id)?;
        Some((row.admitted(), row.missing()))
    }
}

/// Admit an exact capability before producing a fresh result.
///
/// A development build runs a capability a release build would refuse and records the
/// would-refuse entry, including one it admits on its compile recipe alone.
///
/// # Errors
/// The capability is absent or lacks release evidence (a release build).
pub fn require_capability(
    ctx: &ExecutionContext,
    capability: &'static str,
    detail: &'static str,
) -> Result<(), NotSupported> {
    #[cfg(not(antecedent_trace_attribution))]
    let standing = compiled_admission(CAPABILITIES, capability);
    #[cfg(antecedent_trace_attribution)]
    let owned = capability_status(capability);
    #[cfg(antecedent_trace_attribution)]
    let standing = owned.as_ref().map(|(admitted, missing)| (*admitted, missing.as_slice()));
    match standing {
        Some((_, [])) => Ok(()),
        Some((_, missing)) => {
            antecedent_core::support_gate::require_supported(ctx, detail, missing)
        }
        None => antecedent_core::support_gate::require_supported(ctx, detail, &[capability]),
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::{UnitStatus, named_unit};

    #[cfg(not(antecedent_trace_attribution))]
    #[test]
    fn compiled_admission_matches_the_reviewed_snapshot() {
        use super::{CAPABILITIES, CONSTRUCTIONS, compiled_admission};

        let parsed = UnitStatus::parse(crate::graphless_support::UNIT_STATUS).unwrap();
        for (raw, compiled) in
            [(parsed.capabilities, CAPABILITIES), (parsed.constructions, CONSTRUCTIONS)]
        {
            assert_eq!(raw.len(), compiled.len());
            for row in raw {
                let (admitted, missing) = compiled_admission(compiled, &row.id).unwrap();
                assert_eq!(admitted, row.admitted());
                assert_eq!(missing, row.missing().as_slice());
            }
        }
    }

    #[test]
    fn conflicting_named_standing_refuses_the_snapshot() {
        let earned = serde_json::json!({"id": "u", "status": "supported", "candidate": true});
        let owed = serde_json::json!({"id": "u", "status": "not_supported", "candidate": true});
        for group in ["capabilities", "constructions"] {
            let mut snapshot = serde_json::json!({"capabilities": [], "constructions": []});
            snapshot[group] = serde_json::json!([earned, owed]);
            assert!(UnitStatus::parse(&snapshot.to_string()).is_none());
        }
        let snapshot = serde_json::json!({"capabilities": [earned], "constructions": [owed]});
        let parsed = UnitStatus::parse(&snapshot.to_string()).unwrap();
        assert!(named_unit(&parsed.capabilities, "u").unwrap().admitted());
        assert!(named_unit(&parsed.constructions, "other").is_none());
    }
}
