//! The facade's conversion from the shared `not_supported` refusal, and the gate an entry point
//! of a capability unit outside the support matrix passes through.
//!
//! A route listed under a capability record (`parity/capability_records.toml`) has no support
//! status of its own: it runs as an entry point of the unit that owns it. The unit's status is
//! derived from the support model by `scripts/generate_support_matrix_docs.py` into
//! `antecedent-io-core/data/unit_support_status.json`, which this build embeds.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::OnceLock;

use antecedent_core::{ExecutionContext, NotSupported};

use crate::error::CausalError;

use super::cell::{CellStatus, SupportRefusal};

impl From<NotSupported> for CausalError {
    fn from(refusal: NotSupported) -> Self {
        Self::Support { id: SupportRefusal::NotSupported, message: refusal.message() }
    }
}

/// One named unit's derived status.
#[derive(serde::Deserialize)]
struct NamedUnit {
    id: String,
    status: String,
    candidate: Option<bool>,
    #[serde(default)]
    missing_evidence: Vec<String>,
}

impl NamedUnit {
    fn admitted(&self) -> bool {
        antecedent_io_core::graphless_support::admits_snapshot_row(&self.status, self.candidate)
    }

    fn missing(&self) -> Vec<&str> {
        if self.admitted() {
            Vec::new()
        } else {
            self.missing_evidence.iter().map(String::as_str).collect()
        }
    }
}

#[derive(serde::Deserialize)]
struct UnitStatus {
    capabilities: Vec<NamedUnit>,
    #[serde(default)]
    constructions: Vec<NamedUnit>,
}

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

fn named_unit<'a>(rows: &'a [NamedUnit], id: &str) -> Option<&'a NamedUnit> {
    let index = rows.binary_search_by(|row| row.id.as_str().cmp(id)).ok()?;
    rows.get(index)
}

/// The embedded units, or `None` when the snapshot does not decode, so that every
/// gated route refuses rather than runs on a misread status.
fn embedded_units() -> Option<&'static UnitStatus> {
    static UNITS: OnceLock<Option<UnitStatus>> = OnceLock::new();
    UNITS
        .get_or_init(|| UnitStatus::parse(antecedent_io_core::graphless_support::UNIT_STATUS))
        .as_ref()
}

fn capability_unit(id: &str) -> Option<&'static NamedUnit> {
    named_unit(&embedded_units()?.capabilities, id)
}

/// Read the support of a construction, independently of the support of its parent cell.
pub(crate) fn construction_status(unit: &super::UnitRef) -> Option<super::unit::UnitDecision> {
    let id = unit.record_id();
    let recorded = named_unit(&embedded_units()?.constructions, &id)?;
    let status = if recorded.admitted() { CellStatus::Supported } else { CellStatus::NotSupported };
    Some(super::unit::UnitDecision {
        status,
        unit: unit.clone(),
        missing_evidence: recorded.missing(),
    })
}

/// Whether the capability unit `capability` is supported in this build's derived status.
#[must_use]
pub(crate) fn capability_supported(capability: &str) -> bool {
    let supported = capability_unit(capability).is_some_and(NamedUnit::admitted);
    super::trace::executed_record(
        "capability",
        capability,
        if supported { &CellStatus::Supported } else { &CellStatus::NotSupported },
    );
    supported
}

/// The derived status of the capability unit `capability`: whether it is supported and the
/// missing evidence it lists. `None` when the snapshot does not decode or names no such unit.
#[must_use]
pub(super) fn capability_status(capability: &str) -> Option<(bool, Vec<&'static str>)> {
    let unit = capability_unit(capability)?;
    Some((unit.admitted(), unit.missing()))
}

/// Refuse the entry point `route` of the capability unit `capability` when that unit is not
/// supported.
///
/// Release: [`NotSupported`] naming `route`, with the unit's missing evidence (or the unit
/// itself when it lists none). Development: records what a release build would refuse in the
/// log every clone of `ctx` shares, and the route runs.
///
/// # Errors
///
/// [`NotSupported`] in a release build when `capability` is not a supported unit.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "no entry point gates on a capability record; the support tests read it"
    )
)]
pub(crate) fn require_capability_route(
    ctx: &ExecutionContext,
    capability: &'static str,
    route: &'static str,
) -> Result<(), NotSupported> {
    capability_route_gate(capability, route, |detail, missing| {
        antecedent_core::support_gate::require_supported(ctx, detail, missing)
    })
}

/// [`require_capability_route`] for an entry point that compiles without an
/// [`ExecutionContext`]. A development build records into the calling thread's log
/// ([`antecedent_core::support_gate::drain_unscoped`]).
///
/// # Errors
///
/// [`NotSupported`] in a release build when `capability` is not a supported unit.
#[allow(dead_code, reason = "no entry point gates on a capability record without a context")]
pub(crate) fn require_capability_route_unscoped(
    capability: &'static str,
    route: &'static str,
) -> Result<(), NotSupported> {
    capability_route_gate(
        capability,
        route,
        antecedent_core::support_gate::require_supported_unscoped,
    )
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "no entry point gates on a capability record; the support tests read it"
    )
)]
fn capability_route_gate(
    capability: &'static str,
    route: &'static str,
    gate: impl FnOnce(&'static str, &[&str]) -> Result<(), NotSupported>,
) -> Result<(), NotSupported> {
    if capability_supported(capability) {
        return Ok(());
    }
    let listed = capability_unit(capability)
        .map(|unit| unit.missing_evidence.iter().map(String::as_str).collect::<Vec<_>>())
        .filter(|missing| !missing.is_empty());
    gate(route, listed.as_deref().unwrap_or(&[capability]))
}

#[cfg(test)]
mod snapshot_tests {
    use super::{UnitStatus, named_unit};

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
