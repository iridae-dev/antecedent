//! The calibration state of an evidence unit, derived from its current coverage evidence
//! and declared scope (`assurance/unit_index.json`). The support generator embeds these
//! annotations in `data/unit_support_status.json` ([`crate::graphless_support::UNIT_STATUS`]).
//! A unit without an embedded annotation is [`NOT_MEASURED`].
//!
//! A result states its unit's calibration through [`capability`] or [`unit`], never as a
//! literal, so that a unit's state follows its records.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

/// The default state of a unit without current coverage evidence.
pub const NOT_MEASURED: &str = "not_measured";

/// Currency of a unit's declared performance assay, including point, decision, and interval
/// products. Currency describes the evidence, independently of the measured outcome.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerformanceEvidence {
    /// There is current attributable measurement evidence.
    Current,
    /// Consult the individual records to select a product and performance criterion.
    AssaySpecific,
    /// Measurement evidence exists but does not attest to the current product.
    Flagged,
    /// The product declares a performance assay that is still owed.
    Owed,
    /// The result has no applicable performance evidence annotation.
    #[default]
    NotApplicable,
}

impl PerformanceEvidence {
    /// The stable public spelling of this annotation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::AssaySpecific => "assay_specific",
            Self::Flagged => "flagged",
            Self::Owed => "owed",
            Self::NotApplicable => "not_applicable",
        }
    }
}

#[derive(serde::Deserialize)]
struct PerformanceSnapshot {
    performance_evidence: HashMap<String, PerformanceEvidence>,
    performance_assays: HashMap<String, BTreeMap<String, PerformanceEvidence>>,
}

fn performance_snapshot() -> &'static PerformanceSnapshot {
    static SNAPSHOT: OnceLock<PerformanceSnapshot> = OnceLock::new();
    SNAPSHOT.get_or_init(|| {
        serde_json::from_str(include_str!("../data/unit_support_status.json"))
            .expect("the embedded unit support status must decode: regenerate it with the support generator")
    })
}

impl PerformanceSnapshot {
    fn unqualified(&self, kind: &str, id: &str) -> PerformanceEvidence {
        let key = format!("{kind}:{id}");
        let summary = self
            .performance_evidence
            .get(&key)
            .copied()
            .unwrap_or(PerformanceEvidence::NotApplicable);
        if self.performance_assays.get(&key).is_some_and(|assays| {
            assays.values().any(|state| *state == PerformanceEvidence::Current)
        }) {
            PerformanceEvidence::AssaySpecific
        } else if summary == PerformanceEvidence::Current {
            // Older snapshots contain the aggregate but identify no governing assay.
            PerformanceEvidence::Owed
        } else {
            summary
        }
    }

    fn assay(&self, kind: &str, id: &str, record: &str) -> PerformanceEvidence {
        let key = format!("{kind}:{id}");
        self.performance_assays
            .get(&key)
            .and_then(|assays| assays.get(record))
            .copied()
            .unwrap_or_else(|| {
                if self.performance_evidence.contains_key(&key)
                    || self.performance_assays.contains_key(&key)
                {
                    PerformanceEvidence::Owed
                } else {
                    PerformanceEvidence::NotApplicable
                }
            })
    }
}

/// Standing for a returned output that has not selected a particular assay.
#[must_use]
pub fn unqualified_performance_evidence(kind: &str, id: &str) -> PerformanceEvidence {
    performance_snapshot().unqualified(kind, id)
}

/// The recorded state of a named assay on its exact publisher.
#[must_use]
pub fn performance_assay(kind: &str, id: &str, record: &str) -> PerformanceEvidence {
    performance_snapshot().assay(kind, id, record)
}

/// All individually attributable assays of a publisher, including outstanding obligations.
#[must_use]
pub fn performance_assays(
    kind: &str,
    id: &str,
) -> Option<&'static BTreeMap<String, PerformanceEvidence>> {
    performance_snapshot().performance_assays.get(&format!("{kind}:{id}"))
}

/// The first unit with declared assays, for tests that need a real row.
#[cfg(test)]
pub(crate) fn first_performance_assays()
-> Option<(&'static String, &'static BTreeMap<String, PerformanceEvidence>)> {
    performance_snapshot().performance_assays.iter().min_by_key(|(key, _)| key.as_str())
}

/// Aggregate currency for the unit's registered assays. A product-specific display
/// reads the exact governing assay through [`performance_assay`].
#[must_use]
pub fn performance_evidence(kind: &str, id: &str) -> PerformanceEvidence {
    performance_snapshot()
        .performance_evidence
        .get(&format!("{kind}:{id}"))
        .copied()
        .unwrap_or(PerformanceEvidence::NotApplicable)
}

/// Fixed marker for an existing artifact format that carries no calibration evidence.
///
/// Retained artifacts replay independently of the reader's evidence snapshot. Live
/// calibration is queried separately for the unit that produced a result.
pub const LEGACY_WIRE_STATUS: &str = "not_measured";

/// Validate the vocabulary of a v1 field whose producer embedded a calibration annotation.
///
/// These labels describe the producer's historical metadata. A reader determines current
/// calibration separately from the unit or the interval's verified coverage record.
#[must_use]
pub fn is_v1_wire_status(status: &str) -> bool {
    matches!(
        status,
        LEGACY_WIRE_STATUS
            | "calibrated"
            | "measured_below_nominal"
            | "no_interval_reported"
            | "estimator_grid_not_measured"
    )
}

#[derive(serde::Deserialize)]
struct Snapshot {
    #[serde(default)]
    calibration: HashMap<String, String>,
}

/// `<kind>:<record id>` -> state. The embedded snapshot must decode; a snapshot that carries
/// no `calibration` table leaves every unit at [`NOT_MEASURED`].
fn states() -> &'static HashMap<String, &'static str> {
    static STATES: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    STATES.get_or_init(|| {
        let snapshot: Snapshot = serde_json::from_str(crate::graphless_support::UNIT_STATUS)
            .expect("the embedded unit support status must decode: regenerate it with the support generator");
        let mut interned: HashMap<String, &'static str> = HashMap::new();
        snapshot
            .calibration
            .into_iter()
            .map(|(unit, state)| {
                let state = *interned
                    .entry(state.clone())
                    .or_insert_with(|| Box::leak(state.into_boxed_str()));
                (unit, state)
            })
            .collect()
    })
}

/// The calibration state of the unit `id` of kind `kind` (`matrix`, `construction`,
/// `graphless` or `capability`, with its `assurance/unit_index.json` record id).
#[must_use]
pub fn unit(kind: &str, id: &str) -> &'static str {
    states().get(&format!("{kind}:{id}")).copied().unwrap_or(NOT_MEASURED)
}

/// The calibration state of the capability unit `id` (`assurance/support/capability_records.toml`).
#[must_use]
pub fn capability(id: &str) -> &'static str {
    unit("capability", id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unlisted_unit_is_not_measured() {
        assert_eq!(capability("no.such.unit"), NOT_MEASURED);
        assert_eq!(
            performance_evidence("capability", "no.such.unit"),
            PerformanceEvidence::NotApplicable
        );
    }

    #[test]
    fn performance_evidence_and_interval_calibration_decode_independently() {
        let raw = r#"{
            "performance_evidence": {"direct:a": "current", "direct:b": "flagged", "direct:c": "owed"},
            "performance_assays": {},
            "calibration": {"direct:a": "no_interval_reported"}
        }"#;
        let performance = serde_json::from_str::<PerformanceSnapshot>(raw).unwrap();
        assert_eq!(performance.performance_evidence["direct:a"], PerformanceEvidence::Current);
        assert_eq!(performance.performance_evidence["direct:b"], PerformanceEvidence::Flagged);
        assert_eq!(performance.performance_evidence["direct:c"], PerformanceEvidence::Owed);
        let malformed = raw.replace("current", "unknown");
        assert!(serde_json::from_str::<PerformanceSnapshot>(&malformed).is_err());
        let calibration = serde_json::from_str::<Snapshot>(&malformed).unwrap();
        assert_eq!(calibration.calibration["direct:a"], "no_interval_reported");
    }

    #[test]
    fn a_decision_assay_cannot_supply_an_interval_or_another_publisher() {
        let snapshot: PerformanceSnapshot = serde_json::from_str(
            r#"{
            "performance_evidence":{"capability:analysis":"current","capability:sibling":"flagged"},
            "performance_assays":{
                "capability:analysis":{"decision.regret":"current","interval.coverage":"owed"},
                "capability:sibling":{"decision.regret":"flagged"}
            }
        }"#,
        )
        .unwrap();
        assert_eq!(
            snapshot.unqualified("capability", "analysis"),
            PerformanceEvidence::AssaySpecific
        );
        assert_eq!(
            snapshot.assay("capability", "analysis", "decision.regret"),
            PerformanceEvidence::Current
        );
        assert_eq!(
            snapshot.assay("capability", "analysis", "interval.coverage"),
            PerformanceEvidence::Owed
        );
        assert_eq!(
            snapshot.assay("capability", "analysis", "point.bias"),
            PerformanceEvidence::Owed
        );
        assert_eq!(
            snapshot.assay("capability", "sibling", "decision.regret"),
            PerformanceEvidence::Flagged
        );
    }

    #[test]
    fn the_snapshot_omits_the_default_state() {
        for state in states().values() {
            assert_ne!(*state, NOT_MEASURED);
            assert!(!state.is_empty());
        }
    }
}
