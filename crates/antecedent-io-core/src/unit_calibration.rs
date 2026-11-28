//! The calibration state of an evidence unit, derived from its current coverage evidence
//! and declared scope (`parity/unit_index.json`). The support generator embeds these
//! annotations in `data/unit_support_status.json` ([`crate::graphless_support::UNIT_STATUS`]).
//! A unit without an embedded annotation is [`NOT_MEASURED`].
//!
//! A result states its unit's calibration through [`capability`] or [`unit`], never as a
//! literal, so that a unit's state follows its records.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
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
            Self::Flagged => "flagged",
            Self::Owed => "owed",
            Self::NotApplicable => "not_applicable",
        }
    }
}

#[derive(serde::Deserialize)]
struct PerformanceSnapshot {
    #[serde(default)]
    performance_evidence: HashMap<String, PerformanceEvidence>,
}

/// Current performance evidence for the given unit, determined from the reader's snapshot.
#[must_use]
pub fn performance_evidence(kind: &str, id: &str) -> PerformanceEvidence {
    static STATES: OnceLock<HashMap<String, PerformanceEvidence>> = OnceLock::new();
    let states = STATES.get_or_init(|| {
        serde_json::from_str::<PerformanceSnapshot>(include_str!(
            "../data/unit_support_status.json"
        ))
        .map(|snapshot| snapshot.performance_evidence)
        .unwrap_or_default()
    });
    states.get(&format!("{kind}:{id}")).copied().unwrap_or_default()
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

/// `<kind>:<record id>` -> state, or an empty table when the snapshot does not decode, so that
/// no unit reads as measured on a misread snapshot.
fn states() -> &'static HashMap<String, &'static str> {
    static STATES: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    STATES.get_or_init(|| {
        let snapshot: Option<Snapshot> =
            serde_json::from_str(crate::graphless_support::UNIT_STATUS).ok();
        let mut interned: HashMap<String, &'static str> = HashMap::new();
        snapshot
            .map(|snapshot| snapshot.calibration)
            .unwrap_or_default()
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
/// `graphless` or `capability`, with its `parity/unit_index.json` record id).
#[must_use]
pub fn unit(kind: &str, id: &str) -> &'static str {
    states().get(&format!("{kind}:{id}")).copied().unwrap_or(NOT_MEASURED)
}

/// The calibration state of the capability unit `id` (`parity/capability_records.toml`).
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
    fn the_snapshot_omits_the_default_state() {
        for state in states().values() {
            assert_ne!(*state, NOT_MEASURED);
            assert!(!state.is_empty());
        }
    }
}
