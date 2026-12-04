//! The unit an exported analysis result ran under (ADR 0045).
//!
//! An `analysis_result` artifact written by the compiler carries the evidence unit its producer
//! ran under in [`MEASUREMENT_UNIT_SECTION`], so a loaded result reads the same
//! [`Measurement`] as the live one. The section is descriptive and additive: it takes no part in
//! acceptance or replay, and readers that do not know it ignore it. An artifact without it
//! (every artifact written before it existed) was decided under no unit a reader can name, so
//! its measurement's reason is `NoEvidenceUnit`.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};

use crate::unit_measurement::Measurement;
use crate::{EncodedArtifact, from_cbor};

/// Section id of the unit an `analysis_result` artifact's producer ran under.
pub const MEASUREMENT_UNIT_SECTION: &str = "analysis_result.measurement_unit";

const MEASUREMENT_UNIT_FORMAT: u16 = 1;

/// The section's payload: the unit's kind and record id, as [`Measurement::of_unit`] reads them.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub(crate) struct MeasurementUnitWire {
    format: u16,
    kind: String,
    record_id: String,
}

impl MeasurementUnitWire {
    pub(crate) fn new(kind: &str, record_id: &str) -> Self {
        Self {
            format: MEASUREMENT_UNIT_FORMAT,
            kind: kind.to_owned(),
            record_id: record_id.to_owned(),
        }
    }
}

/// What the measurement records of the unit the producer of `artifact` ran under say about its
/// products. An artifact without a readable, single [`MEASUREMENT_UNIT_SECTION`] gives the
/// measurement of a result decided under no unit.
#[must_use]
pub fn carried_measurement(artifact: &EncodedArtifact) -> Measurement {
    carried_unit(artifact).map_or_else(Measurement::without_unit, |wire| {
        Measurement::of_unit(&wire.kind, &wire.record_id)
    })
}

fn carried_unit(artifact: &EncodedArtifact) -> Option<MeasurementUnitWire> {
    let mut found = artifact.sections.iter().filter(|s| s.id == MEASUREMENT_UNIT_SECTION);
    let section = found.next()?;
    if found.next().is_some() {
        return None;
    }
    let wire: MeasurementUnitWire = from_cbor(&section.data).ok()?;
    (wire.format == MEASUREMENT_UNIT_FORMAT).then_some(wire)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unit_measurement::NotMeasuredReason;

    #[test]
    fn the_unit_round_trips_and_a_missing_section_has_no_unit() {
        let wire = MeasurementUnitWire::new("capability", "discovery.sample_split_discovery");
        let bytes = crate::to_cbor(&wire).unwrap();
        let decoded: MeasurementUnitWire = from_cbor(&bytes).unwrap();
        assert_eq!(decoded, wire);
        let empty = EncodedArtifact {
            manifest: crate::ArtifactManifest {
                format_version: crate::STABLE_FORMAT,
                minimum_reader_version: crate::STABLE_FORMAT,
                artifact_kind: crate::ArtifactKind::Other("analysis_result".into()),
                library_version: crate::SemanticVersion::from_crate_version(
                    antecedent_core::VERSION,
                )
                .unwrap(),
                artifact_id: "empty".into(),
                sections: Vec::new(),
                provenance: crate::ProvenanceWire { note: String::new() },
            },
            sections: Vec::new(),
        };
        let measurement = carried_measurement(&empty);
        assert_eq!(measurement.unit(), None);
        assert_eq!(measurement.not_measured_reason(), Some(NotMeasuredReason::NoEvidenceUnit));
    }
}
