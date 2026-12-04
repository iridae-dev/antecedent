//! The release standing a build reads at run time besides verification: the units whose
//! published output has no current measurement record (ADR 0031), the product each declared
//! assay measures and the units that publish no product (ADR 0045), the artifact formats whose
//! fuzz or adversarial records are not current, and the units an entry point with records not
//! current reaches (ADR 0033).
//!
//! Every row is generated into the build: `data/measurement_standing.rs` by
//! `scripts/generate_support_matrix_docs.py`, `data/surface_standing.rs` by
//! `scripts/surfaces.py`. Nothing here reads a record. What a current measurement says (a use
//! outside the measured range, a result below nominal) is not listed here and refuses nothing.
//!
//! A release build refuses what is listed; a development build runs it and records what a
//! release build would refuse, through the same gate as verification
//! ([`antecedent_core::support_gate`]).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::container::ArtifactManifest;
use crate::wire::ArtifactKind;

/// A unit whose published output owes a measurement and has none current.
struct MeasurementOwed {
    /// `<kind>:<record id>`, as `assurance/unit_index.json` names the unit.
    unit: &'static str,
    /// Why a release build refuses it.
    missing: &'static str,
}

/// An artifact format whose fuzz or adversarial records are missing or flagged.
struct FormatStanding {
    /// The manifest kind.
    kind: &'static str,
    /// The surface element (`format:<kind>`).
    surface: &'static str,
    /// The records a release build lacks to decode it.
    missing: &'static [&'static str],
}

/// A unit reached by entry points whose surface records are not current: the index of the
/// refusal (in `ENTRY_GROUPS`) naming them.
struct UnitEntries {
    /// `<kind>:<record id>`.
    unit: &'static str,
    /// Index into `ENTRY_GROUPS`.
    group: usize,
}

/// The published product a declared assay measures (`performance_products` of the unit index).
struct AssayProduct {
    /// The assay's record id.
    assay: &'static str,
    /// The product it measures.
    product: &'static str,
}

include!("../data/measurement_standing.rs");
include!("../data/surface_standing.rs");

/// What a release build lacks, besides verification, to run the unit `kind` / `record_id`: its
/// missing measurement record, and the entry points reaching it whose surface records are not
/// current. Empty when it lacks neither.
pub(crate) fn unit_refusals(kind: &str, record_id: &str) -> Vec<&'static str> {
    let key = format!("{kind}:{record_id}");
    let mut missing = Vec::new();
    if let Ok(index) = MEASUREMENT_OWED.binary_search_by(|row| row.unit.cmp(key.as_str())) {
        missing.push(MEASUREMENT_OWED[index].missing);
    }
    if let Ok(index) = UNIT_ENTRIES.binary_search_by(|row| row.unit.cmp(key.as_str())) {
        if let Some(group) = ENTRY_GROUPS.get(UNIT_ENTRIES[index].group) {
            missing.push(group);
        }
    }
    missing
}

/// The published product the assay `assay` measures, as its unit declares it.
pub(crate) fn assay_product(assay: &str) -> Option<&'static str> {
    ASSAY_PRODUCTS
        .binary_search_by(|row| row.assay.cmp(assay))
        .ok()
        .map(|index| ASSAY_PRODUCTS[index].product)
}

/// Whether every traced return of the unit `kind` / `record_id` carried no scorable product.
pub(crate) fn publishes_no_product(kind: &str, record_id: &str) -> bool {
    let key = format!("{kind}:{record_id}");
    NO_PRODUCT_UNITS.binary_search(&key.as_str()).is_ok()
}

/// The manifest kind as the surface elements name it.
const fn kind_name(kind: &ArtifactKind) -> &str {
    match kind {
        ArtifactKind::SchemaGraph => "schema_graph",
        ArtifactKind::AnalysisTrace => "analysis_trace",
        ArtifactKind::CausalPosterior => "causal_posterior",
        ArtifactKind::ModelBundle => "model_bundle",
        ArtifactKind::Other(kind) => kind.as_str(),
    }
}

/// The surface element of the format `kind` and the records a release build lacks to decode it;
/// `None` when it lacks none, or when no unit is reachable through the format.
fn format_refusal(kind: &str) -> Option<(&'static str, &'static [&'static str])> {
    FORMATS
        .binary_search_by(|row| row.kind.cmp(kind))
        .ok()
        .map(|index| (FORMATS[index].surface, FORMATS[index].missing))
}

/// Pass the release gate of the artifact format a manifest names, before its sections are read.
///
/// # Errors
///
/// [`crate::IoError::Refused`] with the reason code `not_supported` in a release build when the
/// format's fuzz or adversarial records are missing or flagged. A development build records
/// what a release build would refuse in the calling thread's log
/// ([`antecedent_core::support_gate::drain_unscoped`]) and decodes the artifact.
pub(crate) fn require_format(manifest: &ArtifactManifest) -> Result<(), crate::IoError> {
    let Some((surface, missing)) = format_refusal(kind_name(&manifest.artifact_kind)) else {
        return Ok(());
    };
    antecedent_core::support_gate::require_supported_unscoped(surface, missing).map_err(|refusal| {
        crate::IoError::Refused { code: refusal.code(), message: refusal.to_string() }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(kind: &str) -> ArtifactManifest {
        let version = crate::wire::FormatVersion { major: 1, minor: 0 };
        ArtifactManifest {
            format_version: version,
            minimum_reader_version: version,
            artifact_kind: ArtifactKind::Other(kind.into()),
            library_version: crate::wire::SemanticVersion::from_crate_version(env!(
                "CARGO_PKG_VERSION"
            ))
            .expect("the crate version parses"),
            artifact_id: "release-standing-test".into(),
            sections: Vec::new(),
            provenance: crate::wire::ProvenanceWire { note: String::new() },
        }
    }

    fn sorted<T>(rows: &[T], key: impl Fn(&T) -> &str) -> bool {
        rows.windows(2).all(|pair| key(&pair[0]) < key(&pair[1]))
    }

    #[test]
    fn every_table_is_sorted_and_unique_so_a_lookup_finds_its_row() {
        assert!(sorted(MEASUREMENT_OWED, |row| row.unit));
        assert!(sorted(ASSAY_PRODUCTS, |row| row.assay));
        assert!(sorted(NO_PRODUCT_UNITS, |unit| *unit));
        assert!(sorted(FORMATS, |row| row.kind));
        assert!(sorted(UNIT_ENTRIES, |row| row.unit));
        assert!(UNIT_ENTRIES.iter().all(|row| row.group < ENTRY_GROUPS.len()));
        assert!(FORMATS.iter().all(|row| !row.missing.is_empty()));
    }

    #[test]
    fn a_listed_unit_names_its_missing_measurement() {
        let Some(row) = MEASUREMENT_OWED.first() else { return };
        let (kind, id) = row.unit.split_once(':').expect("kind:id");
        assert!(unit_refusals(kind, id).contains(&row.missing));
        assert!(unit_refusals("capability", "no.such.unit").is_empty());
    }

    #[test]
    fn a_unit_reached_by_an_unearned_entry_point_names_it() {
        let Some(row) = UNIT_ENTRIES.first() else { return };
        let (kind, id) = row.unit.split_once(':').expect("kind:id");
        assert!(unit_refusals(kind, id).contains(&ENTRY_GROUPS[row.group]));
    }

    #[test]
    fn an_unearned_format_is_refused_only_in_a_release_build() {
        let Some(row) = FORMATS.first() else { return };
        let _ = antecedent_core::support_gate::drain_unscoped();
        let outcome = require_format(&manifest(row.kind));
        #[cfg(not(feature = "development"))]
        assert!(matches!(outcome, Err(crate::IoError::Refused { code: "not_supported", .. })));
        #[cfg(feature = "development")]
        {
            outcome.expect("a development build decodes the format");
            let recorded = antecedent_core::support_gate::drain_unscoped();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].detail, row.surface);
        }
        assert!(require_format(&manifest("no_such_format")).is_ok());
    }
}
