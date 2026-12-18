//! Artifact format migration registry.
//!
//! Supported durable formats: `0.1`–`0.4` (migrate-from) and `0.5` (stable).
//! Format `0.5` adds the optional identified-set interval on structural-mixture
//! results; a `0.4` payload has no such field and decodes with it absent.
//! Analysis results with withheld mediation points and causal posteriors
//! reporting nonzero unevaluable mass admit scoped format `0.6`, and a saved study
//! (`study`) admits scoped format `0.7`, without migration. Other unsupported versions and kinds fail explicitly.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::container::{
    CompressPolicy, EncodedArtifact, SectionBytes, section_descriptor_with_policy,
};
use crate::convert::{from_cbor, schema_wire_from_v01, to_cbor};
use crate::error::IoError;
use crate::wire::{FormatVersion, SchemaWire, SchemaWireV01};

/// Frozen stable format for durable artifacts.
pub const STABLE_FORMAT: FormatVersion = FormatVersion { major: 0, minor: 5 };

/// Formats this reader can migrate *from* into [`STABLE_FORMAT`].
pub const SUPPORTED_SOURCE_FORMATS: &[FormatVersion] = &[
    FormatVersion { major: 0, minor: 1 },
    FormatVersion { major: 0, minor: 2 },
    FormatVersion { major: 0, minor: 3 },
    FormatVersion { major: 0, minor: 4 },
    FormatVersion { major: 0, minor: 5 },
];

/// True when `v` is a generally supported source format. Scoped 0.6
/// extensions are checked against the artifact kind separately.
#[must_use]
pub fn is_supported_source(v: FormatVersion) -> bool {
    SUPPORTED_SOURCE_FORMATS.contains(&v)
}

/// Migrate an encoded artifact's format version toward [`STABLE_FORMAT`].
/// Supported scoped 0.6 extensions remain at 0.6.
///
/// # Errors
///
/// Unsupported source format versions.
pub fn migrate_artifact(mut artifact: EncodedArtifact) -> Result<EncodedArtifact, IoError> {
    let from = artifact.manifest.format_version;
    if from == crate::posterior::UNEVALUABLE_MASS_FORMAT
        && artifact.manifest.minimum_reader_version == from
        && artifact.manifest.artifact_kind == crate::ArtifactKind::CausalPosterior
    {
        return Ok(artifact);
    }
    // Format 0.6 stays 0.6 for an analysis result with a withheld mediation
    // point, and for a compiled study. Neither is relabeled as 0.5.
    if from == crate::analysis_result_artifact::ABSENT_MEDIATION_POINT_FORMAT
        && artifact.manifest.minimum_reader_version == from
        && artifact.manifest.artifact_kind
            == crate::ArtifactKind::Other(crate::artifact_kinds::ANALYSIS_RESULT.into())
    {
        return Ok(artifact);
    }
    if from == crate::compiled_study::FORMAT
        && artifact.manifest.artifact_kind
            == crate::ArtifactKind::Other(crate::compiled_study::KIND.into())
    {
        return Ok(artifact);
    }
    if !is_supported_source(from) {
        return Err(IoError::UnsupportedFormat { major: from.major, minor: from.minor });
    }
    if artifact.manifest.minimum_reader_version.major > STABLE_FORMAT.major
        || (artifact.manifest.minimum_reader_version.major == STABLE_FORMAT.major
            && artifact.manifest.minimum_reader_version.minor > STABLE_FORMAT.minor)
    {
        return Err(IoError::UnsupportedFormat {
            major: artifact.manifest.minimum_reader_version.major,
            minor: artifact.manifest.minimum_reader_version.minor,
        });
    }
    if from == STABLE_FORMAT {
        return Ok(artifact);
    }
    if from == (FormatVersion { major: 0, minor: 1 }) {
        artifact = migrate_0_1_to_0_2(artifact)?;
    }
    artifact.manifest.format_version = STABLE_FORMAT;
    artifact.manifest.minimum_reader_version = STABLE_FORMAT;
    Ok(artifact)
}

fn migrate_0_1_to_0_2(mut artifact: EncodedArtifact) -> Result<EncodedArtifact, IoError> {
    // The zip below pairs descriptors with section bytes positionally. If the two vectors
    // disagree in length the tail is dropped silently, which would migrate part of an
    // artifact and stamp the result as fully migrated.
    if artifact.manifest.sections.len() != artifact.sections.len() {
        return Err(IoError::Convert(
            "artifact manifest section count does not match its section payloads".into(),
        ));
    }
    for (desc, sec) in artifact.manifest.sections.iter_mut().zip(artifact.sections.iter_mut()) {
        if desc.id == "schema" {
            // Prefer already-v2 decode (`variables`); else upgrade skinny v01 (`variable_names`).
            // The two wire shapes require different fields, so they do not cross-decode.
            let upgraded = if let Ok(w) = from_cbor::<SchemaWire>(&sec.data) {
                w
            } else {
                let v01: SchemaWireV01 = from_cbor(&sec.data)?;
                schema_wire_from_v01(&v01)
            };
            let bytes = to_cbor(&upgraded)?;
            *desc = section_descriptor_with_policy(
                desc.id.clone(),
                desc.content_type.clone(),
                &bytes,
                CompressPolicy::Auto,
            );
            desc.logical_schema = "schema.v2".into();
            *sec = SectionBytes::new(sec.id.clone(), bytes);
        }
    }
    Ok(artifact)
}

/// Read a container and migrate to [`STABLE_FORMAT`], preserving supported
/// scoped extensions at their original version.
///
/// # Errors
///
/// IO, container, or migration failures.
pub fn read_and_migrate<R: std::io::Read>(r: R) -> Result<EncodedArtifact, IoError> {
    let artifact = EncodedArtifact::read_from(r)?;
    migrate_artifact(artifact)
}

#[cfg(test)]
mod tests {
    use antecedent_core::VERSION;

    use super::*;
    use crate::container::{ArtifactManifest, SectionBytes, section_descriptor};
    use crate::convert::to_cbor;
    use crate::wire::{ArtifactKind, ProvenanceWire, SemanticVersion};

    fn tiny_artifact(fmt: FormatVersion) -> EncodedArtifact {
        let payload = to_cbor(&"release").unwrap();
        let desc = section_descriptor("note", "application/cbor", &payload);
        EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: fmt,
                minimum_reader_version: FormatVersion { major: 0, minor: 1 },
                artifact_kind: ArtifactKind::Other("note".into()),
                library_version: SemanticVersion::from_crate_version(VERSION)
                    .expect("CARGO_PKG_VERSION"),
                artifact_id: "migrate-test".into(),
                sections: vec![desc],
                provenance: ProvenanceWire { note: "migrate".into() },
            },
            sections: vec![SectionBytes::new("note", payload)],
        }
    }

    #[test]
    fn identity_migrate_0_5() {
        let art = tiny_artifact(STABLE_FORMAT);
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let migrated = read_and_migrate(buf.as_slice()).unwrap();
        assert_eq!(migrated.manifest.format_version, STABLE_FORMAT);
        assert_eq!(migrated.sections[0].data, art.sections[0].data);
    }

    #[test]
    fn migrate_0_4_to_0_5_preserves_sections() {
        let art = tiny_artifact(FormatVersion { major: 0, minor: 4 });
        let original = art.sections[0].data.clone();
        let migrated = migrate_artifact(art).unwrap();
        assert_eq!(migrated.manifest.format_version, STABLE_FORMAT);
        assert_eq!(migrated.manifest.minimum_reader_version, STABLE_FORMAT);
        assert_eq!(migrated.sections[0].data, original);
    }

    #[test]
    fn migrate_0_3_to_0_5_preserves_sections() {
        let art = tiny_artifact(FormatVersion { major: 0, minor: 3 });
        let original = art.sections[0].data.clone();
        let migrated = migrate_artifact(art).unwrap();
        assert_eq!(migrated.manifest.format_version, STABLE_FORMAT);
        assert_eq!(migrated.manifest.minimum_reader_version, STABLE_FORMAT);
        assert_eq!(migrated.sections[0].data, original);
    }

    #[test]
    fn migrate_0_2_to_0_5_preserves_sections() {
        let art = tiny_artifact(FormatVersion { major: 0, minor: 2 });
        let original = art.sections[0].data.clone();
        let migrated = migrate_artifact(art).unwrap();
        assert_eq!(migrated.manifest.format_version, STABLE_FORMAT);
        assert_eq!(migrated.manifest.minimum_reader_version, STABLE_FORMAT);
        assert_eq!(migrated.sections[0].data, original);
    }

    #[test]
    fn migration_from_every_source_format_preserves_sections() {
        for minor in [2u16, 3, 4, 5] {
            let art = tiny_artifact(FormatVersion { major: 0, minor });
            let original = art.sections[0].data.clone();
            let mut buf = Vec::new();
            if minor == STABLE_FORMAT.minor {
                art.write_to(&mut buf).unwrap();
            }
            let migrated = migrate_artifact(art).unwrap();
            assert_eq!(migrated.manifest.format_version, STABLE_FORMAT, "0.{minor}");
            assert_eq!(migrated.sections[0].data, original, "0.{minor}");
            if minor < STABLE_FORMAT.minor {
                assert_eq!(migrated.manifest.minimum_reader_version, STABLE_FORMAT, "0.{minor}");
            } else {
                // The stable format reads back through the container unchanged.
                let read = read_and_migrate(buf.as_slice()).unwrap();
                assert_eq!(read.manifest.format_version, STABLE_FORMAT);
                assert_eq!(read.sections[0].data, original);
            }
        }
    }

    #[test]
    fn migrate_0_2_preserves_transport_not_certified_section() {
        let wire =
            crate::TransportIdentificationWire::NotCertified(crate::NotCertifiedCertificateWire {
                reason: "transport.sid.multinode_c_component_not_implemented".into(),
                witness: vec![2],
                message: "no non-transportability claim is made".into(),
            });
        let payload = to_cbor(&wire).unwrap();
        let mut artifact = tiny_artifact(FormatVersion { major: 0, minor: 2 });
        artifact.manifest.sections =
            vec![section_descriptor("transport_identification", "application/cbor", &payload)];
        artifact.sections = vec![SectionBytes::new("transport_identification", payload.clone())];
        let migrated = migrate_artifact(artifact).unwrap();
        assert_eq!(migrated.sections[0].data.as_ref(), payload.as_slice());
        let decoded: crate::TransportIdentificationWire =
            from_cbor(&migrated.sections[0].data).unwrap();
        assert!(matches!(decoded, crate::TransportIdentificationWire::NotCertified(_)));
    }

    #[test]
    fn migrate_0_1_schema_to_0_3() {
        let v01 = SchemaWireV01 { variable_names: vec!["x".into(), "y".into()] };
        let payload = to_cbor(&v01).unwrap();
        let desc = section_descriptor("schema", "application/cbor", &payload);
        let art = EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: FormatVersion { major: 0, minor: 1 },
                minimum_reader_version: FormatVersion { major: 0, minor: 1 },
                artifact_kind: ArtifactKind::SchemaGraph,
                library_version: SemanticVersion::from_crate_version(VERSION).unwrap(),
                artifact_id: "schema-migrate".into(),
                sections: vec![desc],
                provenance: ProvenanceWire { note: "t".into() },
            },
            sections: vec![SectionBytes::new("schema", payload)],
        };
        let migrated = migrate_artifact(art).unwrap();
        assert_eq!(migrated.manifest.format_version, STABLE_FORMAT);
        let schema: SchemaWire = from_cbor(&migrated.sections[0].data).unwrap();
        assert_eq!(schema.variable_names(), vec!["x".to_string(), "y".to_string()]);
        // Nothing was stored, so nothing is claimed: every type is unspecified, not continuous.
        assert!(
            schema
                .variables
                .iter()
                .all(|v| matches!(v.value_type, crate::wire::ValueTypeWire::Unspecified))
        );
        assert!(schema.has_unspecified_value_types());
        assert_eq!(migrated.manifest.provenance.note, "t");
    }

    #[test]
    fn migrated_schema_that_already_carries_types_keeps_them() {
        let types = SchemaWire { variables: vec![] };
        let payload = to_cbor(&types).unwrap();
        let desc = section_descriptor("schema", "application/cbor", &payload);
        let art = EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: FormatVersion { major: 0, minor: 1 },
                minimum_reader_version: FormatVersion { major: 0, minor: 1 },
                artifact_kind: ArtifactKind::SchemaGraph,
                library_version: SemanticVersion::from_crate_version(VERSION).unwrap(),
                artifact_id: "typed-schema".into(),
                sections: vec![desc],
                provenance: ProvenanceWire { note: "t".into() },
            },
            sections: vec![SectionBytes::new("schema", payload)],
        };
        let migrated = migrate_artifact(art).unwrap();
        let schema: SchemaWire = from_cbor(&migrated.sections[0].data).unwrap();
        assert!(!schema.has_unspecified_value_types());
        assert_eq!(migrated.manifest.provenance.note, "t");
    }

    #[test]
    fn migrate_preserves_empty_schema_v2() {
        // Empty `variables` is valid v2 and must not be mistaken for skinny v01.
        let payload = to_cbor(&SchemaWire { variables: vec![] }).unwrap();
        let desc = section_descriptor("schema", "application/cbor", &payload);
        let art = EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: FormatVersion { major: 0, minor: 1 },
                minimum_reader_version: FormatVersion { major: 0, minor: 1 },
                artifact_kind: ArtifactKind::SchemaGraph,
                library_version: SemanticVersion::from_crate_version(VERSION).unwrap(),
                artifact_id: "empty-schema".into(),
                sections: vec![desc],
                provenance: ProvenanceWire { note: "t".into() },
            },
            sections: vec![SectionBytes::new("schema", payload.clone())],
        };
        let migrated = migrate_artifact(art).unwrap();
        let schema: SchemaWire = from_cbor(&migrated.sections[0].data).unwrap();
        assert!(schema.variables.is_empty());
    }

    #[test]
    fn rejects_unknown_format() {
        let art = tiny_artifact(FormatVersion { major: 9, minor: 9 });
        let err = migrate_artifact(art).unwrap_err();
        assert!(matches!(err, IoError::UnsupportedFormat { major: 9, minor: 9 }));
    }

    #[test]
    fn compiled_study_0_6_is_not_relabeled_and_another_0_6_kind_is_refused() {
        let mut study = tiny_artifact(crate::compiled_study::FORMAT);
        study.manifest.artifact_kind = ArtifactKind::Other(crate::compiled_study::KIND.into());
        study.manifest.minimum_reader_version = crate::compiled_study::FORMAT;
        let migrated = migrate_artifact(study).unwrap();
        assert_eq!(migrated.manifest.format_version, crate::compiled_study::FORMAT);
        let other = tiny_artifact(FormatVersion { major: 0, minor: 6 });
        assert!(matches!(
            migrate_artifact(other),
            Err(IoError::UnsupportedFormat { major: 0, minor: 6 })
        ));
    }
}
