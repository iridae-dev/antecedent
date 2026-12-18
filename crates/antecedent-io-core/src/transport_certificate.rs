//! Durable structural transport claims, including independently checked negatives.
use crate::error::convert_err as err;
use crate::{
    IoError,
    contract_wire::{
        AssumptionSlotWire, IdentificationSlotWire, ObligationSectionWire, ReasoningSectionWire,
        SlotSectionWire,
    },
    transport_proof::TransportProofWire,
};
use antecedent_core::{
    ExecutionContext, IdentityDomain, NodeRef, TransportOutcomeKind, VariableId,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    ClassicalTransportQuery, ClassicalTransportResult, MetaSource, SidLimits,
    sid::{SHedgeCertificate, SHedgeRecord},
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
/// Versioned structural outcome; decoding does not convey scientific authority.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CertificateOutcome {
    /// Positive expression and all local premises.
    Identified(TransportProofWire),
    /// An obstruction, requiring verification against every declared source.
    ProvenNonTransportable(SHedgeRecord),
    /// A conservative or computationally incomplete outcome, never a negative proof.
    NotCertified {
        /// Stable explanation, including exhaustion when applicable.
        reason: String,
    },
}
/// Portable query, graph, source collection and four-slot structural claim.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralTransportCertificateWire {
    /// Independent artifact schema version.
    pub version: u32,
    /// Required semantics; unknown entries prevent scientific acceptance.
    pub required_features: Vec<String>,
    /// Original graph coordinates.
    pub nodes: Vec<u32>,
    /// Dense graph edges.
    pub directed: Vec<(u32, u32)>,
    /// Dense confounding edges.
    pub bidirected: Vec<(u32, u32)>,
    /// Primary diagram selections (all meta diagrams are in sources).
    pub selections: Vec<u32>,
    /// Joint outcome coordinates.
    pub outcomes: Vec<u32>,
    /// Joint intervention coordinates.
    pub treatments: Vec<u32>,
    /// Primary source for classical compatibility.
    pub source: String,
    /// Target population.
    pub target: String,
    /// Complete meta source collection, or empty for classical sID.
    pub sources: Vec<MetaSource>,
    /// Variable name of every graph coordinate, or empty. Covered by the artifact identity.
    pub variable_names: Vec<String>,
    /// Untrusted outcome to check.
    pub outcome: CertificateOutcome,
    /// Independently reconstructed four reasoning slots.
    pub reasoning: ReasoningSectionWire,
}

/// Historical Rust name for [`StructuralTransportCertificateWire`].
///
/// CBOR and JSON field names are unchanged. The alias keeps existing imports compiling.
pub type TransportCertificateWire = StructuralTransportCertificateWire;

/// Reconstruct the four structural reasoning slots from the verified outcome kind.
#[must_use]
pub fn structural_reasoning(outcome: &CertificateOutcome) -> ReasoningSectionWire {
    let (status, identified, unidentified, incomplete) = match outcome {
        CertificateOutcome::Identified(_) => ("nonparametrically_identified", 1., 0., 0.),
        CertificateOutcome::ProvenNonTransportable(_) => ("proven_non_transportable", 0., 1., 0.),
        CertificateOutcome::NotCertified { .. } => {
            (TransportOutcomeKind::NotCertified.as_str(), 0., 0., 1.)
        }
    };
    ReasoningSectionWire {
        identification: SlotSectionWire {
            value: Some(IdentificationSlotWire {
                status: status.into(),
                identified_mass: identified,
                unidentified_mass: unidentified,
                unevaluable_mass: 0.,
                incomplete_search_mass: incomplete,
                full_mass_scope: true,
                search_capped: matches!(outcome, CertificateOutcome::NotCertified { .. }),
                weight_basis: None,
            }),
            unavailable: None,
        },
        support: SlotSectionWire { value: None, unavailable: Some("providers_not_bound".into()) },
        uncertainty: SlotSectionWire { value: None, unavailable: Some("not_estimated".into()) },
        assumptions: SlotSectionWire {
            value: Some(AssumptionSlotWire {
                obligations: vec![ObligationSectionWire {
                    id: "transport.population_selection_graph".into(),
                    scope: "identification".into(),
                    coordinate: None,
                    kind: "graph_assumption".into(),
                    status: "declared_not_empirically_verified".into(),
                }],
            }),
            unavailable: None,
        },
    }
}
impl StructuralTransportCertificateWire {
    /// Encode a native structural result under explicit immutable scientific inputs.
    /// # Errors
    /// Encoding failure or a result that does not verify against its enclosing inputs.
    pub fn from_result(
        diagram: &SelectionDiagram,
        query: &ClassicalTransportQuery,
        sources: Vec<MetaSource>,
        result: &ClassicalTransportResult,
        limits: SidLimits,
        variable_names: &[String],
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let outcome = match result {
            ClassicalTransportResult::Identified(proof) => {
                CertificateOutcome::Identified(TransportProofWire::from_checked(proof)?)
            }
            ClassicalTransportResult::ProvenNonTransportable(w) => {
                CertificateOutcome::ProvenNonTransportable(w.to_record())
            }
            ClassicalTransportResult::NotCertified => {
                CertificateOutcome::NotCertified { reason: "bounded_search_not_certified".into() }
            }
        };
        let edges = crate::admg_to_wire(diagram.causal_graph())?;
        let wire = Self {
            version: 2,
            required_features: vec!["checked_transport_certificate_v2".into()],
            nodes: diagram
                .causal_graph()
                .nodes()
                .iter()
                .map(|n| match n {
                    NodeRef::Static(v) => Ok(v.raw()),
                    _ => Err(err("static graph required")),
                })
                .collect::<Result<_, _>>()?,
            directed: edges.directed,
            bidirected: edges.bidirected,
            selections: diagram.selection_targets().iter().map(|v| v.raw()).collect(),
            outcomes: query.outcomes.iter().map(|v| v.raw()).collect(),
            treatments: query.treatments.iter().map(|v| v.raw()).collect(),
            source: query.source.to_string(),
            target: query.target.to_string(),
            sources,
            variable_names: variable_names.to_vec(),
            reasoning: structural_reasoning(&outcome),
            outcome,
        };
        wire.check(limits, ctx)?;
        Ok(wire)
    }
    /// Independently consume embedded premises. Never identify, fit, or fetch providers.
    /// # Errors
    /// Unknown semantics, malformed graph/query, or changed proof/witness/slots.
    pub fn check(
        &self,
        limits: SidLimits,
        ctx: &ExecutionContext,
    ) -> Result<(SelectionDiagram, ClassicalTransportQuery, ClassicalTransportResult), IoError>
    {
        if self.version != 2
            || self.required_features != ["checked_transport_certificate_v2"]
            || self.reasoning != structural_reasoning(&self.outcome)
            || ctx.cancellation.is_cancelled()
            || self.nodes.len() > limits.steps
        {
            return Err(err("unsupported or invalid transport certificate"));
        }
        // Reject malformed coordinates before constructing a potentially large graph.
        // A set avoids rescanning all nodes for every outcome, treatment and selection.
        let nodes: std::collections::BTreeSet<u32> = self.nodes.iter().copied().collect();
        let outcomes: std::collections::BTreeSet<u32> = self.outcomes.iter().copied().collect();
        let treatments: std::collections::BTreeSet<u32> = self.treatments.iter().copied().collect();
        let unique = |xs: &[u32]| {
            xs.iter().copied().collect::<std::collections::BTreeSet<_>>().len() == xs.len()
        };
        if self.outcomes.is_empty()
            || self.source == self.target
            || self.source.is_empty()
            || self.target.is_empty()
            || !outcomes.is_subset(&nodes)
            || !treatments.is_subset(&nodes)
            || !outcomes.is_disjoint(&treatments)
        {
            return Err(err("invalid certificate query"));
        }
        if nodes.len() != self.nodes.len()
            || outcomes.len() != self.outcomes.len()
            || treatments.len() != self.treatments.len()
            || !unique(&self.selections)
            || self.selections.iter().any(|v| !nodes.contains(v))
            || self.sources.windows(2).any(|pair| pair[0].population >= pair[1].population)
            || self.sources.first().is_some_and(|source| {
                source.population != self.source || source.selections != self.selections
            })
            || self.sources.iter().any(|source| {
                source.population.trim().is_empty()
                    || source.population == self.target
                    || !unique(&source.selections)
                    || !antecedent_core::canonical_order::is_set(&source.selections)
                    || source.selections.iter().any(|v| !nodes.contains(v))
            })
        {
            return Err(err("invalid certificate coordinates or source collection"));
        }
        if !self.variable_names.is_empty()
            && (self.variable_names.len() != self.nodes.len()
                || self.variable_names.iter().any(|name| name.trim().is_empty())
                || self.variable_names.iter().collect::<std::collections::BTreeSet<_>>().len()
                    != self.variable_names.len())
        {
            return Err(err("invalid certificate variable names"));
        }
        let mut graph = Admg::empty();
        for v in &self.nodes {
            graph.add_node(NodeRef::Static(VariableId::from_raw(*v))).map_err(err)?;
        }
        for (a, b) in &self.directed {
            graph
                .insert_directed(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b))
                .map_err(err)?;
        }
        for (a, b) in &self.bidirected {
            graph
                .insert_bidirected(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b))
                .map_err(err)?;
        }
        graph.validate().map_err(err)?;
        let diagram = SelectionDiagram::try_new(
            graph,
            self.selections.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>(),
        )
        .map_err(err)?;
        let query = ClassicalTransportQuery {
            outcomes: self.outcomes.iter().copied().map(VariableId::from_raw).collect(),
            treatments: self.treatments.iter().copied().map(VariableId::from_raw).collect(),
            source: Arc::from(self.source.as_str()),
            target: Arc::from(self.target.as_str()),
        };
        let result = match &self.outcome {
            CertificateOutcome::Identified(proof) => {
                if proof.proof.sources != self.sources {
                    return Err(err("certificate source mismatch"));
                }
                ClassicalTransportResult::Identified(Box::new(
                    proof.check(&diagram, &query, limits, ctx)?,
                ))
            }
            CertificateOutcome::ProvenNonTransportable(record) => {
                if record.sources != self.sources {
                    return Err(err("witness source mismatch"));
                }
                ClassicalTransportResult::ProvenNonTransportable(
                    SHedgeCertificate::from_record_checked(record.clone(), &diagram, &query, ctx)
                        .map_err(err)?,
                )
            }
            CertificateOutcome::NotCertified { .. } => ClassicalTransportResult::NotCertified,
        };
        Ok((diagram, query, result))
    }
    /// Check a caller's variable names against the identity-covered name mapping.
    /// # Errors
    /// Unless `names` equals the stored mapping (an artifact without one accepts only the
    /// empty list).
    pub fn check_variable_names(&self, names: &[String]) -> Result<(), IoError> {
        if self.variable_names.as_slice() == names {
            Ok(())
        } else {
            Err(err("variable names do not match the verified name mapping"))
        }
    }
    /// Sectioned, checksummed storage of this structural claim.
    /// # Errors
    /// Container or serialization failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        use crate::container::{ArtifactManifest, CompressPolicy, EncodedArtifact, pack_section};
        use crate::wire::{ArtifactKind, FormatVersion, ProvenanceWire, SemanticVersion};
        let (desc, section) = pack_section(
            "transport_certificate_v2",
            "application/cbor",
            crate::to_cbor(self)?,
            CompressPolicy::Never,
        );
        let artifact=EncodedArtifact {manifest:ArtifactManifest{format_version:FormatVersion{major:1,minor:0},minimum_reader_version:FormatVersion{major:1,minor:0},artifact_kind:ArtifactKind::Other(crate::artifact_kinds::TRANSPORT_CERTIFICATE.into()),library_version:SemanticVersion::from_crate_version(env!("CARGO_PKG_VERSION")).map_err(err)?,artifact_id:crate::digest_hex(IdentityDomain::TransportCertificate,self)?,sections:vec![desc],provenance:ProvenanceWire{note:"checked structural transport claim; no empirical support or sampling coverage".into()}},sections:vec![section]};
        let mut bytes = vec![];
        artifact.write_to(&mut bytes)?;
        crate::compiled_study::export_family_artifact(
            FAMILY_KIND,
            &[&crate::digest_hex(IdentityDomain::TransportCertificate, self)?],
            &bytes,
        )
    }
    /// Read and verify a structural artifact without data access.
    /// # Errors
    /// Changed identities, unknown features, corrupt premises, or exhausted resources.
    pub fn consume(
        bytes: &[u8],
        limits: SidLimits,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        if ctx.memory_limit_bytes().is_some_and(|n| bytes.len() as u64 > n)
            || ctx.cancellation.is_cancelled()
        {
            return Err(err("certificate budget/cancellation"));
        }
        let family = crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let artifact = read_bounded_transport_artifact(bytes, ctx)?;
        if artifact.manifest.artifact_kind
            != crate::wire::ArtifactKind::Other(crate::artifact_kinds::TRANSPORT_CERTIFICATE.into())
            || artifact.sections.len() != 1
            || artifact.sections[0].id != "transport_certificate_v2"
        {
            return Err(err("unsupported transport certificate container"));
        }
        let wire: Self = crate::from_cbor(&artifact.sections[0].data)?;
        if artifact.manifest.artifact_id
            != crate::digest_hex(IdentityDomain::TransportCertificate, &wire)?
        {
            return Err(err("certificate identity mismatch"));
        }
        wire.check(limits, ctx)?;
        Ok(wire)
    }

    /// As [`Self::consume`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        limits: SidLimits,
        ctx: &ExecutionContext,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, limits, ctx)
        })
    }
}

/// Read a transport container after checking declared decompression and decode budgets.
/// # Errors
/// Unknown container/artifact versions, cancellation, or memory-bound violation.
pub fn read_bounded_transport_artifact(
    bytes: &[u8],
    ctx: &ExecutionContext,
) -> Result<crate::container::EncodedArtifact, IoError> {
    if bytes.len() < 16 || &bytes[..8] != crate::container::MAGIC || ctx.cancellation.is_cancelled()
    {
        return Err(err("invalid transport container/cancellation"));
    }
    let ceiling = crate::artifact_admission::artifact_byte_ceiling(ctx);
    if bytes.len() > ceiling {
        return Err(err("transport artifact decode memory budget"));
    }
    let length = u32::from_le_bytes(bytes[12..16].try_into().map_err(err)?) as usize;
    let end = 16usize.checked_add(length).ok_or_else(|| err("transport manifest overflow"))?;
    if end > bytes.len() {
        return Err(err("transport manifest size"));
    }
    let manifest: crate::container::ArtifactManifest = crate::from_cbor(&bytes[16..end])?;
    manifest.refuse_development()?;
    if manifest.format_version.major != 1
        || manifest.minimum_reader_version.major > 1
        || manifest.minimum_reader_version.minor > 0
    {
        return Err(err("unsupported transport artifact version"));
    }
    let logical = manifest
        .sections
        .iter()
        .try_fold(bytes.len() as u64, |n, s| n.checked_add(s.uncompressed_size.checked_mul(4)?))
        .ok_or_else(|| err("transport artifact memory overflow"))?;
    if logical > u64::try_from(ceiling).unwrap_or(u64::MAX) {
        return Err(err("transport artifact decode memory budget"));
    }
    crate::container::EncodedArtifact::read_from_with_limits(
        bytes,
        &crate::container::ContainerLimits::for_byte_ceiling(ceiling),
    )
}

/// As [`read_bounded_transport_artifact`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`read_bounded_transport_artifact`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn read_bounded_transport_artifact_expecting(
    bytes: &[u8],
    ctx: &ExecutionContext,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<crate::container::EncodedArtifact, IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
        read_bounded_transport_artifact(bytes, ctx)
    })
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "transport_certificate";

#[cfg(test)]
mod tests {
    use super::*;
    /// A proven-negative meta certificate over two sources, with the context and limits it
    /// was checked under.
    fn negative_meta_certificate() -> (TransportCertificateWire, SidLimits, ExecutionContext) {
        let v = VariableId::from_raw;
        let mut graph = Admg::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let sources = vec![
            MetaSource { population: "a".into(), selections: vec![1] },
            MetaSource { population: "b".into(), selections: vec![1] },
        ];
        let meta = antecedent_identify::MetaTransportQuery {
            outcomes: Arc::from([v(1)]),
            treatments: Arc::from([v(0)]),
            target: Arc::from("target"),
            sources: sources.clone(),
        };
        let ctx = ExecutionContext::for_tests(0);
        let limits = SidLimits::default();
        let result =
            antecedent_identify::identify_meta_transport(&graph, &meta, limits, &ctx).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [v(1)]).unwrap();
        let query = ClassicalTransportQuery {
            outcomes: meta.outcomes,
            treatments: meta.treatments,
            source: Arc::from("a"),
            target: meta.target,
        };
        let wire = TransportCertificateWire::from_result(
            &diagram,
            &query,
            sources,
            &result,
            limits,
            &[],
            &ctx,
        )
        .unwrap();
        assert!(matches!(wire.outcome, CertificateOutcome::ProvenNonTransportable(_)));
        (wire, limits, ctx)
    }

    #[test]
    fn negative_meta_certificate_consumes_its_own_export() {
        let (wire, limits, ctx) = negative_meta_certificate();
        let consumed =
            TransportCertificateWire::consume(&wire.export().unwrap(), limits, &ctx).unwrap();
        assert!(matches!(
            consumed.check(limits, &ctx).unwrap().2,
            ClassicalTransportResult::ProvenNonTransportable(_)
        ));
    }

    #[test]
    fn malformed_certificate_coordinates_are_refused_before_graph_reconstruction() {
        let (wire, limits, ctx) = negative_meta_certificate();
        // Duplicate nodes are refused even though the graph edges are also bad.
        let mut invalid = wire;
        invalid.nodes = (0..1_024).collect();
        invalid.nodes.push(0);
        invalid.directed = vec![(0, u32::MAX)];
        assert!(
            matches!(invalid.check(limits, &ctx), Err(IoError::Convert(_))),
            "duplicate node coordinates"
        );
        // An outcome outside the node set is refused as an invalid query.
        invalid.nodes.pop();
        invalid.outcomes = vec![u32::MAX];
        assert!(
            matches!(invalid.check(limits, &ctx), Err(IoError::Convert(_))),
            "outcome outside the node set"
        );
    }

    #[test]
    fn negative_meta_certificate_rejects_altered_scope_and_witness() {
        let v = VariableId::from_raw;
        let mut graph = Admg::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let sources = vec![
            MetaSource { population: "a".into(), selections: vec![1] },
            MetaSource { population: "b".into(), selections: vec![1] },
        ];
        let meta = antecedent_identify::MetaTransportQuery {
            outcomes: Arc::from([v(1)]),
            treatments: Arc::from([v(0)]),
            target: Arc::from("target"),
            sources: sources.clone(),
        };
        let ctx = ExecutionContext::for_tests(0);
        let limits = SidLimits::default();
        let result =
            antecedent_identify::identify_meta_transport(&graph, &meta, limits, &ctx).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [v(1)]).unwrap();
        let query = ClassicalTransportQuery {
            outcomes: meta.outcomes,
            treatments: meta.treatments,
            source: Arc::from("a"),
            target: meta.target,
        };
        let wire = TransportCertificateWire::from_result(
            &diagram,
            &query,
            sources,
            &result,
            limits,
            &[],
            &ctx,
        )
        .unwrap();
        TransportCertificateWire::consume(&wire.export().unwrap(), limits, &ctx).unwrap();
        // Coordinates are rejected before graph reconstruction, even if graph edges are bad.
        let mut invalid = wire.clone();
        invalid.nodes = (0..1_024).collect();
        invalid.nodes.push(0);
        invalid.directed = vec![(0, u32::MAX)];
        assert!(
            invalid
                .check(limits, &ctx)
                .unwrap_err()
                .to_string()
                .contains("invalid certificate coordinates")
        );
        invalid.nodes.pop();
        invalid.outcomes = vec![u32::MAX];
        assert!(
            invalid
                .check(limits, &ctx)
                .unwrap_err()
                .to_string()
                .contains("invalid certificate query")
        );

        let mut altered = wire.clone();
        altered.target = "other".into();
        assert!(altered.check(limits, &ctx).is_err());
        let mut altered = wire.clone();
        if let CertificateOutcome::ProvenNonTransportable(w) = &mut altered.outcome {
            w.smaller.nodes = vec![0];
        }
        assert!(altered.check(limits, &ctx).is_err());
        let mut altered = wire.clone();
        if let CertificateOutcome::ProvenNonTransportable(w) = &mut altered.outcome {
            w.evidence_setting = "limited_experiments".into();
        }
        assert!(altered.check(limits, &ctx).is_err());
        let mut altered = wire.clone();
        altered.sources[1].selections.clear();
        assert!(altered.check(limits, &ctx).is_err());
        let mut incomplete = wire;
        incomplete.outcome =
            CertificateOutcome::NotCertified { reason: "identification_budget".into() };
        incomplete.reasoning = structural_reasoning(&incomplete.outcome);
        incomplete.variable_names = vec!["x".into(), "y".into()];
        let stored =
            TransportCertificateWire::consume(&incomplete.export().unwrap(), limits, &ctx).unwrap();
        assert!(matches!(
            stored.check(limits, &ctx).unwrap().2,
            ClassicalTransportResult::NotCertified
        ));
    }

    /// Rewrites the frozen Python fixture from the current wire format. Run it on purpose:
    /// `cargo test -p antecedent-io-core --lib -- --ignored write_not_certified_fixture`.
    #[test]
    #[ignore = "generator: rewrites python/tests/fixtures/transport/not_certified_v2.cbor"]
    fn write_not_certified_fixture() {
        let (wire, _limits, _ctx) = negative_meta_certificate();
        let mut incomplete = wire;
        incomplete.outcome =
            CertificateOutcome::NotCertified { reason: "identification_budget".into() };
        incomplete.reasoning = structural_reasoning(&incomplete.outcome);
        incomplete.variable_names = vec!["x".into(), "y".into()];
        let mut framed = b"ANTECEDENT-TRANSPORT-CERTIFICATE\x01".to_vec();
        framed.extend(crate::to_cbor(&(vec!["x", "y"], incomplete.export().unwrap())).unwrap());
        let path = std::path::Path::new(
            std::env::var("CARGO_MANIFEST_DIR")
                .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                .leak() as &'static str,
        )
        .join("../../python/tests/fixtures/transport/not_certified_v2.cbor");
        std::fs::write(path, framed).unwrap();
    }

    #[test]
    fn an_inconclusive_meta_certificate_is_consumed_and_never_a_negative_proof() {
        let (wire, limits, ctx) = negative_meta_certificate();
        let mut incomplete = wire;
        incomplete.outcome =
            CertificateOutcome::NotCertified { reason: "identification_budget".into() };
        incomplete.reasoning = structural_reasoning(&incomplete.outcome);
        incomplete.variable_names = vec!["x".into(), "y".into()];
        let stored =
            TransportCertificateWire::consume(&incomplete.export().unwrap(), limits, &ctx).unwrap();
        assert!(matches!(
            stored.check(limits, &ctx).unwrap().2,
            ClassicalTransportResult::NotCertified
        ));
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn transport_certificate_expecting_binds_the_retained_bytes() {
        let (fixture, retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;
        let ctx = antecedent_core::ExecutionContext::production_default(0);

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // StructuralTransportCertificateWire::consume_expecting
        assert_eq!(
            format!(
                "{:?}",
                StructuralTransportCertificateWire::consume_expecting(
                    bytes,
                    SidLimits::default(),
                    &ctx,
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                StructuralTransportCertificateWire::consume(bytes, SidLimits::default(), &ctx)
                    .err()
            ),
        );
        let refused = format!(
            "{:?}",
            StructuralTransportCertificateWire::consume_expecting(
                bytes,
                SidLimits::default(),
                &ctx,
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // read_bounded_transport_artifact_expecting reads the container itself, not a family
        // artifact: it binds by the digest of the bytes handed over.
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        assert_eq!(
            format!(
                "{:?}",
                read_bounded_transport_artifact_expecting(bytes, &ctx, &retained).err()
            ),
            format!("{:?}", read_bounded_transport_artifact(bytes, &ctx).err()),
        );
        let refused =
            format!("{:?}", read_bounded_transport_artifact_expecting(bytes, &ctx, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
