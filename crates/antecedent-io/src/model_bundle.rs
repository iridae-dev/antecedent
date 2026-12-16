//! Model bundle artifact encode/decode.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalSchema, VERSION};
use antecedent_graph::Dag;
use antecedent_model::CompiledMechanismStore;
use serde::{Deserialize, Serialize};

use crate::analysis_wire::{
    DiagnosticWire, EffectEstimateWire, IdentificationResultWire, RefutationReportWire,
};
use crate::container::{
    ArtifactManifest, CompressPolicy, EncodedArtifact, SectionBytes, pack_section,
};
use crate::contrast_wire::ContrastBundleWire;
use crate::convert::{
    dag_from_wire, dag_to_wire, from_cbor, schema_from_wire, schema_to_wire, to_cbor,
};
use crate::discovery_wire::{DiscoveryHeaderWire, EdgeEvidenceWire, TemporalGraphWire};
use crate::error::IoError;
use crate::mechanism_wire::{
    MechanismStoreWire, ModelKindWire, mechanisms_from_wire, mechanisms_to_wire,
};
use crate::migrate::STABLE_FORMAT;
use crate::plan_wire::{
    ExecutionPerformanceWire, LogicalAnalysisPlanWire, PhysicalExecutionPlanWire,
};
use crate::posterior::CausalPosteriorWire;
use crate::provenance_wire::ProvenanceGraphWire;
use crate::query_wire::CausalQueryWire;
use crate::trace::AnalysisTraceWire;
use crate::wire::{ArtifactKind, DagWire, ProvenanceWire, SchemaWire, SemanticVersion};

/// Bundle header section.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelBundleHeaderWire {
    /// Model kind.
    pub model_kind: ModelKindWire,
    /// Optional human label.
    pub label: Option<String>,
}

/// Decoded model bundle (required sections always present).
#[derive(Clone, Debug)]
pub struct ModelBundle {
    /// Header.
    pub header: ModelBundleHeaderWire,
    /// Schema.
    pub schema: CausalSchema,
    /// Static DAG.
    pub dag: Dag,
    /// Mechanisms.
    pub mechanisms: CompiledMechanismStore,
    /// Optional contrasts.
    pub contrast: Option<ContrastBundleWire>,
    /// Optional query.
    pub query: Option<CausalQueryWire>,
    /// Optional analysis trace.
    pub analysis_trace: Option<AnalysisTraceWire>,
    /// Optional identification.
    pub identification: Option<IdentificationResultWire>,
    /// Optional estimate.
    pub estimate: Option<EffectEstimateWire>,
    /// Optional refutations.
    pub refutations: Option<Vec<RefutationReportWire>>,
    /// Optional logical plan.
    pub logical_plan: Option<LogicalAnalysisPlanWire>,
    /// Optional physical plan.
    pub physical_plan: Option<PhysicalExecutionPlanWire>,
    /// Optional performance.
    pub performance: Option<ExecutionPerformanceWire>,
    /// Optional diagnostics.
    pub diagnostics: Option<Vec<DiagnosticWire>>,
    /// Optional provenance graph.
    pub provenance: Option<ProvenanceGraphWire>,
    /// Optional posterior meta (draws live in sibling section when present).
    pub posterior_meta: Option<CausalPosteriorWire>,
    /// Optional posterior draws (f64 LE col-major).
    pub posterior_draws: Option<Vec<f64>>,
    /// Optional discovery header.
    pub discovery_header: Option<DiscoveryHeaderWire>,
    /// Optional discovery graph.
    pub discovery_graph: Option<TemporalGraphWire>,
    /// Optional discovery evidence.
    pub discovery_evidence: Option<Vec<EdgeEvidenceWire>>,
}

/// Builder inputs for encoding a model bundle.
#[derive(Clone, Debug)]
pub struct ModelBundleEncode<'a> {
    /// Header.
    pub header: ModelBundleHeaderWire,
    /// Schema.
    pub schema: &'a CausalSchema,
    /// DAG.
    pub dag: &'a Dag,
    /// Mechanisms.
    pub mechanisms: &'a CompiledMechanismStore,
    /// Artifact id.
    pub artifact_id: &'a str,
    /// Optional contrast.
    pub contrast: Option<&'a ContrastBundleWire>,
    /// Optional query.
    pub query: Option<&'a CausalQueryWire>,
    /// Optional analysis trace.
    pub analysis_trace: Option<&'a AnalysisTraceWire>,
    /// Optional identification.
    pub identification: Option<&'a IdentificationResultWire>,
    /// Optional estimate.
    pub estimate: Option<&'a EffectEstimateWire>,
    /// Optional refutations.
    pub refutations: Option<&'a [RefutationReportWire]>,
    /// Optional logical plan.
    pub logical_plan: Option<&'a LogicalAnalysisPlanWire>,
    /// Optional physical plan.
    pub physical_plan: Option<&'a PhysicalExecutionPlanWire>,
    /// Optional performance.
    pub performance: Option<&'a ExecutionPerformanceWire>,
    /// Optional diagnostics.
    pub diagnostics: Option<&'a [DiagnosticWire]>,
    /// Optional provenance.
    pub provenance: Option<&'a ProvenanceGraphWire>,
    /// Optional posterior meta + draws.
    pub posterior: Option<(&'a CausalPosteriorWire, &'a [f64])>,
    /// Optional discovery triple.
    pub discovery: Option<(&'a DiscoveryHeaderWire, &'a TemporalGraphWire, &'a [EdgeEvidenceWire])>,
}

fn push_bundle_cbor_section(
    id: &str,
    logical_schema: &str,
    bytes: Vec<u8>,
    descs: &mut Vec<crate::wire::SectionDescriptor>,
    sections: &mut Vec<SectionBytes>,
) {
    let (mut desc, sec) = pack_section(id, "application/cbor", bytes, CompressPolicy::Auto);
    desc.logical_schema = logical_schema.into();
    descs.push(desc);
    sections.push(sec);
}

fn push_model_bundle_optional_sections(
    input: &ModelBundleEncode<'_>,
    descs: &mut Vec<crate::wire::SectionDescriptor>,
    sections: &mut Vec<SectionBytes>,
) -> Result<(), IoError> {
    if let Some(c) = input.contrast {
        push_bundle_cbor_section("contrast", "contrast.v1", to_cbor(c)?, descs, sections);
    }
    if let Some(q) = input.query {
        push_bundle_cbor_section("query", "query.v1", to_cbor(q)?, descs, sections);
    }
    if let Some(t) = input.analysis_trace {
        push_bundle_cbor_section(
            "analysis.trace",
            "analysis.trace.v1",
            to_cbor(t)?,
            descs,
            sections,
        );
    }
    if let Some(i) = input.identification {
        push_bundle_cbor_section(
            "identification",
            "identification.v1",
            to_cbor(i)?,
            descs,
            sections,
        );
    }
    if let Some(e) = input.estimate {
        push_bundle_cbor_section("estimate", "estimate.v1", to_cbor(e)?, descs, sections);
    }
    if let Some(r) = input.refutations {
        for report in r {
            if let Some(scope) = &report.scope {
                antecedent_io_core::analysis_wire::validate_refutation_scope(scope)?;
            }
        }
        push_bundle_cbor_section(
            "refutations",
            "refutations.v1",
            to_cbor(&r.to_vec())?,
            descs,
            sections,
        );
    }
    if let Some(p) = input.logical_plan {
        push_bundle_cbor_section("logical_plan", "logical_plan.v1", to_cbor(p)?, descs, sections);
    }
    if let Some(p) = input.physical_plan {
        push_bundle_cbor_section("physical_plan", "physical_plan.v1", to_cbor(p)?, descs, sections);
    }
    if let Some(p) = input.performance {
        push_bundle_cbor_section("performance", "performance.v1", to_cbor(p)?, descs, sections);
    }
    if let Some(d) = input.diagnostics {
        push_bundle_cbor_section(
            "diagnostics",
            "diagnostics.v1",
            to_cbor(&d.to_vec())?,
            descs,
            sections,
        );
    }
    if let Some(p) = input.provenance {
        push_bundle_cbor_section("provenance", "provenance.v1", to_cbor(p)?, descs, sections);
    }
    if let Some((meta, draws)) = input.posterior {
        push_posterior_bundle_sections(meta, draws, descs, sections)?;
    }
    if let Some((h, g, e)) = input.discovery {
        push_discovery_bundle_sections(h, g, e, descs, sections)?;
    }
    Ok(())
}

fn push_posterior_bundle_sections(
    meta: &CausalPosteriorWire,
    draws: &[f64],
    descs: &mut Vec<crate::wire::SectionDescriptor>,
    sections: &mut Vec<SectionBytes>,
) -> Result<(), IoError> {
    crate::posterior::validate_posterior_meta(meta, Some(draws))?;
    // A legacy bundle decoder requires the old metadata/draw pair. A v2
    // metadata section makes it refuse rather than discard failed mass.
    let extended = meta.unevaluable_mass.is_some_and(|mass| mass != 0.0);
    push_bundle_cbor_section(
        if extended { "posterior.meta.v2" } else { "posterior.meta" },
        if extended { "posterior.meta.v2" } else { "posterior.meta.v1" },
        to_cbor(meta)?,
        descs,
        sections,
    );
    let draw_bytes = crate::width::f64s_to_le_bytes(draws);
    let (desc, sec) = pack_section(
        "posterior.draws",
        "application/octet-stream",
        draw_bytes,
        CompressPolicy::Auto,
    );
    descs.push(desc);
    sections.push(sec);
    Ok(())
}

fn push_discovery_bundle_sections(
    header: &DiscoveryHeaderWire,
    graph: &TemporalGraphWire,
    evidence: &[EdgeEvidenceWire],
    descs: &mut Vec<crate::wire::SectionDescriptor>,
    sections: &mut Vec<SectionBytes>,
) -> Result<(), IoError> {
    push_bundle_cbor_section(
        "discovery.header",
        "discovery.header.v1",
        to_cbor(header)?,
        descs,
        sections,
    );
    push_bundle_cbor_section(
        "discovery.graph",
        "discovery.graph.v1",
        to_cbor(graph)?,
        descs,
        sections,
    );
    push_bundle_cbor_section(
        "discovery.evidence",
        "discovery.evidence.v1",
        to_cbor(&evidence.to_vec())?,
        descs,
        sections,
    );
    Ok(())
}

/// Encode a model bundle artifact.
///
/// # Errors
///
/// CBOR / DAG conversion failures.
pub fn encode_model_bundle(input: &ModelBundleEncode<'_>) -> Result<EncodedArtifact, IoError> {
    let mut descs = Vec::new();
    let mut sections = Vec::new();

    push_bundle_cbor_section(
        "bundle.header",
        "model_bundle.header.v1",
        to_cbor(&input.header)?,
        &mut descs,
        &mut sections,
    );
    push_bundle_cbor_section(
        "schema",
        "schema.v2",
        to_cbor(&schema_to_wire(input.schema))?,
        &mut descs,
        &mut sections,
    );
    push_bundle_cbor_section(
        "dag",
        "dag.v1",
        to_cbor(&dag_to_wire(input.dag)?)?,
        &mut descs,
        &mut sections,
    );
    push_bundle_cbor_section(
        "mechanisms",
        "mechanisms.v1",
        to_cbor(&mechanisms_to_wire(input.mechanisms)?)?,
        &mut descs,
        &mut sections,
    );
    push_model_bundle_optional_sections(input, &mut descs, &mut sections)?;

    Ok(EncodedArtifact {
        manifest: ArtifactManifest {
            format_version: STABLE_FORMAT,
            minimum_reader_version: STABLE_FORMAT,
            artifact_kind: ArtifactKind::ModelBundle,
            library_version: SemanticVersion::from_crate_version(VERSION)?,
            artifact_id: input.artifact_id.into(),
            sections: descs,
            provenance: ProvenanceWire { note: "model_bundle".into() },
        },
        sections,
    })
}

/// Decode a model bundle artifact.
///
/// # Errors
///
/// Missing required sections or CBOR/DAG failures.
pub fn decode_model_bundle(artifact: &EncodedArtifact) -> Result<ModelBundle, IoError> {
    if artifact.manifest.artifact_kind != ArtifactKind::ModelBundle {
        return Err(IoError::Convert(format!(
            "expected ModelBundle, got {:?}",
            artifact.manifest.artifact_kind
        )));
    }
    let find = |id: &str| -> Result<&SectionBytes, IoError> {
        artifact
            .sections
            .iter()
            .find(|s| s.id == id)
            .ok_or_else(|| IoError::Convert(format!("missing section `{id}`")))
    };
    let opt = |id: &str| artifact.sections.iter().find(|s| s.id == id);

    let header: ModelBundleHeaderWire = from_cbor(&find("bundle.header")?.data)?;
    let schema_wire: SchemaWire = from_cbor(&find("schema")?.data)?;
    let schema = schema_from_wire(&schema_wire)?;
    let dag_wire: DagWire = from_cbor(&find("dag")?.data)?;
    let dag = dag_from_wire(&dag_wire)?;
    let mech_wire: MechanismStoreWire = from_cbor(&find("mechanisms")?.data)?;
    let mechanisms = mechanisms_from_wire(&mech_wire)?;

    let contrast = opt("contrast").map(|s| from_cbor(&s.data)).transpose()?;
    let query = opt("query").map(|s| from_cbor(&s.data)).transpose()?;
    let analysis_trace = opt("analysis.trace").map(|s| from_cbor(&s.data)).transpose()?;
    let identification = opt("identification").map(|s| from_cbor(&s.data)).transpose()?;
    let estimate = opt("estimate").map(|s| from_cbor(&s.data)).transpose()?;
    let refutations: Option<Vec<RefutationReportWire>> =
        opt("refutations").map(|s| from_cbor(&s.data)).transpose()?;
    if let Some(reports) = &refutations {
        for report in reports {
            if let Some(scope) = &report.scope {
                antecedent_io_core::analysis_wire::validate_refutation_scope(scope)?;
            }
        }
    }
    let logical_plan = opt("logical_plan").map(|s| from_cbor(&s.data)).transpose()?;
    let physical_plan = opt("physical_plan").map(|s| from_cbor(&s.data)).transpose()?;
    let performance = opt("performance").map(|s| from_cbor(&s.data)).transpose()?;
    let diagnostics = opt("diagnostics").map(|s| from_cbor(&s.data)).transpose()?;
    let provenance = opt("provenance").map(|s| from_cbor(&s.data)).transpose()?;

    let extended = opt("posterior.meta.v2");
    let original = opt("posterior.meta");
    if extended.is_some() && original.is_some() {
        return Err(IoError::Convert("ambiguous posterior metadata".into()));
    }
    let (posterior_meta, posterior_draws) = match (extended.or(original), opt("posterior.draws")) {
        (Some(meta_sec), Some(draw_sec)) => {
            let meta: CausalPosteriorWire = from_cbor(&meta_sec.data)?;
            let draws = decode_f64_le(draw_sec)?;
            crate::posterior::validate_posterior_meta(&meta, Some(&draws))?;
            if extended.is_some() != meta.unevaluable_mass.is_some_and(|mass| mass != 0.0) {
                return Err(IoError::Convert("posterior metadata contradicts its section".into()));
            }
            (Some(meta), Some(draws))
        }
        (None, None) => (None, None),
        _ => {
            return Err(IoError::Convert(
                "posterior metadata and draws must appear together".into(),
            ));
        }
    };

    let discovery_header = opt("discovery.header").map(|s| from_cbor(&s.data)).transpose()?;
    let discovery_graph = opt("discovery.graph").map(|s| from_cbor(&s.data)).transpose()?;
    let discovery_evidence = opt("discovery.evidence").map(|s| from_cbor(&s.data)).transpose()?;

    Ok(ModelBundle {
        header,
        schema,
        dag,
        mechanisms,
        contrast,
        query,
        analysis_trace,
        identification,
        estimate,
        refutations,
        logical_plan,
        physical_plan,
        performance,
        diagnostics,
        provenance,
        posterior_meta,
        posterior_draws,
        discovery_header,
        discovery_graph,
        discovery_evidence,
    })
}

fn decode_f64_le(sec: &SectionBytes) -> Result<Vec<f64>, IoError> {
    if !sec.data.len().is_multiple_of(8) {
        return Err(IoError::Convert("draws not multiple of 8".into()));
    }
    Ok(crate::width::f64s_from_le_bytes(&sec.data))
}

#[cfg(test)]
mod tests {
    use antecedent_core::{
        CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType, VariableId,
    };
    use antecedent_graph::DenseNodeId;
    use antecedent_model::{CompiledMechanismStore, MechanismSlot};

    use super::*;

    fn two_variable_bundle_fixtures() -> (CausalSchema, Dag, CompiledMechanismStore) {
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "t",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let mut dag = Dag::with_variables(2);
        dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let mechanisms = CompiledMechanismStore {
            slots: vec![
                MechanismSlot::Constant { value: 0.0 },
                MechanismSlot::Constant { value: 1.0 },
            ]
            .into(),
        };
        (schema, dag, mechanisms)
    }

    fn encode_query_bundle(
        artifact_id: &str,
        label: &str,
        query: &CausalQueryWire,
        schema: &CausalSchema,
        dag: &Dag,
        mechanisms: &CompiledMechanismStore,
    ) -> EncodedArtifact {
        encode_model_bundle(&ModelBundleEncode {
            header: ModelBundleHeaderWire {
                model_kind: ModelKindWire::Scm,
                label: Some(label.into()),
            },
            schema,
            dag,
            mechanisms,
            artifact_id,
            contrast: None,
            query: Some(query),
            analysis_trace: None,
            identification: None,
            estimate: None,
            refutations: None,
            logical_plan: None,
            physical_plan: None,
            performance: None,
            diagnostics: None,
            provenance: None,
            posterior: None,
            discovery: None,
        })
        .unwrap()
    }

    #[test]
    fn model_bundle_round_trip() {
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "x",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let mut dag = Dag::with_variables(2);
        dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let mechanisms = CompiledMechanismStore {
            slots: vec![
                MechanismSlot::Constant { value: 0.0 },
                MechanismSlot::LinearGaussian {
                    intercept: 0.1,
                    coeffs: std::sync::Arc::from([0.5f64]),
                    sigma: 1.0,
                },
            ]
            .into(),
        };
        let query = CausalQueryWire::AverageEffect {
            treatment: 0,
            outcome: 1,
            effect_modifiers: vec![],
            control: crate::query_wire::InterventionWire::Set {
                variable: 0,
                value: crate::query_wire::ValueWire::Float64(0.0),
            },
            active: crate::query_wire::InterventionWire::Set {
                variable: 0,
                value: crate::query_wire::ValueWire::Float64(1.0),
            },
            target_population: crate::query_wire::TargetPopulationWire::AllObserved,
            outcome_functional: crate::query_wire::OutcomeFunctionalWire::Mean,
        };
        let art = encode_model_bundle(&ModelBundleEncode {
            header: ModelBundleHeaderWire {
                model_kind: ModelKindWire::Scm,
                label: Some("test".into()),
            },
            schema: &schema,
            dag: &dag,
            mechanisms: &mechanisms,
            artifact_id: "bundle-test",
            contrast: None,
            query: Some(&query),
            analysis_trace: None,
            identification: None,
            estimate: None,
            refutations: None,
            logical_plan: None,
            physical_plan: None,
            performance: None,
            diagnostics: None,
            provenance: None,
            posterior: None,
            discovery: None,
        })
        .unwrap();
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let decoded = EncodedArtifact::read_from(buf.as_slice()).unwrap();
        let bundle = decode_model_bundle(&decoded).unwrap();
        assert_eq!(bundle.schema.len(), 2);
        assert_eq!(bundle.dag.node_count(), 2);
        assert!(matches!(bundle.mechanisms.slots[1], MechanismSlot::LinearGaussian { .. }));
        assert!(bundle.query.is_some());
        let _ = VariableId::from_raw(0);
    }

    #[test]
    fn posterior_sections_must_be_present_together() {
        let (schema, dag, mechanisms) = two_variable_bundle_fixtures();
        let meta = CausalPosteriorWire {
            quantities: vec![crate::posterior::PosteriorQuantityWire::Effect {
                name: "ate".into(),
            }],
            n_draws: 2,
            mean: vec![1.0],
            sd: vec![0.0],
            q025: vec![1.0],
            q975: vec![1.0],
            identification: "NonparametricallyIdentified".into(),
            unidentified_mass: 0.0,
            subsampled_out_mass: 0.0,
            unevaluable_mass: Some(0.0),
            backend_id: "test".into(),
            converged: true,
            hessian_condition: 1.0,
            draws_encoding: "f64_le_colmajor".into(),
            treatment_contrast: None,
            preparation: None,
        };
        let draws = [1.0, 1.0];
        let encode = |meta: &CausalPosteriorWire| {
            encode_model_bundle(&ModelBundleEncode {
                header: ModelBundleHeaderWire { model_kind: ModelKindWire::Scm, label: None },
                schema: &schema,
                dag: &dag,
                mechanisms: &mechanisms,
                artifact_id: "posterior-pair",
                contrast: None,
                query: None,
                analysis_trace: None,
                identification: None,
                estimate: None,
                refutations: None,
                logical_plan: None,
                physical_plan: None,
                performance: None,
                diagnostics: None,
                provenance: None,
                posterior: Some((meta, &draws)),
                discovery: None,
            })
        };
        let mut partial = meta.clone();
        partial.unevaluable_mass = Some(0.25);
        let mut extended = encode(&partial).unwrap();
        assert_eq!(decode_model_bundle(&extended).unwrap().posterior_meta, Some(partial.clone()));
        extended
            .sections
            .iter_mut()
            .find(|section| section.id == "posterior.meta.v2")
            .unwrap()
            .id = "posterior.meta".into();
        assert!(decode_model_bundle(&extended).is_err());
        partial.unidentified_mass = 0.9;
        assert!(encode(&partial).is_err());
        let art = encode(&meta).unwrap();
        let decoded = decode_model_bundle(&art).unwrap();
        assert_eq!(decoded.posterior_meta, Some(meta));
        assert_eq!(decoded.posterior_draws, Some(draws.to_vec()));
        for missing in ["posterior.meta", "posterior.draws"] {
            let mut incomplete = art.clone();
            incomplete.sections.retain(|section| section.id != missing);
            assert!(decode_model_bundle(&incomplete).is_err());
        }
    }

    #[test]
    fn model_bundle_embeds_distribution_and_path_specific_queries() {
        use crate::query_wire::{CausalQueryWire, causal_query_from_wire, causal_query_to_wire};
        use antecedent_core::{
            CausalQuery, Intervention, InterventionalDistributionQuery, PathSpecificEffectQuery,
            Value, VariableId as Vid,
        };

        let dist = CausalQuery::Distribution(
            InterventionalDistributionQuery::new(
                Vid::from_raw(1),
                [Intervention::set(Vid::from_raw(0), Value::f64(1.0))],
            )
            .with_conditioning([Vid::from_raw(2)]),
        );
        let dist_wire = causal_query_to_wire(&dist).unwrap();
        assert!(matches!(
            &dist_wire,
            CausalQueryWire::Distribution(w) if w.conditioning == vec![2]
        ));
        let back = causal_query_from_wire(&dist_wire).unwrap();
        assert!(matches!(back, CausalQuery::Distribution(q) if q.conditioning.len() == 1));

        let path = CausalQuery::PathSpecific(
            PathSpecificEffectQuery::binary(Vid::from_raw(0), Vid::from_raw(2))
                .with_path_nodes([Vid::from_raw(1)]),
        );
        let path_wire = causal_query_to_wire(&path).unwrap();
        let path_back = causal_query_from_wire(&path_wire).unwrap();
        assert!(matches!(
            path_back,
            CausalQuery::PathSpecific(q) if q.path_nodes.as_ref() == [Vid::from_raw(1)]
        ));

        // Full bundle round-trip with Distribution query section.
        let (schema, dag, mechanisms) = two_variable_bundle_fixtures();
        let art = encode_query_bundle(
            "bundle-dist",
            "dist-bundle",
            &dist_wire,
            &schema,
            &dag,
            &mechanisms,
        );
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let decoded = EncodedArtifact::read_from(buf.as_slice()).unwrap();
        let bundle = decode_model_bundle(&decoded).unwrap();
        let q = bundle.query.expect("query section");
        assert!(matches!(q, CausalQueryWire::Distribution(_)));

        // PathSpecific query section in a second bundle.
        let art2 = encode_query_bundle(
            "bundle-path",
            "path-bundle",
            &path_wire,
            &schema,
            &dag,
            &mechanisms,
        );
        let mut buf2 = Vec::new();
        art2.write_to(&mut buf2).unwrap();
        let decoded2 = EncodedArtifact::read_from(buf2.as_slice()).unwrap();
        let bundle2 = decode_model_bundle(&decoded2).unwrap();
        let q2 = bundle2.query.expect("path query section");
        assert!(matches!(q2, CausalQueryWire::PathSpecific(_)));
    }
}
