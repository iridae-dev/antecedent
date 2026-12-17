//! Historical frozen-panel experimental conditioning through shared numerical owners.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::bridge_artifact::FullBridgeContractWire;
use crate::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionMetadata, DistributionTrust,
};
use crate::evidence_ledger_artifact::{EvidenceLedgerArtifact, EvidenceLedgerMeta};
use crate::joint_panel_artifact::{PanelArtifactError, PanelExecutionProgram};
use crate::joint_panel_artifact_support::{
    Counter, admit, cancelled, canonical_json_digest, invalid, matches_draw_bytes, read_sections,
    write_sections,
};
use antecedent_contract::bridge::BridgeContract;
use antecedent_contract::evidence_ledger::{EvidenceLedger, Overlap, SourceId, SourceStatus};
use antecedent_core::execution::AdmissionLease;
use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_stats::result_law::LawEvidence;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Exact ledger origins/revisions used by a compiled experimental update.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PanelExperimentOrigins {
    /// Original fitted model source identity.
    pub model: String,
    /// New experimental likelihood identity.
    pub experiment: String,
    /// Original uncertain mapping source identity.
    pub mapping: String,
    /// Data-derived prior origins, when declared.
    pub priors: Vec<String>,
}
impl PanelExperimentOrigins {
    fn ordered(&self) -> Vec<String> {
        let mut ids = vec![self.model.clone(), self.experiment.clone(), self.mapping.clone()];
        ids.extend(self.priors.iter().cloned());
        ids
    }
}
/// Versioned full frozen program, declared experiment and historical ledger authority.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PanelExperimentExecutionProgram {
    version: u16,
    panel: PanelExecutionProgram,
    bridge: FullBridgeContractWire,
    ledger: EvidenceLedgerMeta,
    origins: PanelExperimentOrigins,
    projection: Vec<Vec<u64>>,
    prior_metadata: DistributionMetadata,
    observed: u64,
    variance: u64,
    sample_size: u64,
    intercepts: Vec<u64>,
    slopes: Vec<u64>,
    mapping_dependency: [u8; 32],
    policy: String,
}
/// Every field of the program that its identity covers: all but the ledger history, with the
/// frozen panel program stood for by its own identity.
#[derive(Serialize)]
struct PanelExperimentIdentityView<'a> {
    version: u16,
    panel: [u8; 32],
    bridge: &'a FullBridgeContractWire,
    origins: &'a PanelExperimentOrigins,
    projection: &'a [Vec<u64>],
    prior_metadata: &'a DistributionMetadata,
    observed: u64,
    variance: u64,
    sample_size: u64,
    intercepts: &'a [u64],
    slopes: &'a [u64],
    mapping_dependency: [u8; 32],
    policy: &'a str,
}
/// Exact native inputs, borrowed from an already checked original and experimental result.
pub struct PanelExperimentExecutionSource<'a> {
    /// Actual full compiled/frozen original panel.
    pub panel: PanelExecutionProgram,
    /// Actual fully supported estimand bridge, including uncertain mapping and dependence.
    pub bridge: &'a BridgeContract,
    /// Current ledger whose selected source identities authorized the native update.
    pub ledger: &'a EvidenceLedger,
    /// Exact selected model/prior/experiment/mapping source identities.
    pub origins: PanelExperimentOrigins,
    /// Actual compiled per-world time-functional weights.
    pub projection: Vec<Vec<f64>>,
    /// Metadata of the original complete posterior law before conditioning.
    pub prior_metadata: DistributionMetadata,
    /// Declared experimental observed sample mean.
    pub observed_mean: f64,
    /// Known variance of one independent experimental observation.
    pub observation_variance: f64,
    /// Actual experiment sample size.
    pub sample_size: u64,
    /// Paired mapping intercepts in original shared parameter-slot order.
    pub intercepts: &'a [f64],
    /// Paired mapping slopes in the same order.
    pub slopes: &'a [f64],
    /// Dependency to which the original mapping slots were bound.
    pub mapping_dependency: SemanticDigest,
}
impl PanelExperimentExecutionProgram {
    /// Preserve the actual model/bridge/experiment/ledger inputs; performs no fitting.
    /// # Errors
    /// Existing bridge/ledger conversion errors or changed source/quantity binding.
    pub fn from_source(
        source: PanelExperimentExecutionSource<'_>,
    ) -> Result<Self, PanelArtifactError> {
        let (_, ledger) = EvidenceLedgerArtifact::seal(source.ledger, &[]).map_err(invalid)?;
        let program = Self {
            version: 1,
            panel: source.panel,
            bridge: FullBridgeContractWire::from_domain(source.bridge).map_err(invalid)?,
            ledger,
            origins: source.origins,
            projection: source.projection.iter().map(|weights| bits(weights)).collect(),
            prior_metadata: source.prior_metadata,
            observed: source.observed_mean.to_bits(),
            variance: source.observation_variance.to_bits(),
            sample_size: source.sample_size,
            intercepts: bits(source.intercepts),
            slopes: bits(source.slopes),
            mapping_dependency: *source.mapping_dependency.as_bytes(),
            policy: "frozen_joint_importance".into(),
        };
        program.validate()?;
        Ok(program)
    }
    /// Full numerical/selected-authority identity; unrelated ledger history is not a dependency.
    /// # Errors
    /// Serialization errors.
    pub fn identity(&self) -> Result<[u8; 32], PanelArtifactError> {
        // The frozen panel program (dominated by its retained draws) is represented by its own
        // complete identity, which it digests once; serializing it again here would repeat
        // that work for every export and consumption of the same immutable program.
        let value = serde_json::to_value(self.identity_view()?).map_err(invalid)?;
        Ok(canonical_json_digest("antecedent.joint_panel.experimental_program.v2", &value)?.0)
    }
    fn identity_view(&self) -> Result<PanelExperimentIdentityView<'_>, PanelArtifactError> {
        Ok(PanelExperimentIdentityView {
            version: self.version,
            panel: self.panel.identity()?,
            bridge: &self.bridge,
            origins: &self.origins,
            projection: &self.projection,
            prior_metadata: &self.prior_metadata,
            observed: self.observed,
            variance: self.variance,
            sample_size: self.sample_size,
            intercepts: &self.intercepts,
            slopes: &self.slopes,
            mapping_dependency: self.mapping_dependency,
            policy: &self.policy,
        })
    }
    fn validate(&self) -> Result<(), PanelArtifactError> {
        if self.version != 1
            || self.policy != "frozen_joint_importance"
            || self.mapping_dependency != *self.panel.dependency_identity().as_bytes()
        {
            return Err(invalid("unknown experiment version/policy or source dependency mismatch"));
        }
        let bridge = self.bridge.to_domain().map_err(invalid)?;
        if bridge.estimand_bridge.is_none() {
            return Err(invalid("experiment has no complete estimand translation"));
        }
        let ledger = EvidenceLedgerArtifact::from_meta(&self.ledger, None).map_err(invalid)?;
        validate_origins(
            ledger.ledger(),
            &self.origins,
            &bridge,
            self.panel.dependency_identity(),
        )?;
        let count = self.prior_metadata.shape[0];
        if count == 0
            || self.intercepts.len() != count
            || self.slopes.len() != count
            || self.projection.len() != self.panel.world_ids().len()
            || self.prior_metadata.shape[1] != self.panel.world_ids().len()
            || self.sample_size == 0
            || !f64::from_bits(self.observed).is_finite()
            || !f64::from_bits(self.variance).is_finite()
            || f64::from_bits(self.variance) <= 0.0
        {
            return Err(invalid("invalid original experimental axes or Gaussian sampling model"));
        }
        let target = self.panel.target()?;
        if self.prior_metadata.identity.causal_contract_id != target.identity().to_hex()
            || self.prior_metadata.identity.snapshot_id != self.panel.dependency_identity().to_hex()
            || !matches!(
                self.prior_metadata.identity.semantic,
                crate::quantity_wire::DistributionMeaningWire::CausalFunctionalPosterior
            )
        {
            return Err(invalid(
                "experimental prior is not the exact original compiled posterior mean-functional law",
            ));
        }
        Ok(())
    }
    /// Independently evaluate the stored frozen panel and condition via the same probability engine.
    /// # Errors
    /// All original replay failures, failed slots, changed projection, bridge/ledger or likelihood.
    pub fn replay(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<HistoricalPanelExperiment, PanelArtifactError> {
        cancelled(ctx)?;
        self.validate()?;
        let original = self.panel.replay(ctx)?;
        let weights = self.projection.iter().map(|row| floats(row)).collect::<Vec<_>>();
        let count = original.draws().len();
        let width = weights.len();
        if count != self.prior_metadata.shape[0] {
            return Err(invalid("frozen posterior slot count differs"));
        }
        let mut quote = Counter(0);
        // The original replay already reserves its shared frozen panel. Count only the
        // additional experiment fields owned by the historical update.
        serde_json::to_writer(&mut quote, &(self.identity_view()?, &self.ledger))
            .map_err(invalid)?;
        let bytes = count
            .checked_mul(width + 8)
            .and_then(|n| n.checked_mul(24))
            .and_then(|n| n.checked_add(quote.0.checked_mul(4)?))
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| invalid("experiment replay quote overflow"))?;
        let retention = Arc::new(admit(ctx, bytes)?);
        let mut rows = Vec::with_capacity(count * width);
        for slot in original.draws() {
            cancelled(ctx)?;
            let row = slot.as_ref().ok_or_else(|| {
                invalid("failed original draw slots cannot authorize an experimental posterior")
            })?;
            rows.extend(antecedent_estimate::joint_panel::project_panel_responses(row, &weights)?);
        }
        let history = EvidenceLedgerArtifact::from_meta(&self.ledger, None).map_err(invalid)?;
        let prior_evidence = frozen_prior_evidence(history.ledger(), &self.origins)?;
        let prior = DistributionArtifact::new(self.prior_metadata.clone(), rows)?
            .with_evidence(prior_evidence);
        let coefficients = contrast_coefficients(&self.panel)?;
        let values =
            antecedent_prob::finite_belief::linear_functional_rows(prior.draws(), &coefficients)
                .map_err(invalid)?;
        let intercepts = floats(&self.intercepts);
        let slopes = floats(&self.slopes);
        let bridge = self.bridge.to_domain().map_err(invalid)?;
        bridge
            .validate_finite_affine_mapping(&intercepts, &slopes, &values)
            .map_err(|error| invalid(format!("{error:?}")))?;
        let prior_weights =
            prior.metadata().weights.clone().unwrap_or_else(|| vec![1.0 / count as f64; count]);
        let posterior = antecedent_prob::finite_belief::AffineGaussianExperiment {
            observed_mean: f64::from_bits(self.observed),
            observation_variance: f64::from_bits(self.variance),
            sample_size: self.sample_size,
            target_values: &values,
            intercepts: &intercepts,
            slopes: &slopes,
        }
        .condition(&prior_weights)
        .map_err(invalid)?;
        let mut metadata = prior.metadata().clone();
        metadata.weights = Some(posterior.clone());
        let bridge = self.bridge.to_domain().map_err(invalid)?;
        let dependency = experiment_update_identity(
            &metadata.identity.causal_contract_id,
            self.panel.dependency_identity(),
            bridge.identity(),
            f64::from_bits(self.observed),
            f64::from_bits(self.variance),
            self.sample_size,
            &intercepts,
            &slopes,
            &posterior,
            &self.origins.ordered(),
        );
        metadata.identity.causal_contract_id = antecedent_core::to_hex(&dependency);
        metadata.identity.provider_id =
            "antecedent.compiled_joint_panel.conditional_experiment".into();
        metadata.calibration = DistributionCalibration::NotMeasured;
        metadata.trust = DistributionTrust::Unverified;
        let evidence =
            frozen_conditioned_evidence(prior.evidence(), history.ledger(), &self.origins)?;
        let law =
            DistributionArtifact::new(metadata, prior.draws().to_vec())?.with_evidence(evidence);
        Ok(HistoricalPanelExperiment {
            law,
            program: self.clone(),
            dependency: SemanticDigest::from_bytes(dependency),
            retention,
        })
    }
}

/// Recomputed conditional numerical law and historical authority, without current permission.
#[derive(Clone, Debug)]
pub struct HistoricalPanelExperiment {
    law: DistributionArtifact,
    program: PanelExperimentExecutionProgram,
    dependency: SemanticDigest,
    retention: Arc<AdmissionLease>,
}
impl HistoricalPanelExperiment {
    /// Explicit numerical component; this carries no current scientific permission.
    #[must_use]
    pub fn numerical_law(&self) -> &DistributionArtifact {
        &self.law
    }
    /// Exact full stored experiment/model/bridge/selected-source program.
    #[must_use]
    pub fn program(&self) -> &PanelExperimentExecutionProgram {
        &self.program
    }
    /// Exact model, bridge, data update and selected authority dependency.
    #[must_use]
    pub const fn dependency_identity(&self) -> SemanticDigest {
        self.dependency
    }
    /// Historical ledger replay cannot substitute for caller-supplied current authority.
    #[must_use]
    pub const fn grants_current_authority(&self) -> bool {
        false
    }
    /// Conservative admitted numerical output reservation, not process RSS.
    #[must_use]
    pub fn retained_admitted_bytes(&self) -> u64 {
        self.retention.remainder().bytes()
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    version: u16,
    identity: [u8; 32],
    program: PanelExperimentExecutionProgram,
    result: Vec<u8>,
    result_identity: crate::distribution_artifact::DistributionIdentity,
}

const EXPERIMENT_METADATA_SECTION: &str = "joint_panel_experiment_v2";
const EXPERIMENT_LEGACY_SECTION: &str = "joint_panel_experiment_v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentResultMetadata<'a> {
    version: u16,
    identity: [u8; 32],
    result_metadata: std::borrow::Cow<'a, DistributionMetadata>,
}

/// Export the already checked actual updated joint law with exact original frozen inputs.
/// # Errors
/// Bridge/ledger failure, serialization, unsupported limits, resource or cancellation.
pub fn encode_panel_experiment(
    program: PanelExperimentExecutionProgram,
    law: &DistributionArtifact,
    ctx: &ExecutionContext,
) -> Result<Vec<u8>, PanelArtifactError> {
    cancelled(ctx)?;
    program.validate()?;
    let metadata = ExperimentResultMetadata {
        version: 2,
        identity: program.identity()?,
        result_metadata: std::borrow::Cow::Borrowed(law.metadata()),
    };
    let bytes = write_sections(
        &crate::ArtifactContainer {
            kind: "joint_panel_experiment",
            note: "historical_conditional_experiment",
            max_bytes: None,
            artifact_id: "joint_panel_experiment",
            library_version: env!("CARGO_PKG_VERSION"),
        },
        EXPERIMENT_METADATA_SECTION,
        &metadata,
        &program,
        law.draws().iter(),
        law.draws().len(),
        ctx,
    );
    drop(program);
    bytes
}
/// Recompute historical frozen response projection and the declared experimental update.
/// # Errors
/// Unknown versions, tampering, semantic/bridge/ledger failure, changed result or resources.
pub fn consume_panel_experiment(
    bytes: &[u8],
    ctx: &ExecutionContext,
) -> Result<HistoricalPanelExperiment, PanelArtifactError> {
    let (_lease, sections) = read_sections(
        "joint_panel_experiment",
        EXPERIMENT_LEGACY_SECTION,
        EXPERIMENT_METADATA_SECTION,
        bytes,
        ctx,
    )?;
    match sections.as_slice() {
        [payload] => {
            let record: Record = serde_json::from_slice(payload).map_err(invalid)?;
            if record.version != 1 || record.identity != record.program.identity()? {
                return Err(PanelArtifactError::Mismatch);
            }
            let expected =
                DistributionArtifact::from_bytes(&record.result, &record.result_identity)?;
            let replay = record.program.replay(ctx)?;
            if expected.metadata() != replay.law.metadata()
                || !expected.draws().iter().map(|draw| draw.to_bits()).eq(replay
                    .law
                    .draws()
                    .iter()
                    .map(|draw| draw.to_bits()))
            {
                return Err(PanelArtifactError::Mismatch);
            }
            Ok(replay)
        }
        [metadata, program, draws] => {
            let record: ExperimentResultMetadata<'_> =
                serde_json::from_slice(metadata).map_err(invalid)?;
            let program: PanelExperimentExecutionProgram = antecedent_io_core::from_cbor(program)?;
            if record.version != 2 || record.identity != program.identity()? {
                return Err(PanelArtifactError::Mismatch);
            }
            let replay = program.replay(ctx)?;
            if record.result_metadata.as_ref() != replay.law.metadata()
                || !matches_draw_bytes(draws, replay.law.draws().iter())
            {
                return Err(PanelArtifactError::Mismatch);
            }
            Ok(replay)
        }
        _ => Err(invalid("missing experiment sections")),
    }
}

/// [`consume_panel_experiment`], admitting only the artifact the consumer retained: the bytes bind
/// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`consume_panel_experiment`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn consume_panel_experiment_expecting(
    bytes: &[u8],
    ctx: &ExecutionContext,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<HistoricalPanelExperiment, PanelArtifactError> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| {
        consume_panel_experiment(bytes, ctx)
    })
}

/// Canonical dependency shared by native execution and independent experimental replay.
/// Fields include selected evidence identities; unrelated ledger operations do not invalidate it.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "one canonical scientific update identity binds every declared numerical and origin dependency"
)]
pub fn experiment_update_identity(
    target: &str,
    source: SemanticDigest,
    bridge: SemanticDigest,
    observed: f64,
    variance: f64,
    n: u64,
    intercepts: &[f64],
    slopes: &[f64],
    weights: &[f64],
    origins: &[String],
) -> [u8; 32] {
    let aligned = intercepts.len() == slopes.len() && slopes.len() == weights.len();
    // Malformed public inputs use a separate domain and frame all three arrays, so no trailing
    // value is silently ignored. The aligned triples and the origins are counted, so the end of
    // the triples is never confused with the start of the origins.
    let mut identity = CanonicalWriter::new(if aligned {
        "antecedent.joint_panel.experimental_update.v2"
    } else {
        "antecedent.joint_panel.experimental_update.invalid_axes.v2"
    });
    identity
        .word(1)
        .text(target)
        .text(&source.to_hex())
        .text(&bridge.to_hex())
        .word(observed.to_bits())
        .word(variance.to_bits())
        .word(n);
    if aligned {
        let triples: Vec<((&f64, &f64), &f64)> =
            intercepts.iter().zip(slopes).zip(weights).collect();
        identity.ordered_items(&triples, |identity, ((a, b), weight)| {
            identity.real(**a).real(**b).real(**weight);
        });
    } else {
        identity.reals(intercepts).reals(slopes).reals(weights);
    }
    identity.texts(origins);
    identity.finish()
}
fn contrast_coefficients(program: &PanelExecutionProgram) -> Result<Vec<f64>, PanelArtifactError> {
    let target = program.target()?;
    let antecedent_core::TargetForm::Contrast(contrast) = target.form() else {
        return Err(invalid("experiment requires an assembled checked contrast"));
    };
    let mut coefficients = vec![0.0; program.world_ids().len()];
    for term in contrast.terms() {
        let index = program
            .world_ids()
            .iter()
            .position(|world| *world == term.world.raw())
            .ok_or_else(|| invalid("missing experimental contrast world"))?;
        coefficients[index] = term.coefficient;
    }
    Ok(coefficients)
}
fn origin_id(value: &str) -> Result<SourceId, PanelArtifactError> {
    SourceId::from_hex(value).ok_or_else(|| invalid("malformed experimental source identity"))
}

/// Observation identities of `ids`. One source whose observations are not computable makes the
/// set undeclared.
fn declared_observations(
    ledger: &EvidenceLedger,
    ids: impl IntoIterator<Item = SourceId>,
) -> LawEvidence {
    let mut identities = Vec::new();
    for id in ids {
        let Some(rows) = ledger.source(id).and_then(|source| source.effective.known()) else {
            return LawEvidence::undeclared();
        };
        identities
            .extend(rows.iter().map(antecedent_contract::evidence_ledger::ObservationId::digest));
    }
    LawEvidence::declared(identities)
}

/// Evidence of the frozen posterior before the experimental likelihood.
///
/// The sealed program stores the prior's metadata and draws, not an evidence section. The
/// stored ledger names the model source and every data-derived prior origin. The mapping is a
/// translation, not observations this posterior was fitted on, and the experiment has not yet
/// been applied.
fn frozen_prior_evidence(
    ledger: &EvidenceLedger,
    origins: &PanelExperimentOrigins,
) -> Result<LawEvidence, PanelArtifactError> {
    let mut ids = vec![origin_id(&origins.model)?];
    for prior in &origins.priors {
        ids.push(origin_id(prior)?);
    }
    Ok(declared_observations(ledger, ids))
}

/// Evidence of the conditioned law: the prior's evidence and the experiment's observations.
fn frozen_conditioned_evidence(
    prior: &LawEvidence,
    ledger: &EvidenceLedger,
    origins: &PanelExperimentOrigins,
) -> Result<LawEvidence, PanelArtifactError> {
    Ok(prior.union(&declared_observations(ledger, [origin_id(&origins.experiment)?])))
}

fn validate_origins(
    ledger: &EvidenceLedger,
    origins: &PanelExperimentOrigins,
    bridge: &BridgeContract,
    dependency: SemanticDigest,
) -> Result<(), PanelArtifactError> {
    let parse = |value: &str| {
        SourceId::from_hex(value).ok_or_else(|| invalid("malformed experimental source identity"))
    };
    let model = parse(&origins.model)?;
    let experiment = parse(&origins.experiment)?;
    let mapping = parse(&origins.mapping)?;
    for id in origins.ordered() {
        let id = parse(&id)?;
        if !ledger.source(id).is_some_and(|source| source.status == SourceStatus::Active) {
            return Err(invalid("experimental source is not active in historical authority"));
        }
    }
    if ledger.source(model).is_none_or(|source| source.declaration.label != dependency.to_hex()) {
        return Err(invalid("model source does not bind actual fit dependency"));
    }
    for origin in [model, mapping]
        .into_iter()
        .chain(origins.priors.iter().map(|id| parse(id)).collect::<Result<Vec<_>, _>>()?)
    {
        if !matches!(ledger.overlap(origin, experiment).map_err(invalid)?, Overlap::Independent) {
            return Err(invalid("experimental evidence overlaps or has unknown origin"));
        }
    }
    if matches!(
        bridge.source_dependence,
        Some(antecedent_contract::bridge::SourceMappingDependence::Independent { .. })
    ) && !matches!(ledger.overlap(model, mapping).map_err(invalid)?, Overlap::Independent)
    {
        return Err(invalid("mapping independence contradicts source origins"));
    }
    Ok(())
}
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}
fn floats(values: &[u64]) -> Vec<f64> {
    values.iter().copied().map(f64::from_bits).collect()
}

#[cfg(test)]
mod identity_axis_tests {
    use super::*;

    #[test]
    fn update_identity_counts_triples_and_origins_and_binds_every_invalid_tail() {
        let source = SemanticDigest::from_bytes([1; 32]);
        let bridge = SemanticDigest::from_bytes([2; 32]);
        let origin = vec!["source".to_owned()];
        let identity = |a: &[f64], b: &[f64], w: &[f64]| {
            experiment_update_identity("target", source, bridge, 0.4, 0.2, 10, a, b, w, &origin)
        };
        let mut v2 = CanonicalWriter::new("antecedent.joint_panel.experimental_update.v2");
        v2.word(1)
            .text("target")
            .text(&source.to_hex())
            .text(&bridge.to_hex())
            .word(0.4_f64.to_bits())
            .word(0.2_f64.to_bits())
            .word(10)
            .word(1)
            .word(1.0_f64.to_bits())
            .word(2.0_f64.to_bits())
            .word(3.0_f64.to_bits())
            .word(1)
            .text("source");
        assert_eq!(identity(&[1.0], &[2.0], &[3.0]), v2.finish());
        for (a, b, w, a2, b2, w2) in [
            (vec![1.0, 9.0], vec![2.0], vec![3.0], vec![1.0, 10.0], vec![2.0], vec![3.0]),
            (vec![1.0], vec![2.0, 9.0], vec![3.0], vec![1.0], vec![2.0, 10.0], vec![3.0]),
            (vec![1.0], vec![2.0], vec![3.0, 9.0], vec![1.0], vec![2.0], vec![3.0, 10.0]),
        ] {
            assert_ne!(identity(&a, &b, &w), identity(&a2, &b2, &w2));
            assert_ne!(identity(&a, &b, &w), identity(&[1.0], &[2.0], &[3.0]));
        }
        // These distinct identities do not admit malformed artifacts; replay validates axes.
    }

    #[test]
    fn update_identity_does_not_read_origin_text_as_a_triple() {
        // Without counts, one triple followed by an empty origin wrote the same words as no
        // triple followed by a 24-byte origin holding the last two values and a zero word.
        let source = SemanticDigest::from_bytes([1; 32]);
        let bridge = SemanticDigest::from_bytes([2; 32]);
        let (intercept, slope, weight) = (f64::from_bits(24), 2.0_f64, 3.0_f64);
        let mut tail = Vec::new();
        tail.extend_from_slice(&slope.to_bits().to_le_bytes());
        tail.extend_from_slice(&weight.to_bits().to_le_bytes());
        tail.extend_from_slice(&0_u64.to_le_bytes());
        let hidden = String::from_utf8_lossy(&tail).into_owned();
        let with_triple = experiment_update_identity(
            "target",
            source,
            bridge,
            0.4,
            0.2,
            10,
            &[intercept],
            &[slope],
            &[weight],
            &[String::new()],
        );
        let with_origin = experiment_update_identity(
            "target",
            source,
            bridge,
            0.4,
            0.2,
            10,
            &[],
            &[],
            &[],
            &[hidden],
        );
        assert_ne!(with_triple, with_origin);
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn joint_panel_experiment_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            consume_panel_experiment(support::BYTES, &ctx),
            consume_panel_experiment_expecting(support::BYTES, &ctx, &support::matching()),
            consume_panel_experiment_expecting(support::BYTES, &ctx, &support::other()),
        );
    }
}

#[cfg(test)]
mod evidence_tests {
    use super::{
        LawEvidence, PanelExperimentOrigins, frozen_conditioned_evidence, frozen_prior_evidence,
    };
    use antecedent_contract::evidence_ledger::{
        EvidenceLedger, ObservationId, SourceDeclaration, SourceKind,
    };

    fn observe(
        ledger: &mut EvidenceLedger,
        label: &str,
        kind: SourceKind,
        key: &[u8],
    ) -> (String, antecedent_core::SemanticDigest) {
        let row = ObservationId::from_key("frozen-panel", key);
        let id = ledger
            .add_source(SourceDeclaration::new(label, kind).with_observations([row]))
            .unwrap();
        (id.to_hex(), row.digest())
    }

    #[test]
    fn frozen_experiment_evidence_names_the_stored_ledger() {
        let mut ledger = EvidenceLedger::new();
        let (model, model_row) = observe(&mut ledger, "fit", SourceKind::FittedModel, b"fit");
        let (prior, prior_row) = observe(&mut ledger, "prior", SourceKind::Prior, b"prior");
        let (experiment, experiment_row) =
            observe(&mut ledger, "trial", SourceKind::Experiment, b"trial");
        let (mapping, mapping_row) = observe(&mut ledger, "map", SourceKind::FittedModel, b"map");
        let origins = PanelExperimentOrigins { model, experiment, mapping, priors: vec![prior] };
        let prior_evidence = frozen_prior_evidence(&ledger, &origins).unwrap();
        assert_eq!(prior_evidence, LawEvidence::declared(vec![model_row, prior_row]));
        assert!(!prior_evidence.identities().contains(&mapping_row));
        let conditioned = frozen_conditioned_evidence(&prior_evidence, &ledger, &origins).unwrap();
        assert_eq!(conditioned, LawEvidence::declared(vec![model_row, prior_row, experiment_row]));
        assert!(!conditioned.identities().contains(&mapping_row));
        let mut malformed = origins.clone();
        malformed.model = "not-a-source".into();
        assert!(frozen_prior_evidence(&ledger, &malformed).is_err());

        let mut unknown = EvidenceLedger::new();
        let model = unknown
            .add_source(SourceDeclaration::new("fit", SourceKind::FittedModel))
            .unwrap()
            .to_hex();
        let (experiment, _) = observe(&mut unknown, "trial", SourceKind::Experiment, b"trial");
        let origins =
            PanelExperimentOrigins { model, experiment, mapping: origins.mapping, priors: vec![] };
        let prior_evidence = frozen_prior_evidence(&unknown, &origins).unwrap();
        assert!(!prior_evidence.is_declared());
        assert!(
            !frozen_conditioned_evidence(&prior_evidence, &unknown, &origins)
                .unwrap()
                .is_declared()
        );
    }
}
