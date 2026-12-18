//! Independent artifact of the learned joint source-target transport row
//! (`learned_joint_transport`). The original
//! candidate format and its posterior quantities retain their `not_measured` standing.
//! Separate `build_measured` / `consume_measured` adapters authorize only the
//! target-effect scalar when the actual native execution satisfies the frozen
//! protocol and its basis resolves to a current attesting calibration record.
//!
//! Format version 1. The artifact carries the model declaration (graph class, polynomial
//! basis degree, varying block, sharing, dependence, bounds), both priors with their
//! provenance, the checked transport identification the model reads, the draw request,
//! the source and target identities with the observations themselves, and the result: the
//! exact posterior moments of the `antecedent-learn` fit, the aligned joint draws with their
//! RNG identity, the diagnostics (including the basis rank), the graph / provider / query
//! record and the calibration status (always `not_measured`).
//!
//! A consumer trusts none of the result. Under its own bounds (a stored count above them
//! refuses before any work) it checks the two digests, re-fits the model from the stored
//! observations through the Rust core (which fits the outcome mechanism through
//! `antecedent-learn`), and accepts only a result identical bit for bit: moments, effects,
//! every aligned draw, diagnostics, provider record and identification record. A changed
//! prior, basis degree, source or target observation, draw count, seed or RNG id therefore
//! refuses. Prior-bank/likelihood double use refuses in the re-fit exactly as it does at
//! production. The premises digest (scientific declaration) and the data-identity digest
//! (every source and target identity and observation) are separate, so refreshed data
//! replaces only the latter.
//!
//! The artifact embeds the observations (units), not sufficient statistics, because the
//! core's fit entry takes units and a re-fit from units reproduces the draws bit for bit.
//! What replay does not protect against: a producer that supplies fabricated observations
//! consistently, and the derivation the identification record copies, which is a
//! declared premise bound into the premises digest, not re-derived here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::IoError;
use crate::joint_bayesian_transport_artifact::engine_refusal;
use crate::joint_bayesian_transport_artifact::{
    DataIdentityWire, GaussianPriorWire, JointDrawsWire, JointOptionsWire, JointSourceWire,
    JointTargetWire, PriorProvenanceWire,
};
use crate::model_codes::{
    GraphClassCode, SourceDependenceCode, SourceSharingCode, VaryingBlockCode,
};
use crate::transport_interference_wire::{
    TransportIdentificationWire, transport_identification_from_wire,
    transport_identification_to_wire,
};
use antecedent_io_core::unit_calibration::{LEGACY_WIRE_STATUS, is_v1_wire_status};

use antecedent_core::{ExecutionContext, IdentityDomain};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportCalibration, JointTransportOptions,
    PriorProvenance, SourceData, TargetData,
};
use antecedent_estimate::learned_joint_transport::{
    LearnedJointFit, LearnedJointModel, fit_learned_joint_transport,
};
use antecedent_identify::TransportIdentification;
use serde::{Deserialize, Serialize};

/// The artifact format this reader writes and accepts.
pub const LEARNED_JOINT_ARTIFACT_VERSION: u32 = 1;
/// The feature marker of the accepted format.
pub const LEARNED_JOINT_ARTIFACT_FEATURE: &str = "learned_joint_transport_conjugate_v1";
/// The calibration state of the learned joint transport unit.
#[deprecated(since = "3.1.0", note = "use measurement()")]
#[must_use]
pub fn learned_joint_calibration() -> &'static str {
    antecedent_io_core::unit_calibration::capability("structural.learned_joint_transport")
}

/// Why a learned joint transport artifact was refused.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum LearnedJointArtifactError {
    /// The feature marker, a tag or a claim is not this format's.
    #[error("unsupported semantics: {0}")]
    UnsupportedSemantics(&'static str),
    /// A stored count or size exceeds the consumer's bound.
    #[error("consumer limit exceeded: {0}")]
    LimitsExceeded(&'static str),
    /// The premises digest does not match the stored premises.
    #[error("premises digest mismatch")]
    PremisesMismatch,
    /// The data-identity digest does not match the stored observations.
    #[error("data identity digest mismatch")]
    DataIdentityMismatch,
    /// The stored identity is not the one the consumer expects.
    #[error("identity differs from the consumer's expectation: {0}")]
    ExpectationMismatch(&'static str),
    /// The re-fitted result differs from the stored result.
    #[error("posterior result does not replay")]
    ResultMismatch,
}

impl From<LearnedJointArtifactError> for IoError {
    fn from(error: LearnedJointArtifactError) -> Self {
        Self::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: format!("learned joint transport artifact: {error}"),
        }
    }
}

/// Bounds a consumer imposes. Nothing the artifact stores raises them.
///
/// The same bounds as a joint Bayesian transport artifact, including the defaults.
pub use crate::joint_bayesian_transport_artifact::JointBayesianConsumeLimits as LearnedJointConsumeLimits;

/// An identity a consumer expects the artifact to carry; `None` skips that check.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LearnedJointExpectation {
    /// Expected premises digest (model, basis, priors, identification, request).
    pub premises_digest: Option<String>,
    /// Expected data-identity digest (source and target observations).
    pub data_digest: Option<String>,
}

/// The stored model declaration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LearnedModelWire {
    /// `fixed_dag`, `admg` or `graph_posterior`.
    pub graph: GraphClassCode,
    /// Raw covariate variable ids.
    pub features: Vec<u32>,
    /// Polynomial degree of the basis in every covariate.
    pub basis_degree: usize,
    /// `intercept` or `intercept_and_covariates`.
    pub varying: VaryingBlockCode,
    /// `independent_varying_blocks` or `shared_varying_block`.
    pub sharing: SourceSharingCode,
    /// `independent_samples`, `overlapping_units` or `unknown`.
    pub dependence: SourceDependenceCode,
    /// Prior of the invariant block.
    pub invariant_prior: GaussianPriorWire,
    /// Prior of every varying block.
    pub varying_prior: GaussianPriorWire,
    /// Largest accepted unsupported target mass.
    pub max_unsupported_mass: f64,
    /// Standardized disagreement above which two sources are flagged.
    pub conflict_z_threshold: f64,
}

fn identity_to_wire(identity: &DataIdentity) -> DataIdentityWire {
    DataIdentityWire {
        snapshot_digest: identity.snapshot_digest.clone(),
        datum_ids: identity.datum_ids.clone(),
    }
}

fn identity_from_wire(wire: &DataIdentityWire) -> DataIdentity {
    DataIdentity {
        snapshot_digest: wire.snapshot_digest.clone(),
        datum_ids: wire.datum_ids.clone(),
    }
}

fn prior_to_wire(prior: &GaussianPrior) -> GaussianPriorWire {
    GaussianPriorWire {
        mean: prior.mean.clone(),
        covariance: prior.covariance.clone(),
        provenance: match &prior.provenance {
            PriorProvenance::Declared => PriorProvenanceWire::Declared,
            PriorProvenance::Bank { bank_id, consumed } => PriorProvenanceWire::Bank {
                bank_id: bank_id.clone(),
                consumed: consumed.iter().map(identity_to_wire).collect(),
            },
        },
    }
}

fn prior_from_wire(wire: &GaussianPriorWire) -> GaussianPrior {
    GaussianPrior {
        mean: wire.mean.clone(),
        covariance: wire.covariance.clone(),
        provenance: match &wire.provenance {
            PriorProvenanceWire::Declared => PriorProvenance::Declared,
            PriorProvenanceWire::Bank { bank_id, consumed } => PriorProvenance::Bank {
                bank_id: bank_id.clone(),
                consumed: consumed.iter().map(identity_from_wire).collect(),
            },
        },
    }
}

fn source_to_wire(source: &SourceData) -> JointSourceWire {
    JointSourceWire {
        id: source.id.clone(),
        identity: identity_to_wire(&source.identity),
        treatment: source.treatment.clone(),
        outcome: source.outcome.clone(),
        covariates: source.covariates.clone(),
        noise_variance: source.noise_variance,
    }
}

fn source_from_wire(wire: &JointSourceWire) -> SourceData {
    SourceData {
        id: wire.id.clone(),
        identity: identity_from_wire(&wire.identity),
        treatment: wire.treatment.clone(),
        outcome: wire.outcome.clone(),
        covariates: wire.covariates.clone(),
        noise_variance: wire.noise_variance,
    }
}

impl LearnedModelWire {
    fn from_model(model: &LearnedJointModel) -> Self {
        Self {
            graph: GraphClassCode::from_class(model.graph),
            features: model.features.clone(),
            basis_degree: model.basis_degree,
            varying: VaryingBlockCode::from_block(model.varying),
            sharing: SourceSharingCode::from_sharing(model.sharing),
            dependence: SourceDependenceCode::from_dependence(model.dependence),
            invariant_prior: prior_to_wire(&model.priors.invariant),
            varying_prior: prior_to_wire(&model.priors.varying),
            max_unsupported_mass: model.max_unsupported_mass,
            conflict_z_threshold: model.conflict_z_threshold,
        }
    }

    fn to_model(&self) -> LearnedJointModel {
        LearnedJointModel {
            graph: self.graph.to_class(),
            features: self.features.clone(),
            basis_degree: self.basis_degree,
            varying: self.varying.to_block(),
            sharing: self.sharing.to_sharing(),
            dependence: self.dependence.to_dependence(),
            priors: JointPriors {
                invariant: prior_from_wire(&self.invariant_prior),
                varying: prior_from_wire(&self.varying_prior),
            },
            max_unsupported_mass: self.max_unsupported_mass,
            conflict_z_threshold: self.conflict_z_threshold,
        }
    }
}

/// The stored graph / provider / query record.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LearnedProviderWire {
    /// Provider crate (`antecedent-learn`).
    pub provider: String,
    /// Graph class (`fixed_dag`).
    pub graph: String,
    /// Query (`target_average_effect`).
    pub query: String,
    /// Model identity reported by the learn fit.
    pub learn_model_id: String,
    /// Backend implementation reported by the learn fit.
    pub learn_implementation: String,
    /// Basis declaration identity.
    pub basis_id: String,
    /// Basis term names in evaluation order.
    pub basis_terms: Vec<String>,
}

/// Stored diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LearnedDiagnosticsWire {
    /// Sampler.
    pub sampler: String,
    /// Number of draws.
    pub draw_count: usize,
    /// Effective sample size.
    pub effective_sample_size: f64,
    /// Split R-hat of a chain path, when present.
    pub r_hat: Option<f64>,
    /// Smallest relative pivot of the weighted data information matrix.
    pub min_pivot_ratio: f64,
    /// Rank of the weighted data information matrix.
    pub basis_rank: usize,
    /// Condition lower bound of the learn fit's posterior precision.
    pub precision_condition: f64,
    /// Target mass outside the source support.
    pub unsupported_mass: f64,
    /// Declared tolerance of the unsupported mass.
    pub tolerance: f64,
    /// `(source, mean, variance)` of the target effect from each source alone.
    pub per_source: Vec<(String, f64, f64)>,
    /// `(left, right, z)` pairwise disagreement.
    pub pairs: Vec<(String, String, f64)>,
    /// Largest absolute standardized difference.
    pub max_abs_z: f64,
    /// Whether the disagreement is flagged.
    pub flagged: bool,
    /// Historical calibration annotation carried by the v1 artifact.
    pub calibration: String,
}

/// The stored posterior result and its identification record.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LearnedResultWire {
    /// Parameter names.
    pub parameter_names: Vec<String>,
    /// Exact posterior mean.
    pub posterior_mean: Vec<f64>,
    /// Exact posterior covariance, row-major.
    pub posterior_covariance: Vec<f64>,
    /// Effect names.
    pub effect_names: Vec<String>,
    /// Exact posterior mean of each effect.
    pub effect_means: Vec<f64>,
    /// Exact posterior covariance of the effects, row-major.
    pub effect_covariance: Vec<f64>,
    /// Posterior mean of the target effect.
    pub target_effect_mean: f64,
    /// Posterior variance of the target effect.
    pub target_effect_variance: f64,
    /// Aligned joint draws.
    pub draws: JointDrawsWire,
    /// Diagnostics.
    pub diagnostics: LearnedDiagnosticsWire,
    /// Graph / provider / query record.
    pub provider: LearnedProviderWire,
    /// Certificate rule of the checked derivation.
    pub identification_rule: String,
    /// `identified`: the only status a fit carries; never changed by a prior.
    pub identification_status: String,
    /// `direct` or `standardize`.
    pub identification_formula: String,
    /// Canonical identity of the model, basis, priors and bounds.
    pub model_identity: String,
}

impl LearnedResultWire {
    fn from_fit(fit: &LearnedJointFit) -> Self {
        let d = &fit.diagnostics;
        let calibration = match d.calibration {
            JointTransportCalibration::NotMeasured => LEGACY_WIRE_STATUS,
        };
        let p = &fit.provider;
        Self {
            parameter_names: fit.parameter_names.clone(),
            posterior_mean: fit.posterior_mean.clone(),
            posterior_covariance: fit.posterior_covariance.clone(),
            effect_names: fit.effect_names.clone(),
            effect_means: fit.effect_means.clone(),
            effect_covariance: fit.effect_covariance.clone(),
            target_effect_mean: fit.target_effect_mean,
            target_effect_variance: fit.target_effect_variance,
            draws: JointDrawsWire {
                names: fit.draws.names.clone(),
                values: fit.draws.values.clone(),
                n_draws: fit.draws.n_draws,
                rng_id: fit.draws.rng_id.clone(),
                alignment: "joint".into(),
            },
            diagnostics: LearnedDiagnosticsWire {
                sampler: d.sampler.into(),
                draw_count: d.draw_count,
                effective_sample_size: d.effective_sample_size,
                r_hat: d.r_hat,
                min_pivot_ratio: d.min_pivot_ratio,
                basis_rank: d.basis_rank,
                precision_condition: d.precision_condition,
                unsupported_mass: d.overlap.unsupported_mass,
                tolerance: d.overlap.tolerance,
                per_source: d
                    .disagreement
                    .per_source
                    .iter()
                    .map(|s| (s.source_id.clone(), s.mean, s.variance))
                    .collect(),
                pairs: d
                    .disagreement
                    .pairs
                    .iter()
                    .map(|pair| (pair.left.clone(), pair.right.clone(), pair.z))
                    .collect(),
                max_abs_z: d.disagreement.max_abs_z,
                flagged: d.disagreement.flagged,
                calibration: calibration.into(),
            },
            provider: LearnedProviderWire {
                provider: p.provider.into(),
                graph: p.graph.into(),
                query: p.query.into(),
                learn_model_id: p.learn_model_id.clone(),
                learn_implementation: p.learn_implementation.clone(),
                basis_id: p.basis_id.clone(),
                basis_terms: p.basis_terms.clone(),
            },
            identification_rule: fit.identification.rule.clone(),
            identification_status: fit.identification.status.into(),
            identification_formula: fit.identification.formula.into(),
            model_identity: fit.model_identity.clone(),
        }
    }
}

/// Versioned learned joint transport result with every premise needed for replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LearnedJointArtifactWire {
    /// Format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Model declaration with basis and priors.
    pub model: LearnedModelWire,
    /// The checked transport identification the model reads.
    pub identification: TransportIdentificationWire,
    /// Draw request.
    pub options: JointOptionsWire,
    /// Source trials.
    pub sources: Vec<JointSourceWire>,
    /// Target covariate sample.
    pub target: JointTargetWire,
    /// Posterior result.
    pub result: LearnedResultWire,
    /// Historical calibration annotation carried by the v1 artifact.
    pub calibration: String,
    /// Digest of the scientific premises.
    pub premises_digest: String,
    /// Digest of the source and target data identities and observations.
    pub data_digest: String,
}

#[derive(Serialize)]
struct PremisesView<'a> {
    tag: &'static str,
    model: &'a LearnedModelWire,
    identification: &'a TransportIdentificationWire,
    options: &'a JointOptionsWire,
    sources: Vec<(&'a str, u64)>,
    bounds: (usize, usize),
}

#[derive(Serialize)]
struct DataView<'a> {
    tag: &'static str,
    sources: &'a [JointSourceWire],
    target: &'a JointTargetWire,
}

impl LearnedJointArtifactWire {
    /// Fit the model through the Rust core and build the artifact from its inputs and
    /// result, with the fit returned alongside. The export applies no size ceiling: the fit the
    /// context admitted is written whole, and a reader's own context bounds what it reads.
    ///
    /// # Errors
    /// An engine refusal (with its reason code and `learned_joint_transport.*` detail) or an
    /// encoding failure.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled LearnedJointTransport route, which runs this kernel function with the same inputs"
    )]
    pub fn build(
        id: &TransportIdentification,
        model: &LearnedJointModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
        ctx: &ExecutionContext,
    ) -> Result<(Self, LearnedJointFit), IoError> {
        Self::build_kernel(id, model, sources, target, options, ctx)
    }

    #[doc(hidden)]
    pub fn build_kernel(
        id: &TransportIdentification,
        model: &LearnedJointModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
        ctx: &ExecutionContext,
    ) -> Result<(Self, LearnedJointFit), IoError> {
        let fit = fit_learned_joint_transport(id, model, sources, Some(target), &options, ctx)
            .map_err(|refusal| engine_refusal(&refusal))?;
        let mut wire = Self {
            version: LEARNED_JOINT_ARTIFACT_VERSION,
            required_features: vec![LEARNED_JOINT_ARTIFACT_FEATURE.into()],
            model: LearnedModelWire::from_model(model),
            identification: transport_identification_to_wire(id),
            options: JointOptionsWire { draws: options.draws, seed: options.seed },
            sources: sources.iter().map(source_to_wire).collect(),
            target: JointTargetWire {
                identity: identity_to_wire(&target.identity),
                rows: target.rows,
                covariates: target.covariates.clone(),
            },
            result: LearnedResultWire::from_fit(&fit),
            calibration: LEGACY_WIRE_STATUS.into(),
            premises_digest: String::new(),
            data_digest: String::new(),
        };
        wire.premises_digest = wire.expected_premises_digest()?;
        wire.data_digest = wire.expected_data_digest()?;
        Ok((wire, fit))
    }

    /// The premises digest the stored premises should carry. Recomputing it grants
    /// nothing: a consumer still re-fits and compares the whole result.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        let view = PremisesView {
            tag: "learned_joint_transport_premises_v1",
            model: &self.model,
            identification: &self.identification,
            options: &self.options,
            sources: self
                .sources
                .iter()
                .map(|s| (s.id.as_str(), s.noise_variance.to_bits()))
                .collect(),
            bounds: crate::joint_bayesian_transport_artifact::RECORDED_BOUNDS,
        };
        crate::digest_hex(IdentityDomain::TransportCertificate, &view)
    }

    /// The data-identity digest the stored observations should carry.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn expected_data_digest(&self) -> Result<String, IoError> {
        let view = DataView {
            tag: "learned_joint_transport_data_v1",
            sources: &self.sources,
            target: &self.target,
        };
        crate::digest_hex(IdentityDomain::TransportCertificate, &view)
    }

    /// Encode as CBOR.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self).and_then(|bytes| {
            antecedent_io_core::compiled_study::export_family_artifact(
                FAMILY_KIND,
                &[&self.premises_digest, &self.data_digest],
                &bytes,
            )
        })
    }

    /// Decode, refusing any other version before the payload is interpreted.
    ///
    /// # Errors
    /// [`IoError::UnsupportedVersion`], a decoding failure or a foreign feature or claim.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            if version == LEARNED_JOINT_ARTIFACT_VERSION {
                Ok(())
            } else {
                Err(IoError::UnsupportedVersion { version })
            }
        })?;
        let unsupported = LearnedJointArtifactError::UnsupportedSemantics;
        if wire.required_features != [LEARNED_JOINT_ARTIFACT_FEATURE] {
            return Err(unsupported("required features").into());
        }
        if !is_v1_wire_status(&wire.calibration)
            || wire.result.diagnostics.calibration != wire.calibration
        {
            return Err(unsupported("calibration is not_measured").into());
        }
        if wire.result.draws.alignment != "joint" {
            return Err(unsupported("draws must be aligned joint draws").into());
        }
        Ok(wire)
    }

    /// [`Self::decode`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, Self::decode)
    }

    fn check_limits(
        &self,
        limits: &LearnedJointConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(), LearnedJointArtifactError> {
        let exceeded = LearnedJointArtifactError::LimitsExceeded;
        // Every stored count is a count of eight-byte values held in bytes the context admits,
        // so none can exceed the values its byte ceiling can hold.
        let values = antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) / 8;
        let rows: usize = self.sources.iter().map(|s| s.outcome.len()).sum();
        let priors = [&self.model.invariant_prior, &self.model.varying_prior];
        let ids: usize = self
            .sources
            .iter()
            .map(|s| s.identity.datum_ids.len())
            .chain([self.target.identity.datum_ids.len()])
            .chain(priors.iter().map(|p| match &p.provenance {
                PriorProvenanceWire::Declared => 0,
                PriorProvenanceWire::Bank { consumed, .. } => {
                    consumed.iter().map(|c| c.datum_ids.len()).sum::<usize>()
                }
            }))
            .sum();
        if self.sources.len() > values
            || limits.max_sources.is_some_and(|max| self.sources.len() > max)
        {
            return Err(exceeded("source count"));
        }
        if rows > values || limits.max_source_rows.is_some_and(|max| rows > max) {
            return Err(exceeded("source rows"));
        }
        if self.target.rows > values
            || limits.max_target_rows.is_some_and(|max| self.target.rows > max)
        {
            return Err(exceeded("target rows"));
        }
        if self.model.features.len() > values
            || limits.max_features.is_some_and(|max| self.model.features.len() > max)
        {
            return Err(exceeded("feature count"));
        }
        if limits
            .max_draws
            .is_some_and(|max| self.options.draws > max || self.result.draws.n_draws > max)
            || self.options.draws > values
            || self.result.draws.n_draws > values
        {
            return Err(exceeded("draw count"));
        }
        if self.result.draws.values.len() > values
            || limits.max_draw_cells.is_some_and(|max| self.result.draws.values.len() > max)
        {
            return Err(exceeded("draw values"));
        }
        if ids > values || limits.max_datum_ids.is_some_and(|max| ids > max) {
            return Err(exceeded("datum ids"));
        }
        if priors.iter().any(|p| p.mean.len() > values || p.covariance.len() > values) {
            return Err(exceeded("prior size"));
        }
        Ok(())
    }

    /// Decode and recheck everything under the consumer's limits, then re-fit the model
    /// from the stored observations and accept only an identical result. No external
    /// provider is accessed.
    ///
    /// # Errors
    /// A limit, digest, reconstruction or result mismatch, or the engine's own refusal
    /// (including prior-bank/likelihood double use) with its reason code and detail.
    pub fn consume_with_limits(
        bytes: &[u8],
        limits: LearnedJointConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, LearnedJointFit), IoError> {
        Self::consume_expecting(bytes, &LearnedJointExpectation::default(), limits, ctx)
    }

    /// [`Self::consume_with_limits`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_with_limits`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_with_limits_expecting(
        bytes: &[u8],
        limits: LearnedJointConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, LearnedJointFit), IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_with_limits(bytes, limits, ctx)
        })
    }

    /// [`Self::consume_with_limits`] that additionally requires the stored premises and
    /// data digests to equal the consumer's expected identity.
    ///
    /// # Errors
    /// As [`Self::consume_with_limits`], and an expectation mismatch.
    pub fn consume_expecting(
        bytes: &[u8],
        expected: &LearnedJointExpectation,
        limits: LearnedJointConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, LearnedJointFit), IoError> {
        let wire = {
            let _lease =
                crate::joint_bayesian_transport_artifact::admit_wire_bytes(bytes, ctx, || {
                    LearnedJointArtifactError::LimitsExceeded("artifact bytes").into()
                })?;
            let wire = Self::decode(bytes)?;
            wire.check_limits(&limits, ctx)?;
            wire
        };
        crate::require_digest(
            &wire.premises_digest,
            wire.expected_premises_digest(),
            std::convert::identity,
            || LearnedJointArtifactError::PremisesMismatch.into(),
        )?;
        crate::require_digest(
            &wire.data_digest,
            wire.expected_data_digest(),
            std::convert::identity,
            || LearnedJointArtifactError::DataIdentityMismatch.into(),
        )?;
        if expected.premises_digest.as_ref().is_some_and(|d| *d != wire.premises_digest) {
            return Err(LearnedJointArtifactError::ExpectationMismatch("premises").into());
        }
        if expected.data_digest.as_ref().is_some_and(|d| *d != wire.data_digest) {
            return Err(LearnedJointArtifactError::ExpectationMismatch("data identity").into());
        }
        let id = transport_identification_from_wire(&wire.identification)?;
        let model = wire.model.to_model();
        let sources: Vec<SourceData> = wire.sources.iter().map(source_from_wire).collect();
        let target = TargetData {
            identity: identity_from_wire(&wire.target.identity),
            rows: wire.target.rows,
            covariates: wire.target.covariates.clone(),
        };
        let options = JointTransportOptions { draws: wire.options.draws, seed: wire.options.seed };
        let fit = fit_learned_joint_transport(&id, &model, &sources, Some(&target), &options, ctx)
            .map_err(|refusal| engine_refusal(&refusal))?;
        let mut replayed = LearnedResultWire::from_fit(&fit);
        replayed.diagnostics.calibration.clone_from(&wire.calibration);
        if crate::to_cbor(&replayed)? != crate::to_cbor(&wire.result)? {
            return Err(LearnedJointArtifactError::ResultMismatch.into());
        }
        Ok((wire, fit))
    }

    /// [`Self::consume_expecting`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_expecting`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting_retained(
        bytes: &[u8],
        expected: &LearnedJointExpectation,
        limits: LearnedJointConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, LearnedJointFit), IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_expecting(bytes, expected, limits, ctx)
        })
    }
}

impl LearnedJointArtifactWire {
    /// Produce the unchanged original candidate plus a separately record-bound
    /// measured target-effect scalar. Other posterior quantities remain `not_measured`.
    /// # Errors
    /// Out-of-protocol inputs, original native refusal, or non-attesting evidence.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled LearnedJointTransport route, which runs this kernel function with the same inputs"
    )]
    pub fn build_measured(
        id: &TransportIdentification,
        model: &LearnedJointModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(Self, LearnedJointFit, crate::measured_inference::MeasuredInference), IoError>
    {
        Self::build_measured_kernel(id, model, sources, target, options, level, ctx)
    }

    #[doc(hidden)]
    pub fn build_measured_kernel(
        id: &TransportIdentification,
        model: &LearnedJointModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(Self, LearnedJointFit, crate::measured_inference::MeasuredInference), IoError>
    {
        Self::measured_input_bounds(model, sources, target)?;
        let declaration = LearnedModelWire::from_model(model);
        let source_wires: Vec<_> = sources.iter().map(source_to_wire).collect();
        let target_wire = JointTargetWire {
            identity: identity_to_wire(&target.identity),
            rows: target.rows,
            covariates: target.covariates.clone(),
        };
        crate::measured_inference::transport::protocol(
            &crate::measured_inference::transport::Model {
                graph: declaration.graph,
                features: &declaration.features,
                varying: declaration.varying,
                sharing: declaration.sharing,
                dependence: declaration.dependence,
                invariant: &declaration.invariant_prior,
                varying_prior: &declaration.varying_prior,
                unsupported: declaration.max_unsupported_mass,
                conflict: declaration.conflict_z_threshold,
                degree: Some(declaration.basis_degree),
            },
            &source_wires,
            &target_wire,
            options.draws,
            level,
        )?;
        let (wire, fit) = Self::build_kernel(id, model, sources, target, options, ctx)?;
        let measured = wire.measured_from_execution(&fit, level)?;
        Ok((wire, fit, measured))
    }
    fn measured_input_bounds(
        model: &LearnedJointModel,
        sources: &[SourceData],
        target: &TargetData,
    ) -> Result<(), IoError> {
        let identity_ok = |id: &DataIdentity| {
            id.snapshot_digest.len() <= 256
                && id.datum_ids.len() <= 600
                && id.datum_ids.iter().all(|s| s.len() <= 256)
        };
        if sources.len() > 2
            || model.features.len() != 1
            || model.priors.invariant.mean.len() > 5
            || model.priors.invariant.covariance.len() > 25
            || model.priors.varying.mean.len() > 3
            || model.priors.varying.covariance.len() > 9
            || sources.iter().any(|s| {
                s.id.len() > 64
                    || s.outcome.len() > 600
                    || s.treatment.len() > 600
                    || s.covariates.len() != 1
                    || s.covariates[0].len() > 600
                    || !identity_ok(&s.identity)
            })
            || target.rows != 4
            || target.covariates.len() != 1
            || target.covariates[0].len() != 4
            || !identity_ok(&target.identity)
        {
            return Err(IoError::Refused { code:antecedent_core::reason_code!("invalid_argument"),message:"measured_transport.input_bounds_exceeded: source/model/identity shape exceeds the declared input bounds".into() });
        }
        Ok(())
    }
    fn measured_from_execution(
        &self,
        fit: &LearnedJointFit,
        level: f64,
    ) -> Result<crate::measured_inference::MeasuredInference, IoError> {
        let scope = crate::measured_inference::transport::protocol(
            &crate::measured_inference::transport::Model {
                graph: self.model.graph,
                features: &self.model.features,
                varying: self.model.varying,
                sharing: self.model.sharing,
                dependence: self.model.dependence,
                invariant: &self.model.invariant_prior,
                varying_prior: &self.model.varying_prior,
                unsupported: self.model.max_unsupported_mass,
                conflict: self.model.conflict_z_threshold,
                degree: Some(self.model.basis_degree),
            },
            &self.sources,
            &self.target,
            self.options.draws,
            level,
        )?;
        if fit.diagnostics.sampler
            != antecedent_estimate::learned_joint_transport::LEARNED_JOINT_SAMPLER
            || fit.diagnostics.draw_count != fit.draws.n_draws
        {
            return Err(IoError::Refused { code:antecedent_core::reason_code!("invalid_argument"),message:"measured_transport.sampler_mismatch: actual native posterior differs from the sampler the replay expects".into() });
        }
        let basis = crate::measured_inference::transport::tag_outside(
            &scope,
            fit.target_calibration_basis(level).map_err(|e| engine_refusal(&e))?,
        );
        let column = fit
            .draws
            .column("effect.target")
            .ok_or_else(|| IoError::Convert("actual target effect column missing".into()))?;
        let interval =
            crate::measured_inference::posterior_interval(fit.draws.coordinate(column), level)?;
        crate::measured_inference::authorize(
            "learned_joint",
            self.export()?,
            &self.premises_digest,
            &self.data_digest,
            scope,
            vec![crate::measured_inference::ScalarExecution {
                name: "target_effect".into(),
                point: fit.target_effect_mean,
                interval,
                basis,
            }],
        )
    }
    /// Independently replay the original source/priors/model and derive every
    /// scalar's current record binding; serialized calibrated flags cannot support it.
    /// # Errors
    /// Identity/source mismatch, original engine refusal, out-of-protocol or stale evidence.
    pub fn consume_measured(
        bytes: &[u8],
        expected: &crate::measured_inference::MeasuredExpectation,
        limits: LearnedJointConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, LearnedJointFit, crate::measured_inference::MeasuredInference), IoError>
    {
        if expected.route != "learned_joint" {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("invalid_argument"),
                message:
                    "measured_inference.artifact_mismatch: route differs from requested adapter"
                        .into(),
            });
        }
        let envelope = crate::measured_inference::decode_within(bytes, expected, ctx)?;
        let preliminary = Self::decode(&envelope.source)?;
        preliminary.check_limits(&limits, ctx)?;
        crate::measured_inference::transport::protocol(
            &crate::measured_inference::transport::Model {
                graph: preliminary.model.graph,
                features: &preliminary.model.features,
                varying: preliminary.model.varying,
                sharing: preliminary.model.sharing,
                dependence: preliminary.model.dependence,
                invariant: &preliminary.model.invariant_prior,
                varying_prior: &preliminary.model.varying_prior,
                unsupported: preliminary.model.max_unsupported_mass,
                conflict: preliminary.model.conflict_z_threshold,
                degree: Some(preliminary.model.basis_degree),
            },
            &preliminary.sources,
            &preliminary.target,
            preliminary.options.draws,
            expected.level,
        )?;
        // Release preliminary decoded draws/source before the independent replay.
        drop(preliminary);
        let (wire, fit) = Self::consume_expecting(
            &envelope.source,
            &LearnedJointExpectation {
                premises_digest: Some(expected.premises_digest.clone()),
                data_digest: Some(expected.data_digest.clone()),
            },
            limits,
            ctx,
        )?;
        let measured = wire.measured_from_execution(&fit, expected.level)?;
        crate::measured_inference::compare_replay(&envelope, &measured)?;
        Ok((wire, fit, measured))
    }

    /// [`Self::consume_measured`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_measured`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_measured_expecting(
        bytes: &[u8],
        expected: &crate::measured_inference::MeasuredExpectation,
        limits: LearnedJointConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, LearnedJointFit, crate::measured_inference::MeasuredInference), IoError>
    {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_measured(bytes, expected, limits, ctx)
        })
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "learned_joint_transport";

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn learned_joint_transport_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            LearnedJointArtifactWire::consume_expecting(
                support::bytes(),
                &LearnedJointExpectation::default(),
                LearnedJointConsumeLimits::default(),
                &ctx,
            ),
            LearnedJointArtifactWire::consume_expecting_retained(
                support::bytes(),
                &LearnedJointExpectation::default(),
                LearnedJointConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            LearnedJointArtifactWire::consume_expecting_retained(
                support::bytes(),
                &LearnedJointExpectation::default(),
                LearnedJointConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            LearnedJointArtifactWire::consume_measured(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                LearnedJointConsumeLimits::default(),
                &ctx,
            ),
            LearnedJointArtifactWire::consume_measured_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                LearnedJointConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            LearnedJointArtifactWire::consume_measured_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                LearnedJointConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            LearnedJointArtifactWire::consume_with_limits(
                support::bytes(),
                LearnedJointConsumeLimits::default(),
                &ctx,
            ),
            LearnedJointArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                LearnedJointConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            LearnedJointArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                LearnedJointConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            LearnedJointArtifactWire::decode(support::bytes()),
            LearnedJointArtifactWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            LearnedJointArtifactWire::decode_expecting(support::bytes(), &support::other()),
        );
    }
}
