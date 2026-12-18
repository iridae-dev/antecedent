//! Independent artifact of the joint Bayesian source-target transport engine. The original candidate
//! format and its posterior quantities retain their `not_measured` standing.
//! Separate `build_measured` / `consume_measured` adapters authorize only the
//! target-effect scalar when the actual native execution satisfies the frozen
//! protocol and its basis resolves to a current attesting calibration record.
//!
//! Format version 1. The artifact carries the model declaration (graph class, varying
//! block, sharing, dependence, bounds), both priors with their provenance (a prior bank
//! names every observation it consumed), the checked transport identification the
//! model reads, the draw request (count and seed), the source and target data identities
//! with the observations themselves, and the result: exact posterior mean and covariance,
//! the aligned joint draws with their RNG identity, the diagnostics, and the calibration
//! status (always `not_measured`).
//!
//! A consumer trusts none of the result. Under its own bounds (a stored count above them
//! refuses before any work) it checks the two digests, re-fits the conjugate model from
//! the stored observations through the engine, and accepts only a result identical bit
//! for bit: moments, effects, every aligned draw, diagnostics and identification record.
//! A changed prior, model, source or target observation, draw count, seed or RNG id
//! therefore refuses. Prior-bank/likelihood double use refuses in the re-fit exactly as it
//! does at production. The two digests are separate: the premises digest (scientific
//! declaration: model, priors with provenance, identification, request, noise variances,
//! bounds) and the data-identity digest (every source and target identity and
//! observation), so refreshed data replaces only the latter. A consumer holding an
//! expected identity passes it as a [`JointBayesianExpectation`].
//!
//! The artifact embeds the observations (units), not sufficient statistics: the engine's
//! only fit entry takes units, and a re-fit from units reproduces the draws bit for bit
//! under the engine's own summation order. What replay does not protect against: a
//! producer that supplies fabricated observations consistently, and the derivation
//! the identification record copies, which is a declared premise bound into the premises
//! digest, not re-derived here (no graph is stored).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::model_codes::{
    GraphClassCode, SourceDependenceCode, SourceSharingCode, VaryingBlockCode,
};
use crate::{
    IoError,
    transport_interference_wire::{
        TransportIdentificationWire, transport_identification_from_wire,
        transport_identification_to_wire,
    },
};
use antecedent_contract::evidence_ledger::{EvidenceLedger, Overlap, SourceId};
use antecedent_core::{ExecutionContext, IdentityDomain};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportCalibration, JointTransportFit,
    JointTransportModel, JointTransportOptions, JointTransportRefusal, PriorProvenance, SourceData,
    SourceDependence, TargetData, fit_joint_bayesian_transport,
};
use antecedent_identify::TransportIdentification;
use antecedent_io_core::unit_calibration::{LEGACY_WIRE_STATUS, is_v1_wire_status};
use serde::{Deserialize, Serialize};

/// The artifact format this reader writes and accepts.
pub const JOINT_BAYESIAN_ARTIFACT_VERSION: u32 = 1;
/// The feature marker of the accepted format.
pub const JOINT_BAYESIAN_ARTIFACT_FEATURE: &str = "joint_bayesian_transport_conjugate_v1";
/// The calibration state of the joint Bayesian transport unit, as the original candidate format
/// states it.
#[deprecated(since = "3.1.0", note = "use measurement()")]
#[must_use]
pub fn joint_bayesian_calibration() -> &'static str {
    antecedent_io_core::unit_calibration::capability("structural.joint_bayesian_transport")
}

/// Why a joint Bayesian transport artifact was refused.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum JointBayesianArtifactError {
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

impl From<JointBayesianArtifactError> for IoError {
    fn from(error: JointBayesianArtifactError) -> Self {
        Self::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: format!("joint bayesian transport artifact: {error}"),
        }
    }
}

pub(crate) fn engine_refusal(refusal: &JointTransportRefusal) -> IoError {
    crate::refusal::refused(refusal.code, refusal.detail, &refusal.message)
}

/// The draw and parameter figures every premises digest records. They are identity text only:
/// nothing enforces them, and changing them would change every stored digest.
#[allow(deprecated, reason = "the retired ceilings stay as recorded identity figures")]
pub(crate) const RECORDED_BOUNDS: (usize, usize) = (
    antecedent_estimate::joint_bayesian_transport::JOINT_TRANSPORT_MAX_DRAWS,
    antecedent_estimate::joint_bayesian_transport::JOINT_TRANSPORT_MAX_PARAMETERS,
);

/// Admit the bytes of one stored artifact against `ctx` and refuse bytes above its byte ceiling.
///
/// Decoding allocates in proportion to the bytes it reads, so bounding the byte length by the
/// ceiling bounds every stored count before any of it is read. The lease is held only while the
/// bytes are decoded and their counts checked.
pub(crate) fn admit_wire_bytes(
    bytes: &[u8],
    ctx: &ExecutionContext,
    oversize: impl FnOnce() -> IoError,
) -> Result<antecedent_io_core::artifact_admission::AdmittedArtifact, IoError> {
    let (ceiling, lease) = crate::artifact_budget::admit_artifact_read(ctx, bytes)?;
    if bytes.len() > ceiling {
        return Err(oversize());
    }
    Ok(lease)
}

/// Bounds a consumer imposes. Nothing the artifact stores raises them. A `None` limit leaves
/// that count to the byte ceiling of the execution context.
#[derive(Clone, Copy, Debug)]
pub struct JointBayesianConsumeLimits {
    /// Most sources.
    pub max_sources: Option<usize>,
    /// Most source units over all sources.
    pub max_source_rows: Option<usize>,
    /// Most target units.
    pub max_target_rows: Option<usize>,
    /// Most covariates.
    pub max_features: Option<usize>,
    /// Most posterior draws.
    pub max_draws: Option<usize>,
    /// Most stored draw values (`draws * coordinates`).
    pub max_draw_cells: Option<usize>,
    /// Most stored datum ids over all identities.
    pub max_datum_ids: Option<usize>,
}

impl Default for JointBayesianConsumeLimits {
    /// No fixed count caps: the byte ceiling of the reading context bounds every stored count.
    fn default() -> Self {
        Self {
            max_sources: None,
            max_source_rows: None,
            max_target_rows: None,
            max_features: None,
            max_draws: None,
            max_draw_cells: None,
            max_datum_ids: None,
        }
    }
}

/// An identity a consumer expects the artifact to carry; `None` skips that check.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct JointBayesianExpectation {
    /// Expected premises digest (model, priors, identification, request).
    pub premises_digest: Option<String>,
    /// Expected data-identity digest (source and target observations).
    pub data_digest: Option<String>,
}

/// Identity of the observations a likelihood or prior consumed.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DataIdentityWire {
    /// Snapshot digest of the dataset.
    pub snapshot_digest: String,
    /// Stable ids of the individual data or units.
    pub datum_ids: Vec<String>,
}

impl DataIdentityWire {
    fn from_identity(identity: &DataIdentity) -> Self {
        Self {
            snapshot_digest: identity.snapshot_digest.clone(),
            datum_ids: identity.datum_ids.clone(),
        }
    }

    fn to_identity(&self) -> DataIdentity {
        DataIdentity {
            snapshot_digest: self.snapshot_digest.clone(),
            datum_ids: self.datum_ids.clone(),
        }
    }
}

/// Provenance of a stored prior.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PriorProvenanceWire {
    /// Declared without reference to data.
    Declared,
    /// Built from a prior bank; every consumed observation is named.
    Bank {
        /// Bank identity.
        bank_id: String,
        /// Observations the bank construction consumed.
        consumed: Vec<DataIdentityWire>,
    },
}

/// A stored dense Gaussian prior block.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GaussianPriorWire {
    /// Prior mean.
    pub mean: Vec<f64>,
    /// Row-major covariance.
    pub covariance: Vec<f64>,
    /// Provenance.
    pub provenance: PriorProvenanceWire,
}

impl GaussianPriorWire {
    fn from_prior(prior: &GaussianPrior) -> Self {
        Self {
            mean: prior.mean.clone(),
            covariance: prior.covariance.clone(),
            provenance: match &prior.provenance {
                PriorProvenance::Declared => PriorProvenanceWire::Declared,
                PriorProvenance::Bank { bank_id, consumed } => PriorProvenanceWire::Bank {
                    bank_id: bank_id.clone(),
                    consumed: consumed.iter().map(DataIdentityWire::from_identity).collect(),
                },
            },
        }
    }

    fn to_prior(&self) -> GaussianPrior {
        GaussianPrior {
            mean: self.mean.clone(),
            covariance: self.covariance.clone(),
            provenance: match &self.provenance {
                PriorProvenanceWire::Declared => PriorProvenance::Declared,
                PriorProvenanceWire::Bank { bank_id, consumed } => PriorProvenance::Bank {
                    bank_id: bank_id.clone(),
                    consumed: consumed.iter().map(DataIdentityWire::to_identity).collect(),
                },
            },
        }
    }
}

/// The stored model declaration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointModelWire {
    /// `fixed_dag`, `admg` or `graph_posterior`.
    pub graph: GraphClassCode,
    /// Raw covariate variable ids.
    pub features: Vec<u32>,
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

impl JointModelWire {
    fn from_model(model: &JointTransportModel) -> Self {
        Self {
            graph: GraphClassCode::from_class(model.graph),
            features: model.features.clone(),
            varying: VaryingBlockCode::from_block(model.varying),
            sharing: SourceSharingCode::from_sharing(model.sharing),
            dependence: SourceDependenceCode::from_dependence(model.dependence),
            invariant_prior: GaussianPriorWire::from_prior(&model.priors.invariant),
            varying_prior: GaussianPriorWire::from_prior(&model.priors.varying),
            max_unsupported_mass: model.max_unsupported_mass,
            conflict_z_threshold: model.conflict_z_threshold,
        }
    }

    fn to_model(&self) -> JointTransportModel {
        JointTransportModel {
            graph: self.graph.to_class(),
            features: self.features.clone(),
            varying: self.varying.to_block(),
            sharing: self.sharing.to_sharing(),
            dependence: self.dependence.to_dependence(),
            priors: JointPriors {
                invariant: self.invariant_prior.to_prior(),
                varying: self.varying_prior.to_prior(),
            },
            max_unsupported_mass: self.max_unsupported_mass,
            conflict_z_threshold: self.conflict_z_threshold,
        }
    }
}

/// The stored draw request.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct JointOptionsWire {
    /// Number of aligned joint draws.
    pub draws: usize,
    /// Master seed of the draw stream.
    pub seed: u64,
}

/// One stored source trial.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointSourceWire {
    /// Source id.
    pub id: String,
    /// Identity of the observations.
    pub identity: DataIdentityWire,
    /// Treatment per unit.
    pub treatment: Vec<bool>,
    /// Outcome per unit.
    pub outcome: Vec<f64>,
    /// Covariate columns.
    pub covariates: Vec<Vec<f64>>,
    /// Declared known noise variance.
    pub noise_variance: f64,
}

impl JointSourceWire {
    fn from_source(source: &SourceData) -> Self {
        Self {
            id: source.id.clone(),
            identity: DataIdentityWire::from_identity(&source.identity),
            treatment: source.treatment.clone(),
            outcome: source.outcome.clone(),
            covariates: source.covariates.clone(),
            noise_variance: source.noise_variance,
        }
    }

    fn to_source(&self) -> SourceData {
        SourceData {
            id: self.id.clone(),
            identity: self.identity.to_identity(),
            treatment: self.treatment.clone(),
            outcome: self.outcome.clone(),
            covariates: self.covariates.clone(),
            noise_variance: self.noise_variance,
        }
    }
}

/// The stored target covariate sample.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointTargetWire {
    /// Identity of the observations.
    pub identity: DataIdentityWire,
    /// Number of units.
    pub rows: usize,
    /// Covariate columns.
    pub covariates: Vec<Vec<f64>>,
}

/// Stored aligned joint draws.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointDrawsWire {
    /// Coordinate names (parameters, source effects, target effect).
    pub names: Vec<String>,
    /// Draw-major values.
    pub values: Vec<f64>,
    /// Number of draws.
    pub n_draws: usize,
    /// RNG algorithm, seed and stream identity.
    pub rng_id: String,
    /// Always `joint`: one row is one realization of every coordinate.
    pub alignment: String,
}

/// Stored diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointDiagnosticsWire {
    /// Sampler.
    pub sampler: String,
    /// Number of draws.
    pub draw_count: usize,
    /// Effective sample size.
    pub effective_sample_size: f64,
    /// Split R-hat of a chain path, when present.
    pub r_hat: Option<f64>,
    /// Smallest relative pivot of the data information matrix.
    pub min_pivot_ratio: f64,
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
pub struct JointResultWire {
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
    pub diagnostics: JointDiagnosticsWire,
    /// Certificate rule of the checked derivation.
    pub identification_rule: String,
    /// `identified`: the only status a fit carries; never changed by a prior.
    pub identification_status: String,
    /// `direct` or `standardize`.
    pub identification_formula: String,
    /// Canonical identity of the model, priors and bounds.
    pub model_identity: String,
}

impl JointResultWire {
    fn from_fit(fit: &JointTransportFit) -> Self {
        let d = &fit.diagnostics;
        let calibration = match d.calibration {
            JointTransportCalibration::NotMeasured => LEGACY_WIRE_STATUS,
        };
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
            diagnostics: JointDiagnosticsWire {
                sampler: d.sampler.into(),
                draw_count: d.draw_count,
                effective_sample_size: d.effective_sample_size,
                r_hat: d.r_hat,
                min_pivot_ratio: d.min_pivot_ratio,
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
                    .map(|p| (p.left.clone(), p.right.clone(), p.z))
                    .collect(),
                max_abs_z: d.disagreement.max_abs_z,
                flagged: d.disagreement.flagged,
                calibration: calibration.into(),
            },
            identification_rule: fit.identification.rule.clone(),
            identification_status: fit.identification.status.into(),
            identification_formula: fit.identification.formula.into(),
            model_identity: fit.model_identity.clone(),
        }
    }
}

/// Versioned joint Bayesian transport result with every premise needed for replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointBayesianArtifactWire {
    /// Format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Model declaration with priors and provenance.
    pub model: JointModelWire,
    /// The checked transport identification the model reads.
    pub identification: TransportIdentificationWire,
    /// Draw request.
    pub options: JointOptionsWire,
    /// Source trials.
    pub sources: Vec<JointSourceWire>,
    /// Target covariate sample.
    pub target: JointTargetWire,
    /// Posterior result.
    pub result: JointResultWire,
    /// Historical calibration annotation carried by the v1 artifact.
    pub calibration: String,
    /// Digest of the scientific premises.
    pub premises_digest: String,
    /// Digest of the source and target data identities and observations.
    pub data_digest: String,
}

/// Complete pre-fit input of the joint transport producer. This separate wire
/// lets a containing compiler bind the exact model and rows before fitting,
/// then reconstruct that same declaration from a portable result artifact.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointBayesianInputWire {
    /// Model, sharing, overlap rule and prior provenance.
    pub model: JointModelWire,
    /// Source trials and unit identities.
    pub sources: Vec<JointSourceWire>,
    /// Target covariate sample and unit identity.
    pub target: JointTargetWire,
    /// Draw count and stream seed.
    pub options: JointOptionsWire,
}

impl JointBayesianInputWire {
    /// Capture the exact declaration consumed by the producer.
    #[must_use]
    pub fn from_declaration(
        model: &JointTransportModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
    ) -> Self {
        Self {
            model: JointModelWire::from_model(model),
            sources: sources.iter().map(JointSourceWire::from_source).collect(),
            target: JointTargetWire {
                identity: DataIdentityWire::from_identity(&target.identity),
                rows: target.rows,
                covariates: target.covariates.clone(),
            },
            options: JointOptionsWire { draws: options.draws, seed: options.seed },
        }
    }

    /// Reconstruct the same input from a consumed producer artifact.
    #[must_use]
    pub fn from_artifact(artifact: &JointBayesianArtifactWire) -> Self {
        Self {
            model: artifact.model.clone(),
            sources: artifact.sources.clone(),
            target: artifact.target.clone(),
            options: artifact.options,
        }
    }

    /// Restore the domain declaration for a containing compiler's replay.
    #[must_use]
    pub fn to_declaration(
        &self,
    ) -> (JointTransportModel, Vec<SourceData>, TargetData, JointTransportOptions) {
        (
            self.model.to_model(),
            self.sources.iter().map(JointSourceWire::to_source).collect(),
            TargetData {
                identity: self.target.identity.to_identity(),
                rows: self.target.rows,
                covariates: self.target.covariates.clone(),
            },
            JointTransportOptions { draws: self.options.draws, seed: self.options.seed },
        )
    }
}

#[derive(Serialize)]
struct PremisesView<'a> {
    tag: &'static str,
    model: &'a JointModelWire,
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

impl JointBayesianArtifactWire {
    /// Fit the model through the engine and build the artifact from its inputs and
    /// result, with the fit returned alongside. The export applies no size ceiling: the fit the
    /// context admitted is written whole, and a reader's own context bounds what it reads.
    ///
    /// # Errors
    /// An engine refusal (with its reason code and `bayesian_transport.*` detail) or an
    /// encoding failure.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_joint_bayesian_transport(..)?.fit(ctx) for the JointBayesianTransport route"
    )]
    pub fn build(
        id: &TransportIdentification,
        model: &JointTransportModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
        ctx: &ExecutionContext,
    ) -> Result<(Self, JointTransportFit), IoError> {
        let fit = fit_joint_bayesian_transport(id, model, sources, Some(target), &options, ctx)
            .map_err(|refusal| engine_refusal(&refusal))?;
        let mut wire = Self {
            version: JOINT_BAYESIAN_ARTIFACT_VERSION,
            required_features: vec![JOINT_BAYESIAN_ARTIFACT_FEATURE.into()],
            model: JointModelWire::from_model(model),
            identification: transport_identification_to_wire(id),
            options: JointOptionsWire { draws: options.draws, seed: options.seed },
            sources: sources.iter().map(JointSourceWire::from_source).collect(),
            target: JointTargetWire {
                identity: DataIdentityWire::from_identity(&target.identity),
                rows: target.rows,
                covariates: target.covariates.clone(),
            },
            result: JointResultWire::from_fit(&fit),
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
            tag: "joint_bayesian_transport_premises_v1",
            model: &self.model,
            identification: &self.identification,
            options: &self.options,
            sources: self
                .sources
                .iter()
                .map(|s| (s.id.as_str(), s.noise_variance.to_bits()))
                .collect(),
            bounds: RECORDED_BOUNDS,
        };
        crate::digest_hex(IdentityDomain::TransportCertificate, &view)
    }

    /// The data-identity digest the stored observations should carry.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn expected_data_digest(&self) -> Result<String, IoError> {
        let view = DataView {
            tag: "joint_bayesian_transport_data_v1",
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
            if version == JOINT_BAYESIAN_ARTIFACT_VERSION {
                Ok(())
            } else {
                Err(IoError::UnsupportedVersion { version })
            }
        })?;
        let unsupported = JointBayesianArtifactError::UnsupportedSemantics;
        if wire.required_features != [JOINT_BAYESIAN_ARTIFACT_FEATURE] {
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
        limits: &JointBayesianConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(), JointBayesianArtifactError> {
        let exceeded = JointBayesianArtifactError::LimitsExceeded;
        // Every stored count is a count of eight-byte values held in bytes the context admits,
        // so none can exceed the values its byte ceiling can hold.
        let values = antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) / 8;
        let rows: usize = self.sources.iter().map(|s| s.outcome.len()).sum();
        let ids: usize = self
            .sources
            .iter()
            .map(|s| s.identity.datum_ids.len())
            .chain([self.target.identity.datum_ids.len()])
            .chain([&self.model.invariant_prior, &self.model.varying_prior].iter().map(|p| {
                match &p.provenance {
                    PriorProvenanceWire::Declared => 0,
                    PriorProvenanceWire::Bank { consumed, .. } => {
                        consumed.iter().map(|c| c.datum_ids.len()).sum::<usize>()
                    }
                }
            }))
            .sum();
        let priors = [&self.model.invariant_prior, &self.model.varying_prior];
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
        limits: JointBayesianConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, JointTransportFit), IoError> {
        Self::consume_expecting(bytes, &JointBayesianExpectation::default(), limits, ctx)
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
        limits: JointBayesianConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, JointTransportFit), IoError> {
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
        expected: &JointBayesianExpectation,
        limits: JointBayesianConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, JointTransportFit), IoError> {
        let wire = {
            let _lease = admit_wire_bytes(bytes, ctx, || {
                JointBayesianArtifactError::LimitsExceeded("artifact bytes").into()
            })?;
            let wire = Self::decode(bytes)?;
            wire.check_limits(&limits, ctx)?;
            wire
        };
        crate::require_digest(
            &wire.premises_digest,
            wire.expected_premises_digest(),
            std::convert::identity,
            || JointBayesianArtifactError::PremisesMismatch.into(),
        )?;
        crate::require_digest(
            &wire.data_digest,
            wire.expected_data_digest(),
            std::convert::identity,
            || JointBayesianArtifactError::DataIdentityMismatch.into(),
        )?;
        if expected.premises_digest.as_ref().is_some_and(|d| *d != wire.premises_digest) {
            return Err(JointBayesianArtifactError::ExpectationMismatch("premises").into());
        }
        if expected.data_digest.as_ref().is_some_and(|d| *d != wire.data_digest) {
            return Err(JointBayesianArtifactError::ExpectationMismatch("data identity").into());
        }
        let id = transport_identification_from_wire(&wire.identification)?;
        let model = wire.model.to_model();
        let sources: Vec<SourceData> =
            wire.sources.iter().map(JointSourceWire::to_source).collect();
        let target = TargetData {
            identity: wire.target.identity.to_identity(),
            rows: wire.target.rows,
            covariates: wire.target.covariates.clone(),
        };
        let options = JointTransportOptions { draws: wire.options.draws, seed: wire.options.seed };
        let fit = fit_joint_bayesian_transport(&id, &model, &sources, Some(&target), &options, ctx)
            .map_err(|refusal| engine_refusal(&refusal))?;
        let mut replayed = JointResultWire::from_fit(&fit);
        replayed.diagnostics.calibration.clone_from(&wire.calibration);
        if crate::to_cbor(&replayed)? != crate::to_cbor(&wire.result)? {
            return Err(JointBayesianArtifactError::ResultMismatch.into());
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
        expected: &JointBayesianExpectation,
        limits: JointBayesianConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, JointTransportFit), IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_expecting(bytes, expected, limits, ctx)
        })
    }
}

impl JointBayesianArtifactWire {
    /// Produce the unchanged original candidate plus a separately record-bound
    /// measured target-effect scalar. Other posterior quantities remain `not_measured`.
    /// # Errors
    /// Out-of-protocol inputs, original native refusal, or non-attesting evidence.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled JointBayesianTransport route, which runs this kernel function with the same inputs"
    )]
    pub fn build_measured(
        id: &TransportIdentification,
        model: &JointTransportModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(Self, JointTransportFit, crate::measured_inference::MeasuredInference), IoError>
    {
        Self::build_measured_kernel(id, model, sources, target, options, level, ctx)
    }

    #[doc(hidden)]
    pub fn build_measured_kernel(
        id: &TransportIdentification,
        model: &JointTransportModel,
        sources: &[SourceData],
        target: &TargetData,
        options: JointTransportOptions,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(Self, JointTransportFit, crate::measured_inference::MeasuredInference), IoError>
    {
        Self::measured_input_bounds(model, sources, target)?;
        let declaration = JointModelWire::from_model(model);
        let source_wires: Vec<_> = sources.iter().map(JointSourceWire::from_source).collect();
        let target_wire = JointTargetWire {
            identity: DataIdentityWire::from_identity(&target.identity),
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
                degree: None,
            },
            &source_wires,
            &target_wire,
            options.draws,
            level,
        )?;
        #[allow(deprecated)]
        let (wire, fit) = Self::build(id, model, sources, target, options, ctx)?;
        let measured = wire.measured_from_execution(&fit, level)?;
        Ok((wire, fit, measured))
    }
    fn measured_input_bounds(
        model: &JointTransportModel,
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
        fit: &JointTransportFit,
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
                degree: None,
            },
            &self.sources,
            &self.target,
            self.options.draws,
            level,
        )?;
        if fit.diagnostics.sampler
            != antecedent_estimate::joint_bayesian_transport::JOINT_TRANSPORT_SAMPLER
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
            "joint_bayesian",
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
        limits: JointBayesianConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, JointTransportFit, crate::measured_inference::MeasuredInference), IoError>
    {
        if expected.route != "joint_bayesian" {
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
                degree: None,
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
            &JointBayesianExpectation {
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
        limits: JointBayesianConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, JointTransportFit, crate::measured_inference::MeasuredInference), IoError>
    {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_measured(bytes, expected, limits, ctx)
        })
    }
}

// ---------------------------------------------------------------------------
// Source dependence from the evidence ledger.
// ---------------------------------------------------------------------------

/// Fold the pairwise ledger overlap of two groups of sources into one declaration.
///
/// `SharedObservations` anywhere wins (the likelihood would double count), then
/// any pair the ledger cannot compute is `Unknown`; only when every pair is
/// known disjoint is the result `IndependentSamples`. Independence is never
/// inferred from absence.
fn fold_pair_overlap(
    ledger: &EvidenceLedger,
    pairs: impl Iterator<Item = (SourceId, SourceId)>,
) -> Result<SourceDependence, IoError> {
    let mut result = SourceDependence::IndependentSamples;
    for (a, b) in pairs {
        match ledger.overlap(a, b).map_err(|error| IoError::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: format!("joint_bayesian_transport.source_dependence: {error}"),
        })? {
            Overlap::Independent => {}
            Overlap::SharedObservations { .. } => return Ok(SourceDependence::OverlappingUnits),
            _ => result = SourceDependence::Unknown,
        }
    }
    Ok(result)
}

/// Derive the dependence between the source trials (and the target sample)
/// of a joint Bayesian transport model from an evidence ledger.
///
/// Pass the ledger source behind every source trial and the target sample.
/// Every pair must be known disjoint for [`SourceDependence::IndependentSamples`];
/// sources sharing observations give `OverlappingUnits`, and any pair whose
/// observations the ledger cannot compute gives `Unknown`. The estimator
/// refuses the latter two, so a hand-declared independence is not needed.
///
/// # Errors
/// `invalid_argument` when no source is given or a source is not in the ledger.
pub fn source_dependence_from_ledger(
    ledger: &EvidenceLedger,
    sources: &[SourceId],
) -> Result<SourceDependence, IoError> {
    if sources.is_empty() {
        return Err(IoError::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: "joint_bayesian_transport.source_dependence: no sources bound".to_owned(),
        });
    }
    let pairs = sources
        .iter()
        .enumerate()
        .flat_map(|(i, &a)| sources[i + 1..].iter().map(move |&b| (a, b)));
    fold_pair_overlap(ledger, pairs)
}

/// Derive whether the observations a prior bank consumed overlap the
/// observations of the likelihood sources, from an evidence ledger.
///
/// `IndependentSamples` means every prior-bank source is known disjoint from
/// every likelihood source; otherwise `OverlappingUnits` or `Unknown`, exactly
/// as [`source_dependence_from_ledger`]. A prior bank whose consumed data the
/// ledger cannot compute is therefore never reported independent.
///
/// # Errors
/// `invalid_argument` when either group is empty or a source is not in the ledger.
pub fn prior_data_overlap_from_ledger(
    ledger: &EvidenceLedger,
    prior_sources: &[SourceId],
    likelihood_sources: &[SourceId],
) -> Result<SourceDependence, IoError> {
    if prior_sources.is_empty() || likelihood_sources.is_empty() {
        return Err(IoError::Refused {
            code: antecedent_core::reason_code!("invalid_argument"),
            message: "joint_bayesian_transport.source_dependence: prior and likelihood sources \
                      must both be bound"
                .to_owned(),
        });
    }
    let pairs = prior_sources.iter().flat_map(|&a| likelihood_sources.iter().map(move |&b| (a, b)));
    fold_pair_overlap(ledger, pairs)
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "joint_bayesian_transport";

#[cfg(test)]
mod shared_refusal_tests {
    use super::{IoError, JointTransportRefusal, engine_refusal};
    use antecedent_estimate::joint_bayesian_transport::FailedFitDiagnostics;

    #[test]
    fn temporal_and_scenario_refusals_keep_their_parts() {
        use antecedent_identify::sid::scenarios::ScenarioSetRefusal;
        use antecedent_identify::sid::temporal_sequence::TemporalRefusal;

        let temporal = TemporalRefusal { code: "code", detail: "detail", message: "x:\ny".into() };
        let scenario =
            ScenarioSetRefusal { code: "code", detail: "detail", message: "x:\ny".into() };
        for error in [
            crate::temporal_transport_artifact::temporal_refusal(temporal),
            crate::transport_scenario_artifact::scenario_refusal(scenario),
        ] {
            match error {
                IoError::Refused { code, message } => {
                    assert_eq!(code, "code");
                    assert_eq!(message, "detail: x:\ny");
                }
                other => panic!("unexpected error: {other:?}"),
            }
        }
    }

    #[test]
    fn transport_refusal_preserves_code_and_detail_message() {
        let refusal = JointTransportRefusal {
            code: "test_code",
            detail: "test.detail",
            message: "message: with\nnewline".into(),
            failure: FailedFitDiagnostics::default(),
        };
        match engine_refusal(&refusal) {
            IoError::Refused { code, message } => {
                assert_eq!(code, "test_code");
                assert_eq!(message, "test.detail: message: with\nnewline");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn joint_bayesian_transport_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            JointBayesianArtifactWire::consume_expecting(
                support::bytes(),
                &JointBayesianExpectation::default(),
                JointBayesianConsumeLimits::default(),
                &ctx,
            ),
            JointBayesianArtifactWire::consume_expecting_retained(
                support::bytes(),
                &JointBayesianExpectation::default(),
                JointBayesianConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            JointBayesianArtifactWire::consume_expecting_retained(
                support::bytes(),
                &JointBayesianExpectation::default(),
                JointBayesianConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            JointBayesianArtifactWire::consume_measured(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                JointBayesianConsumeLimits::default(),
                &ctx,
            ),
            JointBayesianArtifactWire::consume_measured_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                JointBayesianConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            JointBayesianArtifactWire::consume_measured_expecting(
                support::bytes(),
                &crate::retained_test_support::measured_expectation(),
                JointBayesianConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            JointBayesianArtifactWire::consume_with_limits(
                support::bytes(),
                JointBayesianConsumeLimits::default(),
                &ctx,
            ),
            JointBayesianArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                JointBayesianConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            JointBayesianArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                JointBayesianConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            JointBayesianArtifactWire::decode(support::bytes()),
            JointBayesianArtifactWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            JointBayesianArtifactWire::decode_expecting(support::bytes(), &support::other()),
        );
    }
}
