//! Independent point-result artifacts for the smoothed dose-response transport grid.
//!
//! Format version 1 of the artifact (`checked_smoothed_dose_transport_v1`).
//! A consumer never fits a learner or resamples. Before any replay work it refuses a
//! stored enforced bound that is looser than this build's (a lower replicate floor, a node
//! count this build does not offer or a larger workspace cap; an equal or tighter stored
//! bound is accepted, so a v1 artifact stays readable after a future build raises a cap), a
//! request whose node count the stored bounds do not offer, a request above its own row and
//! covariate limits, and a replay workspace estimate above its memory limit (the
//! mandatory 512 MiB cap, lowered by the consumer's own limit or context hard memory
//! limit). It then re-derives the transport certificate from the stored graph and smoothed-dose
//! query and requires the stored certificate record to match; re-validates the request
//! (bounds, known density, dose support, local support) exactly as the producer did;
//! recomputes the shared fold assignment from the stored rows; checks every stored fold
//! model's shape and provenance against the learner specs; and then **re-predicts every
//! nuisance from the stored portable fold models, re-integrates every quadrature and
//! replays the point, the quadrature errors, the smoothing-bias diagnostic, the local
//! support, the held-out diagnostics, the overlap and the post-fit refusals bit for bit**.
//! The consumer's cancellation token is polled before every quadrature chunk of the
//! replay.
//!
//! # What replay does and does not establish
//!
//! Replay establishes that the stored point is exactly what the stored fold models,
//! rows and premises produce, including the quadrature. It uses the same evaluator as
//! the producer, so it is an integrity replay, not an independent check of the
//! evaluator; the evaluator's correctness is established by the known-truth,
//! exact-integration and misspecification fixtures. It does **not** replay the fits: a
//! stored model is producer evidence that a model of that spec was fitted on the other
//! folds, which cannot be verified without refitting. A forger who replaces a fold
//! model, recomputes everything it implies and re-digests produces an artifact that
//! consumes. The digests are integrity checks against accidental or partial edits, not
//! authentication. Provider versions are not compared with the consuming build's.
//!
//! Some stored premises do not enter the replayed point, so a re-sealed edit of them
//! consumes: the master **seed** (the fold assignment is deterministic in the source
//! flags; the seed reaches only the fits, which are not replayed), the **sampling design**
//! (it only groups the bootstrap, which is not replayed) and the support **thresholds**
//! (`min_local_ess`, `min_distinct_doses`, `min_dose_density`, `min_membership_probability`):
//! these are re-validated against the stored rows, so a re-sealed threshold the rows fail
//! is refused, but one they still pass consumes. The premises digest binds them all
//! against unsealed edits only. The smoothing-bias diagnostic is replayed from the fitted
//! curve and so is only as good as the fit (zero for a fit linear in the dose).
//!
//! The verified identity is three digests: premises (graph, selections, smoothed-dose
//! query, certificate, options, seed, fold scheme, frozen bounds, feature schema,
//! sampling design, variable names), data (rows, doses, known densities) and evidence
//! (the whole executed result, fold models included). The interval route is not supported
//! (`not_supported`), so the format has no interval field; the stored status is
//! re-derived.
use crate::{IoError, admg_from_wire, admg_to_wire, wire::AdmgWire};
use antecedent_core::{ExecutionContext, IdentityDomain, SmoothedDoseTransportQuery, VariableId};
use antecedent_estimate::smoothed_dose::{
    SMOOTHED_DOSE_BOUNDS, SmoothedDoseBounds, evaluate_smoothed_dose_models,
    parse_smoothing_kernel, smoothed_dose_fold_assignment, smoothed_dose_fold_scheme,
    smoothed_dose_memory_cap, smoothed_dose_workspace_bytes,
};
use antecedent_estimate::{
    EstimationError, SmoothedDoseEstimate, SmoothedDoseInput, SmoothedDoseOptions,
    SmoothedDoseUncertainty, validate_smoothed_dose,
};
use antecedent_identify::{TransportIdentification, TransportIdentifier};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The artifact format this reader writes and accepts.
pub const SMOOTHED_DOSE_ARTIFACT_VERSION: u32 = 1;
/// The feature marker of the accepted format.
pub const SMOOTHED_DOSE_ARTIFACT_FEATURE: &str = "checked_smoothed_dose_transport_v1";

use crate::learned_continuous_artifact::CertificateRecord;

pub use antecedent_io_core::transport_errors::SmoothedDoseArtifactError;
/// Bounds a consumer imposes on a replay. Nothing the artifact stores raises them.
#[derive(Clone, Copy, Debug)]
pub struct SmoothedDoseConsumeLimits {
    /// Most rows (trial plus target) an artifact may carry.
    pub max_rows: usize,
    /// Most covariates an artifact may carry.
    pub max_features: usize,
    /// Largest replay workspace estimate accepted, in bytes; the mandatory
    /// `SMOOTHED_DOSE_MAX_WORKSPACE_BYTES` cap and the context's hard memory limit lower it
    /// further, never raise it.
    pub max_memory_bytes: u64,
}

impl Default for SmoothedDoseConsumeLimits {
    fn default() -> Self {
        Self {
            max_rows: SMOOTHED_DOSE_BOUNDS.max_rows,
            max_features: SMOOTHED_DOSE_BOUNDS.max_features,
            max_memory_bytes: SMOOTHED_DOSE_BOUNDS.max_workspace_bytes,
        }
    }
}

/// The smoothed-dose query in stable wire form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmoothedDoseQueryWire {
    /// Outcome coordinate.
    pub outcome: u32,
    /// Dose coordinate.
    pub dose: u32,
    /// Source population key.
    pub source_population: String,
    /// Target population key.
    pub target_population: String,
    /// Grid doses in declared order.
    pub grid: Vec<f64>,
    /// Bandwidth.
    pub bandwidth: f64,
    /// Kernel name.
    pub kernel: String,
    /// Declared dose support `(lo, hi)`.
    pub dose_support: (f64, f64),
    /// Density provenance.
    pub density_provenance: String,
}

impl SmoothedDoseQueryWire {
    /// The wire form of a query. Dose-grid and support values retain their
    /// IEEE-754 representations, including the sign of zero.
    #[must_use]
    pub fn from_query(query: &SmoothedDoseTransportQuery) -> Self {
        Self {
            outcome: query.outcome.raw(),
            dose: query.dose.raw(),
            source_population: query.source_population.to_string(),
            target_population: query.target_population.to_string(),
            grid: query.grid.to_vec(),
            bandwidth: query.bandwidth,
            kernel: query.kernel.name().into(),
            dose_support: query.dose_support,
            density_provenance: query.density_provenance.to_string(),
        }
    }

    /// The query this wire encodes.
    ///
    /// # Errors
    /// An unsupported kernel (`dose_response.kernel_not_supported`).
    pub fn to_query(&self) -> Result<SmoothedDoseTransportQuery, EstimationError> {
        Ok(SmoothedDoseTransportQuery {
            outcome: VariableId::from_raw(self.outcome),
            dose: VariableId::from_raw(self.dose),
            source_population: Arc::from(self.source_population.as_str()),
            target_population: Arc::from(self.target_population.as_str()),
            grid: Arc::from(self.grid.as_slice()),
            bandwidth: self.bandwidth,
            kernel: parse_smoothing_kernel(&self.kernel)?,
            dose_support: self.dose_support,
            density_provenance: Arc::from(self.density_provenance.as_str()),
        })
    }
}

/// Everything a public producer stores: premises, rows, point, models and bookkeeping.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmoothedDoseArtifactWire {
    /// [`SMOOTHED_DOSE_ARTIFACT_VERSION`].
    pub version: u32,
    /// Required semantics; unknown entries prevent scientific acceptance.
    pub required_features: Vec<String>,
    /// Original static graph coordinates.
    pub graph: AdmgWire,
    /// Variables whose mechanisms differ.
    pub selections: Vec<u32>,
    /// The smoothed-dose query (grid, bandwidth, kernel, support, provenance).
    pub query: SmoothedDoseQueryWire,
    /// Name of every graph coordinate, bound into the verified identity.
    pub variable_names: Vec<String>,
    /// The certificate this execution ran under.
    pub certificate: CertificateRecord,
    /// Rows and the sampling design.
    pub input: SmoothedDoseInput,
    /// Learners, basis, folds, quadrature, thresholds and the bootstrap request.
    pub options: SmoothedDoseOptions,
    /// The frozen bounds the producer ran under.
    pub bounds: SmoothedDoseBounds,
    /// Master seed of the execution.
    pub seed: u64,
    /// Grid, fold models, provenance, diagnostics and interval status.
    pub result: SmoothedDoseEstimate,
    /// Digest of the canonical premises.
    pub premises_digest: String,
    /// Digest of the rows.
    pub data_digest: String,
    /// Digest of the executed result.
    pub evidence_digest: String,
}

/// Everything a public producer hands to [`SmoothedDoseArtifactWire::checked`].
pub struct SmoothedDoseArtifactInput<'a> {
    /// The static graph.
    pub graph: &'a antecedent_graph::Admg,
    /// Selection targets of the diagram.
    pub selections: Vec<u32>,
    /// The smoothed-dose query.
    pub query: &'a SmoothedDoseTransportQuery,
    /// Name of every graph coordinate; empty when the caller binds none.
    pub variable_names: &'a [String],
    /// The identification the estimate ran under.
    pub identification: &'a TransportIdentification,
    /// Rows and sampling design.
    pub input: &'a SmoothedDoseInput,
    /// Request options.
    pub options: &'a SmoothedDoseOptions,
    /// Master seed.
    pub seed: u64,
    /// The executed estimate.
    pub result: &'a SmoothedDoseEstimate,
    /// The producer's context: its cancellation and memory limit govern the
    /// self-verification replay.
    pub ctx: &'a ExecutionContext,
}

#[derive(Serialize)]
struct PremisesView<'a> {
    tag: &'static str,
    graph: AdmgWire,
    selections: &'a [u32],
    query: &'a SmoothedDoseQueryWire,
    certificate: &'a CertificateRecord,
    options: &'a SmoothedDoseOptions,
    bounds: &'a SmoothedDoseBounds,
    seed: u64,
    fold_scheme: &'a str,
    features: &'a [u32],
    sampling: antecedent_estimate::TrialSampling,
    variable_names: &'a [String],
    /// The Newey-West lag; absent without one, so plain premises keep their digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    serial_lag: Option<u32>,
}

#[derive(Serialize)]
struct DataView<'a> {
    tag: &'static str,
    covariates: &'a [Vec<f64>],
    outcome: &'a [f64],
    dose: &'a [f64],
    dose_density: &'a [f64],
    source: &'a [bool],
    /// Declared sampling weights and clusters; absent without them, so plain rows keep their digest.
    #[serde(skip_serializing_if = "Option::is_none")]
    sampling_weights: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cluster: Option<&'a [u32]>,
}

#[derive(Serialize)]
struct EvidenceView<'a> {
    tag: &'static str,
    result: &'a SmoothedDoseEstimate,
}

/// A verified replay: the wire plus the independently rebuilt identification.
pub struct ConsumedSmoothedDose {
    /// The decoded, verified artifact.
    pub wire: SmoothedDoseArtifactWire,
    /// The identification re-derived from the stored graph and query.
    pub identification: TransportIdentification,
}

type Refusal = SmoothedDoseArtifactError;

fn replay_refusal(error: EstimationError) -> Refusal {
    match error {
        EstimationError::Refused { code, message } => {
            Refusal::ReplayRefused { code, message: message.into_string() }
        }
        other => Refusal::InvalidRequest(other.to_string()),
    }
}

/// Inspect only the model-owned decode boundary after ordinary decoding has
/// failed. Checked predictor deserialization remains the single numerical-map
/// validator; codec error text is never used to infer scientific refusal kinds.
fn malformed_fold_model(bytes: &[u8]) -> bool {
    fn field<'a>(value: &'a ciborium::Value, name: &str) -> Option<&'a ciborium::Value> {
        let ciborium::Value::Map(fields) = value else { return None };
        let mut matching = fields.iter().filter_map(|(key, value)| {
            matches!(key, ciborium::Value::Text(key) if key == name).then_some(value)
        });
        let value = matching.next()?;
        // Duplicate keys are a codec failure, not a valid semantic boundary.
        matching.next().is_none().then_some(value)
    }

    let Ok(value) = crate::from_cbor::<ciborium::Value>(bytes) else { return false };
    if field(&value, "version").and_then(|v| v.deserialized::<u32>().ok())
        != Some(SMOOTHED_DOSE_ARTIFACT_VERSION)
    {
        return false;
    }
    let Some(models) = field(&value, "result").and_then(|result| field(result, "models")) else {
        return false;
    };
    ["outcome", "membership"].into_iter().any(|role| {
        let Some(ciborium::Value::Array(models)) = field(models, role) else { return false };
        models
            .iter()
            .any(|model| model.deserialized::<antecedent_learn::PortablePredictor>().is_err())
    })
}

impl SmoothedDoseArtifactWire {
    /// Build an artifact from checked premises and an executed estimate, then verify it.
    ///
    /// # Errors
    /// The premises do not encode, or the estimate does not verify against them.
    pub fn checked(input: SmoothedDoseArtifactInput<'_>) -> Result<Self, IoError> {
        let certificate = CertificateRecord::from_identification(input.identification)
            .map_err(|message| IoError::from(Refusal::ProofMismatch(message)))?;
        let mut wire = Self {
            version: SMOOTHED_DOSE_ARTIFACT_VERSION,
            required_features: vec![SMOOTHED_DOSE_ARTIFACT_FEATURE.into()],
            graph: admg_to_wire(input.graph)?,
            selections: input.selections,
            query: SmoothedDoseQueryWire::from_query(input.query),
            variable_names: input.variable_names.to_vec(),
            certificate,
            input: input.input.clone(),
            options: input.options.clone(),
            bounds: SMOOTHED_DOSE_BOUNDS,
            seed: input.seed,
            result: input.result.clone(),
            premises_digest: String::new(),
            data_digest: String::new(),
            evidence_digest: String::new(),
        };
        wire.premises_digest = wire.expected_premises_digest()?;
        wire.data_digest = wire.expected_data_digest()?;
        wire.evidence_digest = wire.expected_evidence_digest()?;
        wire.verify(SmoothedDoseConsumeLimits::default(), input.ctx)?;
        Ok(wire)
    }

    /// The premises digest this artifact's stored premises hash to.
    ///
    /// # Errors
    /// Canonical encoding failure.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        let mut graph = self.graph.clone();
        graph.directed =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.directed));
        graph.bidirected =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.bidirected));
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &PremisesView {
                tag: "smoothed_dose_transport_premises_v1",
                graph,
                selections: &self.selections,
                query: &self.query,
                certificate: &self.certificate,
                options: &self.options,
                bounds: &self.bounds,
                seed: self.seed,
                fold_scheme: smoothed_dose_fold_scheme(&self.input),
                features: &self.input.features,
                sampling: self.input.sampling,
                variable_names: &self.variable_names,
                serial_lag: self.input.serial_lag,
            },
        )
    }

    /// The data digest the stored rows hash to.
    ///
    /// # Errors
    /// Canonical encoding failure.
    pub fn expected_data_digest(&self) -> Result<String, IoError> {
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &DataView {
                tag: "smoothed_dose_transport_data_v1",
                covariates: &self.input.covariates,
                outcome: &self.input.outcome,
                dose: &self.input.dose,
                dose_density: &self.input.dose_density,
                source: &self.input.source,
                sampling_weights: self.input.sampling_weights.as_deref(),
                cluster: self.input.cluster.as_deref(),
            },
        )
    }

    /// The evidence digest the stored result hashes to.
    ///
    /// # Errors
    /// Canonical encoding failure.
    pub fn expected_evidence_digest(&self) -> Result<String, IoError> {
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &EvidenceView { tag: "smoothed_dose_transport_evidence_v1", result: &self.result },
        )
    }

    /// Scientific execution identity.
    ///
    /// # Errors
    /// Canonical encoding failure.
    pub fn identity(&self) -> Result<String, IoError> {
        crate::digest_hex(IdentityDomain::LearnedTrial, self)
    }

    /// [`Refusal::NamesMismatch`] unless the stored source and target
    /// population keys are `source` and `target`.
    ///
    /// The rows carry no population name, so a relabelled population is a
    /// premise only: the premises digest binds it against unsealed edits, but
    /// an artifact re-sealed under another label replays. A consumer that knows
    /// which populations it expects checks them here, exactly as it checks the
    /// variable names with [`Self::check_variable_names`].
    ///
    /// # Errors
    /// The stored populations are not the caller's.
    pub fn check_population_names(&self, source: &str, target: &str) -> Result<(), Refusal> {
        if self.query.source_population == source && self.query.target_population == target {
            Ok(())
        } else {
            Err(Refusal::NamesMismatch)
        }
    }

    /// [`Refusal::NamesMismatch`] unless `names` equals the stored variable names.
    ///
    /// # Errors
    /// The caller's names are not the names the artifact was built under.
    pub fn check_variable_names(&self, names: &[String]) -> Result<(), Refusal> {
        if self.variable_names == names { Ok(()) } else { Err(Refusal::NamesMismatch) }
    }

    /// Encode without verifying; a consumer verifies on decode.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self)
    }

    /// Decode, refusing any other version before the payload is interpreted.
    ///
    /// # Errors
    /// [`IoError::UnsupportedVersion`], or a decoding failure (an artifact carrying an
    /// interval field fails here). Invalid embedded fold predictors retain the
    /// typed [`Refusal::ProvenanceMismatch`] classification.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        Self::decode_with_model_refusal(bytes, SMOOTHED_DOSE_BOUNDS.max_workspace_bytes)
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
        antecedent_io_core::load_expecting(bytes, retained, Self::decode)
    }

    fn decode_with_model_refusal(bytes: &[u8], max_reparse_bytes: u64) -> Result<Self, IoError> {
        match crate::decode_with_version(bytes, |version| {
            if version == SMOOTHED_DOSE_ARTIFACT_VERSION {
                Ok(())
            } else {
                Err(IoError::UnsupportedVersion { version })
            }
        }) {
            Err(IoError::Cbor(_))
                if u64::try_from(bytes.len()).is_ok_and(|size| size <= max_reparse_bytes)
                    && malformed_fold_model(bytes) =>
            {
                // Predictor invariants are enforced during serde, before verify
                // can classify their violation. Keep the family's semantic error
                // at its consumption boundary without accepting an invalid model.
                Err(Refusal::ProvenanceMismatch.into())
            }
            result => result,
        }
    }

    /// Decode and independently verify without fitting or resampling, under the caller's
    /// limits, cancellation token and hard memory limit.
    ///
    /// # Errors
    /// Any decoding or verification failure; cancellation during the replay is
    /// `ReplayRefused` with `transport_budget_cancel`.
    pub fn consume(
        bytes: &[u8],
        limits: SmoothedDoseConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedSmoothedDose, IoError> {
        let reparse_cap = limits.max_memory_bytes.min(smoothed_dose_memory_cap(ctx));
        let wire = Self::decode_with_model_refusal(bytes, reparse_cap)?;
        let identification = wire.verify(limits, ctx)?;
        Ok(ConsumedSmoothedDose { wire, identification })
    }

    /// [`Self::consume`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        limits: SmoothedDoseConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<ConsumedSmoothedDose, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, limits, ctx)
        })
    }

    /// The estimated workspace of replaying this artifact under `ctx`'s thread budget
    /// (evaluation only, no fits); `None` on overflow.
    #[must_use]
    pub fn replay_workspace_bytes(&self, ctx: &ExecutionContext) -> Option<u64> {
        smoothed_dose_workspace_bytes(self.query.grid.len(), &self.input, &self.options, ctx, false)
    }

    /// A stored bound looser than this build's compiled bound, named; `None` when every
    /// stored bound is equal to or tighter than the compiled one.
    fn looser_stored_bound(&self) -> Option<&'static str> {
        let (stored, own) = (&self.bounds, &SMOOTHED_DOSE_BOUNDS);
        // The size bounds (grid, folds, replicates, rows, covariates, degree, knots) are the
        // producer's measured envelope, recorded in the premises and not enforced: a request
        // is bounded by the replay workspace estimate. The node set, the replicate floor and
        // the workspace cap are enforced.
        [
            (
                stored.quadrature_nodes.iter().any(|q| !own.quadrature_nodes.contains(q)),
                "stored bound quadrature_nodes offers a node count this build does not",
            ),
            (
                stored.min_bootstrap < own.min_bootstrap,
                "stored bound min_bootstrap is below this build's floor",
            ),
            (
                stored.max_workspace_bytes > own.max_workspace_bytes,
                "stored bound max_workspace_bytes exceeds this build's",
            ),
        ]
        .into_iter()
        .find_map(|(looser, name)| looser.then_some(name))
    }

    /// Everything that is checked before any replay work: the format, the consumer's
    /// own limits, the stored bounds against the compiled ones and the stored shapes.
    fn check_shape(&self, limits: &SmoothedDoseConsumeLimits) -> Result<(), Refusal> {
        if self.required_features != [SMOOTHED_DOSE_ARTIFACT_FEATURE] {
            return Err(Refusal::UnsupportedSemantics("required feature set"));
        }
        let n = self.input.source.len();
        if n > limits.max_rows {
            return Err(Refusal::LimitsExceeded("row count"));
        }
        if self.input.features.len() > limits.max_features {
            return Err(Refusal::LimitsExceeded("feature count"));
        }
        if let Some(bound) = self.looser_stored_bound() {
            return Err(Refusal::LimitsExceeded(bound));
        }
        let o = &self.options;
        let b = &self.bounds;
        if !b.quadrature_nodes.contains(&o.quadrature_nodes) {
            return Err(Refusal::LimitsExceeded("request above the stored frozen bounds"));
        }
        let r = &self.result;
        if r.folds.assignment.len() != n
            || r.grid.len() != self.query.grid.len()
            || r.models.outcome.len() != o.folds
            || r.models.membership.len() != o.folds
            || r.provenance.len() != 2 * o.folds
        {
            return Err(Refusal::UnsupportedSemantics("result shape"));
        }
        Ok(())
    }

    /// Every fold model names its stored spec, matches its role's design width and is
    /// consistent within its role; the recorded provenance is the models' own.
    fn check_provenance(&self) -> Result<(), Refusal> {
        let o = &self.options;
        let r = &self.result;
        let widths = [self.input.features.len() + 1, o.basis.width(self.input.features.len())];
        let roles = [
            (&r.models.membership, o.membership, widths[0]),
            (&r.models.outcome, o.outcome, widths[1]),
        ];
        let recorded: Vec<_> = r
            .models
            .membership
            .iter()
            .chain(&r.models.outcome)
            .map(|m| m.provenance.clone())
            .collect();
        if recorded != r.provenance {
            return Err(Refusal::ProvenanceMismatch);
        }
        for (models, spec, width) in roles {
            let first = &models[0].provenance;
            for model in models {
                let p = &model.provenance;
                if model.columns != width
                    || model.validate().is_err()
                    || p.implementation.is_empty()
                    || p.version.is_empty()
                    || p != first
                {
                    return Err(Refusal::ProvenanceMismatch);
                }
            }
            // `auto` resolves to a data-dependent learner; every other spec names itself.
            if !matches!(spec, antecedent_estimate::LearnerSpec::Auto) && first.spec != spec.name()
            {
                return Err(Refusal::ProvenanceMismatch);
            }
        }
        Ok(())
    }

    /// Verify every stored claim against a replay from the stored models, under the
    /// caller's limits, cancellation token and hard memory limit.
    ///
    /// # Errors
    /// The first failing check, as a typed [`SmoothedDoseArtifactError`].
    pub fn verify(
        &self,
        limits: SmoothedDoseConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<TransportIdentification, IoError> {
        if self.version != SMOOTHED_DOSE_ARTIFACT_VERSION {
            return Err(IoError::UnsupportedVersion { version: self.version });
        }
        self.check_shape(&limits)?;
        // The replay workspace is refused before anything is allocated for it.
        let cap = smoothed_dose_memory_cap(ctx).min(limits.max_memory_bytes);
        if self.replay_workspace_bytes(ctx).is_none_or(|bytes| bytes > cap) {
            return Err(Refusal::LimitsExceeded("replay workspace above the memory limit").into());
        }
        crate::require_digest(
            &self.premises_digest,
            self.expected_premises_digest(),
            std::convert::identity,
            || Refusal::PremisesMismatch.into(),
        )?;
        crate::require_digest(
            &self.data_digest,
            self.expected_data_digest(),
            std::convert::identity,
            || Refusal::DataIdentityMismatch.into(),
        )?;
        crate::require_digest(
            &self.evidence_digest,
            self.expected_evidence_digest(),
            std::convert::identity,
            || Refusal::EvidenceMismatch.into(),
        )?;
        let graph = admg_from_wire(&self.graph)?;
        let diagram = antecedent_graph::SelectionDiagram::try_new(
            graph,
            self.selections.iter().map(|v| VariableId::from_raw(*v)).collect::<Vec<_>>(),
        )
        .map_err(|e| Refusal::InvalidRequest(e.to_string()))?;
        let query = self.query.to_query().map_err(replay_refusal)?;
        query.validate().map_err(|e| Refusal::InvalidRequest(e.to_string()))?;
        let id = TransportIdentifier::new()
            .identify(&diagram, &query.transport_query())
            .map_err(|e| Refusal::ProofMismatch(e.to_string()))?;
        match CertificateRecord::from_identification(&id) {
            Ok(record) if record == self.certificate => {}
            Ok(_) => return Err(Refusal::ProofMismatch("stored certificate differs".into()).into()),
            Err(message) => return Err(Refusal::ProofMismatch(message).into()),
        }
        validate_smoothed_dose(&id, &query, &self.input, &self.options).map_err(replay_refusal)?;
        let r = &self.result;
        if r.folds.count != self.options.folds
            || r.folds.scheme != smoothed_dose_fold_scheme(&self.input)
            || r.folds.assignment != smoothed_dose_fold_assignment(&self.input, self.options.folds)
        {
            return Err(Refusal::FoldMismatch.into());
        }
        self.check_provenance()?;
        let mut replay_ctx = ExecutionContext::production_default(self.seed);
        replay_ctx.parallelism = ctx.parallelism;
        replay_ctx.set_memory_limit(ctx.memory_limit_bytes());
        replay_ctx.cancellation = ctx.cancellation.clone();
        let replay = evaluate_smoothed_dose_models(
            &query,
            &self.input,
            &self.options,
            &r.folds.assignment,
            &r.models,
            &replay_ctx,
        )
        .map_err(replay_refusal)?;
        for (stored, replayed) in r.grid.iter().zip(&replay.grid) {
            if stored.dose.to_bits() != replayed.dose.to_bits()
                || stored.estimate.to_bits() != replayed.estimate.to_bits()
                || stored.plug_in.to_bits() != replayed.plug_in.to_bits()
                || stored.augmentation.to_bits() != replayed.augmentation.to_bits()
                || stored.row_scores != replayed.row_scores
                || !stored.estimate.is_finite()
            {
                return Err(Refusal::PointMismatch.into());
            }
            if stored.quadrature != replayed.quadrature {
                return Err(Refusal::QuadratureMismatch.into());
            }
            if stored.smoothing_bias != replayed.smoothing_bias {
                return Err(Refusal::SmoothingBiasMismatch.into());
            }
            if stored.support != replayed.support
                || stored.influence_se_diagnostic.to_bits()
                    != replayed.influence_se_diagnostic.to_bits()
            {
                return Err(Refusal::SupportMismatch.into());
            }
        }
        if replay.diagnostics != r.diagnostics {
            return Err(Refusal::DiagnosticsMismatch.into());
        }
        if replay.overlap != r.overlap {
            return Err(Refusal::OverlapMismatch.into());
        }
        if r.uncertainty != SmoothedDoseUncertainty::for_request(self.options.bootstrap) {
            return Err(
                Refusal::UncertaintyMismatch("status is not the closed-route status").into()
            );
        }
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothed_query_wire_retains_single_zero_and_support_bits() {
        for zero in [-0.0_f64, 0.0_f64] {
            let query = SmoothedDoseTransportQuery {
                outcome: VariableId::from_raw(0),
                dose: VariableId::from_raw(1),
                source_population: Arc::from("trial"),
                target_population: Arc::from("target"),
                grid: Arc::from([zero]),
                bandwidth: 1.0,
                kernel: antecedent_core::SmoothingKernel::Epanechnikov,
                dose_support: (zero, 1.0),
                density_provenance: Arc::from("known"),
            };
            query.validate().unwrap();
            let wire = SmoothedDoseQueryWire::from_query(&query);
            let decoded: SmoothedDoseQueryWire =
                crate::from_cbor(&crate::to_cbor(&wire).unwrap()).unwrap();
            let back = decoded.to_query().unwrap();
            back.validate().unwrap();
            assert_eq!(back.grid[0].to_bits(), zero.to_bits());
            assert_eq!(back.dose_support.0.to_bits(), zero.to_bits());
        }
    }

    #[test]
    fn the_bounds_are_the_recorded_ones() {
        let b = SMOOTHED_DOSE_BOUNDS;
        assert_eq!(
            (b.max_grid, b.quadrature_nodes, b.max_folds, b.min_bootstrap, b.max_bootstrap),
            (16, [16, 32], 20, 2, 2000)
        );
        assert_eq!(
            (b.max_rows, b.max_features, b.max_basis_degree, b.max_knots),
            (200_000, 256, 3, 8)
        );
        assert_eq!(b.max_workspace_bytes, 512 * 1024 * 1024);
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn smoothed_dose_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            SmoothedDoseArtifactWire::consume(
                support::BYTES,
                SmoothedDoseConsumeLimits::default(),
                &ctx,
            ),
            SmoothedDoseArtifactWire::consume_expecting(
                support::BYTES,
                SmoothedDoseConsumeLimits::default(),
                &ctx,
                &support::matching(),
            ),
            SmoothedDoseArtifactWire::consume_expecting(
                support::BYTES,
                SmoothedDoseConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            SmoothedDoseArtifactWire::decode(support::BYTES),
            SmoothedDoseArtifactWire::decode_expecting(support::BYTES, &support::matching()),
            SmoothedDoseArtifactWire::decode_expecting(support::BYTES, &support::other()),
        );
    }
}
