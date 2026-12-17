//! Checked adapter from `PriorCatalog` posterior sources to a future candidate-signal
//! likelihood.
//!
//! A historical posterior is a belief about the decision state; it is not a
//! distribution of what a future study will observe. This adapter pairs the compatible
//! prior sources, after their source-to-target maps, transport policy, weights, prior
//! strength and conflict shrinkage, with an explicit candidate signal family or
//! provider, and returns the [`DecisionPrior`] and [`SignalProvider`] the preposterior
//! analysis consumes. A coefficient prior or a structural unlock list alone is refused,
//! as is any incompatible artifact or any observation shared between a prior source
//! and the candidate study (or between two prior sources).
//!
//! Independent sources are combined as a linear opinion pool (a weighted mixture of
//! the sources' target-coordinate draws), not as a product of likelihoods. Pooling
//! never sharpens beyond the sources, so it is conservative when the sources are
//! genuinely independent evidence.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use antecedent_contract::ExternalRefusal;
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, Overlap, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_core::is_blank;
use antecedent_io_core::{CompatibilityReport, PriorCatalog, TargetDesign};

use crate::evsi::observation_id;
use crate::preposterior::DecisionPrior;
use crate::signal::{
    NativeBinomialSignal, NativeGaussianMeanSignal, RefusalBuilder, SignalProvider,
};

/// Largest number of equally weighted draws the adapter produces.
pub(crate) const MAX_PRIOR_RESOLUTION: usize = 1_000_000;

/// Native future-signal family the candidate study follows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NativeSignalFamily {
    /// Gaussian sample mean with known single-observation variance.
    GaussianMean {
        /// Variance `σ²` of one observation.
        noise_variance: f64,
    },
    /// Successes in Bernoulli trials whose probability is the decision state.
    Binomial,
}

/// What the caller supplies as the candidate's future signal.
#[derive(Clone)]
pub enum CandidateSignalSource {
    /// A native signal family.
    Native(NativeSignalFamily),
    /// An exact-request provider (for example an external signal).
    Provider(Arc<dyn SignalProvider>),
    /// Only a coefficient prior; not a signal distribution, always refused.
    CoefficientPriorOnly,
    /// Only a structural unlock list; not a signal distribution, always refused.
    UnlockListOnly(Vec<String>),
}

/// Map from a source posterior draw to the target decision-state coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SourceToTarget {
    /// The source quantity is the target quantity.
    Identity,
    /// `target = intercept + slope · source` with a nonzero finite slope.
    Affine {
        /// Intercept.
        intercept: f64,
        /// Slope.
        slope: f64,
    },
}

impl SourceToTarget {
    fn apply(self, value: f64) -> f64 {
        match self {
            Self::Identity => value,
            Self::Affine { intercept, slope } => intercept + slope * value,
        }
    }

    fn valid(self) -> bool {
        match self {
            Self::Identity => true,
            Self::Affine { intercept, slope } => {
                intercept.is_finite() && slope.is_finite() && slope.abs() > 0.0
            }
        }
    }
}

/// Declared policy under which source populations transport to the target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportPolicyDecl {
    /// Stable policy identity.
    pub policy_id: String,
}

/// One historical posterior source, matched to a [`PriorCatalog`] entry by artifact id.
#[derive(Clone, Debug, PartialEq)]
pub struct PriorSourceInput {
    /// Catalog artifact id.
    pub artifact_id: String,
    /// Population the source posterior describes.
    pub source_population: String,
    /// Equally weighted posterior draws of the source quantity.
    pub draws: Vec<f64>,
    /// Mixture weight (> 0), normalised across sources.
    pub weight: f64,
    /// Prior strength in `(0, 1]`: a power-prior exponent on the source likelihood,
    /// realised as variance inflation by `1 / strength` about the source mean (exact for
    /// a Gaussian source posterior; it does not change the source's weight).
    pub prior_strength: f64,
    /// Conflict shrinkage in `[0, 1]`: the fraction of the distance between the source
    /// mean and the pooled weighted mean by which the source's location is moved. The
    /// within-source spread is kept.
    pub conflict_shrinkage: f64,
    /// Lineage identities of the source.
    pub lineage: Vec<String>,
    /// Identities of the observations the source posterior was fit on.
    pub observation_ids: Vec<String>,
    /// Map from the source quantity to the target decision state.
    pub source_to_target: SourceToTarget,
}

/// One adaptation request.
#[derive(Clone)]
pub struct PriorSignalRequest {
    /// Identity of the resulting prior (the signal request's `prior_id`).
    pub prior_id: String,
    /// Sources to pool.
    pub sources: Vec<PriorSourceInput>,
    /// Future candidate signal.
    pub signal: CandidateSignalSource,
    /// Target population.
    pub target_population: String,
    /// Transport policy, required when any source population differs from the target.
    pub transport: Option<TransportPolicyDecl>,
    /// Identities of existing observations the candidate study would reuse.
    pub candidate_observation_ids: Vec<String>,
    /// Number of equally weighted draws in the resulting prior.
    pub resolution: usize,
}

/// What the adapter checked and how the sources were combined.
#[derive(Clone, Debug, PartialEq)]
pub struct PriorSignalDiagnostics {
    /// Source ids in canonical (sorted) order.
    pub source_ids: Vec<String>,
    /// Normalized effective weights (`weight · strength`), same order.
    pub effective_weights: Vec<f64>,
    /// Draws allocated to each source, same order.
    pub draws_allocated: Vec<usize>,
    /// Pooled weighted mean of the mapped source draws.
    pub pooled_mean: f64,
    /// Union of source lineage identities (sorted).
    pub lineage: Vec<String>,
    /// Number of distinct observation identities checked for reuse.
    pub observations_checked: usize,
    /// Observation identities shared with the candidate or between sources; empty
    /// for every successful adaptation.
    pub overlapping_observations: Vec<String>,
    /// Transport policy identity, when one was needed.
    pub transport_policy_id: Option<String>,
    /// BLAKE3 digest of the resulting prior draws and the combination inputs.
    pub source_digest: String,
}

/// A prior and the future-signal provider it is paired with.
#[derive(Clone)]
pub struct CandidateSignalPrior {
    /// Equally weighted draws of the decision state.
    pub prior: DecisionPrior<f64>,
    /// Provider of the future candidate signal likelihood.
    pub provider: Arc<dyn SignalProvider>,
    /// Prior identity.
    pub prior_id: String,
    /// Combination diagnostics.
    pub diagnostics: PriorSignalDiagnostics,
}

impl std::fmt::Debug for CandidateSignalPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CandidateSignalPrior")
            .field("prior_id", &self.prior_id)
            .field("diagnostics", &self.diagnostics)
            .finish_non_exhaustive()
    }
}

/// Why the adapter refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PriorSignalError {
    /// Only a coefficient prior was supplied.
    CoefficientPriorNotSignal,
    /// Only a structural unlock list was supplied.
    UnlockListNotSignal(usize),
    /// No sources.
    NoSources,
    /// The same artifact id appears twice.
    DuplicateSource(String),
    /// A source id is absent from the catalog.
    ArtifactNotInCatalog(String),
    /// The catalog marks the source incompatible with the target.
    IncompatibleArtifact {
        /// Artifact id.
        artifact_id: String,
        /// Catalog verdict.
        reason: String,
    },
    /// A numeric or identity parameter is invalid.
    InvalidParameter(&'static str),
    /// A source declares no lineage.
    LineageMissing(String),
    /// A source declares no observation identities, so reuse cannot be excluded.
    ObservationLineageMissing(String),
    /// A source population differs from the target and no transport policy was declared.
    TransportPolicyRequired(String),
    /// A prior source and the candidate study share observations.
    ObservationReuse(Vec<String>),
    /// Two prior sources share observations (the evidence would be counted twice).
    PriorSourcesOverlap(Vec<String>),
    /// Whether sources and the study share observations is not computable.
    /// Unknown dependence is never treated as independence.
    ObservationOverlapUnknown(String),
    /// The requested resolution is zero or above [`MAX_PRIOR_RESOLUTION`].
    ResolutionInvalid,
}

impl PriorSignalError {
    /// Structured refusal under the `prior_signal` namespace.
    #[must_use]
    pub fn to_refusal(&self) -> ExternalRefusal {
        let signal = antecedent_core::reason_code!("design_signal_invalid");
        let at = |code, detail: &str| RefusalBuilder::new(code, "declare", detail);
        match self {
            Self::CoefficientPriorNotSignal => at(
                signal,
                antecedent_core::reason_details::prior_signal::COEFFICIENT_PRIOR_NOT_SIGNAL,
            )
            .remedy("supply a future-signal likelihood or provider for the candidate")
            .build(),
            Self::UnlockListNotSignal(count) => {
                at(signal, antecedent_core::reason_details::prior_signal::UNLOCK_LIST_NOT_SIGNAL)
                    .offending(count.to_string())
                    .remedy("supply a future-signal likelihood or provider for the candidate")
                    .build()
            }
            Self::NoSources => {
                at(signal, antecedent_core::reason_details::prior_signal::NO_SOURCES).build()
            }
            Self::DuplicateSource(id) => {
                at(signal, antecedent_core::reason_details::prior_signal::DUPLICATE_SOURCE)
                    .offending(id.clone())
                    .build()
            }
            Self::ArtifactNotInCatalog(id) => {
                at(signal, antecedent_core::reason_details::prior_signal::ARTIFACT_NOT_IN_CATALOG)
                    .offending(id.clone())
                    .build()
            }
            Self::IncompatibleArtifact { artifact_id, reason } => {
                at(signal, antecedent_core::reason_details::prior_signal::INCOMPATIBLE_ARTIFACT)
                    .offending(artifact_id.clone())
                    .supplied(reason.clone())
                    .build()
            }
            Self::InvalidParameter(name) => at(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::prior_signal::INVALID_PARAMETER,
            )
            .offending(*name)
            .build(),
            Self::LineageMissing(id) => {
                at(signal, antecedent_core::reason_details::prior_signal::LINEAGE_MISSING)
                    .offending(id.clone())
                    .build()
            }
            Self::ObservationLineageMissing(id) => at(
                signal,
                antecedent_core::reason_details::prior_signal::OBSERVATION_LINEAGE_MISSING,
            )
            .offending(id.clone())
            .build(),
            Self::TransportPolicyRequired(id) => at(
                antecedent_core::reason_code!("transport_policy_required"),
                antecedent_core::reason_details::prior_signal::TRANSPORT_POLICY_REQUIRED,
            )
            .offending(id.clone())
            .build(),
            Self::ObservationReuse(ids) => {
                at(signal, antecedent_core::reason_details::prior_signal::OBSERVATION_REUSE)
                    .offending(ids.join(","))
                    .remedy("use only data not already summarized by the prior")
                    .build()
            }
            Self::PriorSourcesOverlap(ids) => {
                at(signal, antecedent_core::reason_details::prior_signal::PRIOR_SOURCES_OVERLAP)
                    .offending(ids.join(","))
                    .build()
            }
            Self::ObservationOverlapUnknown(reason) => at(
                antecedent_core::reason_code!("evidence_overlap_unknown"),
                antecedent_core::reason_details::prior_signal::OBSERVATION_OVERLAP_UNKNOWN,
            )
            .expected(reason.clone())
            .remedy("declare each source's and the study's observations in the evidence ledger")
            .build(),
            Self::ResolutionInvalid => at(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::prior_signal::RESOLUTION_INVALID,
            )
            .build(),
        }
    }
}

fn resolve_signal(
    source: &CandidateSignalSource,
) -> Result<Arc<dyn SignalProvider>, PriorSignalError> {
    match source {
        CandidateSignalSource::CoefficientPriorOnly => {
            Err(PriorSignalError::CoefficientPriorNotSignal)
        }
        CandidateSignalSource::UnlockListOnly(list) => {
            Err(PriorSignalError::UnlockListNotSignal(list.len()))
        }
        CandidateSignalSource::Provider(provider) => Ok(Arc::clone(provider)),
        CandidateSignalSource::Native(NativeSignalFamily::Binomial) => {
            Ok(Arc::new(NativeBinomialSignal))
        }
        CandidateSignalSource::Native(NativeSignalFamily::GaussianMean { noise_variance }) => {
            let signal = NativeGaussianMeanSignal::new(*noise_variance)
                .map_err(|_| PriorSignalError::InvalidParameter("noise_variance"))?;
            Ok(Arc::new(signal))
        }
    }
}

fn check_catalog(
    catalog: &PriorCatalog,
    target: &TargetDesign,
    sources: &[&PriorSourceInput],
) -> Result<(), PriorSignalError> {
    let reports = catalog.filter_compatible(target);
    for source in sources {
        let Some(report) = reports.iter().find(|r| r.artifact_id() == source.artifact_id) else {
            return Err(PriorSignalError::ArtifactNotInCatalog(source.artifact_id.clone()));
        };
        let incompatible = |reason: String| PriorSignalError::IncompatibleArtifact {
            artifact_id: source.artifact_id.clone(),
            reason,
        };
        match report {
            CompatibilityReport::Compatible { .. } => {}
            // Draws are supplied separately and never hydrated from the artifact, so an
            // unnamed coefficient list is the only gap that does not matter here.
            CompatibilityReport::Partial { missing, .. }
                if missing.len() == 1 && missing[0] == "durable_coef_names" => {}
            CompatibilityReport::Partial { missing, .. } => {
                return Err(incompatible(format!("partial: missing {}", missing.join(","))));
            }
            CompatibilityReport::Rejected { reason, .. } => {
                return Err(incompatible(format!("rejected: {reason:?}")));
            }
        }
    }
    Ok(())
}

fn check_source(
    source: &PriorSourceInput,
    request: &PriorSignalRequest,
) -> Result<(), PriorSignalError> {
    let id = &source.artifact_id;
    if !(source.weight.is_finite() && source.weight > 0.0) {
        return Err(PriorSignalError::InvalidParameter("weight"));
    }
    if !(source.prior_strength.is_finite()
        && source.prior_strength > 0.0
        && source.prior_strength <= 1.0)
    {
        return Err(PriorSignalError::InvalidParameter("prior_strength"));
    }
    if !(source.conflict_shrinkage.is_finite() && (0.0..=1.0).contains(&source.conflict_shrinkage))
    {
        return Err(PriorSignalError::InvalidParameter("conflict_shrinkage"));
    }
    if source.draws.is_empty() || !source.draws.iter().all(|d| d.is_finite()) {
        return Err(PriorSignalError::InvalidParameter("draws"));
    }
    if !source.source_to_target.valid() {
        return Err(PriorSignalError::InvalidParameter("source_to_target"));
    }
    if source.lineage.is_empty() || source.lineage.iter().any(|l| is_blank(l)) {
        return Err(PriorSignalError::LineageMissing(id.clone()));
    }
    if source.observation_ids.is_empty() || source.observation_ids.iter().any(|o| is_blank(o)) {
        return Err(PriorSignalError::ObservationLineageMissing(id.clone()));
    }
    if is_blank(&source.source_population) {
        return Err(PriorSignalError::InvalidParameter("source_population"));
    }
    if source.source_population != request.target_population {
        match &request.transport {
            Some(policy) if !is_blank(&policy.policy_id) => {}
            _ => return Err(PriorSignalError::TransportPolicyRequired(id.clone())),
        }
    }
    Ok(())
}

/// Observation identities shared with the candidate study, then between sources,
/// resolved through one evidence ledger holding every source and the study.
fn check_overlap(
    sources: &[&PriorSourceInput],
    candidate_observations: &[String],
) -> Result<usize, PriorSignalError> {
    let unknown = |reason: String| PriorSignalError::ObservationOverlapUnknown(reason);
    let mut ledger = EvidenceLedger::new();
    let mut names: BTreeMap<ObservationId, String> = BTreeMap::new();
    let mut declare =
        |label: &str, kind: SourceKind, ids: &[String]| -> Result<SourceId, PriorSignalError> {
            let unique: BTreeSet<&str> = ids.iter().map(String::as_str).collect();
            for id in &unique {
                names.insert(observation_id(id), (*id).to_owned());
            }
            let declaration = SourceDeclaration::new(label, kind)
                .with_observations(unique.iter().map(|id| observation_id(id)));
            ledger.add_source(declaration).map_err(|error| unknown(error.message))
        };
    let study = declare("candidate study", SourceKind::ObservationSet, candidate_observations)?;
    let mut ids: Vec<SourceId> = Vec::with_capacity(sources.len());
    for source in sources {
        ids.push(declare(&source.artifact_id, SourceKind::FittedModel, &source.observation_ids)?);
    }
    let shared_names = |a: SourceId, b: SourceId| -> Result<Vec<String>, PriorSignalError> {
        match ledger.overlap(a, b) {
            Ok(Overlap::Independent) => Ok(Vec::new()),
            Ok(Overlap::SharedObservations { .. }) => Ok(ledger
                .shared_observations(a, b)
                .unwrap_or_default()
                .iter()
                .map(|id| names.get(id).cloned().unwrap_or_else(|| id.to_hex()))
                .collect()),
            Ok(Overlap::Unknown { reason }) => Err(unknown(reason.to_owned())),
            Ok(_) => Err(unknown("overlap_state_not_recognised".to_owned())),
            Err(error) => Err(unknown(error.message)),
        }
    };
    let mut reused = BTreeSet::new();
    for &source in &ids {
        reused.extend(shared_names(source, study)?);
    }
    if !reused.is_empty() {
        return Err(PriorSignalError::ObservationReuse(reused.into_iter().collect()));
    }
    let mut duplicated = BTreeSet::new();
    for (i, &left) in ids.iter().enumerate() {
        for &right in &ids[i + 1..] {
            duplicated.extend(shared_names(left, right)?);
        }
    }
    if !duplicated.is_empty() {
        return Err(PriorSignalError::PriorSourcesOverlap(duplicated.into_iter().collect()));
    }
    // Distinct observations across the sources (the study's reused ids are disjoint).
    let distinct: BTreeSet<&str> =
        sources.iter().flat_map(|s| s.observation_ids.iter().map(String::as_str)).collect();
    Ok(distinct.len())
}

/// Largest-remainder allocation of `total` draws in proportion to `weights`
/// (fractional ties go to the lower index).
fn allocate(weights: &[f64], total: usize) -> Vec<usize> {
    let sum: f64 = weights.iter().sum();
    let quotas: Vec<f64> = weights.iter().map(|w| w / sum * total as f64).collect();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "quotas are finite and in [0, total], so the floor is a valid count"
    )]
    let mut counts: Vec<usize> = quotas.iter().map(|q| q.floor() as usize).collect();
    let remaining = total.saturating_sub(counts.iter().sum::<usize>());
    let mut order: Vec<usize> = (0..quotas.len()).collect();
    order.sort_by(|&a, &b| {
        let fa = quotas[a] - quotas[a].floor();
        let fb = quotas[b] - quotas[b].floor();
        fb.total_cmp(&fa).then(a.cmp(&b))
    });
    for &index in order.iter().take(remaining) {
        counts[index] += 1;
    }
    counts
}

/// Adapt compatible prior sources and a future candidate signal into a prior and
/// provider for preposterior analysis.
///
/// Sources are processed in canonical artifact-id order, so the result does not
/// depend on the order they were supplied in. Each source's draws are mapped to the
/// target coordinate, tempered by its prior strength, its location moved toward the
/// pooled weighted mean (`weight`) by its conflict shrinkage, and resampled by deterministic stratified quantiles
/// into `resolution` equally weighted draws in proportion to the effective weights.
///
/// # Errors
///
/// A signal that is only a coefficient prior or unlock list, an artifact missing
/// from or incompatible with the catalog, invalid weights, strength, shrinkage or
/// maps, missing lineage, a population change without transport policy, observation
/// reuse between a source and the candidate or between sources, or an invalid
/// resolution.
pub fn adapt_prior_to_signal(
    catalog: &PriorCatalog,
    target: &TargetDesign,
    request: &PriorSignalRequest,
) -> Result<CandidateSignalPrior, PriorSignalError> {
    let provider = resolve_signal(&request.signal)?;
    if is_blank(&request.prior_id) || is_blank(&request.target_population) {
        return Err(PriorSignalError::InvalidParameter("prior_id or target_population"));
    }
    if request.resolution == 0 || request.resolution > MAX_PRIOR_RESOLUTION {
        return Err(PriorSignalError::ResolutionInvalid);
    }
    if request.sources.is_empty() {
        return Err(PriorSignalError::NoSources);
    }
    let sources = antecedent_core::canonical_order::by_unique_key(
        request.sources.iter().collect::<Vec<&PriorSourceInput>>(),
        |source| source.artifact_id.clone(),
    )
    .map_err(|_| {
        let repeated =
            crate::plan_common::first_repeat(request.sources.iter().map(|s| &s.artifact_id));
        PriorSignalError::DuplicateSource(repeated.cloned().unwrap_or_default())
    })?;
    check_catalog(catalog, target, &sources)?;
    for source in &sources {
        check_source(source, request)?;
    }
    let observations_checked = check_overlap(&sources, &request.candidate_observation_ids)?;
    let (draws, diagnostics) = combine(&sources, request, observations_checked);
    Ok(CandidateSignalPrior {
        prior: DecisionPrior::Draws(draws),
        provider,
        prior_id: request.prior_id.clone(),
        diagnostics,
    })
}

#[doc(hidden)]
pub fn combine(
    sources: &[&PriorSourceInput],
    request: &PriorSignalRequest,
    observations_checked: usize,
) -> (Vec<f64>, PriorSignalDiagnostics) {
    let mapped: Vec<Vec<f64>> = sources
        .iter()
        .map(|s| s.draws.iter().map(|d| s.source_to_target.apply(*d)).collect())
        .collect();
    let raw: Vec<f64> = sources.iter().map(|s| s.weight).collect();
    let total: f64 = raw.iter().sum();
    let weights: Vec<f64> = raw.iter().map(|w| w / total).collect();
    let pooled: f64 =
        weights.iter().zip(&mapped).map(|(w, m)| w * antecedent_kernels::mean(m)).sum();
    let counts = allocate(&weights, request.resolution);
    // `resolution` is capped by MAX_PRIOR_RESOLUTION above.
    let mut draws = Vec::with_capacity(request.resolution);
    for ((source, values), &count) in sources.iter().zip(&mapped).zip(&counts) {
        let source_mean = antecedent_kernels::mean(values);
        let spread = 1.0 / source.prior_strength.sqrt();
        let shift = source.conflict_shrinkage * (source_mean - pooled);
        let shrunk: Vec<f64> =
            values.iter().map(|v| source_mean + spread * (v - source_mean) - shift).collect();
        let shrunk: Vec<f64> = antecedent_core::canonical_order::multiset(
            shrunk.into_iter().map(antecedent_core::canonical_order::TotalReal).collect(),
        )
        .into_iter()
        .map(|value| value.0)
        .collect();
        let len = shrunk.len();
        for j in 0..count {
            let index = ((2 * j + 1) * len / (2 * count)).min(len - 1);
            draws.push(shrunk[index]);
        }
    }
    let lineage = antecedent_core::canonical_order::set(
        sources.iter().flat_map(|source| source.lineage.iter().cloned()).collect(),
    );
    let mut hasher = antecedent_core::CanonicalWriter::new("antecedent.prior_signal.v1");
    let weighted: Vec<(&PriorSourceInput, f64)> =
        sources.iter().copied().zip(weights.iter().copied()).collect();
    hasher.ordered_items(&weighted, |hasher, (source, weight)| {
        hasher.text(&source.artifact_id).real(*weight);
    });
    hasher.reals(&draws);
    let diagnostics = PriorSignalDiagnostics {
        source_ids: sources.iter().map(|s| s.artifact_id.clone()).collect(),
        effective_weights: weights,
        draws_allocated: counts,
        pooled_mean: pooled,
        lineage,
        observations_checked,
        overlapping_observations: Vec::new(),
        transport_policy_id: request.transport.as_ref().map(|t| t.policy_id.clone()),
        source_digest: hasher.finish_hex(),
    };
    (draws, diagnostics)
}

#[cfg(test)]
mod combine_order_tests {
    use super::{
        CandidateSignalSource, NativeSignalFamily, PriorSignalRequest, PriorSourceInput,
        SourceToTarget, combine,
    };

    fn source(id: &str, draws: Vec<f64>, weight: f64) -> PriorSourceInput {
        PriorSourceInput {
            artifact_id: id.into(),
            source_population: "pop".into(),
            draws,
            weight,
            prior_strength: 1.0,
            conflict_shrinkage: 0.0,
            lineage: vec![format!("line:{id}")],
            observation_ids: Vec::new(),
            source_to_target: SourceToTarget::Identity,
        }
    }

    fn request() -> PriorSignalRequest {
        PriorSignalRequest {
            prior_id: "prior".into(),
            sources: Vec::new(),
            signal: CandidateSignalSource::Native(NativeSignalFamily::Binomial),
            target_population: "pop".into(),
            transport: None,
            candidate_observation_ids: Vec::new(),
            resolution: 4,
        }
    }

    /// `combine` writes source ids, weights and draws in the order it receives.
    /// `adapt_prior_to_signal` sorts before calling it; this function does not.
    #[test]
    fn combine_writes_sources_in_the_order_it_receives() {
        let sources =
            [source("artifact-a", vec![0.2, 0.4], 1.0), source("artifact-b", vec![0.6, 0.8], 3.0)];
        let request = request();
        let digest = |items: &[PriorSourceInput]| {
            let refs: Vec<&PriorSourceInput> = items.iter().collect();
            let (_, diagnostics) = combine(&refs, &request, 0);
            Some((diagnostics.source_ids, diagnostics.source_digest))
        };
        let forward = digest(&sources).unwrap();
        let mut reversed = sources.clone();
        reversed.reverse();
        let backward = digest(&reversed).unwrap();
        assert_eq!(forward.0, vec!["artifact-a".to_owned(), "artifact-b".to_owned()]);
        assert_eq!(backward.0, vec!["artifact-b".to_owned(), "artifact-a".to_owned()]);
        assert_ne!(forward.1, backward.1);
        crate::identity_laws::ordered_laws(&sources, digest);
    }
}
