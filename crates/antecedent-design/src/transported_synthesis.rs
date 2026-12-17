//! Transport-then-synthesize: a transported claim enters evidence synthesis
//! with its transport identity and its extra uncertainty counted once.
//!
//! The runtime evidence ledger is the only overlap model. Before any number is
//! combined, the combination is registered with the ledger, which refuses a
//! source that would count as native target data and as a transported claim,
//! overlapping prior and likelihood, and unknown overlap. The numerics are
//! `antecedent_stats::synthesis_transport`: each transport's variance enters
//! once per transport, a transport serving several claims shares one error,
//! and a transport declared with no uncertainty is refused rather than read as
//! zero.
//!
//! Three routes, each with its own ledger operation:
//!
//! - **pooling**: generalized least squares over native and transported
//!   summaries ([`SynthesisOperation::StatisticalPooling`]);
//! - **borrowing**: hierarchical normal borrowing across exchangeable native
//!   and transported studies ([`SynthesisOperation::BayesianBorrowing`] with no
//!   prior source);
//! - **transported prior**: a transported claim, as a source of kind prior, is
//!   the prior of a native likelihood
//!   ([`SynthesisOperation::BayesianBorrowing`] with that prior).
//!
//! The route is atomic: the combination is registered on a copy of the ledger
//! and committed only when the numbers were computed. The result is a point
//! and a model variance; no interval, posterior coverage or calibration is
//! claimed, and the dependence between source estimates and native estimates
//! is the caller's declaration.
//!
//! # Ownership
//!
//! The ledger is borrowed mutably for one call and nothing is retained. The
//! contributions are borrowed slices; the result owns its data.
//!
//! # Refresh
//!
//! Refresh with outcome-only data. A synthesis is a registration in the
//! evidence ledger plus numbers computed from the contributions given at the
//! call; it is not prepared or refreshed in place. New outcome-only data for a
//! native source is a new ledger source and a new combination (the old result
//! keeps its identity). What is kept is the transport identity of each
//! transported claim and its declared transport variance; what is recomputed is
//! every pooled, borrowed or prior-updated number and the mass account. A
//! contribution whose source declares another target population than the rest,
//! or a native population other than the target's, is refused
//! (`target_population_mismatch`); a retired source is refused by the ledger.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_contract::evidence_ledger::{
    ClaimClass, CombinationRequest, EvidenceLedger, LedgerError, MassAccount, Overlap,
    PoolingDependence, ResultId, SourceId, SynthesisOperation,
};
use antecedent_core::SemanticDigest;
use antecedent_core::identity::CanonicalWriter;
use antecedent_stats::synthesis::{MeanPrior, TauPrior};
use antecedent_stats::synthesis_transport::{
    SummaryOrigin, TransportAwareSummary, TransportedSynthesisError, borrow_transported,
    pool_transported, transport_aware_covariance, transported_prior_update,
};

const TAG_COVARIANCE: &str = "antecedent.design.transported_synthesis.covariance";

/// A claim from the evidence ledger, with the number it contributes.
#[derive(Clone, Debug, PartialEq)]
pub struct TransportedContribution {
    /// The ledger source the number comes from.
    pub source: SourceId,
    /// Point estimate of the common target quantity.
    pub estimate: f64,
    /// Sampling variance of the estimate.
    pub sampling_variance: f64,
    /// Variance of the transport error. Required exactly when the source
    /// carries a transport identity; refused on a native source.
    pub transport_variance: Option<f64>,
}

/// How the contributions are combined.
#[derive(Clone, Debug, PartialEq)]
pub enum TransportedSynthesisMethod {
    /// Generalized-least-squares pooling.
    Pool {
        /// `k x k` covariance of the sampling errors, in the order of the
        /// contributions sorted by source identity; independent when absent.
        sampling_covariance: Option<Vec<f64>>,
    },
    /// Hierarchical normal borrowing across exchangeable studies.
    Borrow {
        /// Prior on the common mean.
        mean_prior: MeanPrior,
        /// Prior on the between-study standard deviation.
        tau_prior: TauPrior,
    },
    /// One transported claim is the prior of the native contributions.
    TransportedPrior {
        /// The prior's ledger source (kind prior, carrying a transport
        /// identity), one of the contributions.
        prior: SourceId,
    },
}

impl TransportedSynthesisMethod {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Pool { .. } => "pool",
            Self::Borrow { .. } => "borrow",
            Self::TransportedPrior { .. } => "transported_prior",
        }
    }
}

/// A transported synthesis that was registered in the ledger and computed.
#[derive(Clone, Debug, PartialEq)]
pub struct TransportedSynthesis {
    /// The ledger result the combination was registered as.
    pub result: ResultId,
    /// The route taken.
    pub method: &'static str,
    /// Point value of the common quantity.
    pub estimate: f64,
    /// Model variance under the declared covariance (not a coverage claim).
    pub variance: f64,
    /// Variance the transports added over the same synthesis with every
    /// transport error zero, when the route computes it (pooling).
    pub transport_variance_added: Option<f64>,
    /// Native contributing sources, sorted.
    pub native_sources: Vec<SourceId>,
    /// Transported contributing sources, sorted.
    pub transported_sources: Vec<SourceId>,
    /// Transport identities that contributed, sorted and distinct.
    pub transport_identities: Vec<SemanticDigest>,
    /// The one population every transported contribution was carried to;
    /// `None` when no contribution is transported.
    pub target_population: Option<String>,
    /// Union of the populations the transported contributions were learned
    /// in, sorted and distinct, taken from the ledger's transport identities.
    pub source_populations: Vec<String>,
    /// The population the caller declared for the native contributions, when
    /// [`synthesize_transported_in_population`] was used. The ledger carries no
    /// population for a native source, so a result from
    /// [`synthesize_transported`] leaves this `None` and the native
    /// contributions' population is the caller's unchecked declaration.
    pub native_population: Option<String>,
    /// Observation mass the ledger counted, each observation once.
    pub mass: MassAccount,
    /// What the ledger says the result supports.
    pub claim_class: ClaimClass,
}

/// Why a transported synthesis was refused.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TransportedSynthesisRefusal {
    /// The evidence ledger refused the combination (double counting, unknown
    /// overlap, a retired source, a malformed declaration).
    Ledger(LedgerError),
    /// The numerical routine refused its input.
    Numeric(TransportedSynthesisError),
    /// A contribution is inconsistent with the ledger's declaration of its
    /// source.
    Declaration {
        /// Namespaced `transported_synthesis.*` detail.
        detail: &'static str,
        /// The source at fault, when one is.
        source: Option<SourceId>,
        /// What would support the request.
        remedy: &'static str,
    },
}

impl TransportedSynthesisRefusal {
    /// Registered reason code.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Ledger(error) => error.code,
            Self::Numeric(TransportedSynthesisError::SharedTransportNeedsCovariance { .. }) => {
                antecedent_core::reason_code!("joint_law_required")
            }
            Self::Numeric(_) => antecedent_core::reason_code!("invalid_argument"),
            Self::Declaration { detail, .. } => {
                if *detail == DETAIL_TRANSPORT_VARIANCE_UNDECLARED
                    || *detail == DETAIL_TRANSPORT_IDENTITY_INCOMPLETE
                {
                    antecedent_core::reason_code!("transport_missing_evidence")
                } else if *detail == DETAIL_TARGET_POPULATION_MISMATCH {
                    antecedent_core::reason_code!("quantity_semantics_mismatch")
                } else {
                    antecedent_core::reason_code!("invalid_argument")
                }
            }
        }
    }

    /// Namespaced detail of the refusal.
    #[must_use]
    pub fn detail(&self) -> &'static str {
        match self {
            Self::Ledger(error) => error.detail,
            Self::Numeric(TransportedSynthesisError::SharedTransportNeedsCovariance { .. }) => {
                DETAIL_SHARED_TRANSPORT
            }
            Self::Numeric(_) => DETAIL_NUMERIC,
            Self::Declaration { detail, .. } => detail,
        }
    }
}

/// A transported claim was contributed without the variance of its transport.
pub const DETAIL_TRANSPORT_VARIANCE_UNDECLARED: &str =
    antecedent_core::reason_details::transported_synthesis::TRANSPORT_VARIANCE_UNDECLARED;
/// A native source was contributed with a transport variance.
pub const DETAIL_TRANSPORT_VARIANCE_ON_NATIVE: &str =
    antecedent_core::reason_details::transported_synthesis::TRANSPORT_VARIANCE_ON_NATIVE_SOURCE;
/// A source was contributed more than once.
pub const DETAIL_SOURCE_LISTED_TWICE: &str =
    antecedent_core::reason_details::transported_synthesis::SOURCE_LISTED_TWICE;
/// A contribution names a source that is not in the ledger.
pub const DETAIL_UNKNOWN_SOURCE: &str =
    antecedent_core::reason_details::transported_synthesis::UNKNOWN_SOURCE;
/// No contribution was supplied.
pub const DETAIL_NO_CONTRIBUTIONS: &str =
    antecedent_core::reason_details::transported_synthesis::NO_CONTRIBUTIONS;
/// The transported-prior route was not given a transported prior among its
/// contributions, or the likelihood was not native.
pub const DETAIL_PRIOR_ROLE: &str =
    antecedent_core::reason_details::transported_synthesis::PRIOR_ROLE_MISMATCH;
/// One transport serves several claims on a route that cannot share its error.
pub const DETAIL_SHARED_TRANSPORT: &str =
    antecedent_core::reason_details::transported_synthesis::SHARED_TRANSPORT_NEEDS_COVARIANCE;
/// Shared transport error was declared, but the sources' observations are
/// shared or unknown and no sampling covariance models that.
pub const DETAIL_OVERLAP_NOT_MODELLED: &str =
    antecedent_core::reason_details::transported_synthesis::OVERLAP_NOT_MODELLED;
/// The transported contributions were carried to different target
/// populations, or the native contributions' declared population is not the
/// target.
pub const DETAIL_TARGET_POPULATION_MISMATCH: &str =
    antecedent_core::reason_details::transported_synthesis::TARGET_POPULATION_MISMATCH;
/// A transported source's identity names no assumption, or its target is one of
/// its own source populations.
pub const DETAIL_TRANSPORT_IDENTITY_INCOMPLETE: &str =
    antecedent_core::reason_details::transported_synthesis::TRANSPORT_IDENTITY_INCOMPLETE;
/// The declared native population is blank.
pub const DETAIL_NATIVE_POPULATION_BLANK: &str =
    antecedent_core::reason_details::transported_synthesis::NATIVE_POPULATION_BLANK;
/// The numerical routine refused its input.
pub const DETAIL_NUMERIC: &str =
    antecedent_core::reason_details::transported_synthesis::NUMERIC_REFUSED;

fn declaration(
    detail: &'static str,
    source: Option<SourceId>,
    remedy: &'static str,
) -> TransportedSynthesisRefusal {
    TransportedSynthesisRefusal::Declaration { detail, source, remedy }
}

struct Classified {
    source: SourceId,
    summary: TransportAwareSummary,
    transport_digest: Option<SemanticDigest>,
    target_population: Option<String>,
    source_populations: Vec<String>,
}

fn classify(
    ledger: &EvidenceLedger,
    contributions: &[TransportedContribution],
) -> Result<Vec<Classified>, TransportedSynthesisRefusal> {
    if contributions.is_empty() {
        return Err(declaration(
            DETAIL_NO_CONTRIBUTIONS,
            None,
            "contribute at least one claim from the evidence ledger",
        ));
    }
    let mut out = Vec::with_capacity(contributions.len());
    for (position, c) in contributions.iter().enumerate() {
        if contributions[..position].iter().any(|earlier| earlier.source == c.source) {
            return Err(declaration(
                DETAIL_SOURCE_LISTED_TWICE,
                Some(c.source),
                "contribute each source once; one source counted twice is double counting",
            ));
        }
        let Some(source) = ledger.source(c.source) else {
            return Err(declaration(
                DETAIL_UNKNOWN_SOURCE,
                Some(c.source),
                "add the source to the evidence ledger before contributing it",
            ));
        };
        if let Some(transport) = &source.declaration.transport {
            // The ledger records a transport identity as declared; a transport
            // with no stated assumption, or one carried to its own source, is
            // not a transport a result may stand on.
            if transport.assumptions.is_empty()
                || transport.assumptions.iter().any(|a| a.trim().is_empty())
                || transport.source_populations.is_empty()
                || transport.target_population.trim().is_empty()
                || transport.source_populations.contains(&transport.target_population)
            {
                return Err(declaration(
                    DETAIL_TRANSPORT_IDENTITY_INCOMPLETE,
                    Some(c.source),
                    "declare the assumptions the claim was carried under and a target population that is none of its source populations; there is nothing to transport otherwise",
                ));
            }
        }
        let (origin, transport_digest, target_population, source_populations) = match (
            &source.declaration.transport,
            c.transport_variance,
        ) {
            (Some(transport), Some(variance)) => {
                let digest = transport.digest();
                (
                    SummaryOrigin::Transported {
                        transport_key: digest.to_hex(),
                        transport_variance: variance,
                    },
                    Some(digest),
                    Some(transport.target_population.clone()),
                    transport.source_populations.clone(),
                )
            }
            (Some(_), None) => {
                return Err(declaration(
                    DETAIL_TRANSPORT_VARIANCE_UNDECLARED,
                    Some(c.source),
                    "declare the variance of the transport error; a transport with no declared uncertainty is not a zero-variance transport",
                ));
            }
            (None, Some(_)) => {
                return Err(declaration(
                    DETAIL_TRANSPORT_VARIANCE_ON_NATIVE,
                    Some(c.source),
                    "a native source has no transport error; drop the transport variance, or declare the source's transport identity in the ledger",
                ));
            }
            (None, None) => (SummaryOrigin::Native, None, None, Vec::new()),
        };
        out.push(Classified {
            source: c.source,
            summary: TransportAwareSummary {
                estimate: c.estimate,
                sampling_variance: c.sampling_variance,
                origin,
            },
            transport_digest,
            target_population,
            source_populations,
        });
    }
    // A source listed twice was refused above, so the source decides the order.
    antecedent_core::canonical_order::by_unique_key(out, |c| c.source).map_err(|_| {
        declaration(
            DETAIL_SOURCE_LISTED_TWICE,
            None,
            "contribute each source once; one source counted twice is double counting",
        )
    })
}

fn covariance_digest(covariance: &[f64]) -> SemanticDigest {
    let mut w = CanonicalWriter::new(TAG_COVARIANCE);
    w.word(covariance.len() as u64).reals(covariance);
    SemanticDigest::from_bytes(w.finish())
}

/// Register a transported synthesis in the evidence ledger and compute it.
///
/// Contributions are sorted by source identity, so their order is not part of
/// the result. The ledger is changed only when the whole synthesis succeeded.
///
/// # Errors
/// [`TransportedSynthesisRefusal::Declaration`] for a contribution that
/// contradicts its source's declaration; [`TransportedSynthesisRefusal::Ledger`]
/// for double counting (a source both native and transported, overlapping
/// prior and likelihood), unknown overlap or a retired source;
/// [`TransportedSynthesisRefusal::Numeric`] for a refused numerical input.
pub fn synthesize_transported(
    ledger: &mut EvidenceLedger,
    label: &str,
    contributions: &[TransportedContribution],
    method: &TransportedSynthesisMethod,
) -> Result<TransportedSynthesis, TransportedSynthesisRefusal> {
    synthesize_checked(ledger, label, contributions, method, None)
}

/// [`synthesize_transported`] with the population of the native contributions
/// declared and checked against the transports' target.
///
/// The ledger carries no population for a native source, so the caller names
/// the one population every native contribution was observed in. When any
/// transported contribution is present it must equal their common target
/// population; native target data from another population cannot be pooled as
/// if it were the target's.
///
/// # Errors
/// Every refusal of [`synthesize_transported`], a blank `native_population`,
/// and [`DETAIL_TARGET_POPULATION_MISMATCH`] when the native population is not
/// the transports' target.
pub fn synthesize_transported_in_population(
    ledger: &mut EvidenceLedger,
    label: &str,
    contributions: &[TransportedContribution],
    method: &TransportedSynthesisMethod,
    native_population: &str,
) -> Result<TransportedSynthesis, TransportedSynthesisRefusal> {
    if native_population.trim().is_empty() {
        return Err(declaration(
            DETAIL_NATIVE_POPULATION_BLANK,
            None,
            "name the population the native contributions were observed in",
        ));
    }
    synthesize_checked(ledger, label, contributions, method, Some(native_population))
}

/// The one target population the transported contributions share, refusing when they
/// differ or when the native contributions were observed elsewhere.
fn target_population_of(
    classified: &[Classified],
    native_population: Option<&str>,
) -> Result<Option<String>, TransportedSynthesisRefusal> {
    let targets: BTreeSet<&str> =
        classified.iter().filter_map(|c| c.target_population.as_deref()).collect();
    if targets.len() > 1 {
        return Err(declaration(
            DETAIL_TARGET_POPULATION_MISMATCH,
            classified
                .iter()
                .find(|c| c.target_population.as_deref() != targets.iter().next().copied())
                .map(|c| c.source),
            "carry every transported contribution to one target population; claims about different targets are different quantities",
        ));
    }
    let target_population = targets.iter().next().map(|t| (*t).to_owned());
    if let (Some(native), Some(target)) = (native_population, target_population.as_deref())
        && native != target
    {
        return Err(declaration(
            DETAIL_TARGET_POPULATION_MISMATCH,
            classified.iter().find(|c| c.transport_digest.is_none()).map(|c| c.source),
            "the native contributions were observed in another population than the transports' target; transport them too, or drop them",
        ));
    }
    Ok(target_population)
}

/// The ledger operation the method names. The ledger decides the overlap before any
/// number is combined; the second element is the prior's index for the prior route.
fn plan_operation(
    ledger: &EvidenceLedger,
    method: &TransportedSynthesisMethod,
    classified: &[Classified],
    ids: &[SourceId],
    summaries: &[TransportAwareSummary],
) -> Result<(SynthesisOperation, Option<usize>), TransportedSynthesisRefusal> {
    match method {
        TransportedSynthesisMethod::Pool { sampling_covariance } => {
            let covariance = transport_aware_covariance(summaries, sampling_covariance.as_deref())
                .map_err(TransportedSynthesisRefusal::Numeric)?;
            let k = summaries.len();
            let has_cross_covariance = (0..k).any(|i| {
                (0..k).any(|j| i != j && covariance[i * k + j].to_bits() != 0_f64.to_bits())
            });
            if has_cross_covariance && sampling_covariance.is_none() {
                // The cross terms are the shared transport error only. They
                // say nothing about shared data, so the data must be disjoint.
                for (i, a) in ids.iter().enumerate() {
                    for b in ids.iter().skip(i + 1) {
                        let overlap =
                            ledger.overlap(*a, *b).map_err(TransportedSynthesisRefusal::Ledger)?;
                        if !matches!(overlap, Overlap::Independent) {
                            return Err(declaration(
                                DETAIL_OVERLAP_NOT_MODELLED,
                                Some(*a),
                                "supply a sampling covariance that models the shared or unknown observations, or contribute sources with disjoint, declared observations",
                            ));
                        }
                    }
                }
            }
            let dependence = if has_cross_covariance {
                PoolingDependence::DeclaredCovariance {
                    covariance: covariance_digest(&covariance),
                    has_cross_covariance,
                }
            } else {
                PoolingDependence::Independent
            };
            Ok((SynthesisOperation::StatisticalPooling { sources: ids.to_vec(), dependence }, None))
        }
        TransportedSynthesisMethod::Borrow { .. } => Ok((
            SynthesisOperation::BayesianBorrowing { priors: Vec::new(), likelihood: ids.to_vec() },
            None,
        )),
        TransportedSynthesisMethod::TransportedPrior { prior } => {
            let Some(index) = ids.iter().position(|id| id == prior) else {
                return Err(declaration(
                    DETAIL_PRIOR_ROLE,
                    Some(*prior),
                    "the prior is one of the contributions",
                ));
            };
            if classified[index].transport_digest.is_none() {
                return Err(declaration(
                    DETAIL_PRIOR_ROLE,
                    Some(*prior),
                    "the prior of this route is a transported claim; a native prior is a native source",
                ));
            }
            if let Some(other) = classified
                .iter()
                .enumerate()
                .find(|(i, c)| *i != index && c.transport_digest.is_some())
            {
                return Err(declaration(
                    DETAIL_PRIOR_ROLE,
                    Some(other.1.source),
                    "the likelihood of the prior route is native target evidence; pool or borrow to combine several transported claims",
                ));
            }
            let likelihood: Vec<SourceId> =
                ids.iter().enumerate().filter(|(i, _)| *i != index).map(|(_, id)| *id).collect();
            Ok((
                SynthesisOperation::BayesianBorrowing { priors: vec![*prior], likelihood },
                Some(index),
            ))
        }
    }
}

/// The combined estimate, its variance and the transport variance the pooling added.
fn combine_estimate(
    method: &TransportedSynthesisMethod,
    summaries: &[TransportAwareSummary],
    prior_index: Option<usize>,
) -> Result<(f64, f64, Option<f64>), TransportedSynthesisRefusal> {
    match method {
        TransportedSynthesisMethod::Pool { sampling_covariance } => {
            let pooled = pool_transported(summaries, sampling_covariance.as_deref())
                .map_err(TransportedSynthesisRefusal::Numeric)?;
            Ok((
                pooled.pooled.estimate,
                pooled.pooled.variance,
                Some(pooled.transport_variance_added),
            ))
        }
        TransportedSynthesisMethod::Borrow { mean_prior, tau_prior } => {
            let borrowed = borrow_transported(summaries, *mean_prior, tau_prior)
                .map_err(TransportedSynthesisRefusal::Numeric)?;
            Ok((borrowed.posterior.mean, borrowed.posterior.variance, None))
        }
        TransportedSynthesisMethod::TransportedPrior { .. } => {
            let index = prior_index.unwrap_or(0);
            let likelihood: Vec<TransportAwareSummary> = summaries
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != index)
                .map(|(_, s)| s.clone())
                .collect();
            let update = transported_prior_update(&summaries[index], &likelihood)
                .map_err(TransportedSynthesisRefusal::Numeric)?;
            Ok((update.mean, update.variance, None))
        }
    }
}

fn synthesize_checked(
    ledger: &mut EvidenceLedger,
    label: &str,
    contributions: &[TransportedContribution],
    method: &TransportedSynthesisMethod,
    native_population: Option<&str>,
) -> Result<TransportedSynthesis, TransportedSynthesisRefusal> {
    let classified = classify(ledger, contributions)?;
    let target_population = target_population_of(&classified, native_population)?;
    let source_populations: Vec<String> = antecedent_core::canonical_order::set(
        classified.iter().flat_map(|c| c.source_populations.iter().cloned()).collect(),
    );
    let ids: Vec<SourceId> = classified.iter().map(|c| c.source).collect();
    let summaries: Vec<TransportAwareSummary> =
        classified.iter().map(|c| c.summary.clone()).collect();

    let (operation, prior_index) = plan_operation(ledger, method, &classified, &ids, &summaries)?;
    let request = CombinationRequest { label: label.to_owned(), operation, replaces: None };
    let mut trial = ledger.clone();
    let result = trial.combine(request).map_err(TransportedSynthesisRefusal::Ledger)?;

    let (estimate, variance, transport_variance_added) =
        combine_estimate(method, &summaries, prior_index)?;

    let record = trial.result(result).cloned().ok_or_else(|| {
        declaration(
            DETAIL_UNKNOWN_SOURCE,
            None,
            "the ledger did not record the combination it accepted",
        )
    })?;
    let mut native_sources = Vec::new();
    let mut transported_sources = Vec::new();
    let mut identities: Vec<SemanticDigest> = Vec::new();
    for c in &classified {
        match c.transport_digest {
            Some(digest) => {
                transported_sources.push(c.source);
                identities.push(digest);
            }
            None => native_sources.push(c.source),
        }
    }
    *ledger = trial;
    Ok(TransportedSynthesis {
        result,
        method: method.as_str(),
        estimate,
        variance,
        transport_variance_added,
        native_sources,
        transported_sources,
        transport_identities: antecedent_core::canonical_order::set(identities),
        target_population,
        source_populations,
        native_population: native_population.map(str::to_owned),
        mass: record.mass,
        claim_class: record.claim_class,
    })
}

#[cfg(test)]
mod identity_tests {
    use super::{
        TransportedContribution, TransportedSynthesisMethod, classify, synthesize_checked,
    };
    use antecedent_contract::evidence_ledger::{
        EvidenceLedger, Lineage, ObservationId, SourceDeclaration, SourceId, SourceKind,
        TransportIdentity,
    };
    use antecedent_core::SemanticDigest;

    fn rows(start: u32, end: u32) -> Vec<ObservationId> {
        (start..end).map(|i| ObservationId::from_key("registry", &i.to_le_bytes())).collect()
    }

    fn transport(selection: u8) -> TransportIdentity {
        TransportIdentity {
            source_populations: vec!["trial_a".to_owned()],
            target_population: "registry".to_owned(),
            selection_diagram: SemanticDigest::from_bytes([selection; 32]),
            assumptions: vec!["outcome mechanism invariant".to_owned()],
        }
    }

    fn sources() -> (EvidenceLedger, [SourceId; 3]) {
        sources_for(false)
    }

    fn sources_for(shared: bool) -> (EvidenceLedger, [SourceId; 3]) {
        let mut ledger = EvidenceLedger::new();
        let native = ledger
            .add_source(
                SourceDeclaration::new("registry cohort", SourceKind::ObservationSet)
                    .with_observations(rows(0, 4)),
            )
            .unwrap();
        let first = ledger
            .add_source(
                SourceDeclaration::new("claim one", SourceKind::ExternalClaim)
                    .with_observations(rows(10, 14))
                    .with_lineage(Lineage::Original)
                    .with_transport(transport(1)),
            )
            .unwrap();
        let second = ledger
            .add_source(
                SourceDeclaration::new("claim two", SourceKind::ExternalClaim)
                    .with_observations(rows(20, 24))
                    .with_lineage(Lineage::Original)
                    .with_transport(transport(if shared { 1 } else { 2 })),
            )
            .unwrap();
        (ledger, [native, first, second])
    }

    fn contribution(
        source: SourceId,
        estimate: f64,
        transport_variance: Option<f64>,
    ) -> TransportedContribution {
        TransportedContribution { source, estimate, sampling_variance: 1.0, transport_variance }
    }

    fn contributions(ids: &[SourceId]) -> Vec<TransportedContribution> {
        let specs = [(1.0, None), (2.0, Some(0.5)), (3.0, Some(0.25))];
        ids.iter()
            .enumerate()
            .map(|(index, id)| {
                let (estimate, transport) = specs[index % specs.len()];
                contribution(*id, estimate, transport)
            })
            .collect()
    }

    /// `classify` sorts by source id and refuses a repeated source.
    #[test]
    fn classify_writes_sources_as_a_set() {
        let (ledger, ids) = sources();
        let listed = contributions(&ids);
        crate::identity_laws::set_laws(&listed, |items| {
            classify(&ledger, items)
                .ok()
                .map(|classified| classified.into_iter().map(|row| row.source).collect::<Vec<_>>())
        });
        let mut twice = listed;
        twice.push(twice[0].clone());
        assert!(classify(&ledger, &twice).is_err());
    }

    /// `synthesize_checked` pools a set of contributions: order does not change the estimate.
    #[test]
    fn synthesize_checked_pools_a_set_of_contributions() {
        let order = [0_usize, 1, 2];
        let method = TransportedSynthesisMethod::Pool { sampling_covariance: None };
        crate::identity_laws::set_laws(&order, |items| {
            if items.iter().enumerate().any(|(i, item)| items[..i].contains(item)) {
                return None;
            }
            let (mut ledger, ids) = sources();
            let specs = [(1.0, None), (2.0, Some(0.5)), (3.0, Some(0.25))];
            let contributions: Vec<_> = items
                .iter()
                .map(|&index| {
                    let (estimate, transport) = specs[index];
                    contribution(ids[index], estimate, transport)
                })
                .collect();
            synthesize_checked(&mut ledger, "pooled", &contributions, &method, None).ok().map(
                |synthesis| {
                    (
                        synthesis.estimate.to_bits(),
                        synthesis.variance.to_bits(),
                        synthesis.transport_identities,
                    )
                },
            )
        });
    }
    #[test]
    fn generated_sorted_source_covariances_match_independent_gls() {
        let orders = [[0_usize, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let correlations = [0.1_f64, 0.2, 0.3];
        for shared in [false, true] {
            let (ledger, ids) = sources_for(shared);
            let mut listed = contributions(&ids);
            if shared {
                listed[2].transport_variance = Some(0.5);
            }
            let mut sorted = listed.clone();
            sorted.sort_by_key(|row| row.source);
            let mut result_ids = std::collections::BTreeSet::new();
            for assignment in orders {
                let [r01, r02, r12] = assignment.map(|i| correlations[i]);
                let covariance = vec![1.0, r01, r02, r01, 1.0, r12, r02, r12, 1.0];
                // The two transported sources share a 0.5 error only in the shared case.
                let add_shared = |i: usize, j: usize| {
                    if shared && sorted[i].source != ids[0] && sorted[j].source != ids[0] {
                        0.5
                    } else {
                        0.0
                    }
                };
                let a = 1.0 + sorted[0].transport_variance.unwrap_or(0.0);
                let d = 1.0 + sorted[1].transport_variance.unwrap_or(0.0);
                let f = 1.0 + sorted[2].transport_variance.unwrap_or(0.0);
                let b = r01 + add_shared(0, 1);
                let c = r02 + add_shared(0, 2);
                let e = r12 + add_shared(1, 2);
                // The adjugate gives inverse-covariance row sums without calling GLS.
                let adj = [
                    d * f - e * e,
                    c * e - b * f,
                    b * e - c * d,
                    c * e - b * f,
                    a * f - c * c,
                    b * c - a * e,
                    b * e - c * d,
                    b * c - a * e,
                    a * d - b * b,
                ];
                let sums =
                    [adj[0] + adj[1] + adj[2], adj[3] + adj[4] + adj[5], adj[6] + adj[7] + adj[8]];
                let denom = sums.iter().sum::<f64>();
                let determinant = a * adj[0] + b * adj[1] + c * adj[2];
                let expected_mean =
                    sorted.iter().zip(sums).map(|(row, weight)| row.estimate * weight).sum::<f64>()
                        / denom;
                assert!(determinant > 0.0 && denom > 0.0, "positive definite GLS fixture");
                let expected_variance = determinant / denom;
                // The sampling-only correlation matrix has unit diagonal. Its adjugate
                // provides an independent comparator for the transport variance added.
                let base_adj = [
                    1.0 - r12 * r12,
                    r02 * r12 - r01,
                    r01 * r12 - r02,
                    r02 * r12 - r01,
                    1.0 - r02 * r02,
                    r01 * r02 - r12,
                    r01 * r12 - r02,
                    r01 * r02 - r12,
                    1.0 - r01 * r01,
                ];
                let base_det = base_adj[0] + r01 * base_adj[1] + r02 * base_adj[2];
                let base_denom = base_adj.iter().sum::<f64>();
                assert!(base_det > 0.0 && base_denom > 0.0, "positive definite sampling fixture");
                let expected_added = expected_variance - base_det / base_denom;
                assert!(expected_added > 0.0);
                let method =
                    TransportedSynthesisMethod::Pool { sampling_covariance: Some(covariance) };
                let mut first = None;
                for order in orders {
                    let mut trial = ledger.clone();
                    let input: Vec<_> = order.map(|index| listed[index].clone()).into();
                    let got =
                        super::synthesize_transported(&mut trial, "pool", &input, &method).unwrap();
                    assert!((got.estimate - expected_mean).abs() < 1e-10, "sorted covariance mean");
                    assert!(
                        (got.variance - expected_variance).abs() < 1e-10,
                        "sorted covariance variance"
                    );
                    let added =
                        got.transport_variance_added.expect("pool reports transport variance");
                    assert!((added - expected_added).abs() < 1e-10, "transport variance increment");
                    if let Some(result) = first {
                        assert_eq!(got.result, result);
                    } else {
                        first = Some(got.result);
                    }
                }
                assert!(result_ids.insert(first.unwrap()), "covariance_axis_binding");
            }
            assert_eq!(result_ids.len(), 6);
        }
    }

    #[test]
    fn sampling_covariance_uses_sorted_sources_not_caller_order() {
        let (ledger, ids) = sources();
        let original = contributions(&ids);
        let covariance = vec![1.0, 0.1, 0.2, 0.1, 1.0, 0.3, 0.2, 0.3, 1.0];
        let method =
            TransportedSynthesisMethod::Pool { sampling_covariance: Some(covariance.clone()) };
        let mut baseline_ledger = ledger.clone();
        let baseline =
            super::synthesize_transported(&mut baseline_ledger, "pool", &original, &method)
                .unwrap();
        let mut reversed = original.clone();
        reversed.reverse();
        let mut reordered_ledger = ledger.clone();
        let reordered =
            super::synthesize_transported(&mut reordered_ledger, "pool", &reversed, &method)
                .unwrap();
        assert_eq!(
            baseline.estimate.to_bits(),
            reordered.estimate.to_bits(),
            "synthesis_contribution_permutation_mean"
        );
        assert_eq!(
            baseline.variance.to_bits(),
            reordered.variance.to_bits(),
            "synthesis_contribution_permutation_variance"
        );
        assert_eq!(
            baseline.result, reordered.result,
            "synthesis_contribution_permutation_ledger_identity"
        );
        // Axes always address sorted source IDs. Permuting this matrix with the caller's
        // list changes the source associations instead of following that list.
        let order = [2, 1, 0];
        let reassigned: Vec<f64> = order
            .iter()
            .flat_map(|&i| {
                order.iter().map({
                    let cov = &covariance;
                    move |&j| cov[i * 3 + j]
                })
            })
            .collect();
        let mut changed_ledger = ledger.clone();
        let changed = super::synthesize_transported(
            &mut changed_ledger,
            "pool",
            &reversed,
            &TransportedSynthesisMethod::Pool { sampling_covariance: Some(reassigned) },
        )
        .unwrap();
        assert_ne!(
            (baseline.estimate.to_bits(), baseline.variance.to_bits()),
            (changed.estimate.to_bits(), changed.variance.to_bits()),
            "synthesis_covariance_reassigned"
        );
        assert_ne!(baseline.result, changed.result, "synthesis_covariance_ledger_identity");
        let mut bad = covariance;
        bad[0] = 2.0;
        let mut refused_ledger = ledger;
        let error = super::synthesize_transported(
            &mut refused_ledger,
            "pool",
            &original,
            &TransportedSynthesisMethod::Pool { sampling_covariance: Some(bad) },
        )
        .unwrap_err();
        assert!(matches!(error, super::TransportedSynthesisRefusal::Numeric(antecedent_stats::synthesis_transport::TransportedSynthesisError::SamplingCovarianceDiagonalMismatch { index: 0 })), "synthesis_covariance_diagonal_refusal: {error:?}");
    }
}
