//! Independent point-result artifacts for multi-source limited-experiment transport.
//!
//! Format version 2. A consumer trusts nothing in the artifact. It re-runs the
//! bounded `TR^mz` decision on the stored graph, query and catalog under the
//! search limits the proof stores (which must lie within its own maxima) and
//! accepts only the identical derivation, including the search receipt: limits
//! in force, operations consumed, depth reached and the stages explored; re-binds
//! every leaf to the regime of its own population and compares the
//! source-specific bindings; re-validates the laws; recomputes every request's
//! point and every contrast bit for bit; and re-derives the interval
//! bookkeeping. The verified identity is two digests: the premises digest
//! (graph, query, proof with its search receipt, expression, search and
//! evaluation limits, requests and the variable-name mapping) and the
//! data-identity digest (the whole evidence catalog, including every sampling
//! design, weight and dependence declaration and the snapshot and dataset ids,
//! and every law's snapshot, which a refresh may replace).
//!
//! The multi-source interval is a nominal pointwise percentile-bootstrap
//! interval. [`MzUncertaintyWire::from_bootstrap`] builds its bookkeeping,
//! [`MzTransportArtifactWire::checked`] stores it and
//! [`MzTransportArtifactWire::consume_with_limits`] recomputes it bit for bit from
//! the stored seed. Calibration is an annotation resolved by the facade, never a
//! gate on the interval. Limits an artifact records are provenance; a stored limit
//! larger than the consumer's refuses.

use crate::exact_transport_laws::canonical_laws;
use crate::{
    IoError, admg_from_wire, admg_to_wire,
    exact_law_wire::ExactLawWire,
    expr_wire::{ExprArenaWire, expr_arena_from_wire, expr_arena_to_wire},
    query_wire::ValueWire,
    transport_catalog_wire::EvidenceCatalogWire,
    wire::AdmgWire,
};
use antecedent_core::{
    EvidenceCatalog, ExecutionContext, IdentityDomain, SearchLimits, VariableId,
};
use antecedent_expr::{Assignment, ExactDistribution, ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::{
    BoundMzTransportFunctional, IdentificationError, MzTransportDerivation,
    MzTransportDerivationRecord, bind_mz_transport_catalog,
};
use serde::{Deserialize, Serialize};

/// The artifact format this reader writes and accepts.
pub const MZ_TRANSPORT_ARTIFACT_VERSION: u32 = 2;
/// The feature marker of the accepted format.
pub const MZ_TRANSPORT_ARTIFACT_FEATURE: &str = "checked_mz_transport_point_v2";
/// Uncertainty status: exact laws, no sampling uncertainty.
pub const MZ_POINT_ONLY: &str = "point_only";
/// Uncertainty status: no interval, for the stated reason.
pub const MZ_NO_INTERVAL_METHOD: &str = "no_interval_method";
/// Uncertainty status: a nominal pointwise percentile-bootstrap interval.
pub const MZ_NOMINAL_INTERVAL: &str = "nominal_interval";
/// Reason of bookkeeping that records no estimator run for counted laws.
pub const MZ_INTERVAL_NOT_SUPPORTED: &str = "not_supported";
pub use antecedent_io_core::transport_errors::MzTransportArtifactError;
pub use antecedent_io_core::transport_query_wire::{MzSourceWire, MzTransportQueryWire};
/// An mz-route identification error as the io error a caller sees: the record's
/// `reason=<code>: <detail>: ...` refusal when the route owns it, else the
/// generic conversion.
#[must_use]
// doc(hidden): the facade maps refusals through it.
#[doc(hidden)]
pub fn mz_identification_error(error: IdentificationError) -> IoError {
    match antecedent_identify::mz_transport_refusal(&error) {
        Some((code, detail)) => {
            let text = error.to_string();
            let message = if text.starts_with(detail) { text } else { format!("{detail}: {text}") };
            IoError::Refused { code, message }
        }
        None => error.into(),
    }
}

/// Bounds a consumer imposes on a replay. Nothing the artifact stores raises them.
#[derive(Clone, Copy, Debug)]
pub struct MzTransportConsumeLimits {
    /// Limits of the re-run identification search.
    pub search: SearchLimits,
    /// Exact-evaluation operation and depth limits of the point replay.
    pub evaluation: ExactEvaluationLimits,
    /// Largest support the replayed laws may materialize; `None` derives it from the context.
    pub max_support_rows: Option<usize>,
    /// Most laws an artifact may carry; `None` derives it from the context.
    pub max_laws: Option<usize>,
    /// Most cells one stored law may carry; `None` derives it from the context.
    pub max_law_cells: Option<usize>,
    /// Most requests (and so contrasts per outcome) an artifact may carry.
    pub max_requests: usize,
    /// Most bootstrap replicates a stored interval may ask the consumer to recompute.
    pub max_bootstrap_replicates: u32,
    /// Largest search memory cap (bytes) a stored proof may have been decided under.
    pub search_memory_bytes: u64,
}

impl Default for MzTransportConsumeLimits {
    fn default() -> Self {
        Self {
            search: antecedent_identify::MZ_TRANSPORT_DEFAULT_LIMITS,
            evaluation: ExactEvaluationLimits::default(),
            max_support_rows: None,
            max_laws: None,
            max_law_cells: None,
            max_requests: 64,
            max_bootstrap_replicates: 10_000,
            search_memory_bytes: antecedent_identify::MZ_TRANSPORT_MEMORY_BYTES,
        }
    }
}

impl MzTransportConsumeLimits {
    /// The exact-law replay bounds, as the shared checks read them.
    #[must_use]
    pub const fn replay(&self) -> crate::ConsumeLimits {
        crate::ConsumeLimits {
            evaluation: self.evaluation,
            max_support_rows: self.max_support_rows,
            max_laws: self.max_laws,
            max_law_cells: self.max_law_cells,
        }
    }
}

pub use antecedent_io_core::transport_point_wire::MzTransportPointWire;

/// Point contrast of one outcome mean: request `request` minus request 0.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MzContrastWire {
    /// Index of the contrasted request (at least 1).
    pub request: u32,
    /// Outcome coordinate.
    pub outcome: u32,
    /// `E[outcome | request] - E[outcome | request 0]`.
    pub estimate: f64,
}

/// Point contrasts of every outcome mean, each request against request 0, in
/// request then outcome order.
///
/// # Errors
/// An outcome without a finite numeric mean.
// doc(hidden): the facade derives contrasts with it.
#[doc(hidden)]
pub fn mz_point_contrasts(
    distributions: &[ExactDistribution],
) -> Result<Vec<MzContrastWire>, IoError> {
    let Some(base) = distributions.first() else {
        return Ok(Vec::new());
    };
    let mean = |distribution: &ExactDistribution, outcome: VariableId| {
        distribution.mean(outcome).map_err(|error| antecedent_estimate::refuse_eval(&error))
    };
    let mut out = Vec::new();
    for (k, distribution) in distributions.iter().enumerate().skip(1) {
        for outcome in base.outcomes.iter() {
            out.push(MzContrastWire {
                request: u32::try_from(k).map_err(|_| IoError::TooLarge)?,
                outcome: outcome.raw(),
                estimate: mean(distribution, *outcome)? - mean(base, *outcome)?,
            });
        }
    }
    Ok(out)
}

/// Interval bookkeeping of one execution over all its requests.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MzUncertaintyWire {
    /// [`MZ_POINT_ONLY`], [`MZ_NO_INTERVAL_METHOD`] or [`MZ_NOMINAL_INTERVAL`].
    pub status: String,
    /// `no_interval_reported`, [`MZ_INTERVAL_NOT_SUPPORTED`], the internal
    /// estimator's withheld reason, or `estimator_grid_not_measured` for its
    /// nominal interval.
    pub reason: String,
    /// On a closed-route withholding, the declared-sampling reason the internal
    /// estimator would also withhold for (for example
    /// `sampling_dependence_unknown` or `transport.unsupported_dependence`).
    pub dependence_reason: Option<String>,
    /// Interval method of an internal estimator run.
    pub method: Option<String>,
    /// Nominal level of an internal estimator run.
    pub coverage_target: Option<f64>,
    /// Master seed of an internal estimator run; a consumer recomputes from it.
    pub seed: Option<u64>,
    /// Requested bootstrap replicates; zero when no bootstrap ran.
    pub replicates_requested: u32,
    /// Replicates where every request evaluated.
    pub replicates_ok: u32,
    /// Replicates that failed.
    pub replicates_failed: u32,
    /// Per request, `(outcome, lower, upper)` pointwise mean intervals.
    pub mean_intervals: Vec<Vec<(u32, f64, f64)>>,
    /// `(request, outcome, lower, upper)` within-replicate contrast intervals.
    pub contrast_intervals: Vec<(u32, u32, f64, f64)>,
}

impl MzUncertaintyWire {
    /// Exact laws: no sampling uncertainty.
    #[must_use]
    pub fn point_only() -> Self {
        Self {
            status: MZ_POINT_ONLY.into(),
            reason: "no_interval_reported".into(),
            dependence_reason: None,
            method: None,
            coverage_target: None,
            seed: None,
            replicates_requested: 0,
            replicates_ok: 0,
            replicates_failed: 0,
            mean_intervals: Vec::new(),
            contrast_intervals: Vec::new(),
        }
    }

    /// Counted laws on the unsupported public route: no interval, reason
    /// [`MZ_INTERVAL_NOT_SUPPORTED`], with the declared-sampling reason the
    /// internal estimator would also withhold for, if any.
    #[must_use]
    pub fn not_supported(dependence_reason: Option<&str>) -> Self {
        Self {
            status: MZ_NO_INTERVAL_METHOD.into(),
            reason: MZ_INTERVAL_NOT_SUPPORTED.into(),
            dependence_reason: dependence_reason.map(Into::into),
            ..Self::point_only()
        }
    }

    /// Bookkeeping of one joint-bootstrap run under `seed`.
    #[must_use]
    pub fn from_bootstrap(
        run: &Result<antecedent_estimate::MzTransportIntervals, &'static str>,
        replicates: u32,
        coverage_level: f64,
        seed: u64,
    ) -> Self {
        let base = Self {
            method: Some(antecedent_estimate::PERCENTILE_BOOTSTRAP.into()),
            coverage_target: Some(coverage_level),
            seed: Some(seed),
            replicates_requested: replicates,
            ..Self::point_only()
        };
        match run {
            Ok(intervals) => Self {
                status: MZ_NOMINAL_INTERVAL.into(),
                reason: intervals.reason.to_string(),
                replicates_ok: intervals.replicates_ok,
                replicates_failed: intervals.replicates_failed,
                mean_intervals: intervals
                    .requests
                    .iter()
                    .map(|request| {
                        request
                            .mean_intervals
                            .iter()
                            .map(|(v, lo, hi)| (v.raw(), *lo, *hi))
                            .collect()
                    })
                    .collect(),
                contrast_intervals: intervals
                    .contrasts
                    .iter()
                    .map(|(k, v, lo, hi)| {
                        (u32::try_from(*k).unwrap_or(u32::MAX), v.raw(), *lo, *hi)
                    })
                    .collect(),
                ..base
            },
            Err(reason) => {
                Self { status: MZ_NO_INTERVAL_METHOD.into(), reason: (*reason).into(), ..base }
            }
        }
    }

    /// Whether any interval is published.
    #[must_use]
    pub fn available(&self) -> bool {
        self.status == MZ_NOMINAL_INTERVAL
    }
}

/// Versioned mz point execution with every premise needed for replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MzTransportArtifactWire {
    /// Independent format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Shared causal graph.
    pub graph: AdmgWire,
    /// Canonical query with each source's selection targets and controllables.
    pub query: MzTransportQueryWire,
    /// Search operation limit the producer decided under; bound by the premises digest.
    pub search_operations: usize,
    /// Search depth limit the producer decided under; bound by the premises digest.
    pub search_depth: usize,
    /// Checked proof premises, including the search receipt.
    pub proof: MzTransportDerivationRecord,
    /// Expression arena of the checked derivation.
    pub expression: ExprArenaWire,
    /// `(regime, population)` of every cited regime: the source-specific bindings.
    pub bindings: Vec<(u32, String)>,
    /// Evidence catalog, including declared sampling and study identities.
    pub catalog: EvidenceCatalogWire,
    /// Target and source laws in canonical order.
    pub laws: Vec<ExactLawWire>,
    /// Support budget the producer evaluated under.
    pub max_support_rows: usize,
    /// Target requests; request 0 is the contrast baseline.
    pub requests: Vec<Vec<(u32, ValueWire)>>,
    /// Evaluation operation limit.
    pub operation_limit: usize,
    /// Evaluation depth limit.
    pub depth_limit: usize,
    /// Variable name of every graph coordinate, or empty when the producer
    /// named none; bound by the premises digest.
    pub variable_names: Vec<String>,
    /// Point result of every request, in request order.
    pub results: Vec<MzTransportPointWire>,
    /// Point contrasts of every outcome mean against request 0.
    pub contrasts: Vec<MzContrastWire>,
    /// Interval bookkeeping.
    pub uncertainty: MzUncertaintyWire,
    /// Digest of the canonical premises: graph, query, proof, expression,
    /// search and evaluation limits, requests and variable names.
    pub premises_digest: String,
    /// Digest of the data identity: catalog snapshot and dataset ids and every
    /// law's snapshot (refresh-replaceable).
    pub data_digest: String,
    /// Digest of the whole stored artifact but this field: the laws' probabilities, the
    /// requests, the limits, the reported points, contrasts and interval bookkeeping that the
    /// other two digests leave out.
    pub evidence_digest: String,
}

/// Everything a replay reconstructed and recomputed.
pub struct ConsumedMzTransport {
    /// The re-decided, re-bound functional.
    pub functional: BoundMzTransportFunctional,
    /// The re-validated laws.
    pub data: ExactTransportData,
    /// The target requests.
    pub requests: Vec<Assignment>,
    /// The recomputed point of every request.
    pub distributions: Vec<ExactDistribution>,
    /// The recomputed point contrasts.
    pub contrasts: Vec<MzContrastWire>,
    /// The decoded artifact.
    pub wire: MzTransportArtifactWire,
}

/// Everything the premises digest binds, in canonical form.
#[derive(Serialize)]
struct PremisesView<'a> {
    tag: &'static str,
    graph: AdmgWire,
    query: &'a MzTransportQueryWire,
    proof: &'a MzTransportDerivationRecord,
    expression: &'a ExprArenaWire,
    search: (usize, usize),
    evaluation: (usize, usize, usize),
    requests: &'a [Vec<(u32, ValueWire)>],
    variable_names: &'a [String],
}

impl MzTransportArtifactWire {
    fn premises_view(&self) -> PremisesView<'_> {
        let mut graph = self.graph.clone();
        graph.directed =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.directed));
        graph.bidirected =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.bidirected));
        PremisesView {
            tag: "mz_transport_point_v1",
            graph,
            query: &self.query,
            proof: &self.proof,
            expression: &self.expression,
            search: (self.search_operations, self.search_depth),
            evaluation: (self.operation_limit, self.depth_limit, self.max_support_rows),
            requests: &self.requests,
            variable_names: &self.variable_names,
        }
    }
}

/// Every CBOR-encoded element of `items`, sorted: an order-independent view.
fn sorted_cbor<T: Serialize>(items: &[T]) -> Result<Vec<Vec<u8>>, IoError> {
    let out = items.iter().map(crate::to_cbor).collect::<Result<Vec<_>, _>>()?;
    Ok(antecedent_core::canonical_order::multiset(out))
}

/// The whole evidence catalog (environments, regimes, and every binding with its
/// snapshot and dataset identity, sampling design, weights, schema names and
/// dependence declaration, and the target sampling contract), each list sorted,
/// and `(population, regime, snapshot)` of every law, sorted.
fn data_digest(catalog: &EvidenceCatalog, laws: &[ExactLawWire]) -> Result<String, IoError> {
    let wire = EvidenceCatalogWire::from_catalog(catalog);
    let bindings = (
        sorted_cbor(&wire.environments)?,
        sorted_cbor(&wire.regimes)?,
        sorted_cbor(&wire.bindings)?,
        wire.target_sampling,
    );
    let snapshots = crate::exact_transport_laws::sorted_law_snapshots(laws);
    crate::digest_hex(
        IdentityDomain::TransportCertificate,
        &("mz_transport_data_v2", bindings, snapshots),
    )
}

fn bindings_of(functional: &BoundMzTransportFunctional) -> Vec<(u32, String)> {
    functional.cited_populations().into_iter().map(|(id, p)| (id.raw(), p.to_string())).collect()
}

fn request_wire(request: &Assignment) -> Vec<(u32, ValueWire)> {
    request.entries().iter().map(|(v, x)| (v.raw(), ValueWire::from_value(x))).collect()
}

fn request_of(wire: &[(u32, ValueWire)]) -> Assignment {
    Assignment::from_pairs(wire.iter().map(|(v, x)| (VariableId::from_raw(*v), x.to_value())))
}

/// Bit-exact equality of two encodable values (floats compare by bits).
fn same_bits<T: Serialize>(a: &T, b: &T) -> bool {
    matches!((crate::to_cbor(a), crate::to_cbor(b)), (Ok(a), Ok(b)) if a == b)
}

/// The checked premises and results an artifact is built from.
pub struct MzTransportArtifactInput<'a> {
    /// Shared causal graph the functional was decided on.
    pub graph: &'a antecedent_graph::Admg,
    /// The checked, catalog-bound functional.
    pub functional: &'a BoundMzTransportFunctional,
    /// Search limits the functional was decided under.
    pub search: SearchLimits,
    /// Retained laws.
    pub data: &'a ExactTransportData,
    /// Requests, in order; request 0 is the contrast baseline.
    pub requests: &'a [Assignment],
    /// Evaluation limits.
    pub limits: ExactEvaluationLimits,
    /// Variable name of every graph coordinate, or empty.
    pub variable_names: &'a [String],
    /// The point of every request.
    pub results: &'a [ExactDistribution],
    /// Interval bookkeeping.
    pub uncertainty: MzUncertaintyWire,
}

impl MzTransportArtifactWire {
    /// Build an artifact from checked premises, points and bookkeeping.
    ///
    /// # Errors
    /// The premises do not encode, or the results or bookkeeping are inconsistent.
    pub fn checked(
        input: MzTransportArtifactInput<'_>,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        Self::build(input, ctx)
    }

    fn build(input: MzTransportArtifactInput<'_>, ctx: &ExecutionContext) -> Result<Self, IoError> {
        if input.search != derivation_limits(input.functional.derivation()) {
            return Err(MzTransportArtifactError::UnsupportedSemantics(
                "search limits differ from the derivation's search receipt",
            )
            .into());
        }
        let graph = admg_to_wire(input.graph)?;
        let derivation = input.functional.derivation();
        let laws = canonical_laws(input.data)?;
        let mut wire = Self {
            version: MZ_TRANSPORT_ARTIFACT_VERSION,
            required_features: vec![MZ_TRANSPORT_ARTIFACT_FEATURE.into()],
            graph,
            query: MzTransportQueryWire::from_query(derivation.query()),
            search_operations: input.search.operations,
            search_depth: input.search.depth,
            proof: derivation.to_record(),
            expression: expr_arena_to_wire(derivation.arena())?,
            bindings: bindings_of(input.functional),
            catalog: EvidenceCatalogWire::from_catalog(input.functional.catalog()),
            data_digest: data_digest(input.functional.catalog(), &laws)?,
            laws,
            max_support_rows: input.data.max_support_rows(),
            requests: input.requests.iter().map(request_wire).collect(),
            operation_limit: input.limits.operations,
            depth_limit: input.limits.depth,
            variable_names: input.variable_names.to_vec(),
            results: input.results.iter().map(MzTransportPointWire::from_distribution).collect(),
            contrasts: mz_point_contrasts(input.results)?,
            uncertainty: input.uncertainty,
            premises_digest: String::new(),
            evidence_digest: String::new(),
        };
        wire.premises_digest = wire.expected_premises_digest()?;
        wire.evidence_digest = wire.expected_evidence_digest()?;
        wire.validate_shape()?;
        let problem = IntervalProblem {
            functional: input.functional,
            data: input.data,
            requests: input.requests,
            limits: input.limits,
        };
        replay_points(&problem, &wire.results, ctx)?;
        check_uncertainty(&problem, &wire.uncertainty, &wire.results, ctx)?;
        Ok(wire)
    }

    /// The digest the stored premises should carry. Recomputing it grants
    /// nothing: a consumer still re-decides and re-binds every premise.
    ///
    /// # Errors
    /// The premises do not encode.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        crate::digest_hex(IdentityDomain::TransportCertificate, &self.premises_view())
    }

    /// The evidence digest the stored artifact should carry.
    ///
    /// # Errors
    /// The artifact does not encode.
    pub fn expected_evidence_digest(&self) -> Result<String, IoError> {
        crate::evidence_digest::evidence_digest("mz_transport_evidence_v2", self, |wire| {
            wire.evidence_digest = String::new();
        })
    }

    /// The data-identity digest the stored snapshot ids should carry.
    ///
    /// # Errors
    /// The catalog or laws do not decode or encode.
    pub fn expected_data_digest(&self) -> Result<String, IoError> {
        data_digest(&self.catalog.to_catalog()?, &self.laws)
    }

    fn validate_shape(&self) -> Result<(), MzTransportArtifactError> {
        let unsupported = MzTransportArtifactError::UnsupportedSemantics;
        if self.required_features != [MZ_TRANSPORT_ARTIFACT_FEATURE] {
            return Err(unsupported("required features"));
        }
        if self.requests.is_empty() || self.results.len() != self.requests.len() {
            return Err(unsupported("one point result per request"));
        }
        if self.results.iter().any(|result| {
            result.atoms.len() != result.probabilities.len()
                || result.outcomes != self.query.outcomes
        }) {
            return Err(unsupported("point result shape"));
        }
        let nodes = self.graph.node_count;
        if !self.variable_names.is_empty()
            && (u32::try_from(self.variable_names.len()).ok() != Some(nodes)
                || self.variable_names.iter().any(|name| name.trim().is_empty())
                || self.variable_names.iter().collect::<std::collections::BTreeSet<_>>().len()
                    != self.variable_names.len())
        {
            return Err(unsupported("variable names"));
        }
        Ok(())
    }

    /// Check a caller's variable names against the verified name mapping.
    ///
    /// # Errors
    /// [`MzTransportArtifactError::NamesMismatch`] unless `names` equals the
    /// stored mapping (an artifact without a mapping accepts none but the empty one).
    pub fn check_variable_names(&self, names: &[String]) -> Result<(), MzTransportArtifactError> {
        if self.variable_names.as_slice() == names {
            Ok(())
        } else {
            Err(MzTransportArtifactError::NamesMismatch)
        }
    }

    /// Encode as CBOR.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self).and_then(|bytes| {
            antecedent_io_core::compiled_study::export_family_artifact(
                FAMILY_KIND,
                &[&self.premises_digest, &self.data_digest, &self.evidence_digest],
                &bytes,
            )
        })
    }

    /// Decode, refusing any other version before the payload is interpreted.
    ///
    /// # Errors
    /// [`IoError::UnsupportedVersion`], or a decoding or shape failure.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            if version == MZ_TRANSPORT_ARTIFACT_VERSION {
                Ok(())
            } else {
                Err(IoError::UnsupportedVersion { version })
            }
        })?;
        wire.validate_shape()?;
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
        limits: &MzTransportConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(), MzTransportArtifactError> {
        let exceeded = MzTransportArtifactError::LimitsExceeded;
        if let Some(what) =
            crate::search_bounds(self.search_operations, self.search_depth, limits.search)
        {
            return Err(exceeded(what));
        }
        // The replay runs under the producer's stored memory cap, so the consumer's
        // own limit (its consume limits and the context's hard limit) must cover it.
        // Refusing here, before any work, is a limits refusal the caller can retry
        // with a larger budget, not a claim that the proof is invalid.
        let memory_cap = ctx
            .memory_limit_bytes()
            .map_or(limits.search_memory_bytes, |hard| hard.min(limits.search_memory_bytes));
        if self.proof.search.memory_limit_bytes > memory_cap {
            return Err(exceeded("search memory limit"));
        }
        let replay = limits.replay();
        if let Some(what) = replay.budget(
            ctx,
            self.operation_limit,
            self.depth_limit,
            self.max_support_rows,
            self.laws.len(),
        ) {
            return Err(exceeded(what));
        }
        if self.requests.len() > limits.max_requests {
            return Err(exceeded("request count"));
        }
        if self.uncertainty.replicates_requested > limits.max_bootstrap_replicates {
            return Err(exceeded("bootstrap replicates"));
        }
        if let Some(what) = replay.law_cells(ctx, &self.laws, true) {
            return Err(exceeded(what));
        }
        Ok(())
    }

    /// Decode and recheck everything under the consumer's limits, then recompute
    /// every point and contrast. No external provider is accessed.
    ///
    /// # Errors
    /// Any reconstruction failure, an evaluation refusal, a point or contrast that
    /// does not replay, or bookkeeping that contradicts the support decision.
    pub fn consume_with_limits(
        bytes: &[u8],
        limits: MzTransportConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedMzTransport, IoError> {
        Self::consume_checked(bytes, limits, ctx)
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
        limits: MzTransportConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<ConsumedMzTransport, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_with_limits(bytes, limits, ctx)
        })
    }

    fn consume_checked(
        bytes: &[u8],
        limits: MzTransportConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedMzTransport, IoError> {
        let wire = Self::decode(bytes)?;
        wire.check_limits(&limits, ctx)?;
        crate::require_digest(
            &wire.premises_digest,
            wire.expected_premises_digest(),
            std::convert::identity,
            || MzTransportArtifactError::PremisesMismatch.into(),
        )?;
        let catalog = wire.catalog.to_catalog()?;
        crate::require_digest(
            &wire.data_digest,
            data_digest(&catalog, &wire.laws),
            std::convert::identity,
            || MzTransportArtifactError::DataIdentityMismatch.into(),
        )?;
        // The stored limits and the proof's search receipt are one fact.
        if wire.search_operations != wire.proof.search.operations_limit
            || wire.search_depth != wire.proof.search.depth_limit
        {
            return Err(MzTransportArtifactError::UnsupportedSemantics(
                "search limits differ from the proof's search receipt",
            )
            .into());
        }
        let graph = admg_from_wire(&wire.graph)?;
        let query = wire.query.to_query();
        let arena = expr_arena_from_wire(&wire.expression)?;
        let derivation = MzTransportDerivation::from_record_checked(
            &graph,
            &query,
            &catalog,
            &wire.proof,
            &arena,
            limits.search,
            ctx,
        )
        .map_err(MzTransportArtifactError::ProofMismatch)?;
        let functional = bind_mz_transport_catalog(&graph, &derivation, &catalog)
            .map_err(MzTransportArtifactError::CatalogBinding)?;
        if bindings_of(&functional) != wire.bindings {
            return Err(MzTransportArtifactError::BindingMismatch.into());
        }
        let laws = wire
            .laws
            .iter()
            .map(ExactLawWire::to_law)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| MzTransportArtifactError::LawInvalid(error.to_string()))?;
        let data = ExactTransportData::try_new(laws, limits.replay().support_rows(ctx))
            .map_err(|error| MzTransportArtifactError::LawInvalid(error.to_string()))?;
        let requests = wire.requests.iter().map(|r| request_of(r)).collect::<Vec<_>>();
        let point_problem = IntervalProblem {
            functional: &functional,
            data: &data,
            requests: &requests,
            limits: limits.evaluation,
        };
        let distributions = replay_points(&point_problem, &wire.results, ctx)?;
        let contrasts = mz_point_contrasts(&distributions)?;
        if !same_bits(&contrasts, &wire.contrasts) {
            return Err(MzTransportArtifactError::ContrastMismatch.into());
        }
        let producer_limits =
            ExactEvaluationLimits { operations: wire.operation_limit, depth: wire.depth_limit };
        let problem = IntervalProblem {
            functional: &functional,
            data: &data,
            requests: &requests,
            limits: producer_limits,
        };
        check_uncertainty(&problem, &wire.uncertainty, &wire.results, ctx)?;
        crate::require_digest(
            &wire.evidence_digest,
            wire.expected_evidence_digest(),
            std::convert::identity,
            || MzTransportArtifactError::EvidenceMismatch.into(),
        )?;
        Ok(ConsumedMzTransport { functional, data, requests, distributions, contrasts, wire })
    }

    /// [`Self::consume_with_limits`] under the default consumer limits.
    ///
    /// # Errors
    /// As [`Self::consume_with_limits`].
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn consume(bytes: &[u8], ctx: &ExecutionContext) -> Result<ConsumedMzTransport, IoError> {
        Self::consume_with_limits(bytes, MzTransportConsumeLimits::default(), ctx)
    }
}

/// The search limits a derivation's own receipt records.
fn derivation_limits(derivation: &MzTransportDerivation) -> SearchLimits {
    let receipt = derivation.search_record();
    SearchLimits { operations: receipt.operations_limit, depth: receipt.depth_limit }
}

/// The functional, transport data and requests an interval is bookkept for.
#[derive(Clone, Copy)]
struct IntervalProblem<'a> {
    functional: &'a BoundMzTransportFunctional,
    data: &'a ExactTransportData,
    requests: &'a [Assignment],
    limits: ExactEvaluationLimits,
}

fn replay_points(
    problem: &IntervalProblem<'_>,
    points: &[MzTransportPointWire],
    ctx: &ExecutionContext,
) -> Result<Vec<ExactDistribution>, IoError> {
    let IntervalProblem { functional, data, requests, limits } = *problem;
    requests
        .iter()
        .zip(points)
        .map(|(request, stored)| {
            let distribution = antecedent_estimate::evaluate_exact_mz_transport(
                functional,
                data.clone(),
                request.clone(),
                limits,
                ctx,
            )
            .map_err(|error| antecedent_estimate::refuse_eval(&error))?;
            if !stored.replays(&MzTransportPointWire::from_distribution(&distribution)) {
                return Err(MzTransportArtifactError::PointMismatch.into());
            }
            Ok(distribution)
        })
        .collect()
}

/// Re-derive the interval bookkeeping and check the stored one against it.
///
/// Exact laws are point-only. Counted laws without an estimator run carry the
/// closed-route bookkeeping ([`MzUncertaintyWire::not_supported`]) with the
/// declared-sampling reason recomputed from the catalog and laws. An internal
/// estimator run carries its seed and replicate spec and must recompute bit
/// for bit.
fn check_uncertainty(
    problem: &IntervalProblem<'_>,
    stored: &MzUncertaintyWire,
    results: &[MzTransportPointWire],
    ctx: &ExecutionContext,
) -> Result<(), IoError> {
    let IntervalProblem { functional, data, .. } = *problem;
    let bad = |what| Err(MzTransportArtifactError::UncertaintyMismatch(what).into());
    if data.laws().iter().any(|law| law.empirical_counts().is_none()) {
        return if *stored == MzUncertaintyWire::point_only() {
            Ok(())
        } else {
            bad("exact laws carry no interval")
        };
    }
    let Some(seed) = stored.seed else {
        let reason = antecedent_estimate::mz_interval_withheld_reason(functional, data)?;
        return if same_bits(stored, &MzUncertaintyWire::not_supported(reason)) {
            Ok(())
        } else {
            bad("closed interval route bookkeeping")
        };
    };
    recompute_interval(problem, stored, seed, results, ctx)
}

/// Recompute a stored estimator run bit for bit.
fn recompute_interval(
    problem: &IntervalProblem<'_>,
    stored: &MzUncertaintyWire,
    seed: u64,
    results: &[MzTransportPointWire],
    ctx: &ExecutionContext,
) -> Result<(), IoError> {
    let IntervalProblem { functional, data, requests, limits } = *problem;
    let bad = |what| Err(MzTransportArtifactError::UncertaintyMismatch(what).into());
    let (Some(coverage), true) = (
        stored.coverage_target,
        stored.method.as_deref() == Some(antecedent_estimate::PERCENTILE_BOOTSTRAP),
    ) else {
        return bad("interval run spec");
    };
    if !(coverage.is_finite() && 0.0 < coverage && coverage < 1.0)
        || stored.replicates_requested < 2
        || results.len() != requests.len()
    {
        return bad("interval run spec");
    }
    let mut replay = ctx.clone();
    replay.rng = antecedent_core::RngFactory::from_seed(seed);
    let run = antecedent_estimate::mz_transport_bootstrap_interval(
        functional,
        data,
        requests,
        limits,
        stored.replicates_requested,
        coverage,
        &replay,
    )?;
    let expected =
        MzUncertaintyWire::from_bootstrap(&run, stored.replicates_requested, coverage, seed);
    if same_bits(stored, &expected) { Ok(()) } else { bad("interval does not recompute") }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "mz_transport";

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn mz_transport_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            MzTransportArtifactWire::consume_with_limits(
                support::bytes(),
                MzTransportConsumeLimits::default(),
                &ctx,
            ),
            MzTransportArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                MzTransportConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            MzTransportArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                MzTransportConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            MzTransportArtifactWire::decode(support::bytes()),
            MzTransportArtifactWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            MzTransportArtifactWire::decode_expecting(support::bytes(), &support::other()),
        );
    }
}
