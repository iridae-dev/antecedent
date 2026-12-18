//! Independent point-result artifacts for ADMG conditional transport .
//!
//! Format version 2 (`checked_admg_conditional_point_v2`). A consumer trusts
//! nothing in the artifact. Before any work (before either digest is hashed) it
//! refuses stored limits above its own maxima and a graph or query above the
//! route's size bounds. It then checks the premises digest (graph, selections, query,
//! proof, expression arena, search and evaluation limits, requests, variable
//! names) and the separate data-identity digest (the whole catalog and every
//! law's snapshot), re-checks the proof with the independent checkers under the
//! PRODUCER's stored search limits (every rule-2 move, the maximality of the
//! moved set, the reduced joint's sID proof), re-decides the query under those
//! same limits and requires the identical record, re-binds the joint to the
//! stored catalog and compares the cited leaves, re-validates the laws and
//! recomputes every conditional point bit for bit.
//!
//! The consumer is independent of the artifact, not of the implementation: it
//! re-runs the same decision procedure and the same exact evaluator as the
//! producer. Only the proof check ([`ConditionalTransportDerivation::from_record_checked`]:
//! the augmented-graph rule-2 criterion and the sID checker) is code distinct
//! from the search that produced the proof. The reduction check in the
//! consumer path only polls cancellation; it is at most a few separation
//! tests over a graph already refused above the route's size bounds.
//!
//! Proven obstructions travel in a separate format
//! (`checked_admg_conditional_obstruction_v1`,
//! [`AdmgConditionalObstructionWire`]): the proof record and its exactly
//! re-verified two-model witness, with no catalog or law.
//!
//! What replay does NOT protect against: laws that are not the populations'
//! real laws (the data digest names snapshots, it does not authenticate them),
//! a causal graph or selection diagram that is wrong about the world (the
//! identification is conditional on it), a bug shared by producer and consumer
//! (in the search or in the evaluator: both sides compute the same wrong
//! value, so it replays identically), and a re-sealed artifact whose every
//! premise was consistently replaced: the digests are integrity checks, not
//! signatures, so the consumer re-derives everything and a consistent forgery is
//! simply a different, correctly checked analysis.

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
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{
    BoundConditionalTransportFunctional, ClassicalTransportQuery,
    ConditionalNonTransportabilityProof, ConditionalNonTransportabilityRecord,
    ConditionalTransportDecision, ConditionalTransportDerivation, ConditionalTransportQuery,
    ConditionalTransportRecord, IdentificationError, admg_conditional_refusal,
    decide_admg_conditional_transport,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The artifact format this reader writes and accepts.
pub const ADMG_CONDITIONAL_ARTIFACT_VERSION: u32 = 2;
/// The feature marker of the accepted format.
pub const ADMG_CONDITIONAL_ARTIFACT_FEATURE: &str = "checked_admg_conditional_point_v2";
/// The only uncertainty claim of this route: exact laws, a point, no interval.
pub const ADMG_CONDITIONAL_POINT_ONLY: &str = "point_only";

pub use antecedent_io_core::transport_errors::AdmgConditionalArtifactError;
/// A conditional-route identification error as the io error a caller sees: the
/// record's `reason=<code>: <detail>: ...` refusal when the route owns it.
#[must_use]
// doc(hidden): the facade maps refusals through it.
#[doc(hidden)]
pub fn admg_conditional_identification_error(error: IdentificationError) -> IoError {
    match admg_conditional_refusal(&error) {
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
pub struct AdmgConditionalConsumeLimits {
    /// Largest search limits the consumer replays under.
    pub search: SearchLimits,
    /// Exact-evaluation operation and depth limits of the point replay.
    pub evaluation: ExactEvaluationLimits,
    /// Largest support the replayed laws may materialize; `None` derives it from the context.
    pub max_support_rows: Option<usize>,
    /// Most laws an artifact may carry; `None` derives it from the context.
    pub max_laws: Option<usize>,
    /// Most cells one stored law may carry; `None` derives it from the context.
    pub max_law_cells: Option<usize>,
    /// Most requests an artifact may carry.
    pub max_requests: usize,
    /// Most observed variables an artifact may declare.
    pub max_observed: usize,
    /// Most treatments an artifact may declare.
    pub max_treatments: usize,
    /// Most conditioned variables an artifact may declare.
    pub max_conditioned: usize,
    /// Most levels of one latent variable in a stored witness.
    pub max_latent_levels: usize,
}

impl Default for AdmgConditionalConsumeLimits {
    fn default() -> Self {
        Self {
            search: antecedent_identify::ADMG_CONDITIONAL_DEFAULT_LIMITS,
            evaluation: ExactEvaluationLimits::default(),
            max_support_rows: None,
            max_laws: None,
            max_law_cells: None,
            max_requests: 64,
            max_observed: antecedent_identify::ADMG_CONDITIONAL_MAX_OBSERVED,
            max_treatments: antecedent_identify::ADMG_CONDITIONAL_MAX_TREATMENTS,
            max_conditioned: antecedent_identify::ADMG_CONDITIONAL_MAX_CONDITIONED,
            max_latent_levels: antecedent_identify::CONDITIONAL_WITNESS_MAX_LATENT_LEVELS,
        }
    }
}

impl AdmgConditionalConsumeLimits {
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

/// Portable conditional query.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AdmgConditionalQueryWire {
    /// Outcomes.
    pub outcomes: Vec<u32>,
    /// Treatments.
    pub treatments: Vec<u32>,
    /// Conditioned coordinates.
    pub conditioned_on: Vec<u32>,
    /// Source population holding every experiment.
    pub source: String,
    /// Target population.
    pub target: String,
}

impl AdmgConditionalQueryWire {
    /// Encode a query.
    #[must_use]
    pub fn from_query(query: &ConditionalTransportQuery) -> Self {
        let raw = |v: &[VariableId]| v.iter().map(|v| v.raw()).collect::<Vec<_>>();
        Self {
            outcomes: raw(&query.base.outcomes),
            treatments: raw(&query.base.treatments),
            conditioned_on: raw(&query.conditioned_on),
            source: query.base.source.to_string(),
            target: query.base.target.to_string(),
        }
    }
    /// Decode. Validation happens when the query is re-checked.
    #[must_use]
    pub fn to_query(&self) -> ConditionalTransportQuery {
        let ids = |raw: &[u32]| raw.iter().copied().map(VariableId::from_raw).collect::<Arc<[_]>>();
        ConditionalTransportQuery {
            base: ClassicalTransportQuery {
                outcomes: ids(&self.outcomes),
                treatments: ids(&self.treatments),
                source: Arc::from(self.source.as_str()),
                target: Arc::from(self.target.as_str()),
            },
            conditioned_on: ids(&self.conditioned_on),
        }
    }
}

/// Conditional point distribution in atom order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AdmgConditionalPointWire {
    /// Outcome coordinates.
    pub outcomes: Vec<u32>,
    /// Complete outcome assignments.
    pub atoms: Vec<Vec<ValueWire>>,
    /// Point probabilities.
    pub probabilities: Vec<f64>,
}

impl AdmgConditionalPointWire {
    /// Encode a distribution.
    #[must_use]
    pub fn from_distribution(distribution: &ExactDistribution) -> Self {
        Self {
            outcomes: distribution.outcomes.iter().map(|v| v.raw()).collect(),
            atoms: distribution
                .atoms
                .iter()
                .map(|atom| atom.iter().map(ValueWire::from_value).collect())
                .collect(),
            probabilities: distribution.probabilities.to_vec(),
        }
    }

    /// Bit-exact replay; non-finite probabilities fail closed.
    fn replays(&self, recomputed: &Self) -> bool {
        self.outcomes == recomputed.outcomes
            && self.atoms == recomputed.atoms
            && self.probabilities.len() == recomputed.probabilities.len()
            && self.probabilities.iter().zip(&recomputed.probabilities).all(|(stored, fresh)| {
                stored.is_finite() && fresh.is_finite() && stored.to_bits() == fresh.to_bits()
            })
    }
}

/// Versioned conditional point execution with every premise needed for replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdmgConditionalArtifactWire {
    /// Independent format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Causal graph.
    pub graph: AdmgWire,
    /// Selection targets of the diagram, sorted.
    pub selections: Vec<u32>,
    /// The conditional query.
    pub query: AdmgConditionalQueryWire,
    /// Search operation limit the producer decided under.
    pub search_operations: usize,
    /// Search depth limit the producer decided under.
    pub search_depth: usize,
    /// Checked proof: rule-2 moves, remaining set and the reduced joint's sID record.
    pub proof: ConditionalTransportRecord,
    /// Expression arena of the reduced joint's derivation.
    pub expression: ExprArenaWire,
    /// `(population, regime)` of every leaf of the bound joint, sorted.
    pub bindings: Vec<(String, Option<u32>)>,
    /// Evidence catalog.
    pub catalog: EvidenceCatalogWire,
    /// Exact laws in canonical order.
    pub laws: Vec<ExactLawWire>,
    /// Support budget the producer evaluated under.
    pub max_support_rows: usize,
    /// Requests binding the treatments and conditioned variables.
    pub requests: Vec<Vec<(u32, ValueWire)>>,
    /// Evaluation operation limit.
    pub operation_limit: usize,
    /// Evaluation depth limit.
    pub depth_limit: usize,
    /// Variable name of every graph coordinate, or empty.
    pub variable_names: Vec<String>,
    /// Conditional point of every request, in request order.
    pub results: Vec<AdmgConditionalPointWire>,
    /// The uncertainty claim; always [`ADMG_CONDITIONAL_POINT_ONLY`].
    pub uncertainty: String,
    /// Digest of the canonical premises.
    pub premises_digest: String,
    /// Digest of the data identity (refresh-replaceable snapshot ids).
    pub data_digest: String,
    /// Digest of the whole stored artifact but this field: the laws' probabilities, the
    /// requests, the limits and the reported points that the other two digests leave out.
    pub evidence_digest: String,
}

/// Everything a replay reconstructed and recomputed.
pub struct ConsumedAdmgConditional {
    /// The re-checked, re-bound functional.
    pub functional: BoundConditionalTransportFunctional,
    /// The rebuilt selection diagram.
    pub diagram: SelectionDiagram,
    /// The re-validated laws.
    pub data: ExactTransportData,
    /// The requests.
    pub requests: Vec<Assignment>,
    /// The recomputed conditional point of every request.
    pub distributions: Vec<ExactDistribution>,
    /// The decoded artifact.
    pub wire: AdmgConditionalArtifactWire,
}

#[derive(Serialize)]
struct PremisesView<'a> {
    tag: &'static str,
    graph: AdmgWire,
    selections: &'a [u32],
    query: &'a AdmgConditionalQueryWire,
    proof: &'a ConditionalTransportRecord,
    expression: &'a ExprArenaWire,
    search: (usize, usize),
    evaluation: (usize, usize, usize),
    requests: &'a [Vec<(u32, ValueWire)>],
    variable_names: &'a [String],
}

/// The whole evidence catalog (environments, regimes, bindings with their
/// snapshot and dataset ids), the sorted `(regime, snapshot, dataset)` of every
/// binding and the `(population, regime, snapshot)` of every law.
fn data_digest(catalog: &EvidenceCatalog, laws: &[ExactLawWire]) -> Result<String, IoError> {
    let bindings = crate::exact_transport_laws::sorted_catalog_bindings(catalog);
    let snapshots = crate::exact_transport_laws::sorted_law_snapshots(laws);
    crate::digest_hex(
        IdentityDomain::TransportCertificate,
        &(
            "admg_conditional_data_v1",
            EvidenceCatalogWire::from_catalog(catalog),
            bindings,
            snapshots,
        ),
    )
}

fn bindings_of(functional: &BoundConditionalTransportFunctional) -> Vec<(String, Option<u32>)> {
    functional.cited_leaves().into_iter().map(|(p, r)| (p.to_string(), r)).collect()
}

fn request_wire(request: &Assignment) -> Vec<(u32, ValueWire)> {
    request.entries().iter().map(|(v, x)| (v.raw(), ValueWire::from_value(x))).collect()
}

fn request_of(wire: &[(u32, ValueWire)]) -> Assignment {
    Assignment::from_pairs(wire.iter().map(|(v, x)| (VariableId::from_raw(*v), x.to_value())))
}

fn refuse_other_version(version: u32, expected: u32) -> Result<(), IoError> {
    if version == expected {
        Ok(())
    } else {
        Err(AdmgConditionalArtifactError::UnsupportedVersion { version }.into())
    }
}

/// A stored name mapping is empty or names every one of `nodes` coordinates
/// once, with no blank name.
fn variable_names_valid(names: &[String], nodes: u32) -> bool {
    names.is_empty()
        || (u32::try_from(names.len()).ok() == Some(nodes)
            && names.iter().all(|name| !name.trim().is_empty())
            && names.iter().collect::<std::collections::BTreeSet<_>>().len() == names.len())
}

/// The checked premises and results an artifact is built from.
pub struct AdmgConditionalArtifactInput<'a> {
    /// The selection diagram the functional was decided on.
    pub diagram: &'a SelectionDiagram,
    /// The checked, catalog-bound functional.
    pub functional: &'a BoundConditionalTransportFunctional,
    /// Search limits the functional was decided under.
    pub search: SearchLimits,
    /// Retained exact laws.
    pub data: &'a ExactTransportData,
    /// Requests, in order.
    pub requests: &'a [Assignment],
    /// Evaluation limits.
    pub limits: ExactEvaluationLimits,
    /// Variable name of every graph coordinate, or empty.
    pub variable_names: &'a [String],
    /// The conditional point of every request.
    pub results: &'a [ExactDistribution],
}

impl AdmgConditionalArtifactWire {
    /// Build an artifact from checked premises and points. Counted laws are
    /// refused. Search limits are the caller's declaration.
    ///
    /// # Errors
    /// The premises do not encode, exceed the route's bounds, or the results are
    /// inconsistent.
    pub fn checked(input: &AdmgConditionalArtifactInput<'_>) -> Result<Self, IoError> {
        if input.data.laws().iter().any(|law| law.empirical_counts().is_some()) {
            return Err(AdmgConditionalArtifactError::CountedLawsUnsupported.into());
        }
        let derivation = input.functional.derivation();
        let laws = canonical_laws(input.data)?;
        let selections = antecedent_core::canonical_order::multiset(
            input.diagram.selection_targets().iter().map(|v| v.raw()).collect::<Vec<_>>(),
        );
        let mut wire = Self {
            version: ADMG_CONDITIONAL_ARTIFACT_VERSION,
            required_features: vec![ADMG_CONDITIONAL_ARTIFACT_FEATURE.into()],
            graph: admg_to_wire(input.diagram.causal_graph())?,
            selections,
            query: AdmgConditionalQueryWire::from_query(derivation.query()),
            search_operations: input.search.operations,
            search_depth: input.search.depth,
            proof: derivation.to_record(),
            expression: expr_arena_to_wire(derivation.joint().arena())?,
            bindings: bindings_of(input.functional),
            catalog: EvidenceCatalogWire::from_catalog(input.functional.catalog()),
            data_digest: data_digest(input.functional.catalog(), &laws)?,
            laws,
            max_support_rows: input.data.max_support_rows(),
            requests: input.requests.iter().map(request_wire).collect(),
            operation_limit: input.limits.operations,
            depth_limit: input.limits.depth,
            variable_names: input.variable_names.to_vec(),
            results: input
                .results
                .iter()
                .map(AdmgConditionalPointWire::from_distribution)
                .collect(),
            uncertainty: ADMG_CONDITIONAL_POINT_ONLY.into(),
            premises_digest: String::new(),
            evidence_digest: String::new(),
        };
        wire.premises_digest = wire.expected_premises_digest()?;
        wire.evidence_digest = wire.expected_evidence_digest()?;
        wire.validate_shape()?;
        Ok(wire)
    }

    /// The evidence digest the stored artifact should carry.
    ///
    /// # Errors
    /// The artifact does not encode.
    pub fn expected_evidence_digest(&self) -> Result<String, IoError> {
        crate::evidence_digest::evidence_digest("admg_conditional_evidence_v2", self, |wire| {
            wire.evidence_digest = String::new();
        })
    }

    fn premises_view(&self) -> PremisesView<'_> {
        let mut graph = self.graph.clone();
        graph.directed =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.directed));
        graph.bidirected =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.bidirected));
        PremisesView {
            tag: "admg_conditional_point_v1",
            graph,
            selections: &self.selections,
            query: &self.query,
            proof: &self.proof,
            expression: &self.expression,
            search: (self.search_operations, self.search_depth),
            evaluation: (self.operation_limit, self.depth_limit, self.max_support_rows),
            requests: &self.requests,
            variable_names: &self.variable_names,
        }
    }

    /// The digest the stored premises should carry. Recomputing it grants
    /// nothing: a consumer still re-checks every premise.
    ///
    /// # Errors
    /// The premises do not encode.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        crate::digest_hex(IdentityDomain::TransportCertificate, &self.premises_view())
    }

    /// The data-identity digest the stored snapshot ids should carry.
    ///
    /// # Errors
    /// The catalog does not decode or the digest does not encode.
    pub fn expected_data_digest(&self) -> Result<String, IoError> {
        data_digest(&self.catalog.to_catalog()?, &self.laws)
    }

    fn validate_shape(&self) -> Result<(), AdmgConditionalArtifactError> {
        let unsupported = AdmgConditionalArtifactError::UnsupportedSemantics;
        if self.required_features != [ADMG_CONDITIONAL_ARTIFACT_FEATURE] {
            return Err(unsupported("required features"));
        }
        if self.uncertainty != ADMG_CONDITIONAL_POINT_ONLY
            || self.laws.iter().any(|law| law.empirical_counts.is_some())
        {
            return Err(AdmgConditionalArtifactError::CountedLawsUnsupported);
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
        if !variable_names_valid(&self.variable_names, self.graph.node_count) {
            return Err(unsupported("variable names"));
        }
        Ok(())
    }

    /// Check a caller's variable names against the verified name mapping.
    ///
    /// # Errors
    /// [`AdmgConditionalArtifactError::NamesMismatch`] unless `names` equals the
    /// stored mapping.
    pub fn check_variable_names(
        &self,
        names: &[String],
    ) -> Result<(), AdmgConditionalArtifactError> {
        if self.variable_names.as_slice() == names {
            Ok(())
        } else {
            Err(AdmgConditionalArtifactError::NamesMismatch)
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
    /// [`AdmgConditionalArtifactError::UnsupportedVersion`] for another
    /// version, or a decoding or shape failure.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        let family = antecedent_io_core::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            refuse_other_version(version, ADMG_CONDITIONAL_ARTIFACT_VERSION)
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
        limits: &AdmgConditionalConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(), AdmgConditionalArtifactError> {
        let exceeded = AdmgConditionalArtifactError::LimitsExceeded;
        // The route's size bounds, checked before any digest is hashed: an
        // oversized graph or query is never decoded further or re-checked.
        let nodes = usize::try_from(self.graph.node_count).unwrap_or(usize::MAX);
        let max_edges = nodes.saturating_mul(nodes.saturating_sub(1));
        if nodes > limits.max_observed
            || self.graph.directed.len() > max_edges
            || self.graph.bidirected.len() > max_edges
            || self.selections.len() > nodes
        {
            return Err(exceeded("graph size"));
        }
        if self.query.outcomes.len() > nodes
            || self.query.treatments.len() > limits.max_treatments
            || self.query.conditioned_on.len() > limits.max_conditioned
            || self.proof.conditioned_on.len() > limits.max_conditioned
            || self.proof.moves.len() + self.proof.remaining.len() > limits.max_conditioned
        {
            return Err(exceeded("query size"));
        }
        if let Some(what) =
            crate::search_bounds(self.search_operations, self.search_depth, limits.search)
        {
            return Err(exceeded(what));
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
        if let Some(what) = replay.law_cells(ctx, &self.laws, false) {
            return Err(exceeded(what));
        }
        Ok(())
    }

    /// Decode and recheck everything under the consumer's limits, replaying the
    /// proof and the decision under the producer's stored search limits, then
    /// recompute every point. No external provider is accessed.
    ///
    /// # Errors
    /// Any reconstruction failure (a typed [`AdmgConditionalArtifactError`]), an
    /// evaluation refusal, or a point that does not replay bit for bit.
    pub fn consume_with_limits(
        bytes: &[u8],
        limits: AdmgConditionalConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedAdmgConditional, IoError> {
        let wire = Self::decode(bytes)?;
        wire.check_limits(&limits, ctx)?;
        crate::require_digest(
            &wire.premises_digest,
            wire.expected_premises_digest(),
            std::convert::identity,
            || AdmgConditionalArtifactError::PremisesMismatch.into(),
        )?;
        let catalog = wire.catalog.to_catalog()?;
        crate::require_digest(
            &wire.data_digest,
            data_digest(&catalog, &wire.laws),
            std::convert::identity,
            || AdmgConditionalArtifactError::DataIdentityMismatch.into(),
        )?;
        let graph = admg_from_wire(&wire.graph)?;
        let diagram = SelectionDiagram::try_new(
            graph,
            wire.selections.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>(),
        )
        .map_err(|_| AdmgConditionalArtifactError::UnsupportedSemantics("selection diagram"))?;
        let query = wire.query.to_query();
        let arena = expr_arena_from_wire(&wire.expression)?;
        let stored = SearchLimits { operations: wire.search_operations, depth: wire.search_depth };
        let derivation = ConditionalTransportDerivation::from_record_checked(
            wire.proof.clone(),
            arena,
            &diagram,
            &query,
            stored,
            ctx,
        )
        .map_err(AdmgConditionalArtifactError::ProofMismatch)?;
        // The producer's decision replays under its own stored limits.
        let decided = decide_admg_conditional_transport(&diagram, &query, &catalog, stored, ctx)
            .map_err(AdmgConditionalArtifactError::ProofMismatch)?;
        let ConditionalTransportDecision::Identified(decided) = decided else {
            return Err(AdmgConditionalArtifactError::ReplayMismatch("the decision").into());
        };
        if crate::to_cbor(&decided.derivation().to_record())? != crate::to_cbor(&wire.proof)? {
            return Err(AdmgConditionalArtifactError::ReplayMismatch("the derivation").into());
        }
        let functional = derivation
            .bind_catalog(&catalog)
            .map_err(AdmgConditionalArtifactError::ProofMismatch)?;
        if bindings_of(&functional) != wire.bindings {
            return Err(AdmgConditionalArtifactError::ReplayMismatch("the leaf bindings").into());
        }
        let laws = wire
            .laws
            .iter()
            .map(ExactLawWire::to_law)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| AdmgConditionalArtifactError::LawInvalid(error.to_string()))?;
        let data = ExactTransportData::try_new(laws, wire.max_support_rows)
            .map_err(|error| AdmgConditionalArtifactError::LawInvalid(error.to_string()))?;
        let requests = wire.requests.iter().map(|r| request_of(r)).collect::<Vec<_>>();
        let evaluation =
            ExactEvaluationLimits { operations: wire.operation_limit, depth: wire.depth_limit };
        let mut distributions = Vec::with_capacity(requests.len());
        for (request, stored) in requests.iter().zip(&wire.results) {
            let distribution = antecedent_estimate::prepare_exact_admg_conditional_transport(
                &functional,
                data.clone(),
                request,
                evaluation,
                ctx,
            )
            .and_then(|plan| plan.evaluate(ctx))?;
            if !stored.replays(&AdmgConditionalPointWire::from_distribution(&distribution)) {
                return Err(AdmgConditionalArtifactError::ReplayMismatch("a point").into());
            }
            distributions.push(distribution);
        }
        crate::require_digest(
            &wire.evidence_digest,
            wire.expected_evidence_digest(),
            std::convert::identity,
            || AdmgConditionalArtifactError::EvidenceMismatch.into(),
        )?;
        Ok(ConsumedAdmgConditional { functional, diagram, data, requests, distributions, wire })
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
        limits: AdmgConditionalConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<ConsumedAdmgConditional, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_with_limits(bytes, limits, ctx)
        })
    }
}

/// The obstruction format this reader writes and accepts.
pub const ADMG_CONDITIONAL_OBSTRUCTION_VERSION: u32 = 1;
/// The feature marker of the accepted obstruction format.
pub const ADMG_CONDITIONAL_OBSTRUCTION_FEATURE: &str = "checked_admg_conditional_obstruction_v1";

/// Versioned proven obstruction: the diagram, the query and the proof record
/// (moves, remaining set, the reduced joint's s-hedge and the two-model
/// witness). A consumer re-verifies the witness by exact enumeration and
/// re-checks the moves and the s-hedge; it trusts nothing stored.
///
/// The witness is self-certifying, so no decision is replayed and no catalog
/// or law is stored: two models that agree on every source experimental law
/// and on the target observational law, and differ on the query, refute every
/// formula over any catalog of those laws. The consumer runs the same verifier
/// code as the producer (independent of the artifact, not of the
/// implementation); the test suites re-check witnesses with separate code.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AdmgConditionalObstructionWire {
    /// Independent format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Causal graph.
    pub graph: AdmgWire,
    /// Selection targets of the diagram, sorted.
    pub selections: Vec<u32>,
    /// The conditional query.
    pub query: AdmgConditionalQueryWire,
    /// The proof record.
    pub proof: ConditionalNonTransportabilityRecord,
    /// Variable name of every graph coordinate, or empty.
    pub variable_names: Vec<String>,
    /// Digest of the canonical premises (graph, selections, query, proof, names).
    pub premises_digest: String,
}

/// A consumed obstruction: the re-verified proof and its diagram.
pub struct ConsumedAdmgConditionalObstruction {
    /// The re-verified proof.
    pub proof: ConditionalNonTransportabilityProof,
    /// The rebuilt selection diagram.
    pub diagram: SelectionDiagram,
    /// The decoded artifact.
    pub wire: AdmgConditionalObstructionWire,
}

#[derive(Serialize)]
struct ObstructionPremisesView<'a> {
    tag: &'static str,
    graph: AdmgWire,
    selections: &'a [u32],
    query: &'a AdmgConditionalQueryWire,
    proof: &'a ConditionalNonTransportabilityRecord,
    variable_names: &'a [String],
}

impl AdmgConditionalObstructionWire {
    /// Build an obstruction artifact from a proof decided on `diagram`; the
    /// proof is re-checked before it is written.
    ///
    /// # Errors
    /// The proof does not re-check on `diagram`, or the premises do not encode.
    pub fn checked(
        diagram: &SelectionDiagram,
        proof: &ConditionalNonTransportabilityProof,
        variable_names: &[String],
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        proof
            .recheck(diagram, proof.query(), ctx)
            .map_err(AdmgConditionalArtifactError::ProofMismatch)?;
        let selections = antecedent_core::canonical_order::multiset(
            diagram.selection_targets().iter().map(|v| v.raw()).collect::<Vec<_>>(),
        );
        let mut wire = Self {
            version: ADMG_CONDITIONAL_OBSTRUCTION_VERSION,
            required_features: vec![ADMG_CONDITIONAL_OBSTRUCTION_FEATURE.into()],
            graph: admg_to_wire(diagram.causal_graph())?,
            selections,
            query: AdmgConditionalQueryWire::from_query(proof.query()),
            proof: proof.to_record(),
            variable_names: variable_names.to_vec(),
            premises_digest: String::new(),
        };
        wire.premises_digest = wire.expected_premises_digest()?;
        wire.validate_shape()?;
        Ok(wire)
    }

    /// The digest the stored premises should carry. Recomputing it grants
    /// nothing: a consumer still re-verifies the witness.
    ///
    /// # Errors
    /// The premises do not encode.
    pub fn expected_premises_digest(&self) -> Result<String, IoError> {
        let mut graph = self.graph.clone();
        graph.directed =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.directed));
        graph.bidirected =
            antecedent_core::canonical_order::multiset(std::mem::take(&mut graph.bidirected));
        crate::digest_hex(
            IdentityDomain::TransportCertificate,
            &ObstructionPremisesView {
                tag: "admg_conditional_obstruction_v1",
                graph,
                selections: &self.selections,
                query: &self.query,
                proof: &self.proof,
                variable_names: &self.variable_names,
            },
        )
    }

    fn validate_shape(&self) -> Result<(), AdmgConditionalArtifactError> {
        let unsupported = AdmgConditionalArtifactError::UnsupportedSemantics;
        if self.required_features != [ADMG_CONDITIONAL_OBSTRUCTION_FEATURE] {
            return Err(unsupported("required features"));
        }
        if !variable_names_valid(&self.variable_names, self.graph.node_count) {
            return Err(unsupported("variable names"));
        }
        Ok(())
    }

    /// The route's size bounds, checked before any digest is hashed.
    fn check_bounds(
        &self,
        limits: &AdmgConditionalConsumeLimits,
    ) -> Result<(), AdmgConditionalArtifactError> {
        let exceeded = AdmgConditionalArtifactError::LimitsExceeded;
        let nodes = usize::try_from(self.graph.node_count).unwrap_or(usize::MAX);
        let max_edges = nodes.saturating_mul(nodes.saturating_sub(1));
        if nodes > limits.max_observed
            || self.graph.directed.len() > max_edges
            || self.graph.bidirected.len() > max_edges
            || self.selections.len() > nodes
        {
            return Err(exceeded("graph size"));
        }
        if self.query.outcomes.len() > nodes
            || self.query.treatments.len() > limits.max_treatments
            || self.query.conditioned_on.len() > limits.max_conditioned
            || self.proof.moves.len() + self.proof.remaining.len() > limits.max_conditioned
        {
            return Err(exceeded("query size"));
        }
        // Witness shape bounds; the verifier also refuses any model whose
        // enumeration exceeds its work bound before any arithmetic.
        let witness = &self.proof.witness;
        for model in [&witness.first, &witness.second] {
            if model.latents.len() > max_edges
                || model.source.len() > nodes
                || model.target.len() > nodes
                || model.latents.iter().any(|l| l.probabilities.len() > limits.max_latent_levels)
            {
                return Err(exceeded("witness size"));
            }
        }
        Ok(())
    }

    /// Encode as CBOR.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self).and_then(|bytes| {
            antecedent_io_core::compiled_study::export_family_artifact(
                SECOND_FAMILY_KIND,
                &[&self.premises_digest],
                &bytes,
            )
        })
    }

    /// Decode, refusing any other version before the payload is interpreted.
    ///
    /// # Errors
    /// [`AdmgConditionalArtifactError::UnsupportedVersion`] for another
    /// version, or a decoding or shape failure.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        let family =
            antecedent_io_core::compiled_study::open_family_artifact(bytes, SECOND_FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            refuse_other_version(version, ADMG_CONDITIONAL_OBSTRUCTION_VERSION)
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

    /// Check a caller's variable names against the verified name mapping.
    ///
    /// # Errors
    /// [`AdmgConditionalArtifactError::NamesMismatch`] unless `names` equals the
    /// stored mapping.
    pub fn check_variable_names(
        &self,
        names: &[String],
    ) -> Result<(), AdmgConditionalArtifactError> {
        if self.variable_names.as_slice() == names {
            Ok(())
        } else {
            Err(AdmgConditionalArtifactError::NamesMismatch)
        }
    }

    /// Decode and re-verify: size bounds before any digest, the premises digest,
    /// then the proof from its record (the witness by exact enumeration, the
    /// moves and their maximality, the reduced joint's s-hedge).
    ///
    /// # Errors
    /// A typed [`AdmgConditionalArtifactError`]: consumer limits, premises
    /// mismatch, or a proof that does not verify (`invalid_derivation`).
    pub fn consume(
        bytes: &[u8],
        ctx: &ExecutionContext,
    ) -> Result<ConsumedAdmgConditionalObstruction, IoError> {
        Self::consume_within(bytes, &AdmgConditionalConsumeLimits::default(), ctx)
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
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<ConsumedAdmgConditionalObstruction, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume(bytes, ctx)
        })
    }

    /// [`Self::consume`] under the caller's intake bounds (observed, treatment,
    /// conditioned and latent-level counts); the proof still verifies against the
    /// caller's operations and the admission pool.
    ///
    /// # Errors
    /// As [`Self::consume`].
    pub fn consume_within(
        bytes: &[u8],
        limits: &AdmgConditionalConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedAdmgConditionalObstruction, IoError> {
        let wire = Self::decode(bytes)?;
        wire.check_bounds(limits)?;
        crate::require_digest(
            &wire.premises_digest,
            wire.expected_premises_digest(),
            std::convert::identity,
            || AdmgConditionalArtifactError::PremisesMismatch.into(),
        )?;
        let graph = admg_from_wire(&wire.graph)?;
        let diagram = SelectionDiagram::try_new(
            graph,
            wire.selections.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>(),
        )
        .map_err(|_| AdmgConditionalArtifactError::UnsupportedSemantics("selection diagram"))?;
        let query = wire.query.to_query();
        let proof = ConditionalNonTransportabilityProof::from_record_checked(
            wire.proof.clone(),
            &diagram,
            &query,
            ctx,
        )
        .map_err(AdmgConditionalArtifactError::ProofMismatch)?;
        Ok(ConsumedAdmgConditionalObstruction { proof, diagram, wire })
    }

    /// [`Self::consume_within`], admitting only the artifact the consumer retained: the bytes bind
    /// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_within_expecting(
        bytes: &[u8],
        limits: &AdmgConditionalConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<ConsumedAdmgConditionalObstruction, IoError> {
        antecedent_io_core::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_within(bytes, limits, ctx)
        })
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "admg_conditional_transport";

/// Kind of the study-container node that holds the encoding.
const SECOND_FAMILY_KIND: &str = "admg_conditional_transport_summary";

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn admg_conditional_transport_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            AdmgConditionalObstructionWire::consume(support::bytes(), &ctx),
            AdmgConditionalObstructionWire::consume_expecting(
                support::bytes(),
                &ctx,
                &support::matching_container(),
            ),
            AdmgConditionalObstructionWire::consume_expecting(
                support::bytes(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            AdmgConditionalArtifactWire::consume_with_limits(
                support::bytes(),
                AdmgConditionalConsumeLimits::default(),
                &ctx,
            ),
            AdmgConditionalArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                AdmgConditionalConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            AdmgConditionalArtifactWire::consume_with_limits_expecting(
                support::bytes(),
                AdmgConditionalConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            AdmgConditionalObstructionWire::consume_within(
                support::bytes(),
                &AdmgConditionalConsumeLimits::default(),
                &ctx,
            ),
            AdmgConditionalObstructionWire::consume_within_expecting(
                support::bytes(),
                &AdmgConditionalConsumeLimits::default(),
                &ctx,
                &support::matching_container(),
            ),
            AdmgConditionalObstructionWire::consume_within_expecting(
                support::bytes(),
                &AdmgConditionalConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            AdmgConditionalObstructionWire::decode(support::bytes()),
            AdmgConditionalObstructionWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            AdmgConditionalObstructionWire::decode_expecting(support::bytes(), &support::other()),
        );
        support::assert_binds(
            AdmgConditionalArtifactWire::decode(support::bytes()),
            AdmgConditionalArtifactWire::decode_expecting(
                support::bytes(),
                &support::matching_container(),
            ),
            AdmgConditionalArtifactWire::decode_expecting(support::bytes(), &support::other()),
        );
    }
}
