//! Transport of a response across the equivalence class a discovery run returned.
//!
//! A discovered structure is not a selection diagram: a CPDAG stands for every DAG of a
//! Markov equivalence class and the data do not say which member is true. This module is the
//! facade entry for the one thing that can honestly be said about a transport request over
//! such a class: the structural verdict of each member of the class, side by side, labelled
//! `structural_envelope`.
//!
//! * [`transport_discovered_structure`] reads a retained [`DiscoveryOutcome`] and the
//!   caller's declared selection targets and query, and returns a
//!   [`DiscoveredTransportReport`] (the envelope with the identities of the structure and
//!   result it was derived from) or a typed [`DiscoveredTransportRefusal`] that names every
//!   unresolved pair and every exhausted search bound.
//! * [`discover_and_transport`] runs static discovery on a table and then the transport
//!   request, so a request from data is one call. A refusal of the transport request does not
//!   discard the discovery: both are returned.
//! * [`discovered_transport_refusal`] renders a refusal on the shared external refusal
//!   surface.
//!
//! # What is and is not returned
//!
//! The envelope states which members the implemented structural rules certify and which
//! formulas they emit. It is not a point, an interval or a bound on an effect, and it carries
//! no probability: members are not weighted, and the true graph is a member only under
//! [`ENVELOPE_ASSUMPTIONS`], none of which this module can check. A CPDAG's members are DAGs.
//! A PAG's members are maximal ancestral graphs, each read as the most-confounded graph it is
//! compatible with: a circle endpoint is enumerated and never read as the absence of
//! confounding. A temporal structure is answered at a declared horizon in
//! [`super::discovered_transport_temporal`]. An unfinished search, an orientation conflict, a
//! selection target outside the structure or a class too large for the member bound is refused
//! or reported `Partial`; nothing is read as a statement about one member.
//!
//! Turning the envelope into numbers is [`super::discovered_transport_estimate`]: a point when
//! every member agrees, a labelled structural range when the members differ, a refusal when
//! some member is not identified.
//!
//! # Refresh with outcome-only data
//!
//! The report is derived on every call from the class and the declared query; nothing is
//! cached or updated in place. Outcome-only rows leave the class unchanged and so leave the
//! envelope's content unchanged; a rerun that yields another class is a new input and the
//! envelope, and its [`DiscoveredTransportReport::identity`], are recomputed from it. The
//! selection targets are kept only by being passed again.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![expect(
    clippy::result_large_err,
    reason = "the public error shape is kept as released; boxing the refusal would break callers that match on it"
)]

use antecedent_contract::ExternalRefusal;
use antecedent_core::{CanonicalWriter, ExecutionContext, TransportQuery, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{
    DiscoveryOutcome, NativeResult, SelectiveDiscoveryError, SelectiveRunReport,
    StaticDiscoveryContract, StaticSelectiveDiscovery,
};
use antecedent_identify::discovered_transport::{
    DiscoveredTransportRequest, transport_across_class_with_context,
    transport_across_pag_with_context,
};

pub use antecedent_identify::discovered_transport::{
    DEFAULT_ENVELOPE_MEMBER_BOUND, DISCOVERED_TRANSPORT_REASON, DiscoveredTransportError,
    DiscoveredTransportRefusal, ENVELOPE_ASSUMPTIONS, EnvelopeMember, EnvelopeStatus,
    MemberVerdict, PagTransportRequest, StructuralTransportEnvelope, UnresolvedPair,
};

/// Detail of the refusal of a temporal structure offered without a horizon.
pub const TEMPORAL_STRUCTURE_DETAIL: &str =
    antecedent_core::reason_details::discovered_transport::TEMPORAL_STRUCTURE_UNSUPPORTED;

const REPORT_TAG: &str = "antecedent.discovered_transport.report.v1";

/// A structural envelope with the identities of the discovery it was derived from.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscoveredTransportReport {
    envelope: StructuralTransportEnvelope,
    structure_identity: [u8; 32],
    result_identity: [u8; 32],
    selection_targets: Vec<VariableId>,
    identity: [u8; 32],
}

impl DiscoveredTransportReport {
    /// What this object is, as a stable report label: always `structural_envelope`.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        "structural_envelope"
    }

    /// The members of the class with their structural verdicts.
    #[must_use]
    pub const fn envelope(&self) -> &StructuralTransportEnvelope {
        &self.envelope
    }

    /// Identity of the discovered structure the class was read from.
    #[must_use]
    pub const fn structure_identity(&self) -> &[u8; 32] {
        &self.structure_identity
    }

    /// Identity of the discovery result the structure came from.
    #[must_use]
    pub const fn result_identity(&self) -> &[u8; 32] {
        &self.result_identity
    }

    /// The declared selection targets, ascending.
    #[must_use]
    pub fn selection_targets(&self) -> &[VariableId] {
        &self.selection_targets
    }

    /// The assumptions under which the true graph is a member of the class. Nothing here
    /// checks them.
    #[must_use]
    pub const fn assumptions(&self) -> &'static [&'static str] {
        &ENVELOPE_ASSUMPTIONS
    }

    /// Identity of the whole report: the structure and result it was read from, the declared
    /// targets, the member bound and completeness, and every member's edges and verdict.
    #[must_use]
    pub const fn identity(&self) -> &[u8; 32] {
        &self.identity
    }
}

fn report_identity(
    envelope: &StructuralTransportEnvelope,
    structure: &[u8; 32],
    result: &[u8; 32],
    targets: &[VariableId],
) -> [u8; 32] {
    encode_report(
        structure,
        result,
        targets,
        envelope.member_bound() as u64,
        envelope.enumeration_complete(),
        envelope.members().iter().map(|member| ReportMember {
            directed: &member.directed_edges,
            bidirected: &member.bidirected_edges,
            confounded: &member.confounded_edges,
            verdict: match &member.verdict {
                MemberVerdict::Identified { rule, .. } => (1, rule),
                MemberVerdict::NotCertified { reason } => (2, reason),
                MemberVerdict::MissingEvidence { reason } => (3, reason),
            },
        }),
        |variable| variable.raw(),
    )
}

#[derive(Clone, Copy)]
pub(super) struct ReportMember<'a, V> {
    pub(super) directed: &'a [(V, V)],
    pub(super) bidirected: &'a [(V, V)],
    pub(super) confounded: &'a [(V, V)],
    pub(super) verdict: (u64, &'a str),
}

/// Use one framing for live reports and trial replay. Directed-only reports retain
/// their original bytes. Latent reports require a rebuild because the old marker
/// could not distinguish a lone bidirected list from a lone confounded list.
pub(super) fn encode_report<'a, V: Copy + 'a>(
    structure: &[u8],
    result: &[u8],
    targets: &[V],
    bound: u64,
    complete: bool,
    members: impl ExactSizeIterator<Item = ReportMember<'a, V>> + Clone,
    raw: impl Fn(V) -> u32,
) -> [u8; 32] {
    let latent = members.clone().any(|m| !m.bidirected.is_empty() || !m.confounded.is_empty());
    let mut writer = CanonicalWriter::new(if latent {
        "antecedent.discovered_transport.report.v2"
    } else {
        REPORT_TAG
    });
    writer.bytes(structure).bytes(result).word(targets.len() as u64);
    for &target in targets {
        writer.word(u64::from(raw(target)));
    }
    writer.word(bound).word(u64::from(complete)).word(members.len() as u64);
    for member in members {
        let roles = [member.directed, member.bidirected, member.confounded];
        for edges in &roles[..if latent { 3 } else { 1 }] {
            writer.word(edges.len() as u64);
            for &(a, b) in *edges {
                writer.word(u64::from(raw(a))).word(u64::from(raw(b)));
            }
        }
        writer.word(member.verdict.0).text(member.verdict.1);
    }
    writer.finish()
}

fn exhausted_bounds(outcome: &DiscoveryOutcome) -> usize {
    outcome.bounded_search_receipts.len().max(usize::from(outcome.search_incomplete))
}

fn unresolved_of(outcome: &DiscoveryOutcome) -> Vec<UnresolvedPair> {
    let mut pairs: Vec<UnresolvedPair> = outcome
        .structure
        .unresolved_edges()
        .iter()
        .map(|u| {
            let (a, b) = (u.edge.a.variable_id(), u.edge.b.variable_id());
            let (a, b) = if a.raw() <= b.raw() { (a, b) } else { (b, a) };
            UnresolvedPair { a, b, reason: u.reason }
        })
        .collect();
    pairs.sort_by_key(|pair| (pair.a.raw(), pair.b.raw()));
    pairs
}

/// The structural transport verdict of `query` across the class `outcome` returned.
///
/// `selection_targets` are variables whose mechanisms may differ between the populations of
/// the query; they are declared by the caller and are never derived from the data.
/// `member_bound` bounds the enumeration of the class ([`DEFAULT_ENVELOPE_MEMBER_BOUND`] is
/// the usual value).
///
/// # Errors
///
/// [`DiscoveredTransportError::Refused`] for a temporal structure offered without a horizon
/// ([`TEMPORAL_STRUCTURE_DETAIL`]), an exhausted search bound, an orientation conflict, a
/// target outside the structure, a zero member bound, a class that cannot be enumerated, or a
/// PAG whose circle endpoints admit more than one Markov equivalence class
/// (`discovered_transport.pag_class_ambiguous`) or whose completions carry a selection-bias
/// edge (`discovered_transport.pag_selection_bias_edge`);
/// [`DiscoveredTransportError::Identification`] for a malformed query or diagram.
pub fn transport_discovered_structure(
    outcome: &DiscoveryOutcome,
    selection_targets: &[VariableId],
    query: &TransportQuery,
    member_bound: usize,
) -> Result<DiscoveredTransportReport, DiscoveredTransportError> {
    transport_discovered_structure_with_context(
        outcome,
        selection_targets,
        query,
        member_bound,
        &ExecutionContext::production(0, 1),
    )
}

/// Read a discovered class under the caller's completion/member-search memory
/// account and cancellation without changing its scientific envelope identity.
///
/// # Errors
/// As [`transport_discovered_structure`], including typed identification memory/cancellation.
pub fn transport_discovered_structure_with_context(
    outcome: &DiscoveryOutcome,
    selection_targets: &[VariableId],
    query: &TransportQuery,
    member_bound: usize,
    ctx: &ExecutionContext,
) -> Result<DiscoveredTransportReport, DiscoveredTransportError> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::DiscoveredTransportEnvelope,
        "transport_discovered_structure_with_context",
        envelope_question(
            &outcome.structure_identity,
            &outcome.result_identity,
            selection_targets,
            query,
            member_bound,
        ),
    )
    .map_err(discovered_support_refusal)?;
    publication.finish(evaluate_discovered_envelope(
        outcome,
        selection_targets,
        query,
        member_bound,
        &scoped,
    ))
}

/// The identity of one envelope read: the retained outcome by its structure and result
/// identities, the selection targets in order, the query and the member bound.
fn envelope_question(
    structure_identity: &[u8; 32],
    result_identity: &[u8; 32],
    selection_targets: &[VariableId],
    query: &TransportQuery,
    member_bound: usize,
) -> [u8; 32] {
    use crate::analysis::compiled_discovered_transport::Encoded;
    use crate::analysis::supplied_identity::{Declaration, Digest};
    let mut d = Declaration::new("antecedent.discovered_transport.envelope.v2");
    d.field("structure", &Digest(*structure_identity))
        .field("result", &Digest(*result_identity))
        .field("selection_targets", selection_targets)
        .field("query", &Encoded(query))
        .field("member_bound", &member_bound);
    d.finish()
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
pub(super) fn discovered_support_refusal(
    refusal: antecedent_core::NotSupported,
) -> DiscoveredTransportError {
    DiscoveredTransportError::Refused(DiscoveredTransportRefusal {
        code: refusal.code(),
        detail: antecedent_core::reason_details::discovered_transport::CLASS_NOT_IDENTIFIED,
        unresolved: Vec::new(),
        exhausted_search_bounds: 0,
        unknown_selection_targets: Vec::new(),
        member_reasons: Vec::new(),
        remedy: refusal.to_string(),
    })
}

pub(super) fn evaluate_discovered_envelope(
    outcome: &DiscoveryOutcome,
    selection_targets: &[VariableId],
    query: &TransportQuery,
    member_bound: usize,
    ctx: &ExecutionContext,
) -> Result<DiscoveredTransportReport, DiscoveredTransportError> {
    let exhausted = exhausted_bounds(outcome);
    let envelope = match &outcome.native {
        NativeResult::StaticCpdag(result) => transport_across_class_with_context(
            &DiscoveredTransportRequest {
                class: &result.evidence.graph,
                selection_targets,
                exhausted_search_bounds: exhausted,
                member_bound,
            },
            query,
            ctx,
        )?,
        NativeResult::StaticPag(result) => transport_across_pag_with_context(
            &PagTransportRequest {
                class: &result.evidence.graph,
                selection_targets,
                exhausted_search_bounds: exhausted,
                member_bound,
                completion_operations: antecedent_graph::DEFAULT_COMPLETION_OPERATIONS,
            },
            query,
            ctx,
        )?,
        _ => {
            return Err(DiscoveredTransportError::Refused(DiscoveredTransportRefusal {
                code: antecedent_core::reason_code!("discovered_structure_unresolved"),
                detail: TEMPORAL_STRUCTURE_DETAIL,
                unresolved: unresolved_of(outcome),
                exhausted_search_bounds: exhausted,
                unknown_selection_targets: Vec::new(),
                member_reasons: Vec::new(),
                remedy: "a temporal discovered structure is answered at a declared horizon: \
                         request transport through the temporal transport entry with the \
                         treatment, the outcome and the number of steps between them"
                    .to_owned(),
            }));
        }
    };
    let mut targets = selection_targets.to_vec();
    targets.sort_unstable_by_key(|t| t.raw());
    targets.dedup();
    let identity =
        report_identity(&envelope, &outcome.structure_identity, &outcome.result_identity, &targets);
    Ok(DiscoveredTransportReport {
        envelope,
        structure_identity: outcome.structure_identity,
        result_identity: outcome.result_identity,
        selection_targets: targets,
        identity,
    })
}

/// What [`discover_and_transport`] returns: the discovery and the transport request's verdict.
#[derive(Clone, Debug)]
pub struct DiscoveredTransportRun {
    /// What the discovery request did (stage plan, observed work).
    pub discovery: SelectiveRunReport,
    /// The retained discovery outcome the request was made over.
    pub outcome: DiscoveryOutcome,
    /// The envelope, or the typed refusal. A refusal here leaves the discovery above intact.
    pub transport: Result<DiscoveredTransportReport, DiscoveredTransportError>,
}

/// Run static discovery on `data` under `contract`, then request the structural transport
/// verdict across the class it returned.
///
/// The adapter is local to the call: nothing is retained for a later request, so the statistic
/// reuse of [`StaticSelectiveDiscovery`] is not exercised. Keep an adapter and call
/// [`transport_discovered_structure`] on its outcome to reuse statistics between requests.
///
/// # Errors
///
/// A contract or data discovery refuses, or an algorithm failure or cancellation. A refusal of
/// the transport request is returned inside the run, not as an error.
///
/// Deprecated since 3.1.0: the compiled `DiscoveredClassTransport` program runs the compiled
/// search and the same transport request over its class.
#[deprecated(
    since = "3.1.0",
    note = "use crate::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile(DiscoveredClassTransportRequest::new(..), ctx)?.execute(ctx) with DiscoveredClassStage::Envelope (route DiscoveredClassTransport), which runs the compiled search and transport_discovered_structure_with_context with the same inputs; Python: antecedent.transport.discovered.analyze_discovered_transport"
)]
pub fn discover_and_transport(
    contract: &StaticDiscoveryContract,
    data: &TabularData,
    selection_targets: &[VariableId],
    query: &TransportQuery,
    member_bound: usize,
    ctx: &ExecutionContext,
) -> Result<DiscoveredTransportRun, SelectiveDiscoveryError> {
    let mut adapter = StaticSelectiveDiscovery::new();
    let discovery = adapter.run_kernel(contract, data, ctx)?;
    let outcome = adapter.outcome().cloned().ok_or_else(|| {
        SelectiveDiscoveryError::refused(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::selective_discovery::NOTHING_RETAINED,
            "the discovery run retained no outcome",
        )
    })?;
    let transport = transport_discovered_structure_with_context(
        &outcome,
        selection_targets,
        query,
        member_bound,
        ctx,
    );
    Ok(DiscoveredTransportRun { discovery, outcome, transport })
}

fn remedy_of(detail: &str) -> &'static str {
    match detail {
        antecedent_core::reason_details::discovered_transport::SEARCH_INCOMPLETE => {
            "rerun discovery with larger search bounds, or declare the causal graph and its \
             selection diagram; transport is not computed across an incomplete class"
        }
        antecedent_core::reason_details::discovered_transport::ORIENTATION_CONFLICT => {
            "resolve the conflicting edges with background knowledge, or declare the causal \
             graph and its selection diagram"
        }
        antecedent_core::reason_details::discovered_transport::SELECTION_TARGET_UNKNOWN => {
            "declare selection targets among the searched variables"
        }
        antecedent_core::reason_details::discovered_transport::CLASS_TOO_LARGE
        | antecedent_core::reason_details::discovered_transport::MEMBER_BOUND_ZERO => {
            "orient edges with background knowledge or an intervention, give a positive member \
             bound, or declare the causal graph"
        }
        antecedent_core::reason_details::discovered_transport::NO_MEMBERS => {
            "rerun discovery or declare the causal graph; the structure is not the CPDAG of any \
             graph"
        }
        antecedent_core::reason_details::discovered_transport::PAG_CLASS_AMBIGUOUS => {
            "rerun discovery, or declare the causal graph; the circle endpoints admit \
             completions from more than one Markov equivalence class"
        }
        antecedent_core::reason_details::discovered_transport::PAG_SELECTION_BIAS_EDGE => {
            "remove the selection-bias edge with background knowledge, or declare the causal \
             graph and its selection diagram"
        }
        antecedent_core::reason_details::discovered_transport::CLASS_NOT_IDENTIFIED => {
            "the effect is not identified in some member of the class: resolve the marks that \
             separate the members with background knowledge or an intervention, or declare the \
             causal graph and its selection diagram"
        }
        antecedent_core::reason_details::discovered_transport::MEMBER_NOT_ESTIMABLE => {
            "supply source and target evidence that covers every factor the identified formula \
             needs, or declare the causal graph"
        }
        antecedent_core::reason_details::discovered_transport::CLASS_ENUMERATION_PARTIAL => {
            "raise the member bound and the completion budget until the whole class is \
             enumerated, or declare the causal graph"
        }
        antecedent_core::reason_details::discovered_transport::EVIDENCE_INVALID => {
            "supply source and target tables whose columns are the structure's variables as \
             non-negative integer codes"
        }
        antecedent_core::reason_details::discovered_transport::TEMPORAL_QUERY_INVALID => {
            "state a mean response curve of one outcome under the declared treatment, with the \
             treatment, outcome and selection targets among the structure's variables"
        }
        _ => {
            "declare the causal graph and its selection diagram and request transport with \
             that graph"
        }
    }
}

/// Render a refusal of a transport request over a discovered class on the shared external
/// refusal surface.
///
/// Unresolved pairs are listed in `offending` as `a~b:reason`, joined by `;`; for a refusal on
/// unknown selection targets `offending` names those targets instead, and for a refusal of the
/// estimation step it names each unidentified or inestimable member as `memberN:reason`.
#[must_use]
pub fn discovered_transport_refusal(refusal: &DiscoveredTransportRefusal) -> ExternalRefusal {
    let mut out = ExternalRefusal::new(refusal.code, "bind", refusal.detail)
        .with_remedy(remedy_of(refusal.detail));
    let offending = if !refusal.member_reasons.is_empty() {
        refusal
            .member_reasons
            .iter()
            .map(|(index, reason)| format!("member{index}:{reason}"))
            .collect::<Vec<_>>()
            .join(";")
    } else if refusal.unknown_selection_targets.is_empty() {
        refusal
            .unresolved
            .iter()
            .map(|p| format!("v{}~v{}:{}", p.a.raw(), p.b.raw(), p.reason))
            .collect::<Vec<_>>()
            .join(";")
    } else {
        refusal
            .unknown_selection_targets
            .iter()
            .map(|t| format!("v{}", t.raw()))
            .collect::<Vec<_>>()
            .join(";")
    };
    if !offending.is_empty() {
        out = out.with_offending(offending);
    }
    out
}

/// A stable label for the kind of formula a certified member emitted: `direct`,
/// `standardize` or `recursive_factorization`.
#[must_use]
pub const fn formula_kind(formula: &antecedent_identify::TransportFormula) -> &'static str {
    use antecedent_identify::TransportFormula;
    match formula {
        TransportFormula::Direct(_) => "direct",
        TransportFormula::Standardize { .. } => "standardize",
        TransportFormula::RecursiveFactorization { .. } => "recursive_factorization",
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::{ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery};
    use std::sync::Arc;

    fn query(grid: [f64; 2]) -> TransportQuery {
        let v = VariableId::from_raw;
        TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: v(2),
                treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from(grid))),
            }),
            "trial",
            "clinic",
            [v(0)],
        )
    }

    #[test]
    fn the_envelope_question_is_deterministic_and_binds_every_input() {
        let targets = [VariableId::from_raw(1)];
        let ask = |structure: u8, bound: usize, grid: [f64; 2]| {
            envelope_question(&[structure; 32], &[9; 32], &targets, &query(grid), bound)
        };
        let base = ask(1, 4, [0.0, 1.0]);
        assert_eq!(base, ask(1, 4, [0.0, 1.0]));
        assert_ne!(base, ask(2, 4, [0.0, 1.0]));
        assert_ne!(base, ask(1, 5, [0.0, 1.0]));
        assert_ne!(base, ask(1, 4, [0.0, 1.5]));
    }
}
