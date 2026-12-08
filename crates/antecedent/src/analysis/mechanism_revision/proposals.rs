//! Proposals of mechanism revisions from a discovered structure.
//!
//! A proposal is a value: it names the mechanisms a discovery would change and what each change
//! would owe, and it has no standing. It becomes a version only through
//! [`MechanismRevisionSession::accept_proposal`], which declares the revised mechanism as an
//! alternative (or as a specialization, for a discovery in another population) of the live
//! one. The session audits the evidence roles of every step of its lineage from its first
//! revision: validation evidence must be disjoint from the proposal, fit, selection and
//! validation evidence of every earlier step.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Mutex, MutexGuard, PoisonError};

use antecedent_contract::evidence_ledger::{EvidenceLedger, Overlap};
pub use antecedent_contract::mechanism_revision::{
    ClassVerdict, DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    ProposalKind, ProposalReport, ProposedChange, ProposedMechanism, RevisionProposal,
    RevisionProposalId,
};
use antecedent_contract::mechanism_revision::{
    DiscoveredClass, LineageStep, LiveMechanism, ProposalInput, check_lineage_memberships,
    propose_revisions_in_class,
};
use antecedent_graph::{Cpdag, CpdagCompletionSampler, DenseNodeId, is_mec_member};

/// Most completions of the discovered class searched for one orientation question.
const CLASS_COMPLETIONS: usize = 1024;

/// The discovered structure as the equivalence class of directed graphs it is, when it is one:
/// membership is decided by the graph layer's Markov-equivalence test, not by marks pair by
/// pair.
struct DiscoveredCpdag {
    names: Vec<String>,
    cpdag: Option<Cpdag>,
}

impl DiscoveredCpdag {
    fn of(structure: &DiscoveredStructureView) -> Self {
        let mut names: Vec<String> = structure
            .variables
            .iter()
            .cloned()
            .chain(
                structure
                    .edges
                    .iter()
                    .flat_map(|e| [e.a.variable_id.clone(), e.b.variable_id.clone()]),
            )
            .collect();
        names.sort();
        names.dedup();
        let cpdag = Self::build(&names, structure);
        Self { names, cpdag }
    }

    /// A CPDAG holds directed and undirected edges only: a bidirected edge, a circle, a
    /// conflict or an edge the search left in a search state is not one, and the class is then
    /// not decided.
    fn build(names: &[String], structure: &DiscoveredStructureView) -> Option<Cpdag> {
        let index = |name: &str| {
            names
                .binary_search_by(|n| n.as_str().cmp(name))
                .ok()
                .and_then(|i| u32::try_from(i).ok())
        };
        let mut cpdag = Cpdag::with_variables(u32::try_from(names.len()).ok()?);
        for edge in &structure.edges {
            if !edge.settled {
                return None;
            }
            let a = DenseNodeId::from_raw(index(&edge.a.variable_id)?);
            let b = DenseNodeId::from_raw(index(&edge.b.variable_id)?);
            let inserted = match (edge.a.mark, edge.b.mark) {
                (DiscoveredMark::Tail, DiscoveredMark::Arrow) => cpdag.insert_directed(a, b),
                (DiscoveredMark::Arrow, DiscoveredMark::Tail) => cpdag.insert_directed(b, a),
                (DiscoveredMark::Tail, DiscoveredMark::Tail) => cpdag.insert_undirected(a, b),
                _ => return None,
            };
            inserted.ok()?;
        }
        Some(cpdag)
    }
}

impl DiscoveredClass for DiscoveredCpdag {
    fn admits(&self, orientations: &[(String, String)]) -> ClassVerdict {
        let Some(class) = &self.cpdag else { return ClassVerdict::Undecided };
        let id = |name: &str| {
            self.names
                .binary_search_by(|n| n.as_str().cmp(name))
                .ok()
                .and_then(|i| u32::try_from(i).ok())
                .map(DenseNodeId::from_raw)
        };
        let mut oriented = class.clone();
        for (from, to) in orientations {
            let (Some(from), Some(to)) = (id(from), id(to)) else {
                return ClassVerdict::Undecided;
            };
            if oriented.orient_undirected(from, to).is_err() {
                return ClassVerdict::Outside;
            }
        }
        let Ok(mut sampler) = CpdagCompletionSampler::new(oriented, CLASS_COMPLETIONS) else {
            return ClassVerdict::Undecided;
        };
        for completion in sampler.by_ref() {
            if is_mec_member(class, &completion.graph) {
                return ClassVerdict::Member;
            }
        }
        if sampler.hit_cap() { ClassVerdict::Undecided } else { ClassVerdict::Outside }
    }
}

use super::{
    EvidenceLedgerSession, EvidenceMembership, EvidenceRole, ExecutionContext, MechanismInput,
    MechanismRevisionReport, MechanismRevisionSession, PROPOSALS_CELL, Refusal, RevisionOptions,
    SourceId, check_cancelled, declaration_of, from_contract, publish_revision, refusal_of,
};

#[derive(Clone, Debug, Default)]
struct AuditState {
    /// The roles every earlier step of the lineage recorded.
    steps: Vec<LineageStep>,
    /// The sources of each earlier discovery.
    discoveries: Vec<Vec<SourceId>>,
}

/// The evidence roles of the earlier steps of a session, kept behind a lock because a proposal
/// is requested through a shared reference.
#[derive(Debug, Default)]
pub(super) struct LineageAudit(Mutex<AuditState>);

impl Clone for LineageAudit {
    fn clone(&self) -> Self {
        Self(Mutex::new(self.lock().clone()))
    }
}

impl LineageAudit {
    fn lock(&self) -> MutexGuard<'_, AuditState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Record the roles of a completed step.
    pub(super) fn record(&self, memberships: &[EvidenceMembership]) {
        if memberships.is_empty() {
            return;
        }
        self.lock().steps.push(LineageStep::new(memberships.iter().cloned()));
    }

    /// The roles of every step recorded so far, in order.
    pub(super) fn history(&self) -> Vec<LineageStep> {
        self.lock().steps.clone()
    }

    /// Refuse validation evidence an earlier step used in any role.
    pub(super) fn check(
        &self,
        ledger: &EvidenceLedger,
        next: &[EvidenceMembership],
    ) -> Result<(), Refusal> {
        let state = self.lock();
        check_lineage_memberships(ledger, &state.steps, next).map_err(|r| from_contract(&r))
    }

    /// Earlier discovery passes that read observations of `sources`; an overlap the ledger
    /// cannot compute counts as one.
    fn prior_passes(&self, ledger: &EvidenceLedger, sources: &[SourceId]) -> u32 {
        let state = self.lock();
        let count = state
            .discoveries
            .iter()
            .filter(|earlier| {
                earlier.iter().any(|a| {
                    sources.iter().any(|b| {
                        a == b || !matches!(ledger.overlap(*a, *b), Ok(Overlap::Independent))
                    })
                })
            })
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    fn note_discovery(&self, sources: &[SourceId]) {
        let mut state = self.lock();
        state.steps.push(LineageStep::new([EvidenceMembership::new(
            EvidenceRole::Proposal,
            sources.iter().copied(),
        )]));
        state.discoveries.push(sources.to_vec());
    }
}

impl MechanismRevisionSession {
    /// Propose revisions of the live mechanisms from a structure discovered on the ledger
    /// sources `sources`.
    ///
    /// Nothing is accepted: each proposal is a value without standing. A discovery that ran
    /// before on observations overlapping `sources` raises the count of passes carried by every
    /// proposal, in addition to `prior_discovery_passes` declared by the caller. The session
    /// records the discovery as a proposal role, so evidence it read can never validate a later
    /// step of this lineage.
    ///
    /// # Errors
    /// A source the ledger does not hold, an empty source list, a variable without a live
    /// mechanism, a lagged node (a composition holds no lagged parent), and cancellation.
    pub fn propose_from_discovery(
        &self,
        structure: &DiscoveredStructureView,
        sources: &[SourceId],
        prior_discovery_passes: u32,
        ledger: &EvidenceLedgerSession,
        ctx: &ExecutionContext,
    ) -> Result<ProposalReport, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            PROPOSALS_CELL,
            "antecedent.mechanism_revision.MechanismRevisionSession.propose_from_discovery",
            || {
                let proposal_role =
                    [EvidenceMembership::new(EvidenceRole::Proposal, sources.iter().copied())];
                antecedent_contract::mechanism_revision::check_memberships(
                    ledger.ledger(),
                    &proposal_role,
                )
                .map_err(|r| from_contract(&r))?;
                let mut live = Vec::with_capacity(self.current.len());
                for (variable, version) in &self.current {
                    let input = self.inputs.get(version).ok_or_else(|| super::unbound(variable))?;
                    live.push(LiveMechanism {
                        version: *version,
                        declaration: declaration_of(input),
                    });
                }
                let earlier = self.audit.prior_passes(ledger.ledger(), sources);
                let class = DiscoveredCpdag::of(structure);
                let report = propose_revisions_in_class(
                    &ProposalInput {
                        structure,
                        live: &live,
                        sources,
                        prior_discovery_passes: prior_discovery_passes.saturating_add(earlier),
                    },
                    &class,
                )
                .map_err(|r| from_contract(&r))?;
                self.audit.note_discovery(sources);
                Ok(report)
            },
        )
    }

    /// Accept a proposal: declare its revised mechanisms as versions of the lineage.
    ///
    /// `inputs` carries the fitted numbers of each changed mechanism, matched to the proposal's
    /// changes by output variable; each must have exactly the coordinates the proposal names.
    /// A proposal made in another population is accepted as a specialization of the live
    /// mechanism to that population; otherwise as an alternative in the live context. The
    /// proposal's sources enter the step as a proposal role unless `options` already lists one.
    /// The accepted versions need re-identification as their classification says, and an
    /// identification derivation of the earlier composition is not carried over to them.
    ///
    /// The whole proposal is accepted or none of it: the session is unchanged on a refusal.
    ///
    /// # Errors
    /// Numbers that do not match the proposal, a proposal that departs from a version that is no
    /// longer live, validation evidence an earlier step used, the refusals of the lineage
    /// operations, and mechanisms that do not compose with the others.
    #[allow(clippy::needless_pass_by_value)] // owned inputs are the session's consuming-style API
    pub fn accept_proposal(
        &mut self,
        proposal: &RevisionProposal,
        inputs: Vec<MechanismInput>,
        options: &RevisionOptions<'_>,
        ctx: &ExecutionContext,
    ) -> Result<MechanismRevisionReport, Refusal> {
        check_cancelled(ctx)?;
        let snapshot = self.clone();
        let result = self.accept_proposal_in(proposal, inputs, options, ctx);
        if result.is_err() {
            *self = snapshot;
        }
        result
    }

    fn accept_proposal_in(
        &mut self,
        proposal: &RevisionProposal,
        inputs: Vec<MechanismInput>,
        options: &RevisionOptions<'_>,
        ctx: &ExecutionContext,
    ) -> Result<MechanismRevisionReport, Refusal> {
        let mismatch = |subject: String| {
            refusal_of(
                antecedent_core::reason_code!("invalid_argument"),
                "accept_proposal",
                antecedent_core::reason_details::mechanism_revision::PROPOSAL_MISMATCH,
                subject,
            )
        };
        if inputs.len() != proposal.changes().len() {
            return Err(mismatch(format!(
                "{} inputs for {} changes",
                inputs.len(),
                proposal.changes().len()
            )));
        }
        let mut ordered = Vec::with_capacity(inputs.len());
        for change in proposal.changes() {
            let input = inputs
                .iter()
                .find(|i| i.declaration.output.variable_id == change.variable_id)
                .ok_or_else(|| mismatch(change.variable_id.clone()))?;
            if !change.proposed.matches(&declaration_of(input)) {
                return Err(mismatch(change.variable_id.clone()));
            }
            if self.current.get(&change.variable_id) != Some(&change.from) {
                return Err(mismatch(change.variable_id.clone()));
            }
            ordered.push((change.variable_id.clone(), input.clone()));
        }
        let mut memberships = options.memberships.clone();
        if !memberships.iter().any(|m| m.role == EvidenceRole::Proposal) {
            memberships.push(EvidenceMembership::new(
                EvidenceRole::Proposal,
                proposal.sources().iter().copied(),
            ));
        }
        let options = RevisionOptions {
            memberships,
            ledger: options.ledger,
            derivation: options.derivation,
            require_derivation_reuse: options.require_derivation_reuse,
        };
        let mut outcomes = Vec::with_capacity(ordered.len());
        let mut versions = Vec::with_capacity(ordered.len());
        for (variable, input) in ordered {
            let report = match proposal.context() {
                Some(context) => self.specialize(&variable, context.clone(), input, &options)?,
                None => self.add_alternative(&variable, input, &options)?,
            };
            versions.extend(report.versions());
            self.from_proposals.extend(report.versions());
            outcomes.extend(report.outcomes);
        }
        if proposal.context().is_none() {
            self.composition_with(&versions, ctx).map_err(|source| {
                let detail =
                    source.refusals.first().and_then(|r| r.offending.clone()).unwrap_or_default();
                refusal_of(
                    antecedent_core::reason_code!("mechanism_composition_incoherent"),
                    "accept_proposal",
                    antecedent_core::reason_details::mechanism_revision::PROPOSAL_NOT_COMPOSABLE,
                    detail,
                )
            })?;
        }
        Ok(MechanismRevisionReport { outcomes })
    }
}
