//! Proposals of mechanism revisions from a discovered structure.
//!
//! A proposal is a value: it names the mechanisms a discovery would change and what each change
//! would owe, and it has no standing. It becomes a version only through
//! [`MechanismRevisionSession::accept_proposal`], which declares the revised mechanism as an
//! alternative (or as a specialization, for a discovery in another population) of the live
//! one. The session audits the evidence roles of every step of its lineage once it has been
//! asked to propose: validation evidence must be disjoint from the proposal, fit, selection and
//! validation evidence of every earlier step.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Mutex, MutexGuard, PoisonError};

use antecedent_contract::evidence_ledger::{EvidenceLedger, Overlap};
pub use antecedent_contract::mechanism_revision::{
    DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView, ProposalKind,
    ProposalReport, ProposedChange, ProposedMechanism, RevisionProposal, RevisionProposalId,
};
use antecedent_contract::mechanism_revision::{
    LineageStep, LiveMechanism, ProposalInput, check_lineage_memberships, propose_revisions,
};

use super::{
    EvidenceLedgerSession, EvidenceMembership, EvidenceRole, ExecutionContext, MechanismInput,
    MechanismRevisionReport, MechanismRevisionSession, PROPOSALS_CELL, Refusal, RevisionOptions,
    SourceId, check_cancelled, declaration_of, from_contract, publish_revision, refusal_of,
};

#[derive(Clone, Debug, Default)]
struct AuditState {
    /// The roles every earlier step of the lineage recorded.
    steps: Vec<LineageStep>,
    /// Whether the session has been asked to propose; the audit constrains nothing before.
    proposing: bool,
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

    /// Refuse validation evidence an earlier step used in any role. Enforced once the session
    /// has proposed, so a session that never proposes behaves as it always did.
    pub(super) fn check(
        &self,
        ledger: &EvidenceLedger,
        next: &[EvidenceMembership],
    ) -> Result<(), Refusal> {
        let state = self.lock();
        if !state.proposing {
            return Ok(());
        }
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
        state.proposing = true;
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
                let report = propose_revisions(&ProposalInput {
                    structure,
                    live: &live,
                    sources,
                    prior_discovery_passes: prior_discovery_passes.saturating_add(earlier),
                })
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
