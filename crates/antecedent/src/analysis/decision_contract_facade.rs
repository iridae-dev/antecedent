//! The decision contract beside [`CausalContract`].
//!
//! A [`CausalContract`] says what a study identifies and estimates. An
//! [`AdmissibleDecisionContract`] says what a decision does with such claims:
//! stable semantic actions, closed utilities, hard constraints, criterion,
//! target population and horizon, the structural policy, and the admissibility,
//! support and uncertainty requirements. [`BoundDecisionContract`] binds the two
//! by identity so a decision result names the causal target and identification
//! it was asked of, and so a change to either changes the bound identity.
//!
//! The binding does not read the causal contract's quantities: the scientific
//! match between an action's inputs and a claim is checked when the claim is
//! evaluated, and every refusal keeps its registered code and detail.
//!
//! # Transported responses
//!
//! A value carried to a target population reaches the decision as a
//! [`TransportedResponse`]: the compiled `TransportedSourceDecision` route
//! ([`crate::analysis::input_decision_programs::compile_bound_transported_decision`])
//! applies the contract's admissibility rules (support rules, declared
//! exclusions, the uncertainty requirement) and then the one transported
//! decision evaluation, so the result carries the transport receipt and the
//! bound contract identity and is never presented as a decision on native
//! target data. A transported point answers an affine expected utility and
//! nothing else; a law, a probability, a quantile, a hard constraint and an
//! interval are refused with their own reasons.
//!
//! **Refresh.** A new outcome-only sample of the source population is a new
//! response: the decision is re-evaluated from it, keeping the declared
//! contract, support rules and policy, and recomputing every value and the
//! decision identity. A response about another population, quantity or arm is
//! refused by the coordinate check, never reinterpreted. The decision is not
//! refreshed in place.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ExternalRefusal;
use antecedent_core::{CanonicalWriter, ExecutionContext, SupportStatus};
use antecedent_design::decision_contract::{StructuralPolicy, UncertaintyKind};
use antecedent_io::error::IoError;

use super::contract::CausalContract;
use crate::analysis::supplied_identity::{Canonical, Declaration};

pub use antecedent_design::composition_boundary::SupportPolicy;
pub use antecedent_design::decision_adapters::{
    AdaptedClaims, AdaptedDecision, AdapterError, ClaimKind as DecisionClaimKind, ClaimProbability,
    IdentifiedActionRange, IdentifiedSetDecision, IdentifiedUtility, IdentifiedVerdict,
    SuppliedClaim, adapt_finite_scenarios, adapt_graph_dependent_claims, adapt_point_claim,
    adapt_weighted_graph_atoms, evaluate_adapted, evaluate_identified_sets, utility_interval,
};
pub use antecedent_design::decision_contract::{
    AdmissibilityError, AdmissibilityRules, AdmissibleDecisionContract,
    DeclaredExclusion as DecisionDeclaredExclusion, SupportRule as DecisionSupportRule,
    UncertaintyKind as DecisionUncertaintyKind, UncertaintyRequirement,
};
pub use antecedent_design::decision_robust_artifact::{
    AdmissibleContractArtifact, ExternalCallbackReceipt, ExternalTrustLimit, ReplayReceipt,
    RobustResultArtifact,
};
pub use antecedent_design::decision_robustness::{
    ActionRobustness, AtomSupport, ClaimProfile, InputSupport, RobustDecisionResult, RobustVerdict,
    RobustnessError, SupportShortfall, assess_robustness, evaluate_robust,
};
pub use antecedent_design::decision_transported_source::{
    TRANSPORTED_RESPONSE_INFERENCE, TransportDeclaration, TransportReceipt, TransportedDecision,
    TransportedDemand, TransportedRefusal, TransportedRepresentation, TransportedResponse,
    TransportedRoute, TransportedValue, contract_needs_law,
};

/// Evaluate `contract` on a transported response.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
/// This forwards to
/// [`antecedent_design::decision_transported_source::evaluate_transported_decision`].
///
/// # Errors
/// Every refusal of the kernel: an interval demand, a law a mean cannot supply, a support label
/// below the policy, and any refusal of the decision boundary.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled TransportedSourceDecision route (input_decision_programs::compile_transported_decision), which calls this kernel function with the same inputs"
)]
pub fn evaluate_transported_decision(
    contract: &antecedent_design::DecisionContract,
    response: &TransportedResponse,
    demand: TransportedDemand,
    policy: &SupportPolicy,
) -> Result<TransportedDecision, TransportedRefusal> {
    antecedent_design::decision_transported_source::evaluate_transported_decision(
        contract, response, demand, policy,
    )
}

/// Structured refusal of the decision facade. It carries the registered code and
/// namespaced detail of the underlying error unchanged.
pub type DecisionFacadeRefusal = ExternalRefusal;

/// The question of one evaluation: the evaluator and each declared input, by name.
fn decision_question(evaluator: &str, inputs: &[(&str, &dyn Canonical)]) -> [u8; 32] {
    let mut d = Declaration::new(&format!("{evaluator}.v2"));
    for (name, value) in inputs {
        d.field(name, *value);
    }
    d.finish()
}

/// Adapted claims, every field: the kind, the policy, each atom, the profile and the
/// completion counts.
struct AdaptedIdentity<'a>(&'a AdaptedClaims);

impl Canonical for AdaptedIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let claims = self.0;
        out.text(match claims.kind {
            DecisionClaimKind::Point => "point",
            DecisionClaimKind::GraphDependent => "graph_dependent",
            DecisionClaimKind::WeightedGraphPosterior => "weighted_graph_posterior",
            DecisionClaimKind::FiniteScenarios => "finite_scenarios",
        });
        out.text(match claims.policy {
            StructuralPolicy::RequireInvariantBestAction => "require_invariant_best_action",
            StructuralPolicy::Maximin => "maximin",
            StructuralPolicy::BayesOverStructures => "bayes_over_structures",
            StructuralPolicy::ReportOnly => "report_only",
        });
        out.word(claims.atoms.len() as u64);
        for atom in &claims.atoms {
            out.text(&atom.id);
            atom.probability.encode(out);
            atom.evidence.encode(out);
        }
        out.text(claims.profile.uncertainty.name());
        claims.profile.support.encode(out);
        claims.completion_counts.encode(out);
    }
}

/// Enter the decision family `cell` for one evaluation over supplied inputs.
#[allow(clippy::result_large_err, reason = "the refusal is the public decision refusal")]
fn decision_family(
    ctx: &ExecutionContext,
    cell: crate::planner::lowered::ProgramCell,
    evaluator: &'static str,
    inputs: &[(&str, &dyn Canonical)],
) -> Result<
    (ExecutionContext, crate::analysis::supplied_terminal::FamilyPublication),
    DecisionFacadeRefusal,
> {
    crate::analysis::supplied_terminal::enter_family(
        ctx,
        cell,
        evaluator,
        decision_question(evaluator, inputs),
    )
    .map_err(|refusal| ExternalRefusal::new(refusal.code(), "bind", refusal.detail))
}

/// An admissible decision contract bound to the causal contract it consumes.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundDecisionContract {
    causal_target: String,
    causal_identification: String,
    decision: AdmissibleDecisionContract,
    identity: String,
}

impl BoundDecisionContract {
    /// Bind `decision` to the target and identification identities of `causal`.
    ///
    /// # Errors
    /// An invalid decision contract or rule set refuses with the exact structured
    /// refusal of its validation.
    #[allow(
        clippy::result_large_err,
        reason = "DecisionFacadeRefusal carries the decision layer's structured refusal by value on a cold once-per-declaration path; boxing it would change the public error contract"
    )]
    pub fn bind(
        causal: &CausalContract,
        decision: AdmissibleDecisionContract,
    ) -> Result<Self, DecisionFacadeRefusal> {
        let decision_identity = decision.identity().map_err(|e| e.to_refusal())?;
        let causal_target = causal.identities.target.to_hex();
        let causal_identification = causal.identities.identification.to_hex();
        let identity = antecedent_design::decision_robust_artifact::bound_decision_identity(
            &decision_identity,
            &causal_target,
            &causal_identification,
        );
        Ok(Self { causal_target, causal_identification, decision, identity })
    }

    /// The admissible decision contract.
    #[must_use]
    pub fn decision(&self) -> &AdmissibleDecisionContract {
        &self.decision
    }

    /// Canonical identity of the decision bound to the causal target and
    /// identification.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Target identity of the causal contract (lowercase hex).
    #[must_use]
    pub fn causal_target(&self) -> &str {
        &self.causal_target
    }

    /// Identification identity of the causal contract (lowercase hex).
    #[must_use]
    pub fn causal_identification(&self) -> &str {
        &self.causal_identification
    }

    /// Evaluate adapted claims (point, graph-dependent, weighted-atom or finite
    /// scenario claims) under the declared structural policy.
    ///
    /// # Errors
    /// A policy different from the one the claims were adapted under, and any
    /// refusal of the structural evaluation or robustness assessment.
    #[allow(
        clippy::result_large_err,
        reason = "DecisionFacadeRefusal carries the decision layer's structured refusal by value on a cold once-per-declaration path; boxing it would change the public error contract"
    )]
    #[deprecated(since = "3.1.0", note = "use evaluate_claims_in; removed in 4.0")]
    pub fn evaluate_claims(
        &self,
        adapted: &AdaptedClaims,
    ) -> Result<AdaptedDecision, DecisionFacadeRefusal> {
        self.evaluate_claims_in(adapted, &crate::analysis::supplied_terminal::ambient_context())
    }

    /// [`Self::evaluate_claims`] under the execution context `ctx`.
    ///
    /// # Errors
    /// As [`Self::evaluate_claims`].
    #[allow(
        clippy::result_large_err,
        reason = "DecisionFacadeRefusal carries the decision layer's structured refusal by value on a cold once-per-declaration path; boxing it would change the public error contract"
    )]
    pub fn evaluate_claims_in(
        &self,
        adapted: &AdaptedClaims,
        ctx: &ExecutionContext,
    ) -> Result<AdaptedDecision, DecisionFacadeRefusal> {
        let (scoped, publication) = decision_family(
            ctx,
            crate::planner::lowered::ProgramCell::SuppliedClaimDecision,
            "BoundDecisionContract::evaluate_claims",
            &[("contract", &self.decision), ("claims", &AdaptedIdentity(adapted))],
        )?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            evaluate_adapted(&self.decision, adapted).map_err(|e| e.to_refusal())
        }))
    }

    /// Decide over per-action identified sets (partial identification).
    ///
    /// # Errors
    /// Any refusal of [`evaluate_identified_sets`].
    #[allow(
        clippy::result_large_err,
        reason = "DecisionFacadeRefusal carries the decision layer's structured refusal by value on a cold once-per-declaration path; boxing it would change the public error contract"
    )]
    #[deprecated(since = "3.1.0", note = "use evaluate_identified_sets_in; removed in 4.0")]
    pub fn evaluate_identified_sets(
        &self,
        utilities: &[IdentifiedUtility],
    ) -> Result<IdentifiedSetDecision, DecisionFacadeRefusal> {
        self.evaluate_identified_sets_in(
            utilities,
            &crate::analysis::supplied_terminal::ambient_context(),
        )
    }

    /// [`Self::evaluate_identified_sets`] under the execution context `ctx`.
    ///
    /// # Errors
    /// As [`Self::evaluate_identified_sets`].
    #[allow(
        clippy::result_large_err,
        reason = "DecisionFacadeRefusal carries the decision layer's structured refusal by value on a cold once-per-declaration path; boxing it would change the public error contract"
    )]
    pub fn evaluate_identified_sets_in(
        &self,
        utilities: &[IdentifiedUtility],
        ctx: &ExecutionContext,
    ) -> Result<IdentifiedSetDecision, DecisionFacadeRefusal> {
        let (scoped, publication) = decision_family(
            ctx,
            crate::planner::lowered::ProgramCell::IdentifiedSetDecision,
            "BoundDecisionContract::evaluate_identified_sets",
            &[("contract", &self.decision), ("utilities", &utilities)],
        )?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            evaluate_identified_sets(&self.decision, utilities).map_err(|e| e.to_refusal())
        }))
    }

    /// The durable contract artifact: base contract plus every rule.
    ///
    /// # Errors
    /// An invalid contract refuses.
    pub fn contract_artifact(&self) -> Result<AdmissibleContractArtifact, IoError> {
        AdmissibleContractArtifact::new(self.decision.clone())
    }

    /// Evaluate the contract on a transported response.
    ///
    /// The contract's admissibility rules apply first: a declared exclusion
    /// removes its action, a support rule (or the default weakest support) the
    /// response's receipt does not meet refuses, and an uncertainty requirement
    /// a point cannot meet refuses. The transported evaluation then runs exactly
    /// as the kernel's `evaluate_transported_decision`; the result is bound to this
    /// contract's identity.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names; the compiled route runs this same evaluation.
    ///
    /// # Errors
    /// A requirement of the rules the transported point cannot satisfy, every
    /// refusal of the kernel's `evaluate_transported_decision` (a law or interval the value
    /// cannot supply, a support label below the policy, a coordinate outside the
    /// target population) with its registered code and detail.
    #[allow(
        clippy::result_large_err,
        reason = "DecisionFacadeRefusal carries the decision layer's structured refusal by value on a cold once-per-declaration path; boxing it would change the public error contract"
    )]
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TransportedSourceDecision route (input_decision_programs::compile_bound_transported_decision), which runs this same evaluation"
    )]
    pub fn evaluate_transported(
        &self,
        response: &TransportedResponse,
        demand: TransportedDemand,
        policy: &SupportPolicy,
    ) -> Result<BoundTransportedDecision, DecisionFacadeRefusal> {
        self.decide_transported(response, demand, policy)
    }

    /// The admissibility rules of the contract, then the transported decision evaluation: the
    /// kernel of the compiled `TransportedSourceDecision` route over a bound contract.
    #[allow(
        clippy::result_large_err,
        reason = "DecisionFacadeRefusal carries the decision layer's structured refusal by value on a cold once-per-declaration path; boxing it would change the public error contract"
    )]
    #[allow(
        clippy::trivially_copy_pass_by_ref,
        reason = "The transported decision borrows the same support policy as the other facade adapters."
    )]
    pub(crate) fn decide_transported(
        &self,
        response: &TransportedResponse,
        demand: TransportedDemand,
        policy: &SupportPolicy,
    ) -> Result<BoundTransportedDecision, DecisionFacadeRefusal> {
        let rules = &self.decision.rules;
        if !rules.uncertainty.satisfied_by(UncertaintyKind::Point) {
            return Err(ExternalRefusal::new(
                antecedent_core::reason_code!("decision_contract_unsatisfied"),
                "transported_decision",
                DETAIL_UNCERTAINTY_REQUIREMENT,
            )
            .with_offending(format!("{:?}", rules.uncertainty))
            .with_expected("the representation the contract requires")
            .with_supplied(TRANSPORTED_RESPONSE_INFERENCE)
            .with_remedy(
                "a transported value is a point; relax the uncertainty requirement or supply \
                 native target evidence of the required representation",
            ));
        }
        let supplied = response.receipt().support_status().ok_or_else(|| {
            TransportedRefusal::SupportLabelInflated(response.receipt().support.clone())
                .to_refusal()
        })?;
        let mut contract = self.decision.contract.clone();
        contract.actions.retain(|a| !rules.declared_exclusions.iter().any(|e| e.action_id == a.id));
        if contract.actions.len() < 2 {
            return Err(ExternalRefusal::new(
                antecedent_core::reason_code!("decision_contract_unsatisfied"),
                "transported_decision",
                DETAIL_EXCLUSIONS,
            )
            .with_expected("at least two admissible actions")
            .with_supplied(contract.actions.len().to_string())
            .with_remedy(
                "a decision compares at least two actions; remove a declared exclusion or \
                 declare another action",
            ));
        }
        for action in &contract.actions {
            for input in 0..action.inputs.len() {
                if let Some(required) = rules.weakest_allowed(&action.id, input)
                    && supplied.severity() > required.severity()
                {
                    return Err(support_rule_refusal(&action.id, supplied, required));
                }
            }
        }
        let decision =
            antecedent_design::decision_transported_source::evaluate_transported_decision(
                &contract, response, demand, policy,
            )
            .map_err(|e| e.to_refusal())?;
        let mut writer = CanonicalWriter::new(TAG_BOUND_TRANSPORTED);
        writer.text(&self.identity).text(&decision.identity);
        Ok(BoundTransportedDecision {
            decision,
            bound_identity: self.identity.clone(),
            causal_target: self.causal_target.clone(),
            causal_identification: self.causal_identification.clone(),
            identity: writer.finish_hex(),
        })
    }
}

const TAG_BOUND_TRANSPORTED: &str = "antecedent.decision_contract.bound_transported";
/// Detail: the contract requires an uncertainty representation a point cannot supply.
pub const DETAIL_UNCERTAINTY_REQUIREMENT: &str =
    antecedent_core::reason_details::transported_decision::UNCERTAINTY_REQUIREMENT;
/// Detail: declared exclusions leave fewer than two actions to compare.
pub const DETAIL_EXCLUSIONS: &str =
    antecedent_core::reason_details::transported_decision::EXCLUSIONS_LEAVE_NO_COMPARISON;
/// Detail: a support rule of the contract is stronger than the transported label.
pub const DETAIL_SUPPORT_RULE: &str =
    antecedent_core::reason_details::transported_decision::SUPPORT_RULE_UNMET;

fn support_rule_refusal(
    action: &str,
    supplied: SupportStatus,
    required: SupportStatus,
) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("transport_support_failure"),
        "transported_decision",
        DETAIL_SUPPORT_RULE,
    )
    .with_offending(action.to_owned())
    .with_expected(required.as_str().to_owned())
    .with_supplied(supplied.as_str().to_owned())
    .with_remedy(
        "a transported value is labelled extrapolative at best; weaken the support rule for this \
         action input explicitly or decide on native target evidence",
    )
}

/// A decision on a transported response, bound to the causal contract.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundTransportedDecision {
    decision: TransportedDecision,
    bound_identity: String,
    causal_target: String,
    causal_identification: String,
    identity: String,
}

/// What an inspection of a transported decision shows.
#[derive(Clone, Debug, PartialEq)]
pub struct TransportedDecisionInspection {
    /// Always `point_only`.
    pub inference: &'static str,
    /// Always `false`: the value is not native target data.
    pub native_target_data: bool,
    /// The route that carried the value.
    pub route: &'static str,
    /// Populations the value was learned in.
    pub source_populations: Vec<String>,
    /// Population the value was carried to.
    pub target_population: String,
    /// Support label of the value.
    pub support: String,
    /// `(action, expected utility)` of every evaluated action.
    pub actions: Vec<(String, f64)>,
    /// The verdict, rendered.
    pub verdict: String,
    /// Assumptions of the decision followed by the transport's.
    pub assumptions: Vec<String>,
}

impl BoundTransportedDecision {
    /// The decision with its transport receipt.
    #[must_use]
    pub const fn decision(&self) -> &TransportedDecision {
        &self.decision
    }

    /// The transport receipt the value travelled with.
    #[must_use]
    pub const fn receipt(&self) -> &TransportReceipt {
        &self.decision.receipt
    }

    /// Identity of the bound contract the decision was made under.
    #[must_use]
    pub fn bound_identity(&self) -> &str {
        &self.bound_identity
    }

    /// Target identity of the causal contract (lowercase hex).
    #[must_use]
    pub fn causal_target(&self) -> &str {
        &self.causal_target
    }

    /// Identification identity of the causal contract (lowercase hex).
    #[must_use]
    pub fn causal_identification(&self) -> &str {
        &self.causal_identification
    }

    /// Canonical identity of the bound transported decision: the bound
    /// contract, the transport receipt and the lineage of the value.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Plain-data summary: the transport is named beside every number.
    #[must_use]
    pub fn inspect(&self) -> TransportedDecisionInspection {
        let receipt = &self.decision.receipt;
        TransportedDecisionInspection {
            inference: self.decision.inference,
            native_target_data: false,
            route: receipt.route.as_str(),
            source_populations: receipt.source_populations.clone(),
            target_population: receipt.target_population.clone(),
            support: receipt.support.clone(),
            actions: self
                .decision
                .decision
                .outcomes
                .iter()
                .map(|o| (o.id.clone(), o.expected_utility))
                .collect(),
            verdict: format!("{:?}", self.decision.decision.verdict),
            assumptions: self.decision.assumptions.clone(),
        }
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn adapted(policy: StructuralPolicy, probability: Option<f64>) -> AdaptedClaims {
        AdaptedClaims {
            kind: DecisionClaimKind::GraphDependent,
            policy,
            atoms: vec![antecedent_design::decision_structural::StructuralAtom {
                id: "g".into(),
                probability,
                evidence: antecedent_design::decision_structural::AtomEvidence::Unidentified,
            }],
            profile: ClaimProfile {
                uncertainty: UncertaintyKind::StructuralEnvelope,
                support: vec![("g".into(), AtomSupport::supported())],
            },
            completion_counts: vec![("g".into(), 3)],
        }
    }

    #[test]
    fn the_claims_question_binds_the_adapted_claims() {
        let question = |claims: &AdaptedClaims| {
            decision_question(
                "BoundDecisionContract::evaluate_claims",
                &[("contract", &"c"), ("claims", &AdaptedIdentity(claims))],
            )
        };
        let base = adapted(StructuralPolicy::Maximin, None);
        assert_eq!(question(&base), question(&adapted(StructuralPolicy::Maximin, None)));
        assert_ne!(question(&base), question(&adapted(StructuralPolicy::ReportOnly, None)));
        assert_ne!(question(&base), question(&adapted(StructuralPolicy::Maximin, Some(0.5))));
        let mut counted = adapted(StructuralPolicy::Maximin, None);
        counted.completion_counts[0].1 = 4;
        assert_ne!(question(&base), question(&counted));
        let mut unsupported = adapted(StructuralPolicy::Maximin, None);
        unsupported.profile.support[0].1.overall = SupportStatus::MissingEvidence;
        assert_ne!(question(&base), question(&unsupported));
    }

    #[test]
    fn the_identified_set_question_binds_the_utilities() {
        let utility = |upper: f64| IdentifiedUtility {
            action_id: "a".into(),
            utility: antecedent_core::response::IdentifiedSet { lower: 0.0, upper },
            hard_exclusions: Vec::new(),
            support: AtomSupport::supported(),
        };
        let question = |utilities: &[IdentifiedUtility]| {
            decision_question(
                "BoundDecisionContract::evaluate_identified_sets",
                &[("contract", &"c"), ("utilities", &utilities)],
            )
        };
        assert_eq!(question(&[utility(1.0)]), question(&[utility(1.0)]));
        assert_ne!(question(&[utility(1.0)]), question(&[utility(1.5)]));
    }
    #[test]
    fn fa7_adapted_atoms_keep_probability_and_evidence_with_ids() {
        use antecedent_design::decision_structural::{AtomEvidence, StructuralAtom};
        let cases = [
            vec![("a", 0.25_f64, "missing-a"), ("b", 0.75, "missing-b")],
            vec![("b", 0.75, "missing-b"), ("a", 0.25, "missing-a")],
            vec![("a", 0.75, "missing-a"), ("b", 0.25, "missing-b")],
            vec![("a", 0.25, "missing-b"), ("b", 0.75, "missing-a")],
            vec![("a", 0.25, "missing-a"), ("a", 0.25, "missing-a")],
        ];
        let key = |rows: &Vec<(&str, f64, &str)>| {
            rows.iter()
                .map(|(id, p, evidence)| ((*id).to_owned(), p.to_bits(), (*evidence).to_owned()))
                .collect::<Vec<_>>()
        };
        let digest = |rows: &Vec<(&str, f64, &str)>| {
            let mut claims = adapted(StructuralPolicy::Maximin, None);
            claims.atoms = rows
                .iter()
                .map(|(id, p, evidence)| StructuralAtom {
                    id: (*id).into(),
                    probability: Some(*p),
                    evidence: AtomEvidence::Unevaluated((*evidence).into()),
                })
                .collect();
            decision_question("fa7.adapted", &[("claims", &AdaptedIdentity(&claims))])
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }
}
