//! A scope: the part of a structure an earlier search already established, so that a later
//! search looks only where something changed.
//!
//! A [`ScopeReceipt`] names the *affected* variables and fixes pairs with no affected endpoint,
//! each either present (kept, never tested) or absent with the separating set the earlier search
//! found (never tested; the set is given to the orientation). Every pair with an affected
//! endpoint is searched as the full search would search it. The receipt lowers to the contract's
//! own background knowledge and to the fixed separations of the skeleton; no field is added to
//! a contract.
//!
//! The claim is conditional: if the fixed statements are true and the conditional-independence
//! tests are correct, the scoped search returns the restriction to the scope of what the full
//! search returns. A false fixed statement is not honoured silently: it shows as a structure that
//! differs from the full search's. Static PC and FCI only.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;
use std::sync::Arc;

use antecedent_core::{CanonicalWriter, VariableId};

use crate::constraints::contemp_link;
use crate::static_skeleton::FixedSeparation;

use super::contract::{StaticAlgorithm, StaticDiscoveryContract};
use super::identity::Digest;
use super::refusal::SelectiveDiscoveryError;

const SCOPE_TAG: &str = "antecedent.selective_discovery.scope.v1";

/// What justifies a fixed statement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScopeJustification {
    /// A source of the evidence ledger, by its identity. Admitted only when the ledger shows the
    /// source independent of the data the search reads (the guard lives where the ledger does).
    LedgerSource(Digest),
    /// A declared assumption, reported as an assertion and never as evidence.
    Assumption(String),
}

/// A fixed statement about one pair.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FixedKind {
    /// The pair is adjacent: kept and never tested.
    Present,
    /// The pair is separated: never tested. `separating_set` is the set the earlier search
    /// found, or `None` when it is not known, in which case each unshielded triple through the
    /// pair is left unresolved by the orientation.
    Absent {
        /// The separating set.
        separating_set: Option<Vec<VariableId>>,
    },
}

/// One fixed pair with its justification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FixedStatement {
    /// One endpoint.
    pub a: VariableId,
    /// The other endpoint.
    pub b: VariableId,
    /// Present or absent.
    pub kind: FixedKind,
    /// What justifies it.
    pub justification: ScopeJustification,
}

/// The affected variables and the fixed pairs of a localized search.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScopeReceipt {
    affected: Vec<VariableId>,
    fixed: Vec<FixedStatement>,
    identity: Digest,
}

fn refusal(
    code: &'static str,
    detail: &'static str,
    remedy: impl Into<String>,
) -> SelectiveDiscoveryError {
    SelectiveDiscoveryError::refused(code, detail, remedy)
}

fn pair_of(a: VariableId, b: VariableId) -> (VariableId, VariableId) {
    if a <= b { (a, b) } else { (b, a) }
}

impl ScopeReceipt {
    /// A receipt over the contract's `variables`.
    ///
    /// # Errors
    /// No affected variable, a variable the contract does not search, a fixed pair with an
    /// affected endpoint, a pair fixed twice, or a separating set that names an endpoint, a
    /// variable outside the contract or a variable twice.
    pub fn new(
        variables: &[VariableId],
        affected: Vec<VariableId>,
        fixed: Vec<FixedStatement>,
    ) -> Result<Self, SelectiveDiscoveryError> {
        use antecedent_core::reason_details::selective_discovery as detail;
        let known: BTreeSet<VariableId> = variables.iter().copied().collect();
        let mut affected: Vec<VariableId> = affected;
        affected.sort();
        affected.dedup();
        if affected.is_empty() {
            return Err(refusal(
                antecedent_core::reason_code!("invalid_argument"),
                detail::SCOPE_EMPTY,
                "name at least one affected variable",
            ));
        }
        let unknown = |v: &VariableId| !known.contains(v);
        if let Some(v) = affected.iter().find(|v| unknown(v)) {
            return Err(refusal(
                antecedent_core::reason_code!("unknown_variable"),
                detail::SCOPE_UNKNOWN_VARIABLE,
                format!("variable {} is not searched", v.raw()),
            ));
        }
        let affected_set: BTreeSet<VariableId> = affected.iter().copied().collect();
        let mut seen = BTreeSet::new();
        let mut fixed = fixed;
        for statement in &mut fixed {
            let (a, b) = pair_of(statement.a, statement.b);
            statement.a = a;
            statement.b = b;
        }
        fixed.sort_by_key(|s| (s.a, s.b));
        for statement in &fixed {
            if unknown(&statement.a) || unknown(&statement.b) {
                return Err(refusal(
                    antecedent_core::reason_code!("unknown_variable"),
                    detail::SCOPE_UNKNOWN_VARIABLE,
                    format!(
                        "pair {}-{} names a variable that is not searched",
                        statement.a.raw(),
                        statement.b.raw()
                    ),
                ));
            }
            let contradiction = |why: &str| {
                refusal(
                    antecedent_core::reason_code!("invalid_argument"),
                    detail::SCOPE_FIXED_CONTRADICTION,
                    format!("pair {}-{}: {why}", statement.a.raw(), statement.b.raw()),
                )
            };
            if statement.a == statement.b {
                return Err(contradiction("a pair needs two distinct variables"));
            }
            if affected_set.contains(&statement.a) || affected_set.contains(&statement.b) {
                return Err(contradiction(
                    "a pair with an affected endpoint is searched, not fixed",
                ));
            }
            if !seen.insert((statement.a, statement.b)) {
                return Err(contradiction("the pair is fixed more than once"));
            }
            if let FixedKind::Absent { separating_set: Some(set) } = &statement.kind {
                let distinct: BTreeSet<&VariableId> = set.iter().collect();
                let bad = distinct.len() != set.len()
                    || set.iter().any(|v| unknown(v) || *v == statement.a || *v == statement.b);
                if bad {
                    return Err(refusal(
                        antecedent_core::reason_code!("invalid_argument"),
                        detail::SCOPE_SEPARATION_INVALID,
                        format!(
                            "pair {}-{}: the separating set must be distinct searched variables other than the pair",
                            statement.a.raw(),
                            statement.b.raw()
                        ),
                    ));
                }
            }
        }
        let identity = Self::digest(&affected, &fixed);
        Ok(Self { affected, fixed, identity })
    }

    fn digest(affected: &[VariableId], fixed: &[FixedStatement]) -> Digest {
        let mut writer = CanonicalWriter::new(SCOPE_TAG);
        writer.word(affected.len() as u64);
        for v in affected {
            writer.word(u64::from(v.raw()));
        }
        writer.word(fixed.len() as u64);
        for s in fixed {
            writer.word(u64::from(s.a.raw())).word(u64::from(s.b.raw()));
            match &s.kind {
                FixedKind::Present => {
                    writer.word(0);
                }
                FixedKind::Absent { separating_set } => {
                    writer.word(1).presence(separating_set.is_some());
                    if let Some(set) = separating_set {
                        let mut sorted: Vec<u32> = set.iter().map(|v| v.raw()).collect();
                        sorted.sort_unstable();
                        writer.u32s(&sorted);
                    }
                }
            }
            match &s.justification {
                ScopeJustification::LedgerSource(id) => {
                    writer.word(0).bytes(id);
                }
                ScopeJustification::Assumption(text) => {
                    writer.word(1).text(text);
                }
            }
        }
        writer.finish()
    }

    /// The affected variables, sorted.
    #[must_use]
    pub fn affected(&self) -> &[VariableId] {
        &self.affected
    }

    /// The fixed statements, by pair.
    #[must_use]
    pub fn fixed(&self) -> &[FixedStatement] {
        &self.fixed
    }

    /// Canonical identity of the receipt.
    #[must_use]
    pub const fn identity(&self) -> Digest {
        self.identity
    }

    /// The fixed statements that rest on a declared assumption: assertions, not evidence.
    pub fn assumptions(&self) -> impl Iterator<Item = &FixedStatement> {
        self.fixed.iter().filter(|s| matches!(s.justification, ScopeJustification::Assumption(_)))
    }

    /// The ledger sources that justify fixed statements, sorted and distinct.
    #[must_use]
    pub fn ledger_sources(&self) -> Vec<Digest> {
        let set: BTreeSet<Digest> = self
            .fixed
            .iter()
            .filter_map(|s| match &s.justification {
                ScopeJustification::LedgerSource(id) => Some(*id),
                ScopeJustification::Assumption(_) => None,
            })
            .collect();
        set.into_iter().collect()
    }

    /// The contract with the receipt lowered into its background knowledge, and the separating
    /// sets of the fixed separations for the orientation.
    ///
    /// A fixed separation becomes a pair forbidden in both directions plus its separating set;
    /// a fixed adjacency is kept without a test and without a direction. A pair the contract
    /// already requires cannot be fixed absent, nor a forbidden one fixed present.
    ///
    /// # Errors
    /// An algorithm other than static PC or FCI, a contract the receipt does not fit, or a
    /// fixed statement that contradicts the contract's own knowledge.
    pub(crate) fn lower(
        &self,
        contract: &StaticDiscoveryContract,
    ) -> Result<(StaticDiscoveryContract, Vec<FixedSeparation>), SelectiveDiscoveryError> {
        use antecedent_core::reason_details::selective_discovery as detail;
        match contract.algorithm {
            StaticAlgorithm::Pc | StaticAlgorithm::Fci => {}
        }
        // Re-check against this contract's variables.
        Self::new(&contract.variables, self.affected.clone(), self.fixed.clone())?;
        let mut forbidden = contract.constraints.forbidden.to_vec();
        let mut separations = Vec::new();
        let contradiction = |s: &FixedStatement| {
            refusal(
                antecedent_core::reason_code!("invalid_argument"),
                detail::SCOPE_FIXED_CONTRADICTION,
                format!(
                    "pair {}-{} contradicts the contract's background knowledge",
                    s.a.raw(),
                    s.b.raw()
                ),
            )
        };
        for s in &self.fixed {
            match &s.kind {
                FixedKind::Present => {
                    // Adjacency is fixed without a direction, so it is not lowered to a required
                    // link (which would also fix the orientation). The parent cap could drop it.
                    if contract.constraints.is_forbidden(contemp_link(s.a, s.b))
                        || contract.constraints.is_forbidden(contemp_link(s.b, s.a))
                        || contract.constraints.max_parents.is_some()
                    {
                        return Err(contradiction(s));
                    }
                    separations.push(FixedSeparation::Adjacent(s.a, s.b));
                }
                FixedKind::Absent { separating_set } => {
                    if contract.constraints.static_required(s.a, s.b) {
                        return Err(contradiction(s));
                    }
                    forbidden.push(contemp_link(s.a, s.b));
                    forbidden.push(contemp_link(s.b, s.a));
                    if let Some(set) = separating_set {
                        separations.push(FixedSeparation::Absent(s.a, s.b, set.clone()));
                    }
                }
            }
        }
        let mut lowered = contract.clone();
        lowered.constraints.forbidden = Arc::from(forbidden);
        Ok((lowered, separations))
    }
}

/// A static contract and the scope it is searched under.
#[derive(Clone, Debug)]
pub struct ScopedDiscoveryContract {
    /// The contract. It is not changed: the scope lowers beside it.
    pub contract: StaticDiscoveryContract,
    /// The scope.
    pub scope: ScopeReceipt,
}

#[cfg(test)]
mod fa7_scope_identity_tests {
    use super::*;
    #[test]
    fn fa7_scope_receipt_preserves_fixed_pair_and_justification_associations() {
        let v = VariableId::from_raw;
        let variables: Vec<_> = (0..6).map(v).collect();
        let a = FixedStatement {
            a: v(2),
            b: v(3),
            kind: FixedKind::Absent { separating_set: Some(vec![v(0), v(1)]) },
            justification: ScopeJustification::Assumption("first".into()),
        };
        let b = FixedStatement {
            a: v(4),
            b: v(5),
            kind: FixedKind::Present,
            justification: ScopeJustification::LedgerSource([7; 32]),
        };
        let make = |affected, fixed| ScopeReceipt::new(&variables, affected, fixed).unwrap();
        let base = make(vec![v(0), v(1)], vec![a.clone(), b.clone()]);
        let mut reversed = a.clone();
        std::mem::swap(&mut reversed.a, &mut reversed.b);
        if let FixedKind::Absent { separating_set: Some(set) } = &mut reversed.kind {
            set.reverse();
        }
        let reordered = make(vec![v(1), v(0), v(0)], vec![b.clone(), reversed]);
        assert_eq!(base.identity(), reordered.identity());
        let mut reassociated_a = a.clone();
        reassociated_a.justification = b.justification.clone();
        let mut reassociated_b = b.clone();
        reassociated_b.justification = a.justification.clone();
        assert_ne!(
            base.identity(),
            make(vec![v(0), v(1)], vec![reassociated_a, reassociated_b]).identity()
        );
        let mut present = a.clone();
        present.kind = FixedKind::Present;
        assert_ne!(base.identity(), make(vec![v(0), v(1)], vec![present, b.clone()]).identity());
        let mut duplicate = a.clone();
        duplicate.kind = FixedKind::Absent { separating_set: Some(vec![v(0), v(0)]) };
        assert!(
            ScopeReceipt::new(&variables, vec![v(0), v(1)], vec![duplicate, b.clone()]).is_err()
        );
        assert!(ScopeReceipt::new(&variables, vec![v(0), v(1)], vec![a.clone(), a, b]).is_err());
    }
}
