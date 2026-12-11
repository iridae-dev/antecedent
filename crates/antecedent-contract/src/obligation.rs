//! Typed obligation references that extend [`antecedent_core::AssumptionRecord`].
//!
//! This is not a parallel assumption taxonomy. Source, status, and the
//! assumption itself reuse the existing records. Obligations add a stable
//! id, a finer scope, a required check, and how the obligation entered.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::assumption::{Assumption, AssumptionSource, AssumptionStatus};
use antecedent_core::identity::{CanonicalWriter, IDENTITY_FORMAT, IdentityDomain, SemanticDigest};

use crate::quantity::ScientificQuantity;

/// Scope at which an obligation applies.
///
/// Scopes are ordered (variant order, then fields) so obligations keyed by
/// id and scope have one canonical sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[non_exhaustive]
pub enum ObligationScope {
    /// Entire compiled program.
    Program,
    /// One identified factor / functional factor.
    Factor,
    /// One structural atom (graph / completion).
    Atom,
    /// One temporal horizon.
    Horizon {
        /// Horizon step.
        horizon: u32,
    },
    /// One bound coordinate: the population, regime, quantity, units and
    /// horizon the obligation applies to, with the operation, node or step
    /// that left it open. Two obligations with the same id and different
    /// coordinates are different obligations and cannot be merged.
    Bound {
        /// Digest of the coordinate (see [`obligation_coordinate`]).
        coordinate: SemanticDigest,
    },
}

impl ObligationScope {
    /// Stable `snake_case` name (horizon includes the step).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Program => "program",
            Self::Factor => "factor",
            Self::Atom => "atom",
            Self::Horizon { .. } => "horizon",
            Self::Bound { .. } => "bound",
        }
    }
}

/// How an obligation was introduced or last evaluated.
///
/// Distinct from [`AssumptionStatus`]: a passed refuter is an empirical
/// diagnostic, not a proof of an observational assumption.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ObligationKind {
    /// Caller-declared premise.
    UserAssertion,
    /// Implied by the accepted graph / identifier.
    GraphicalImplication,
    /// Empirical diagnostic that was run.
    EmpiricalDiagnostic,
    /// Empirical diagnostic that failed.
    FailedCheck,
    /// Not empirically testable from available evidence.
    Uncheckable,
    /// Required check has not been run.
    CheckNotRun,
}

impl ObligationKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserAssertion => "user_assertion",
            Self::GraphicalImplication => "graphical_implication",
            Self::EmpiricalDiagnostic => "empirical_diagnostic",
            Self::FailedCheck => "failed_check",
            Self::Uncheckable => "uncheckable",
            Self::CheckNotRun => "check_not_run",
        }
    }

    /// Whether this obligation is still unresolved.
    #[must_use]
    pub const fn is_unresolved(self) -> bool {
        matches!(self, Self::CheckNotRun | Self::FailedCheck)
    }
}

/// One scoped obligation referenced by a contract or claim.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ObligationRecord {
    /// Stable obligation id.
    pub id: Arc<str>,
    /// Program / factor / atom / horizon.
    pub scope: ObligationScope,
    /// How the underlying assumption entered, when one exists.
    pub source: AssumptionSource,
    /// How the obligation was introduced or last evaluated.
    pub kind: ObligationKind,
    /// Validation status of the underlying assumption.
    pub status: AssumptionStatus,
    /// Required check or declaration id, when one exists.
    pub required_check: Option<Arc<str>>,
    /// Evidence reference (artifact id, diagnostic code, or fixture).
    pub evidence: Option<Arc<str>>,
    /// Underlying assumption, when this obligation wraps one.
    pub assumption: Option<Assumption>,
    /// Human-readable description.
    pub description: Arc<str>,
}

impl ObligationRecord {
    /// Construct a fully specified obligation.
    #[must_use]
    pub fn new(
        id: impl Into<Arc<str>>,
        scope: ObligationScope,
        source: AssumptionSource,
        kind: ObligationKind,
        status: AssumptionStatus,
        description: impl Into<Arc<str>>,
    ) -> Self {
        Self {
            id: id.into(),
            scope,
            source,
            kind,
            status,
            required_check: None,
            evidence: None,
            assumption: None,
            description: description.into(),
        }
    }

    /// Attach a required check id.
    #[must_use]
    pub fn with_required_check(mut self, check: impl Into<Arc<str>>) -> Self {
        self.required_check = Some(check.into());
        self
    }

    /// Attach the underlying assumption.
    #[must_use]
    pub fn with_assumption(mut self, assumption: Assumption) -> Self {
        self.assumption = Some(assumption);
        self
    }

    /// Whether this obligation still blocks a stronger claim.
    #[must_use]
    pub const fn is_unresolved(&self) -> bool {
        obligation_unresolved(self.kind, self.status)
    }
}

/// Whether an obligation of this kind, on an assumption with this status,
/// still blocks a stronger claim: its check did not run or failed, or its
/// assumption is only declared or is contradicted.
const fn obligation_unresolved(kind: ObligationKind, status: AssumptionStatus) -> bool {
    kind.is_unresolved()
        || matches!(status, AssumptionStatus::Declared | AssumptionStatus::Contradicted)
}

/// Digest of the coordinate an obligation is bound to.
///
/// The payload is one canonical stream under the obligation-coordinate identity
/// domain: the identity format word, then the text of the population identity,
/// the regime id, the quantity (variable) id and its units, then the horizon as
/// one word, then `tag`, the operation, node or step that left the obligation
/// open. Every field is length-framed, so no two coordinates share a stream and
/// a change to any single input changes the digest.
#[doc(hidden)]
#[must_use]
pub fn obligation_coordinate(quantity: &ScientificQuantity, tag: &str) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(IdentityDomain::ObligationCoordinate.derive_key());
    writer
        .word(u64::from(IDENTITY_FORMAT))
        .text(&quantity.population_id)
        .text(&quantity.regime_id)
        .text(&quantity.variable_id)
        .text(&quantity.units)
        .word(u64::from(quantity.horizon))
        .text(tag);
    SemanticDigest::from_bytes(writer.finish())
}

/// The scope a surviving obligation carries once an operation passes it on from
/// the claim `origin`.
///
/// The result is a [`ObligationScope::Bound`] scope whose coordinate digests the
/// binding the obligation had (`previous`, with its horizon or coordinate), the
/// identity of the claim it came from and the `operation` that passed it on. The
/// payload is one canonical stream under the obligation-coordinate identity
/// domain that opens with a word no quantity coordinate stream can open with,
/// so a passed-on coordinate never equals one built by [`obligation_coordinate`].
/// The same inputs give the same scope; a change to any one gives another.
#[doc(hidden)]
#[must_use]
pub fn obligation_passed_on(
    previous: ObligationScope,
    origin: SemanticDigest,
    operation: &str,
) -> ObligationScope {
    let mut writer = CanonicalWriter::new(IdentityDomain::ObligationCoordinate.derive_key());
    writer.word(u64::from(IDENTITY_FORMAT)).word(u64::MAX).text(previous.as_str());
    match previous {
        ObligationScope::Horizon { horizon } => {
            writer.word(u64::from(horizon));
        }
        ObligationScope::Bound { coordinate } => {
            writer.bytes(coordinate.as_bytes());
        }
        _ => {}
    }
    writer.bytes(origin.as_bytes()).text(operation);
    ObligationScope::Bound { coordinate: SemanticDigest::from_bytes(writer.finish()) }
}

/// Text form of a scope that keeps its payload: the stable name, with the
/// horizon step after `horizon:` and the lowercase coordinate digest after
/// `bound:`. A scope without a payload is its [`ObligationScope::as_str`] name.
#[doc(hidden)]
#[must_use]
pub fn obligation_scope_text(scope: ObligationScope) -> String {
    match scope {
        ObligationScope::Horizon { horizon } => format!("horizon:{horizon}"),
        ObligationScope::Bound { coordinate } => format!("bound:{}", coordinate.to_hex()),
        other => other.as_str().to_owned(),
    }
}

/// The scope a canonical [`obligation_scope_text`] names, or `None` for any other
/// text, so a text decodes only if it re-encodes to the same bytes.
#[doc(hidden)]
#[must_use]
pub fn obligation_scope_from_text(text: &str) -> Option<ObligationScope> {
    match text {
        "program" => Some(ObligationScope::Program),
        "factor" => Some(ObligationScope::Factor),
        "atom" => Some(ObligationScope::Atom),
        _ => {
            if let Some(step) = text.strip_prefix("horizon:") {
                let horizon: u32 = step.parse().ok()?;
                (horizon.to_string() == step).then_some(ObligationScope::Horizon { horizon })
            } else {
                let hex = text.strip_prefix("bound:")?;
                antecedent_core::digest_from_lower_hex(hex).map(|bytes| ObligationScope::Bound {
                    coordinate: SemanticDigest::from_bytes(bytes),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::quantity::QuantityRole;

    #[test]
    fn scope_text_round_trips_every_scope_and_refuses_other_text() {
        let digest = SemanticDigest::from_bytes([7; 32]);
        for scope in [
            ObligationScope::Program,
            ObligationScope::Factor,
            ObligationScope::Atom,
            ObligationScope::Horizon { horizon: 0 },
            ObligationScope::Horizon { horizon: 12 },
            ObligationScope::Bound { coordinate: digest },
        ] {
            let text = obligation_scope_text(scope);
            assert_eq!(obligation_scope_from_text(&text), Some(scope), "{text}");
        }
        assert_eq!(obligation_scope_text(ObligationScope::Program), "program");
        let upper = format!("bound:{}", digest.to_hex().to_uppercase());
        let long = format!("bound:{}x", digest.to_hex());
        for refused in [
            "",
            "bound",
            "horizon",
            "horizon:",
            "horizon:+3",
            "horizon:03",
            "horizon:-1",
            "bound:abc",
            upper.as_str(),
            long.as_str(),
            "Program",
        ] {
            assert_eq!(obligation_scope_from_text(refused), None, "{refused:?}");
        }
    }

    #[test]
    fn a_passed_on_scope_binds_the_previous_binding_the_origin_and_the_operation() {
        let origin = SemanticDigest::from_bytes([1; 32]);
        let other_origin = SemanticDigest::from_bytes([2; 32]);
        let base = obligation_passed_on(ObligationScope::Program, origin, "compose");
        assert!(matches!(base, ObligationScope::Bound { .. }));
        assert_eq!(base, obligation_passed_on(ObligationScope::Program, origin, "compose"));
        let others = [
            obligation_passed_on(ObligationScope::Factor, origin, "compose"),
            obligation_passed_on(ObligationScope::Horizon { horizon: 1 }, origin, "compose"),
            obligation_passed_on(ObligationScope::Horizon { horizon: 2 }, origin, "compose"),
            obligation_passed_on(ObligationScope::Program, other_origin, "compose"),
            obligation_passed_on(ObligationScope::Program, origin, "other"),
            obligation_passed_on(base, origin, "compose"),
        ];
        for (index, other) in others.iter().enumerate() {
            assert_ne!(*other, base, "input {index} did not change the scope");
            assert_eq!(others.iter().filter(|o| *o == other).count(), 1, "input {index}");
        }
    }

    fn quantity() -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "schema.outcome".into(),
            variable_name: "outcome".into(),
            role: QuantityRole::Outcome,
            units: "mmol_per_l".into(),
            population_id: "adults".into(),
            regime_id: "observational".into(),
            horizon: 2,
            functional_id: "mean".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    #[test]
    fn the_coordinate_digest_is_the_framed_payload_in_its_domain() {
        let mut expected = CanonicalWriter::new("antecedent.identity.obligation_coordinate.v1");
        expected
            .word(2)
            .text("adults")
            .text("observational")
            .text("schema.outcome")
            .text("mmol_per_l")
            .word(2)
            .text("compose.node_3");
        assert_eq!(
            obligation_coordinate(&quantity(), "compose.node_3"),
            SemanticDigest::from_bytes(expected.finish())
        );
    }

    #[test]
    fn the_coordinate_digest_changes_with_every_single_input() {
        let base = obligation_coordinate(&quantity(), "step_1");
        assert_eq!(base, obligation_coordinate(&quantity(), "step_1"));
        let mut changed = Vec::new();
        let mut q = quantity();
        q.population_id = "children".into();
        changed.push(obligation_coordinate(&q, "step_1"));
        let mut q = quantity();
        q.regime_id = "do(treatment=1)".into();
        changed.push(obligation_coordinate(&q, "step_1"));
        let mut q = quantity();
        q.variable_id = "schema.other".into();
        changed.push(obligation_coordinate(&q, "step_1"));
        let mut q = quantity();
        q.units = "mg_per_dl".into();
        changed.push(obligation_coordinate(&q, "step_1"));
        let mut q = quantity();
        q.horizon = 3;
        changed.push(obligation_coordinate(&q, "step_1"));
        changed.push(obligation_coordinate(&quantity(), "step_2"));
        for (index, digest) in changed.iter().enumerate() {
            assert_ne!(*digest, base, "input {index} did not change the digest");
            assert!(
                changed.iter().filter(|other| *other == digest).count() == 1,
                "input {index} collides with another changed input"
            );
        }
        // A label is not part of the coordinate.
        let mut q = quantity();
        q.variable_name = "renamed".into();
        assert_eq!(obligation_coordinate(&q, "step_1"), base);
    }

    #[test]
    fn framing_separates_adjacent_fields() {
        let mut shifted = quantity();
        shifted.population_id = "adult".into();
        shifted.regime_id = "sobservational".into();
        assert_ne!(
            obligation_coordinate(&shifted, "step_1"),
            obligation_coordinate(&quantity(), "step_1")
        );
    }

    #[test]
    fn bound_scopes_are_named_and_ordered() {
        let low = ObligationScope::Bound { coordinate: SemanticDigest::from_bytes([1; 32]) };
        let high = ObligationScope::Bound { coordinate: SemanticDigest::from_bytes([2; 32]) };
        assert_eq!(low.as_str(), "bound");
        assert_eq!(ObligationScope::Program.as_str(), "program");
        assert_eq!(ObligationScope::Factor.as_str(), "factor");
        assert_eq!(ObligationScope::Atom.as_str(), "atom");
        assert_eq!(ObligationScope::Horizon { horizon: 4 }.as_str(), "horizon");
        assert!(low < high);
        assert!(ObligationScope::Horizon { horizon: 4 } < low);
    }

    #[test]
    fn unresolved_kinds_are_explicit() {
        assert!(ObligationKind::CheckNotRun.is_unresolved());
        assert!(ObligationKind::FailedCheck.is_unresolved());
        assert!(!ObligationKind::GraphicalImplication.is_unresolved());
        assert!(!ObligationKind::EmpiricalDiagnostic.is_unresolved());
    }
}
