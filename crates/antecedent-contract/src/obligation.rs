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
        /// The coordinate: its components when it was built from a quantity, and the
        /// digest that identifies it either way.
        coordinate: ObligationCoordinate,
    },
}

/// The components of a bound coordinate. Each text component (population, regime, quantity,
/// units, step) is held as the digest of its text, so a coordinate stays `Copy` and two
/// coordinates are compared component by component.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct CoordinateComponents {
    /// Digest of the population identity.
    pub population: SemanticDigest,
    /// Digest of the regime id.
    pub regime: SemanticDigest,
    /// Digest of the quantity (variable) id.
    pub quantity: SemanticDigest,
    /// Digest of the quantity's units.
    pub units: SemanticDigest,
    /// Horizon step.
    pub horizon: u32,
    /// Digest of the operation, node or step that left the obligation open.
    pub step: SemanticDigest,
}

/// A part of an obligation's binding in which two bindings can disagree.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[non_exhaustive]
pub enum ObligationComponent {
    /// The population.
    Population,
    /// The regime.
    Regime,
    /// The quantity.
    Quantity,
    /// The units.
    Units,
    /// The horizon.
    Horizon,
    /// The operation, node or step that left the obligation open.
    Step,
    /// A coordinate with no components (one an operation passed on) that differs by digest.
    Binding,
    /// The kind of scope (program, factor, atom, horizon, bound).
    Scope,
}

impl ObligationComponent {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Population => "population",
            Self::Regime => "regime",
            Self::Quantity => "quantity",
            Self::Units => "units",
            Self::Horizon => "horizon",
            Self::Step => "step",
            Self::Binding => "binding",
            Self::Scope => "scope",
        }
    }
}

/// A bound coordinate: an identifying digest and, when the coordinate was built from a
/// quantity, the components it is made of. The digest of a coordinate with components is
/// derived from them; a coordinate an operation passed on has the digest alone.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct ObligationCoordinate {
    digest: SemanticDigest,
    components: Option<CoordinateComponents>,
}

/// The text form of a coordinate, for the wire forms that carry one: the lowercase hex digest
/// and, when the coordinate has components, each component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CoordinateText {
    /// Lowercase hex digest.
    pub digest: String,
    /// The components, when present.
    pub components: Option<ComponentText>,
}

/// The text form of [`CoordinateComponents`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComponentText {
    /// Lowercase hex digest of the population.
    pub population: String,
    /// Lowercase hex digest of the regime.
    pub regime: String,
    /// Lowercase hex digest of the quantity.
    pub quantity: String,
    /// Lowercase hex digest of the units.
    pub units: String,
    /// Horizon step.
    pub horizon: u32,
    /// Lowercase hex digest of the step.
    pub step: String,
}

fn component_digest(field: &str, value: &str) -> SemanticDigest {
    let mut writer = CanonicalWriter::new("antecedent.contract.obligation_component.v1");
    writer.text(field).text(value);
    SemanticDigest::from_bytes(writer.finish())
}

impl CoordinateComponents {
    /// The components of the coordinate of `quantity` and `step`.
    #[must_use]
    pub fn of(quantity: &ScientificQuantity, step: &str) -> Self {
        Self {
            population: component_digest("population", &quantity.population_id),
            regime: component_digest("regime", &quantity.regime_id),
            quantity: component_digest("quantity", &quantity.variable_id),
            units: component_digest("units", &quantity.units),
            horizon: quantity.horizon,
            step: component_digest("step", step),
        }
    }

    fn digest(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(IdentityDomain::ObligationCoordinate.derive_key());
        writer
            .word(u64::from(IDENTITY_FORMAT))
            .bytes(self.population.as_bytes())
            .bytes(self.regime.as_bytes())
            .bytes(self.quantity.as_bytes())
            .bytes(self.units.as_bytes())
            .word(u64::from(self.horizon))
            .bytes(self.step.as_bytes());
        SemanticDigest::from_bytes(writer.finish())
    }
}

impl ObligationCoordinate {
    /// The coordinate of `quantity` and `step`, with its components.
    #[must_use]
    pub fn of(quantity: &ScientificQuantity, step: &str) -> Self {
        Self::from_components(CoordinateComponents::of(quantity, step))
    }

    /// The coordinate made of `components`; its digest is derived from them.
    #[must_use]
    pub fn from_components(components: CoordinateComponents) -> Self {
        Self { digest: components.digest(), components: Some(components) }
    }

    /// A coordinate known by its digest alone, such as one an operation passed on.
    #[must_use]
    pub const fn derived(digest: SemanticDigest) -> Self {
        Self { digest, components: None }
    }

    /// The coordinate a stored `digest` and optional `components` name, or `None` when the
    /// components do not derive the digest.
    #[must_use]
    pub fn from_parts(
        digest: SemanticDigest,
        components: Option<CoordinateComponents>,
    ) -> Option<Self> {
        match components {
            Some(components) => {
                let coordinate = Self::from_components(components);
                (coordinate.digest == digest).then_some(coordinate)
            }
            None => Some(Self::derived(digest)),
        }
    }

    /// The identifying digest.
    #[must_use]
    pub const fn digest(&self) -> SemanticDigest {
        self.digest
    }

    /// The components, when the coordinate was built from a quantity.
    #[must_use]
    pub const fn components(&self) -> Option<&CoordinateComponents> {
        self.components.as_ref()
    }

    /// Lowercase hex of the digest.
    #[must_use]
    pub fn to_hex(&self) -> String {
        self.digest.to_hex()
    }

    /// The digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        self.digest.as_bytes()
    }

    /// The text form for a wire form.
    #[must_use]
    pub fn to_text(&self) -> CoordinateText {
        CoordinateText {
            digest: self.digest.to_hex(),
            components: self.components.map(|c| ComponentText {
                population: c.population.to_hex(),
                regime: c.regime.to_hex(),
                quantity: c.quantity.to_hex(),
                units: c.units.to_hex(),
                horizon: c.horizon,
                step: c.step.to_hex(),
            }),
        }
    }

    /// The coordinate a [`CoordinateText`] names, or `None` for text that is not canonical
    /// lowercase hex or whose components do not derive its digest.
    #[must_use]
    pub fn from_text(text: &CoordinateText) -> Option<Self> {
        let digest =
            |hex: &str| antecedent_core::digest_from_lower_hex(hex).map(SemanticDigest::from_bytes);
        let components = match &text.components {
            Some(c) => Some(CoordinateComponents {
                population: digest(&c.population)?,
                regime: digest(&c.regime)?,
                quantity: digest(&c.quantity)?,
                units: digest(&c.units)?,
                horizon: c.horizon,
                step: digest(&c.step)?,
            }),
            None => None,
        };
        Self::from_parts(digest(&text.digest)?, components)
    }

    /// The components in which this coordinate differs from `other`, in a fixed order; empty
    /// for equal coordinates. Coordinates without components differ in
    /// [`ObligationComponent::Binding`] when their digests differ.
    #[must_use]
    pub fn differing_components(&self, other: &Self) -> Vec<ObligationComponent> {
        if self.digest == other.digest {
            return Vec::new();
        }
        let (Some(a), Some(b)) = (&self.components, &other.components) else {
            return vec![ObligationComponent::Binding];
        };
        let mut out = Vec::new();
        for (differs, component) in [
            (a.population != b.population, ObligationComponent::Population),
            (a.regime != b.regime, ObligationComponent::Regime),
            (a.quantity != b.quantity, ObligationComponent::Quantity),
            (a.units != b.units, ObligationComponent::Units),
            (a.horizon != b.horizon, ObligationComponent::Horizon),
            (a.step != b.step, ObligationComponent::Step),
        ] {
            if differs {
                out.push(component);
            }
        }
        out
    }
}

impl From<SemanticDigest> for ObligationCoordinate {
    fn from(digest: SemanticDigest) -> Self {
        Self::derived(digest)
    }
}

/// The parts in which two scopes disagree, in a fixed order; empty for equal scopes. Scopes of
/// different kinds disagree in [`ObligationComponent::Scope`], two horizon scopes in
/// [`ObligationComponent::Horizon`], and two bound scopes in the components of their
/// coordinates.
#[must_use]
pub fn obligation_scope_disagreement(
    a: ObligationScope,
    b: ObligationScope,
) -> Vec<ObligationComponent> {
    match (a, b) {
        (ObligationScope::Bound { coordinate: x }, ObligationScope::Bound { coordinate: y }) => {
            x.differing_components(&y)
        }
        (ObligationScope::Horizon { horizon: x }, ObligationScope::Horizon { horizon: y }) => {
            if x == y { Vec::new() } else { vec![ObligationComponent::Horizon] }
        }
        _ if a == b => Vec::new(),
        _ => vec![ObligationComponent::Scope],
    }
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
/// The digest derives from the components of [`ObligationCoordinate::of`]: one canonical
/// stream under the obligation-coordinate identity domain, the identity format word, then the
/// digests of the population identity, the regime id, the quantity (variable) id and its
/// units, then the horizon as one word, then the digest of `tag`, the operation, node or step
/// that left the obligation open. A change to any single input changes the digest.
#[doc(hidden)]
#[must_use]
pub fn obligation_coordinate(quantity: &ScientificQuantity, tag: &str) -> SemanticDigest {
    ObligationCoordinate::of(quantity, tag).digest()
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
    ObligationScope::Bound {
        coordinate: ObligationCoordinate::derived(SemanticDigest::from_bytes(writer.finish())),
    }
}

/// Text form of a scope: the stable name, with the horizon step after `horizon:`. A bound
/// scope is the fixed label `bound`; its coordinate travels apart from the text (see
/// [`obligation_scope_from_parts`]).
#[doc(hidden)]
#[must_use]
pub fn obligation_scope_text(scope: ObligationScope) -> String {
    match scope {
        ObligationScope::Horizon { horizon } => format!("horizon:{horizon}"),
        other => other.as_str().to_owned(),
    }
}

/// The scope a canonical [`obligation_scope_text`] names, or `None` for any other
/// text, so a text decodes only if it re-encodes to the same bytes. The label `bound`
/// names no scope on its own: it needs a coordinate ([`obligation_scope_from_parts`]).
#[doc(hidden)]
#[must_use]
pub fn obligation_scope_from_text(text: &str) -> Option<ObligationScope> {
    match text {
        "program" => Some(ObligationScope::Program),
        "factor" => Some(ObligationScope::Factor),
        "atom" => Some(ObligationScope::Atom),
        _ => {
            let step = text.strip_prefix("horizon:")?;
            let horizon: u32 = step.parse().ok()?;
            (horizon.to_string() == step).then_some(ObligationScope::Horizon { horizon })
        }
    }
}

/// The scope a [`obligation_scope_text`] and the coordinate that travelled with it name: the
/// label `bound` with a coordinate is a bound scope; any other text with no coordinate is
/// read by [`obligation_scope_from_text`]. `None` for a coordinate beside any other text, a
/// `bound` label without one, and text that is not canonical.
#[doc(hidden)]
#[must_use]
pub fn obligation_scope_from_parts(
    text: &str,
    coordinate: Option<ObligationCoordinate>,
) -> Option<ObligationScope> {
    match (text, coordinate) {
        ("bound", Some(coordinate)) => Some(ObligationScope::Bound { coordinate }),
        ("bound", None) | (_, Some(_)) => None,
        (text, None) => obligation_scope_from_text(text),
    }
}

/// The coordinate of a scope, when it is bound.
#[doc(hidden)]
#[must_use]
pub const fn obligation_scope_coordinate(scope: ObligationScope) -> Option<ObligationCoordinate> {
    match scope {
        ObligationScope::Bound { coordinate } => Some(coordinate),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::quantity::QuantityRole;

    #[test]
    fn scope_text_round_trips_every_scope_and_refuses_other_text() {
        for scope in [
            ObligationScope::Program,
            ObligationScope::Factor,
            ObligationScope::Atom,
            ObligationScope::Horizon { horizon: 0 },
            ObligationScope::Horizon { horizon: 12 },
        ] {
            let text = obligation_scope_text(scope);
            assert_eq!(obligation_scope_from_text(&text), Some(scope), "{text}");
            assert_eq!(obligation_scope_from_parts(&text, None), Some(scope), "{text}");
        }
        assert_eq!(obligation_scope_text(ObligationScope::Program), "program");
        for refused in [
            "",
            "bound",
            "horizon",
            "horizon:",
            "horizon:+3",
            "horizon:03",
            "horizon:-1",
            "bound:abc",
            "Program",
        ] {
            assert_eq!(obligation_scope_from_text(refused), None, "{refused:?}");
        }
    }

    #[test]
    fn a_bound_scope_is_a_fixed_label_and_its_coordinate_travels_apart() {
        let coordinate = ObligationCoordinate::of(&quantity(), "step_1");
        let scope = ObligationScope::Bound { coordinate };
        assert_eq!(obligation_scope_text(scope), "bound");
        assert_eq!(obligation_scope_from_parts("bound", Some(coordinate)), Some(scope));
        assert_eq!(obligation_scope_coordinate(scope), Some(coordinate));
        assert_eq!(obligation_scope_coordinate(ObligationScope::Program), None);
        // A label alone, a coordinate beside another label and the old digest text name no scope.
        assert_eq!(obligation_scope_from_parts("bound", None), None);
        assert_eq!(obligation_scope_from_parts("program", Some(coordinate)), None);
        let old_text = format!("bound:{}", coordinate.to_hex());
        assert_eq!(obligation_scope_from_parts(&old_text, None), None);
    }

    #[test]
    fn a_coordinate_round_trips_through_its_text_with_every_component() {
        let coordinate = ObligationCoordinate::of(&quantity(), "step_1");
        let text = coordinate.to_text();
        assert_eq!(ObligationCoordinate::from_text(&text), Some(coordinate));
        let components = coordinate.components().expect("built from a quantity");
        assert_eq!(components.horizon, 2);
        assert_eq!(text.components.as_ref().map(|c| c.horizon), Some(2));
        // A coordinate known by digest alone carries no components and round trips.
        let derived = ObligationCoordinate::derived(SemanticDigest::from_bytes([7; 32]));
        assert_eq!(derived.to_text().components, None);
        assert_eq!(ObligationCoordinate::from_text(&derived.to_text()), Some(derived));
        // Components that do not derive the stored digest, and non-canonical hex, are refused.
        let mut forged = text.clone();
        forged.components.as_mut().expect("components").horizon = 3;
        assert_eq!(ObligationCoordinate::from_text(&forged), None);
        let mut upper = text;
        upper.digest = upper.digest.to_uppercase();
        assert_eq!(ObligationCoordinate::from_text(&upper), None);
    }

    #[test]
    fn two_coordinates_report_exactly_the_components_in_which_they_differ() {
        let base = ObligationCoordinate::of(&quantity(), "step_1");
        assert!(base.differing_components(&base).is_empty());
        let mut q = quantity();
        q.horizon = 3;
        assert_eq!(
            base.differing_components(&ObligationCoordinate::of(&q, "step_1")),
            vec![ObligationComponent::Horizon]
        );
        let mut q = quantity();
        q.population_id = "children".into();
        assert_eq!(
            base.differing_components(&ObligationCoordinate::of(&q, "step_1")),
            vec![ObligationComponent::Population]
        );
        let mut q = quantity();
        q.units = "mg_per_dl".into();
        assert_eq!(
            base.differing_components(&ObligationCoordinate::of(&q, "step_1")),
            vec![ObligationComponent::Units]
        );
        let mut q = quantity();
        q.variable_id = "schema.other".into();
        q.horizon = 5;
        assert_eq!(
            base.differing_components(&ObligationCoordinate::of(&q, "step_1")),
            vec![ObligationComponent::Quantity, ObligationComponent::Horizon]
        );
        assert_eq!(
            base.differing_components(&ObligationCoordinate::of(&quantity(), "step_2")),
            vec![ObligationComponent::Step]
        );
        let derived = ObligationCoordinate::derived(SemanticDigest::from_bytes([9; 32]));
        assert_eq!(base.differing_components(&derived), vec![ObligationComponent::Binding]);
        let bound = |c| ObligationScope::Bound { coordinate: c };
        assert_eq!(
            obligation_scope_disagreement(bound(base), bound(derived)),
            vec![ObligationComponent::Binding]
        );
        assert_eq!(
            obligation_scope_disagreement(
                ObligationScope::Horizon { horizon: 1 },
                ObligationScope::Horizon { horizon: 2 }
            ),
            vec![ObligationComponent::Horizon]
        );
        assert_eq!(
            obligation_scope_disagreement(ObligationScope::Program, bound(base)),
            vec![ObligationComponent::Scope]
        );
        assert!(obligation_scope_disagreement(bound(base), bound(base)).is_empty());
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
        let part = |field: &str, value: &str| component_digest(field, value);
        let mut expected = CanonicalWriter::new("antecedent.identity.obligation_coordinate.v1");
        expected
            .word(2)
            .bytes(part("population", "adults").as_bytes())
            .bytes(part("regime", "observational").as_bytes())
            .bytes(part("quantity", "schema.outcome").as_bytes())
            .bytes(part("units", "mmol_per_l").as_bytes())
            .word(2)
            .bytes(part("step", "compose.node_3").as_bytes());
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
        let low = ObligationScope::Bound { coordinate: SemanticDigest::from_bytes([1; 32]).into() };
        let high =
            ObligationScope::Bound { coordinate: SemanticDigest::from_bytes([2; 32]).into() };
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

    fn spec_blocks(
        kind: ObligationKind,
        status: antecedent_core::assumption::AssumptionStatus,
    ) -> bool {
        let kind_blocks = match kind {
            ObligationKind::CheckNotRun | ObligationKind::FailedCheck => true,
            ObligationKind::UserAssertion
            | ObligationKind::GraphicalImplication
            | ObligationKind::EmpiricalDiagnostic
            | ObligationKind::Uncheckable => false,
        };
        let status_blocks = match status {
            antecedent_core::assumption::AssumptionStatus::Declared
            | antecedent_core::assumption::AssumptionStatus::Contradicted => true,
            antecedent_core::assumption::AssumptionStatus::Supported
            | antecedent_core::assumption::AssumptionStatus::Untestable => false,
        };
        kind_blocks || status_blocks
    }

    #[test]
    fn a_record_blocks_a_stronger_claim_exactly_when_its_check_or_assumption_does() {
        use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
        let kinds = [
            ObligationKind::UserAssertion,
            ObligationKind::GraphicalImplication,
            ObligationKind::EmpiricalDiagnostic,
            ObligationKind::FailedCheck,
            ObligationKind::Uncheckable,
            ObligationKind::CheckNotRun,
        ];
        let statuses = [
            AssumptionStatus::Declared,
            AssumptionStatus::Supported,
            AssumptionStatus::Contradicted,
            AssumptionStatus::Untestable,
        ];
        for kind in kinds {
            for status in statuses {
                let record = ObligationRecord::new(
                    "obligation",
                    ObligationScope::Program,
                    AssumptionSource::UserDeclared,
                    kind,
                    status,
                    "description",
                );
                assert_eq!(
                    record.is_unresolved(),
                    spec_blocks(kind, status),
                    "{kind:?} {status:?}"
                );
                let evidenced = record.with_required_check("check");
                assert_eq!(
                    evidenced.is_unresolved(),
                    spec_blocks(kind, status),
                    "evidence does not change the block"
                );
            }
        }
    }
}
