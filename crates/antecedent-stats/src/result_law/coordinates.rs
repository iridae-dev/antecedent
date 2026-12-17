//! The coordinates of the quantity a law describes, one set per column.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

use super::error::DeclarationError;

/// The one regime coordinate of a column: which regime of the world the quantity is defined in.
///
/// A regime is the observed regime (nature's own, optionally named by a label such as the policy
/// regime in force in the data) or a regime with an intervention schedule. The schedule is part
/// of the regime's identity, so two regimes with different schedules are two coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Regime {
    label: Option<SemanticDigest>,
    schedule: Option<SemanticDigest>,
}

impl Regime {
    /// The observed regime, with no label.
    #[must_use]
    pub const fn observed() -> Self {
        Self { label: None, schedule: None }
    }

    /// A regime in which the intervention schedule named by `schedule` is in force.
    #[must_use]
    pub const fn with_schedule(schedule: SemanticDigest) -> Self {
        Self { label: None, schedule: Some(schedule) }
    }

    /// The same regime under a label: the identity of the regime or population-specific context
    /// the data were realised in.
    #[must_use]
    pub const fn labelled(mut self, label: SemanticDigest) -> Self {
        self.label = Some(label);
        self
    }

    /// Whether this is the observed regime: no intervention schedule.
    #[must_use]
    pub const fn is_observed(&self) -> bool {
        self.schedule.is_none()
    }

    /// The label, when one was given.
    #[must_use]
    pub const fn label(&self) -> Option<&SemanticDigest> {
        self.label.as_ref()
    }

    /// The identity of the intervention schedule, when there is one.
    #[must_use]
    pub const fn schedule(&self) -> Option<&SemanticDigest> {
        self.schedule.as_ref()
    }

    /// The identity of the regime: a digest of the label and the schedule.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(REGIME_TAG);
        self.encode(&mut writer);
        SemanticDigest::from_bytes(writer.finish())
    }
}

/// The domain tag of a regime identity.
const REGIME_TAG: &str = "antecedent.result_law.regime.v1";

fn encode_optional(writer: &mut CanonicalWriter, digest: Option<&SemanticDigest>) {
    match digest {
        Some(digest) => {
            writer.presence(true).bytes(digest.as_bytes());
        }
        None => {
            writer.presence(false);
        }
    }
}

impl CanonicalEncode for Regime {
    fn encode(&self, writer: &mut CanonicalWriter) {
        encode_optional(writer, self.label.as_ref());
        encode_optional(writer, self.schedule.as_ref());
    }
}

/// The five coordinates every quantity has, each as the digest of its declaration (the regime
/// as a [`Regime`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantityCoordinates {
    /// The population the quantity is about.
    pub population: SemanticDigest,
    /// The regime, with its intervention schedule when it has one.
    pub regime: Regime,
    /// The horizon.
    pub horizon: SemanticDigest,
    /// The functional of the outcome.
    pub functional: SemanticDigest,
    /// The units.
    pub units: SemanticDigest,
}

impl CanonicalEncode for QuantityCoordinates {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.bytes(self.population.as_bytes());
        self.regime.encode(writer);
        writer
            .bytes(self.horizon.as_bytes())
            .bytes(self.functional.as_bytes())
            .bytes(self.units.as_bytes());
    }
}

/// The role a variable plays in the structure the law is about.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum VariableRole {
    /// An outcome.
    Outcome,
    /// A treatment or exposure.
    Treatment,
    /// A covariate.
    Covariate,
    /// A latent state.
    State,
    /// A parameter.
    Parameter,
    /// A declared aggregate of other quantities.
    Aggregate,
}

impl VariableRole {
    /// Canonical tag word; append-only.
    const fn tag(self) -> u64 {
        match self {
            Self::Outcome => 1,
            Self::Treatment => 2,
            Self::Covariate => 3,
            Self::State => 4,
            Self::Parameter => 5,
            Self::Aggregate => 6,
        }
    }
}

/// The coordinates of one column of a law: the variable and its role where known, the five
/// quantity coordinates, the conditioning events and the scale or transform.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColumnCoordinate {
    variable: Option<String>,
    role: Option<VariableRole>,
    quantity: QuantityCoordinates,
    conditioning: Vec<SemanticDigest>,
    transform: Option<SemanticDigest>,
}

impl ColumnCoordinate {
    /// A column with these quantity coordinates, no variable name, no conditioning events and
    /// no transform.
    #[must_use]
    pub fn new(quantity: QuantityCoordinates) -> Self {
        Self { variable: None, role: None, quantity, conditioning: Vec::new(), transform: None }
    }

    /// The same column naming its variable.
    #[must_use]
    pub fn with_variable(mut self, variable: impl Into<String>) -> Self {
        self.variable = Some(variable.into());
        self
    }

    /// The same column with the role of its variable.
    #[must_use]
    pub fn with_role(mut self, role: VariableRole) -> Self {
        self.role = Some(role);
        self
    }

    /// The same column conditioned on one more event (a digest of the event's declaration).
    /// The events are a set: order and repeats do not matter.
    #[must_use]
    pub fn with_conditioning(mut self, event: SemanticDigest) -> Self {
        self.conditioning.push(event);
        self.conditioning = antecedent_core::canonical_order::set(self.conditioning);
        self
    }

    /// The same column on the scale or transform named by `transform`.
    #[must_use]
    pub fn with_transform(mut self, transform: SemanticDigest) -> Self {
        self.transform = Some(transform);
        self
    }

    /// The variable name, when known.
    #[must_use]
    pub fn variable(&self) -> Option<&str> {
        self.variable.as_deref()
    }

    /// The role of the variable, when known.
    #[must_use]
    pub const fn role(&self) -> Option<VariableRole> {
        self.role
    }

    /// The five quantity coordinates.
    #[must_use]
    pub const fn quantity(&self) -> &QuantityCoordinates {
        &self.quantity
    }

    /// The regime of the column.
    #[must_use]
    pub const fn regime(&self) -> &Regime {
        &self.quantity.regime
    }

    /// The conditioning events, sorted and without repeats.
    #[must_use]
    pub fn conditioning(&self) -> &[SemanticDigest] {
        &self.conditioning
    }

    /// The scale or transform, when the column is not on the natural scale.
    #[must_use]
    pub const fn transform(&self) -> Option<&SemanticDigest> {
        self.transform.as_ref()
    }
}

impl CanonicalEncode for ColumnCoordinate {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.opt_text(self.variable.as_deref());
        writer.opt_word(self.role.map(VariableRole::tag));
        self.quantity.encode(writer);
        writer.digest_set(self.conditioning.iter().map(|d| *d.as_bytes()).collect());
        encode_optional(writer, self.transform.as_ref());
    }
}

/// The coordinates of every column of a law.
///
/// Either one coordinate shared by every column, whatever their number, or one per column.
/// Per-column coordinates that are all equal are stored as the shared case, so one law has one
/// spelling.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Coordinates {
    columns: Vec<ColumnCoordinate>,
    shared: bool,
}

impl Coordinates {
    /// One coordinate for every column of the law.
    #[must_use]
    pub fn uniform(column: ColumnCoordinate) -> Self {
        Self { columns: vec![column], shared: true }
    }

    /// One coordinate per column, in column order.
    ///
    /// # Errors
    /// [`DeclarationError::NoColumns`] for an empty list.
    pub fn per_column(columns: Vec<ColumnCoordinate>) -> Result<Self, DeclarationError> {
        let Some(first) = columns.first() else {
            return Err(DeclarationError::NoColumns);
        };
        if columns.iter().all(|column| column == first) {
            return Ok(Self::uniform(first.clone()));
        }
        Ok(Self { columns, shared: false })
    }

    /// Whether one coordinate stands for every column.
    #[must_use]
    pub const fn is_uniform(&self) -> bool {
        self.shared
    }

    /// The distinct coordinates: one entry when uniform, one per column otherwise.
    #[must_use]
    pub fn columns(&self) -> &[ColumnCoordinate] {
        &self.columns
    }

    /// The coordinate of column `index`, or `None` for an index past a per-column list.
    #[must_use]
    pub fn column(&self, index: usize) -> Option<&ColumnCoordinate> {
        if self.shared { self.columns.first() } else { self.columns.get(index) }
    }

    /// The first column's coordinate (the shared one when uniform).
    #[must_use]
    pub fn first(&self) -> &ColumnCoordinate {
        &self.columns[0]
    }

    /// Refuse a per-column list whose length is not the law's number of columns.
    ///
    /// # Errors
    /// [`DeclarationError::ColumnCount`].
    pub fn check_dimension(&self, dimension: usize) -> Result<(), DeclarationError> {
        if self.shared || self.columns.len() == dimension {
            Ok(())
        } else {
            Err(DeclarationError::ColumnCount { declared: self.columns.len(), dimension })
        }
    }
}

impl CanonicalEncode for Coordinates {
    /// Tags are append-only: `1` shared by every column, `2` one per column.
    fn encode(&self, writer: &mut CanonicalWriter) {
        if self.shared {
            // One coordinate stands for every column, so no count is written.
            writer.word(1);
            if let Some(column) = self.columns.first() {
                column.encode(writer);
            }
        } else {
            writer.word(2).ordered_items(&self.columns, |w, column| column.encode(w));
        }
    }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    fn digest(n: u8) -> SemanticDigest {
        SemanticDigest::from_bytes([n; 32])
    }
    fn quantity() -> QuantityCoordinates {
        QuantityCoordinates {
            population: digest(1),
            regime: Regime::observed(),
            horizon: digest(2),
            functional: digest(3),
            units: digest(4),
        }
    }
    fn encoded(value: &impl CanonicalEncode) -> [u8; 32] {
        let mut w = CanonicalWriter::new("coordinate-test");
        value.encode(&mut w);
        w.finish()
    }
    #[test]
    fn site_column_coordinate_roles_and_condition_sets() {
        let mut ids = BTreeMap::new();
        for name in 0..2 {
            for role in 0..2 {
                for mask in 0..4 {
                    for transform in 0..2 {
                        for reverse in [false, true] {
                            let mut column = ColumnCoordinate::new(quantity())
                                .with_variable(if name == 0 { "a" } else { "b" })
                                .with_role(if role == 0 {
                                    VariableRole::Outcome
                                } else {
                                    VariableRole::Treatment
                                });
                            let mut conditions: Vec<_> =
                                (0..2).filter(|i| mask & (1 << i) != 0).collect();
                            if reverse {
                                conditions.reverse();
                                if let Some(first) = conditions.first().copied() {
                                    conditions.push(first);
                                }
                            }
                            for i in conditions {
                                column = column.with_conditioning(digest(
                                    u8::try_from(i).expect("index is below two") + 5,
                                ));
                            }
                            if transform == 1 {
                                column = column.with_transform(digest(9));
                            }
                            let key = (name, role, mask, transform);
                            if let Some(old) = ids.insert(encoded(&column), key) {
                                assert_eq!(old, key);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(ids.len(), 32);
    }
    #[test]
    fn site_coordinates_column_order_and_shared_normalization() {
        let a = ColumnCoordinate::new(quantity()).with_variable("a");
        let b = ColumnCoordinate::new(quantity()).with_variable("b");
        let cases = [
            Coordinates::uniform(a.clone()),
            Coordinates::uniform(b.clone()),
            Coordinates::per_column(vec![a.clone(), b.clone()]).unwrap(),
            Coordinates::per_column(vec![b.clone(), a.clone()]).unwrap(),
        ];
        assert_eq!(cases.iter().map(encoded).collect::<BTreeSet<_>>().len(), 4);
        assert_eq!(
            encoded(&Coordinates::per_column(vec![a.clone(), a.clone()]).unwrap()),
            encoded(&Coordinates::uniform(a.clone()))
        );
        let raw_repeated = Coordinates { columns: vec![a.clone(), a], shared: false };
        assert_ne!(encoded(&raw_repeated), encoded(&cases[0]));
        assert!(Coordinates::per_column(vec![]).is_err());
    }

    #[test]
    fn quantity_and_column_coordinates_preserve_nested_roles() {
        let mut cases = Vec::new();
        for mask in 0_u8..64 {
            let q = QuantityCoordinates {
                population: digest(if mask & 1 == 0 { 1 } else { 2 }),
                regime: if mask & 2 == 0 {
                    Regime::observed()
                } else {
                    Regime::with_schedule(digest(7))
                },
                horizon: digest(if mask & 4 == 0 { 1 } else { 2 }),
                functional: digest(if mask & 8 == 0 { 1 } else { 2 }),
                units: digest(if mask & 16 == 0 { 1 } else { 2 }),
            };
            let first = ColumnCoordinate::new(q).with_variable("a");
            let second = ColumnCoordinate::new(quantity()).with_variable("b");
            let columns = if mask & 32 == 0 { vec![first, second] } else { vec![second, first] };
            let coordinates = Coordinates::per_column(columns).unwrap();
            cases.push((mask, encoded(&coordinates)));
        }
        for (left_key, left_identity) in &cases {
            for (right_key, right_identity) in &cases {
                assert_eq!(
                    left_identity == right_identity,
                    left_key == right_key,
                    "nested coordinates: {left_key} {right_key}"
                );
            }
        }
    }
}
