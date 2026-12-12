//! The standing trail of a composed statement.
//!
//! Standing attaches to a statement (an interval, a probability, a quantile), never to the law
//! it describes. Each operation that contributed to a statement records what it does to the
//! standing of a statement and the standing its own output carries. A composed statement is
//! measured only if it has a measurement of its own or derives from a measured statement
//! through operations that all preserve measurement: every part being measured does not make
//! the whole measured, because coverage does not compose.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::SemanticDigest;

/// What an operation does to the standing of the statement it is applied to.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum StandingEffect {
    /// The standing carries through (a monotone map of a measured interval).
    Preserves,
    /// The statement needs a measurement at its new coordinate.
    Breaks,
    /// No measurement of the result is possible.
    Unmeasurable,
}

/// The standing the output of an operation carries on its own.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum OwnStanding {
    /// A coverage measurement at the output's own coordinate, named by its record identity.
    Measured(SemanticDigest),
    /// No measurement exists.
    NotMeasured,
    /// The statement holds under the model and is labelled so.
    ModelConditional,
    /// The statement is computed exactly.
    Exact,
}

/// One contributing operation on the path to a statement.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TrailEntry {
    operation: SemanticDigest,
    effect: StandingEffect,
    standing: OwnStanding,
}

impl TrailEntry {
    /// An entry for the operation named by `operation`, which takes `inputs` statements.
    ///
    /// An operation of more than one input never preserves: its output is a function of several
    /// statements and the measurement of each says nothing of the whole, so a declared
    /// [`StandingEffect::Preserves`] is recorded as [`StandingEffect::Breaks`].
    #[must_use]
    pub const fn new(
        operation: SemanticDigest,
        effect: StandingEffect,
        standing: OwnStanding,
        inputs: usize,
    ) -> Self {
        let effect = match effect {
            StandingEffect::Preserves if inputs > 1 => StandingEffect::Breaks,
            other => other,
        };
        Self { operation, effect, standing }
    }

    /// The identity of the operation.
    #[must_use]
    pub const fn operation(&self) -> &SemanticDigest {
        &self.operation
    }

    /// What the operation does to standing (after the rule for several inputs).
    #[must_use]
    pub const fn effect(&self) -> StandingEffect {
        self.effect
    }

    /// The standing the operation's own output carries.
    #[must_use]
    pub const fn standing(&self) -> &OwnStanding {
        &self.standing
    }
}

/// The operations on the path to a statement, from the first to the last.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StandingTrail {
    entries: Vec<TrailEntry>,
}

/// How a measured composed statement came to be measured.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum StandingOrigin {
    /// The composed statement has a record of its own.
    OwnRecord,
    /// It derives from a measured statement through these operations, each of which preserves.
    Preserved {
        /// The operations after the measured statement, in order.
        through: Vec<SemanticDigest>,
    },
}

/// An operation responsible for a statement being unmeasured, with what it does to standing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Responsible {
    /// The identity of the operation.
    pub operation: SemanticDigest,
    /// Its effect on standing.
    pub effect: StandingEffect,
}

/// Why a composed statement is not measured.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NotMeasured {
    /// No measured statement lies on the path and the statement has no record of its own.
    NoMeasuredSource,
    /// These operations, after the last measured statement on the path (or anywhere on it when
    /// there is none), break or forbid measurement.
    Operations(Vec<Responsible>),
}

/// The standing of a composed statement.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ComposedStanding {
    /// Measured by the record named, how it came to be.
    Measured {
        /// The identity of the coverage record.
        record: SemanticDigest,
        /// Whether the record is the statement's own or carried through preserving operations.
        origin: StandingOrigin,
    },
    /// Computed exactly, carried through preserving operations from an exact statement.
    Exact,
    /// Holds under the model, carried through preserving operations from such a statement.
    ModelConditional,
    /// Not measured; the label published with the statement.
    NotMeasured(NotMeasured),
}

impl StandingTrail {
    /// An empty trail.
    #[must_use]
    pub const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// The trail with one more operation after the last.
    #[must_use]
    pub fn then(mut self, entry: TrailEntry) -> Self {
        self.entries.push(entry);
        self
    }

    /// The operations, from the first to the last.
    #[must_use]
    pub fn entries(&self) -> &[TrailEntry] {
        &self.entries
    }

    /// The standing of the statement at the end of the trail.
    ///
    /// `own_record` is the identity of a coverage record at the statement's own coordinate, when
    /// one exists. The statement is measured only if it has such a record or derives from a
    /// measured statement through operations that all preserve; it is never measured because its
    /// parts were. When it is not measured the operations responsible are named.
    #[must_use]
    pub fn composed(&self, own_record: Option<SemanticDigest>) -> ComposedStanding {
        if let Some(record) = own_record {
            return ComposedStanding::Measured { record, origin: StandingOrigin::OwnRecord };
        }
        // The nearest operation whose output carries a standing of its own anchors the
        // statement; every operation after it must preserve for the standing to carry.
        let anchor = self
            .entries
            .iter()
            .rposition(|entry| !matches!(entry.standing, OwnStanding::NotMeasured));
        let blockers = self.responsible_from(anchor.map_or(0, |index| index + 1));
        if !blockers.is_empty() {
            return ComposedStanding::NotMeasured(NotMeasured::Operations(blockers));
        }
        let Some(index) = anchor else {
            return ComposedStanding::NotMeasured(NotMeasured::NoMeasuredSource);
        };
        match self.entries[index].standing {
            OwnStanding::Measured(record) => {
                let origin = if index + 1 == self.entries.len() {
                    StandingOrigin::OwnRecord
                } else {
                    StandingOrigin::Preserved {
                        through: self.entries[index + 1..]
                            .iter()
                            .map(|later| later.operation)
                            .collect(),
                    }
                };
                ComposedStanding::Measured { record, origin }
            }
            OwnStanding::Exact => ComposedStanding::Exact,
            OwnStanding::ModelConditional => ComposedStanding::ModelConditional,
            OwnStanding::NotMeasured => {
                ComposedStanding::NotMeasured(NotMeasured::NoMeasuredSource)
            }
        }
    }

    /// The operations that do not preserve, from `start` on.
    fn responsible_from(&self, start: usize) -> Vec<Responsible> {
        self.entries[start..]
            .iter()
            .filter(|entry| entry.effect != StandingEffect::Preserves)
            .map(|entry| Responsible { operation: entry.operation, effect: entry.effect })
            .collect()
    }
}
