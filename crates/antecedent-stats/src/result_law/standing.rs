//! Evidence belongs to units. Appending a step never computes a chain label.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::TableOperation;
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

/// Applicability of the unit's own record for this execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnitMeasurement {
    /// No current record at this shape.
    Missing,
    /// The design check needs execution data.
    Pending(SemanticDigest),
    /// The observed inputs were within design.
    Inside(SemanticDigest),
    /// Keep the record and the observable that exceeded its design.
    Outside(SemanticDigest, SemanticDigest),
}

/// A single occurrence. The unit identifies the method at its input shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrailEntry {
    /// Compiler-derived unit identity.
    pub unit: SemanticDigest,
    /// Operation selected by the planner.
    pub operation: TableOperation,
    /// Selected group within the specification.
    pub group: usize,
    /// Local evidence only.
    pub measurement: UnitMeasurement,
    /// Effect on incoming applicability.
    pub effect: StandingEffect,
}

/// Ordered evidence, including repeated uses of the same unit.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UnitTrail(Vec<TrailEntry>);

impl UnitTrail {
    /// Append without modifying prior evidence. An unknown group leaves the trail unchanged.
    pub fn record(
        &mut self,
        unit: SemanticDigest,
        operation: TableOperation,
        group: usize,
        inputs: usize,
        measurement: UnitMeasurement,
    ) -> Option<&TrailEntry> {
        let declared = operation.specification().groups.get(group)?.effect.standing;
        let effect = match declared {
            StandingEffect::Preserves if inputs != 1 => StandingEffect::Breaks,
            other => other,
        };
        self.0.push(TrailEntry { unit, operation, group, measurement, effect });
        self.0.last()
    }

    /// All occurrences in execution order.
    #[must_use]
    pub fn entries(&self) -> &[TrailEntry] {
        &self.0
    }
}
