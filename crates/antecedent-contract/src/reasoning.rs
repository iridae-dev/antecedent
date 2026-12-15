//! Four typed reasoning slots: Identification, Support, Uncertainty, Assumptions.
//!
//! Structured state is authoritative. Unknown fields are
//! [`SlotAvailability::Unavailable`], never empty objects that imply success.
//! Priors, validation, and successful estimation never upgrade identification.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::obligation::ObligationRecord;
use antecedent_core::identification::IdentificationStatus;

/// Absolute tolerance on the sum of the four identification masses.
///
/// The masses are probabilities aggregated from at most a few thousand graph-mass terms, so the
/// partition sum (compensated) is held to `1e-9`. This is a partition-closure tolerance: it is
/// deliberately looser than [`IDENTIFICATION_MONOTONE_SLACK`] and independent of the assignment
/// row tolerances of the design declarations, which bound a different quantity.
pub const IDENTIFICATION_PARTITION_TOLERANCE: f64 = 1e-9;

/// Absolute slack allowed when comparing the identified mass of a derived claim with that of a
/// parent: a derived claim may exceed a parent by at most rounding noise (`1e-12`).
pub const IDENTIFICATION_MONOTONE_SLACK: f64 = 1e-12;

/// Stable reason an identification slot is unavailable on a noncausal claim.
///
/// An associational claim has nothing to identify. Its identification slot is
/// unavailable for this reason, which the consumer reads as "identification is
/// not claimed" and never as a missing or failed identification.
pub const IDENTIFICATION_NOT_CLAIMED: &str = "not_claimed";

/// Whether a semantic field is present.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SlotAvailability<T> {
    /// Inspectable value.
    Available(T),
    /// Explicitly unavailable; `reason` is a stable id, not prose.
    Unavailable {
        /// Stable reason id (`not_prepared`, `execution_specific`, …).
        reason: Arc<str>,
    },
}

impl<T> SlotAvailability<T> {
    /// Construct an unavailable slot.
    #[must_use]
    pub fn unavailable(reason: impl Into<Arc<str>>) -> Self {
        Self::Unavailable { reason: reason.into() }
    }

    /// Whether a value is present.
    #[must_use]
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available(_))
    }

    /// Borrow the value when present.
    #[must_use]
    pub const fn as_ref(&self) -> Option<&T> {
        match self {
            Self::Available(value) => Some(value),
            Self::Unavailable { .. } => None,
        }
    }

    /// Map a present value, or format `unavailable:<reason>`.
    #[must_use]
    pub fn label(&self, available: impl FnOnce(&T) -> String) -> String {
        match self {
            Self::Available(value) => available(value),
            Self::Unavailable { reason } => format!("unavailable:{reason}"),
        }
    }
}

/// Identification slot: status, masses, and search scope.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct IdentificationSlot {
    /// Overall identification status.
    pub status: IdentificationStatus,
    /// Fraction of structural mass that is identified and evaluable.
    pub identified_mass: f64,
    /// Fraction structurally unidentified.
    pub unidentified_mass: f64,
    /// Fraction identified but not evaluable by the selected estimator.
    pub unevaluable_mass: f64,
    /// Fraction left out of a capped search / Interactive subsample.
    pub incomplete_search_mass: f64,
    /// Whether reported mass covers the full class.
    pub full_mass_scope: bool,
    /// Interpretation of atom weights, when this is a mixture.
    pub weight_basis: Option<Arc<str>>,
    /// Whether identification search was capped before a determination.
    pub search_capped: bool,
}

impl IdentificationSlot {
    /// Fully specified identification slot.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "every argument is a distinct input of this operation"
    )]
    pub const fn new(
        status: IdentificationStatus,
        identified_mass: f64,
        unidentified_mass: f64,
        unevaluable_mass: f64,
        incomplete_search_mass: f64,
        full_mass_scope: bool,
        weight_basis: Option<Arc<str>>,
        search_capped: bool,
    ) -> Self {
        Self {
            status,
            identified_mass,
            unidentified_mass,
            unevaluable_mass,
            incomplete_search_mass,
            full_mass_scope,
            weight_basis,
            search_capped,
        }
    }

    /// Validated construction: masses finite, in `[0, 1]`, summing to 1.
    ///
    /// # Errors
    ///
    /// Returns the reason the mass partition is not a probability partition.
    #[allow(
        clippy::too_many_arguments,
        reason = "all-fields constructor of a public record; the arguments are the record own fields, so a parameter struct would only restate it"
    )]
    pub fn try_new(
        status: IdentificationStatus,
        identified_mass: f64,
        unidentified_mass: f64,
        unevaluable_mass: f64,
        incomplete_search_mass: f64,
        full_mass_scope: bool,
        weight_basis: Option<Arc<str>>,
        search_capped: bool,
    ) -> Result<Self, &'static str> {
        let slot = Self::new(
            status,
            identified_mass,
            unidentified_mass,
            unevaluable_mass,
            incomplete_search_mass,
            full_mass_scope,
            weight_basis,
            search_capped,
        );
        slot.check_masses().map(|()| slot)
    }

    /// Whether the four masses form a probability partition (finite, each in
    /// `[0, 1]`, summing to 1 within [`IDENTIFICATION_PARTITION_TOLERANCE`]).
    #[must_use]
    pub fn masses_are_valid(&self) -> bool {
        self.check_masses().is_ok()
    }

    fn check_masses(&self) -> Result<(), &'static str> {
        let masses = [
            self.identified_mass,
            self.unidentified_mass,
            self.unevaluable_mass,
            self.incomplete_search_mass,
        ];
        if masses.iter().any(|mass| !mass.is_finite()) {
            return Err("identification_mass_not_finite");
        }
        if masses.iter().any(|mass| !(0.0..=1.0).contains(mass)) {
            return Err("identification_mass_out_of_range");
        }
        if (crate::compensated::compensated_sum(masses) - 1.0).abs()
            > IDENTIFICATION_PARTITION_TOLERANCE
        {
            return Err("identification_mass_not_partition");
        }
        Ok(())
    }

    /// Single-atom result whose status alone determines the mass partition.
    ///
    /// Only uniquely identified point statuses report mass 1. `GraphDependent`
    /// and reserved prior-restricted statuses cannot infer a partition from the
    /// status tag; they report unidentified mass 1 so a class/posterior product
    /// cannot look like a DAG point. Set-valued [`IdentificationStatus::PartiallyIdentified`]
    /// keeps identified mass 1 (the set is identified; display still refuses a
    /// point via `rendering_limitation`).
    #[must_use]
    pub fn identified_singleton(status: IdentificationStatus) -> Self {
        let identified = matches!(
            status,
            IdentificationStatus::NonparametricallyIdentified
                | IdentificationStatus::IdentifiedUnderParametricRestrictions
                | IdentificationStatus::PartiallyIdentified
        );
        Self {
            status,
            identified_mass: if identified { 1.0 } else { 0.0 },
            unidentified_mass: if identified { 0.0 } else { 1.0 },
            unevaluable_mass: 0.0,
            incomplete_search_mass: 0.0,
            full_mass_scope: true,
            weight_basis: None,
            search_capped: false,
        }
    }
}

/// Matrix support versus empirical support. They stay distinct.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct SupportSlot {
    /// Support-matrix evidence status (`supported`, `not_applicable`, `not_supported`).
    pub matrix_status: Arc<str>,
    /// Actual matrix coordinate, when classified.
    pub matrix_coordinate: Option<Arc<str>>,
    /// Empirical support status, when evaluated.
    pub empirical: SlotAvailability<Arc<str>>,
}

impl SupportSlot {
    /// Construct a support slot.
    #[must_use]
    pub fn new(
        matrix_status: impl Into<Arc<str>>,
        matrix_coordinate: Option<Arc<str>>,
        empirical: SlotAvailability<Arc<str>>,
    ) -> Self {
        Self { matrix_status: matrix_status.into(), matrix_coordinate, empirical }
    }
}

/// Source of a reported uncertainty number.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum UncertaintySource {
    /// Sampling / replicate uncertainty.
    Sampling,
    /// Parameter uncertainty.
    Parameter,
    /// Structural / orientation uncertainty.
    Structural,
    /// Identification / partial-identification bounds.
    Identification,
    /// Mechanism uncertainty.
    Mechanism,
    /// Regime uncertainty.
    Regime,
    /// Measurement uncertainty.
    Measurement,
}

impl UncertaintySource {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sampling => "sampling",
            Self::Parameter => "parameter",
            Self::Structural => "structural",
            Self::Identification => "identification",
            Self::Mechanism => "mechanism",
            Self::Regime => "regime",
            Self::Measurement => "measurement",
        }
    }
}

/// One reported uncertainty component. Not a generic interval reducer.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct UncertaintyComponent {
    /// Source of this component.
    pub source: UncertaintySource,
    /// Reported target (`se`, `credible_interval`, `identified_set`, …).
    pub target: Arc<str>,
    /// Whether this component is omitted / unresolved.
    pub omitted: bool,
}

impl UncertaintyComponent {
    /// Construct one uncertainty component.
    #[must_use]
    pub fn new(source: UncertaintySource, target: impl Into<Arc<str>>, omitted: bool) -> Self {
        Self { source, target: target.into(), omitted }
    }
}

/// Uncertainty slot: sources and reported targets.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct UncertaintySlot {
    /// Declared components. Empty only when the slot is unavailable.
    pub components: Arc<[UncertaintyComponent]>,
}

impl UncertaintySlot {
    /// Construct from components.
    #[must_use]
    pub fn new(components: impl Into<Arc<[UncertaintyComponent]>>) -> Self {
        Self { components: components.into() }
    }
}

/// Assumption / obligation slot.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct AssumptionSlot {
    /// Scoped obligations, including uncheckable and not-run checks.
    pub obligations: Arc<[ObligationRecord]>,
}

impl AssumptionSlot {
    /// Construct from obligations.
    #[must_use]
    pub fn new(obligations: impl Into<Arc<[ObligationRecord]>>) -> Self {
        Self { obligations: obligations.into() }
    }
}

/// Compact four-slot view. Structured state is authoritative.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ReasoningView {
    /// Identification.
    pub identification: SlotAvailability<IdentificationSlot>,
    /// Support (matrix and empirical).
    pub support: SlotAvailability<SupportSlot>,
    /// Uncertainty.
    pub uncertainty: SlotAvailability<UncertaintySlot>,
    /// Assumptions and obligations.
    pub assumptions: SlotAvailability<AssumptionSlot>,
}

impl ReasoningView {
    /// Fully specified four-slot view.
    #[must_use]
    pub const fn new(
        identification: SlotAvailability<IdentificationSlot>,
        support: SlotAvailability<SupportSlot>,
        uncertainty: SlotAvailability<UncertaintySlot>,
        assumptions: SlotAvailability<AssumptionSlot>,
    ) -> Self {
        Self { identification, support, uncertainty, assumptions }
    }

    /// Inspection before identification: ID and uncertainty unavailable.
    #[must_use]
    pub fn structural(support: SupportSlot, assumptions: AssumptionSlot) -> Self {
        Self {
            identification: SlotAvailability::unavailable("not_prepared"),
            support: SlotAvailability::Available(support),
            uncertainty: SlotAvailability::unavailable("execution_specific"),
            assumptions: SlotAvailability::Available(assumptions),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::identification::IdentificationStatus;

    #[test]
    fn unavailable_is_not_an_empty_success() {
        let view = ReasoningView::structural(
            SupportSlot {
                matrix_status: Arc::from("supported"),
                matrix_coordinate: None,
                empirical: SlotAvailability::unavailable("not_evaluated"),
            },
            AssumptionSlot { obligations: Arc::from([]) },
        );
        assert!(!view.identification.is_available());
        assert!(view.support.is_available());
        assert!(!view.uncertainty.is_available());
        match &view.identification {
            SlotAvailability::Unavailable { reason } => assert_eq!(&**reason, "not_prepared"),
            SlotAvailability::Available(_) => panic!("identification must stay unavailable"),
        }
    }

    #[test]
    fn singleton_not_identified_does_not_report_unit_identified_mass() {
        let slot = IdentificationSlot::identified_singleton(IdentificationStatus::NotIdentified);
        assert!((slot.identified_mass - 0.0).abs() < f64::EPSILON);
        assert!((slot.unidentified_mass - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn singleton_graph_dependent_does_not_claim_full_identified_mass() {
        let slot = IdentificationSlot::identified_singleton(IdentificationStatus::GraphDependent);
        assert!((slot.identified_mass - 0.0).abs() < f64::EPSILON);
        assert!((slot.unidentified_mass - 1.0).abs() < f64::EPSILON);
        assert_eq!(slot.status, IdentificationStatus::GraphDependent);
    }

    fn try_partition(masses: [f64; 4]) -> Result<IdentificationSlot, &'static str> {
        IdentificationSlot::try_new(
            IdentificationStatus::NonparametricallyIdentified,
            masses[0],
            masses[1],
            masses[2],
            masses[3],
            true,
            None,
            false,
        )
    }

    #[test]
    fn a_probability_partition_uses_the_named_tolerance_and_is_scale_invariant_only_after_normalization()
     {
        let tol = IDENTIFICATION_PARTITION_TOLERANCE;
        assert!(try_partition([0.25, 0.25, 0.25, 0.25]).is_ok());
        assert!(try_partition([0.5, 0.5 + tol / 2.0, 0.0, 0.0]).is_ok());
        assert_eq!(
            try_partition([0.5, 0.5 + tol * 10.0, 0.0, 0.0]).err(),
            Some("identification_mass_not_partition")
        );
        assert_eq!(
            try_partition([0.0, 0.0, 0.0, 0.0]).err(),
            Some("identification_mass_not_partition")
        );
        assert_eq!(
            try_partition([-0.1, 1.1, 0.0, 0.0]).err(),
            Some("identification_mass_out_of_range")
        );
        let scaled = [0.5, 0.5, 0.5, 0.5];
        assert_eq!(try_partition(scaled).err(), Some("identification_mass_not_partition"));
        let sum = scaled.iter().sum::<f64>();
        assert!(try_partition(scaled.map(|mass| mass / sum)).is_ok());
        // A weight basis and a capped search do not change the mass decision.
        assert!(
            IdentificationSlot::try_new(
                IdentificationStatus::PartiallyIdentified,
                1.0,
                0.0,
                0.0,
                0.0,
                false,
                Some(Arc::from("posterior")),
                true,
            )
            .is_ok()
        );
    }

    #[test]
    fn identified_singleton_mass_follows_the_status_and_refuses_a_scaled_partition() {
        for status in IdentificationStatus::ALL {
            let slot = IdentificationSlot::identified_singleton(status);
            let point_or_set = matches!(
                status,
                IdentificationStatus::NonparametricallyIdentified
                    | IdentificationStatus::IdentifiedUnderParametricRestrictions
                    | IdentificationStatus::PartiallyIdentified
            );
            let identified: f64 = if point_or_set { 1.0 } else { 0.0 };
            let unidentified: f64 = if point_or_set { 0.0 } else { 1.0 };
            assert_eq!(slot.identified_mass.to_bits(), identified.to_bits(), "{status:?}");
            assert_eq!(slot.unidentified_mass.to_bits(), unidentified.to_bits(), "{status:?}");
            assert_eq!(slot.unevaluable_mass.to_bits(), 0.0_f64.to_bits());
            assert_eq!(slot.incomplete_search_mass.to_bits(), 0.0_f64.to_bits());
            assert!(slot.full_mass_scope);
            assert!(slot.masses_are_valid(), "{status:?}");
            assert!(
                IdentificationSlot::try_new(
                    status,
                    slot.identified_mass * 2.0,
                    slot.unidentified_mass * 2.0,
                    0.0,
                    0.0,
                    true,
                    None,
                    false,
                )
                .is_err(),
                "{status:?} scaled off the unit partition"
            );
        }
        assert_eq!(
            IdentificationSlot::identified_singleton(
                IdentificationStatus::IdentifiedUnderPriorRestrictions
            )
            .identified_mass
            .to_bits(),
            0.0_f64.to_bits()
        );
    }
}
