//! Query submodule.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::canonical_encode::{CanonicalEncode, count, encode_usizes, encode_variables, flag};
use crate::identity::CanonicalWriter;
use crate::ids::VariableId;

use super::error::QueryError;

/// Reference location/scale for the anomaly IT score's marginal tail.
///
/// The IT anomaly score is `−log 2Φ(−|y − center|/scale)` evaluated against a
/// reference `(center, scale)`. [`AnomalyReference::Empirical`] (the default)
/// estimates the reference from the target's observed marginal (robust median /
/// `1.4826·MAD`), so the score — and any mean of it — depends on the realized
/// sample's median/MAD nuisance. [`AnomalyReference::Fixed`] injects a known
/// `(center, scale)` instead, so the population mean anomaly score is a fixed
/// functional of the target's law, `μ_A = E_Y[−log 2Φ(−|Y − center|/scale)]`,
/// rather than of the sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnomalyReference {
    /// Robust median / `1.4826·MAD` of the observed target column (default), scored on a
    /// Gaussian tail.
    #[default]
    Empirical,
    /// A fixed reference location and scale, stored as bit patterns so the query
    /// stays `Eq`/`Hash`. `scale` must be finite and strictly positive.
    Fixed {
        /// Reference location `center`.
        center: OrderedFloatBits,
        /// Reference scale `scale`.
        scale: OrderedFloatBits,
    },
}

impl CanonicalEncode for AnomalyReference {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Empirical => {
                writer.word(1);
            }
            Self::Fixed { center, scale } => {
                writer.word(2).real(center.to_f64()).real(scale.to_f64());
            }
        }
    }
}

impl AnomalyReference {
    /// A fixed reference at `(center, scale)`.
    #[must_use]
    pub fn fixed(center: f64, scale: f64) -> Self {
        Self::Fixed {
            center: OrderedFloatBits::from_f64(center),
            scale: OrderedFloatBits::from_f64(scale),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
/// Anomaly attribution query for observed units.
pub struct AnomalyAttributionQuery {
    /// Variables whose anomaly scores are requested.
    pub targets: Arc<[VariableId]>,
    /// Optional row indices into the factual table (`None` = all complete rows).
    pub unit_rows: Option<Arc<[usize]>>,
    /// Maximum number of units to score (hard size limit).
    pub max_units: usize,
    /// Reference location/scale for the IT anomaly score (default `Empirical`).
    pub reference: AnomalyReference,
}

/// Every field is written. `targets` index the per-target scores and keep their
/// order; `unit_rows` index the scored units and keep their order.
impl CanonicalEncode for AnomalyAttributionQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        encode_variables(writer, &self.targets);
        encode_unit_rows(writer, self.unit_rows.as_deref());
        writer.word(count(self.max_units));
        self.reference.encode(writer);
    }
}

/// Optional explicit row indices: a presence word, then the rows in the order given.
fn encode_unit_rows(writer: &mut CanonicalWriter, rows: Option<&[usize]>) {
    match rows {
        Some(rows) => {
            writer.word(1);
            encode_usizes(writer, rows);
        }
        None => {
            writer.word(0);
        }
    }
}

impl AnomalyAttributionQuery {
    /// Score all complete rows for `targets`, capped at `max_units`.
    #[must_use]
    pub fn new(targets: impl Into<Arc<[VariableId]>>, max_units: usize) -> Self {
        Self {
            targets: targets.into(),
            unit_rows: None,
            max_units,
            reference: AnomalyReference::Empirical,
        }
    }

    /// Restrict to explicit row indices.
    #[must_use]
    pub fn with_unit_rows(mut self, rows: impl Into<Arc<[usize]>>) -> Self {
        self.unit_rows = Some(rows.into());
        self
    }

    /// Inject a reference location/scale for the IT anomaly score.
    #[must_use]
    pub fn with_reference(mut self, reference: AnomalyReference) -> Self {
        self.reference = reference;
        self
    }

    /// Validate targets and limits.
    ///
    /// # Errors
    ///
    /// Empty targets or zero `max_units`.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.targets.is_empty() {
            return Err(QueryError::EmptyAnomalyTargets);
        }
        if self.max_units == 0 {
            return Err(QueryError::NonPositiveAnomalyLimit);
        }
        if let AnomalyReference::Fixed { center, scale } = self.reference {
            let (center, scale) = (center.to_f64(), scale.to_f64());
            if !center.is_finite() || !scale.is_finite() || scale <= 0.0 {
                return Err(QueryError::InvalidAnomalyReference);
            }
        }
        Ok(())
    }
}

/// Population / period selector for change attribution.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PopulationSelector {
    /// All rows of the bound table.
    All,
    /// Explicit row indices into a tabular view.
    Rows(Arc<[usize]>),
    /// Multi-environment index (resolved against [`EnvironmentId`](crate::ids::EnvironmentId) maps at call sites).
    Environment {
        /// Dense environment index into a multi-env container.
        env_index: usize,
    },
    /// Inclusive-exclusive time/row range `[start, end)`.
    TimeRange {
        /// Start index (inclusive).
        start: usize,
        /// End index (exclusive).
        end: usize,
    },
}

impl CanonicalEncode for PopulationSelector {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::All => {
                writer.word(1);
            }
            Self::Rows(rows) => {
                writer.word(2);
                encode_usizes(writer, rows);
            }
            Self::Environment { env_index } => {
                writer.word(3).word(count(*env_index));
            }
            Self::TimeRange { start, end } => {
                writer.word(4).word(count(*start)).word(count(*end));
            }
        }
    }
}

impl PopulationSelector {
    /// Validate selector geometry.
    ///
    /// # Errors
    ///
    /// Empty row sets or inverted time ranges.
    pub fn validate(&self) -> Result<(), QueryError> {
        match self {
            Self::All | Self::Environment { .. } => Ok(()),
            Self::Rows(rows) => {
                if rows.is_empty() {
                    Err(QueryError::EmptyPopulationRows)
                } else {
                    Ok(())
                }
            }
            Self::TimeRange { start, end } => {
                if *end <= *start {
                    Err(QueryError::InvalidPopulationTimeRange { start: *start, end: *end })
                } else {
                    Ok(())
                }
            }
        }
    }
}

/// Which structural pieces participate in change decomposition.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum AttributionComponents {
    /// Input / exogenous / parent value changes only.
    Inputs,
    /// Mechanism (conditional) changes only.
    Mechanisms,
    /// Graph-structure changes only.
    Structure,
    /// Inputs and mechanisms jointly.
    InputsAndMechanisms,
    /// Full component set.
    All,
}

impl CanonicalEncode for AttributionComponents {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let tag = match self {
            Self::Inputs => 1,
            Self::Mechanisms => 2,
            Self::Structure => 3,
            Self::InputsAndMechanisms => 4,
            Self::All => 5,
        };
        writer.word(tag);
    }
}

/// Shapley estimation mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ShapleyMode {
    /// Exact enumeration of all coalitions (`2^n`).
    Exact,
    /// Monte Carlo coalition sampling.
    MonteCarlo {
        /// Number of coalition / permutation samples.
        n_samples: usize,
    },
    /// Random permutation sampling (classic Shapley estimator).
    Permutation {
        /// Number of random permutations.
        n_permutations: usize,
    },
}

impl CanonicalEncode for ShapleyMode {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Exact => {
                writer.word(1);
            }
            Self::MonteCarlo { n_samples } => {
                writer.word(2).word(count(*n_samples));
            }
            Self::Permutation { n_permutations } => {
                writer.word(3).word(count(*n_permutations));
            }
        }
    }
}

/// Configuration for Shapley allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ShapleyConfig {
    /// Estimation mode.
    pub mode: ShapleyMode,
    /// Hard limit on exact combinatorial size (default 12).
    pub max_exact_components: usize,
    /// When true, Exact may exceed `max_exact_components` (explicit override).
    pub allow_exact_override: bool,
    /// RNG seed for approximate modes.
    pub seed: u64,
    /// Ceiling on planned coalition evaluations times per-coalition sample draws for the
    /// sampled change-attribution payoffs; `None` keeps the default ceiling.
    pub sample_budget: Option<u64>,
}

impl CanonicalEncode for ShapleyConfig {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.mode.encode(writer);
        writer
            .word(count(self.max_exact_components))
            .word(flag(self.allow_exact_override))
            .word(self.seed);
        // Appended only when set, so every configuration that keeps the default ceiling
        // encodes exactly as it always has.
        if let Some(budget) = self.sample_budget {
            writer.word(budget);
        }
    }
}

impl ShapleyConfig {
    /// Default exact config with size limit 12.
    #[must_use]
    pub const fn exact() -> Self {
        Self {
            mode: ShapleyMode::Exact,
            max_exact_components: 12,
            allow_exact_override: false,
            seed: 0,
            sample_budget: None,
        }
    }

    /// Monte Carlo Shapley with `n_samples` coalition evaluations.
    #[must_use]
    pub const fn monte_carlo(n_samples: usize) -> Self {
        Self {
            mode: ShapleyMode::MonteCarlo { n_samples },
            max_exact_components: 12,
            allow_exact_override: false,
            seed: 0,
            sample_budget: None,
        }
    }

    /// Permutation sampling with `n_permutations` random orders.
    #[must_use]
    pub const fn permutation(n_permutations: usize) -> Self {
        Self {
            mode: ShapleyMode::Permutation { n_permutations },
            max_exact_components: 12,
            allow_exact_override: false,
            seed: 0,
            sample_budget: None,
        }
    }

    /// Override the exact size limit.
    #[must_use]
    pub const fn with_max_exact_components(mut self, max: usize) -> Self {
        self.max_exact_components = max;
        self
    }

    /// Allow Exact above the configured limit (explicit opt-in).
    #[must_use]
    pub const fn with_exact_override(mut self, allow: bool) -> Self {
        self.allow_exact_override = allow;
        self
    }

    /// Override the ceiling on planned coalition evaluations times per-coalition sample draws.
    #[must_use]
    pub const fn with_sample_budget(mut self, budget: u64) -> Self {
        self.sample_budget = Some(budget);
        self
    }

    /// Set RNG seed for approximate modes.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate configuration.
    ///
    /// # Errors
    ///
    /// Zero sample budgets or zero exact limit.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.max_exact_components == 0 {
            return Err(QueryError::NonPositiveShapleyLimit);
        }
        match self.mode {
            ShapleyMode::Exact => Ok(()),
            ShapleyMode::MonteCarlo { n_samples } => {
                if n_samples == 0 {
                    Err(QueryError::NonPositiveShapleySamples)
                } else {
                    Ok(())
                }
            }
            ShapleyMode::Permutation { n_permutations } => {
                if n_permutations == 0 {
                    Err(QueryError::NonPositiveShapleySamples)
                } else {
                    Ok(())
                }
            }
        }
    }
}

/// How to allocate total change across components.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AllocationMethod {
    /// Fixed sequential order (path-dependent; interactions explicit).
    Sequential {
        /// Component evaluation order.
        order: Arc<[crate::ids::ComponentId]>,
    },
    /// Shapley symmetrization (exact or approximate).
    Shapley {
        /// Approximation / size-limit config.
        approximation: ShapleyConfig,
    },
    /// Path-based dynamic-programming decomposition.
    PathBased,
}

/// A sequential `order` is the evaluation order and is kept as given.
impl CanonicalEncode for AllocationMethod {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Sequential { order } => {
                writer.word(1).word(count(order.len()));
                for component in order.iter() {
                    writer.word(u64::from(component.raw()));
                }
            }
            Self::Shapley { approximation } => {
                writer.word(2);
                approximation.encode(writer);
            }
            Self::PathBased => {
                writer.word(3);
            }
        }
    }
}

impl AllocationMethod {
    /// Validate allocation settings.
    ///
    /// # Errors
    ///
    /// Empty sequential order or invalid Shapley config.
    pub fn validate(&self) -> Result<(), QueryError> {
        match self {
            Self::Sequential { order } if order.is_empty() => Err(QueryError::EmptyAllocationOrder),
            Self::Sequential { order } => {
                for (i, component) in order.iter().enumerate() {
                    if order[..i].contains(component) {
                        return Err(QueryError::DuplicateAllocationComponent);
                    }
                }
                Ok(())
            }
            Self::PathBased => Ok(()),
            Self::Shapley { approximation } => approximation.validate(),
        }
    }
}

/// Distribution / population change attribution query.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ChangeAttributionQuery {
    /// Outcome whose marginal (or summary) change is attributed.
    pub outcome: VariableId,
    /// Baseline population / period.
    pub baseline: PopulationSelector,
    /// Comparison population / period.
    pub comparison: PopulationSelector,
    /// Which structural pieces participate.
    pub components: AttributionComponents,
    /// Allocation rule.
    pub allocation: AllocationMethod,
    /// Maximum number of attribution components (hard size guard for Exact).
    pub max_components: usize,
}

/// Every field is written; baseline and comparison keep their roles.
impl CanonicalEncode for ChangeAttributionQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.outcome.encode(writer);
        self.baseline.encode(writer);
        self.comparison.encode(writer);
        self.components.encode(writer);
        self.allocation.encode(writer);
        writer.word(count(self.max_components));
    }
}

impl ChangeAttributionQuery {
    /// Construct with Shapley Monte Carlo allocation (common pinned baseline-GCM path).
    #[must_use]
    pub fn new(
        outcome: VariableId,
        baseline: PopulationSelector,
        comparison: PopulationSelector,
    ) -> Self {
        Self {
            outcome,
            baseline,
            comparison,
            components: AttributionComponents::Mechanisms,
            allocation: AllocationMethod::Shapley {
                approximation: ShapleyConfig::monte_carlo(2_000),
            },
            max_components: 64,
        }
    }

    /// Set component family.
    #[must_use]
    pub const fn with_components(mut self, components: AttributionComponents) -> Self {
        self.components = components;
        self
    }

    /// Set allocation method.
    #[must_use]
    pub fn with_allocation(mut self, allocation: AllocationMethod) -> Self {
        self.allocation = allocation;
        self
    }

    /// Cap the number of components considered.
    #[must_use]
    pub const fn with_max_components(mut self, max_components: usize) -> Self {
        self.max_components = max_components;
        self
    }

    /// Validate query.
    ///
    /// # Errors
    ///
    /// Invalid populations, allocation, or zero `max_components`.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.max_components == 0 {
            return Err(QueryError::NonPositiveComponentLimit);
        }
        self.baseline.validate()?;
        self.comparison.validate()?;
        self.allocation.validate()?;
        Ok(())
    }
}

/// Mechanism-change *detection* query — not attribution.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MechanismChangeQuery {
    /// Nodes whose mechanisms are tested for change.
    pub targets: Arc<[VariableId]>,
    /// Baseline population.
    pub baseline: PopulationSelector,
    /// Comparison population.
    pub comparison: PopulationSelector,
    /// Significance level for change tests.
    pub significance_level: OrderedFloatBits,
    /// Maximum targets to test.
    pub max_targets: usize,
    /// Declared prior probability that a tested mechanism changed, for the posterior
    /// probability of a change under Bayesian inference. `None` declares none, and a Bayesian
    /// study then refuses: a prior over the change indicator is never assumed.
    pub change_prior: Option<OrderedFloatBits>,
}

/// Bit-pattern wrapper so [`MechanismChangeQuery`] stays `Eq`/`Hash` with an f64 level.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct OrderedFloatBits(u64);

impl OrderedFloatBits {
    /// From f64, canonicalizing NaN payloads while retaining NaN for validation.
    #[must_use]
    pub fn from_f64(v: f64) -> Self {
        Self(if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() })
    }

    /// To f64.
    #[must_use]
    pub const fn to_f64(self) -> f64 {
        f64::from_bits(self.0)
    }
}

/// Every field is written. `targets` index the per-target tests and keep their
/// order.
impl CanonicalEncode for MechanismChangeQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        encode_variables(writer, &self.targets);
        self.baseline.encode(writer);
        self.comparison.encode(writer);
        writer.real(self.significance_level.to_f64()).word(count(self.max_targets));
        // Appended only when declared, so a query without a prior keeps the identity it had.
        if let Some(prior) = self.change_prior {
            writer.word(1).real(prior.to_f64());
        }
    }
}

impl MechanismChangeQuery {
    /// Test all `targets` at the given significance level.
    #[must_use]
    pub fn new(
        targets: impl Into<Arc<[VariableId]>>,
        baseline: PopulationSelector,
        comparison: PopulationSelector,
        significance_level: f64,
        max_targets: usize,
    ) -> Self {
        Self {
            targets: targets.into(),
            baseline,
            comparison,
            significance_level: OrderedFloatBits::from_f64(significance_level),
            max_targets,
            change_prior: None,
        }
    }

    /// Declare the prior probability that a tested mechanism changed (the prior over the change
    /// indicator), which the posterior probability of a change under Bayesian inference needs.
    #[must_use]
    pub fn with_change_prior(mut self, prior: f64) -> Self {
        self.change_prior = Some(OrderedFloatBits::from_f64(prior));
        self
    }

    /// Validate.
    ///
    /// # Errors
    ///
    /// Empty targets, invalid α, a change prior outside (0, 1), or bad populations.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.targets.is_empty() {
            return Err(QueryError::EmptyMechanismChangeTargets);
        }
        if self.max_targets == 0 {
            return Err(QueryError::NonPositiveComponentLimit);
        }
        let alpha = self.significance_level.to_f64();
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(QueryError::InvalidSignificanceLevel);
        }
        if self.change_prior.is_some_and(|p| !(p.to_f64() > 0.0 && p.to_f64() < 1.0)) {
            return Err(QueryError::InvalidSignificanceLevel);
        }
        self.baseline.validate()?;
        self.comparison.validate()?;
        Ok(())
    }
}

/// Per-unit change attribution query.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UnitChangeQuery {
    /// Outcome variable.
    pub outcome: VariableId,
    /// Optional factual row indices (`None` = all units up to `max_units`).
    pub unit_rows: Option<Arc<[usize]>>,
    /// Components to attribute (inputs / mechanisms / both).
    pub components: AttributionComponents,
    /// Allocation method.
    pub allocation: AllocationMethod,
    /// Hard unit count limit.
    pub max_units: usize,
}

/// Every field is written. `unit_rows` index the attributed units and keep
/// their order.
impl CanonicalEncode for UnitChangeQuery {
    fn encode(&self, writer: &mut CanonicalWriter) {
        self.outcome.encode(writer);
        encode_unit_rows(writer, self.unit_rows.as_deref());
        self.components.encode(writer);
        self.allocation.encode(writer);
        writer.word(count(self.max_units));
    }
}

impl UnitChangeQuery {
    /// Attribute change for `outcome` across units.
    #[must_use]
    pub fn new(outcome: VariableId, max_units: usize) -> Self {
        Self {
            outcome,
            unit_rows: None,
            components: AttributionComponents::Inputs,
            allocation: AllocationMethod::Shapley {
                approximation: ShapleyConfig::monte_carlo(500),
            },
            max_units,
        }
    }

    /// Restrict to explicit rows.
    #[must_use]
    pub fn with_unit_rows(mut self, rows: impl Into<Arc<[usize]>>) -> Self {
        self.unit_rows = Some(rows.into());
        self
    }

    /// Set components.
    #[must_use]
    pub const fn with_components(mut self, components: AttributionComponents) -> Self {
        self.components = components;
        self
    }

    /// Set allocation.
    #[must_use]
    pub fn with_allocation(mut self, allocation: AllocationMethod) -> Self {
        self.allocation = allocation;
        self
    }

    /// Validate.
    ///
    /// # Errors
    ///
    /// Zero `max_units` or invalid allocation.
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.max_units == 0 {
            return Err(QueryError::NonPositiveAnomalyLimit);
        }
        self.allocation.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ComponentId;

    #[test]
    fn anomaly_identity_preserves_target_and_unit_row_coordinates() {
        let a = VariableId::from_raw(1);
        let b = VariableId::from_raw(2);
        let targets = [vec![], vec![a], vec![a, b], vec![b, a], vec![a, a]];
        let rows = [
            None,
            Some(vec![]),
            Some(vec![0]),
            Some(vec![0, 1]),
            Some(vec![1, 0]),
            Some(vec![0, 0]),
        ];
        let mut cases = Vec::new();
        for target in &targets {
            for selection in &rows {
                for limit in [0, 1, 2] {
                    let mut query = AnomalyAttributionQuery::new(target.clone(), limit);
                    if let Some(indices) = selection {
                        query = query.with_unit_rows(indices.clone());
                    }
                    let expected = if target.is_empty() {
                        Err(QueryError::EmptyAnomalyTargets)
                    } else if limit == 0 {
                        Err(QueryError::NonPositiveAnomalyLimit)
                    } else {
                        Ok((target.clone(), selection.clone(), limit))
                    };
                    cases.push((query, expected));
                }
            }
        }
        crate::identity_collection_laws::compare_admission_cases(&cases, |query| {
            query.validate()?;
            let mut writer = CanonicalWriter::new("anomaly.coordinates.test");
            query.encode(&mut writer);
            Ok(writer.finish())
        });
    }

    #[test]
    fn nan_bit_encoding_is_canonical_and_distinct_from_zero() {
        let nan = OrderedFloatBits::from_f64(f64::NAN);
        assert!(nan.to_f64().is_nan());
        assert_eq!(nan, OrderedFloatBits::from_f64(f64::from_bits(0x7ff0_0000_0000_0001)));
        assert_ne!(nan, OrderedFloatBits::from_f64(0.0));
    }

    #[test]
    fn nonfinite_anomaly_reference_is_invalid() {
        let query = AnomalyAttributionQuery::new([crate::VariableId::from_raw(0)], 10)
            .with_reference(AnomalyReference::fixed(f64::NAN, 1.0));
        assert!(query.validate().is_err());
    }

    #[test]
    fn nonfinite_cutoff_population_is_invalid() {
        assert!(
            crate::TargetPopulation::local_at_cutoff(crate::VariableId::from_raw(0), f64::NAN)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn sequential_allocation_rejects_duplicate_components() {
        let component = ComponentId::from_raw(7);
        let allocation = AllocationMethod::Sequential { order: Arc::from([component, component]) };
        assert_eq!(allocation.validate(), Err(QueryError::DuplicateAllocationComponent));
    }
}
