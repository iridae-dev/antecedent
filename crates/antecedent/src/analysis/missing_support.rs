//! The declared missing-data support of every route cell.
//!
//! A route cell is a query kind, a data modality and an inference mode. The table is derived:
//! the cell's route family states which row-selection policies it executes, the policy it
//! applies when none is declared and the policy a refusal names first, and each estimator
//! states whether its fits pool under multiple imputation. The builder refuses every
//! declaration the table does not list for the study's cell; nothing is accepted and then
//! ignored.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::OnceLock;

use antecedent_core::CausalQueryKind;
use antecedent_data::{ImputationSpec, MissingPolicy};

use super::missing_data::MissingRoute;
use crate::strategy_table::{EstimatorId, ImputedData, InferenceTarget, MissingCompatibility};

/// Every query kind, in declaration order. `query_kind_index` is an exhaustive match, so a
/// new [`CausalQueryKind`] fails to compile until it is listed here.
pub const ALL_QUERY_KINDS: [CausalQueryKind; 31] = [
    CausalQueryKind::AverageEffect,
    CausalQueryKind::TemporalEffect,
    CausalQueryKind::Counterfactual,
    CausalQueryKind::NestedCounterfactual,
    CausalQueryKind::AnomalyAttribution,
    CausalQueryKind::ChangeAttribution,
    CausalQueryKind::MechanismChange,
    CausalQueryKind::UnitChange,
    CausalQueryKind::Mediation,
    CausalQueryKind::ConditionalEffect,
    CausalQueryKind::Distribution,
    CausalQueryKind::PathSpecific,
    CausalQueryKind::Response,
    CausalQueryKind::Transport,
    CausalQueryKind::Interference,
    CausalQueryKind::RandomizedEffect,
    CausalQueryKind::PolicyValue,
    CausalQueryKind::ContinuousDoseResponse,
    CausalQueryKind::PanelDid,
    CausalQueryKind::SyntheticControl,
    CausalQueryKind::LocalPolynomialRatio,
    CausalQueryKind::Survival,
    CausalQueryKind::LongitudinalRegime,
    CausalQueryKind::SequentialContrast,
    CausalQueryKind::HistoryMatch,
    CausalQueryKind::Discover,
    CausalQueryKind::Attribute,
    CausalQueryKind::Simulate,
    CausalQueryKind::TemporalDesign,
    CausalQueryKind::IvBounds,
    CausalQueryKind::Association,
];

/// Position of `kind` in [`ALL_QUERY_KINDS`].
#[cfg(test)]
#[must_use]
pub(crate) const fn query_kind_index(kind: CausalQueryKind) -> usize {
    match kind {
        CausalQueryKind::AverageEffect => 0,
        CausalQueryKind::TemporalEffect => 1,
        CausalQueryKind::Counterfactual => 2,
        CausalQueryKind::NestedCounterfactual => 3,
        CausalQueryKind::AnomalyAttribution => 4,
        CausalQueryKind::ChangeAttribution => 5,
        CausalQueryKind::MechanismChange => 6,
        CausalQueryKind::UnitChange => 7,
        CausalQueryKind::Mediation => 8,
        CausalQueryKind::ConditionalEffect => 9,
        CausalQueryKind::Distribution => 10,
        CausalQueryKind::PathSpecific => 11,
        CausalQueryKind::Response => 12,
        CausalQueryKind::Transport => 13,
        CausalQueryKind::Interference => 14,
        CausalQueryKind::RandomizedEffect => 15,
        CausalQueryKind::PolicyValue => 16,
        CausalQueryKind::ContinuousDoseResponse => 17,
        CausalQueryKind::PanelDid => 18,
        CausalQueryKind::SyntheticControl => 19,
        CausalQueryKind::LocalPolynomialRatio => 20,
        CausalQueryKind::Survival => 21,
        CausalQueryKind::LongitudinalRegime => 22,
        CausalQueryKind::SequentialContrast => 23,
        CausalQueryKind::HistoryMatch => 24,
        CausalQueryKind::Discover => 25,
        CausalQueryKind::Attribute => 26,
        CausalQueryKind::Simulate => 27,
        CausalQueryKind::TemporalDesign => 28,
        CausalQueryKind::IvBounds => 29,
        CausalQueryKind::Association => 30,
    }
}

/// The data modality of a route cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum MissingModality {
    /// One row per observation.
    Tabular,
    /// One regular time series.
    Series,
    /// Event data aligned on a duration grid.
    Event,
    /// Several environments' series.
    MultiEnv,
    /// Per-unit series of a panel.
    Panel,
}

impl MissingModality {
    /// Every modality.
    pub const ALL: [Self; 5] =
        [Self::Tabular, Self::Series, Self::Event, Self::MultiEnv, Self::Panel];

    /// Registry name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Tabular => "tabular",
            Self::Series => "series",
            Self::Event => "event",
            Self::MultiEnv => "multi_env",
            Self::Panel => "panel",
        }
    }
}

/// The inference mode of a route cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum MissingInference {
    /// Frequentist point estimate and variance.
    Frequentist,
    /// Bayesian posterior.
    Bayesian,
}

impl MissingInference {
    /// Both modes.
    pub const ALL: [Self; 2] = [Self::Frequentist, Self::Bayesian];

    /// Registry name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Frequentist => "frequentist",
            Self::Bayesian => "bayesian",
        }
    }
}

/// One route cell: query kind, data modality, inference mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MissingRouteCell {
    /// Query kind.
    pub query: CausalQueryKind,
    /// Data modality.
    pub modality: MissingModality,
    /// Inference mode.
    pub inference: MissingInference,
}

impl MissingRouteCell {
    /// `query:modality:inference`.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{:?}:{}:{}", self.query, self.modality.name(), self.inference.name())
    }

    /// Every route cell, in query, modality, inference order.
    #[must_use]
    pub fn all() -> Vec<Self> {
        let mut cells = Vec::with_capacity(ALL_QUERY_KINDS.len() * 10);
        for query in ALL_QUERY_KINDS {
            for modality in MissingModality::ALL {
                for inference in MissingInference::ALL {
                    cells.push(Self { query, modality, inference });
                }
            }
        }
        cells
    }
}

/// One table row: the policies a route cell executes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingRouteSupport {
    /// Query kind.
    pub query: CausalQueryKind,
    /// Data modality.
    pub modality: MissingModality,
    /// Inference modes the row covers.
    pub inference: Vec<MissingInference>,
    /// Executing route family: `static`, `randomized`, `panel`, `temporal`, `temporal_design` or `attribution`.
    pub family: String,
    /// Policy applied when none is declared.
    pub default: MissingPolicy,
    /// Policies the cell executes, in documentation order. Multiple imputation is listed
    /// with its default specification; membership is by policy name.
    pub supported: Vec<MissingPolicy>,
    /// The supported policy a refusal names first.
    pub next_attempt: MissingPolicy,
    /// Estimators multiple imputation pools on this cell.
    pub imputation_estimators: Vec<String>,
}

impl MissingRouteSupport {
    /// Whether the cell executes `policy` (by name: any imputation specification).
    #[must_use]
    pub fn supports(&self, policy: MissingPolicy) -> bool {
        self.supported.iter().any(|supported| supported.name() == policy.name())
    }

    /// Whether multiple imputation pools `estimator` on this cell.
    #[must_use]
    pub fn imputes_with(&self, estimator: &str) -> bool {
        self.imputation_estimators.iter().any(|name| name == estimator)
    }

    fn covers(&self, cell: MissingRouteCell) -> bool {
        self.query == cell.query
            && self.modality == cell.modality
            && self.inference.contains(&cell.inference)
    }
}

/// The derived support table, one row per route cell that executes a missing-data policy, in
/// [`MissingRouteCell::all`] order.
///
/// A cell's route family ([`MissingRoute`]) states its row-selection policies, its default and
/// the policy a refusal names first; multiple imputation is supported where an estimator of
/// the cell declares that its fits pool ([`MissingCompatibility::Pooled`]), and those
/// estimators are the ones it pools.
#[must_use]
pub fn missing_support_table() -> &'static [MissingRouteSupport] {
    static TABLE: OnceLock<Vec<MissingRouteSupport>> = OnceLock::new();
    TABLE.get_or_init(|| MissingRouteCell::all().into_iter().filter_map(derive_row).collect())
}

/// The row of `cell`, or `None` when the cell executes no missing-data policy.
#[must_use]
pub fn route_missing_support(cell: MissingRouteCell) -> Option<&'static MissingRouteSupport> {
    missing_support_table().iter().find(|row| row.covers(cell))
}

/// The row of one route cell, derived from its route family and its estimators.
fn derive_row(cell: MissingRouteCell) -> Option<MissingRouteSupport> {
    let route = MissingRoute::of_cell(cell.query, cell.modality)?;
    let imputation_estimators: Vec<String> = EstimatorId::ALL
        .iter()
        .filter(|id| pools_on(**id, cell))
        .map(|id| id.as_str().to_owned())
        .collect();
    let imputation = (!imputation_estimators.is_empty())
        .then_some(MissingPolicy::MultipleImputation(ImputationSpec::new()));
    let mut supported = route.supported().to_vec();
    supported.extend(imputation);
    Some(MissingRouteSupport {
        query: cell.query,
        modality: cell.modality,
        inference: vec![cell.inference],
        family: route.name().to_owned(),
        default: route.default_policy(),
        supported,
        next_attempt: route.next_attempt(imputation),
        imputation_estimators,
    })
}

/// Whether multiple imputation pools `id`'s fits on `cell`: the estimator declares pooling on
/// the cell's completed data under the cell's inference mode, for a query kind it targets or
/// on which a route reports its fit.
fn pools_on(id: EstimatorId, cell: MissingRouteCell) -> bool {
    let MissingCompatibility::Pooled(pooling) = id.missing_compatibility() else {
        return false;
    };
    let data = match cell.modality {
        MissingModality::Tabular => ImputedData::Rows,
        MissingModality::Series => ImputedData::Series,
        MissingModality::Event | MissingModality::MultiEnv | MissingModality::Panel => {
            return false;
        }
    };
    let inference = match (pooling.inference, cell.inference) {
        (InferenceTarget::Both, _)
        | (InferenceTarget::Frequentist, MissingInference::Frequentist)
        | (InferenceTarget::Bayesian, MissingInference::Bayesian) => true,
        (InferenceTarget::Frequentist, MissingInference::Bayesian)
        | (InferenceTarget::Bayesian, MissingInference::Frequentist) => false,
    };
    pooling.data == data
        && inference
        && (id.target().query_kinds.contains(&cell.query)
            || pooling.reported_on.contains(&cell.query))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_derived_row_is_coherent_and_every_kind_is_indexed() {
        assert!(!missing_support_table().is_empty());
        for (index, kind) in ALL_QUERY_KINDS.into_iter().enumerate() {
            assert_eq!(query_kind_index(kind), index);
        }
        for row in missing_support_table() {
            let label = format!("{:?}:{}", row.query, row.modality.name());
            assert!(row.supports(row.default), "{label}: the default is executed");
            assert!(row.supports(row.next_attempt), "{label}: the next attempt is executed");
            let imputes = row.supported.iter().any(|p| p.imputation().is_some());
            assert_eq!(imputes, !row.imputation_estimators.is_empty(), "{label}");
            for name in &row.imputation_estimators {
                assert!(name.parse::<EstimatorId>().is_ok(), "{label}: {name} is an estimator");
            }
        }
    }
}
