//! The declared missing-data support of every route cell.
//!
//! A route cell is a query kind, a data modality and an inference mode. The registry is the
//! single statement of which `missing=` policies a cell executes, the policy it applies when
//! none is declared, the policy a refusal names first, and, for multiple imputation, the
//! estimators whose fits it pools. The builder refuses every declaration the registry does
//! not list for the study's cell; nothing is accepted and then ignored.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::OnceLock;

use antecedent_core::CausalQueryKind;
use antecedent_data::MissingPolicy;

/// Every query kind, in declaration order. `query_kind_index` is an exhaustive match, so a
/// new [`CausalQueryKind`] fails to compile until it is listed here and given its rows (or
/// left without one, which refuses every declaration).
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

/// One registry row: the policies a route cell executes.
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

/// One declared row, in the names the table is written in.
struct RouteSpec {
    query: CausalQueryKind,
    modality: MissingModality,
    inference: &'static [MissingInference],
    family: &'static str,
    default: &'static str,
    supported: &'static [&'static str],
    next_attempt: &'static str,
    imputation_estimators: &'static [&'static str],
}

/// The declared support, one row per route (query kind, modality, inference modes). A route
/// cell with no row executes no policy and refuses every declaration. Event, multi-environment
/// and panel inputs have no row: their routes read rows in their own way.
const ROUTES: &[RouteSpec] = &[
    RouteSpec {
        query: CausalQueryKind::AverageEffect,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &[
            "linear.adjustment.ate",
            "glm.adjustment",
            "aipw",
            "propensity.weighting",
            "propensity.matching",
            "propensity.stratification",
            "distance.matching",
            "rd.sharp",
        ],
    },
    RouteSpec {
        query: CausalQueryKind::AverageEffect,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Bayesian],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &["bayesian.gcomp", "rd.bayesian_local_linear"],
    },
    RouteSpec {
        query: CausalQueryKind::ConditionalEffect,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &["conditional.linear.adjustment", "aipw"],
    },
    RouteSpec {
        query: CausalQueryKind::ConditionalEffect,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Bayesian],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &["conditional.bayesian"],
    },
    RouteSpec {
        query: CausalQueryKind::Response,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &[
            "response.intervention_gcomp",
            "response.kennedy_dr",
            "response.gam_derivative",
            "response.riesz_ade",
        ],
    },
    RouteSpec {
        query: CausalQueryKind::Response,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Bayesian],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &["response.bayesian"],
    },
    RouteSpec {
        query: CausalQueryKind::Distribution,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist, MissingInference::Bayesian],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &["functional.distribution"],
    },
    RouteSpec {
        query: CausalQueryKind::Mediation,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist, MissingInference::Bayesian],
        family: "static",
        default: "complete_case",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "multiple_imputation",
        imputation_estimators: &["mediation.linear"],
    },
    RouteSpec {
        query: CausalQueryKind::RandomizedEffect,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist],
        family: "randomized",
        default: "error",
        supported: &["error", "complete_case", "inverse_probability", "multiple_imputation"],
        next_attempt: "inverse_probability",
        imputation_estimators: &[
            "randomized.ht_itt",
            "randomized.neyman_itt",
            "randomized.ancova_itt",
            "randomized.fixed_cuped_ht_itt",
            "randomized.estimated_cuped_ht_itt",
            "randomized.switchback_ht_itt",
            "randomized.wald_cace_late",
        ],
    },
    RouteSpec {
        query: CausalQueryKind::RandomizedEffect,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Bayesian],
        family: "randomized",
        default: "error",
        supported: &["error", "complete_case", "inverse_probability", "multiple_imputation"],
        next_attempt: "inverse_probability",
        imputation_estimators: &[
            "bayesian.randomized_finite_population",
            "bayesian.randomized_superpopulation",
            "bayesian.switchback_effect",
            "bayesian.complier_effect",
        ],
    },
    RouteSpec {
        query: CausalQueryKind::AnomalyAttribution,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist, MissingInference::Bayesian],
        family: "attribution",
        default: "error",
        supported: &["error", "complete_case"],
        next_attempt: "complete_case",
        imputation_estimators: &[],
    },
    RouteSpec {
        query: CausalQueryKind::TemporalDesign,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist, MissingInference::Bayesian],
        family: "temporal_design",
        default: "error",
        supported: &["error", "complete_case", "available_case", "balanced_panel"],
        next_attempt: "available_case",
        imputation_estimators: &[],
    },
    RouteSpec {
        query: CausalQueryKind::PanelDid,
        modality: MissingModality::Tabular,
        inference: &[MissingInference::Frequentist, MissingInference::Bayesian],
        family: "panel",
        default: "error",
        supported: &["error", "balanced_panel", "available_case"],
        next_attempt: "balanced_panel",
        imputation_estimators: &[],
    },
    RouteSpec {
        query: CausalQueryKind::TemporalEffect,
        modality: MissingModality::Series,
        inference: &[MissingInference::Frequentist],
        family: "temporal",
        default: "error",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "complete_case",
        imputation_estimators: &["temporal.linear.adjustment"],
    },
    RouteSpec {
        query: CausalQueryKind::TemporalEffect,
        modality: MissingModality::Series,
        inference: &[MissingInference::Bayesian],
        family: "temporal",
        default: "error",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "complete_case",
        imputation_estimators: &["bayesian.temporal.gcomp"],
    },
    RouteSpec {
        query: CausalQueryKind::Mediation,
        modality: MissingModality::Series,
        inference: &[MissingInference::Frequentist],
        family: "temporal",
        default: "error",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "complete_case",
        imputation_estimators: &["temporal.mediation"],
    },
    RouteSpec {
        query: CausalQueryKind::Mediation,
        modality: MissingModality::Series,
        inference: &[MissingInference::Bayesian],
        family: "temporal",
        default: "error",
        supported: &["error", "complete_case", "multiple_imputation"],
        next_attempt: "complete_case",
        imputation_estimators: &["temporal.mediation.bayesian"],
    },
];

/// The table.
///
/// # Panics
///
/// When a row names an unknown policy or breaks the row invariants; the unit test builds it.
#[must_use]
pub fn missing_support_table() -> &'static [MissingRouteSupport] {
    static TABLE: OnceLock<Vec<MissingRouteSupport>> = OnceLock::new();
    TABLE.get_or_init(|| {
        build_table(ROUTES).unwrap_or_else(|error| panic!("missing support: {error}"))
    })
}

/// The row of `cell`, or `None` when the cell executes no missing-data policy.
#[must_use]
pub fn route_missing_support(cell: MissingRouteCell) -> Option<&'static MissingRouteSupport> {
    missing_support_table().iter().find(|row| row.covers(cell))
}

fn build_table(specs: &[RouteSpec]) -> Result<Vec<MissingRouteSupport>, String> {
    let mut table = Vec::with_capacity(specs.len());
    for (index, spec) in specs.iter().enumerate() {
        table.push(build_row(index, spec)?);
    }
    for (i, a) in table.iter().enumerate() {
        for b in &table[i + 1..] {
            if a.query == b.query
                && a.modality == b.modality
                && a.inference.iter().any(|mode| b.inference.contains(mode))
            {
                return Err(format!("two rows cover {:?}:{}", a.query, a.modality.name()));
            }
        }
    }
    Ok(table)
}

fn build_row(index: usize, spec: &RouteSpec) -> Result<MissingRouteSupport, String> {
    let at = |message: String| format!("route {}: {message}", index + 1);
    if spec.inference.is_empty() {
        return Err(at("`inference` is empty".to_owned()));
    }
    if !["static", "randomized", "panel", "temporal", "temporal_design", "attribution"]
        .contains(&spec.family)
    {
        return Err(at(format!("unknown family `{}`", spec.family)));
    }
    let policy = |name: &str| {
        MissingPolicy::from_name(name).ok_or_else(|| at(format!("unknown policy `{name}`")))
    };
    let supported =
        spec.supported.iter().map(|name| policy(name)).collect::<Result<Vec<_>, _>>()?;
    let row = MissingRouteSupport {
        query: spec.query,
        modality: spec.modality,
        inference: spec.inference.to_vec(),
        family: spec.family.to_owned(),
        default: policy(spec.default)?,
        supported,
        next_attempt: policy(spec.next_attempt)?,
        imputation_estimators: spec.imputation_estimators.iter().map(|e| (*e).to_owned()).collect(),
    };
    if !row.supports(row.default) || !row.supports(row.next_attempt) {
        return Err(at("default and next_attempt must be supported policies".to_owned()));
    }
    let imputes = row.supported.iter().any(|p| p.imputation().is_some());
    if imputes == row.imputation_estimators.is_empty() {
        return Err(at(
            "imputation_estimators must be listed exactly when multiple_imputation is supported"
                .to_owned(),
        ));
    }
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_parses_indexes_every_kind_and_refuses_malformed_registries() {
        assert!(!missing_support_table().is_empty());
        for (index, kind) in ALL_QUERY_KINDS.into_iter().enumerate() {
            assert_eq!(query_kind_index(kind), index);
        }
        let spec = |supported, next_attempt, estimators| RouteSpec {
            query: CausalQueryKind::AverageEffect,
            modality: MissingModality::Tabular,
            inference: &[MissingInference::Frequentist],
            family: "static",
            default: "complete_case",
            supported,
            next_attempt,
            imputation_estimators: estimators,
        };
        let ok = || spec(&["error", "complete_case"], "complete_case", &[]);
        assert_eq!(build_table(&[ok()]).unwrap().len(), 1);
        assert!(build_table(&[ok(), ok()]).is_err(), "duplicate cell");
        assert!(build_table(&[spec(&["bogus", "complete_case"], "complete_case", &[])]).is_err());
        assert!(build_table(&[spec(&["error", "complete_case"], "balanced_panel", &[])]).is_err());
        assert!(
            build_table(&[spec(&["error", "complete_case"], "complete_case", &["aipw"])]).is_err()
        );
    }
}
