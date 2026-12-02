//! The constructions the builder carries a supported cell's decision onto.
//!
//! A construction is a different computation on the same support-matrix coordinate: another data
//! modality, a declared premise or a resampling the coordinate's own route does not run. Each one
//! declares the coordinates it applies to, the estimator it requires, the typed lowering that
//! owns it and the independent checks that execute it. The builder matches those coordinates at
//! run time (`analysis/builder/finish.rs`), an estimator reached only through a construction
//! names it (`strategy_table::construction_selection`), the generated construction units
//! enumerate it, and the construction checks loop over its coordinates.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    SupportCell, SupportGraphClass, SupportInference, SupportQuery, SupportStructure,
    SupportValidation,
};
use crate::analysis::lowering::RouteCell;
use crate::strategy_table::EstimatorId;

/// The values one axis of a [`CellScope`] admits.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AxisScope<T: 'static> {
    /// Every value of the axis.
    Any,
    /// Only these values.
    Only(&'static [T]),
}

impl<T: Copy + PartialEq + 'static> AxisScope<T> {
    /// Whether `value` is admitted.
    #[must_use]
    pub fn admits(self, value: T) -> bool {
        match self {
            Self::Any => true,
            Self::Only(values) => values.contains(&value),
        }
    }

    /// The admitted values in their wire spelling, `*` for every value, `|`-separated otherwise.
    #[must_use]
    pub fn render(self, name: impl Fn(T) -> &'static str) -> String {
        match self {
            Self::Any => "*".to_owned(),
            Self::Only(values) => {
                values.iter().map(|value| name(*value)).collect::<Vec<_>>().join("|")
            }
        }
    }
}

/// A set of support-matrix coordinates: the product of the values each axis admits.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CellScope {
    query: AxisScope<SupportQuery>,
    graph_class: AxisScope<SupportGraphClass>,
    structure: AxisScope<SupportStructure>,
    inference: AxisScope<SupportInference>,
    validation: AxisScope<SupportValidation>,
}

impl CellScope {
    /// Whether `cell` lies in this scope.
    #[must_use]
    pub fn contains(&self, cell: &SupportCell) -> bool {
        self.query.admits(cell.query)
            && self.graph_class.admits(cell.graph_class)
            && self.structure.admits(cell.structure)
            && self.inference.admits(cell.inference)
            && self.validation.admits(cell.validation)
    }

    /// The scope's five axes in cell order, each in its wire spelling.
    #[must_use]
    pub fn axes(&self) -> [String; 5] {
        [
            self.query.render(SupportQuery::as_str),
            self.graph_class.render(SupportGraphClass::as_str),
            self.structure.render(SupportStructure::as_str),
            self.inference.render(SupportInference::as_str),
            self.validation.render(SupportValidation::as_str),
        ]
    }
}

/// One independent check of a construction: the test that executes it and the part of the
/// construction's scope where that test publishes its reference result.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConstructionCheck {
    /// `path::name` of the test.
    pub test: &'static str,
    /// The coordinates the test checks; the construction's whole scope unless narrower.
    pub scope: CellScope,
}

/// A construction the builder carries a supported cell's decision onto.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[non_exhaustive]
pub enum Construction {
    /// The joint cell's AIPW under sampling weights or a declared cluster or serial dependence.
    WeightedOrDependentCellAipwInterval,
    /// The mechanism-refit bootstrap interval of the counterfactual and attribution cells.
    MechanismRefitBootstrapInterval,
    /// The untempered posterior of a declared white-innovation premise.
    UntemperedWhiteInnovationPosterior,
    /// The block-weight posterior of the retained joint horizons.
    JointHorizonBlockWeightPosterior,
    /// A temporal effect pooled over environments.
    MultiEnvironmentTemporalEffect,
    /// A temporal effect stacked over panel units on a temporal DAG.
    PanelTemporalEffectDag,
    /// A temporal effect stacked over panel units on a temporal class.
    PanelTemporalEffectClass,
    /// A temporal response stacked over panel units on a temporal DAG.
    PanelTemporalResponseDag,
    /// A temporal response stacked over panel units on a temporal class.
    PanelTemporalResponseClass,
}

use AxisScope::{Any, Only};

const EFFECTS: AxisScope<SupportQuery> =
    Only(&[SupportQuery::PulseEffect, SupportQuery::SustainedEffect]);
const RESPONSES: AxisScope<SupportQuery> =
    Only(&[SupportQuery::ResponseCurve, SupportQuery::InterventionResponse]);
const TEMPORAL_DAG: AxisScope<SupportGraphClass> = Only(&[SupportGraphClass::TemporalDag]);
const TEMPORAL_CLASS: AxisScope<SupportGraphClass> =
    Only(&[SupportGraphClass::TemporalCpdag, SupportGraphClass::TemporalPag]);
const FIXED: AxisScope<SupportStructure> =
    Only(&[SupportStructure::Accepted, SupportStructure::Explicit]);
const FREQUENTIST: AxisScope<SupportInference> = Only(&[SupportInference::Frequentist]);
const BAYESIAN: AxisScope<SupportInference> = Only(&[SupportInference::Bayesian]);
const BOTH: AxisScope<SupportInference> =
    Only(&[SupportInference::Bayesian, SupportInference::Frequentist]);
const NO_VALIDATION: AxisScope<SupportValidation> = Only(&[SupportValidation::None]);
const SUITES: AxisScope<SupportValidation> =
    Only(&[SupportValidation::Cheap, SupportValidation::Full]);
const ALL_SUITES: AxisScope<SupportValidation> =
    Only(&[SupportValidation::None, SupportValidation::Cheap, SupportValidation::Full]);

const fn scope(
    query: AxisScope<SupportQuery>,
    graph_class: AxisScope<SupportGraphClass>,
    structure: AxisScope<SupportStructure>,
    inference: AxisScope<SupportInference>,
    validation: AxisScope<SupportValidation>,
) -> CellScope {
    CellScope { query, graph_class, structure, inference, validation }
}

const fn check(test: &'static str, scope: CellScope) -> ConstructionCheck {
    ConstructionCheck { test, scope }
}

impl Construction {
    /// Every construction.
    pub const ALL: [Self; 9] = [
        Self::WeightedOrDependentCellAipwInterval,
        Self::MechanismRefitBootstrapInterval,
        Self::UntemperedWhiteInnovationPosterior,
        Self::JointHorizonBlockWeightPosterior,
        Self::MultiEnvironmentTemporalEffect,
        Self::PanelTemporalEffectDag,
        Self::PanelTemporalEffectClass,
        Self::PanelTemporalResponseDag,
        Self::PanelTemporalResponseClass,
    ];

    /// The key a construction unit `<cell>#<key>` names.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::WeightedOrDependentCellAipwInterval => "weighted_or_dependent_cell_aipw_interval",
            Self::MechanismRefitBootstrapInterval => "mechanism_refit_bootstrap_interval",
            Self::UntemperedWhiteInnovationPosterior => "untempered_white_innovation_posterior",
            Self::JointHorizonBlockWeightPosterior => "joint_horizon_block_weight_posterior",
            Self::MultiEnvironmentTemporalEffect => "multi_environment_temporal_effect",
            Self::PanelTemporalEffectDag => "panel_temporal_effect_dag",
            Self::PanelTemporalEffectClass => "panel_temporal_effect_class",
            Self::PanelTemporalResponseDag => "panel_temporal_response_dag",
            Self::PanelTemporalResponseClass => "panel_temporal_response_class",
        }
    }

    /// The construction a key names.
    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|construction| construction.key() == key)
    }

    /// The coordinates the construction applies to.
    #[must_use]
    pub const fn scope(self) -> CellScope {
        match self {
            Self::WeightedOrDependentCellAipwInterval => {
                scope(Only(&[SupportQuery::InterventionResponse]), Any, Any, FREQUENTIST, Any)
            }
            Self::MechanismRefitBootstrapInterval => scope(
                Only(&[
                    SupportQuery::Counterfactual,
                    SupportQuery::AnomalyAttribution,
                    SupportQuery::ChangeAttribution,
                ]),
                Only(&[SupportGraphClass::Dag]),
                Any,
                FREQUENTIST,
                Any,
            ),
            Self::UntemperedWhiteInnovationPosterior => scope(
                Only(&[
                    SupportQuery::PulseEffect,
                    SupportQuery::SustainedEffect,
                    SupportQuery::ResponseCurve,
                ]),
                TEMPORAL_DAG,
                FIXED,
                BAYESIAN,
                Any,
            ),
            Self::JointHorizonBlockWeightPosterior => {
                scope(RESPONSES, TEMPORAL_DAG, Any, BAYESIAN, Any)
            }
            Self::MultiEnvironmentTemporalEffect | Self::PanelTemporalEffectDag => {
                scope(EFFECTS, TEMPORAL_DAG, FIXED, Any, Any)
            }
            Self::PanelTemporalEffectClass => scope(EFFECTS, TEMPORAL_CLASS, FIXED, Any, Any),
            Self::PanelTemporalResponseDag => scope(RESPONSES, TEMPORAL_DAG, FIXED, Any, Any),
            Self::PanelTemporalResponseClass => scope(RESPONSES, TEMPORAL_CLASS, FIXED, Any, Any),
        }
    }

    /// The estimator the construction requires, or `None` when it runs under any.
    #[must_use]
    pub const fn estimator(self) -> Option<EstimatorId> {
        match self {
            Self::WeightedOrDependentCellAipwInterval => Some(EstimatorId::CellAipw),
            _ => None,
        }
    }

    /// The typed lowering whose own data modality the construction is, if any.
    #[must_use]
    pub(crate) const fn route(self) -> Option<RouteCell> {
        match self {
            Self::MultiEnvironmentTemporalEffect => Some(RouteCell::MultiEnvTemporalEffect),
            Self::PanelTemporalEffectDag => Some(RouteCell::PanelTemporalEffectDag),
            Self::PanelTemporalEffectClass => Some(RouteCell::PanelTemporalEffectClass),
            Self::PanelTemporalResponseDag => Some(RouteCell::PanelTemporalResponseDag),
            Self::PanelTemporalResponseClass => Some(RouteCell::PanelTemporalResponseClass),
            _ => None,
        }
    }

    /// The name of the typed lowering the construction is the data modality of, if any.
    #[must_use]
    pub fn route_name(self) -> Option<&'static str> {
        self.route().map(RouteCell::as_str)
    }

    /// The construction that is the data modality of `route`.
    #[must_use]
    pub(crate) fn of_route(route: RouteCell) -> Option<Self> {
        Self::ALL.into_iter().find(|construction| construction.route() == Some(route))
    }

    /// The independent checks that execute the construction, in citation order: where the
    /// scopes of two overlap, the first one cites the coordinate.
    #[must_use]
    pub const fn checks(self) -> &'static [ConstructionCheck] {
        match self {
            Self::WeightedOrDependentCellAipwInterval => {
                const CHECKS: &[ConstructionCheck] = &[check(
                    "crates/antecedent/tests/cells_04_joint_intervention.rs::the_joint_cell_equals_the_exact_weighted_cross_fit_aipw_and_its_sandwich_variances",
                    Construction::WeightedOrDependentCellAipwInterval.scope(),
                )];
                CHECKS
            }
            Self::MechanismRefitBootstrapInterval => {
                const CHECKS: &[ConstructionCheck] = &[check(
                    "crates/antecedent/tests/mechanism_refit_bootstrap_construction.rs::the_refit_bootstrap_interval_equals_the_hand_refit_of_the_same_seeded_resamples",
                    Construction::MechanismRefitBootstrapInterval.scope(),
                )];
                CHECKS
            }
            Self::UntemperedWhiteInnovationPosterior => {
                const CHECKS: &[ConstructionCheck] = &[check(
                    "crates/antecedent/tests/white_innovation_posterior_construction.rs::the_untempered_posterior_is_the_exact_normal_inverse_gamma_posterior_of_the_lag_window",
                    Construction::UntemperedWhiteInnovationPosterior.scope(),
                )];
                CHECKS
            }
            Self::JointHorizonBlockWeightPosterior => {
                const CHECKS: &[ConstructionCheck] = &[check(
                    "crates/antecedent/tests/joint_horizon_block_weight_construction.rs::the_block_weight_draws_are_the_exp1_block_weighted_refits_up_to_one_dispersion_factor_per_cell",
                    Construction::JointHorizonBlockWeightPosterior.scope(),
                )];
                CHECKS
            }
            Self::MultiEnvironmentTemporalEffect => {
                const CHECKS: &[ConstructionCheck] = &[
                    check(
                        "crates/antecedent/tests/data_modalities.rs::multi_env_pulse_pools_every_environment",
                        scope(
                            Only(&[SupportQuery::PulseEffect]),
                            TEMPORAL_DAG,
                            Only(&[SupportStructure::Explicit]),
                            FREQUENTIST,
                            NO_VALIDATION,
                        ),
                    ),
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::multi_environment_dag_effect_validation_known_truth",
                        scope(EFFECTS, TEMPORAL_DAG, FIXED, BOTH, ALL_SUITES),
                    ),
                ];
                CHECKS
            }
            Self::PanelTemporalEffectDag => {
                const CHECKS: &[ConstructionCheck] = &[
                    check(
                        "crates/antecedent/tests/data_modalities.rs::panel_stacked_estimate_with_cluster_se",
                        scope(
                            Only(&[SupportQuery::PulseEffect]),
                            TEMPORAL_DAG,
                            Only(&[SupportStructure::Explicit]),
                            FREQUENTIST,
                            NO_VALIDATION,
                        ),
                    ),
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::panel_dag_effect_validation_known_truth",
                        scope(EFFECTS, TEMPORAL_DAG, FIXED, BOTH, ALL_SUITES),
                    ),
                ];
                CHECKS
            }
            Self::PanelTemporalEffectClass => {
                const CHECKS: &[ConstructionCheck] = &[
                    check(
                        "crates/antecedent/tests/data_modalities.rs::panel_class_pulse_uses_completion_masses",
                        scope(
                            Only(&[SupportQuery::PulseEffect]),
                            Only(&[SupportGraphClass::TemporalCpdag]),
                            Only(&[SupportStructure::Explicit]),
                            FREQUENTIST,
                            NO_VALIDATION,
                        ),
                    ),
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::other_panel_class_effects_match_known_truth",
                        scope(EFFECTS, TEMPORAL_CLASS, FIXED, BOTH, ALL_SUITES),
                    ),
                ];
                CHECKS
            }
            Self::PanelTemporalResponseDag => {
                const CHECKS: &[ConstructionCheck] = &[
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::response_curve_validation_panel_known_truth",
                        scope(
                            Only(&[SupportQuery::ResponseCurve]),
                            TEMPORAL_DAG,
                            FIXED,
                            BOTH,
                            SUITES,
                        ),
                    ),
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::other_panel_dag_responses_match_known_truth",
                        scope(
                            Only(&[SupportQuery::ResponseCurve]),
                            TEMPORAL_DAG,
                            FIXED,
                            BOTH,
                            NO_VALIDATION,
                        ),
                    ),
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::other_panel_dag_responses_match_known_truth",
                        scope(
                            Only(&[SupportQuery::InterventionResponse]),
                            TEMPORAL_DAG,
                            FIXED,
                            BOTH,
                            ALL_SUITES,
                        ),
                    ),
                ];
                CHECKS
            }
            Self::PanelTemporalResponseClass => {
                const CHECKS: &[ConstructionCheck] = &[
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::response_curve_validation_panel_class_known_truth",
                        scope(
                            Only(&[SupportQuery::ResponseCurve]),
                            TEMPORAL_CLASS,
                            FIXED,
                            BOTH,
                            SUITES,
                        ),
                    ),
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::other_panel_class_responses_match_known_truth",
                        scope(
                            Only(&[SupportQuery::ResponseCurve]),
                            TEMPORAL_CLASS,
                            FIXED,
                            BOTH,
                            NO_VALIDATION,
                        ),
                    ),
                    check(
                        "crates/antecedent/tests/response_curve_validation_routes_known_truth.rs::other_panel_class_responses_match_known_truth",
                        scope(
                            Only(&[SupportQuery::InterventionResponse]),
                            TEMPORAL_CLASS,
                            FIXED,
                            BOTH,
                            ALL_SUITES,
                        ),
                    ),
                ];
                CHECKS
            }
        }
    }

    /// Whether the construction applies to `cell` run with `estimator` (any estimator when the
    /// construction requires none).
    #[must_use]
    pub fn applies(self, cell: &SupportCell, estimator: Option<EstimatorId>) -> bool {
        self.scope().contains(cell)
            && self.estimator().is_none_or(|required| estimator == Some(required))
    }
}
