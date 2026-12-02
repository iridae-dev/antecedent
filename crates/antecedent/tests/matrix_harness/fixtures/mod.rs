//! The known-truth fixtures of the matrix harness, keyed by query and graph class (and by
//! inference mode where the truth differs between the two, as for a posterior target).
//!
//! A fixture owns one data-generating design with a truth derived by hand (a closed form, an
//! exact rational reference or a committed conformance pin), the graphs the design is read
//! under, and the assertions that compare a published result with that truth. It builds a study
//! for any case of the coordinates its key selects: the structure source, the inference mode and
//! the estimator come from the case, so no coordinate is listed here. A fixture that cannot serve
//! an estimator returns [`super::Case::no_design`], which the harness reports.
//!
//! The designs are the ones the per-family known-truth tests already earn on; each module names
//! the test it was factored from.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::support::{
    SupportCell, SupportGraphClass as G, SupportInference, SupportQuery as Q,
};

use super::{Case, Run};

pub mod attribution;
pub mod attribution_pin;
pub mod average_effect_admg;
pub mod average_effect_static;
pub mod average_effect_temporal;
pub mod conditional_effect_admg;
pub mod conditional_effect_class;
pub mod conditional_effect_dag;
pub mod cross_world_counterfactual;
pub mod cross_world_functional;
pub mod cross_world_temporal;
pub mod derivative_class;
pub mod derivative_common;
pub mod derivative_dag;
pub mod derivative_temporal;
pub mod derivative_temporal_admg;
pub mod interference;
pub mod response_admg;
pub mod response_codetermined;
pub mod response_static;
pub mod response_temporal;
pub mod temporal_conditional;
pub mod temporal_effect;
pub mod temporal_mediation;
pub mod temporal_window;
pub mod transport;

/// One fixture: the coordinates it serves and how it builds a case.
pub struct Fixture {
    /// The queries whose truth the design fixes.
    pub queries: &'static [Q],
    /// The graph classes the design is read under.
    pub graph_classes: &'static [G],
    /// The inference mode the truth is stated for; `None` when it is the same for both.
    pub inference: Option<SupportInference>,
    /// Build the case's study and its known-truth check.
    pub prepare: fn(&Case) -> Result<Run, String>,
}

impl Fixture {
    fn serves(&self, cell: SupportCell) -> bool {
        self.queries.contains(&cell.query)
            && self.graph_classes.contains(&cell.graph_class)
            && self.inference.is_none_or(|mode| mode == cell.inference)
    }
}

/// Every fixture. Each `(query, graph class, inference)` is served by at most one.
pub const FIXTURES: &[Fixture] = &[
    Fixture {
        queries: &[Q::AverageEffect],
        graph_classes: &[G::Dag, G::Cpdag, G::Pag, G::CoDetermined, G::Unknown],
        inference: None,
        prepare: average_effect_static::prepare,
    },
    Fixture {
        queries: &[Q::AverageEffect],
        graph_classes: &[G::Admg, G::TemporalAdmg],
        inference: None,
        prepare: average_effect_admg::prepare,
    },
    Fixture {
        queries: &[Q::AverageEffect],
        graph_classes: &[G::TemporalDag, G::TemporalCpdag, G::TemporalPag],
        inference: None,
        prepare: average_effect_temporal::prepare,
    },
    Fixture {
        queries: &[Q::ConditionalEffect],
        graph_classes: &[G::Dag],
        inference: None,
        prepare: conditional_effect_dag::prepare,
    },
    Fixture {
        queries: &[Q::ConditionalEffect],
        graph_classes: &[G::Cpdag, G::Pag],
        inference: None,
        prepare: conditional_effect_class::prepare,
    },
    Fixture {
        queries: &[Q::ConditionalEffect],
        graph_classes: &[G::Admg, G::TemporalAdmg],
        inference: None,
        prepare: conditional_effect_admg::prepare,
    },
    Fixture {
        queries: &[Q::TransportQuery],
        graph_classes: &[G::Dag, G::Admg, G::TemporalAdmg, G::Cpdag, G::Pag],
        inference: None,
        prepare: transport::prepare,
    },
    Fixture {
        queries: &[Q::InterferenceQuery],
        graph_classes: &[G::Dag, G::Admg, G::TemporalAdmg, G::Cpdag, G::Pag],
        inference: None,
        prepare: interference::prepare,
    },
    Fixture {
        queries: &[Q::ResponseCurve, Q::InterventionResponse],
        graph_classes: &[G::Dag, G::Cpdag, G::Pag],
        inference: None,
        prepare: response_static::prepare,
    },
    Fixture {
        queries: &[Q::ResponseCurve, Q::InterventionResponse],
        graph_classes: &[G::Admg, G::TemporalAdmg],
        inference: None,
        prepare: response_admg::prepare,
    },
    Fixture {
        queries: &[Q::ResponseCurve, Q::InterventionResponse],
        graph_classes: &[G::TemporalDag, G::TemporalCpdag, G::TemporalPag],
        inference: None,
        prepare: response_temporal::prepare,
    },
    Fixture {
        queries: &[Q::InterventionResponse],
        graph_classes: &[G::CoDetermined],
        inference: None,
        prepare: response_codetermined::prepare,
    },
    Fixture {
        queries: &[
            Q::AverageDerivative,
            Q::PointDerivative,
            Q::SemiElasticity,
            Q::Elasticity,
            Q::DirectionalDerivative,
            Q::ResponseJacobian,
        ],
        graph_classes: &[G::Dag],
        inference: None,
        prepare: derivative_dag::prepare,
    },
    Fixture {
        queries: &[
            Q::AverageDerivative,
            Q::PointDerivative,
            Q::SemiElasticity,
            Q::Elasticity,
            Q::DirectionalDerivative,
            Q::ResponseJacobian,
        ],
        graph_classes: &[G::Admg, G::Cpdag, G::Pag],
        inference: None,
        prepare: derivative_class::prepare,
    },
    Fixture {
        queries: &[
            Q::AverageDerivative,
            Q::PointDerivative,
            Q::SemiElasticity,
            Q::Elasticity,
            Q::DirectionalDerivative,
            Q::ResponseJacobian,
        ],
        graph_classes: &[G::TemporalDag, G::TemporalCpdag, G::TemporalPag],
        inference: None,
        prepare: derivative_temporal::prepare,
    },
    Fixture {
        queries: &[
            Q::AverageDerivative,
            Q::PointDerivative,
            Q::SemiElasticity,
            Q::Elasticity,
            Q::DirectionalDerivative,
            Q::ResponseJacobian,
        ],
        graph_classes: &[G::TemporalAdmg],
        inference: None,
        prepare: derivative_temporal_admg::prepare,
    },
    Fixture {
        queries: &[Q::Counterfactual, Q::NestedCounterfactualEffect],
        graph_classes: &[G::Dag, G::Admg, G::TemporalAdmg, G::Cpdag, G::Pag],
        inference: None,
        prepare: cross_world_counterfactual::prepare,
    },
    Fixture {
        queries: &[
            Q::Counterfactual,
            Q::NestedCounterfactualEffect,
            Q::InterventionalDistribution,
            Q::PathSpecificEffect,
        ],
        graph_classes: &[G::TemporalDag, G::TemporalCpdag, G::TemporalPag],
        inference: None,
        prepare: cross_world_temporal::prepare,
    },
    Fixture {
        queries: &[Q::InterventionalDistribution, Q::PathSpecificEffect, Q::MediationEffect],
        graph_classes: &[G::Dag, G::Admg, G::TemporalAdmg, G::Cpdag, G::Pag],
        inference: None,
        prepare: cross_world_functional::prepare,
    },
    Fixture {
        queries: &[Q::AnomalyAttribution, Q::ChangeAttribution],
        graph_classes: &[
            G::Dag,
            G::Admg,
            G::Cpdag,
            G::Pag,
            G::TemporalDag,
            G::TemporalCpdag,
            G::TemporalPag,
            G::TemporalAdmg,
        ],
        inference: None,
        prepare: attribution::prepare,
    },
    Fixture {
        queries: &[
            Q::PulseEffect,
            Q::SustainedEffect,
            Q::TemporalConditionalPulse,
            Q::TemporalConditionalSustained,
        ],
        graph_classes: &[G::TemporalAdmg],
        inference: None,
        prepare: temporal_window::prepare_effect,
    },
    Fixture {
        queries: &[Q::TemporalMediationEffect],
        graph_classes: &[G::TemporalAdmg, G::TemporalPag],
        inference: None,
        prepare: temporal_window::prepare_mediation,
    },
    Fixture {
        queries: &[Q::PulseEffect, Q::SustainedEffect],
        graph_classes: &[G::TemporalDag, G::TemporalCpdag, G::TemporalPag],
        inference: None,
        prepare: temporal_effect::prepare,
    },
    Fixture {
        queries: &[Q::TemporalConditionalPulse, Q::TemporalConditionalSustained],
        graph_classes: &[G::TemporalDag, G::TemporalCpdag, G::TemporalPag],
        inference: None,
        prepare: temporal_conditional::prepare,
    },
    Fixture {
        queries: &[Q::TemporalMediationEffect],
        graph_classes: &[G::TemporalDag, G::TemporalCpdag],
        inference: None,
        prepare: temporal_mediation::prepare,
    },
];

/// The fixture of `cell`'s query and graph class, or why there is none.
///
/// # Errors
///
/// No fixture serves the coordinate (a producer gap), or two do.
pub fn fixture_for(cell: SupportCell) -> Result<&'static Fixture, String> {
    let mut serving = FIXTURES.iter().filter(|fixture| fixture.serves(cell));
    let key = format!(
        "{}/{}/{}",
        cell.query.as_str(),
        cell.graph_class.as_str(),
        cell.inference.as_str()
    );
    match (serving.next(), serving.next()) {
        (Some(fixture), None) => Ok(fixture),
        (None, _) => Err(format!("{key}: no fixture")),
        (Some(_), Some(_)) => Err(format!("{key}: served by more than one fixture")),
    }
}
