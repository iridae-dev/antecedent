//! The study compiler's identification kernels, its planning entry and its applicability gate
//! refuse what they cannot answer, each with a typed error or an unidentified envelope, never a
//! point.
//!
//! * A temporal PAG whose treatment has only invisible edges leaves a candidate whose district
//!   recants: the path-specific envelope identifies no mass and names that candidate. A temporal
//!   class envelope asked about a variable its template does not hold identifies nothing.
//! * An experiment plan whose design is impossible (an intraclass correlation outside [0, 1), no
//!   units) is refused at compile, before anything is simulated.
//! * A matrix coordinate that does not denote (a co-determined graph with an accepted structure)
//!   is refused by the applicability gate in every build.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::planning::{
    PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal, PlanningRequest,
    plan_experiment,
};
use antecedent_core::{
    ExecutionContext, Lag, MediationContrast, MediationQuery, TemporalEffectQuery, VariableId,
};
use antecedent_graph::{TemporalCpdag, TemporalDag, TemporalPag};
use antecedent_identify::{
    GeneralizedAdjustmentIdentifier, carries_identified_mass, temporal_pag_mediation_window,
};

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

#[test]
fn temporal_class_identification_refuses_what_it_cannot_identify() {
    // T -> M -> Y and T -> Y with nothing pointing into T: every edge is invisible, so the MAG
    // leaves a model with M <-> Y whose district recants.
    let mut template = TemporalPag::empty();
    let nodes: Vec<_> =
        (0..3).map(|i| template.add_lagged(var(i), Lag::from_raw(0)).unwrap()).collect();
    for (from, to) in [(0, 1), (1, 2), (0, 2)] {
        template.insert_directed(nodes[from], nodes[to]).unwrap();
    }
    let effect = TemporalEffectQuery::pulse(var(0), var(2), 1.0).with_horizon_steps(1);
    let query =
        MediationQuery::binary(var(0), var(2), vec![var(1)], MediationContrast::NaturalIndirect);
    let window = temporal_pag_mediation_window(&template, &effect, &query, 3).unwrap();
    let identifier = GeneralizedAdjustmentIdentifier::new();
    let found = identifier.identify_temporal_pag_path_specific_envelope(&template, &window).unwrap();
    assert_eq!(found.envelope.identified_weight.0, 0.0);
    assert!(found.envelope.cases.iter().all(|case| !carries_identified_mass(case.result.status)));
    assert!(found.envelope.cases.iter().any(|case| case
        .result
        .diagnostics
        .iter()
        .any(|d| d.code.as_ref() == "identify.path_specific_pag.unidentified_candidate")));

    // A query about a variable the template does not hold identifies nothing: an error, or an
    // envelope with no identified mass.
    let absent = TemporalEffectQuery::pulse(var(0), var(9), 1.0).with_horizon_steps(1);
    let nothing = |found: Result<antecedent_identify::TemporalClassEnvelope, _>| {
        found.map_or(true, |found| found.envelope.identified_weight.0 == 0.0)
    };
    assert!(nothing(identifier.identify_temporal_pag_envelope(&template, &absent)));
    let mut dag = TemporalDag::empty();
    let a = dag.add_lagged(var(0), Lag::from_raw(0)).unwrap();
    let b = dag.add_lagged(var(1), Lag::from_raw(0)).unwrap();
    dag.insert_directed(a, b).unwrap();
    let cpdag = TemporalCpdag::from_temporal_dag(&dag);
    assert!(nothing(identifier.identify_temporal_cpdag_envelope(&cpdag, &absent)));
}

#[test]
fn an_impossible_plan_and_a_coordinate_that_does_not_denote_are_refused() {
    let ctx = ExecutionContext::for_tests(0);
    let plan = |icc: f64, units: u64| {
        PlanningRequest::new(
            PlannedDesign::Cluster { mean_cluster_size: 12.0, icc, cluster_size_cv: 0.0 },
            PlanningAssumptions::continuous(1.0).with_effect(0.3),
            PlanningCriterion::Power { target: 0.8 },
            PlanningGoal::Evaluate { units },
        )
    };
    assert!(plan_experiment(&plan(2.0, 40), &ctx).is_err(), "an intraclass correlation above one");
    assert!(plan_experiment(&plan(0.05, 0), &ctx).is_err(), "no units");
    assert!(plan_experiment(&plan(0.05, 40), &ctx).is_ok(), "the control plan is answered");

    let cell = antecedent::support_cell_from_coordinate(
        "AverageEffect:CoDetermined:accepted:Frequentist:none",
    )
    .expect("a known coordinate");
    assert!(antecedent::support::refuse_if_not_applicable_in(cell, &ctx).is_err());
}
