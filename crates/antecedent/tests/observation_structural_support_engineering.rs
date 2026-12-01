//! Engineering tests of the surface `observation_structural_support.rs` covers. `observation_structural_support.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent::Study;
use antecedent::analysis::events::{Arrival, EventHistory, EventWindow, HawkesParameters};
use antecedent::analysis::fitted_dependent_measurement::FittedDependentMeasurementRequest;
use antecedent::analysis::latent_soft_intervention::LatentSoftInterventionRequest;
use antecedent::analysis::observation_query::{
    DependentMeasuredObservationRequest, DependentMeasurementWire,
};
use antecedent::planner::PlanView;
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::mnar_fixed_shift::{FixedShiftSource, SamplingPremise, SourceRow};
use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_model::compose::{Domain, TabularRow};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// The plan view reports the unit a route runs under.
fn assert_unit_binding(label: &str, view: &PlanView, unit: &str) {
    let support = view.unit_support().unwrap_or_else(|| panic!("{label}: not bound to a unit"));
    assert_eq!(support.unit(), unit, "{label}");
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: if variable == "Y" { QuantityRole::Outcome } else { QuantityRole::Covariate },
        units: "category".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn table(variable: &str, parent: Option<&str>, probabilities: &[[f64; 2]]) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    let parents = parent.map_or_else(Vec::new, |name| vec![name]);
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: parents.iter().map(|name| quantity(name)).collect(),
            conditioning_variable_ids: parents.iter().map(|name| (*name).to_owned()).collect(),
            origin: MechanismOriginKind::Declared,
            artifact_id: format!("declared:{variable}"),
            evidence_id: format!("assumed:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: probabilities
                .iter()
                .enumerate()
                .map(|(index, row)| TabularRow {
                    parent_levels: parent
                        .map(|name| (name.to_owned(), index.to_string()))
                        .into_iter()
                        .collect(),
                    probabilities: vec![("0".to_owned(), row[0]), ("1".to_owned(), row[1])],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parent
            .into_iter()
            .map(|name| (name.to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

/// Construct `C` with prevalence 0.1 and outcome `Y` with `P(Y=1 | C) = 0.1, 0.7`.
fn construct_model() -> PreparedMechanismComposition {
    let mechanisms =
        vec![table("C", None, &[[0.9, 0.1]]), table("Y", Some("C"), &[[0.9, 0.1], [0.3, 0.7]])];
    let edges = vec![("C".to_owned(), "Y".to_owned())];
    StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: true,
        },
        &ctx(),
    )
    .expect("the construct model composes")
}

fn joint_error_law(evidence: &str, bits: Vec<u64>) -> DependentMeasurementWire {
    DependentMeasurementWire {
        construct: "C".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        evidence_id: evidence.into(),
        indicator_ids: vec!["assay_a".into(), "assay_b".into()],
        indicator_levels: vec![vec!["0".into(), "1".into()], vec!["0".into(), "1".into()]],
        construct_levels: vec!["0".into(), "1".into()],
        probability_bits: bits,
    }
}

fn both_positive(error_law: DependentMeasurementWire) -> DependentMeasuredObservationRequest {
    DependentMeasuredObservationRequest {
        outcome: "Y".into(),
        observed: Vec::new(),
        measured: vec![("assay_a".into(), "1".into()), ("assay_b".into(), "1".into())],
        interventions: Vec::new(),
        error_law,
    }
}

fn standard_normal(rng: &mut CausalRng) -> f64 {
    let radial = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
    radial * (std::f64::consts::TAU * rng.next_f64()).cos()
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of every structural family")]
fn every_structural_route_reports_the_unit_it_runs_under() {
    let mut cases: Vec<(&str, PlanView, &str)> = Vec::new();

    let plan = construct_model()
        .compile_fitted_dependent_measurement(FittedDependentMeasurementRequest {
            observation: both_positive(joint_error_law("labelled-joint-validation", Vec::new())),
            counts: vec![70, 10, 10, 10, 5, 5, 5, 85],
            prior_alpha: 1.0,
            draws: 4,
            seed: 7,
        })
        .expect("fitted compiler");
    cases.push((
        "fitted dependent table",
        plan.plan_view(),
        "observation_query.finite_law_conditioning",
    ));

    let bits = [0.7_f64, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.85].map(f64::to_bits).to_vec();
    let plan = construct_model()
        .compile_dependent_measured_observation(&both_positive(joint_error_law(
            "joint-assay-validation",
            bits,
        )))
        .expect("dependent compiler");
    let view = plan.plan_view();
    let claim = plan.execute(&ctx()).expect("the route runs");
    let posterior = (0.1 * 0.85) / (0.9 * 0.1 + 0.1 * 0.85);
    let level_one = claim
        .conditional_levels()
        .and_then(|levels| levels.into_iter().find(|(level, _)| level == "1"))
        .expect("level 1")
        .1;
    assert!((level_one - (0.1 * (1.0 - posterior) + 0.7 * posterior)).abs() < 1e-12);
    cases.push(("dependent observation", view, "observation_query.finite_law_conditioning"));

    let mut rng = CausalRng::from_seed(0x4c53_5550_5052);
    let mut rows = |shift: f64| -> Vec<Vec<f64>> {
        (0..1_200)
            .map(|_| {
                let x = standard_normal(&mut rng);
                let a = 0.4 * x + 0.45 * standard_normal(&mut rng) + shift;
                let b = -0.3 * x + 0.45 * standard_normal(&mut rng);
                let y = a + b + 0.6 * standard_normal(&mut rng);
                vec![x, a, b, y]
            })
            .collect()
    };
    let (baseline, action) = (rows(0.0), rows(3.0));
    let request = LatentSoftInterventionRequest {
        variables: ["x", "path_a", "path_b", "outcome"].map(String::from).to_vec(),
        edges: vec![(0, 1), (0, 2), (1, 3), (2, 3)],
        context: vec![0],
        candidates: vec![1, 2, 3],
        baseline,
        action,
        population: "independent_gaussian_trial".into(),
        randomized: true,
        version_exogenous_given_context: true,
        seed: 73,
        refits: 0,
        search_operations: 41_000,
    };
    let prepared =
        Study::prepare_latent_soft_intervention(request, &ctx()).expect("the study compiles");
    cases.push((
        "latent soft intervention",
        prepared.plan_view(),
        "estimate.latent_soft_intervention",
    ));

    let history = EventHistory {
        catalog: vec!["mention".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "news".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 2.0 },
        left: vec![],
        events: vec![Arrival { time: 0.5, kind: 0 }, Arrival { time: 1.5, kind: 0 }],
        gaps: vec![],
    };
    let parameters =
        HawkesParameters { baseline: vec![2.0], branching: vec![0.0], decay: vec![1.0] };
    let prepared = Study::prepare_event_likelihood(history, parameters, &ctx()).expect("compiles");
    // A Poisson process of rate 2 on [0, 2] with two events: 2 ln 2 - 4.
    let value = prepared.execute(&ctx()).expect("the route runs");
    assert!((value - (2.0 * 2.0_f64.ln() - 4.0)).abs() < 1e-13);
    cases.push(("event process", prepared.plan_view(), "forecast.event_process"));

    let rows: Vec<SourceRow> = (0..40_u64)
        .map(|index| SourceRow {
            subject_id: index,
            treated: index >= 20,
            outcome: (index % 5 != 0).then(|| (index as f64 * 0.37).sin() + (index % 7) as f64),
        })
        .collect();
    let source = FixedShiftSource::new(
        "support_population".into(),
        0,
        1,
        SamplingPremise::IndependentRandomizedArms,
        0.5,
        rows,
    )
    .expect("a valid declared-shift source");
    let prepared = Study::prepare_mnar_fixed_shift(source, &ctx()).expect("the study compiles");
    cases.push((
        "declared-shift candidate",
        prepared.plan_view(),
        "mnar_fixed_shift.compiled_candidate",
    ));

    for (label, view, unit) in &cases {
        assert_unit_binding(label, view, unit);
    }
}
