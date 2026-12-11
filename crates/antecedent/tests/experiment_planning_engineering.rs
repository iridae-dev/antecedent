//! Engineering tests of the surface `experiment_planning.rs` covers. `experiment_planning.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::planning::compile_planning;
use antecedent::design::{
    ArmComparison, FactorialContrast, FamilyPower, Multiplicity, NormalPrior, PlannedDesign,
    PlanningAssumptions, PlanningCriterion, PlanningGoal, PlanningRequest, PlanningResult,
    SpendingFunction, StratumSpec, SuccessCriterion,
};
use antecedent::{CausalError, RandomizedEffectQuery, Study};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;

fn power(target: f64) -> PlanningCriterion {
    PlanningCriterion::Power { target }
}

fn evaluate(units: u64) -> PlanningGoal {
    PlanningGoal::Evaluate { units }
}

fn run(request: &PlanningRequest) -> PlanningResult {
    let ctx = ExecutionContext::for_tests(11);
    compile_planning(request, &ctx).unwrap().execute(&ctx).unwrap().result
}

/// The plan ran its whole-procedure simulation and reports finite, well-formed values. That the
/// analytic and simulated criteria agree, replicate after replicate, is measured by
/// `planned_criteria_agree_with_whole_procedure_simulation` in `planning_producers_measurement.rs`.
fn assert_simulated(result: &PlanningResult) {
    let simulated = result.simulation.as_ref().expect("simulation ran");
    assert!(simulated.value.is_finite() && result.analytic.value.is_finite());
    assert!(simulated.monte_carlo_se.is_finite() && simulated.monte_carlo_se >= 0.0);
    assert!(simulated.replicates > 0);
}

fn simulated(
    design: PlannedDesign,
    assumptions: PlanningAssumptions,
    units: u64,
    replicates: u32,
) -> PlanningResult {
    run(&PlanningRequest::new(design, assumptions, power(0.8), evaluate(units))
        .with_simulation(replicates, 0x5EED))
}

#[test]
fn compiled_plan_carries_every_assumption_in_its_identity() {
    let ctx = ExecutionContext::for_tests(1);
    let request = PlanningRequest::new(
        PlannedDesign::Cluster { mean_cluster_size: 12.0, icc: 0.05, cluster_size_cv: 0.0 },
        PlanningAssumptions::continuous(1.0).with_effect(0.3).with_attrition(0.1),
        power(0.8),
        PlanningGoal::SampleSize { max_units: 10_000 },
    );
    let plan = compile_planning(&request, &ctx).unwrap();
    let lowered = plan.lowered();
    assert_eq!(lowered.route(), "ExperimentPlanning");
    assert_eq!(lowered.planned_design(), Some("cluster"));
    let carried = lowered.evidence().planning().expect("layer four carries the request");
    assert_eq!(carried.request_identity(), request.identity());
    let view = plan.plan_view();
    assert_eq!(view.identity(), plan.identity(), "the plan view reads the planning program");
    assert_eq!(view.route(), antecedent::planner::PlanRoute::Planning("cluster"));
    assert_eq!(view.family(), antecedent::planner::RouteFamily::Planning);
    assert_eq!(
        view.to_json()["evidence"]["planning"]["request_identity"],
        request.identity().to_hex()
    );
    assert_eq!(compile_planning(&request, &ctx).unwrap().identity(), plan.identity());
    let changed = [
        PlanningRequest { assumptions: request.assumptions.with_attrition(0.2), ..request.clone() },
        PlanningRequest {
            design: PlannedDesign::Cluster {
                mean_cluster_size: 12.0,
                icc: 0.06,
                cluster_size_cv: 0.0,
            },
            ..request.clone()
        },
        PlanningRequest { criterion: power(0.9), ..request.clone() },
        request.clone().with_simulation(100, 3),
    ];
    for other in changed {
        assert_ne!(compile_planning(&other, &ctx).unwrap().identity(), plan.identity());
    }
    let executed = plan.execute(&ctx).unwrap();
    assert_eq!(executed.program_identity, plan.identity());
    assert!(executed.result.target_met);
    assert_eq!(executed.result.calibration, "not_measured");
}

#[test]
fn two_arm_designs_run_the_whole_procedure_simulation() {
    let bernoulli = simulated(
        PlannedDesign::Bernoulli,
        PlanningAssumptions::continuous(1.0).with_effect(0.3).with_covariates(0.4, 1),
        200,
        2_000,
    );
    assert_eq!(bernoulli.analysis, "randomized_ancova_hc0");
    assert_simulated(&bernoulli);
    let binary = simulated(
        PlannedDesign::Complete,
        PlanningAssumptions::binary(0.3).with_effect(0.15).with_attrition(0.05),
        300,
        2_000,
    );
    assert_simulated(&binary);
    let stratified = simulated(
        PlannedDesign::Stratified {
            strata: vec![
                StratumSpec { share: 0.5, within: 1.0 },
                StratumSpec { share: 0.5, within: 2.0 },
            ],
        },
        PlanningAssumptions::continuous(1.5).with_effect(0.4),
        300,
        2_000,
    );
    assert_simulated(&stratified);
    let factorial = simulated(
        PlannedDesign::Factorial { contrast: FactorialContrast::Interaction },
        PlanningAssumptions::continuous(1.0).with_effect(0.6),
        400,
        2_000,
    );
    assert_simulated(&factorial);
}

#[test]
fn cluster_designs_run_the_whole_procedure_simulation() {
    let equal = simulated(
        PlannedDesign::Cluster { mean_cluster_size: 10.0, icc: 0.05, cluster_size_cv: 0.0 },
        PlanningAssumptions::continuous(1.0).with_effect(0.3),
        40,
        2_000,
    );
    assert!((equal.analytic.design_effect.unwrap() - 1.45).abs() < 1e-12);
    assert_simulated(&equal);
    let unequal = simulated(
        PlannedDesign::Cluster { mean_cluster_size: 30.0, icc: 0.03, cluster_size_cv: 0.4 },
        PlanningAssumptions::continuous(1.0).with_effect(0.25).with_control_mean(1.0),
        40,
        1_500,
    );
    assert_simulated(&unequal);
}

#[test]
fn multi_arm_families_run_the_whole_procedure_simulation() {
    for comparison in [
        ArmComparison::ManyToOne { multiplicity: Multiplicity::Dunnett, power: FamilyPower::Any },
        ArmComparison::ManyToOne {
            multiplicity: Multiplicity::Holm,
            power: FamilyPower::PerComparison,
        },
        ArmComparison::ManyToOne {
            multiplicity: Multiplicity::Bonferroni,
            power: FamilyPower::All,
        },
        ArmComparison::Omnibus,
    ] {
        let result = simulated(
            PlannedDesign::MultiArm { treatment_arms: 3, comparison },
            PlanningAssumptions::continuous(1.0).with_effect(0.45),
            240,
            2_000,
        );
        assert_simulated(&result);
    }
}

#[test]
fn switchback_with_serial_dependence_and_washout_runs_the_whole_procedure_simulation() {
    let result = simulated(
        PlannedDesign::Switchback {
            sequences: 12,
            periods_per_block: 4,
            autocorrelation: 0.5,
            carryover: 0.3,
            washout_periods: 1,
        },
        PlanningAssumptions::continuous(1.0).with_effect(0.5).with_control_mean(2.0),
        40,
        1_500,
    );
    assert_simulated(&result);
    let simulated = result.simulation.as_ref().unwrap();
    assert!((simulated.mean_estimate - 0.5).abs() < 4.0 * simulated.estimate_sd / 30.0);
}

#[test]
fn group_sequential_power_and_expected_size_run_the_whole_procedure_simulation() {
    let result = simulated(
        PlannedDesign::GroupSequential {
            information_fractions: vec![1.0 / 3.0, 2.0 / 3.0, 1.0],
            spending: SpendingFunction::OBrienFlemingType,
        },
        PlanningAssumptions::continuous(1.0).with_effect(0.3),
        400,
        2_000,
    );
    assert_simulated(&result);
    let analytic = result.analytic.sequential.as_ref().unwrap();
    let simulated = result.simulation.as_ref().unwrap().sequential.as_ref().unwrap();
    assert!(
        (simulated.expected_units - analytic.expected_units_alternative).abs()
            <= 4.0 * simulated.expected_units_se + 8.0,
        "{} vs {}",
        simulated.expected_units,
        analytic.expected_units_alternative
    );
}

#[test]
fn bayesian_closed_forms_run_the_whole_procedure_simulation() {
    let design_prior = NormalPrior { mean: 0.3, sd: 0.15 };
    let analysis_prior = NormalPrior { mean: 0.0, sd: 1.0 };
    let assumptions = PlanningAssumptions::continuous(1.0);
    let criteria = [
        PlanningCriterion::Assurance {
            design_prior,
            success: SuccessCriterion::Posterior {
                analysis_prior,
                threshold: 0.0,
                probability: 0.95,
            },
            target: 0.6,
        },
        PlanningCriterion::Assurance {
            design_prior,
            success: SuccessCriterion::Significance,
            target: 0.6,
        },
        PlanningCriterion::CorrectDecision {
            design_prior,
            analysis_prior,
            threshold: 0.1,
            probability: 0.8,
            target: 0.6,
        },
    ];
    for criterion in criteria {
        let result = run(&PlanningRequest::new(
            PlannedDesign::Complete,
            assumptions,
            criterion,
            evaluate(200),
        )
        .with_simulation(4_000, 21));
        assert_simulated(&result);
    }
    let precision = run(&PlanningRequest::new(
        PlannedDesign::Complete,
        assumptions,
        PlanningCriterion::PosteriorPrecision {
            analysis_prior: NormalPrior { mean: 0.0, sd: 0.5 },
            max_posterior_sd: 0.15,
        },
        evaluate(200),
    )
    .with_simulation(1_000, 21));
    assert_simulated(&precision);
}

#[test]
fn simulation_is_the_same_at_every_thread_count() {
    let request = PlanningRequest::new(
        PlannedDesign::Complete,
        PlanningAssumptions::continuous(1.0).with_effect(0.3),
        power(0.8),
        evaluate(150),
    )
    .with_simulation(600, 99);
    let at = |threads: u32| {
        let ctx = ExecutionContext::production(5, threads);
        compile_planning(&request, &ctx).unwrap().execute(&ctx).unwrap().result.simulation
    };
    let serial = at(1);
    assert!(serial.is_some());
    assert_eq!(serial, at(4));
    assert_eq!(serial, at(3));
}

#[test]
fn a_tiny_pool_refuses_the_simulation_store() {
    let tiny = ExecutionContext::for_tests(1).with_memory_limit(Some(10_000));
    let compile_refusal = compile_planning(
        &PlanningRequest::new(
            PlannedDesign::Complete,
            PlanningAssumptions::continuous(1.0).with_effect(0.3),
            power(0.8),
            evaluate(200),
        )
        .with_simulation(1_000, 1),
        &tiny,
    )
    .unwrap_err();
    assert!(matches!(compile_refusal, CausalError::Resource { .. }), "{compile_refusal}");
    let plan = compile_planning(
        &PlanningRequest::new(
            PlannedDesign::Complete,
            PlanningAssumptions::continuous(1.0).with_effect(0.3),
            power(0.8),
            PlanningGoal::SampleSize { max_units: 100_000 },
        )
        .with_simulation(100, 1),
        &tiny,
    )
    .unwrap();
    let execute_refusal = plan.execute(&tiny).unwrap_err();
    assert!(matches!(execute_refusal, CausalError::Resource { .. }), "{execute_refusal}");
}

#[test]
fn unplannable_designs_are_refused_through_compile() {
    let ctx = ExecutionContext::for_tests(1);
    let assumptions = PlanningAssumptions::continuous(1.0).with_effect(0.3);
    let refusal = |design| {
        compile_planning(
            &PlanningRequest::new(design, assumptions, power(0.8), evaluate(100)),
            &ctx,
        )
        .unwrap_err()
    };
    let interference = refusal(PlannedDesign::Interference { exposure: None });
    assert_eq!(interference.reason_code(), Some("required_option_missing"), "{interference}");
    assert_eq!(
        interference.detail(),
        Some(antecedent_core::reason_details::planning::INTERFERENCE),
        "{interference}"
    );
    let adaptive = refusal(PlannedDesign::OutcomeAdaptive { rule: None });
    assert_eq!(adaptive.reason_code(), Some("adaptive_contract_incomplete"), "{adaptive}");
    assert_eq!(
        adaptive.detail(),
        Some(antecedent_core::reason_details::planning::ADAPTIVE),
        "{adaptive}"
    );
}

fn bernoulli_study(n: usize) -> Study {
    let y: Vec<f64> = (0..n).map(|i| (0.3 * i as f64).sin() + f64::from(i % 2 == 0)).collect();
    let data = TabularData::from_f64_columns([("outcome", y.as_slice())]).unwrap();
    let query = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>(),
        vec![0.5; n],
        (0..n).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect::<Vec<_>>(),
        (0..n).map(|i| Arc::<str>::from(format!("row-{i}"))).collect::<Vec<_>>(),
        ("control", "treated"),
    );
    Study::tabular(data).query(query).build().unwrap()
}

#[test]
fn a_randomized_study_compiles_for_planning_its_next_trial() {
    let ctx = ExecutionContext::for_tests(1);
    let study = bernoulli_study(120);
    let request = PlanningRequest::new(
        PlannedDesign::Bernoulli,
        PlanningAssumptions::continuous(1.0).with_effect(0.4),
        power(0.8),
        PlanningGoal::SampleSize { max_units: 10_000 },
    );
    let plan = study.compile_for_planning(&request, &ctx).unwrap();
    let estimate = study.compile(&ctx).unwrap();
    assert_ne!(Some(plan.identity()), estimate.lowered_program_identity());
    assert_eq!(
        plan.lowered().evidence().planning().unwrap().request_identity(),
        request.identity()
    );
    assert!(plan.execute(&ctx).unwrap().result.target_met);
    let mismatched = study
        .compile_for_planning(
            &PlanningRequest {
                design: PlannedDesign::Factorial { contrast: FactorialContrast::MainEffect },
                ..request
            },
            &ctx,
        )
        .unwrap_err();
    assert_eq!(mismatched.reason_code(), Some("route_not_supported"), "{mismatched}");
    assert_eq!(
        mismatched.detail(),
        Some(antecedent_core::reason_details::planning::STUDY),
        "{mismatched}"
    );
}

#[test]
fn an_executed_plan_measures_the_experiment_planning_unit() {
    let ctx = ExecutionContext::for_tests(1);
    let request = PlanningRequest::new(
        PlannedDesign::Cluster { mean_cluster_size: 12.0, icc: 0.05, cluster_size_cv: 0.0 },
        PlanningAssumptions::continuous(1.0).with_effect(0.3),
        power(0.8),
        evaluate(40),
    );
    let planned = compile_planning(&request, &ctx).unwrap().execute(&ctx).unwrap();
    assert_eq!(planned.measurement().unit(), Some("capability:planning.experiment_planning"));
}
