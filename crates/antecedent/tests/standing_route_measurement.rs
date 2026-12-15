//! Per-route calibration standing: each interval route keys its slot by its own construction,
//! and its status is exactly what the coverage records give that basis. A route never sets
//! a status itself, so an independent consumer re-derives the same slot from the basis the
//! slot carries, and only a record calibrates.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
#[path = "learned_continuous_dgp/mod.rs"]
mod learned_continuous_dgp;

use antecedent::analysis::fitted_dependent_measurement::FittedDependentMeasurementRequest;
use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
use antecedent::analysis::observation_query::{
    DependentMeasuredObservationRequest, DependentMeasurementWire,
};
use antecedent::analysis::observational_policy::{
    ObservationalPolicyRequest, ObservationalPolicySpecWire, PolicyGraphDeclaration,
    compile_observational_policy,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_estimate::{LearnedContinuousOptions, LearnerSpec, LinearSpec};
use antecedent_io::calibration::{
    CONSTRUCTION_NOT_MEASURED, CalibrationBasisWire, historical_slot_matches,
};
use antecedent_io::contract_section::{CalibrationSlotWire, CalibrationStatus};
use antecedent_model::compose::{Domain, TabularRow};
use common::measurement::uniform;

/// The slot is the route's basis read against the records, and nothing more.
fn assert_route_slot(slot: &CalibrationSlotWire, basis: &CalibrationBasisWire) {
    assert_eq!(slot.basis.as_ref(), Some(basis), "the slot carries the route's basis");
    // The consumer reads the slot against the records its publication unit owns; a slot
    // outside every owned record is the basis read with none.
    assert!(historical_slot_matches(slot), "the slot is the basis read against the records");
    if slot.status == CalibrationStatus::Calibrated {
        assert!(slot.record_id.is_some(), "a calibrated slot names its record");
    } else {
        assert!(slot.reason.is_some(), "an uncalibrated slot says why");
    }
}

// -- observational policy -------------------------------------------------------------

fn policy_request(seed: u64, n: usize, evaluation: &str) -> ObservationalPolicyRequest {
    let mut next = uniform(seed, 0x57A0_D001);
    let (mut outcome, mut treatment, mut x, mut w, mut p0, mut p1) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let xi = if next() < 0.5 { -1.0 } else { 1.0 };
        let wi = if next() < 0.5 { -1.0 } else { 1.0 };
        let propensity = 0.35 + 0.10 * xi + 0.05 * wi;
        let action = f64::from(u8::from(next() < propensity));
        let noise = 0.1 * (2.0 * next() - 1.0);
        outcome.push(1.0 + 0.3 * xi + 0.1 * wi + action * (2.0 + 0.3 * xi) + noise);
        treatment.push(action);
        x.push(xi);
        w.push(wi);
        p0.push(1.0 - propensity);
        p1.push(propensity);
    }
    let spec = ObservationalPolicySpecWire {
        support: Some(vec![0.0, 1.0]),
        objective: Some("maximize".into()),
        evaluation: Some(evaluation.into()),
        evaluation_fraction: (evaluation == "held_out").then_some(0.4),
        folds: Some(3),
        known_propensity_columns: Some(vec![p0, p1]),
        causal_graph: Some(PolicyGraphDeclaration {
            nodes: vec!["x".into(), "w".into(), "a".into(), "y".into()],
            edges: vec![
                ("x".into(), "a".into()),
                ("w".into(), "a".into()),
                ("x".into(), "y".into()),
                ("w".into(), "y".into()),
                ("a".into(), "y".into()),
            ],
            treatment: "a".into(),
            outcome: "y".into(),
            information_set: vec!["x".into()],
        }),
        seed,
        ..ObservationalPolicySpecWire::default()
    };
    ObservationalPolicyRequest {
        outcome,
        treatment,
        adjustment: vec![
            AdjustmentColumn { name: "x".into(), values: x },
            AdjustmentColumn { name: "w".into(), values: w },
        ],
        spec,
    }
}

#[test]
fn held_out_policy_slot_is_its_basis_read_against_the_records() {
    let ctx = ExecutionContext::for_tests(41);
    let plan = compile_observational_policy(policy_request(41, 600, "held_out"), &ctx)
        .expect("a graph-checked held-out policy");
    let candidate = plan.held_out_value_candidate(&ctx).expect("a held-out candidate");
    assert_eq!(candidate.basis.key.query, "held_out_learned_policy_value");
    assert_eq!(candidate.basis.key.interval_method, "held_out_policy_score_wald_v1");
    assert!(
        candidate.basis.key.functional.starts_with("held_out_policy_value.known_row_assignment.")
    );
    assert_eq!(candidate.basis.scope.row_count, candidate.report.evaluation_rows);
    assert_route_slot(&candidate.slot, &candidate.basis);
    assert_eq!(candidate.interval.calibration, candidate.slot.status.as_str());
    // No shipped record uses the held-out Wald construction, so the slot is not measured.
    // The key's unidentified mass is fixed at zero; it is not a weight that a scale could push
    // over a record.
    assert_eq!(candidate.slot.status, CalibrationStatus::NotMeasured);
    assert_eq!(candidate.slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
    let mass: f64 = candidate.basis.scope.unidentified_mass;
    assert_eq!(mass.to_bits(), 0.0_f64.to_bits());
    assert_ne!(candidate.interval.calibration, "calibrated");
    assert!(plan.cross_fitted_value_candidate(&ctx).is_err());
    // An information set that is the whole adjustment set is not a strict policy subset.
    let mut wide = policy_request(41, 48, "held_out");
    wide.spec.causal_graph.as_mut().unwrap().information_set = vec!["x".into(), "w".into()];
    let wide = compile_observational_policy(wide, &ctx).expect("the graph still compiles");
    assert!(wide.held_out_value_candidate(&ctx).is_err());
}

#[test]
fn cross_fitted_policy_slot_is_its_basis_read_against_the_records() {
    let ctx = ExecutionContext::for_tests(43);
    let plan = compile_observational_policy(policy_request(43, 600, "cross_fitted_learning"), &ctx)
        .expect("a graph-checked cross-fitted policy");
    let candidate = plan.cross_fitted_value_candidate(&ctx).expect("a cross-fitted candidate");
    assert_eq!(candidate.basis.key.interval_method, "cross_fitted_policy_score_wald_v1");
    assert_route_slot(&candidate.slot, &candidate.basis);
    assert_eq!(candidate.interval.calibration, candidate.slot.status.as_str());
    // The shipped cross-fit record is the subsampling construction, not this Wald one.
    assert_eq!(candidate.slot.status, CalibrationStatus::NotMeasured);
    assert_eq!(candidate.slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
    let mass: f64 = candidate.basis.scope.unidentified_mass;
    assert_eq!(mass.to_bits(), 0.0_f64.to_bits());
    assert_ne!(candidate.interval.calibration, "calibrated");
    assert!(plan.held_out_value_candidate(&ctx).is_err());
    let mut wide = policy_request(43, 48, "cross_fitted_learning");
    wide.spec.causal_graph.as_mut().unwrap().information_set = vec!["x".into(), "w".into()];
    let wide = compile_observational_policy(wide, &ctx).expect("the graph still compiles");
    assert!(wide.cross_fitted_value_candidate(&ctx).is_err());
}

#[test]
fn held_out_and_cross_fitted_policy_slots_are_their_basis_read_against_the_records() {
    // Held out.
    let ctx = ExecutionContext::for_tests(41);
    let plan = compile_observational_policy(policy_request(41, 600, "held_out"), &ctx)
        .expect("a graph-checked held-out policy");
    let candidate = plan.held_out_value_candidate(&ctx).expect("a held-out candidate");
    assert_eq!(candidate.basis.key.query, "held_out_learned_policy_value");
    assert_eq!(candidate.basis.key.interval_method, "held_out_policy_score_wald_v1");
    assert!(
        candidate.basis.key.functional.starts_with("held_out_policy_value.known_row_assignment.")
    );
    assert_eq!(candidate.basis.scope.row_count, candidate.report.evaluation_rows);
    assert_route_slot(&candidate.slot, &candidate.basis);
    assert_eq!(candidate.interval.calibration, candidate.slot.status.as_str(), "held out");

    // Cross-fitted.
    let ctx = ExecutionContext::for_tests(43);
    let plan = compile_observational_policy(policy_request(43, 600, "cross_fitted_learning"), &ctx)
        .expect("a graph-checked cross-fitted policy");
    let candidate = plan.cross_fitted_value_candidate(&ctx).expect("a cross-fitted candidate");
    assert_eq!(candidate.basis.key.interval_method, "cross_fitted_policy_score_wald_v1");
    assert_route_slot(&candidate.slot, &candidate.basis);
    assert_eq!(candidate.interval.calibration, candidate.slot.status.as_str(), "cross-fitted");
}

// -- fitted dependent measurement -----------------------------------------------------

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
                    parent_levels: parent.map_or_else(Vec::new, |name| {
                        vec![(name.to_owned(), levels[index].clone())]
                    }),
                    probabilities: vec![("0".into(), row[0]), ("1".into(), row[1])],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|name| ((*name).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn observation() -> DependentMeasuredObservationRequest {
    DependentMeasuredObservationRequest {
        outcome: "Y".into(),
        observed: Vec::new(),
        measured: vec![("assay_a".into(), "1".into()), ("assay_b".into(), "1".into())],
        interventions: Vec::new(),
        error_law: DependentMeasurementWire {
            construct: "C".into(),
            population_id: "pop".into(),
            regime_id: "observational".into(),
            evidence_id: "labelled-joint-validation".into(),
            indicator_ids: vec!["assay_a".into(), "assay_b".into()],
            indicator_levels: vec![vec!["0".into(), "1".into()], vec!["0".into(), "1".into()]],
            construct_levels: vec!["0".into(), "1".into()],
            probability_bits: Vec::new(),
        },
    }
}

#[test]
fn fitted_dependent_measurement_slot_is_its_basis_read_against_the_records() {
    let ctx = ExecutionContext::for_tests(7);
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![
            table("C", None, &[[0.9, 0.1]]),
            table("Y", Some("C"), &[[0.9, 0.1], [0.3, 0.7]]),
        ],
        edges: vec![("C".into(), "Y".into())],
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: true,
    };
    let prepared = StudyBuilder::mechanism_composition(request, &ctx).expect("a composition");
    let compile = |alpha: f64| {
        prepared
            .compile_fitted_dependent_measurement(FittedDependentMeasurementRequest {
                observation: observation(),
                counts: vec![70, 10, 10, 10, 5, 5, 5, 85],
                prior_alpha: alpha,
                draws: 256,
                seed: 7,
            })
            .expect("a fitted dependent measurement")
    };
    let plan = compile(1.0);
    let report = plan.execute(&ctx).expect("an execution");
    let (interval, slot) =
        plan.nominal_interval_with_calibration(&report, "1", 0.95).expect("an interval");
    let basis = plan.calibration_basis("1", 0.95).expect("a basis");
    assert_eq!(basis.key.estimator, "fitted_dependent_measurement_v1");
    assert_eq!(basis.key.identification, "model_conditional");
    assert_eq!(basis.scope.row_count, 200);
    let mass: f64 = basis.scope.unidentified_mass;
    assert_eq!(mass.to_bits(), 0.0_f64.to_bits());
    assert_eq!(basis.scope.posterior_draws, Some(256));
    assert_route_slot(&slot, &basis);
    assert_eq!(interval.calibration, slot.status.as_str());
    // This fixture's coordinate is not an owned current record, so the slot is not measured.
    // Two hundred rows, and a level the record never used, stay that way.
    assert_eq!(slot.status, CalibrationStatus::NotMeasured);
    assert_eq!(slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
    assert_ne!(interval.calibration, "calibrated");
    let (half, half_slot) =
        plan.nominal_interval_with_calibration(&report, "1", 0.5).expect("a half-level interval");
    assert_eq!(half_slot.status, CalibrationStatus::NotMeasured);
    assert_eq!(half_slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
    let level: f64 = half_slot.basis.as_ref().expect("a basis").key.level;
    assert_eq!(level.to_bits(), 0.5_f64.to_bits());
    assert_ne!(half.calibration, "calibrated");
    assert!(plan.nominal_interval_with_calibration(&report, "9", 0.95).is_err());
    assert!(plan.nominal_interval_with_calibration(&report, "", 0.95).is_err());
    assert!(plan.nominal_interval_with_calibration(&report, "1", 1.0).is_err());
    assert!(plan.nominal_interval_with_calibration(&report, "1", f64::NAN).is_err());
    let other_plan = compile(2.0);
    let other_report = other_plan.execute(&ctx).expect("the other execution");
    assert!(plan.nominal_interval_with_calibration(&other_report, "1", 0.95).is_err());
    // Another prior is another construction: the alpha-1 record does not cross it.
    let other = other_plan.calibration_basis("1", 0.95).expect("a basis");
    assert_ne!(other.key, basis.key);
    let (other_interval, other_slot) = other_plan
        .nominal_interval_with_calibration(&other_report, "1", 0.95)
        .expect("the other prior's interval");
    assert_eq!(other_slot.status, CalibrationStatus::NotMeasured);
    assert_eq!(other_slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
    assert_ne!(other_interval.calibration, "calibrated");
    // Doubling every count moves the table from 200 rows to 400. The shipped record for
    // this estimator spans 300 to 1,200 rows, and the larger table is still not measured:
    // a count scale does not borrow that record.
    let scaled = prepared
        .compile_fitted_dependent_measurement(FittedDependentMeasurementRequest {
            observation: observation(),
            counts: vec![140, 20, 20, 20, 10, 10, 10, 170],
            prior_alpha: 1.0,
            draws: 2,
            seed: 7,
        })
        .expect("a scaled table");
    let scaled_report = scaled.execute(&ctx).expect("the scaled execution");
    let (scaled_interval, scaled_slot) = scaled
        .nominal_interval_with_calibration(&scaled_report, "1", 0.95)
        .expect("the scaled interval");
    assert_eq!(scaled.calibration_basis("1", 0.95).expect("scaled basis").scope.row_count, 400);
    assert_eq!(scaled_slot.status, CalibrationStatus::NotMeasured);
    assert_eq!(scaled_slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
    assert_ne!(scaled_interval.calibration, "calibrated");
}

#[test]
fn learned_continuous_bootstrap_interval_is_not_measured_and_refuses_below_the_floor() {
    let ctx = ExecutionContext::for_tests(2);
    let (diagram, query, names) = learned_continuous_dgp::graph();
    let input = learned_continuous_dgp::draw(
        learned_continuous_dgp::Design::IndependentSamples,
        learned_continuous_dgp::Scenario::Good,
        80,
        60,
        2,
    );
    let options = LearnedContinuousOptions {
        outcome: LearnerSpec::Linear(LinearSpec::default()),
        folds: 2,
        bootstrap: 2,
        coverage_level: 0.95,
        ..LearnedContinuousOptions::default()
    };
    let prepared = StudyBuilder::learned_continuous_transport(
        diagram.clone(),
        query.clone(),
        input.clone(),
        options.clone(),
        names.clone(),
        &ctx,
    )
    .expect("a prepared transport");
    let fit = prepared.bootstrap_interval(&ctx).expect("a bootstrap interval");
    assert!(fit.interval().is_some(), "two replicates report an interval");
    // `calibration` is the interval slot. `measurement` reports the unit, not this slot.
    #[allow(deprecated, reason = "the interval slot is the standing under test")]
    let slot = fit.calibration();
    // The publisher's unit has no current owned record for this construction, so 140 rows
    // are not measured. The percentile records begin at 250 rows and are not borrowed.
    assert_eq!(slot.status, CalibrationStatus::NotMeasured);
    assert_eq!(slot.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
    assert_ne!(slot.status, CalibrationStatus::Calibrated);
    let basis = slot.basis.as_ref().expect("the slot carries its basis");
    assert_eq!(basis.scope.row_count, 140);
    assert_eq!(basis.scope.replicates_ok, Some(2));
    let mass: f64 = basis.scope.unidentified_mass;
    assert_eq!(mass.to_bits(), 0.0_f64.to_bits());
    assert_eq!(basis.key.interval_method, "percentile_bootstrap");
    assert_eq!(basis.key.estimator, "transport.learned_trial_aipw");
    let below = LearnedContinuousOptions { bootstrap: 1, ..options };
    let refused =
        StudyBuilder::learned_continuous_transport(diagram, query, input, below, names, &ctx)
            .expect("the same rows prepare");
    assert!(refused.bootstrap_interval(&ctx).is_err(), "one replicate is below the floor");
}
