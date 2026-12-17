//! Engineering tests of the surface `compiled_twins_transport_families.rs` covers. `compiled_twins_transport_families.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "the twins call the direct facade entries the compiled routes replace"
)]
use antecedent as facade;

use antecedent::analysis::compiled_measurement_transport::{
    MeasurementTransportRequest, PooledDifferentialTransportRequest,
};
use antecedent::analysis::compiled_transported_cohort::TransportedCohortRequest;
use antecedent::analysis::transported_measurement::{
    ErrorParameter, InvarianceDeclaration, PooledDifferentialRequest, PopulationErrorStructure,
    PopulationValidation, transport_measurement_estimate, transport_measurement_model,
    transport_pooled_differential_prevalence,
};
use antecedent::{MeasurementAnalysisBinding, MeasurementInput};
use antecedent_core::{ExecutionContext, measurement_model::ErrorStructure};
#[path = "common/measurement_transport_fixture.rs"]
mod measurement_fixture;
use measurement_fixture::{model, scalar};
#[path = "common/transport_scenario_fixture.rs"]
mod scenario_fixture;
use scenario_fixture::{Y, Z, laws, prepare_scenarios, scenario, v};
const STANDARDIZED: f64 = 0.75 * 0.2 + 0.25 * 0.8;
const DIRECT: f64 = 0.08 + 0.48;
fn prepared_scenarios(ctx: &ExecutionContext) -> facade::PreparedTransportScenarios {
    prepare_scenarios(
        ctx,
        vec![
            scenario("standardize", &[Z]),
            scenario("direct", &[]),
            scenario("outcome_shift", &[Y]),
        ],
    )
}

fn mean_of(
    report: &antecedent_estimate::transport_scenarios::ScenarioSetReport,
    name: &str,
) -> f64 {
    let scenario = report.scenarios.iter().find(|s| &*s.name == name).unwrap();
    scenario.distribution.as_ref().unwrap().mean(v(Y)).unwrap()
}

#[test]
fn the_compiled_scenario_program_executes_what_the_prepared_set_evaluates() {
    let ctx = ExecutionContext::for_tests(1);
    let prepared = prepared_scenarios(&ctx);
    let compiled =
        antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile(
            prepared.clone(),
        )
        .unwrap();
    let run = compiled.execute(&ctx).unwrap();
    let direct = prepared.prepared().evaluate(&ctx).unwrap();
    assert_eq!(format!("{:?}", run.report), format!("{direct:?}"));
    assert!((mean_of(&run.report, "standardize") - STANDARDIZED).abs() < 1e-12);
    assert!((mean_of(&run.report, "direct") - DIRECT).abs() < 1e-12);
    assert_eq!(run.claim, "per_scenario_points");

    let moved = [0.1, 0.3, 0.3, 0.3];
    let refreshed = compiled.refresh(laws(moved), &ctx).unwrap();
    let direct = prepared.prepared().refresh(laws(moved), &ctx).unwrap().evaluate(&ctx).unwrap();
    let run = refreshed.execute(&ctx).unwrap();
    assert_eq!(format!("{:?}", run.report), format!("{direct:?}"));
    assert!((mean_of(&run.report, "direct") - 0.6).abs() < 1e-12);
    assert_ne!(refreshed.lowered().identity(), compiled.lowered().identity(), "new source");
}

#[test]
fn the_prepared_stage_estimate_through_the_program_is_the_prepared_estimate() {
    let ctx = ExecutionContext::for_tests(1);
    let prepared = prepared_scenarios(&ctx);
    let compiled =
        antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile(
            prepared.clone(),
        )
        .unwrap();
    let run = compiled.estimate(&ctx).unwrap();
    let direct = prepared.estimate(&ctx).unwrap();
    assert_eq!(format!("{:?}", run.report), format!("{direct:?}"));
    assert_eq!(
        format!("{:?}", run.report),
        format!("{:?}", compiled.execute(&ctx).unwrap().report),
        "the program's evaluation"
    );
    assert_eq!(run.lowered_program_identity, compiled.lowered().identity());
    assert_eq!(run.claim, "per_scenario_points");
    assert_eq!(run.calibration, "not_measured");
    // A refusal is the prepared set's own, so the Python stage keeps its error class.
    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    let compiled_refusal = compiled.estimate(&cancelled).unwrap_err();
    let direct_refusal = prepared.estimate(&cancelled).unwrap_err();
    assert_eq!(compiled_refusal, direct_refusal);
}

// ---- measurement transport (fixture of tests/transported_measurement_facade.rs) --------------

const BOTH: [ErrorParameter; 2] = [ErrorParameter::Sensitivity, ErrorParameter::Specificity];

fn binding(population: &str) -> MeasurementAnalysisBinding {
    MeasurementAnalysisBinding {
        construct_id: "construct:disease".into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    }
}

fn premise() -> PopulationErrorStructure {
    PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
        "clinic_a", "clinic_b", "analyst", &BOTH,
    ))
}

#[test]
fn compiled_measurement_transport_carries_the_kernel_receipt_and_correction() {
    antecedent::evidence_unit!("capability", "structural.measurement_model_transport");
    let ctx = ExecutionContext::for_tests(3);
    let models = vec![model("clinic_a", 0.9, 0.8)];
    let input = MeasurementInput::BinaryPrevalence { events: 520, total: 1000 };
    let compiled = antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport::compile(
        MeasurementTransportRequest::new(
            models.clone(),
            Some(premise()),
            binding("clinic_b"),
            input.clone(),
        ),
        &ctx,
    )
    .unwrap();
    assert_eq!(compiled.plan_view().route().as_str(), "MeasurementModelTransport");
    let kernel = transport_measurement_model(
        &models,
        Some(&premise()),
        &antecedent_estimate::measurement::DataBinding {
            population_id: "clinic_b".into(),
            regime_id: "observational".into(),
            arm_id: None,
            representation: scalar(),
        },
    )
    .unwrap();
    assert_eq!(compiled.transported(), &kernel, "the receipt and re-bound model");
}

#[test]
fn compiled_measurement_transport_executes_to_the_kernel_estimate_bit_for_bit() {
    let ctx = ExecutionContext::for_tests(3);
    let models = vec![model("clinic_a", 0.9, 0.8)];
    let input = MeasurementInput::BinaryPrevalence { events: 520, total: 1000 };
    let compiled = antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport::compile(
        MeasurementTransportRequest::new(
            models.clone(),
            Some(premise()),
            binding("clinic_b"),
            input.clone(),
        ),
        &ctx,
    )
    .unwrap();
    let run = compiled.execute(&ctx).unwrap();
    let direct = transport_measurement_estimate(
        &models,
        Some(&premise()),
        binding("clinic_b"),
        input,
        None,
        &ctx,
    )
    .unwrap();
    assert_eq!(run.point().to_bits(), direct.point().to_bits());
    assert_eq!(run.standard_error().map(f64::to_bits), direct.standard_error().map(f64::to_bits));
    assert_eq!(run.identity_hex(), direct.identity_hex());
    // Rogan-Gladen at the carried rates: (0.52 + 0.8 - 1) / (0.9 + 0.8 - 1).
    assert!((run.point() - 0.32 / 0.7).abs() < 1e-12, "{}", run.point());
}

#[test]
fn compiled_measurement_transport_refuses_without_the_premise() {
    let ctx = ExecutionContext::for_tests(3);
    let refusal = antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport::compile(
        MeasurementTransportRequest::new(
            vec![model("clinic_a", 0.9, 0.8)],
            None,
            binding("clinic_b"),
            MeasurementInput::BinaryPrevalence { events: 520, total: 1000 },
        ),
        &ctx,
    )
    .expect_err("no premise");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::measurement_model::INVARIANCE_PREMISE_REQUIRED
    );
}

fn validation(population: &str, counts: [u64; 4]) -> PopulationValidation {
    PopulationValidation {
        population: population.into(),
        true_positive: counts[0],
        false_negative: counts[1],
        true_negative: counts[2],
        false_positive: counts[3],
    }
}

#[test]
fn compiled_pooled_differential_transport_equals_the_kernel_under_the_same_seed() {
    let sources =
        vec![validation("north", [180, 20, 170, 30]), validation("south", [164, 36, 172, 28])];
    let target = validation("east", [172, 28, 171, 29]);
    for seed in [3_u64, 4] {
        let ctx = ExecutionContext::for_tests(seed);
        let compiled = antecedent::analysis::compiled_measurement_transport::CompiledPooledDifferentialTransport::compile(
            PooledDifferentialTransportRequest::new(sources.clone(), "east", 400, 1000, 4000)
                .with_target_validation(target.clone()),
        )
        .unwrap();
        assert_eq!(compiled.plan_view().route().as_str(), "PooledDifferentialTransport");
        let run = compiled.execute(&ctx).unwrap();
        let direct = transport_pooled_differential_prevalence(
            PooledDifferentialRequest {
                sources: &sources,
                target_validation: Some(&target),
                target_population: "east",
                observed_positive: 400,
                observed_total: 1000,
                draws: 4000,
            },
            &ctx,
        )
        .unwrap();
        assert_eq!(run.correction.prevalence.to_bits(), direct.prevalence.to_bits());
        assert_eq!(run.correction.interval.0.to_bits(), direct.interval.0.to_bits());
        assert_eq!(run.correction.interval.1.to_bits(), direct.interval.1.to_bits());
        assert_eq!(run.correction, direct, "rates, draws and counts");
        assert_eq!(run.correction.calibration, "not_measured");
    }
}

#[test]
fn pooled_validation_count_roles_change_the_compiled_request() {
    let ctx = ExecutionContext::for_tests(3);
    let sources =
        vec![validation("north", [180, 20, 170, 30]), validation("south", [164, 36, 172, 28])];
    let compile = |target| {
        antecedent::analysis::compiled_measurement_transport::CompiledPooledDifferentialTransport::compile(
        PooledDifferentialTransportRequest::new(sources.clone(), "east", 400, 1000, 4000)
            .with_target_validation(target)).unwrap()
    };
    let base = compile(validation("east", [172, 28, 171, 29]));
    let se = compile(validation("east", [152, 48, 171, 29]));
    let sp = compile(validation("east", [172, 28, 151, 49]));
    assert_ne!(base.lowered().identity(), se.lowered().identity());
    assert_ne!(base.lowered().identity(), sp.lowered().identity());
    let b = base.execute(&ctx).unwrap().correction;
    let s = se.execute(&ctx).unwrap().correction;
    let p = sp.execute(&ctx).unwrap().correction;
    assert!(b.sensitivity.target_rate > s.sensitivity.target_rate);
    assert!(b.specificity.target_rate > p.specificity.target_rate);
    assert!(b.prevalence.is_finite() && s.prevalence.is_finite() && p.prevalence.is_finite());
    let bad = compile(validation("east", [0, 0, 171, 29]));
    assert!(bad.execute(&ctx).is_err());
}

// ---- cohort transport (fixture of tests/transported_cohort_facade.rs) ------------------------

mod cohort {
    use antecedent::analysis::cohort_decision::{CohortBinding, CohortColumn};
    use antecedent::analysis::transported_cohort::{
        SelectionShiftDeclaration, transport_cohort_effect_from_result,
    };
    use antecedent::{RefuteSuite, Study};
    use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
    use antecedent_data::TabularData;
    use antecedent_estimate::DrLearner;
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_learn::{LearnerSpec, LinearSpec};

    use super::TransportedCohortRequest;

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(97)
    }

    /// Noiseless `Y(0) = 1 + z`, `Y(1) = 3 + 1.5 z`, so `tau(z) = 2 + 0.5 z` exactly.
    fn fit() -> Vec<u8> {
        let (mut t, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..40 {
            for treatment in [0.0, 1.0] {
                for confounder in [-1.0, 1.0] {
                    t.push(treatment);
                    z.push(confounder);
                    y.push(1.0 + confounder + treatment * (2.0 + 0.5 * confounder));
                }
            }
        }
        let data = TabularData::from_f64_columns([
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ])
        .unwrap();
        let mut graph = Dag::with_variables(3);
        for (from, to) in [(2, 0), (2, 1), (0, 1)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let study = Study::tabular(data.clone())
            .graph(graph)
            .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
            .estimator(
                DrLearner::new()
                    .with_outcome(LearnerSpec::Linear(LinearSpec::default()))
                    .with_folds(4),
            )
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let prepared = study.prepare(&ctx()).unwrap();
        let result = prepared.estimate(&data, &ctx()).unwrap();
        prepared.encode_contracted_result_with_source(&result, &data, "dr-fit", &ctx()).unwrap()
    }

    fn cohort() -> CohortBinding {
        CohortBinding::new(
            "clinic-b-2026-q1",
            "clinic_b",
            (0..3).map(|i| format!("patient-{i}")).collect(),
            vec!["z".into()],
            vec![CohortColumn::Numeric(vec![-1.0, 0.5, 1.0])],
            vec![0.2, 0.3, 0.5],
        )
        .unwrap()
    }

    fn declaration() -> SelectionShiftDeclaration {
        SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z"], &["z"])
    }

    #[test]
    fn compiled_cohort_transport_equals_the_direct_route_and_the_hand_mean() {
        antecedent::evidence_unit!("capability", "structural.transported_cohort_effect");
        let bytes = fit();
        let compiled =
            antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort::compile(
                TransportedCohortRequest::new(
                    bytes.clone(),
                    "clinic_a",
                    cohort(),
                    Some(declaration()),
                ),
            )
            .unwrap();
        assert_eq!(compiled.plan_view().route().as_str(), "TransportedCohortEffect");
        let run = compiled.execute(&ctx()).unwrap();
        let direct = transport_cohort_effect_from_result(
            &bytes,
            None,
            "clinic_a",
            &cohort(),
            Some(&declaration()),
            &ctx(),
        )
        .unwrap();
        assert_eq!(run, direct);
        assert_eq!(run.mean_contrast().to_bits(), direct.mean_contrast().to_bits());
        // 0.2 * 1.5 + 0.3 * 2.25 + 0.5 * 2.5.
        assert!((run.mean_contrast() - 2.225).abs() < 1e-8, "{}", run.mean_contrast());
    }

    #[test]
    fn compiled_cohort_transport_refuses_without_a_declaration() {
        let compiled =
            antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort::compile(
                TransportedCohortRequest::new(fit(), "clinic_a", cohort(), None),
            )
            .unwrap();
        let refusal = compiled.execute(&ctx()).expect_err("no declaration");
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::transported_effect::SHIFT_DECLARATION_REQUIRED
        );
    }
}
