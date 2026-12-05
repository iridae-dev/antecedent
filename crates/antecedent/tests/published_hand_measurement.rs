//! Hand values of three publishers.
//!
//! The finite-discrete contrast is the arm-standardized table. The planner's
//! sample sizes, power and design effects are the published closed forms. The
//! cohort mean is `0.2 * 1.5 + 0.3 * 2.25 + 0.5 * 2.5`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::cohort_decision::FittedEffectModel;
use antecedent::analysis::finite_discrete_contrast;
use antecedent::analysis::planning::compile_planning;
use antecedent::design::{
    PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal, PlanningRequest,
    PlanningResult,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::cohort_decision::{
    CATE_FUNCTIONAL_ID, CohortBinding, CohortColumn, CohortOptions, ContrastDeclaration,
    CovariateShiftDeclaration,
};
use antecedent_io_core::compact_export::{
    CompactExport, ExportInput, ExportSpec, InputSupport, TermSpec,
};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const SUPPLIED: [u64; 8] = [40, 10, 12, 18, 9, 21, 15, 25];
const DRAW_A: [u64; 8] = [30, 12, 12, 16, 10, 20, 14, 26];
const DRAW_B: [u64; 8] = [28, 14, 16, 12, 12, 18, 10, 30];

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    rows: u64,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn hand_contrast(counts: &[u64; 8]) -> (f64, f64) {
    let total = counts.iter().sum::<u64>() as f64;
    let mean = |t: usize| -> f64 {
        (0..2)
            .map(|z| {
                let z_mass = (0..2)
                    .flat_map(|tt| (0..2).map(move |y| (tt, y)))
                    .map(|(tt, y)| counts[tt * 4 + z * 2 + y])
                    .sum::<u64>() as f64
                    / total;
                let cell = |y: usize| counts[t * 4 + z * 2 + y] as f64;
                z_mass * cell(1) / (cell(0) + cell(1))
            })
            .sum()
    };
    (mean(1), mean(0))
}

fn plan(request: &PlanningRequest) -> PlanningResult {
    let ctx = ExecutionContext::for_tests(7);
    let compiled = compile_planning(request, &ctx).expect("planning compiles");
    compiled.execute(&ctx).expect("planning executes").result
}

fn quantity(
    id: &str,
    role: &str,
    units: &str,
    functional: &str,
    regime: &str,
) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: units.into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn cohort_model() -> FittedEffectModel {
    let export = CompactExport::build(ExportSpec {
        response: quantity(
            "y",
            "outcome",
            "mmHg",
            CATE_FUNCTIONAL_ID,
            &ContrastDeclaration::regime_of("t", 1.0, 0.0),
        ),
        inputs: vec![ExportInput {
            quantity: quantity("z", "covariate", "1", "mean", "observed"),
            support: InputSupport::Range { lo: -1.0, hi: 1.0 },
        }],
        terms: vec![TermSpec::Intercept, TermSpec::Linear { quantity: "z".into() }],
        coefficients: vec![2.0, 0.5],
        covariance: vec![0.04, -0.01, -0.01, 0.09],
        mask: vec![],
    })
    .expect("compact model");
    FittedEffectModel::from_compact_export(&export).expect("retained contrast")
}

fn cohort(population: &str) -> CohortBinding {
    CohortBinding::new(
        "clinic-2026-q1",
        population,
        ["r0", "r1", "r2"].map(str::to_owned).to_vec(),
        vec!["z".into()],
        vec![CohortColumn::Numeric(vec![-1.0, 0.5, 1.0])],
        vec![0.2, 0.3, 0.5],
    )
    .expect("cohort")
}

#[doc = "antecedent-measurement-group 2088 once"]
#[doc = "antecedent-measurement-assay capability:static_effect.finite_discrete_contrast_estimate estimate.finite_discrete_contrast.values.1 cov.finite_discrete.not_applicable.frequentist.none.l95.finite_discrete_matches_the_hand_table.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn finite_discrete_matches_the_hand_table() {
    score(
        "static_effect.finite_discrete_contrast_estimate",
        "estimate.finite_discrete_contrast.values.1",
        "finite_discrete_matches_the_hand_table",
        "FiniteDiscrete",
        SUPPLIED.iter().sum(),
        || {
            let ctx = ExecutionContext::for_tests(1);
            let Ok(report) =
                finite_discrete_contrast(SUPPLIED, [(DRAW_A, 0.5), (DRAW_B, 0.5)], &ctx)
            else {
                return (Vec::new(), false);
            };
            let (active, control) = hand_contrast(&SUPPLIED);
            let draws = [DRAW_A, DRAW_B].map(|counts| {
                let (a, c) = hand_contrast(&counts);
                a - c
            });
            let values = vec![
                report.plug_in_effect,
                report.posterior_mean,
                report.posterior_lower,
                report.posterior_upper,
            ];
            let plug_in = active - control;
            let mean = 0.5 * (draws[0] + draws[1]);
            let lower = draws[0].min(draws[1]);
            let upper = draws[0].max(draws[1]);
            let passed = (values[0] - plug_in).abs() < 1e-12
                && (values[1] - mean).abs() < 1e-12
                && (values[2] - lower).abs() < 1e-12
                && (values[3] - upper).abs() < 1e-12;
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2089 once"]
#[doc = "antecedent-measurement-assay capability:planning.experiment_planning design.experiment_planning.values.1 cov.experiment_planning.not_applicable.frequentist.none.l95.planning_matches_the_published_tables.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn planning_matches_the_published_tables() {
    score(
        "planning.experiment_planning",
        "design.experiment_planning.values.1",
        "planning_matches_the_published_tables",
        "ExperimentPlanning",
        128,
        || {
            let size = |effect: f64, design: PlannedDesign| {
                plan(&PlanningRequest::new(
                    design,
                    PlanningAssumptions::continuous(1.0).with_effect(effect),
                    PlanningCriterion::Power { target: 0.8 },
                    PlanningGoal::SampleSize { max_units: 100_000 },
                ))
            };
            let half = size(0.5, PlannedDesign::Complete);
            let large = size(0.8, PlannedDesign::Complete);
            let small = size(0.2, PlannedDesign::Complete);
            let power = plan(&PlanningRequest::new(
                PlannedDesign::Complete,
                PlanningAssumptions::continuous(1.0).with_effect(0.5),
                PlanningCriterion::Power { target: 0.8 },
                PlanningGoal::Evaluate { units: 128 },
            ));
            let binary = plan(&PlanningRequest::new(
                PlannedDesign::Complete,
                PlanningAssumptions::binary(0.5).with_effect(0.1),
                PlanningCriterion::Power { target: 0.8 },
                PlanningGoal::SampleSize { max_units: 100_000 },
            ));
            let equal = plan(&PlanningRequest::new(
                PlannedDesign::Cluster { mean_cluster_size: 20.0, icc: 0.05, cluster_size_cv: 0.0 },
                PlanningAssumptions::continuous(1.0).with_effect(0.5),
                PlanningCriterion::Power { target: 0.8 },
                PlanningGoal::SampleSize { max_units: 10_000 },
            ));
            let unequal = plan(&PlanningRequest::new(
                PlannedDesign::Cluster { mean_cluster_size: 20.0, icc: 0.05, cluster_size_cv: 0.5 },
                PlanningAssumptions::continuous(1.0).with_effect(0.5).with_control_mean(0.0),
                PlanningCriterion::Power { target: 0.8 },
                PlanningGoal::Evaluate { units: 20 },
            ));
            let (Some(equal_effect), Some(unequal_effect)) =
                (equal.analytic.design_effect, unequal.analytic.design_effect)
            else {
                return (Vec::new(), false);
            };
            let values = vec![
                half.units as f64,
                large.units as f64,
                small.units as f64,
                power.analytic.value,
                binary.arm_units[0] as f64,
                equal_effect,
                unequal_effect,
            ];
            // Cohen d = 0.5, 0.8, 0.2 is 64, 26 and 394 per group, tolerance 4.
            // Power at 128 units is about 0.8015. Binary 0.5 vs 0.6 is 385 per group.
            // Design effects are 1.95 and 2.2.
            let passed = (values[0] - 128.0).abs() <= 4.0
                && (values[1] - 52.0).abs() <= 4.0
                && (values[2] - 788.0).abs() <= 4.0
                && (0.795..0.81).contains(&values[3])
                && (384.0..=386.0).contains(&values[4])
                && (values[5] - 1.95).abs() < 1e-12
                && (values[6] - 2.2).abs() < 1e-12
                && half.target_met
                && power.analytic.value >= 0.8;
            (values, passed)
        },
    );
}

fn cohort_values(population: &str, shift: bool) -> Option<Vec<f64>> {
    let model = cohort_model();
    let binding = cohort(population);
    let options = CohortOptions {
        shift: shift.then(|| CovariateShiftDeclaration::new("target", population, &["z"])),
        expected_contrast_regime: None,
    };
    let source =
        model.decision_source(&binding, "mmHg", &options, &ExecutionContext::for_tests(5)).ok()?;
    let mut values = vec![source.mean_contrast()];
    values.extend_from_slice(source.row_contrasts());
    Some(values)
}

#[doc = "antecedent-measurement-group 2090 once"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_mean_contrast cohort_decision.mean_contrast.values.1 cov.cohort_mean.not_applicable.frequentist.none.l95.cohort_mean_matches_the_weighted_rows.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cohort_mean_matches_the_weighted_rows() {
    score(
        "structural.cohort_mean_contrast",
        "cohort_decision.mean_contrast.values.1",
        "cohort_mean_matches_the_weighted_rows",
        "CohortMean",
        3,
        || {
            let Some(values) = cohort_values("target", false) else { return (Vec::new(), false) };
            let expected = [2.225, 1.5, 2.25, 2.5];
            let passed = values.len() == expected.len()
                && values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2091 once"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_declared_shift cohort_decision.declared_shift.values.1 cov.cohort_shift.not_applicable.frequentist.none.l95.cohort_shift_keeps_the_weighted_rows.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cohort_shift_keeps_the_weighted_rows() {
    score(
        "structural.cohort_declared_shift",
        "cohort_decision.declared_shift.values.1",
        "cohort_shift_keeps_the_weighted_rows",
        "CohortShift",
        3,
        || {
            let Some(values) = cohort_values("clinic_b", true) else { return (Vec::new(), false) };
            let expected = [2.225, 1.5, 2.25, 2.5];
            let passed = values.len() == expected.len()
                && values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12);
            (values, passed)
        },
    );
}
