//! Independent exact points from publishers that return a hand value.
//!
//! Each record names one unit and scores only that unit's published number.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "These fixtures retain behavioral coverage of the public compatibility entry points."
)]
#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::continuous_measurement::{
    ContinuousCorrectionSpec, CorrectionMethod, ErrorLocation, OutcomeLink,
};
use antecedent::analysis::events::{
    EventWindow, HawkesParameters, MarkPrototype, MarkedArrival, MarkedHistory, MarkedParameters,
};
use antecedent::analysis::transport_response_grid::TransportResponseGridRequest;
use antecedent::analysis::transport_supplied_nuisance::TransportResponseGridColumns;
use antecedent::gcm::{PreparedPolicy, fit_gcm_in};
use antecedent::{
    ContinuousErrorInput, EstimatorId, MeasurementAnalysisBinding, MeasurementInput, RefuteSuite,
    Study, StudyBuilder, TransportTrialSpec, tier_diagnostics,
};
use antecedent_core::measurement_model::{
    ArmBinding, ErrorStructure, MeasurementBinding, MeasurementKind, MeasurementModel,
    MeasurementParameters, MeasurementRoute, MeasurementVariable, ParameterEvidence,
    RepresentationVersion,
};
use antecedent_core::{
    AverageEffectQuery, ContinuousDomain, CrossWorldQuery, ExecutionContext, GridSpec,
    Intervention, ResponseFunctional, ResponseQuery, TransportQuery, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::Availability;
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram, TieredBackground, WithinTier};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    rows: u64,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
        query: "ExactPoint".into(),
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

#[doc = "antecedent-measurement-group 2058 once"]
#[doc = "antecedent-measurement-assay capability:design_based.prepared_policy_value gcm.prepared_policy_value.point.1 cov.exact_point.not_applicable.frequentist.none.l95.set_outcome_matches_the_hand_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn set_outcome_matches_the_hand_value() {
    score(
        "design_based.prepared_policy_value",
        "gcm.prepared_policy_value.point.1",
        "set_outcome_matches_the_hand_value",
        600,
        || {
            let price: Vec<f64> =
                (0..600_u32).map(|i| 11.0 + (f64::from((i * 37) % 101) - 50.0) * 0.04).collect();
            let demand: Vec<f64> = (0..600_u32)
                .zip(&price)
                .map(|(i, p)| 50.0 - 0.8 * p + (f64::from((i * 13) % 23) - 11.0) * 0.05)
                .collect();
            let data = TabularData::from_f64_columns([
                ("price", price.as_slice()),
                ("demand", demand.as_slice()),
            ])
            .unwrap();
            let mut graph = Dag::with_variables(2);
            graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
            let fitted =
                fit_gcm_in(graph, &data, &antecedent_core::ExecutionContext::for_tests(0)).unwrap();
            let price = VariableId::from_raw(0);
            let prepared = PreparedPolicy::prepare(
                &fitted.model,
                vec![Intervention::set(price, Value::f64(3.5))],
            )
            .unwrap();
            let result =
                prepared.value(&fitted.model, price, 8, &ExecutionContext::for_tests(9)).unwrap();
            // The set variable alone never reaches the fitted mechanism, so the published mean
            // is also scored on the downstream outcome: under `do(price = 10)`, inside the
            // observed price range, the generating law gives `E[demand] = 50 - 0.8 * 10 = 42`
            // (the deterministic noise pattern has mean zero over the 600 rows). The
            // observational mean `50 - 0.8 * 11 = 41.2` misses it by more than the tolerance.
            let demand = VariableId::from_raw(1);
            let downstream = PreparedPolicy::prepare(
                &fitted.model,
                vec![Intervention::set(price, Value::f64(10.0))],
            )
            .unwrap()
            .value(&fitted.model, demand, 2_000, &ExecutionContext::for_tests(9))
            .unwrap();
            let passed = (result.policy_mean - 3.5).abs() < f64::EPSILON
                && result.policy_simulation_stderr < f64::EPSILON
                && (downstream.policy_mean - 42.0).abs() <= 0.25;
            (
                vec![
                    result.policy_mean,
                    result.policy_simulation_stderr,
                    downstream.policy_mean,
                    downstream.policy_simulation_stderr,
                ],
                passed,
            )
        },
    );
}

fn measurement_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "facade-continuous".into(),
        route: MeasurementRoute::ClassicalContinuousError,
        indicator: MeasurementVariable {
            id: "schema:indicator".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "unit".into(),
        },
        construct: MeasurementVariable {
            id: "construct:latent".into(),
            kind: MeasurementKind::LatentScientific,
            units: "unit".into(),
        },
        binding: MeasurementBinding {
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::ClassicalError {
            error_variance: 0.25,
            error_variance_standard_error: 0.0,
            min_reliability: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::Declared { declarer: "test".into() },
    }
}

#[doc = "antecedent-measurement-group 2059 once"]
#[doc = "antecedent-measurement-assay capability:design_based.continuous_outcome_error measurement.continuous_outcome_error.point.1 cov.exact_point.not_applicable.frequentist.none.l95.outcome_slope_matches_the_hand_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn outcome_slope_matches_the_hand_value() {
    score(
        "design_based.continuous_outcome_error",
        "measurement.continuous_outcome_error.point.1",
        "outcome_slope_matches_the_hand_value",
        4,
        || {
            let outcome = [0.0, 2.0, 5.0, 5.0];
            let treatment = [0.0, 1.0, 2.0, 3.0];
            let ctx = ExecutionContext::for_tests(1);
            let input = MeasurementInput::ClassicalLinear {
                outcome: outcome.to_vec(),
                regressor: treatment.to_vec(),
                covariates: Vec::new(),
                covariate_count: 0,
                replicate_counts: None,
            };
            let binding = MeasurementAnalysisBinding {
                construct_id: "construct:latent".into(),
                population_id: "cohort".into(),
                regime_id: "observational".into(),
                arm_id: None,
                representation: RepresentationVersion {
                    coordinate_system_id: "scalar".into(),
                    version: 1,
                },
                representation_mapping: None,
                assumed_structure: ErrorStructure::NonDifferential,
            };
            let study =
                StudyBuilder::measurement_model(measurement_model(), binding, input, None, &ctx)
                    .unwrap();
            let request = ContinuousErrorInput {
                outcome: outcome.to_vec(),
                regressor: treatment.to_vec(),
                covariates: Vec::new(),
                covariate_count: 0,
                replicate_values: None,
                replicate_counts: None,
                spec: ContinuousCorrectionSpec {
                    location: ErrorLocation::Outcome,
                    link: OutcomeLink::Identity,
                    method: CorrectionMethod::RegressionCalibration,
                    bootstrap_replicates: 50,
                    seed: 31,
                },
            };
            let estimate = study.estimate_continuous(request, &ctx).unwrap();
            let point = estimate.point();
            (vec![point], (point - 1.8).abs() < 1e-12)
        },
    );
}

#[doc = "antecedent-measurement-group 2060 once"]
#[doc = "antecedent-measurement-assay capability:structural.cross_world_edge_contrast counterfactual.dag_edge_effect.point.1 cov.exact_point.not_applicable.frequentist.none.l95.edge_effect_matches_the_structural_truth.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn edge_effect_matches_the_structural_truth() {
    score(
        "structural.cross_world_edge_contrast",
        "counterfactual.dag_edge_effect.point.1",
        "edge_effect_matches_the_structural_truth",
        400,
        || {
            let n = 400usize;
            let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
            let m: Vec<f64> =
                x.iter().enumerate().map(|(i, x)| 0.8 * x + (i as f64 * 0.91).cos()).collect();
            let y: Vec<f64> = x.iter().zip(&m).map(|(x, m)| 1.7 * x + 4.0 * m).collect();
            let edges = [(0u32, 1u32), (0, 2), (1, 2)];
            let v = VariableId::from_raw;
            let all = edges.map(|(a, b)| (v(a), v(b)));
            let data = TabularData::from_f64_columns([
                ("x", x.as_slice()),
                ("m", m.as_slice()),
                ("y", y.as_slice()),
            ])
            .unwrap();
            let mut graph = Dag::with_variables(3);
            for (a, b) in edges {
                graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
            }
            let mut values = Vec::new();
            let passed = (0u32..8).all(|mask| {
                let chosen: Vec<_> = all
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| (mask >> k) & 1 == 1)
                    .map(|(_, edge)| *edge)
                    .collect();
                let truth = 1.7 * 3.0 * f64::from(u8::from(chosen.contains(&all[1])))
                    + 4.0
                        * 0.8
                        * 3.0
                        * f64::from(u8::from(chosen.contains(&all[0]) && chosen.contains(&all[2])));
                let query =
                    CrossWorldQuery::path_specific(v(0), v(2), -1.0, 2.0, &all, &chosen).unwrap();
                let evaluated = antecedent::cross_world::evaluate_cross_world_effect(
                    graph.clone(),
                    &data,
                    &query,
                    antecedent::cross_world::CrossWorldOptions::default(),
                    &ExecutionContext::for_tests(1),
                )
                .unwrap()
                .point;
                values.push(evaluated);
                (evaluated - truth).abs() < 0.1
            });
            (values, passed)
        },
    );
}

fn grid_request() -> TransportResponseGridRequest {
    let mut admg = Admg::with_variables(9);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(admg, Vec::new()).unwrap();
    let id = VariableId::from_raw;
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: id(1),
        treatment: ContinuousDomain::new(id(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
    });
    TransportResponseGridRequest::new(
        diagram,
        TransportQuery::new(response, "trial", "target", [id(0)]),
        TabularData::from_f64_columns([
            ("a", [0.0, 1.0, 0.0, 1.0].as_slice()),
            ("y", [2.0, 4.0, 0.0, 0.0].as_slice()),
            ("trial", [1.0, 1.0, 0.0, 0.0].as_slice()),
            ("s", [0.5, 0.25, 0.5, 0.5].as_slice()),
            ("m", [1.5, 3.0, 0.0, 0.0].as_slice()),
            ("m0", [0.0, 0.0, 1.0, 2.0].as_slice()),
            ("m1", [0.0, 0.0, 3.0, 5.0].as_slice()),
            ("w0", [1.0, 0.5, 0.0, 0.0].as_slice()),
            ("w1", [0.25, 2.0, 0.0, 0.0].as_slice()),
        ])
        .unwrap(),
        TransportTrialSpec {
            trial: id(2),
            selection_probability: id(3),
            treatment_probability: id(3),
        },
        TransportResponseGridColumns::new(id(4), vec![id(5), id(6)], vec![id(7), id(8)]),
    )
}

#[doc = "antecedent-measurement-group 2061 once"]
#[doc = "antecedent-measurement-assay capability:structural.transport_response_grid transport.augmented_response_grid.point.1 cov.exact_point.not_applicable.frequentist.none.l95.response_grid_matches_the_hand_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn response_grid_matches_the_hand_means() {
    score(
        "structural.transport_response_grid",
        "transport.augmented_response_grid.point.1",
        "response_grid_matches_the_hand_means",
        4,
        || {
            let ctx = ExecutionContext::for_tests(7);
            let compiled = Study::compile_transport_response_grid(grid_request(), &ctx).unwrap();
            let run = compiled.execute(&ctx).unwrap();
            let passed = run.estimate.mean[0].to_bits() == 2.5_f64.to_bits()
                && run.estimate.mean[1].to_bits() == 7.0625_f64.to_bits();
            (run.estimate.mean.to_vec(), passed)
        },
    );
}

fn codetermined_data() -> TabularData {
    let mut rows = Vec::new();
    for u in [-1.0, 0.0, 1.0] {
        for (index, z) in [-1.0, 0.0, 1.0].into_iter().enumerate() {
            for _ in 0..20 {
                rows.push((z, u, 0.0));
            }
            for _ in 0..10 * (index + 1) {
                rows.push((z, u, 1.0));
            }
        }
    }
    let n = rows.len();
    let rows: Vec<(f64, f64, f64)> = (0..n).map(|i| rows[(i * 7) % n]).collect();
    let z: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let u: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let t: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let y: Vec<f64> = rows.iter().map(|r| 2.0 * r.2 + r.0 - 0.5 * r.1).collect();
    TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("u", u.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

#[doc = "antecedent-measurement-group 2062 once"]
#[doc = "antecedent-measurement-assay capability:static_effect.tier_diagnostics_reading estimate.tier_diagnostics.point.1 cov.exact_point.not_applicable.frequentist.none.l95.tier_evalue_matches_the_hand_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn tier_evalue_matches_the_hand_value() {
    score(
        "static_effect.tier_diagnostics_reading",
        "estimate.tier_diagnostics.point.1",
        "tier_evalue_matches_the_hand_value",
        360,
        || {
            let data = codetermined_data();
            let ctx = ExecutionContext::for_tests(41);
            let background = TieredBackground::from_named(
                data.schema(),
                &[vec!["z", "u"], vec!["t"], vec!["y"]],
                WithinTier::CoDetermined,
            )
            .unwrap();
            let (treatment, outcome) = {
                let schema = data.schema();
                (schema.id_of("t").unwrap(), schema.id_of("y").unwrap())
            };
            let result = Study::tabular(data)
                .tiered_background(background)
                .unwrap()
                .query(AverageEffectQuery::binary_ate(treatment, outcome))
                .estimator(EstimatorId::Aipw)
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ctx)
                .unwrap();
            let diagnostics = tier_diagnostics(&result, &ctx).unwrap();
            let sd = (770.0_f64 / 359.0).sqrt();
            let risk_ratio = (0.91 * 2.0 / sd).exp();
            let expected = risk_ratio + (risk_ratio * (risk_ratio - 1.0)).sqrt();
            let Availability::Available(point) = &diagnostics.evalue.point else {
                return (Vec::new(), false);
            };
            let passed = (point.value - expected).abs() <= 1e-8 * expected;
            (vec![point.value], passed)
        },
    );
}

fn direct_log_likelihood() -> f64 {
    let arrivals: [(f64, usize); 7] =
        [(0.3, 0), (0.9, 1), (1.4, 0), (2.2, 1), (2.25, 0), (3.1, 1), (3.7, 0)];
    let baseline = [0.5, 0.8];
    let branching = [[0.2, 0.1], [0.3, 0.25]];
    let decay = [1.5, 0.7];
    let end = 4.0;
    let mut total = 0.0;
    for (i, &(time, kind)) in arrivals.iter().enumerate() {
        let mut intensity = baseline[kind];
        for &(earlier, source) in &arrivals[..i] {
            intensity +=
                branching[kind][source] * decay[source] * (-decay[source] * (time - earlier)).exp();
        }
        total += intensity.ln();
    }
    for target in 0..2 {
        total -= baseline[target] * end;
        for &(time, source) in &arrivals {
            total -= branching[target][source] * (1.0 - (-decay[source] * (end - time)).exp());
        }
    }
    total
}

#[doc = "antecedent-measurement-group 2063 once"]
#[doc = "antecedent-measurement-assay capability:structural.marked_event_process forecast.marked_event_process.point.1 cov.exact_point.not_applicable.frequentist.none.l95.marked_likelihood_matches_the_direct_sum.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn marked_likelihood_matches_the_direct_sum() {
    score(
        "structural.marked_event_process",
        "forecast.marked_event_process.point.1",
        "marked_likelihood_matches_the_direct_sum",
        7,
        || {
            let ctx = ExecutionContext::for_tests(0);
            let one_hot = |k: usize| MarkPrototype {
                source: (0..2).map(|j| f64::from(u8::from(j == k))).collect(),
                target: (0..2).map(|j| f64::from(u8::from(j == k))).collect(),
                mass: 1.0,
            };
            let arrivals = [(0.3, 0), (0.9, 1), (1.4, 0), (2.2, 1), (2.25, 0), (3.1, 1), (3.7, 0)];
            let marked = MarkedHistory {
                time_unit: "hour".into(),
                origin: "origin".into(),
                source: "log".into(),
                empty_origin: 0.0,
                window: EventWindow { start: 0.0, end: 4.0 },
                left: vec![],
                events: arrivals
                    .iter()
                    .map(|&(time, kind)| MarkedArrival { time, prototype: kind })
                    .collect(),
                prototypes: vec![one_hot(0), one_hot(1)],
            };
            let parameters = MarkedParameters {
                baseline: vec![0.5, 0.8],
                excitation: vec![0.2, 0.1, 0.3, 0.25],
                decay: vec![1.5, 0.7],
            };
            let value = Study::prepare_marked_likelihood(marked, parameters, &ctx)
                .unwrap()
                .execute(&ctx)
                .unwrap();
            (vec![value], (value - direct_log_likelihood()).abs() < 1e-9)
        },
    );
}

#[doc = "antecedent-measurement-group 2064 once"]
#[doc = "antecedent-measurement-assay capability:structural.hawkes_excitation forecast.hawkes_excitation.point.1 cov.exact_point.not_applicable.frequentist.none.l95.offspring_matches_the_closed_form.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn offspring_matches_the_closed_form() {
    score(
        "structural.hawkes_excitation",
        "forecast.hawkes_excitation.point.1",
        "offspring_matches_the_closed_form",
        1,
        || {
            let ctx = ExecutionContext::for_tests(0);
            let (alpha, beta, horizon) = (0.4_f64, 1.0_f64, 2.0_f64);
            let offspring = Study::prepare_excitation_offspring(
                HawkesParameters { baseline: vec![0.5], branching: vec![alpha], decay: vec![beta] },
                0,
                horizon,
                &ctx,
            )
            .unwrap()
            .execute(&ctx)
            .unwrap();
            let direct = alpha * (1.0 - (-beta * horizon).exp());
            let lifetime = alpha / (1.0 - alpha);
            let within = lifetime * (1.0 - (-beta * (1.0 - alpha) * horizon).exp());
            let passed = (offspring.direct[0] - direct).abs() < 1e-12
                && (offspring.lifetime_direct[0] - alpha).abs() < 1e-12
                && (offspring.lifetime_descendants[0] - lifetime).abs() < 1e-9
                && (offspring.horizon_descendants[0] - within).abs() < 1e-6;
            (
                vec![
                    offspring.direct[0],
                    offspring.lifetime_direct[0],
                    offspring.lifetime_descendants[0],
                    offspring.horizon_descendants[0],
                ],
                passed,
            )
        },
    );
}
