//! Coverage of the T6 empirical-table outer bootstrap against known binary SCMs.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::StudyBuilder;
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
    TargetSampling, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_estimate::{
    EmpiricalTableEstimator, EmpiricalTableOptions, LearnerSpec, LogisticSpec, RegimeSample,
    StatisticalTransportInput,
};
use antecedent_expr::{Assignment, ExactEvaluationLimits};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    CatalogTransportResult, ClassicalTransportQuery, SidLimits, identify_catalog_transport,
    identify_classical_transport,
};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, map_replicates,
    n_sim, stream_seed, unit_uniform,
};

const INTERVAL: &str = "percentile_bootstrap";

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn keyed(test: &'static str, dgp: &'static str) -> CoverageTally {
    CoverageTally::for_record(RecordKey { test, dgp, interval: INTERVAL }, REPORTED_LEVEL)
}

fn construction() -> Construction {
    Construction {
        query: "ClassicalTransport".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.empirical_table_plugin".into(),
        interval_method: INTERVAL.into(),
        se_kind: "percentile".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "target_interventional_mean".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

fn bern(seed: u64, p: f64) -> f64 {
    f64::from(unit_uniform(seed) < p)
}

fn options() -> EmpiricalTableOptions {
    EmpiricalTableOptions::default()
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "intervention levels are small integral literals carried as f64"
)]
fn sample(
    population: &str,
    regime: RegimeId,
    snapshot: &str,
    interventions: Vec<(VariableId, f64)>,
    columns: BTreeMap<VariableId, Vec<Option<f64>>>,
) -> RegimeSample {
    RegimeSample {
        population: Arc::from(population),
        regime,
        snapshot_identity: Arc::from(snapshot),
        interventions: interventions
            .into_iter()
            .map(|(variable, value)| antecedent_expr::InterventionAssignment {
                variable,
                value: Value::Int64(value as i64),
            })
            .collect(),
        columns,
    }
}

fn binary_env(identity: &str, vars: &[u32], selections: &[u32]) -> Environment {
    Environment::try_new(
        identity,
        vars.iter()
            .map(|&i| VariableCoordinate {
                variable: v(i),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>(),
        selections.iter().copied().map(v).collect::<Vec<_>>(),
    )
    .unwrap()
}

fn binding(regime: RegimeId, snapshot: &str) -> RegimeBinding {
    RegimeBinding {
        dataset_identity: None,
        regime,
        snapshot_identity: Arc::from(snapshot),
        schema_names: Arc::from([]),
        sampling: SamplingDesign::Independent,
        weights: None,
        dependence: DependenceGroup::IndependentStudies,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "one interval check per call: functional, input, request, outcome, seed, sample size, tally and truth are the replicate's coordinates"
)]
fn mean_interval(
    diagram: &SelectionDiagram,
    functional: &antecedent_identify::BoundTransportFunctional,
    input: StatisticalTransportInput,
    request: Assignment,
    outcome: VariableId,
    seed: u64,
    n: u64,
    tally: &mut CoverageTally,
    truth: f64,
) {
    let ctx = ExecutionContext::for_tests(seed);
    let estimate = StudyBuilder::statistical_transport(
        diagram.clone(),
        functional.clone(),
        input,
        request,
        ExactEvaluationLimits::default(),
        options(),
        &ctx,
    )
    .and_then(|prepared| prepared.estimate_retained(&ctx));
    match estimate {
        Ok(result) => {
            let estimate = result.estimate();
            let ok = estimate.uncertainty.as_ref().map(|row| row.replicates_ok);
            tally.bind_validation(
                &construction(),
                ScopeFacts {
                    row_count: n,
                    replicates_ok: ok,
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
            let interval = estimate.mean_intervals.as_ref().and_then(|rows| {
                rows.iter().find(|(var, _, _)| *var == outcome).map(|(_, lo, hi)| (*lo, *hi))
            });
            tally.record(interval, truth);
        }
        Err(_) => tally.skip(),
    }
}

fn target_observational_xy()
-> (SelectionDiagram, antecedent_identify::BoundTransportFunctional, Assignment) {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, [v(1)]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(1);
    let antecedent_identify::ClassicalTransportResult::Identified(proof) =
        identify_classical_transport(&diagram, &query, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("identified");
    };
    let catalog = EvidenceCatalog::try_new(
        [binary_env("target", &[0, 1], &[1])],
        [EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [v(0), v(1)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap()],
        [binding(RegimeId::from_raw(0), "obs")],
        Some(TargetSampling::RepresentativeSample),
    )
    .unwrap();
    (
        diagram,
        proof.bind_catalog(&catalog).unwrap(),
        Assignment::from_pairs([(v(0), Value::Int64(1))]),
    )
}

fn xy_sample(n: usize, seed: u64, px: f64, py0: f64, py1: f64, snapshot: &str) -> RegimeSample {
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xi = bern(stream_seed(seed, i as u64), px);
        let yi = bern(stream_seed(seed, 10_000 + i as u64), if xi > 0.5 { py1 } else { py0 });
        x.push(Some(xi));
        y.push(Some(yi));
    }
    sample(
        "target",
        RegimeId::from_raw(0),
        snapshot,
        Vec::new(),
        BTreeMap::from([(v(0), x), (v(1), y)]),
    )
}

#[test]
#[ignore = "verification assertion"]
fn learned_categorical_transport_recovers_the_saturated_logistic_probability() {
    antecedent::evidence_unit!("capability", "structural.statistical_learned_categorical");
    let (diagram, functional, request) = target_observational_xy();
    let table = sample(
        "target",
        RegimeId::from_raw(0),
        "obs",
        Vec::new(),
        BTreeMap::from([
            (v(0), vec![Some(0.0); 4].into_iter().chain(vec![Some(1.0); 4]).collect()),
            (v(1), [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0].into_iter().map(Some).collect()),
        ]),
    );
    let ctx = ExecutionContext::for_tests(7);
    let prepared = StudyBuilder::statistical_transport(
        diagram,
        functional,
        StatisticalTransportInput { supplied: vec![], samples: vec![table] },
        request,
        ExactEvaluationLimits::default(),
        EmpiricalTableOptions {
            estimator: EmpiricalTableEstimator::Learned(LearnerSpec::Logistic(LogisticSpec {
                ridge_lambda: 0.0,
            })),
            bootstrap_replicates: 0,
            ..EmpiricalTableOptions::default()
        },
        &ctx,
    )
    .unwrap();
    let reported = prepared.estimate_retained(&ctx).unwrap().distribution().mean(v(1)).unwrap();
    // A binary predictor with a free intercept has one fitted probability per group.
    // The maximizer for X=1 is the observed proportion, 3 of 4 rows.
    assert!((reported - 0.75).abs() < 1e-6, "{reported}");
}

/// Shared target joint: `P(X=1)=0.5`, `P(Y=1|X)=0.3 + 0.4 X`.
fn xy_shared_joint(n: usize, seed: u64) -> RegimeSample {
    xy_sample(n, seed, 0.5, 0.3, 0.7, "obs")
}

/// Rare-treatment boundary with the same outcome mechanism and `P(X=1)=0.04`.
fn xy_rare_treatment(n: usize, seed: u64) -> RegimeSample {
    xy_sample(n, seed, 0.04, 0.3, 0.7, "obs")
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn shared_factor_target_observational_nominal_coverage() {
    let n = grid_n(200);
    let (diagram, functional, request) = target_observational_xy();
    let mut tally = keyed("shared_factor_target_observational_nominal_coverage", "xy_shared_joint");
    for (rep, input) in map_replicates(n_sim(), |rep| {
        (
            rep,
            StatisticalTransportInput {
                supplied: Vec::new(),
                samples: vec![xy_shared_joint(n, rep.wrapping_mul(1_000_003))],
            },
        )
    }) {
        mean_interval(
            &diagram,
            &functional,
            input,
            request.clone(),
            v(1),
            rep,
            n as u64,
            &mut tally,
            0.7,
        );
    }
    tally.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weak_overlap_near_empty_conditioner_boundary() {
    let n = grid_n(200);
    let (diagram, functional, request) = target_observational_xy();
    let mut tally = keyed("weak_overlap_near_empty_conditioner_boundary", "xy_rare_treatment");
    for (rep, input) in map_replicates(n_sim(), |rep| {
        (
            rep,
            StatisticalTransportInput {
                supplied: Vec::new(),
                samples: vec![xy_rare_treatment(n, rep.wrapping_mul(1_000_019))],
            },
        )
    }) {
        mean_interval(
            &diagram,
            &functional,
            input,
            request.clone(),
            v(1),
            rep,
            n as u64,
            &mut tally,
            0.7,
        );
    }
    tally.emit_named_boundary();
}

fn standardize_functional()
-> (SelectionDiagram, antecedent_identify::BoundTransportFunctional, Assignment) {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, [v(0)]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(2)]),
        treatments: Arc::from([v(1)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(1);
    let catalog = EvidenceCatalog::try_new(
        [binary_env("source", &[0, 1, 2], &[0]), binary_env("target", &[0, 1, 2], &[0])],
        [
            EvidenceRegime::try_new(
                RegimeId::from_raw(0),
                RegimeKind::Experimental,
                EvidenceKind::Available,
                [v(1)],
                [],
                [v(0), v(2)],
                "source",
                DistributionAvailability::Joint,
            )
            .unwrap(),
            EvidenceRegime::try_new(
                RegimeId::from_raw(1),
                RegimeKind::Observational,
                EvidenceKind::Available,
                [],
                [],
                [v(0)],
                "target",
                DistributionAvailability::Joint,
            )
            .unwrap(),
        ],
        [binding(RegimeId::from_raw(0), "trial"), binding(RegimeId::from_raw(1), "covariates")],
        Some(TargetSampling::RepresentativeSample),
    )
    .unwrap();
    let CatalogTransportResult::Identified(bound) =
        identify_catalog_transport(&diagram, &query, &catalog, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("catalog-identified");
    };
    (diagram, *bound, Assignment::from_pairs([(v(1), Value::Int64(1))]))
}

/// `Y | do(X=1), Z ~ Bern(0.25 + 0.4 Z)`, target `P(Z=1)=0.3` ⇒ `E[Y|do(X=1)]=0.37`.
fn standardize_imbalance(n_target: usize, seed: u64) -> StatisticalTransportInput {
    let n_source = (n_target / 4).max(20);
    let mut z_s = Vec::with_capacity(n_source);
    let mut y_s = Vec::with_capacity(n_source);
    for i in 0..n_source {
        let z = bern(stream_seed(seed, i as u64), 0.6);
        let y = bern(stream_seed(seed, 20_000 + i as u64), 0.25 + 0.4 * z);
        z_s.push(Some(z));
        y_s.push(Some(y));
    }
    let mut z_t = Vec::with_capacity(n_target);
    for i in 0..n_target {
        z_t.push(Some(bern(stream_seed(seed, 40_000 + i as u64), 0.3)));
    }
    StatisticalTransportInput {
        supplied: Vec::new(),
        samples: vec![
            sample(
                "source",
                RegimeId::from_raw(0),
                "trial",
                vec![(v(1), 1.0)],
                BTreeMap::from([(v(0), z_s), (v(2), y_s)]),
            ),
            sample(
                "target",
                RegimeId::from_raw(1),
                "covariates",
                Vec::new(),
                BTreeMap::from([(v(0), z_t)]),
            ),
        ],
    }
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn source_target_imbalance_standardize_nominal_coverage() {
    let n = grid_n(400);
    let (diagram, functional, request) = standardize_functional();
    let mut tally =
        keyed("source_target_imbalance_standardize_nominal_coverage", "standardize_imbalance");
    for (rep, input) in
        map_replicates(n_sim(), |rep| (rep, standardize_imbalance(n, rep.wrapping_mul(1_000_037))))
    {
        mean_interval(
            &diagram,
            &functional,
            input,
            request.clone(),
            v(2),
            rep,
            n as u64,
            &mut tally,
            0.37,
        );
    }
    tally.assert();
}

fn frontdoor_functional()
-> (SelectionDiagram, antecedent_identify::BoundTransportFunctional, Assignment) {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, []).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(2)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(1);
    let antecedent_identify::ClassicalTransportResult::Identified(proof) =
        identify_classical_transport(&diagram, &query, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("identified");
    };
    let catalog = EvidenceCatalog::try_new(
        [binary_env("target", &[0, 1, 2], &[])],
        [EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [v(0), v(1), v(2)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap()],
        [binding(RegimeId::from_raw(0), "obs")],
        Some(TargetSampling::RepresentativeSample),
    )
    .unwrap();
    (
        diagram,
        proof.bind_catalog(&catalog).unwrap(),
        Assignment::from_pairs([(v(0), Value::Int64(1))]),
    )
}

fn frontdoor_binary_scm(n: usize, seed: u64) -> RegimeSample {
    let mut x = Vec::with_capacity(n);
    let mut m = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let u = bern(stream_seed(seed, i as u64), 0.4);
        let xi = bern(stream_seed(seed, 50_000 + i as u64), 0.2 + 0.6 * u);
        let mi = bern(stream_seed(seed, 60_000 + i as u64), 0.15 + 0.55 * xi);
        let yi = bern(stream_seed(seed, 70_000 + i as u64), 0.1 + 0.45 * mi + 0.2 * u);
        x.push(Some(xi));
        m.push(Some(mi));
        y.push(Some(yi));
    }
    sample(
        "target",
        RegimeId::from_raw(0),
        "obs",
        Vec::new(),
        BTreeMap::from([(v(0), x), (v(1), m), (v(2), y)]),
    )
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn recursive_frontdoor_nominal_coverage() {
    let n = grid_n(300);
    let (diagram, functional, request) = frontdoor_functional();
    let mut tally = keyed("recursive_frontdoor_nominal_coverage", "frontdoor_binary_scm");
    for (rep, input) in map_replicates(n_sim(), |rep| {
        (
            rep,
            StatisticalTransportInput {
                supplied: Vec::new(),
                samples: vec![frontdoor_binary_scm(n, rep.wrapping_mul(1_000_049))],
            },
        )
    }) {
        mean_interval(
            &diagram,
            &functional,
            input,
            request.clone(),
            v(2),
            rep,
            n as u64,
            &mut tally,
            0.495,
        );
    }
    tally.assert();
}

/// Posterior draws of each Bayesian statistical-transport replicate.
#[cfg(feature = "development")]
const POSTERIOR_DRAWS: u32 = 2048;

/// The equal-tailed posterior interval of `P(Y = 1 | do(X = 1))` in the target from one sample
/// of the shared joint `P(X = 1) = 0.5`, `P(Y = 1 | X) = 0.3 + 0.4 X`; `None` when the route
/// refuses the sample or publishes no interval.
#[cfg(feature = "development")]
fn posterior_mean_interval(
    estimator: EmpiricalTableEstimator,
    n: usize,
    seed: u64,
) -> Option<(f64, f64)> {
    let (diagram, functional, request) = target_observational_xy();
    let ctx = ExecutionContext::for_tests(seed);
    let retained = StudyBuilder::statistical_transport(
        diagram,
        functional,
        StatisticalTransportInput { supplied: Vec::new(), samples: vec![xy_shared_joint(n, seed)] },
        request,
        ExactEvaluationLimits::default(),
        EmpiricalTableOptions {
            estimator,
            posterior_draws: POSTERIOR_DRAWS,
            bootstrap_replicates: 0,
            ..EmpiricalTableOptions::default()
        },
        &ctx,
    )
    .ok()?
    .estimate_retained(&ctx)
    .ok()?;
    retained
        .bayesian_estimate()?
        .mean_intervals
        .iter()
        .find(|(variable, _, _)| *variable == v(1))
        .map(|(_, lower, upper)| (*lower, *upper))
}

/// Repeated-sampling coverage of one Bayesian estimator's posterior interval of the target
/// interventional mean, whose truth is the generating law's `0.7`. A refusal is a skip (a miss).
#[cfg(feature = "development")]
fn score_posterior(
    label: &'static str,
    unit: &'static str,
    estimator: EmpiricalTableEstimator,
    seed_base: u64,
) {
    let n = grid_n(200);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "statistical_posterior_table",
            dgp: "xy_shared_joint",
            interval: "posterior_quantile",
        },
        REPORTED_LEVEL,
    )
    .labelled(label)
    .measures("capability", unit);
    let runs = map_replicates(n_sim(), |rep| {
        posterior_mean_interval(
            estimator,
            n,
            common::measurement::grid_seed(stream_seed(seed_base, rep)),
        )
    });
    for run in runs {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: "ClassicalTransport".into(),
                graph_class: "Admg".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Bayesian".into(),
                estimator: String::new(),
                interval_method: "posterior_quantile".into(),
                se_kind: String::new(),
                dependence: "iid".into(),
                posterior: String::new(),
                functional: String::new(),
                identification: "point".into(),
                reported_level: REPORTED_LEVEL,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: Some(POSTERIOR_DRAWS),
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(interval), 0.7);
    }
    tally.assert();
}

#[cfg(feature = "development")]
#[doc = "antecedent-measurement-group 1969 grid"]
#[doc = "antecedent-measurement-assay capability:structural.statistical_empirical_support_posterior ~ cov.classical_transport.admg.bayesian.posterior_quantile.l95.statistical_posterior_table.v2_validation_not_applicable.empirical_support"]
#[doc = "antecedent-measurement-assay capability:structural.statistical_state_space_posterior ~ cov.classical_transport.admg.bayesian.posterior_quantile.l95.statistical_posterior_table.v2_validation_not_applicable.state_space"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[allow(
    clippy::doc_markdown,
    reason = "The measurement-assay doc attributes carry capability and coverage identifiers, not prose."
)]
fn statistical_posterior_table() {
    score_posterior(
        "empirical_support",
        "structural.statistical_empirical_support_posterior",
        EmpiricalTableEstimator::EmpiricalSupportBayesianBootstrap,
        0x5747_1000,
    );
    score_posterior(
        "state_space",
        "structural.statistical_state_space_posterior",
        EmpiricalTableEstimator::StateSpaceDirichlet,
        0x5747_2000,
    );
}

/// Eight target rows: `P(Y = 1 | X = 1)` is 3/4 by counting (x = 1 on rows 4 to 7, three events).
fn eight_row_target_sample() -> RegimeSample {
    let x: Vec<Option<f64>> = vec![Some(0.0); 4].into_iter().chain(vec![Some(1.0); 4]).collect();
    let y: Vec<Option<f64>> =
        [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0].into_iter().map(Some).collect();
    sample(
        "target",
        RegimeId::from_raw(0),
        "obs",
        Vec::new(),
        BTreeMap::from([(v(0), x), (v(1), y)]),
    )
}

fn hand_group_proportion(estimator: EmpiricalTableEstimator, tolerance: f64) -> f64 {
    let (diagram, functional, request) = target_observational_xy();
    let ctx = ExecutionContext::for_tests(7);
    let reported = StudyBuilder::statistical_transport(
        diagram,
        functional,
        StatisticalTransportInput {
            supplied: Vec::new(),
            samples: vec![eight_row_target_sample()],
        },
        request,
        ExactEvaluationLimits::default(),
        EmpiricalTableOptions {
            estimator,
            bootstrap_replicates: 0,
            ..EmpiricalTableOptions::default()
        },
        &ctx,
    )
    .unwrap()
    .estimate_retained(&ctx)
    .unwrap()
    .distribution()
    .mean(v(1))
    .unwrap();
    assert!((reported - 0.75).abs() < tolerance, "{reported}");
    reported
}

/// plug-in table equals the group proportion 3/4
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_plugin_table_publishes_the_group_proportion() {
    antecedent::evidence_unit!("capability", "structural.statistical_plugin");
    hand_group_proportion(EmpiricalTableEstimator::Plugin, 1e-12);
}

/// saturated logistic equals the group proportion 3/4
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_saturated_logistic_table_publishes_the_group_proportion() {
    antecedent::evidence_unit!("capability", "structural.statistical_learned_categorical");
    // A saturated logistic on four treated rows with three events is the proportion 3/4.
    hand_group_proportion(
        EmpiricalTableEstimator::Learned(LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.0 })),
        1e-6,
    );
}

/// 2000 target rows with 1000 treated, 700 of them with the event: the conjugate posterior of
/// `P(Y = 1 | X = 1)` has mean 0.7 and standard deviation `sqrt(0.7 * 0.3 / 1000)`, so its
/// central 95% interval is `0.7 +- 1.96 * 0.01449` (the Beta tails differ from normal by ~1e-4).
#[cfg(feature = "development")]
fn counted_posterior_interval(estimator: EmpiricalTableEstimator) -> (f64, f64) {
    let (diagram, functional, request) = target_observational_xy();
    let (mut x, mut y): (Vec<Option<f64>>, Vec<Option<f64>>) = (Vec::new(), Vec::new());
    for (treated, events) in [(0.0, 300_usize), (1.0, 700)] {
        for row in 0..1000 {
            x.push(Some(treated));
            y.push(Some(f64::from(row < events)));
        }
    }
    let samples = vec![sample(
        "target",
        RegimeId::from_raw(0),
        "obs",
        Vec::new(),
        BTreeMap::from([(v(0), x), (v(1), y)]),
    )];
    let ctx = ExecutionContext::for_tests(11);
    let retained = StudyBuilder::statistical_transport(
        diagram,
        functional,
        StatisticalTransportInput { supplied: Vec::new(), samples },
        request,
        ExactEvaluationLimits::default(),
        EmpiricalTableOptions {
            estimator,
            posterior_draws: POSTERIOR_DRAWS,
            bootstrap_replicates: 0,
            ..EmpiricalTableOptions::default()
        },
        &ctx,
    )
    .unwrap()
    .estimate_retained(&ctx)
    .unwrap();
    let (_, lower, upper) = *retained
        .bayesian_estimate()
        .expect("the Bayesian estimator publishes a posterior")
        .mean_intervals
        .iter()
        .find(|(variable, _, _)| *variable == v(1))
        .expect("an interval for the outcome");
    (lower, upper)
}

#[cfg(feature = "development")]
fn assert_hand_posterior(estimator: EmpiricalTableEstimator) {
    let (lower, upper) = counted_posterior_interval(estimator);
    let half = 1.96 * (0.7_f64 * 0.3 / 1000.0).sqrt();
    assert!((lower - (0.7 - half)).abs() < 0.006, "{lower} vs {}", 0.7 - half);
    assert!((upper - (0.7 + half)).abs() < 0.006, "{upper} vs {}", 0.7 + half);
}

/// development-gated; 700/1000 events: hand Beta interval 0.7 +- 1.96 sd (tolerance 0.006)
#[cfg(feature = "development")]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_empirical_support_posterior_interval_is_the_hand_conjugate_interval() {
    antecedent::evidence_unit!("capability", "structural.statistical_empirical_support_posterior");
    assert_hand_posterior(EmpiricalTableEstimator::EmpiricalSupportBayesianBootstrap);
}

/// development-gated; hand Beta interval for 700/1000 events (tolerance 0.006)
#[cfg(feature = "development")]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_state_space_posterior_interval_is_the_hand_conjugate_interval() {
    antecedent::evidence_unit!("capability", "structural.statistical_state_space_posterior");
    assert_hand_posterior(EmpiricalTableEstimator::StateSpaceDirichlet);
}
