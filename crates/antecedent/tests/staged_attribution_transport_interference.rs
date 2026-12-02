//! Supported attribution / transport / interference staged cells.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, InferenceMode, InterferenceSpec, RefuteSuite, Study,
    TransportTrialSpec,
};
use antecedent_core::{
    AllocationMethod, AnomalyAttributionQuery, AssignmentDesign, CausalQuery,
    ChangeAttributionQuery, ContinuousDomain, ExposureLevel, ExposureMapping, GridSpec,
    IdentificationStatus, InterferenceFunctional, InterferenceQuery, PopulationSelector,
    ResponseFunctional, ResponseQuery, ShapleyConfig, TransportQuery, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_graph::{Admg, Dag, DenseNodeId};

fn ctx() -> antecedent_core::ExecutionContext {
    antecedent_core::ExecutionContext::for_tests(13)
}

fn two_period_chain() -> (TabularData, Dag) {
    let n = 80usize;
    let xv: Vec<f64> = (0..n).map(|i| (i % 40) as f64 * 0.1).collect();
    let yv: Vec<f64> = (0..n)
        .map(|i| {
            let x = (i % 40) as f64 * 0.1;
            if i < 40 { 1.0 + 2.0 * x } else { 6.0 + 2.0 * x }
        })
        .collect();
    let data = TabularData::from_f64_columns([("x", xv.as_slice()), ("y", yv.as_slice())]).unwrap();
    let mut dag = Dag::with_variables(2);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    (data, dag)
}

fn outlier_chain() -> (TabularData, Dag) {
    let n = 20usize;
    let xv: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let yv: Vec<f64> = (0..n).map(|i| if i + 1 == n { 200.0 } else { 2.0 * i as f64 }).collect();
    let data = TabularData::from_f64_columns([("x", xv.as_slice()), ("y", yv.as_slice())]).unwrap();
    let mut dag = Dag::with_variables(2);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    (data, dag)
}

/// The information-theoretic anomaly score of every row of [`outlier_chain`]'s `y`, from its
/// definition: `-ln P(|Z| >= |y - median| / (1.4826 * MAD))` for a standard normal `Z`, with
/// the median and MAD of the observed `y` (Janzing et al.'s IT score on a robust Gaussian
/// reference; 1.482602218505602 = 1 / Phi^-1(3/4)). `y` is 0, 2, ..., 36 and 200: median 19,
/// MAD 10, scale 14.82602218505602, so the outlier sits at z = 12.2083 and scores
/// `-ln erfc(z / sqrt 2)` = 77.2554. Evaluated in double precision with Python's `math.erfc`,
/// never the code under test.
const OUTLIER_CHAIN_IT_SCORES: [f64; 20] = [
    1.609_400_987_467_032_3,
    1.380_179_068_235_069,
    1.165_826_529_565_166_6,
    0.966_071_077_937_436_9,
    0.780_614_381_563_460_6,
    0.609_129_885_207_573_8,
    0.451_260_627_324_454_4,
    0.306_617_132_947_303_64,
    0.174_775_478_926_320_87,
    0.055_275_653_992_695_54,
    0.055_275_653_992_695_54,
    0.174_775_478_926_320_87,
    0.306_617_132_947_303_64,
    0.451_260_627_324_454_4,
    0.609_129_885_207_573_8,
    0.780_614_381_563_460_6,
    0.966_071_077_937_436_9,
    1.165_826_529_565_166_6,
    1.380_179_068_235_069,
    77.255_365_823_311_12,
];

/// Every published row score equals its definition value. A double-precision Gaussian tail
/// at z near 12 is accurate to a relative 1e-10 or better, which enters `-ln` as an absolute
/// error of the same size; 1e-8 leaves room for the two evaluations' rounding.
fn assert_it_scores(rows: &[usize], scores: &[f64]) {
    assert_eq!(rows.len(), OUTLIER_CHAIN_IT_SCORES.len(), "every row is scored");
    for (row, score) in rows.iter().zip(scores) {
        let want = OUTLIER_CHAIN_IT_SCORES[*row];
        assert!((score - want).abs() <= 1e-8, "row {row}: IT score {score} vs {want}");
    }
}

/// The Bayesian anomaly posterior is the Bayesian bootstrap of the mean IT score: each draw is
/// `sum_i w_i s_i` with `w ~ Dirichlet(1, ..., 1)`, whose mean is the plain mean 4.5322 of the
/// scores above and whose variance is `sum_i (s_i - mean)^2 / (n (n + 1))` = 13.265. The mean
/// of `draws` posterior draws is within four Monte Carlo standard errors of it.
fn assert_bootstrap_mean_score(posterior_mean: f64, draws: usize) {
    let n = OUTLIER_CHAIN_IT_SCORES.len() as f64;
    let mean = OUTLIER_CHAIN_IT_SCORES.iter().sum::<f64>() / n;
    let spread = OUTLIER_CHAIN_IT_SCORES.iter().map(|s| (s - mean).powi(2)).sum::<f64>();
    let mcse = (spread / (n * (n + 1.0)) / draws as f64).sqrt();
    assert!(
        (posterior_mean - mean).abs() <= 4.0 * mcse,
        "posterior mean score {posterior_mean} vs bootstrap mean {mean} (4 MCSE = {})",
        4.0 * mcse
    );
}

/// Independent check previously cited by the claim of matrix
/// `AnomalyAttribution/Dag/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn anomaly_attribution_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_attribution/expected.json"
    ))
    .unwrap();
    let (data, dag) = outlier_chain();
    let query = AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100);
    let study = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::AnomalyAttribution(query))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    assert_eq!(study.support_status(), Some(CellStatus::Supported));
    let prepared = study.prepare(&ctx()).unwrap();
    let result = prepared.estimate(&data, &ctx()).unwrap();
    assert_eq!(result.support_status(), Some(CellStatus::Supported));
    assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    let scores = result.anomaly().expect("anomaly scores");
    let y = scores.iter().find(|s| s.target == VariableId::from_raw(1)).expect("y target");
    let (top_i, top) =
        y.scores.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
    assert_eq!(
        y.rows[top_i],
        usize::try_from(pin["anomaly"]["top_row"].as_u64().unwrap()).unwrap()
    );
    assert!(*top >= pin["anomaly"]["score_min"].as_f64().unwrap(), "top score {top} below pin");
    assert_it_scores(&y.rows, &y.scores);
}

/// Independent check previously cited by the claim of matrix
/// `ChangeAttribution/Dag/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn change_attribution_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_attribution/expected.json"
    ))
    .unwrap();
    let (data, dag) = two_period_chain();
    let query = ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    );
    let study = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::ChangeAttribution(query))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    assert_eq!(study.support_status(), Some(CellStatus::Supported));
    let prepared = study.prepare(&ctx()).unwrap();
    let result = prepared.estimate(&data, &ctx()).unwrap();
    assert_eq!(result.support_status(), Some(CellStatus::Supported));
    assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    let change = result.change_attribution().expect("change attribution");
    let expected = pin["change"]["total_change"].as_f64().unwrap();
    // Mean-difference allocation of an exact planted shift: observed deviation 1.6e-10.
    let tol = pin["change"]["tolerance"].as_f64().unwrap().min(1e-6);
    assert!(
        (change.total_change - expected).abs() <= tol,
        "total_change={} pin={expected}±{tol}",
        change.total_change
    );
    assert!(change.total_change >= pin["change"]["total_change_min"].as_f64().unwrap());
    // Exact mechanism Shapley of the planted y-only intercept shift: the whole change
    // belongs to y and none to the unchanged x (assurance/verification/conformance/attribution grid fixture).
    let grid: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/attribution/distribution_change_grid/expected.json"
    ))
    .unwrap();
    let case = grid["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["id"] == "y_intercept_plus_five")
        .unwrap();
    // Exact Shapley contribution of the planted shift: observed deviation 1.6e-10.
    let grid_tol = grid["comparison"]["sampled_absolute_tolerance"].as_f64().unwrap().min(1e-6);
    let contribution = |variable: u32| {
        change
            .contributions
            .iter()
            .find(|c| c.component.variable() == VariableId::from_raw(variable))
            .map_or(0.0, |c| c.contribution)
    };
    for (name, variable) in [("x", 0), ("y", 1)] {
        let truth = case["component_contributions"][name].as_f64().unwrap();
        assert!(
            (contribution(variable) - truth).abs() <= grid_tol,
            "{name} contribution {} vs exact Shapley {truth}",
            contribution(variable)
        );
    }
}

/// Independent check previously cited by the claim of matrix
/// `AnomalyAttribution/Dag/explicit/Bayesian/none`, matrix
/// `ChangeAttribution/Dag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn bayesian_attribution_shared_row_weight_known_truth() {
    let truth: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_attribution/expected.json"
    ))
    .unwrap();
    let (anomaly_data, anomaly_dag) = outlier_chain();
    let anomaly = Study::tabular(anomaly_data.clone())
        .graph(anomaly_dag)
        .query(CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            100,
        )))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(24)))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx())
        .unwrap()
        .estimate(&anomaly_data, &ctx())
        .unwrap();
    let anomaly_posterior = anomaly.posterior.as_ref().expect("Bayesian anomaly score draws");
    assert_eq!(anomaly_posterior.draws.n_draws, 24);
    assert_eq!(anomaly_posterior.draws.schema.n_quantities(), 1);
    assert!(anomaly_posterior.summaries.mean[0] > 0.0);
    let y_scores = anomaly
        .anomaly()
        .as_ref()
        .unwrap()
        .iter()
        .find(|scores| scores.target == VariableId::from_raw(1))
        .unwrap();
    let top_index = y_scores.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(
        y_scores.rows[top_index],
        usize::try_from(truth["anomaly"]["top_row"].as_u64().unwrap()).unwrap(),
    );
    assert!(y_scores.scores[top_index] >= truth["anomaly"]["score_min"].as_f64().unwrap());
    assert_it_scores(&y_scores.rows, &y_scores.scores);
    assert_bootstrap_mean_score(anomaly_posterior.summaries.mean[0], 24);
    assert!(anomaly.diagnostics.iter().any(|d| d.code.as_ref() == "gcm.attribution.bayesian"));

    let (change_data, change_dag) = two_period_chain();
    let query = ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: 40 },
        PopulationSelector::TimeRange { start: 40, end: 80 },
    )
    .with_allocation(AllocationMethod::Shapley { approximation: ShapleyConfig::exact() });
    let change = Study::tabular(change_data.clone())
        .graph(change_dag)
        .query(CausalQuery::ChangeAttribution(query))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(24)))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx())
        .unwrap()
        .estimate(&change_data, &ctx())
        .unwrap();
    let posterior = change.posterior.as_ref().expect("Bayesian change attribution draws");
    assert_eq!(posterior.draws.n_draws, 24);
    let expected_change = truth["change"]["total_change"].as_f64().unwrap();
    // Observed: total 4.984 (prior shrinkage), carrying component 5.0 + 1e-10, other -0.016.
    let tolerance = truth["change"]["tolerance"].as_f64().unwrap().min(0.05);
    assert!((posterior.summaries.mean[0] - expected_change).abs() < tolerance);
    let component_means: f64 = posterior.summaries.mean[1..].iter().sum();
    assert!((component_means - posterior.summaries.mean[0]).abs() < 1e-6);
    // Planted y-only intercept shift: one component carries the whole change, the other none.
    let mut components = posterior.summaries.mean[1..].to_vec();
    components.sort_by(f64::total_cmp);
    let (last, rest) = components.split_last().unwrap();
    assert!((last - expected_change).abs() < 1e-6, "carrying component {last}");
    assert!(rest.iter().all(|c| c.abs() < tolerance), "uncarrying components {rest:?}");
    assert!(change.diagnostics.iter().any(|d| d.code.as_ref() == "gcm.attribution.bayesian"));
}

/// An accepted structure is attributed exactly as a supplied one: the accepted record is the
/// structure's provenance, not a different graph. Both queries, both inference modes, against the
/// same independently derived truth the supplied-graph cells are held to.
#[test]
fn accepted_dag_attribution_known_truth() {
    let truth: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_attribution/expected.json"
    ))
    .unwrap();
    let top_row = usize::try_from(truth["anomaly"]["top_row"].as_u64().unwrap()).unwrap();
    let expected_change = truth["change"]["total_change"].as_f64().unwrap();
    let anomaly_query = || {
        CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            100,
        ))
    };
    let change_query = || {
        CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(
            VariableId::from_raw(1),
            PopulationSelector::TimeRange { start: 0, end: 40 },
            PopulationSelector::TimeRange { start: 40, end: 80 },
        ))
    };
    let bayesian = || InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(24));

    for inference in [InferenceMode::Frequentist, bayesian()] {
        let (data, dag) = outlier_chain();
        let study = Study::tabular(data.clone())
            .graph(AcceptedGraph::from(dag))
            .query(anomaly_query())
            .inference(inference.clone())
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        assert_eq!(study.support_status(), Some(CellStatus::Supported));
        let result = study.prepare(&ctx()).unwrap().estimate(&data, &ctx()).unwrap();
        assert_eq!(result.support_status(), Some(CellStatus::Supported));
        let scores = result.anomaly().expect("anomaly scores");
        let y = scores.iter().find(|s| s.target == VariableId::from_raw(1)).expect("y target");
        let (top_i, top) = y.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        assert_eq!(y.rows[top_i], top_row);
        assert!(*top >= truth["anomaly"]["score_min"].as_f64().unwrap());
        assert_it_scores(&y.rows, &y.scores);
        assert_eq!(result.posterior.is_some(), matches!(inference, InferenceMode::Bayesian(_)));
        if let Some(posterior) = result.posterior.as_ref() {
            assert_bootstrap_mean_score(posterior.summaries.mean[0], 24);
        }

        let (data, dag) = two_period_chain();
        let study = Study::tabular(data.clone())
            .graph(AcceptedGraph::from(dag))
            .query(change_query())
            .inference(inference.clone())
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        assert_eq!(study.support_status(), Some(CellStatus::Supported));
        let result = study.prepare(&ctx()).unwrap().estimate(&data, &ctx()).unwrap();
        assert_eq!(result.support_status(), Some(CellStatus::Supported));
        let total = result.change_attribution().expect("change attribution").total_change;
        // The frequentist mean-difference allocation of the planted shift is exact to 1.6e-10;
        // the Bayesian row-weight posterior shrinks it by 0.016 (prior), inside the fixture band.
        let tolerance = if matches!(inference, InferenceMode::Frequentist) {
            truth["change"]["tolerance"].as_f64().unwrap().min(1e-6)
        } else {
            truth["change"]["tolerance"].as_f64().unwrap().min(0.05)
        };
        assert!((total - expected_change).abs() <= tolerance, "total_change={total}");
    }
}

/// Independent check previously cited by the claim of matrix
/// `TransportQuery/Admg/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn transport_direct_trial_ipw_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/staged_transport/expected.json"
    ))
    .unwrap();
    let data = TabularData::from_f64_columns([
        ("a", &[1.0, 0.0, 0.0, 0.0][..]),
        ("y", &[3.0, 1.0, 0.0, 0.0][..]),
        ("trial", &[1.0, 1.0, 0.0, 0.0][..]),
        ("s", &[0.5, 0.5, 0.5, 0.5][..]),
        ("e", &[0.5, 0.5, 0.5, 0.5][..]),
    ])
    .unwrap();
    let mut admg = Admg::with_variables(5);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    let query = TransportQuery::new(response, "trial", "target", [VariableId::from_raw(0)]);
    let study = Study::tabular(data.clone())
        .graph(admg)
        .query(CausalQuery::Transport(query))
        .selection_targets(Arc::from([]))
        .transport_trial(TransportTrialSpec {
            trial: VariableId::from_raw(2),
            selection_probability: VariableId::from_raw(3),
            treatment_probability: VariableId::from_raw(4),
        })
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    assert_eq!(study.support_status(), Some(CellStatus::Supported));
    let prepared = study.prepare(&ctx()).unwrap();
    let result = prepared.estimate(&data, &ctx()).unwrap();
    assert_eq!(result.support_status(), Some(CellStatus::Supported));
    assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    assert_eq!(result.identification.status, IdentificationStatus::NonparametricallyIdentified);
    assert_eq!(result.estimand.method.as_ref(), "transport.sid.direct");
    let transported = result.transport().expect("transport estimate");
    let atol = pin["tolerance"].as_f64().unwrap();
    assert!((transported.ipw - pin["ipw"].as_f64().unwrap()).abs() <= atol);
}

/// Independent check previously cited by the claim of matrix
/// `InterferenceQuery/Dag/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn interference_bernoulli_neighbor_count_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/randomized_interference/expected.json"
    ))
    .unwrap();
    let outcomes: Vec<f64> =
        pin["outcomes"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let assignment: Vec<bool> =
        pin["assignment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let units = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let network = NetworkData::try_new(
        units.clone(),
        [NetworkEdge::new(0, 1, 1.0), NetworkEdge::new(1, 0, 1.0)],
    )
    .unwrap();
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    let dag = Dag::with_variables(1);
    let study = Study::tabular(units.clone())
        .graph(dag)
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    assert_eq!(study.support_status(), Some(CellStatus::Supported));
    let prepared = study.prepare(&ctx()).unwrap();
    let result = prepared.estimate(&units, &ctx()).unwrap();
    assert_eq!(result.support_status(), Some(CellStatus::Supported));
    assert_eq!(result.identification.status, IdentificationStatus::NonparametricallyIdentified);
    assert_eq!(result.estimand.method.as_ref(), "interference.design");
    let estimated = result.interference().expect("interference estimate");
    let expected = &pin["expected"];
    let atol = pin["tolerance"]["atol"].as_f64().unwrap();
    assert!(
        (estimated.contrast.horvitz_thompson
            - expected["horvitz_thompson_contrast"].as_f64().unwrap())
        .abs()
            <= atol
    );
    assert!(
        (estimated.contrast.hajek - expected["hajek_contrast"].as_f64().unwrap()).abs() <= atol
    );
    assert!(
        (estimated.contrast.conservative_variance
            - expected["conservative_variance"].as_f64().unwrap())
        .abs()
            <= atol
    );
}

/// Independent check previously cited by the claim of matrix
/// `InterferenceQuery/Dag/explicit/Bayesian/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn bayesian_interference_fixed_network_posterior_matches_known_truth() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/bayesian_interference/expected.json"
    ))
    .unwrap();
    let outcomes: Vec<f64> =
        fixture["outcomes"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let assignment: Vec<bool> =
        fixture["assignment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let edges: Vec<NetworkEdge> = fixture["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| {
            NetworkEdge::new(
                edge[0].as_u64().expect("edge endpoint"),
                edge[1].as_u64().expect("edge endpoint"),
                1.0,
            )
        })
        .collect();
    let units = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let network = NetworkData::try_new(units.clone(), edges).unwrap();
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    let study = Study::tabular(units.clone())
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(20_000)))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    assert_eq!(study.support_status(), Some(CellStatus::Supported));
    let prepared = study.prepare(&ctx()).unwrap();
    let result = prepared.estimate(&units, &ctx()).unwrap();
    assert_eq!(result.support_status(), Some(CellStatus::Supported));
    assert_eq!(
        result.identification.status,
        IdentificationStatus::IdentifiedUnderParametricRestrictions
    );
    assert_eq!(result.estimand.method.as_ref(), "interference.bayesian_gaussian");
    assert!(result.posterior.is_some());
    // The true model is y=2+3*own+4*neighbors, so the finite-network
    // to-minus-from contrast is beta-gamma=-1.
    let expected = fixture["expected_contrast"].as_f64().unwrap();
    let tolerance = fixture["tolerance"].as_f64().unwrap();
    // The fixture band is a declared 0.08; the observed prior-shrinkage deviation is 0.026.
    let tolerance = tolerance.min(0.05);
    assert!((result.estimate().as_effect().unwrap().ate - expected).abs() < tolerance);
    assert!(result.posterior.as_ref().unwrap().assumptions.entries.iter().any(|a| matches!(&a.assumption, antecedent_core::Assumption::ParametricRestriction(p) if p.id.as_ref() == "interference.fixed_network_gaussian_potential_outcomes")));
}
