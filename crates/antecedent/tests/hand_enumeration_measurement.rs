//! Independent enumerations.
//!
//! Each publisher returns one hand value: the contrast means, the path spread,
//! the conjugate transport posterior, or the inverse-odds mean. Each record
//! scores only its publisher.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::cross_world_execution::{
    ExogenousInference, ExogenousVariable, FactualUnit, FiniteExecutionRequest, FiniteQuantity,
    FiniteScm, FiniteVariable, FiniteWorld, NoiseCoupling, UnitSampling, WorldAtom,
};
use antecedent::analysis::joint_transport_effect_decision::{
    JointTransportEffectDecisionRequest, compile_joint_transport_effect_decision,
};
use antecedent::analysis::trial_ipw_transport_decision::{
    TrialIpwRows, TrialIpwTransportDecisionRequest, compile_trial_ipw_transport_decision,
};
use antecedent::gcm::counterfactual_contrasts;
use antecedent_contract::RequestedReading;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, Intervention, ResponseFunctional, ResponseQuery,
    TransportQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions,
    PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData, TransportGraphClass,
    VaryingBlock,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram};
use antecedent_model::{CompiledCausalModel, CompiledMechanismStore, MechanismSlot};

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

fn close(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() < tol
}

#[doc = "antecedent-measurement-group 2065 once"]
#[doc = "antecedent-measurement-assay capability:structural.gcm_contrast_set counterfactual.gcm_contrast_set.point.1 cov.exact_point.not_applicable.frequentist.none.l95.contrast_means_match_the_hand_worlds.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn contrast_means_match_the_hand_worlds() {
    score(
        "structural.gcm_contrast_set",
        "counterfactual.gcm_contrast_set.point.1",
        "contrast_means_match_the_hand_worlds",
        3,
        || {
            let mut graph = Dag::with_variables(4);
            for (from, to) in [(0u32, 2), (1, 2), (0, 3), (1, 3)] {
                graph
                    .insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to))
                    .unwrap();
            }
            let linear = |intercept, coeffs: &[f64]| MechanismSlot::LinearGaussian {
                intercept,
                coeffs: Arc::from(coeffs),
                sigma: 1.0,
            };
            let model = CompiledCausalModel::compile(graph).unwrap().with_mechanisms(
                CompiledMechanismStore {
                    slots: Arc::from([
                        linear(0.0, &[]),
                        linear(0.0, &[]),
                        linear(1.0, &[2.0, 3.0]),
                        linear(-2.0, &[-1.0, 4.0]),
                    ]),
                },
            );
            let x1 = [1.0, -2.0, 3.0];
            let x2 = [0.0, 1.0, -1.0];
            let u1 = [0.25, -1.0, 2.0];
            let u2 = [-0.5, 3.0, 1.0];
            let y1 = std::array::from_fn::<_, 3, _>(|i| 1.0 + 2.0 * x1[i] + 3.0 * x2[i] + u1[i]);
            let y2 = std::array::from_fn::<_, 3, _>(|i| -2.0 - x1[i] + 4.0 * x2[i] + u2[i]);
            let factual = TabularData::from_f64_columns([
                ("x1", x1.as_slice()),
                ("x2", x2.as_slice()),
                ("y1", y1.as_slice()),
                ("y2", y2.as_slice()),
            ])
            .unwrap();
            let set = |variable, level| {
                Intervention::set(VariableId::from_raw(variable), Value::f64(level))
            };
            let result = counterfactual_contrasts(
                model,
                &factual,
                &[VariableId::from_raw(3), VariableId::from_raw(2)],
                (&[set(0, 2.0), set(1, 2.0)], &[set(0, -1.0), set(1, 1.0)]),
                &ExecutionContext::for_tests(31),
            )
            .unwrap();
            // y2 active-control is 4 - 3 = 1; y1 is 11 - 2 = 9. The noise cancels.
            let passed = result.contrasts.len() == 2
                && result.contrasts[0].unit_effects.len() == 3
                && result.contrasts[0]
                    .unit_effects
                    .iter()
                    .all(|&effect| antecedent_test_support::bits_eq(effect, 1.0))
                && result.contrasts[1].unit_effects.len() == 3
                && result.contrasts[1]
                    .unit_effects
                    .iter()
                    .all(|&effect| antecedent_test_support::bits_eq(effect, 9.0))
                && antecedent_test_support::bits_eq(result.contrasts[0].mean_ite, 1.0)
                && antecedent_test_support::bits_eq(result.contrasts[1].mean_ite, 9.0);
            let mut values = result.contrasts[0].unit_effects.to_vec();
            values.extend(result.contrasts[1].unit_effects.iter().copied());
            values.push(result.contrasts[0].mean_ite);
            values.push(result.contrasts[1].mean_ite);
            (values, passed)
        },
    );
}

fn finite_scm() -> FiniteScm {
    FiniteScm {
        population: "pop-a".to_owned(),
        history: "regime-1".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.6, 0.4] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: vec![0.2, 0.5, 0.1, 0.2] },
        ],
        variables: vec![
            FiniteVariable {
                name: "x".to_owned(),
                levels: 2,
                parents: vec![],
                exogenous: 0,
                table: vec![0, 1],
            },
            FiniteVariable {
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0],
                exogenous: 1,
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
        ],
    }
}

#[doc = "antecedent-measurement-group 2066 once"]
#[doc = "antecedent-measurement-assay capability:temporal.cross_world_whole_path_spread cross_world_execution.whole_path_spread.point.1 cov.exact_point.not_applicable.frequentist.none.l95.path_spread_matches_the_enumerated_mean.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn path_spread_matches_the_enumerated_mean() {
    score(
        "temporal.cross_world_whole_path_spread",
        "cross_world_execution.whole_path_spread.point.1",
        "path_spread_matches_the_enumerated_mean",
        3,
        || {
            let scm = finite_scm();
            let request = FiniteExecutionRequest {
                evidence_history: scm.history.clone(),
                scm,
                units: vec![
                    FactualUnit { unit: "case".into(), observed: vec![(0, 1), (1, 1)] },
                    FactualUnit { unit: "clean".into(), observed: vec![(0, 0), (1, 0)] },
                    FactualUnit { unit: "open".into(), observed: vec![] },
                ],
                worlds: vec![
                    FiniteWorld { name: "x0".into(), interventions: vec![(0, 0)], routes: vec![] },
                    FiniteWorld { name: "x1".into(), interventions: vec![(0, 1)], routes: vec![] },
                ],
                quantity: FiniteQuantity::Probability(WorldAtom {
                    world: 0,
                    variable: 1,
                    level: 0,
                }),
                coupling: NoiseCoupling::SharedAbducedExogenous,
                exogenous: ExogenousInference::ExactEnumeration,
                target_population: None,
                reading: RequestedReading::Point,
            };
            let ctx = ExecutionContext::for_tests(11);
            let sealed = Study::compile_cross_world_execution((&request).into(), &ctx)
                .unwrap()
                .seal(&ctx)
                .unwrap();
            let account =
                sealed.whole_path_uncertainty(UnitSampling::IndependentSample, &ctx).unwrap();
            let spread = account.uncertainty();
            let sampling = spread.unit_mean_sampling_variance.unwrap();
            let passed = close(spread.value, 169.0 / 210.0, 1e-12)
                && close(spread.realized_mean_predictive_variance, 2029.0 / 44100.0, 1e-12)
                && close(sampling, 2526.0 / 264_600.0, 1e-12);
            (vec![spread.value, spread.realized_mean_predictive_variance, sampling], passed)
        },
    );
}

const TRANSPORT_ROWS: usize = 40;
const TRANSPORT_NOISE: f64 = 0.1;
const TRANSPORT_PRIOR: f64 = 10.0;
const TRANSPORT_DRAWS: usize = 1024;

fn transport_posterior(base: f64, effect: f64) -> ([f64; 2], [f64; 4]) {
    let treated = (TRANSPORT_ROWS / 2) as f64;
    let total = TRANSPORT_ROWS as f64;
    let sum_treated = treated * (base + effect);
    let sum_all = sum_treated + (total - treated) * base;
    let weight = 1.0 / TRANSPORT_NOISE;
    let a = weight * treated + 1.0 / TRANSPORT_PRIOR;
    let b = weight * treated;
    let d = weight * total + 1.0 / TRANSPORT_PRIOR;
    let moment = [weight * sum_treated, weight * sum_all];
    let det = a * d - b * b;
    let covariance = [d / det, -b / det, -b / det, a / det];
    let mean = [
        covariance[0] * moment[0] + covariance[1] * moment[1],
        covariance[2] * moment[0] + covariance[3] * moment[1],
    ];
    (mean, covariance)
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
fn transport_request(base: f64, effect: f64) -> JointTransportEffectDecisionRequest {
    let treatment = VariableId::from_raw(0);
    let outcome = VariableId::from_raw(2);
    let mut graph = Admg::with_variables(3);
    graph
        .insert_directed(
            graph.dense_of_static(treatment).unwrap(),
            graph.dense_of_static(outcome).unwrap(),
        )
        .unwrap();
    let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome,
            treatment: ContinuousDomain::new(treatment, GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "target",
        [treatment],
    );
    let coordinate = ScientificQuantity {
        variable_id: "2".into(),
        variable_name: "outcome effect".into(),
        role: QuantityRole::Outcome,
        units: "score".into(),
        population_id: "target".into(),
        regime_id: "do(0=1)-do(0=0)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    };
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "treat".into(),
                kind: ActionKind::External,
                inputs: vec![coordinate.clone()],
                utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(1.0)),
            },
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::External,
                inputs: vec![coordinate.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    JointTransportEffectDecisionRequest {
        diagram,
        query,
        model: JointTransportModel {
            graph: TransportGraphClass::FixedDag,
            features: Vec::new(),
            varying: VaryingBlock::Intercept,
            sharing: SourceSharing::IndependentVaryingBlocks,
            dependence: SourceDependence::IndependentSamples,
            priors: JointPriors {
                invariant: GaussianPrior::isotropic(
                    1,
                    0.0,
                    TRANSPORT_PRIOR,
                    PriorProvenance::Declared,
                ),
                varying: GaussianPrior::isotropic(
                    1,
                    0.0,
                    TRANSPORT_PRIOR,
                    PriorProvenance::Declared,
                ),
            },
            max_unsupported_mass: 0.0,
            conflict_z_threshold: 3.0,
        },
        sources: vec![SourceData {
            id: "trial-a".into(),
            identity: DataIdentity {
                snapshot_digest: "trial-snapshot".into(),
                datum_ids: (0..TRANSPORT_ROWS).map(|i| format!("trial-{i}")).collect(),
            },
            treatment: (0..TRANSPORT_ROWS).map(|i| i % 2 == 0).collect(),
            outcome: (0..TRANSPORT_ROWS)
                .map(|i| base + if i % 2 == 0 { effect } else { 0.0 })
                .collect(),
            covariates: Vec::new(),
            noise_variance: TRANSPORT_NOISE,
        }],
        target: TargetData {
            identity: DataIdentity {
                snapshot_digest: "target-snapshot".into(),
                datum_ids: (0..TRANSPORT_ROWS).map(|i| format!("target-{i}")).collect(),
            },
            rows: TRANSPORT_ROWS,
            covariates: Vec::new(),
        },
        options: JointTransportOptions { draws: TRANSPORT_DRAWS, seed: 91 },
        quantity: coordinate,
        decision,
    }
}

#[doc = "antecedent-measurement-group 2067 once"]
#[doc = "antecedent-measurement-assay capability:structural.joint_transport_effect_decision transport.joint_transport_decision.point.1 cov.exact_point.not_applicable.frequentist.none.l95.transport_posterior_matches_the_conjugate.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn transport_posterior_matches_the_conjugate() {
    score(
        "structural.joint_transport_effect_decision",
        "transport.joint_transport_decision.point.1",
        "transport_posterior_matches_the_conjugate",
        TRANSPORT_ROWS as u64,
        || {
            let mut values = Vec::new();
            let passed = [(3.0, 2.0), (30.0, 2.0), (3.0, 0.5)].into_iter().all(|(base, effect)| {
                let (mean, covariance) = transport_posterior(base, effect);
                let result =
                    compile_joint_transport_effect_decision(transport_request(base, effect))
                        .unwrap()
                        .execute(&ExecutionContext::for_tests(91))
                        .unwrap();
                let fit = &result.fit;
                values.extend(fit.posterior_mean.iter().copied());
                values.extend(fit.posterior_covariance.iter().copied());
                values.push(fit.target_effect_mean);
                values.push(fit.target_effect_variance);
                fit.posterior_mean.iter().zip(mean).all(|(got, want)| close(*got, want, 1e-9))
                    && fit
                        .posterior_covariance
                        .iter()
                        .zip(covariance)
                        .all(|(got, want)| close(*got, want, 1e-9))
                    && close(fit.target_effect_mean, mean[0], 1e-9)
                    && close(fit.target_effect_variance, covariance[0], 1e-9)
                    && result.decision.decision.verdict
                        == Verdict::UniquelyOptimal(
                            (if effect > 1.0 { "treat" } else { "hold" }).into(),
                        )
            });
            (values, passed)
        },
    );
}

const IPW_TRIAL: usize = 40;
const IPW_TARGET: usize = 40;
const IPW_DRAWS: usize = 20_000;
const IPW_SELECTION: f64 = 0.25;
const IPW_ASSIGNMENT: f64 = 0.4;

fn ipw_request(outcomes: Vec<f64>, cost: f64) -> TrialIpwTransportDecisionRequest {
    let treatment = VariableId::from_raw(0);
    let outcome = VariableId::from_raw(2);
    let mut graph = Admg::with_variables(3);
    graph
        .insert_directed(
            graph.dense_of_static(treatment).unwrap(),
            graph.dense_of_static(outcome).unwrap(),
        )
        .unwrap();
    let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome,
            treatment: ContinuousDomain::new(treatment, GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "target",
        [treatment],
    );
    let coordinate = ScientificQuantity {
        variable_id: "2".into(),
        variable_name: "outcome".into(),
        role: QuantityRole::Outcome,
        units: "score".into(),
        population_id: "target".into(),
        regime_id: "do(0=1)-do(0=0)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    };
    let n = IPW_TRIAL + IPW_TARGET;
    TrialIpwTransportDecisionRequest {
        diagram,
        query,
        rows: TrialIpwRows {
            unit_ids: (0..n).map(|i| format!("unit-{i}")).collect(),
            outcomes,
            treatment: (0..n).map(|i| i % 2 == 0).collect(),
            trial: (0..n).map(|i| i < IPW_TRIAL).collect(),
            selection_probability: vec![IPW_SELECTION; n],
            treatment_probability: vec![IPW_ASSIGNMENT; n],
            draws: IPW_DRAWS,
            seed: 31,
        },
        quantity: coordinate.clone(),
        decision: DecisionContract {
            actions: vec![
                DecisionAction {
                    id: "treat".into(),
                    kind: ActionKind::External,
                    inputs: vec![coordinate.clone()],
                    utility: UtilityExpr::difference(
                        UtilityExpr::Input(0),
                        UtilityExpr::Const(cost),
                    ),
                },
                DecisionAction {
                    id: "hold".into(),
                    kind: ActionKind::External,
                    inputs: vec![coordinate],
                    utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
                },
            ],
            utility_units: "score".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: Vec::new(),
            target_population: "target".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        },
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[doc = "antecedent-measurement-group 2068 once"]
#[doc = "antecedent-measurement-assay capability:structural.trial_ipw_transport_decision transport.trial_ipw_decision.point.1 cov.exact_point.not_applicable.frequentist.none.l95.inverse_odds_mean_matches_the_dirichlet_moment.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn inverse_odds_mean_matches_the_dirichlet_moment() {
    score(
        "structural.trial_ipw_transport_decision",
        "transport.trial_ipw_decision.point.1",
        "inverse_odds_mean_matches_the_dirichlet_moment",
        IPW_TRIAL as u64,
        || {
            let outcomes: Vec<f64> = (0..IPW_TRIAL + IPW_TARGET)
                .map(|i| {
                    if i >= IPW_TRIAL {
                        0.0
                    } else if i % 2 == 0 {
                        f64::from(((i / 2) % 4) as u32)
                    } else {
                        f64::from((((i - 1) / 2) % 2) as u32)
                    }
                })
                .collect();
            let odds = (1.0 - IPW_SELECTION) / IPW_SELECTION;
            let scores: Vec<f64> = (0..IPW_TRIAL)
                .map(|i| {
                    if i % 2 == 0 {
                        odds * outcomes[i] / IPW_ASSIGNMENT
                    } else {
                        -odds * outcomes[i] / (1.0 - IPW_ASSIGNMENT)
                    }
                })
                .collect();
            let m = IPW_TRIAL as f64;
            let n_target = IPW_TARGET as f64;
            let exact_mean = scores.iter().sum::<f64>() / n_target;
            let score_mean = scores.iter().sum::<f64>() / m;
            let var_pop = scores.iter().map(|s| (s - score_mean).powi(2)).sum::<f64>() / m;
            let exact_variance = (m / n_target).powi(2) * var_pop / (m + 1.0);
            let mut values = Vec::new();
            let passed =
                [(1.0, "treat"), (exact_mean + 1.0, "hold")].into_iter().all(|(cost, optimal)| {
                    let result =
                        compile_trial_ipw_transport_decision(ipw_request(outcomes.clone(), cost))
                            .unwrap()
                            .execute(&ExecutionContext::for_tests(31))
                            .unwrap();
                    let draws = &result.effect_draws;
                    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
                    let centre = mean;
                    let variance = draws.iter().map(|v| (v - centre).powi(2)).sum::<f64>()
                        / (draws.len() - 1) as f64;
                    let tolerance = 5.0 * (exact_variance / IPW_DRAWS as f64).sqrt();
                    values.push(mean);
                    values.push(variance);
                    draws.len() == IPW_DRAWS
                        && (mean - exact_mean).abs() < tolerance
                        && (variance / exact_variance - 1.0).abs() < 0.1
                        && result.decision.decision.verdict
                            == Verdict::UniquelyOptimal(optimal.into())
                });
            (values, passed)
        },
    );
}
