//! Estimate capabilities whose published values were backed only by a kernel test, run through
//! the public facade route that publishes each unit, against the kernel test's independent truth.
//!
//! * Posterior means (`antecedent::analysis::posterior_point`): the score-contrast routes
//!   (penalized, clustered, batch retarget) against the hand normal-normal update of the
//!   cross-fitted score table the AIPW fit produces; the joint, categorical, local-quadratic,
//!   latent-class and mediation routes against ridge solutions built here by Gaussian
//!   elimination from the raw rows or the route's retained design summaries.
//! * The compact export, the descriptive transform and the matched odds ratio against hand
//!   values and closed forms; the DR-Learner and causal-forest batches against the score-mean
//!   identity of their own score tables.
//! * The multi-level contrast and the observational policy value against the frozen 60-digit
//!   references the kernel tests read; the survival effect and the outcome-prior study against
//!   closed-form truths averaged over independent replicates; the responder-weighted contrast
//!   against the post-stratified mean; the randomized quantile effect against the paper
//!   derivation; the sampling-weighted linear adjustment against weighted least squares with
//!   its sampling sandwich.
//! * The exact-quadratic dose row (`DoseGridFunctional::evaluate` with `quadratic_mean`) against
//!   the closed-form polynomial level, derivative and contrast; the frequentist additive-GAM
//!   derivative route (a Study response query) against the frozen exact rational fit and its HC2
//!   sandwich band.
//! * The compiled sample-split effect against the least-squares fit on the analysis half of the
//!   declared split, solved here by the normal equations, with the Student interval from a
//!   Cornish-Fisher quantile.
//!
//! These routes return plain values or a study result that names another unit, so each test
//! declares the capability unit it asserts about with `evidence_unit!`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "test fixtures index small literals and the oracles are written as the formulas read"
)]

#[path = "../../antecedent-estimate/tests/common/observational_effects.rs"]
mod dgp;

use std::sync::Arc;

use antecedent::analysis::compact_export::{
    CompactExport, ExportInput, ExportQuery, ExportSpec, InputSupport, TermSpec, evaluate_export,
};
use antecedent::analysis::descriptive_programs::{
    DescriptiveOutcome, DescriptiveRequest, compile_descriptive,
};
use antecedent::analysis::dose_grid_functional::{
    DoseClaimsWire, DoseFunctionalWire, DoseGridFunctional, DoseGridRequestWire,
};
use antecedent::analysis::multi_level_treatment::{
    AdjustmentColumn, MultiLevelSpecWire, MultiLevelTargetWire, MultiLevelTreatment,
    MultiLevelTreatmentRequest,
};
use antecedent::analysis::observational_policy::{
    ObservationalPolicyRequest, ObservationalPolicySpecWire, ObservationalPolicyValue,
};
use antecedent::analysis::observational_survival::{
    ObservationalSurvivalEffect, ObservationalSurvivalRequest, ObservationalSurvivalSpecWire,
};
use antecedent::analysis::posterior_point;
use antecedent::analysis::published_randomized_quantile_on_grid;
use antecedent::analysis::randomized_missing::responder_weighted_itt_in;
use antecedent::{
    BatchRetargetRequest, BatchScores, BatchStudy, Dag, EstimatorId, EstimatorSpec, InferenceMode,
    RefuteSuite, RetargetClaim, Study,
};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalQuery, CausalSchemaBuilder, DerivativeScale,
    ExecutionContext, MeasurementSpec, ResponseFunctional, ResponseIdentification, ResponseQuery,
    ResponseUncertainty, ResponseValue, RoleHint, SmallRoleSet, StreamDomain, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_estimate::categorical_treatment::{
    CategoricalTreatmentInput, CategoricalTreatmentSpec, LevelScale,
};
use antecedent_estimate::latent_class_effects::{
    LatentClassConfig, LatentClassData, fit_latent_class_effects,
};
use antecedent_estimate::nonlinear_mediation::{
    NonlinearMediationConfig, NonlinearMediationInput, NonlinearMediationPremises,
    estimate_nonlinear_mediation,
};
use antecedent_estimate::posterior_mean::{
    LocalQuadraticNamespace, PosteriorRequest, ScoreNamespace,
};
use antecedent_estimate::vector_treatment::{
    DesignSummary, TreatmentColumn, VectorCovariance, VectorTreatmentInput,
};
use antecedent_estimate::{
    AipwAte, AipwWorkspace, AnalyticSeKind, CausalForest, ClusterDml, DmlAte, DrLearner,
    EffectEstimate, HydrateMapping, LinearAdjustmentAte, MeanPair, OutcomePriorSource,
    PropensityNuisance, ReportingScale, RidgeTuning, SamplingWeights, ScoreTable, retarget,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::DenseNodeId;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_kernels::{sigmoid, standard_normal};
use antecedent_prob::PosteriorQuantityKind;
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn normal(scale: f64) -> PosteriorRequest {
    PosteriorRequest::IndependentNormal { scale }
}

// ------------------------------------------------------------------ independent linear algebra

/// Solve `a x = b` by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            for k in col..n {
                let delta = factor * a[col][k];
                a[row][k] -= delta;
            }
            let delta = factor * b[col];
            b[row] -= delta;
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x
}

fn inverse(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = a.len();
    let columns: Vec<Vec<f64>> = (0..k)
        .map(|c| {
            let mut e = vec![0.0; k];
            e[c] = 1.0;
            solve(a.to_vec(), e)
        })
        .collect();
    (0..k).map(|r| (0..k).map(|c| columns[c][r]).collect()).collect()
}

/// Weighted ridge with the first `unpenalized` columns free: the residual variance is the
/// weighted residual sum of squares of the unpenalized fit over `denominator`, and the penalty
/// is that variance over `scale^2`.
fn ridge(
    rows: &[Vec<f64>],
    y: &[f64],
    weights: &[f64],
    unpenalized: usize,
    denominator: f64,
    scale: f64,
) -> Vec<f64> {
    let p = rows[0].len();
    let mut gram = vec![vec![0.0; p]; p];
    let mut rhs = vec![0.0; p];
    for ((row, &yi), &w) in rows.iter().zip(y).zip(weights) {
        for j in 0..p {
            rhs[j] += w * row[j] * yi;
            for k in 0..p {
                gram[j][k] += w * row[j] * row[k];
            }
        }
    }
    let ols = solve(gram.clone(), rhs.clone());
    let rss: f64 = rows
        .iter()
        .zip(y)
        .zip(weights)
        .map(|((row, &yi), &w)| {
            let fitted: f64 = row.iter().zip(&ols).map(|(a, b)| a * b).sum();
            w * (yi - fitted) * (yi - fitted)
        })
        .sum();
    let penalty = rss / denominator / (scale * scale);
    for (j, row) in gram.iter_mut().enumerate().skip(unpenalized) {
        row[j] += penalty;
    }
    solve(gram, rhs)
}

// ------------------------------------------------------------- cross-fitted AIPW score tables

/// Raw columns of one synthetic data set; `cluster` is empty for an unclustered draw.
struct Raw {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<Vec<f64>>,
    cluster: Vec<u32>,
}

/// `Y = 2 T + z0 + 0.5 z1 + noise`: the true average effect is 2.
fn draw(n: usize, seed: u64) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE2);
    let mut z = vec![vec![0.0; n]; 2];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        for column in &mut z {
            column[i] = standard_normal(&mut rng);
        }
        t[i] = {
            let eta = 0.8 * z[0][i] - 0.5 * z[1][i];
            f64::from(u8::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp())))
        };
        y[i] = 2.0 * t[i] + z[0][i] + 0.5 * z[1][i] + 0.5 * standard_normal(&mut rng);
    }
    Raw { t, y, z, cluster: Vec::new() }
}

/// `groups` clusters of `size` rows with a shared covariate shift, outcome shock and cluster
/// effect `2 + u_g`: the true average effect is 2.
fn draw_clustered(groups: usize, size: usize, seed: u64) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE4);
    let n = groups * size;
    let mut raw =
        Raw { t: vec![0.0; n], y: vec![0.0; n], z: vec![vec![0.0; n]; 2], cluster: vec![0; n] };
    for g in 0..groups {
        let shift = 0.7 * standard_normal(&mut rng);
        let shock = 1.5 * standard_normal(&mut rng);
        let effect = 2.0 + standard_normal(&mut rng);
        for k in 0..size {
            let i = g * size + k;
            let z0 = shift + standard_normal(&mut rng);
            let z1 = standard_normal(&mut rng);
            let eta = 0.6 * z0 - 0.4 * z1;
            let t = f64::from(u8::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp())));
            raw.t[i] = t;
            raw.z[0][i] = z0;
            raw.z[1][i] = z1;
            raw.y[i] = effect * t + z0 + 0.5 * z1 + shock + 0.5 * standard_normal(&mut rng);
            raw.cluster[i] = u32::try_from(g).unwrap();
        }
    }
    raw
}

fn build(raw: &Raw) -> (TabularData, IdentifiedEstimand, AverageEffectQuery) {
    let n = raw.t.len();
    let p = raw.z.len();
    let mut builder = CausalSchemaBuilder::new();
    for index in 0..p + 2 {
        let (name, hint) = match index {
            0 => ("t".to_string(), RoleHint::TreatmentCandidate),
            1 => ("y".to_string(), RoleHint::OutcomeCandidate),
            j => (format!("z{}", j - 2), RoleHint::Context),
        };
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let mut values = vec![raw.t.clone(), raw.y.clone()];
    values.extend(raw.z.iter().cloned());
    let columns = values
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(i).unwrap()),
                    Arc::from(v),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let adjustment: Vec<VariableId> =
        (0..p).map(|j| VariableId::from_raw(u32::try_from(j + 2).unwrap())).collect();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (TabularData::new(storage), estimand, query)
}

fn fit_aipw(est: &AipwAte, raw: &Raw, seed: u64) -> EffectEstimate {
    let (data, estimand, query) = build(raw);
    let problem = est.prepare(&data, &estimand, &query).unwrap();
    est.fit_kernel(
        &problem,
        &mut AipwWorkspace::default(),
        &ExecutionContext::for_tests(seed),
        AssumptionSet::new(),
    )
    .unwrap()
}

fn score_table(estimate: &EffectEstimate) -> &ScoreTable {
    estimate.scores.table.as_ref().expect("the AIPW route keeps its score table")
}

/// Hand normal-normal update of the contrast `treated - control` of a score table: the
/// contrast mean `m` and `(n / s^2) / (n / s^2 + 1 / scale^2) * m`.
fn hand_posterior(table: &ScoreTable, scale: f64) -> (f64, f64) {
    let d: Vec<f64> =
        table.column(0).unwrap().iter().zip(table.column(1).unwrap()).map(|(c, t)| t - c).collect();
    let n = d.len() as f64;
    let m = d.iter().sum::<f64>() / n;
    let s2 = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
    let precision = n / s2;
    (m, precision / (precision + 1.0 / (scale * scale)) * m)
}

fn published_score_mean(table: &ScoreTable, scale: f64, namespace: ScoreNamespace) -> f64 {
    posterior_point::score_contrast(
        table.column(0).unwrap(),
        table.column(1).unwrap(),
        normal(scale),
        namespace,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

#[test]
fn penalized_posterior_route_publishes_the_hand_update_of_the_route_score_table() {
    antecedent::evidence_unit!("capability", "design_based.penalized_propensity_aipw_bayesian");
    let penalized = AipwAte {
        propensity: PropensityNuisance::ridge_logistic(RidgeTuning::new(&[0.1, 1.0], 2).unwrap()),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0);
    for (seed, scale) in [(7_u64, 0.8), (13, 2.5)] {
        let raw = draw(80, seed);
        let estimate = fit_aipw(&penalized, &raw, seed);
        let table = score_table(&estimate);
        let (m, want) = hand_posterior(table, scale);
        assert!((m - estimate.ate).abs() < 1e-7, "{m} vs {}", estimate.ate);
        let got = published_score_mean(table, scale, ScoreNamespace::Penalized);
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        assert!((got - m).abs() > 1e-4, "the prior must move the mean off the score mean");
    }
}

#[test]
fn clustered_posterior_route_publishes_the_hand_update_of_the_cluster_dml_score_table() {
    antecedent::evidence_unit!("capability", "design_based.clustered_dml_aipw_bayesian");
    for (seed, scale) in [(5_u64, 0.5), (9, 2.0)] {
        let raw = draw_clustered(24, 8, seed);
        let declared =
            AipwAte { cluster_dml: Some(ClusterDml::new(10).unwrap()), ..AipwAte::new() }
                .with_bootstrap_replicates(0)
                .with_cluster_ids(raw.cluster.clone());
        let fit = fit_aipw(&declared, &raw, seed);
        let table = score_table(&fit);
        let (m, want) = hand_posterior(table, scale);
        assert!((m - fit.ate).abs() < 1e-7, "{m} vs {}", fit.ate);
        let got = published_score_mean(table, scale, ScoreNamespace::Clustered);
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        assert!((got - m).abs() > 1e-4, "the prior must move the mean off the score mean");
    }
}

#[test]
fn batch_retarget_posterior_route_publishes_the_hand_update_of_the_retargeted_score_table() {
    antecedent::evidence_unit!("capability", "design_based.batch_retarget_covariance_bayesian");
    for (seed, scale) in [(11_u64, 0.8), (17, 2.5)] {
        let raw = draw(80, seed);
        let estimate = fit_aipw(&AipwAte::new().with_bootstrap_replicates(0), &raw, seed);
        let table = score_table(&estimate);
        let ones = vec![1.0; table.n_rows];
        let (retargeted, _) = retarget(table, &ones, &[], None, None, None).unwrap();
        let (m, want) = hand_posterior(table, scale);
        // Unit weights: the retargeted contrast is the score-table contrast mean.
        assert!((retargeted.contrast.as_ref().unwrap().value - m).abs() < 1e-7);
        let got = published_score_mean(table, scale, ScoreNamespace::BatchRetarget);
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        assert!((got - m).abs() > 1e-4, "the prior must move the mean off the score mean");
    }
}

// ------------------------------------------------------------------ ridge posterior routes

fn treatment(name: &str, values: &[f64]) -> TreatmentColumn<'static> {
    TreatmentColumn {
        name: name.to_owned().into(),
        values: values.to_vec().into(),
        adjustment_set: vec![],
        row_snapshot: "snap".into(),
    }
}

#[test]
fn vector_treatment_posterior_route_publishes_the_ridge_solution_built_from_the_rows() {
    antecedent::evidence_unit!("capability", "design_based.vector_treatment_bayesian");
    let y = [3.0, 2.0, 5.0, 1.0, 0.0, 4.0];
    let t1 = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let t2 = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let input = VectorTreatmentInput {
        outcome: y.to_vec().into(),
        row_snapshot: "snap".into(),
        adjustment: vec![],
        treatments: vec![treatment("t1", &t1), treatment("t2", &t2)],
    };
    let rows: Vec<Vec<f64>> = (0..6).map(|i| vec![1.0, t1[i], t2[i]]).collect();
    let ones = vec![1.0; 6];
    let ctx = ExecutionContext::for_tests(1);
    for scale in [0.5, 1.0, 3.0] {
        let got = posterior_point::vector_treatment(&input, normal(scale), &ctx).unwrap();
        // The route publishes the treatment coefficients; the intercept is unpenalized.
        let want = ridge(&rows, &y, &ones, 1, 3.0, scale);
        assert_eq!(got.len(), 2);
        for (g, w) in got.iter().zip(&want[1..]) {
            assert!((g - w).abs() < 1e-9, "scale {scale}: {got:?} vs {want:?}");
        }
    }
    // The prior moves the answer off the least-squares fit (2.75, 0.75).
    let shrunk = posterior_point::vector_treatment(&input, normal(0.5), &ctx).unwrap();
    assert!((shrunk[0] - 2.75).abs() > 0.05, "{shrunk:?}");
}

#[test]
fn categorical_treatment_posterior_route_publishes_the_dummy_ridge_solution() {
    antecedent::evidence_unit!("capability", "design_based.categorical_treatment_bayesian");
    let data = [
        ("c", 9.0),
        ("a", 1.0),
        ("b", 4.0),
        ("c", 7.0),
        ("b", 6.0),
        ("a", 3.0),
        ("c", 11.0),
        ("b", 5.0),
        ("c", 9.0),
    ];
    let input = CategoricalTreatmentInput {
        outcome: data.iter().map(|row| row.1).collect(),
        row_snapshot: "snap".into(),
        adjustment: vec![],
        levels: data.iter().map(|row| row.0.to_string()).collect(),
    };
    let spec = CategoricalTreatmentSpec {
        declared_levels: ["a", "b", "c"].into_iter().map(str::to_string).collect(),
        scale: LevelScale::Unordered,
        reference: "a".into(),
        min_level_rows: 2,
        pairwise: vec![],
        monotonicity: None,
        covariance: VectorCovariance::ModelBased,
    };
    let y: Vec<f64> = data.iter().map(|row| row.1).collect();
    let rows: Vec<Vec<f64>> = data
        .iter()
        .map(|row| vec![1.0, f64::from(u8::from(row.0 == "b")), f64::from(u8::from(row.0 == "c"))])
        .collect();
    let ones = vec![1.0; rows.len()];
    let ctx = ExecutionContext::for_tests(1);
    for scale in [0.5, 2.0] {
        let got =
            posterior_point::categorical_treatment(&input, &spec, normal(scale), &ctx).unwrap();
        let want = ridge(&rows, &y, &ones, 1, 6.0, scale);
        assert_eq!(got.len(), 2);
        for (g, w) in got.iter().zip(&want[1..]) {
            assert!((g - w).abs() < 1e-9, "scale {scale}: {got:?} vs {want:?}");
        }
    }
    // The least-squares level differences are the group-mean differences (3, 7); a prior of
    // scale 0.5 shrinks them.
    let shrunk = posterior_point::categorical_treatment(&input, &spec, normal(0.5), &ctx).unwrap();
    assert!(shrunk[0] < 3.0 - 0.1 && shrunk[1] < 7.0 - 0.1, "{shrunk:?}");
}

const DOSE: [f64; 10] = [0.0, 0.7, 1.1, 1.9, 2.4, 3.0, 3.8, 4.5, 5.1, 6.0];
const DOSE_OUTCOME: [f64; 10] = [0.4, 1.3, 1.1, 2.9, 3.4, 5.2, 8.0, 9.9, 12.8, 17.5];

/// Level and slope of the Gaussian-kernel weighted ridge on `[1, dx, dx^2]` at `at`.
fn local_quadratic_expected(at: f64, bandwidth: f64, scale: f64) -> (f64, f64) {
    let rows: Vec<Vec<f64>> = DOSE
        .iter()
        .map(|&x| {
            let dx = x - at;
            vec![1.0, dx, dx * dx]
        })
        .collect();
    let weights: Vec<f64> =
        DOSE.iter().map(|&x| (-0.5 * ((x - at) / bandwidth).powi(2)).exp()).collect();
    let denominator = weights.iter().sum::<f64>() - 3.0;
    let beta = ridge(&rows, &DOSE_OUTCOME, &weights, 1, denominator, scale);
    (beta[0], beta[1])
}

fn assert_local_quadratic_route(namespace: LocalQuadraticNamespace) {
    let ctx = ExecutionContext::for_tests(1);
    for (at, bandwidth, scale) in [(3.0, 1.5, 0.7), (2.0, 2.5, 3.0)] {
        let (level, derivative) = posterior_point::local_quadratic(
            &DOSE,
            &DOSE_OUTCOME,
            at,
            bandwidth,
            normal(scale),
            namespace,
            &ctx,
        )
        .unwrap();
        let (want_level, want_derivative) = local_quadratic_expected(at, bandwidth, scale);
        assert!(
            (level - want_level).abs() < 1e-9 && (derivative - want_derivative).abs() < 1e-9,
            "{namespace:?} at {at}: ({level}, {derivative}) vs ({want_level}, {want_derivative})"
        );
    }
}

#[test]
fn quadratic_dose_posterior_route_publishes_the_weighted_ridge_solution() {
    antecedent::evidence_unit!("capability", "design_based.quadratic_dose_bayesian");
    assert_local_quadratic_route(LocalQuadraticNamespace::QuadraticDose);
}

#[test]
fn dose_grid_posterior_route_publishes_the_weighted_ridge_solution() {
    antecedent::evidence_unit!("capability", "design_based.dose_grid_functional_bayesian");
    assert_local_quadratic_route(LocalQuadraticNamespace::DoseGrid);
}

#[test]
fn latent_class_posterior_route_publishes_ridge_solutions_of_the_class_rows() {
    antecedent::evidence_unit!("capability", "design_based.latent_class_effects_bayesian");
    // The exactly balanced, perfectly separated two-class design: every responsibility is 0
    // or 1, so each class's weighted normal equations are those of its own rows.
    let noise = [0.5, -0.5, 0.25, -0.25];
    let (mut y, mut a, mut x, mut class) = (vec![], vec![], vec![], vec![]);
    let mut push = |treated: f64, covariate: f64, mean: f64, label: usize| {
        for e in noise {
            y.push(mean + e);
            a.push(treated);
            x.push(covariate);
            class.push(label);
        }
    };
    for treated in [0.0, 1.0] {
        for covariate in [-1.0, 0.0, 1.0] {
            push(treated, covariate, treated + 0.5 * covariate, 0);
        }
    }
    for treated in [0.0, 1.0] {
        for covariate in [-1.0, 1.0] {
            push(treated, covariate, 20.0 - 2.0 * treated - 0.5 * covariate, 1);
        }
    }
    let mut config = LatentClassConfig::new(2, 11).declare_conditional_randomization();
    config.bootstrap_replicates = 0;
    let covariates = vec![x.clone()];
    let result = fit_latent_class_effects(
        &LatentClassData { outcome: &y, treatment: &a, covariates: &covariates },
        &config,
        &ExecutionContext::for_tests(1),
    )
    .expect("well-separated fit");
    let designs: Vec<DesignSummary> =
        result.classes.iter().map(|class| class.design.clone()).collect();
    let class_effect = |label: usize, scale: f64| {
        let idx: Vec<usize> = (0..y.len()).filter(|&i| class[i] == label).collect();
        let rows: Vec<Vec<f64>> = idx.iter().map(|&i| vec![1.0, a[i], x[i]]).collect();
        let ys: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
        let ones = vec![1.0; rows.len()];
        ridge(&rows, &ys, &ones, 1, (rows.len() - 3) as f64, scale)[1]
    };
    let ctx = ExecutionContext::for_tests(1);
    for scale in [0.5, 2.0] {
        let got = posterior_point::latent_class(&designs, normal(scale), &ctx).unwrap();
        // Canonical order is ascending effect: the class with effect -2, then the one with 1.
        let want = [class_effect(1, scale), class_effect(0, scale)];
        assert_eq!(got.len(), 2);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-8, "scale {scale}: {got:?} vs {want:?}");
        }
        assert!(got[0] > -2.0 + 1e-3 && got[1] < 1.0 - 1e-3, "{got:?}");
    }
}

/// Ridge from normal equations (row-major `gram`): residual variance `rss / (n - p)`,
/// intercept free.
fn ridge_from_normal_equations(
    gram: &[f64],
    xty: &[f64],
    rss: f64,
    n: usize,
    scale: f64,
) -> Vec<f64> {
    let p = xty.len();
    let mut a: Vec<Vec<f64>> = (0..p).map(|i| gram[i * p..(i + 1) * p].to_vec()).collect();
    let penalty = rss / (n - p) as f64 / (scale * scale);
    for (j, row) in a.iter_mut().enumerate().skip(1) {
        row[j] += penalty;
    }
    solve(a, xty.to_vec())
}

#[test]
fn mediation_posterior_route_publishes_ridge_solutions_of_the_rows_and_summaries() {
    antecedent::evidence_unit!("capability", "structural.nonlinear_mediation_bayesian");
    // The deterministic crossed grid: M = 0.5 A + 0.5 X + e on four residual levels with
    // variance 0.64 (n - 3) / n, Y = 1 + 0.8 A + 0.6 M + 0.4 M^2 + 0.3 A M + 0.7 X.
    let alpha = 0.5;
    let rows_total = 40.0;
    let v = 0.64 * (rows_total - 3.0) / rows_total;
    let lo = 0.4_f64;
    let hi = (2.0 * v - lo * lo).sqrt();
    let (mut ga, mut gm, mut gy, mut gx) = (vec![], vec![], vec![], vec![]);
    for a in [0.0, 1.0] {
        for x in [-1.0, 0.0, 1.0, 2.0, 3.0] {
            for e in [-hi, -lo, lo, hi] {
                let m = alpha * a + 0.5 * x + e;
                ga.push(a);
                gm.push(m);
                gy.push(1.0 + 0.8 * a + 0.6 * m + 0.4 * m * m + 0.3 * a * m + 0.7 * x);
                gx.push(x);
            }
        }
    }
    let covariates = [gx.as_slice()];
    let config = NonlinearMediationConfig {
        quadrature_nodes: 8,
        bootstrap_replicates: 0,
        ..NonlinearMediationConfig::default()
    };
    let est = estimate_nonlinear_mediation(
        &NonlinearMediationInput {
            treatment: &ga,
            mediator: &gm,
            outcome: &gy,
            covariates: &covariates,
        },
        &NonlinearMediationPremises::sequentially_ignorable(),
        &config,
        &ExecutionContext::for_tests(1),
    )
    .expect("estimate");
    // The mediator normal equations, built here from the raw rows.
    let n = ga.len();
    let rows: Vec<Vec<f64>> = (0..n).map(|i| vec![1.0, ga[i], gx[i]]).collect();
    let mut gram = vec![0.0; 9];
    let mut xty = vec![0.0; 3];
    for (row, &mi) in rows.iter().zip(&gm) {
        for j in 0..3 {
            xty[j] += row[j] * mi;
            for k in 0..3 {
                gram[j * 3 + k] += row[j] * row[k];
            }
        }
    }
    let beta = solve((0..3).map(|i| gram[i * 3..(i + 1) * 3].to_vec()).collect(), xty.clone());
    let rss: f64 = rows
        .iter()
        .zip(&gm)
        .map(|(row, &mi)| (mi - row.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>()).powi(2))
        .sum();
    assert!(rss > 1.0, "the mediator noise must make the prior visible");
    let summary = &est.mediator_design;
    for (g, h) in summary.gram.iter().zip(&gram) {
        assert!((g - h).abs() < 1e-8 * (1.0 + h.abs()), "gram {g} vs {h}");
    }
    for (g, h) in summary.xty.iter().zip(&xty) {
        assert!((g - h).abs() < 1e-8 * (1.0 + h.abs()), "xty {g} vs {h}");
    }
    assert!((summary.rss - rss).abs() < 1e-8 * (1.0 + rss), "rss {} vs {rss}", summary.rss);
    let ctx = ExecutionContext::for_tests(1);
    for scale in [0.4, 1.0] {
        let (mediator, outcome) = posterior_point::mediation_coefficients(
            &est.mediator_design,
            &est.outcome_design,
            normal(scale),
            &ctx,
        )
        .unwrap();
        let want_m = ridge_from_normal_equations(&gram, &xty, rss, n, scale);
        assert_eq!(mediator.len(), want_m.len());
        for (got, want) in mediator.iter().zip(&want_m) {
            assert!((got - want).abs() < 1e-9, "scale {scale}: mediator {got} vs {want}");
        }
        assert!((mediator[1] - alpha).abs() > 1e-3, "the prior must shrink alpha");
        let d = &est.outcome_design;
        let want_o = ridge_from_normal_equations(&d.gram, &d.xty, d.rss, d.n_rows, scale);
        assert_eq!(outcome.len(), want_o.len());
        for (got, want) in outcome.iter().zip(&want_o) {
            assert!((got - want).abs() < 1e-6 * (1.0 + want.abs()), "outcome {got} vs {want}");
        }
    }
}

// ------------------------------------------------------------------- compact runtime export

fn quantity(id: &str, role: &str, units: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: units.into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

#[test]
fn compact_export_evaluation_publishes_the_hand_quadratic_point_and_se() {
    antecedent::evidence_unit!("capability", "design_based.compact_export_evaluation");
    // y = 1 + 2 x - 0.5 x^2 on x in [0, 10].
    let export = CompactExport::build(ExportSpec {
        response: quantity("y", "outcome", "mmHg"),
        inputs: vec![ExportInput {
            quantity: quantity("x", "treatment", "mg"),
            support: InputSupport::Range { lo: 0.0, hi: 10.0 },
        }],
        terms: vec![
            TermSpec::Intercept,
            TermSpec::Linear { quantity: "x".into() },
            TermSpec::Power { quantity: "x".into(), degree: 2 },
        ],
        coefficients: vec![1.0, 2.0, -0.5],
        covariance: vec![0.04, 0.0, -0.002, 0.0, 0.01, 0.0, -0.002, 0.0, 0.0004],
        mask: vec![],
    })
    .unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let at = |x: f64| {
        evaluate_export(&export, &ExportQuery::new().with_number("x", x), Some(&ctx)).unwrap()
    };
    let approx = |actual: f64, expected: f64| {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    };
    // x = 2: phi = (1, 2, 4); b'phi = 3; phi'V phi = 0.0704 = 0.0064 * 11.
    let two = at(2.0);
    approx(two.point, 3.0);
    approx(two.model_based_se, 0.08 * 11f64.sqrt());
    // x = 0: phi = (1, 0, 0); point 1, se sqrt(0.04) = 0.2.
    let zero = at(0.0);
    approx(zero.point, 1.0);
    approx(zero.model_based_se, 0.2);
    // x = 10 (closed support bound): point -29; phi'V phi = 4.64.
    let ten = at(10.0);
    approx(ten.point, -29.0);
    assert!((ten.model_based_se - 2.154_065_922_853_802).abs() < 1e-9);
}

// ------------------------------------------------------- descriptive and matched programs

#[test]
fn descriptive_transform_program_publishes_the_hand_log_risk_ratio_and_delta_variance() {
    antecedent::evidence_unit!("capability", "design_based.descriptive_comparison");
    // Means (0.4, 0.2), Sigma = [[0.01, 0.002], [0.002, 0.004]]: ln(0.4/0.2) = ln 2, gradient
    // (2.5, -5), variance 6.25 * 0.01 + 2 * (2.5 * -5) * 0.002 + 25 * 0.004 = 0.1125.
    let ctx = ExecutionContext::for_tests(0);
    let request = DescriptiveRequest::TransformMeanPair {
        pair: MeanPair::new(0.4, 0.2, Some([0.01, 0.002, 0.004])),
        scales: vec![ReportingScale::LogRiskRatio],
    };
    let DescriptiveOutcome::Transform(transform) =
        compile_descriptive(request, &ctx).unwrap().evaluate(&ctx).unwrap()
    else {
        panic!("a transform")
    };
    let close = |actual: f64, expected: f64, what: &str| {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "{what}: {actual} vs {expected}"
        );
    };
    close(transform.contrasts[0].value, 2.0_f64.ln(), "log risk ratio");
    antecedent_test_support::assert_all_bits_eq(
        &transform.contrasts[0].gradient,
        &[1.0 / 0.4, -1.0 / 0.2],
    );
    let antecedent_estimate::Availability::Available(covariance) = &transform.covariance else {
        panic!("the pair carries its joint covariance");
    };
    close(covariance[0], 0.1125, "variance");
    close(transform.se(0).unwrap(), 0.1125_f64.sqrt(), "se");
}

#[test]
fn matched_odds_ratio_program_publishes_the_one_to_two_closed_form() {
    antecedent::evidence_unit!("capability", "design_based.matched_case_control");
    // Five informative 1:2 sets with one exposed member each (n = 3, k = 1, t = 1): the case is
    // the exposed member in three of them. P(case exposed) = e^b / (e^b + 2), the score is
    // 3 - 5 p and the information 5 p (1 - p), so the root is p = 3/5, e^b = 3, and the
    // information there is 6/5.
    let mut sets: Vec<Vec<(f64, f64)>> = vec![vec![(1.0, 1.0), (0.0, 0.0), (0.0, 0.0)]; 3];
    sets.extend(vec![vec![(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]; 2]);
    let (mut stratum, mut case, mut exposed) = (Vec::new(), Vec::new(), Vec::new());
    for (i, set) in sets.iter().enumerate() {
        for &(y, x) in set {
            stratum.push(format!("set{i}"));
            case.push(y);
            exposed.push(x);
        }
    }
    let ctx = ExecutionContext::for_tests(1);
    let DescriptiveOutcome::MatchedOddsRatio(fit) =
        compile_descriptive(DescriptiveRequest::MatchedOddsRatio { stratum, case, exposed }, &ctx)
            .unwrap()
            .evaluate(&ctx)
            .unwrap()
    else {
        panic!("a conditional odds ratio")
    };
    assert!((fit.odds_ratio - 3.0).abs() < 1e-9, "{}", fit.odds_ratio);
    assert!((fit.log_odds_ratio - 3.0_f64.ln()).abs() < 1e-9, "{}", fit.log_odds_ratio);
    let p = fit.log_odds_ratio.exp() / (fit.log_odds_ratio.exp() + 2.0);
    assert!((3.0 - 5.0 * p).abs() < 1e-9, "the score vanishes at the estimate");
    assert!((fit.information - 5.0 * p * (1.0 - p)).abs() < 1e-12, "{}", fit.information);
    assert!((fit.information - 1.2).abs() < 1e-9, "{}", fit.information);
}

// ------------------------------------------------------------ DML-family score covariance

/// Two confounded binary treatments, one outcome and one covariate (`t1`, `t2`, `y`, `z`).
fn learner_batch(n: usize, seed: u64) -> (TabularData, antecedent_graph::Dag) {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xD31);
    let (mut t1, mut t2, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        t1[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-(-0.2 + 0.8 * zi)).exp()));
        t2[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-(0.1 - 0.6 * zi)).exp()));
        y[i] = 2.0 * t1[i] + 0.5 * t2[i] + 0.4 * t1[i] * zi + zi + 0.3 * standard_normal(&mut rng);
    }
    let pairs = [("t1", t1), ("t2", t2), ("y", y), ("z", z)];
    let borrowed: Vec<(&str, &[f64])> = pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).unwrap();
    let mut graph = antecedent_graph::Dag::with_variables(4);
    for (from, to) in [(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    (data, graph)
}

fn assert_marginal_score_mean(spec: EstimatorSpec, route: &str) {
    let (data, graph) = learner_batch(300, 93);
    let ctx = ExecutionContext::for_tests(93);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(2));
    let prepared = BatchStudy::new(data.clone(), graph)
        .estimator_spec(spec)
        .refute(RefuteSuite::None)
        .prepare(&[query], &ctx)
        .unwrap();
    let (results, scores): (_, BatchScores) = prepared.estimate_scored(&data, &ctx).unwrap();
    let fit = results[0].estimate().as_effect().unwrap();
    let table = fit.scores.table.as_ref().expect("the marginal AIPW scores are kept");
    assert!(table.nuisance_provenance.contains(route), "{}", table.nuisance_provenance);
    // The score-mean identity, from the raw arm columns: the reported ATE is the mean of the
    // treated-minus-control score, and its iid error the sample deviation over sqrt(n).
    let n = table.n_rows;
    let phi: Vec<f64> = (0..n).map(|i| table.scores[n + i] - table.scores[i]).collect();
    let mean = phi.iter().sum::<f64>() / n as f64;
    let var = phi.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
    assert!((fit.ate - mean).abs() < 1e-10, "{route}: {} vs {mean}", fit.ate);
    let rows = scores.common_rows().unwrap().unwrap();
    let request = BatchRetargetRequest {
        claims: vec![RetargetClaim {
            name: "uniform".into(),
            query_index: 0,
            weights: vec![1.0; rows.len()],
            depends_on: vec![VariableId::from_raw(3)],
        }],
        contrasts: Vec::new(),
        expected_snapshot: None,
    };
    let report = prepared.retarget(&scores, &request, &ExecutionContext::for_tests(1)).unwrap();
    let point = report.claims[0].outcome.as_ref().unwrap();
    let close = |a: f64, b: f64, what: &str| {
        assert!((a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs())), "{route} {what}: {a} vs {b}");
    };
    close(point.value, mean, "uniform retarget");
    close(point.std_error.unwrap(), (var / n as f64).sqrt(), "iid score error");
}

#[test]
fn dr_learner_and_causal_forest_batches_retarget_the_marginal_aipw_score_mean() {
    antecedent::evidence_unit!("capability", "design_based.dml_score_covariance");
    assert_marginal_score_mean(DrLearner::new().into(), "route=dr_learner");
    assert_marginal_score_mean(CausalForest::new().with_n_trees(20).into(), "route=dml");
}

// ---------------------------------------------------------------- multi-level contrasts

#[test]
fn multi_level_treatment_publishes_the_fixed_fold_reference_means_and_contrasts() {
    antecedent::evidence_unit!("capability", "design_based.generalized_propensity_aipw");
    let doc: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/generalized_propensity_aipw_reference.json"
    ))
    .unwrap();
    let close = |got: f64, want: f64, rel: f64, what: &str| {
        assert!((got - want).abs() <= rel * want.abs().max(1e-9), "{what}: got {got} want {want}");
    };
    let mut checked = 0;
    for case in doc["cases"].as_array().unwrap() {
        // The route declares no propensity floor beyond the library default, so the case
        // whose recorded floor binds (0.12) is the kernel test's alone.
        if case["clip"].as_f64().is_some() {
            continue;
        }
        let name = case["name"].as_str().unwrap();
        let z: Vec<Vec<f64>> = case["z"].as_array().unwrap().iter().map(floats).collect();
        let k = usize::try_from(case["K"].as_u64().unwrap()).unwrap();
        let adjustment = (0..z[0].len())
            .map(|j| AdjustmentColumn {
                name: format!("z{j}"),
                values: z.iter().map(|row| row[j]).collect(),
            })
            .collect::<Vec<_>>();
        for contrast in case["contrasts"].as_array().unwrap() {
            let (active, control) =
                (contrast["active"].as_f64().unwrap(), contrast["control"].as_f64().unwrap());
            let request = MultiLevelTreatmentRequest {
                outcome: floats(&case["y"]),
                treatment: floats(&case["cat"]),
                adjustment: adjustment.clone(),
                spec: MultiLevelSpecWire {
                    target: MultiLevelTargetWire::FullPopulation,
                    active,
                    control,
                    levels: Some((0..k).map(|c| c as f64).collect()),
                    folds: Some(usize::try_from(case["k"].as_u64().unwrap()).unwrap()),
                    seed: 11,
                },
            };
            let report =
                match MultiLevelTreatment::evaluate(&request, &ExecutionContext::for_tests(11)) {
                    Ok(report) => report,
                    // The multinomial IRLS may refuse (never return a wrong number) on a design
                    // whose covariates differ by 1e-4; the refusal is the recorded behaviour.
                    Err(error) if case["may_refuse"].as_bool() == Some(true) => {
                        let non_converged = |stats: &antecedent_stats::StatsError| {
                            matches!(
                                stats,
                                antecedent_stats::StatsError::GlmRefused {
                                    kind: antecedent_stats::GlmRefusalKind::NonConverged,
                                    ..
                                }
                            )
                        };
                        let typed = match error.peeled() {
                            antecedent::CausalError::Rejected(failure) => matches!(
                                failure.cause(),
                                antecedent::CompileCause::Stats(stats) if non_converged(stats)
                            ),
                            antecedent::CausalError::Estimate(
                                antecedent_estimate::EstimationError::Stats(stats),
                            ) => non_converged(stats),
                            _ => false,
                        };
                        assert!(typed, "{name}: refused for another reason: {error:?}");
                        continue;
                    }
                    Err(error) => panic!("{name}: {error:?}"),
                };
            close(
                report.effect,
                contrast["effect"].as_f64().unwrap(),
                1e-6,
                &format!("{name} {active}-{control} effect"),
            );
            close(
                report.se_analytic,
                contrast["se"].as_f64().unwrap(),
                1e-5,
                &format!("{name} {active}-{control} se"),
            );
            for (c, want) in floats(&case["means"]).iter().enumerate() {
                close(report.level_means[c].mean, *want, 1e-6, &format!("{name} level {c}"));
            }
            checked += 1;
        }
    }
    assert!(checked >= 20, "only {checked} contrasts were checked");
}

// ------------------------------------------------------------------ observational policy

#[test]
fn observational_policy_route_publishes_the_recorded_split_reference() {
    antecedent::evidence_unit!("capability", "design_based.observational_policy");
    let reference: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/observational_policy_reference.json"
    ))
    .unwrap();
    let close = |got: f64, want: f64, rel: f64, what: &str| {
        assert!((got - want).abs() <= rel * want.abs().max(1e-12), "{what}: got {got} want {want}");
    };
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let want = &case["expected"];
        let evaluation = match case["evaluation"].as_str().unwrap() {
            "prespecified" => "prespecified",
            "held_out" => "held_out",
            _ => "cross_fitted_learning",
        };
        let prespecified = evaluation == "prespecified";
        let covariates: Vec<Vec<f64>> =
            case["covariates"].as_array().unwrap().iter().map(floats).collect();
        let request = ObservationalPolicyRequest {
            outcome: floats(&case["y"]),
            treatment: floats(&case["treatment"]),
            adjustment: covariates
                .iter()
                .enumerate()
                .map(|(j, values)| AdjustmentColumn {
                    name: format!("x{j}"),
                    values: values.clone(),
                })
                .collect(),
            spec: ObservationalPolicySpecWire {
                support: Some(floats(&case["support"])),
                objective: Some(case["objective"].as_str().unwrap().to_owned()),
                evaluation: Some(evaluation.to_owned()),
                policy_actions: prespecified.then(|| floats(&case["policy"])),
                policy_origin: prespecified.then(|| "prespecified".to_owned()),
                evaluation_fraction: case["heldout"].as_f64(),
                reference: case["reference"].as_f64(),
                folds: case["folds"].as_u64().map(|f| usize::try_from(f).unwrap()),
                known_propensity: (!case["known_propensity"].is_null())
                    .then(|| floats(&case["known_propensity"])),
                seed: 5,
                ..ObservationalPolicySpecWire::default()
            },
        };
        let got = ObservationalPolicyValue::evaluate(&request, &ExecutionContext::for_tests(5))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let rel = if name.contains("offset") { 1e-5 } else { 1e-7 };
        let order: Vec<u64> =
            want["row_order"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        assert_eq!(got.row_index, order, "{name}: the product's splits are the recorded ones");
        for (r, (g, w)) in got.scores.iter().zip(&floats(&want["scores"])).enumerate() {
            close(*g, *w, rel, &format!("{name} score {r}"));
        }
        antecedent_test_support::assert_all_bits_eq(
            &got.policy_actions,
            &floats(&want["policy_actions"]),
        );
        close(got.value, want["value"].as_f64().unwrap(), rel, &format!("{name} value"));
        close(got.se, want["se"].as_f64().unwrap(), rel, &format!("{name} se"));
        let (values, ses) = (floats(&want["action_values"]), floats(&want["action_se"]));
        let (shares, lows) = (floats(&want["policy_share"]), floats(&want["propensity_min"]));
        for (a, action) in got.action_values.iter().enumerate() {
            close(action.value, values[a], rel, &format!("{name} action {a} value"));
            close(action.se, ses[a], rel, &format!("{name} action {a} se"));
            close(action.policy_share, shares[a], 1e-12, &format!("{name} share {a}"));
            close(action.propensity_min, lows[a], rel, &format!("{name} propensity min {a}"));
        }
        match got.reference {
            Some(reference) => {
                close(
                    reference.incremental_value,
                    want["incremental_value"].as_f64().unwrap(),
                    rel,
                    &format!("{name} incremental"),
                );
                close(
                    reference.incremental_se,
                    want["incremental_se"].as_f64().unwrap(),
                    rel,
                    &format!("{name} incremental se"),
                );
            }
            None => {
                assert!(case["reference"].is_null(), "{name}: a declared reference is reported");
            }
        }
    }
}

// ------------------------------------------------------------------ observational survival

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
fn observational_survival_route_replicate_average_matches_the_closed_form_truth() {
    antecedent::evidence_unit!("capability", "design_based.observational_survival_effect");
    // Twenty independent studies of 3000 units: the replicate average has standard error
    // sqrt(mean(se^2) / R), and the doubly robust bias at this size is far below the floor
    // 0.004, so the average must sit within four standard errors plus that floor of the truth.
    const REPLICATES: u64 = 20;
    let (s1, r1) = dgp::survival_truth(1.0, dgp::HORIZON);
    let (s0, r0) = dgp::survival_truth(0.0, dgp::HORIZON);
    let (mut surv, mut surv_var, mut rmst, mut rmst_var) = (0.0, 0.0, 0.0, 0.0);
    for replicate in 0..REPLICATES {
        let data =
            dgp::survival_study(3000, 1000 + replicate, dgp::Censoring::Independent(0.15), 1.0);
        let request = ObservationalSurvivalRequest {
            duration: data.duration,
            event: data.event,
            treatment: data.treatment,
            adjustment: vec![
                AdjustmentColumn { name: "z1".into(), values: data.z1 },
                AdjustmentColumn { name: "z2".into(), values: data.z2 },
            ],
            spec: ObservationalSurvivalSpecWire {
                active: 1.0,
                control: 0.0,
                horizon: Some(dgp::HORIZON),
                censoring: Some("independent_within_arm".into()),
                folds: None,
                min_propensity: None,
                min_censoring_survival: None,
                seed: 3 + replicate,
            },
        };
        let report = ObservationalSurvivalEffect::evaluate(
            &request,
            &ExecutionContext::for_tests(3 + replicate),
        )
        .unwrap();
        surv += report.survival_difference.estimate;
        surv_var += report.survival_difference.se.powi(2);
        rmst += report.rmst_difference.estimate;
        rmst_var += report.rmst_difference.se.powi(2);
    }
    let r = REPLICATES as f64;
    let (surv, rmst) = (surv / r, rmst / r);
    let surv_bound = 4.0 * (surv_var / r / r).sqrt() + 0.004;
    let rmst_bound = 4.0 * (rmst_var / r / r).sqrt() + 0.004;
    assert!(
        (surv - (s1 - s0)).abs() <= surv_bound,
        "survival {surv} vs {} ({surv_bound})",
        s1 - s0
    );
    assert!((rmst - (r1 - r0)).abs() <= rmst_bound, "rmst {rmst} vs {} ({rmst_bound})", r1 - r0);
    // The truth is not a null: the effect is far larger than the bound.
    assert!((s1 - s0).abs() > 5.0 * surv_bound && (r1 - r0).abs() > 5.0 * rmst_bound);
}

// ------------------------------------------------------------------ outcome nuisance prior

#[test]
fn outcome_prior_study_stays_consistent_under_a_badly_misspecified_prior() {
    antecedent::evidence_unit!("capability", "design_based.outcome_nuisance_prior");
    // z ~ N(0, 1), P(T = 1 | z) = logistic(0.5 z), Y = 1 + 2 T + 0.8 z + 0.5 e. A prior pinned
    // to the line 10 - 5 z for both arms: the outcome nuisance alone would give a zero effect,
    // yet the propensity is the true logistic, so the correction removes the bias.
    let reps = 40_u64;
    let mut estimates = Vec::new();
    for rep in 0..reps {
        let seed = 7_000 + rep;
        let n = 2_000;
        let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x0DD);
        let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            z[i] = standard_normal(&mut rng);
            t[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-0.5 * z[i]).exp()));
            y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + 0.5 * standard_normal(&mut rng);
        }
        let data =
            TabularData::from_f64_columns([("t", &t[..]), ("y", &y[..]), ("z2", &z[..])]).unwrap();
        let graph = Dag::from_named_edges(
            antecedent_data::TableView::schema(&data),
            &[("z2", "t"), ("z2", "y"), ("t", "y")],
        )
        .unwrap();
        let source = OutcomePriorSource::new(
            vec![
                PosteriorQuantityKind::Coefficient { index: 0, name: Some(Arc::from("intercept")) },
                PosteriorQuantityKind::Coefficient { index: 1, name: Some(Arc::from("coef_z2")) },
                PosteriorQuantityKind::ResidualVariance,
            ],
            vec![10.0, -5.0, 1.0],
            vec![1e-3, 1e-3, 0.0],
            None,
            HydrateMapping::IdenticalCoefficientSubspace,
            "blake3:reference-source",
        )
        .unwrap();
        let result = Study::tabular(data)
            .graph(graph)
            .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
            .refute(RefuteSuite::None)
            .estimator(DmlAte::new().with_folds(4).with_outcome_prior(source))
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(seed))
            .unwrap();
        estimates.push(result.estimate().as_effect().unwrap().ate);
    }
    let mean = estimates.iter().sum::<f64>() / reps as f64;
    let var = estimates.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (reps as f64 - 1.0);
    let se_of_mean = (var / reps as f64).sqrt();
    assert!(
        (mean - 2.0).abs() <= 4.0 * se_of_mean && (mean - 2.0).abs() < 0.5,
        "mean {mean} (se {se_of_mean}) against the effect 2; the pinned outcome model alone gives 0"
    );
}

// ------------------------------------------------------------ randomized missing outcomes

/// Deterministic uniform and standard-normal stream (xorshift64* with Box-Muller).
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

#[test]
fn responder_weighted_itt_publishes_the_poststratified_arm_means() {
    antecedent::evidence_unit!("capability", "design_based.randomized_missing_outcomes_itt");
    // With a binary covariate and a logistic observation model on it, the fitted probability is
    // the cell response rate, so the Hajek arm mean is the cell-size-weighted mean of the cell
    // responder means.
    let mut rng = Stream(0x9E37_79B9_7F4A_7C15);
    let n = 4_000;
    let (mut y, mut r, mut a, mut x) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let arm = i % 2 == 1;
        let cell = f64::from(u8::from(rng.uniform() < 0.4));
        y.push(2.0 * cell + 0.5 * f64::from(u8::from(arm)) + rng.normal());
        r.push(rng.uniform() < if cell > 0.5 { 0.9 } else { 0.5 });
        a.push(arm);
        x.push(cell);
    }
    let fit = responder_weighted_itt_in(
        &y,
        &r,
        &a,
        &x,
        1,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    for (slot, group) in [(0usize, false), (1, true)] {
        let idx: Vec<usize> = (0..n).filter(|&i| a[i] == group).collect();
        let mut expected = 0.0;
        for cell in [0.0, 1.0] {
            let in_cell: Vec<usize> =
                idx.iter().copied().filter(|&i| (x[i] - cell).abs() < 0.5).collect();
            let responders: Vec<f64> =
                in_cell.iter().copied().filter(|&i| r[i]).map(|i| y[i]).collect();
            expected += in_cell.len() as f64 / idx.len() as f64
                * (responders.iter().sum::<f64>() / responders.len() as f64);
        }
        assert!(
            (fit.arms[slot].mean - expected).abs() < 1e-6,
            "arm {slot}: {} vs {expected}",
            fit.arms[slot].mean
        );
    }
    assert!((fit.effect - (fit.arms[1].mean - fit.arms[0].mean)).abs() < 1e-12);
}

// ---------------------------------------------------------------- randomized quantile effect

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
fn published_quantile_on_the_pooled_grid_recovers_the_location_shift_at_three_levels() {
    antecedent::evidence_unit!("capability", "design_based.randomized_quantile_grid");
    // Control 1..=20, treated 3..=22: the treated law is the control law shifted by two. The
    // pooled empirical grid is the integers 3..=20 (the paper derivation of the kernel test);
    // the published declared-grid route is handed exactly that grid.
    const NORMAL_975: f64 = 1.959_963_984_540_054;
    let mut outcome: Vec<f64> = (1..=20).map(f64::from).collect();
    outcome.extend((3..=22).map(f64::from));
    let treated: Vec<bool> = (0..40).map(|row| row >= 20).collect();
    let grid: Vec<f64> = (3..=20).map(f64::from).collect();
    let close = |got: f64, want: f64, what: &str| {
        assert!((got - want).abs() < 1e-9, "{what}: {got} vs {want}");
    };
    let ctx = ExecutionContext::for_tests(1);
    for (tau, control, active, sum_squares) in
        [(0.25, 5.0, 7.0, 10_830.0), (0.5, 10.0, 12.0, 14_440.0), (0.75, 15.0, 17.0, 10_830.0)]
    {
        let effect =
            published_randomized_quantile_on_grid(&outcome, &treated, &grid, tau, &ctx).unwrap();
        assert_eq!(effect.thresholds.len(), 18, "the integers 3..=20");
        close(effect.control_quantile, control, "control quantile");
        close(effect.treated_quantile, active, "treated quantile");
        close(effect.difference, 2.0, "difference");
        close(effect.densities[0], 1.0 / 19.0, "control density");
        close(effect.densities[1], 1.0 / 19.0, "treated density");
        close(effect.influence.iter().map(|v| v * v).sum::<f64>(), sum_squares, "sum of squares");
        let se = (sum_squares / (39.0 * 40.0_f64)).sqrt();
        close(effect.se, se, "standard error");
        close(effect.interval_95[0], 2.0 - NORMAL_975 * se, "interval lower end");
        close(effect.interval_95[1], 2.0 + NORMAL_975 * se, "interval upper end");
    }
}

// ------------------------------------------------------------------------ sampling weights

#[test]
fn weighted_linear_adjustment_study_publishes_the_wls_fit_and_sampling_sandwich() {
    antecedent::evidence_unit!("capability", "design_based.sampling_weights_estimate");
    // A confounded study whose weights vary by a factor of about ten.
    let n = 120;
    let mut rng = ExecutionContext::for_tests(3).rng.stream_for(StreamDomain::Estimate, 0x51);
    let (mut t, mut y, mut z, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        let ti = f64::from(rng.next_f64() < sigmoid(-0.2 + 0.8 * zi));
        z[i] = zi;
        t[i] = ti;
        y[i] = 0.5 * zi + (1.0 + 0.4 * zi) * ti + 0.6 * standard_normal(&mut rng);
        w[i] = 0.4 + 4.0 * rng.next_f64() * rng.next_f64() + if i % 7 == 0 { 3.0 } else { 0.0 };
    }
    // Weighted least squares of y on [1, t, z] with weights normalized to sum n, and the HC1
    // sandwich of the weighted scores.
    let total: f64 = w.iter().sum();
    let wn: Vec<f64> = w.iter().map(|wi| wi * n as f64 / total).collect();
    let x: Vec<Vec<f64>> = (0..n).map(|i| vec![1.0, t[i], z[i]]).collect();
    let mut xtwx = vec![vec![0.0; 3]; 3];
    let mut xtwy = vec![0.0; 3];
    for ((row, &yi), &wi) in x.iter().zip(&y).zip(&wn) {
        for a in 0..3 {
            xtwy[a] += wi * row[a] * yi;
            for b in 0..3 {
                xtwx[a][b] += wi * row[a] * row[b];
            }
        }
    }
    let beta = solve(xtwx.clone(), xtwy);
    let bread = inverse(&xtwx);
    let mut meat = vec![vec![0.0; 3]; 3];
    for (k, row) in x.iter().enumerate() {
        let residual = y[k] - (0..3).map(|c| row[c] * beta[c]).sum::<f64>();
        let score: Vec<f64> = (0..3).map(|c| wn[k] * row[c] * residual).collect();
        for a in 0..3 {
            for b in 0..3 {
                meat[a][b] += score[a] * score[b];
            }
        }
    }
    let variance_tt = (0..3)
        .map(|a| (0..3).map(|b| bread[1][a] * meat[a][b] * bread[b][1]).sum::<f64>())
        .sum::<f64>()
        * (n as f64 / (n as f64 - 3.0));
    let (want_beta, want_se) = (beta[1], variance_tt.sqrt());

    let data =
        TabularData::from_f64_columns([("t", &t[..]), ("y", &y[..]), ("z", &z[..])]).unwrap();
    let run = |weighted: bool| {
        let graph = Dag::from_named_edges(
            antecedent_data::TableView::schema(&data),
            &[("z", "t"), ("z", "y"), ("t", "y")],
        )
        .unwrap();
        let mut estimator = LinearAdjustmentAte::new().with_bootstrap_replicates(0);
        if weighted {
            estimator = estimator
                .with_se_kind(AnalyticSeKind::Hc1)
                .with_sampling_weights(SamplingWeights::new(w.clone()).unwrap());
        }
        let result = Study::tabular(data.clone())
            .graph(graph)
            .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
            .refute(RefuteSuite::None)
            .estimator(estimator)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(19))
            .unwrap();
        result.estimate().as_effect().unwrap().clone()
    };
    let fit = run(true);
    let close = |actual: f64, expected: f64, what: &str| {
        assert!(
            (actual - expected).abs() <= 1e-9 * (1.0 + expected.abs()),
            "{what}: {actual} vs {expected}"
        );
    };
    close(fit.ate, want_beta, "weighted coefficient");
    close(fit.se_analytic(), want_se, "HC1 sandwich with sampling-weighted scores");
    assert_eq!(fit.uncertainty.analytic.kind, Some(AnalyticSeKind::Hc1));
    assert!((run(false).ate - fit.ate).abs() > 1e-4, "the weights must move the estimate");
}

// ------------------------------------------------------------------ exact-quadratic dose row

fn quadratic_level(d: f64) -> f64 {
    1.0 + 0.5 * d + 0.25 * d * d
}

fn quadratic_derivative(d: f64) -> f64 {
    0.5 + 0.5 * d
}

fn quadratic_dose_request(kind: &str, bandwidth: f64) -> DoseGridRequestWire {
    const N: usize = 201;
    let dose: Vec<f64> = (0..N).map(|i| 4.0 * i as f64 / (N - 1) as f64).collect();
    let outcome: Vec<f64> = dose.iter().map(|&d| quadratic_level(d)).collect();
    let contrast = kind == "contrast";
    DoseGridRequestWire {
        design: "randomized_dose".into(),
        quadratic_mean: true,
        functional: DoseFunctionalWire {
            kind: kind.into(),
            from: contrast.then_some(1.0),
            to: contrast.then_some(3.0),
        },
        grid: if contrast { Vec::new() } else { vec![0.5, 1.0, 2.0, 3.5] },
        bandwidth,
        bandwidth_range: (0.1, 1.0),
        minimum_local_ess: 10.0,
        claims: DoseClaimsWire {
            pointwise_level: kind != "derivative",
            derivative: kind == "derivative",
            simultaneous_band: false,
        },
        dose,
        outcome,
        bias_aware: None,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    }
}

#[test]
fn quadratic_dose_row_reproduces_the_polynomial_level_derivative_and_contrast() {
    antecedent::evidence_unit!("capability", "design_based.quadratic_dose_estimate");
    for bandwidth in [0.2, 0.4, 0.8] {
        for kind in ["level", "derivative", "contrast"] {
            let label = format!("{kind} at bandwidth {bandwidth}");
            let sealed = DoseGridFunctional::evaluate(quadratic_dose_request(kind, bandwidth))
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            assert!(sealed.request().quadratic_mean, "{label}: the premise is bound");
            let result = sealed.result();
            assert!(result.smoothing_bias_included, "{label}: zero smoothing bias is derived");
            assert_eq!(result.calibration, "not_measured", "{label}");
            assert_eq!(result.functional, kind, "{label}");
            for p in &result.levels {
                let truth = quadratic_level(p.dose);
                assert!((p.value - truth).abs() < 1e-6, "{label}: {} vs {truth}", p.value);
                assert!(p.smoothing_bias_included && p.calibration == "not_measured", "{label}");
                // Noise-free rows leave a zero residual sandwich and a degenerate interval.
                assert!(p.standard_error >= 0.0 && p.standard_error < 1e-6, "{label}");
                assert!(p.lower <= p.value && p.value <= p.upper, "{label}");
            }
            for p in &result.derivatives {
                let truth = quadratic_derivative(p.dose);
                assert!((p.value - truth).abs() < 1e-5, "{label}: {} vs {truth}", p.value);
                assert!(p.smoothing_bias_included && p.calibration == "not_measured", "{label}");
                assert!(p.standard_error >= 0.0 && p.standard_error < 1e-5, "{label}");
                assert!(p.lower <= p.value && p.value <= p.upper, "{label}");
            }
            assert_eq!(result.levels.len(), usize::from(kind == "level") * 4, "{label}");
            assert_eq!(result.derivatives.len(), usize::from(kind == "derivative") * 4, "{label}");
            assert_eq!(result.contrast.is_some(), kind == "contrast", "{label}");
            if let Some(c) = &result.contrast {
                let truth = quadratic_level(3.0) - quadratic_level(1.0);
                assert!((c.estimate - truth).abs() < 1e-6, "{label}: {} vs {truth}", c.estimate);
                assert!((truth - 3.0).abs() < 1e-12);
                assert!(c.smoothing_bias_included && c.calibration == "not_measured", "{label}");
                assert!(c.standard_error >= 0.0 && c.standard_error < 1e-6, "{label}");
                assert!(c.lower <= c.estimate && c.estimate <= c.upper, "{label}");
            }
        }
    }
}

// ------------------------------------------------------------------ additive-GAM derivative

/// Exact rational strings of the frozen oracle, read as the doubles the rows carry.
fn exact_floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().parse().unwrap()).collect()
}

fn gam_close(got: f64, want: f64, rel: f64, abs: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs() + abs,
        "{what}: got {got:.12e} want {want:.12e}"
    );
}

/// `Phi^-1(0.975)`: the band is published at the estimator's default level 0.95.
const Z975: f64 = 1.959_963_984_540_054;

fn assert_gam_band(
    (lower, upper): (f64, f64),
    value: f64,
    variance: f64,
    (rel, abs): (f64, f64),
    what: &str,
) {
    gam_close(0.5 * (lower + upper), value, 1e-9, 1e-12, &format!("{what} band centre"));
    gam_close(
        0.5 * (upper - lower),
        Z975 * variance.sqrt(),
        rel,
        abs,
        &format!("{what} half-width"),
    );
}

#[test]
fn gam_derivative_study_route_publishes_the_exact_gradient_and_hc2_sandwich_band() {
    antecedent::evidence_unit!("capability", "static_effect.response_gam_derivative");
    let frozen: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/estimate_response_gam_derivative_reference.json"
    ))
    .unwrap();
    for case in frozen["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let t = usize::try_from(case["treatments"].as_u64().unwrap()).unwrap();
        let y: Vec<Vec<f64>> = case["y"].as_array().unwrap().iter().map(exact_floats).collect();
        let (a1, a2, x) =
            (exact_floats(&case["a1"]), exact_floats(&case["a2"]), exact_floats(&case["x"]));
        // Column order, hence variable ids: y1 = 0, y2 = 1, a1 = 2, [a2 = 3], x = 2 + t.
        let mut columns: Vec<(&str, &[f64])> =
            vec![("y1", y[0].as_slice()), ("y2", y[1].as_slice()), ("a1", a1.as_slice())];
        if t == 2 {
            columns.push(("a2", a2.as_slice()));
        }
        columns.push(("x", x.as_slice()));
        let data = TabularData::from_f64_columns(columns.iter().copied()).unwrap();
        let t_ids: Vec<u32> = (0..t).map(|j| 2 + u32::try_from(j).unwrap()).collect();
        let adjuster = 2 + u32::try_from(t).unwrap();
        let mut graph = antecedent_graph::Dag::with_variables(adjuster + 1);
        let mut edges = vec![(adjuster, 0), (adjuster, 1)];
        for &treatment in &t_ids {
            edges.extend([(adjuster, treatment), (treatment, 0), (treatment, 1)]);
        }
        for (from, to) in edges {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let outcomes: Arc<[VariableId]> =
            Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]);
        let treatments: Arc<[VariableId]> =
            t_ids.iter().copied().map(VariableId::from_raw).collect();
        let options = ContinuousResponseOptions {
            nuisance_basis: usize::try_from(case["basis"].as_u64().unwrap()).unwrap(),
            nuisance_lambda: case["lambda"].as_f64().unwrap(),
            ..Default::default()
        };
        // The offset design carries an outcome of 1e5: the backfit stops relative to it.
        let (rel, abs) = if name == "offsets_and_scales" { (3e-5, 2e-4) } else { (1e-6, 0.0) };
        let run = |functional: ResponseFunctional, label: &str| {
            let result = Study::tabular(data.clone())
                .graph(graph.clone())
                .query(CausalQuery::Response(ResponseQuery::new(functional)))
                .estimator(EstimatorId::ResponseGamDerivative)
                .inference(InferenceMode::Frequentist)
                .response_options(options.clone())
                .refute(RefuteSuite::None)
                .build()
                .unwrap_or_else(|e| panic!("{label}: build: {e}"))
                .run(&ExecutionContext::for_tests(811))
                .unwrap_or_else(|e| panic!("{label}: run: {e}"));
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(EstimatorId::ResponseGamDerivative.as_str()),
                "{label}: the additive-GAM derivative ran"
            );
            result
        };
        for point in case["points"].as_array().unwrap() {
            let at: Vec<f64> =
                point["at"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let gradient: Vec<Vec<f64>> =
                point["gradient"].as_array().unwrap().iter().map(exact_floats).collect();
            let band_variance: Vec<Vec<f64>> =
                point["band_variance"].as_array().unwrap().iter().map(exact_floats).collect();
            let directional_variance = exact_floats(&point["directional_variance"]);

            let label = format!("{name} at {at:?} jacobian");
            let result = run(
                ResponseFunctional::Jacobian {
                    outcomes: Arc::clone(&outcomes),
                    treatments: Arc::clone(&treatments),
                    at: Arc::from(at.clone()),
                    scale: DerivativeScale::Identity,
                },
                &label,
            );
            let response = result.response().unwrap_or_else(|| panic!("{label}: no response"));
            let ResponseIdentification::PointIdentified(ResponseValue::Jacobian { values, .. }) =
                &response.estimate
            else {
                panic!("{label}: a Jacobian");
            };
            let ResponseUncertainty::PointwiseBand { lower, upper, level, .. } =
                &response.uncertainty
            else {
                panic!("{label}: the identity-scale Jacobian reports a band");
            };
            assert!((level - 0.95).abs() < 1e-12, "{label}: level {level}");
            assert_eq!(values.len(), 2 * t, "{label}");
            assert_eq!(lower.len(), values.len(), "{label}");
            for (o, row) in gradient.iter().enumerate() {
                for (j, g) in row.iter().enumerate() {
                    let k = o * t + j;
                    gam_close(values[k], *g, rel, abs, &format!("{label} [{o},{j}]"));
                    assert_gam_band(
                        (lower[k], upper[k]),
                        values[k],
                        band_variance[o][j],
                        (rel, abs),
                        &format!("{label} [{o},{j}]"),
                    );
                }
            }

            // The directional derivative is the gradient dotted with the direction.
            let label = format!("{name} at {at:?} directional");
            let direction: Vec<f64> = (0..t).map(|j| if j == 0 { 0.6 } else { -0.8 }).collect();
            let result = run(
                ResponseFunctional::DirectionalDerivative {
                    outcomes: Arc::clone(&outcomes),
                    treatments: Arc::clone(&treatments),
                    at: Arc::from(at.clone()),
                    direction: Arc::from(direction.clone()),
                },
                &label,
            );
            let response = result.response().unwrap_or_else(|| panic!("{label}: no response"));
            let ResponseIdentification::PointIdentified(ResponseValue::Vector(values)) =
                &response.estimate
            else {
                panic!("{label}: a directional derivative is a vector");
            };
            let ResponseUncertainty::PointwiseBand { lower, upper, .. } = &response.uncertainty
            else {
                panic!("{label}: the directional derivative reports a band");
            };
            for (o, row) in gradient.iter().enumerate() {
                let want: f64 = row.iter().zip(&direction).map(|(g, d)| g * d).sum();
                gam_close(values[o], want, rel, abs, &format!("{label} {o}"));
                assert_gam_band(
                    (lower[o], upper[o]),
                    values[o],
                    directional_variance[o],
                    (rel, abs),
                    &format!("{label} {o}"),
                );
            }
        }
    }
}

// ------------------------------------------------------------------ frequentist routes

/// The `draw` table as a study over the backdoor graph `z0, z1 -> t, y` and `t -> y`
/// (variables `t, y, z0, z1` in that order) with the declared AIPW estimator.
fn aipw_study(raw: &Raw, estimator: AipwAte) -> Study {
    let data = TabularData::from_f64_columns([
        ("t", raw.t.as_slice()),
        ("y", raw.y.as_slice()),
        ("z0", raw.z[0].as_slice()),
        ("z1", raw.z[1].as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(2, 0), (3, 0), (2, 1), (3, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
}

/// The ridge-penalized propensity study recovers the planted effect 2 within four standard
/// errors, and its published point is the mean of the contrast of its own cross-fitted scores.
#[test]
fn penalized_propensity_study_recovers_the_planted_effect_and_publishes_its_score_mean() {
    antecedent::evidence_unit!("capability", "design_based.penalized_propensity_aipw");
    let penalized = AipwAte {
        propensity: PropensityNuisance::ridge_logistic(RidgeTuning::new(&[0.1, 1.0], 2).unwrap()),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0);
    let raw = draw(400, 7);
    let result = aipw_study(&raw, penalized).run(&ExecutionContext::for_tests(7)).unwrap();
    let effect = result.estimate().as_effect().unwrap();
    let table = score_table(effect);
    let contrast: Vec<f64> =
        table.column(0).unwrap().iter().zip(table.column(1).unwrap()).map(|(c, t)| t - c).collect();
    let mean = contrast.iter().sum::<f64>() / contrast.len() as f64;
    assert!((effect.ate - mean).abs() < 1e-12, "{} vs {mean}", effect.ate);
    let se = effect.se_analytic();
    assert!(se > 0.0 && se < 0.5, "se {se}");
    assert!(
        (effect.ate - 2.0).abs() < 4.0 * se,
        "ate {} against the planted 2 (se {se})",
        effect.ate
    );
}

/// The two-by-two logistic standardization: with no adjustment the standardized risks are the
/// arm proportions 0.3 and 0.6, the coefficients their log odds and the slope variance
/// `1 / (n1 p1 q1) + 1 / (n0 p0 q0)`.
#[test]
fn recipe_logistic_standardization_equals_the_two_by_two_table() {
    use antecedent::analysis::recipe_glm::{logistic_provider, logistic_standardized_effect};
    antecedent::evidence_unit!("capability", "design_based.recipe_logistic_standardization");
    let treatment: Vec<f64> = (0..200).map(|i| f64::from(i >= 100)).collect();
    let response: Vec<f64> =
        (0..200).map(|i| f64::from((i % 100) < if i < 100 { 30 } else { 60 })).collect();
    let data =
        TabularData::from_f64_columns([("t", &treatment[..]), ("y", &response[..])]).unwrap();
    let provider = logistic_provider(1, "logistic").unwrap();
    let fit = logistic_standardized_effect(
        &data,
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        &[],
        &provider,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let logit = |p: f64| (p / (1.0 - p)).ln();
    let want = [
        0.3,
        0.6,
        0.3,
        logit(0.3),
        logit(0.6) - logit(0.3),
        1.0 / (100.0 * 0.6 * 0.4) + 1.0 / (100.0 * 0.3 * 0.7),
    ];
    let got = [
        fit.effect,
        fit.treated_mean,
        fit.control_mean,
        fit.coefficients[0],
        fit.coefficients[1],
        fit.covariance[3],
    ];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-6, "{got:?} vs {want:?}");
    }
}

/// The arm-standardized risk of a frequency table indexed `4 t + 2 z + y`:
/// `sum_z P(z) P(y = 1 | t, z)`.
fn standardized_risk(counts: &[u64; 8], arm: usize) -> f64 {
    let total = counts.iter().sum::<u64>() as f64;
    (0..2)
        .map(|z| {
            let z_mass = (0..2)
                .flat_map(|t| (0..2).map(move |y| (t, y)))
                .map(|(t, y)| counts[t * 4 + z * 2 + y])
                .sum::<u64>() as f64
                / total;
            let cell = |y: usize| counts[arm * 4 + z * 2 + y] as f64;
            z_mass * cell(1) / (cell(0) + cell(1))
        })
        .sum()
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The finite-discrete contrast of a supplied frequency table is the arm-standardized risk
/// difference, and over two equally weighted draws its posterior mean is their average and its
/// equal-tailed bounds are the draws' extremes.
#[test]
fn finite_discrete_contrast_equals_the_arm_standardized_table() {
    antecedent::evidence_unit!("capability", "static_effect.finite_discrete_contrast_estimate");
    const SUPPLIED: [u64; 8] = [40, 10, 12, 18, 9, 21, 15, 25];
    const DRAW_A: [u64; 8] = [30, 12, 12, 16, 10, 20, 14, 26];
    const DRAW_B: [u64; 8] = [28, 14, 16, 12, 12, 18, 10, 30];
    let report = antecedent::analysis::finite_discrete_contrast(
        SUPPLIED,
        [(DRAW_A, 0.5), (DRAW_B, 0.5)],
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let effect = |counts: &[u64; 8]| standardized_risk(counts, 1) - standardized_risk(counts, 0);
    let (a, b) = (effect(&DRAW_A), effect(&DRAW_B));
    assert!((report.plug_in_effect - effect(&SUPPLIED)).abs() < 1e-12);
    assert!((report.posterior_mean - 0.5 * (a + b)).abs() < 1e-12);
    assert!((report.posterior_lower - a.min(b)).abs() < 1e-12);
    assert!((report.posterior_upper - a.max(b)).abs() < 1e-12);
}

/// Groups a = [1, 3], b = [4, 6, 5], c = [9, 7, 11, 9]: group means 2, 5, 9 and residual
/// variance 2, so `b - a = 3` has variance 5/3, `c - a = 7` has 3/2 and `c - b = 4` has 7/6;
/// the level covariance `[[5/3, 1], [1, 3/2]]` gives the omnibus Wald statistic 319/9 on two
/// degrees of freedom, whose tail is `exp(-W / 2)`.
#[test]
fn categorical_treatment_publishes_the_group_mean_contrasts_and_omnibus() {
    use antecedent::analysis::categorical_treatment::{
        CategoricalSpecWire, CategoricalTreatment, CategoricalTreatmentRequest, CovarianceKindWire,
        LevelScaleWire,
    };
    use antecedent::analysis::vector_treatment::AdjustmentColumnRequest;
    antecedent::evidence_unit!("capability", "design_based.categorical_treatment_declared");
    let rows = [
        ("c", 9.0),
        ("a", 1.0),
        ("b", 4.0),
        ("c", 7.0),
        ("b", 6.0),
        ("a", 3.0),
        ("c", 11.0),
        ("b", 5.0),
        ("c", 9.0),
    ];
    let request = CategoricalTreatmentRequest {
        outcome: rows.iter().map(|row| row.1).collect(),
        row_snapshot: "snap".into(),
        adjustment: Vec::<AdjustmentColumnRequest>::new(),
        levels: rows.iter().map(|row| row.0.to_string()).collect(),
        spec: CategoricalSpecWire {
            declared_levels: vec!["a".into(), "b".into(), "c".into()],
            scale: LevelScaleWire::Unordered,
            reference: "a".into(),
            min_level_rows: 2,
            pairwise: vec![("b".into(), "c".into())],
            monotonicity: None,
            covariance: CovarianceKindWire::ModelBased,
        },
    };
    let result = CategoricalTreatment::evaluate_with(
        &request,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("categorical")
    .report()
    .result;
    let truth = [(3.0, 5.0 / 3.0), (7.0, 1.5), (4.0, 7.0 / 6.0)];
    let reported: Vec<(f64, f64, f64)> = result
        .level_contrasts
        .iter()
        .map(|c| (c.estimate, c.standard_error, c.z))
        .chain(result.pairwise.iter().map(|c| (c.estimate, c.standard_error, c.z)))
        .collect();
    assert_eq!(reported.len(), 3);
    for ((estimate, se, z), (value, variance)) in reported.into_iter().zip(truth) {
        assert!((estimate - value).abs() < 1e-12, "estimate {estimate} vs {value}");
        assert!((se - f64::sqrt(variance)).abs() < 1e-12, "se {se} vs {}", f64::sqrt(variance));
        assert!((z - value / f64::sqrt(variance)).abs() < 1e-9, "z {z}");
    }
    let wald = 319.0 / 9.0;
    assert!((result.omnibus.statistic - wald).abs() < 1e-9, "{}", result.omnibus.statistic);
    assert_eq!(result.omnibus.degrees_of_freedom, 2);
    assert!((result.omnibus.p_value / (-wald / 2.0).exp() - 1.0).abs() < 1e-9);
}

// ------------------------------------------------------------ sample-split effect

/// `SplitMix64` uniform and Box-Muller normal stream of `sample_split_effect_facade.rs`.
struct SplitMix(u64);

impl SplitMix {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (f64::from(u32::try_from(z >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Linear-Gaussian collider SCM `z1 -> x <- w`, `x -> y <- z3`, `w -> y` with effect 1.2 of x
/// on y; columns in the order `z1, w, x, y, z3`.
fn split_collider_columns(seed: u64, rows: usize) -> [Vec<f64>; 5] {
    let mut rng = SplitMix(seed);
    let mut columns: [Vec<f64>; 5] = Default::default();
    for _ in 0..rows {
        let (a, b, c) = (rng.normal(), rng.normal(), rng.normal());
        let t = 0.8 * a - 0.6 * b + rng.normal();
        let o = 1.2 * t + 1.4 * b + 0.8 * c + rng.normal();
        for (column, value) in columns.iter_mut().zip([a, b, t, o, c]) {
            column.push(value);
        }
    }
    columns
}

/// The compiled sample-split effect (`Study::compile_split_effect_source`, measured replay) on
/// the planted collider SCM (1200 rows, split seed 17, discovery seed 4242) adjusts for the
/// treatment's true parents `{z1, w}` and publishes the treatment coefficient of the ordinary
/// least-squares fit of `y` on `(1, x, z1, w)` over the analysis half, solved here by the normal
/// equations with Gaussian elimination (agreement to 1e-10 relative: Householder QR against
/// normal equations on a well-conditioned design). The interval half-width is the hand
/// standard error `sqrt(RSS / (n - 4) * (X'X)^-1[x, x])` times the Student 0.975 quantile on
/// `n - 4` degrees of freedom from the four-term Cornish-Fisher expansion (truncation below
/// 1e-11 at 596 degrees of freedom), to 1e-8 relative (room for the route's bisected quantile;
/// one degree of freedom moves the quantile by 3e-6 relative). The analysis rows are the seeded
/// permutation the source declares.
#[test]
fn compiled_split_effect_publishes_the_hand_least_squares_fit_on_the_analysis_half() {
    let ctx = ExecutionContext::for_tests(4_242);
    let (rows, split_seed) = (1_200, 17);
    let columns = split_collider_columns(4, rows);
    let names = ["z1", "w", "x", "y", "z3"];
    let data =
        TabularData::from_f64_columns(names.iter().copied().zip(columns.iter().map(Vec::as_slice)))
            .unwrap();
    let source = antecedent::analysis::sample_split_effect::estimate_effect_on_split(
        &data,
        VariableId::from_raw(2),
        VariableId::from_raw(3),
        split_seed,
        &ctx,
    )
    .expect("the collider is fully oriented on the discovery half");
    let compiled = Study::compile_split_effect_source(source.source_artifact(), &ctx)
        .expect("the split effect compiles");
    let measured = compiled.measure(&ctx).expect("the measured replay");
    antecedent::evidence_unit!("capability", "structural.sample_split_effect");
    let report = measured.report();
    assert_eq!(report.scalars.len(), 1);
    let scalar = &report.scalars[0];
    assert_eq!(scalar.name, "effect");

    // The adjustment set is the planted parents of x: z1 (column 0) and w (column 1).
    assert_eq!(report.validated_scope["adjustment_set"], serde_json::json!([0, 1]));

    // The analysis half of the declared seeded permutation.
    let (_, analysis) = antecedent_discovery::selective::reuse::SplitRule::SeededPermutation {
        seed: split_seed,
        discovery_fraction: 0.5,
    }
    .assign(rows)
    .expect("a split");
    assert_eq!(report.validated_scope["analysis_rows"], serde_json::json!(analysis.len()));
    let (x, y, z1, w) = (&columns[2], &columns[3], &columns[0], &columns[1]);
    let design: Vec<[f64; 4]> = analysis.iter().map(|&r| [1.0, x[r], z1[r], w[r]]).collect();
    let response: Vec<f64> = analysis.iter().map(|&r| y[r]).collect();
    let mut gram = vec![vec![0.0; 4]; 4];
    let mut moment = vec![0.0; 4];
    for (row, target) in design.iter().zip(&response) {
        for i in 0..4 {
            moment[i] += row[i] * target;
            for j in 0..4 {
                gram[i][j] += row[i] * row[j];
            }
        }
    }
    let beta = solve(gram.clone(), moment);
    let rss: f64 = design
        .iter()
        .zip(&response)
        .map(|(row, target)| {
            let fitted: f64 = row.iter().zip(&beta).map(|(a, b)| a * b).sum();
            (target - fitted).powi(2)
        })
        .sum();
    let df = (analysis.len() - 4) as f64;
    let se = (rss / df * inverse(&gram)[1][1]).sqrt();
    assert!(
        (scalar.point - beta[1]).abs() <= 1e-10 * beta[1].abs(),
        "{} vs hand {}",
        scalar.point,
        beta[1]
    );
    let z = Z975;
    let quantile = z
        + (z.powi(3) + z) / (4.0 * df)
        + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * df.powi(2))
        + (3.0 * z.powi(7) + 19.0 * z.powi(5) + 17.0 * z.powi(3) - 15.0 * z) / (384.0 * df.powi(3));
    let half = quantile * se;
    assert!(((scalar.upper - scalar.point) - half).abs() <= 1e-8 * half);
    assert!(((scalar.point - scalar.lower) - half).abs() <= 1e-8 * half);
    antecedent_test_support::assert_bits_eq(scalar.level, 0.95);
}
