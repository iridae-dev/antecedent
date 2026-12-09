//! Cluster-aware cross-fitted AIPW: whole clusters own their folds, the variance is a
//! sandwich over cluster sums (checked against sums written here) and is the published
//! standard error, and few clusters, a bootstrap or SE-kind request and an out-of-scope
//! population are refused with
//! registered reason codes. The dyadic (two-way) unit has whole-component folds and the
//! Cameron-Gelbach-Miller variance, checked against sums and a closed form written here;
//! the structures it does not cover stay typed refusals.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "test fixtures index small literals and build dense designs element by element"
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec,
    RoleHint, SmallRoleSet, StreamDomain, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_estimate::posterior_mean::{
    PosteriorRequest, ScoreNamespace, score_contrast_posterior,
};
use antecedent_estimate::{
    AipwAte, AipwWorkspace, ClusterDml, EffectEstimate, EstimationError, IndependenceUnit,
    ScoreColumn, ScoreTable,
};
use antecedent_estimate::{
    OverlapPolicy, PropensityNuisance, RidgeTuning, cluster_fold_plan,
    flexible_learner_dependence_refusal, provenance_withholds_interval,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::standard_normal;

const FOLDS: usize = 5;

/// Raw columns of one clustered data set; `cluster[i]` is the label of row `i` (the first
/// endpoint of a dyad) and `second[i]` its second endpoint (empty for one-way data).
#[derive(Clone)]
struct Raw {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<Vec<f64>>,
    cluster: Vec<u32>,
    second: Vec<u32>,
}

impl Raw {
    fn permuted(&self, order: &[usize]) -> Self {
        let pick = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<_>>();
        Self {
            t: pick(&self.t),
            y: pick(&self.y),
            z: self.z.iter().map(|c| pick(c)).collect(),
            cluster: order.iter().map(|&i| self.cluster[i]).collect(),
            second: if self.second.is_empty() {
                Vec::new()
            } else {
                order.iter().map(|&i| self.second[i]).collect()
            },
        }
    }
}

/// `groups` clusters of `size` rows. Each cluster has a shared covariate shift, a shared
/// outcome shock and its own treatment effect `2 + u_g` (`u_g ~ N(0, 1)`), so rows of a cluster
/// are dependent. `Y = (2 + u_g) T + z0 + shock + noise`: the true average effect is 2.
fn draw(groups: usize, size: usize, seed: u64) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE4);
    let n = groups * size;
    let mut raw = Raw {
        t: vec![0.0; n],
        y: vec![0.0; n],
        z: vec![vec![0.0; n]; 2],
        cluster: vec![0; n],
        second: Vec::new(),
    };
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

/// Offset that keeps second-endpoint labels in a namespace of their own.
const SECOND: u32 = 1_000_000;

/// `blocks` connected components, each the full grid of `na` first endpoints by `nb` second
/// endpoints (one row per pair), so every endpoint repeats across rows. The outcome carries a
/// shock per first endpoint and one per second endpoint, `Y = 2 T + z0 + 0.5 z1 + u_a + v_b +
/// noise`, so rows sharing either endpoint are dependent; the true average effect is 2.
fn draw_two_way(blocks: usize, na: usize, nb: usize, seed: u64) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE4B);
    let mut raw =
        Raw { t: vec![], y: vec![], z: vec![vec![], vec![]], cluster: vec![], second: vec![] };
    for k in 0..blocks {
        let u: Vec<f64> = (0..na).map(|_| 1.2 * standard_normal(&mut rng)).collect();
        let v: Vec<f64> = (0..nb).map(|_| 1.2 * standard_normal(&mut rng)).collect();
        for i in 0..na {
            for j in 0..nb {
                let z0 = 0.5 * u[i] + standard_normal(&mut rng);
                let z1 = standard_normal(&mut rng);
                let eta = 0.6 * z0 - 0.4 * z1;
                let t = f64::from(u8::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp())));
                raw.t.push(t);
                raw.z[0].push(z0);
                raw.z[1].push(z1);
                raw.y.push(2.0 * t + z0 + 0.5 * z1 + u[i] + v[j] + 0.5 * standard_normal(&mut rng));
                raw.cluster.push(u32::try_from(k * na + i).unwrap());
                raw.second.push(SECOND + u32::try_from(k * nb + j).unwrap());
            }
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

fn declared(raw: &Raw, min_clusters: usize) -> AipwAte {
    AipwAte { cluster_dml: Some(ClusterDml::new(min_clusters).unwrap()), ..AipwAte::new() }
        .with_bootstrap_replicates(0)
        .with_cluster_ids(raw.cluster.clone())
}

fn declared_two_way(raw: &Raw, min_clusters: usize, per_fold: usize) -> AipwAte {
    AipwAte {
        cluster_ids_second: Some(raw.second.clone()),
        cluster_dml: Some(ClusterDml::dyadic(min_clusters, per_fold).unwrap()),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0)
    .with_cluster_ids(raw.cluster.clone())
}

fn run(est: &AipwAte, raw: &Raw, seed: u64) -> Result<EffectEstimate, EstimationError> {
    let (data, estimand, query) = build(raw);
    let problem = est.prepare(&data, &estimand, &query)?;
    est.fit_kernel(
        &problem,
        &mut AipwWorkspace::default(),
        &ExecutionContext::for_tests(seed),
        AssumptionSet::new(),
    )
}

fn table(estimate: &EffectEstimate) -> &ScoreTable {
    estimate.scores.table.as_ref().expect("the cluster-DML route keeps its score table")
}

fn code_of(error: &EstimationError, code: &str) {
    assert!(error.to_string().contains(code), "expected {code}, got {error}");
}

/// Hand-computed cluster-sandwich standard error of the contrast scores of `table`:
/// `sqrt(G / (G - 1) * sum_g S_g^2) / n` with `S_g` the cluster sum of `psi_i - mean(psi)`.
fn oracle_cluster_se(table: &ScoreTable, clusters: &[u32]) -> f64 {
    let n = table.n_rows;
    let psi: Vec<f64> = (0..n).map(|i| table.scores[n + i] - table.scores[i]).collect();
    let mean = psi.iter().sum::<f64>() / n as f64;
    let mut sums: BTreeMap<u32, f64> = BTreeMap::new();
    for i in 0..n {
        *sums.entry(clusters[i]).or_insert(0.0) += psi[i] - mean;
    }
    let g = sums.len() as f64;
    let sum_sq: f64 = sums.values().map(|s| s * s).sum();
    (g / (g - 1.0) * sum_sq).sqrt() / n as f64
}

// ---- positive: truth, ownership, replay -----------------------------------------------------

/// The published result is a point, a score table and the cluster-sandwich standard error
/// (never the iid covariance, influence or score inference); the table names whole-cluster
/// folds; the wire form round-trips and keeps the marker.
#[test]
fn a_cluster_dml_fit_publishes_the_cluster_sandwich_se_but_no_iid_covariance() {
    let raw = draw(30, 10, 7);
    let est = declared(&raw, 10);
    let fit = run(&est, &raw, 2).unwrap();
    assert!(fit.ate.is_finite());
    assert_eq!(fit.uncertainty.analytic.kind, Some(antecedent_estimate::AnalyticSeKind::Cluster));
    let oracle = oracle_cluster_se(table(&fit), &raw.cluster);
    assert!(
        (fit.se_analytic() - oracle).abs() <= 1e-12 * oracle,
        "{} vs {oracle}",
        fit.se_analytic()
    );
    assert!(fit.joint.covariance.is_none());
    assert!(fit.scores.inference.is_none());
    assert!(fit.scores.influence.is_none());
    assert_eq!(fit.crossfit.folds, Some(FOLDS));
    assert!(fit.crossfit.seed.is_some());

    let t = table(&fit);
    // The point is the score-contrast mean exactly.
    let n = t.n_rows;
    let mean: f64 = (0..n).map(|i| t.scores[n + i] - t.scores[i]).sum::<f64>() / n as f64;
    assert!((fit.ate - mean).abs() < 1e-12);
}

// ---- variance: independent oracle and closed form -------------------------------------------

/// The receipt's cluster-sandwich standard error equals cluster sums written in this test from
/// the table's own scores, and exceeds the iid standard error when clusters share a shock.
#[test]
fn the_cluster_sandwich_equals_hand_computed_cluster_sums() {
    let raw = draw(60, 20, 21);
    let est = declared(&raw, 20);
    let fit = run(&est, &raw, 4).unwrap();
    let t = table(&fit);
    let receipt = est.cluster_dml.unwrap().receipt(t, &raw.cluster, None).unwrap();
    let oracle = oracle_cluster_se(t, &raw.cluster);
    assert!(
        (receipt.cluster_sandwich_se - oracle).abs() <= 1e-12 * oracle,
        "{} vs {oracle}",
        receipt.cluster_sandwich_se
    );
    assert_eq!(receipt.independence_unit, IndependenceUnit::Cluster);
    assert_eq!((receipt.n_clusters, receipt.n_rows, receipt.folds), (60, 1_200, FOLDS));
    assert_eq!(receipt.min_clusters, 20);
    // A BLAKE3 digest in hex: 32 bytes, 64 characters.
    assert_eq!(receipt.unit_digest.len(), 64);
    // The digest is a function of the label set, not of row order.
    let reversed: Vec<u32> = raw.cluster.iter().rev().copied().collect();
    let flipped = ScoreTable {
        fold_ids: t.fold_ids.iter().rev().copied().collect::<Vec<_>>().into(),
        scores: {
            let n = t.n_rows;
            (0..2)
                .flat_map(|c| (0..n).rev().map(move |i| (c, i)))
                .map(|(c, i)| t.scores[c * n + i])
                .collect::<Vec<_>>()
                .into()
        },
        ..t.clone()
    };
    let flipped_receipt = est.cluster_dml.unwrap().receipt(&flipped, &reversed, None).unwrap();
    assert_eq!(flipped_receipt.unit_digest, receipt.unit_digest);
    assert!((flipped_receipt.cluster_sandwich_se - receipt.cluster_sandwich_se).abs() < 1e-12);

    // Shared cluster shocks make the cluster-sandwich standard error larger than the iid one.
    let n = t.n_rows as f64;
    let psi: Vec<f64> = (0..t.n_rows).map(|i| t.scores[t.n_rows + i] - t.scores[i]).collect();
    let mean = psi.iter().sum::<f64>() / n;
    let iid_se = (psi.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
    assert!(
        receipt.cluster_sandwich_se > 1.3 * iid_se,
        "{} vs {iid_se}",
        receipt.cluster_sandwich_se
    );
}

/// A table whose per-row contrast scores are exactly `+-1` by cluster has a closed-form
/// cluster variance: 12 clusters of 5 rows, `psi = c_g = (-1)^g`, mean 0, `S_g = +-5`,
/// `sum S_g^2 = 300`, so `Var = (12 / 11) * 300 / 60^2 = 1 / 11`.
#[test]
fn the_cluster_variance_has_its_closed_form_on_deterministic_scores() {
    let (groups, size) = (12usize, 5usize);
    let n = groups * size;
    let clusters: Vec<u32> = (0..n).map(|i| u32::try_from(i / size).unwrap()).collect();
    let psi: Vec<f64> = (0..n).map(|i| if (i / size) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let mut scores = vec![0.0; n];
    scores.extend(psi.iter().copied());
    let table = ScoreTable {
        observed_arm: vec![0; n].into(),
        propensities: vec![0.5; 2 * n].into(),
        observed_outcome: vec![0.0; n].into(),
        n_rows: n,
        row_index: (0..n)
            .map(|i| antecedent_data::GlobalId::new(u64::try_from(i).unwrap()))
            .collect::<Vec<_>>()
            .into(),
        fold_ids: clusters.iter().map(|c| c % 5).collect::<Vec<_>>().into(),
        n_folds: 5,
        scores: scores.into(),
        columns: Arc::from([
            ScoreColumn { arm: 0, threshold: None },
            ScoreColumn { arm: 1, threshold: None },
        ]),
        adjustment_set: Arc::from([]),
        nuisance_provenance: Arc::from("closed-form fixture"),
        propensity_clip: None,
        treatment: VariableId::from_raw(0),
        intervened: Arc::from([]),
        preparation: None,
    };
    let spec = ClusterDml::new(10).unwrap();
    let receipt = spec.receipt(&table, &clusters, None).unwrap();
    let expected = (1.0_f64 / 11.0).sqrt();
    assert!(
        (receipt.cluster_sandwich_se - expected).abs() < 1e-14,
        "{} vs {expected}",
        receipt.cluster_sandwich_se
    );
    // With every row its own cluster the same scores give the HC1-type iid value instead.
    let singletons: Vec<u32> = (0..u32::try_from(n).unwrap()).collect();
    let mut one_per_row = table.clone();
    one_per_row.fold_ids = singletons.iter().map(|c| c % 5).collect::<Vec<_>>().into();
    let iid = spec.receipt(&one_per_row, &singletons, None).unwrap();
    let iid_expected = ((n as f64 / (n as f64 - 1.0)) * n as f64).sqrt() / n as f64;
    assert!((iid.cluster_sandwich_se - iid_expected).abs() < 1e-14);
    assert!(receipt.cluster_sandwich_se > 2.0 * iid.cluster_sandwich_se);
}

// ---- negative: dependence, few clusters, closed options -------------------------------------

// ---- dyadic (two-way) unit ------------------------------------------------------------------

/// A hand-built score table whose contrast scores are `psi` (arm columns `0` and `psi`) and
/// whose rows sit in the given folds.
fn contrast_table(psi: &[f64], fold_ids: Vec<u32>) -> ScoreTable {
    let n = psi.len();
    let mut scores = vec![0.0; n];
    scores.extend(psi.iter().copied());
    ScoreTable {
        observed_arm: vec![0; n].into(),
        propensities: vec![0.5; 2 * n].into(),
        observed_outcome: vec![0.0; n].into(),
        n_rows: n,
        row_index: (0..n)
            .map(|i| antecedent_data::GlobalId::new(u64::try_from(i).unwrap()))
            .collect::<Vec<_>>()
            .into(),
        fold_ids: fold_ids.into(),
        n_folds: 5,
        scores: scores.into(),
        columns: Arc::from([
            ScoreColumn { arm: 0, threshold: None },
            ScoreColumn { arm: 1, threshold: None },
        ]),
        adjustment_set: Arc::from([]),
        nuisance_provenance: Arc::from("two-way fixture"),
        propensity_clip: None,
        treatment: VariableId::from_raw(0),
        intervened: Arc::from([]),
        preparation: None,
    }
}

/// Hand-computed two-way variance of `psi` (Cameron-Gelbach-Miller): sums of the centered
/// scores over first-endpoint clusters, second-endpoint clusters and (first, second) cells,
/// each sandwich scaled by `G / (G - 1)`, combined as `V_a + V_b - V_ab`, then `sqrt(V) / n`.
fn oracle_two_way_se(psi: &[f64], first: &[u32], second: &[u32]) -> f64 {
    let n = psi.len();
    let mean = psi.iter().sum::<f64>() / n as f64;
    let mut by_a: BTreeMap<u32, f64> = BTreeMap::new();
    let mut by_b: BTreeMap<u32, f64> = BTreeMap::new();
    let mut by_ab: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for i in 0..n {
        *by_a.entry(first[i]).or_insert(0.0) += psi[i] - mean;
        *by_b.entry(second[i]).or_insert(0.0) += psi[i] - mean;
        *by_ab.entry((first[i], second[i])).or_insert(0.0) += psi[i] - mean;
    }
    let sandwich = |sums: Vec<f64>| {
        let g = sums.len() as f64;
        g / (g - 1.0) * sums.iter().map(|s| s * s).sum::<f64>()
    };
    let v = sandwich(by_a.into_values().collect()) + sandwich(by_b.into_values().collect())
        - sandwich(by_ab.into_values().collect());
    v.max(0.0).sqrt() / n as f64
}

/// The two-way receipt equals sums written in this test from the table's own scores, and its
/// counts and reference convention are the declared ones (`min(G_a, G_b) - 1` degrees).
#[test]
fn the_two_way_variance_equals_hand_computed_cgm_sums() {
    let raw = draw_two_way(30, 3, 4, 21);
    let est = declared_two_way(&raw, 20, 4);
    let fit = run(&est, &raw, 4).unwrap();
    let t = table(&fit);
    let receipt = est.cluster_dml.unwrap().receipt(t, &raw.cluster, Some(&raw.second)).unwrap();
    let n = t.n_rows;
    let psi: Vec<f64> = (0..n).map(|i| t.scores[n + i] - t.scores[i]).collect();
    let oracle = oracle_two_way_se(&psi, &raw.cluster, &raw.second);
    assert!(
        (receipt.cluster_sandwich_se - oracle).abs() <= 1e-12 * oracle,
        "{} vs {oracle}",
        receipt.cluster_sandwich_se
    );
    assert_eq!(receipt.independence_unit, IndependenceUnit::Dyad);
    assert_eq!(
        (receipt.n_clusters, receipt.n_clusters_second, receipt.n_components),
        (90, Some(120), Some(30))
    );
    assert_eq!((receipt.reference_df, receipt.n_rows, receipt.folds), (89, 360, FOLDS));
    // A cluster-unit receipt refuses a second label set instead of ignoring it.
    let first_only = ClusterDml::new(20).unwrap();
    let error = first_only.receipt(t, &raw.cluster, Some(&raw.second)).unwrap_err();
    code_of(&error, antecedent_core::reason_details::cluster_dml::SECOND_IDS_UNEXPECTED);
    assert!(error.to_string().contains("a cluster unit takes one label per row"), "{error}");
}

/// A deterministic fixture with repeated endpoints in a 12 by 12 grid, `psi = alpha_a + beta_b`
/// with alternating `+-1` effects: the centered mean is zero, `S_a = +-12`, `S_b = +-12`,
/// each cell sum is `psi` itself (`+-2` on the diagonal pattern, 72 of 144 cells), so
/// `V_a = V_b = (12/11) 1728`, `V_ab = (144/143) 288` and `V = 24/143` after dividing by
/// `n^2 = 144^2`. No Monte Carlo.
#[test]
fn the_two_way_variance_has_its_closed_form_on_a_repeated_endpoint_grid() {
    let g = 12u32;
    let (mut first, mut second, mut psi) = (vec![], vec![], vec![]);
    for a in 0..g {
        for b in 0..g {
            first.push(a);
            second.push(100 + b);
            let alpha = if a % 2 == 0 { 1.0 } else { -1.0 };
            let beta = if b % 2 == 0 { 1.0 } else { -1.0 };
            psi.push(alpha + beta);
        }
    }
    // The grid is one connected component: every row sits in one fold.
    let table = contrast_table(&psi, vec![0; psi.len()]);
    let spec = ClusterDml::dyadic(10, 2).unwrap();
    let receipt = spec.receipt(&table, &first, Some(&second)).unwrap();
    let expected = (24.0_f64 / 143.0).sqrt();
    assert!(
        (receipt.cluster_sandwich_se - expected).abs() < 1e-14,
        "{} vs {expected}",
        receipt.cluster_sandwich_se
    );
    assert!((oracle_two_way_se(&psi, &first, &second) - expected).abs() < 1e-14);
    assert_eq!((receipt.n_components, receipt.reference_df), (Some(1), 11));
}

// ---- cluster-summed joint covariance (retarget of a cluster-DML table) -----------------------

/// Hand calculation on a fixed table: ten clusters of two rows, `psi_a = (-1)^g` and
/// `psi_b = +1` for `g < 5`, `-1` otherwise (both mean zero). The cluster sums are
/// `S_a = 2 (-1)^g` and `S_b = +-2`, so `sum S_a^2 = sum S_b^2 = 40`, `sum S_a S_b = 8` and, with
/// `G/(G-1) = 10/9` and `n = 20`, `Var_a = Var_b = (10/9) 40 / 400 = 1/9` and
/// `Cov_ab = (10/9) 8 / 400 = 1/45`. The iid Gram of the same columns would be `sum psi^2 /
/// (n (n - 1)) = 20 / 380`, so the cluster structure matters.
#[test]
fn the_cluster_summed_covariance_matches_a_hand_calculation_on_a_fixed_table() {
    let clusters: Vec<u32> = (0..10u32).flat_map(|g| [g, g]).collect();
    let a: Vec<f64> = (0..10).flat_map(|g| [f64::from(1 - 2 * (g % 2)); 2]).collect();
    let b: Vec<f64> = (0..10).flat_map(|g| [if g < 5 { 1.0 } else { -1.0 }; 2]).collect();
    let spec = ClusterDml::new(10).unwrap();
    let cov = spec.influence_covariance(&[&a, &b], &clusters, None).unwrap();
    assert!((cov.get(0, 0) - 1.0 / 9.0).abs() < 1e-12, "{}", cov.get(0, 0));
    assert!((cov.get(1, 1) - 1.0 / 9.0).abs() < 1e-12, "{}", cov.get(1, 1));
    assert!((cov.get(0, 1) - 1.0 / 45.0).abs() < 1e-12, "{}", cov.get(0, 1));
    assert_eq!(cov.get(0, 1).to_bits(), cov.get(1, 0).to_bits());
    assert!((20.0_f64 / 380.0 - cov.get(0, 0)).abs() > 0.05);
    assert_eq!(spec.reference_df(&clusters, None), 9);
    // Labels that do not match the unit, or too few clusters, are typed refusals.
    let error = spec.influence_covariance(&[&a], &clusters, Some(&clusters)).unwrap_err();
    code_of(&error, antecedent_core::reason_details::cluster_dml::SECOND_IDS_UNEXPECTED);
    assert!(error.to_string().contains("do not match the declared independence unit"), "{error}");
    let few: Vec<u32> = (0..9u32).flat_map(|g| [g, g]).collect();
    code_of(&spec.influence_covariance(&[&a[..18]], &few, None).unwrap_err(), "too_few_clusters");
}

/// On a real cluster-DML table the cluster covariance of the (uniform-weight) contrast column
/// is the receipt's squared standard error, one-way and two-way, and a column's cross term with
/// itself-plus-another equals the bilinear cluster sums written here.
#[test]
fn the_cluster_covariance_diagonal_is_the_receipt_variance() {
    let raw = draw(60, 20, 21);
    let est = declared(&raw, 20);
    let fit = run(&est, &raw, 4).unwrap();
    let t = table(&fit);
    let n = t.n_rows;
    let mean = (0..n).map(|i| t.scores[n + i] - t.scores[i]).sum::<f64>() / n as f64;
    let psi: Vec<f64> = (0..n).map(|i| t.scores[n + i] - t.scores[i] - mean).collect();
    let spec = est.cluster_dml.unwrap();
    let cov = spec.influence_covariance(&[&psi], &raw.cluster, None).unwrap();
    let receipt = spec.receipt(t, &raw.cluster, None).unwrap();
    let se = receipt.cluster_sandwich_se;
    assert!((cov.get(0, 0) - se * se).abs() <= 1e-12 * se * se);
    // Cross term with the arm-1 score column against bilinear cluster sums.
    let other: Vec<f64> = (0..n).map(|i| t.scores[n + i]).collect();
    let other_mean = other.iter().sum::<f64>() / n as f64;
    let other: Vec<f64> = other.iter().map(|v| v - other_mean).collect();
    let both = spec.influence_covariance(&[&psi, &other], &raw.cluster, None).unwrap();
    let mut sums: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for i in 0..n {
        let entry = sums.entry(raw.cluster[i]).or_default();
        entry.0 += psi[i];
        entry.1 += other[i];
    }
    let g = sums.len() as f64;
    let bilinear = g / (g - 1.0) * sums.values().map(|(x, y)| x * y).sum::<f64>() / (n * n) as f64;
    assert!((both.get(0, 1) - bilinear).abs() <= 1e-10 * (1.0 + bilinear.abs()));

    // Two-way: the diagonal is the two-way receipt variance.
    let raw = draw_two_way(30, 3, 4, 3);
    let est = declared_two_way(&raw, 20, 4);
    let fit = run(&est, &raw, 4).unwrap();
    let t = table(&fit);
    let n = t.n_rows;
    let mean = (0..n).map(|i| t.scores[n + i] - t.scores[i]).sum::<f64>() / n as f64;
    let psi: Vec<f64> = (0..n).map(|i| t.scores[n + i] - t.scores[i] - mean).collect();
    let spec = est.cluster_dml.unwrap();
    let cov = spec.influence_covariance(&[&psi], &raw.cluster, Some(&raw.second)).unwrap();
    let receipt = spec.receipt(t, &raw.cluster, Some(&raw.second)).unwrap();
    let se = receipt.cluster_sandwich_se;
    assert!((cov.get(0, 0) - se * se).abs() <= 1e-10 * se * se);
    assert_eq!(spec.reference_df(&raw.cluster, Some(&raw.second)), receipt.reference_df);
    let shared = raw.cluster.clone();
    code_of(
        &spec.influence_covariance(&[&psi], &raw.cluster, Some(&shared)).unwrap_err(),
        "dyadic_dependence_not_supported",
    );
}

fn plain() -> AipwAte {
    AipwAte::new().with_bootstrap_replicates(0)
}

// ---- positive: truth, ownership, replay -----------------------------------------------------

/// Known truth: the cross-fitted point recovers the effect 2, whole clusters share a fold (no
/// cluster crosses folds), the folds are the documented whole-cluster plan, and the same seed
/// replays bit for bit.
#[test]
fn whole_clusters_own_their_folds_and_the_point_recovers_the_truth() {
    let raw = draw(60, 20, 11);
    let est = declared(&raw, 20);
    let a = run(&est, &raw, 5).unwrap();
    assert!((a.ate - 2.0).abs() < 0.6, "ate={}", a.ate);

    let t = table(&a);
    let mut fold_of: BTreeMap<u32, u32> = BTreeMap::new();
    for (&cluster, &fold) in raw.cluster.iter().zip(t.fold_ids.iter()) {
        assert_eq!(
            *fold_of.entry(cluster).or_insert(fold),
            fold,
            "cluster {cluster} crosses folds"
        );
    }
    assert_eq!(fold_of.len(), 60);
    assert_eq!(t.n_folds as usize, FOLDS);
    // Every fold owns clusters, dealt in a balanced way (60 clusters over 5 folds).
    let mut per_fold = [0usize; FOLDS];
    for &fold in fold_of.values() {
        per_fold[fold as usize] += 1;
    }
    assert!(per_fold.iter().all(|&c| c == 12), "{per_fold:?}");
    // The table's folds are the public whole-cluster plan at the recorded seed.
    let plan = cluster_fold_plan(&raw.cluster, FOLDS, a.crossfit.seed.unwrap()).unwrap();
    assert_eq!(t.fold_ids.to_vec(), plan);

    let again = run(&est, &raw, 5).unwrap();
    assert_eq!(a.ate.to_bits(), again.ate.to_bits());
    assert_eq!(t.fold_ids, table(&again).fold_ids);
    assert_eq!(
        t.scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        table(&again).scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

/// Row order does not move a cluster's fold (exact, at the plan) and permuting the rows of the
/// data together with their labels leaves the estimate unchanged to rounding.
#[test]
fn the_fold_plan_and_the_estimate_are_row_order_invariant() {
    let raw = draw(40, 10, 3);
    let seed = 99;
    let plan = cluster_fold_plan(&raw.cluster, FOLDS, seed).unwrap();
    let order: Vec<usize> = (0..raw.t.len()).map(|i| (i * 7 + 3) % raw.t.len()).collect();
    assert_eq!(
        order.iter().copied().collect::<std::collections::BTreeSet<_>>().len(),
        raw.t.len(),
        "the permutation must be a bijection"
    );
    let permuted = raw.permuted(&order);
    let permuted_plan = cluster_fold_plan(&permuted.cluster, FOLDS, seed).unwrap();
    let folds_by_cluster = |clusters: &[u32], plan: &[u32]| -> BTreeMap<u32, u32> {
        clusters.iter().copied().zip(plan.iter().copied()).collect()
    };
    assert_eq!(
        folds_by_cluster(&raw.cluster, &plan),
        folds_by_cluster(&permuted.cluster, &permuted_plan)
    );
    // Cluster rows' multiplicity does not matter either: the plan depends on distinct labels.
    let doubled: Vec<u32> = raw.cluster.iter().chain(raw.cluster.iter()).copied().collect();
    let doubled_plan = cluster_fold_plan(&doubled, FOLDS, seed).unwrap();
    assert_eq!(folds_by_cluster(&raw.cluster, &plan), folds_by_cluster(&doubled, &doubled_plan));

    let est = declared(&raw, 20);
    let a = run(&est, &raw, seed).unwrap();
    let b = run(&declared(&permuted, 20), &permuted, seed).unwrap();
    assert!((a.ate - b.ate).abs() < 1e-7, "{} vs {}", a.ate, b.ate);
}

/// The score table names whole-cluster folds, the cluster count and a label fingerprint in its
/// provenance (which keeps its iid summaries unpublished), round-trips its wire form, and
/// differs from an unclustered table over the same rows.
#[test]
fn a_cluster_dml_score_table_round_trips_with_its_unit_identity() {
    let raw = draw(30, 10, 7);
    let fit = run(&declared(&raw, 10), &raw, 2).unwrap();
    let t = table(&fit);
    assert!(t.nuisance_provenance.contains(";cluster_dml=unit=cluster;clusters=30;digest="));
    assert!(provenance_withholds_interval(&t.nuisance_provenance));
    let wire = t.to_wire();
    assert_eq!(&ScoreTable::from_wire(wire.clone()).unwrap(), t);
    assert!(wire.nuisance_provenance.contains(";cluster_dml="));
    // The unclustered table carries no marker and draws different folds.
    let iid = run(&plain(), &raw, 2).unwrap();
    assert!(!provenance_withholds_interval(&table(&iid).nuisance_provenance));
    assert_ne!(table(&iid).fold_ids, t.fold_ids);
    // Other labels over the same rows give another fingerprint.
    let relabeled = Raw { cluster: raw.cluster.iter().map(|c| c + 1_000).collect(), ..raw.clone() };
    let other = run(&declared(&relabeled, 10), &relabeled, 2).unwrap();
    assert_ne!(table(&other).nuisance_provenance, t.nuisance_provenance);
}

// ---- variance: independent oracle and closed form -------------------------------------------

// ---- negative: dependence, few clusters, closed options -------------------------------------

/// An IID cross-fit over the same data splits clusters across folds: the rows of a cluster are
/// not independent of the nuisances that score them, and the receipt refuses such a table.
#[test]
fn iid_row_folds_split_clusters_and_are_refused_as_cluster_evidence() {
    let raw = draw(40, 10, 5);
    let iid = run(&plain(), &raw, 3).unwrap();
    let t = table(&iid);
    let mut seen: BTreeMap<u32, std::collections::BTreeSet<u32>> = BTreeMap::new();
    for (&cluster, &fold) in raw.cluster.iter().zip(t.fold_ids.iter()) {
        seen.entry(cluster).or_default().insert(fold);
    }
    assert!(seen.values().any(|folds| folds.len() > 1), "an iid plan should split a cluster");
    let error = ClusterDml::new(20).unwrap().receipt(t, &raw.cluster, None).unwrap_err();
    assert!(error.to_string().contains("split across cross-fit folds"), "{error}");
}

#[test]
fn few_clusters_are_refused_before_any_fit() {
    let raw = draw(9, 40, 8);
    let error = run(&declared(&raw, 10), &raw, 1).unwrap_err();
    code_of(&error, "too_few_clusters");
    assert!(error.to_string().contains("9 clusters"), "{error}");
    // Above the floor but below a stricter declaration.
    let raw = draw(24, 20, 8);
    let error = run(&declared(&raw, 30), &raw, 1).unwrap_err();
    code_of(&error, "too_few_clusters");
    assert!(run(&declared(&raw, 24), &raw, 1).is_ok());
    // The receipt applies the same minimum.
    let fit = run(&declared(&raw, 24), &raw, 1).unwrap();
    let error = ClusterDml::new(30).unwrap().receipt(table(&fit), &raw.cluster, None).unwrap_err();
    code_of(&error, "too_few_clusters");
    // A declaration below the floor is invalid.
    code_of(&ClusterDml::new(9).unwrap_err(), "invalid_argument");
}

#[test]
fn an_interval_request_is_refused_with_its_reason_code() {
    let raw = draw(30, 10, 2);
    let (data, estimand, query) = build(&raw);
    for requested in [
        declared(&raw, 20).with_bootstrap_replicates(50),
        declared(&raw, 20).with_se_kind(antecedent_estimate::AnalyticSeKind::Cluster),
    ] {
        let error = requested.prepare(&data, &estimand, &query).unwrap_err();
        code_of(&error, "cluster_interval_not_supported");
    }
    let est = declared(&raw, 20);
    let problem = est.prepare(&data, &estimand, &query).unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let mut workspace = AipwWorkspace::default();
    let point = est.fit_kernel(&problem, &mut workspace, &ctx, AssumptionSet::new()).unwrap();
    let boot = est.with_bootstrap_replicates(5);
    let error = boot.attach_bootstrap_kernel(&problem, &mut workspace, &ctx, point).unwrap_err();
    code_of(&error, "cluster_interval_not_supported");
}

#[test]
fn scope_labels_and_combinations_outside_the_support_are_refused() {
    let raw = draw(30, 10, 4);
    let (data, estimand, query) = build(&raw);
    let trimmed = AipwAte {
        overlap: OverlapPolicy::RequireDiagnostics { clip: Some(0.01), trim: Some(0.05) },
        ..declared(&raw, 20)
    };
    code_of(&trimmed.prepare(&data, &estimand, &query).unwrap_err(), "route_not_supported");

    let penalized = AipwAte {
        propensity: PropensityNuisance::ridge_logistic(RidgeTuning::new(&[1.0], 3).unwrap()),
        ..declared(&raw, 20)
    };
    code_of(&penalized.prepare(&data, &estimand, &query).unwrap_err(), "route_not_supported");

    let mut unlabeled = declared(&raw, 20);
    unlabeled.inference.cluster_ids = None;
    code_of(&unlabeled.prepare(&data, &estimand, &query).unwrap_err(), "required_option_missing");

    let mut short = raw.cluster.clone();
    short.pop();
    let misaligned = declared(&raw, 20).with_cluster_ids(short);
    let error = misaligned.prepare(&data, &estimand, &query).unwrap_err();
    assert!(error.to_string().contains("cluster_ids length"), "{error}");

    // A problem prepared for one declaration is not fit under another.
    let problem = declared(&raw, 20).prepare(&data, &estimand, &query).unwrap();
    let error = plain()
        .fit_kernel(
            &problem,
            &mut AipwWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("cluster-DML declaration"), "{error}");
}

/// Known truth: whole connected components own the folds (no first or second endpoint has
/// rows in two folds), the folds are the whole-unit plan over the components named in this
/// test, the point recovers the effect 2, the same seed replays bit for bit, and the table
/// names the dyadic unit.
#[test]
fn two_way_components_own_their_folds_and_the_point_recovers_the_truth() {
    let (blocks, na, nb) = (30usize, 3usize, 4usize);
    let raw = draw_two_way(blocks, na, nb, 17);
    let est = declared_two_way(&raw, 20, 4);
    let a = run(&est, &raw, 5).unwrap();
    assert!((a.ate - 2.0).abs() < 0.7, "ate={}", a.ate);

    let t = table(&a);
    let mut fold_of_first: BTreeMap<u32, u32> = BTreeMap::new();
    let mut fold_of_second: BTreeMap<u32, u32> = BTreeMap::new();
    for ((&first, &second), &fold) in raw.cluster.iter().zip(&raw.second).zip(t.fold_ids.iter()) {
        assert_eq!(*fold_of_first.entry(first).or_insert(fold), fold, "endpoint {first} crosses");
        assert_eq!(*fold_of_second.entry(second).or_insert(fold), fold, "endpoint {second}");
    }
    assert_eq!((fold_of_first.len(), fold_of_second.len()), (blocks * na, blocks * nb));
    // The components are the blocks, named by their smallest first endpoint.
    let na32 = u32::try_from(na).unwrap();
    let units: Vec<u32> = raw.cluster.iter().map(|&c| c / na32 * na32).collect();
    let plan = cluster_fold_plan(&units, FOLDS, a.crossfit.seed.unwrap()).unwrap();
    assert_eq!(t.fold_ids.to_vec(), plan);
    let mut components_per_fold = [0usize; FOLDS];
    let mut seen = std::collections::BTreeSet::new();
    for (&unit, &fold) in units.iter().zip(&plan) {
        if seen.insert(unit) {
            components_per_fold[fold as usize] += 1;
        }
    }
    assert!(components_per_fold.iter().all(|&c| c == 6), "{components_per_fold:?}");

    assert!(t.nuisance_provenance.contains(";cluster_dml=unit=dyad;components=30;digest="));
    assert!(provenance_withholds_interval(&t.nuisance_provenance));
    assert_eq!(&ScoreTable::from_wire(t.to_wire()).unwrap(), t);
    assert_eq!(a.uncertainty.analytic.kind, Some(antecedent_estimate::AnalyticSeKind::Multiway));
    assert!(a.se_analytic().is_finite() && a.se_analytic() > 0.0 && a.joint.covariance.is_none());
    assert!(a.scores.inference.is_none() && a.scores.influence.is_none());

    let again = run(&est, &raw, 5).unwrap();
    assert_eq!(a.ate.to_bits(), again.ate.to_bits());
    assert_eq!(t.fold_ids, table(&again).fold_ids);
}

/// Permuting the rows (with both labels) keeps every endpoint's fold and the estimate to
/// rounding, and the two-way receipt agrees.
#[test]
fn the_two_way_route_is_row_order_invariant() {
    let raw = draw_two_way(30, 3, 4, 3);
    let n = raw.t.len();
    let order: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
    assert_eq!(order.iter().copied().collect::<std::collections::BTreeSet<_>>().len(), n);
    let permuted = raw.permuted(&order);
    let a = run(&declared_two_way(&raw, 20, 4), &raw, 9).unwrap();
    let b = run(&declared_two_way(&permuted, 20, 4), &permuted, 9).unwrap();
    assert!((a.ate - b.ate).abs() < 1e-7, "{} vs {}", a.ate, b.ate);
    let folds = |raw: &Raw, fold_ids: &[u32]| -> BTreeMap<u32, u32> {
        raw.cluster.iter().copied().zip(fold_ids.iter().copied()).collect()
    };
    assert_eq!(folds(&raw, &table(&a).fold_ids), folds(&permuted, &table(&b).fold_ids));
    let spec = ClusterDml::dyadic(20, 4).unwrap();
    let ra = spec.receipt(table(&a), &raw.cluster, Some(&raw.second)).unwrap();
    let rb = spec.receipt(table(&b), &permuted.cluster, Some(&permuted.second)).unwrap();
    assert_eq!(ra.unit_digest, rb.unit_digest);
    assert!(
        (ra.cluster_sandwich_se - rb.cluster_sandwich_se).abs() < 1e-7 * ra.cluster_sandwich_se
    );
}

/// A two-way variance that comes out materially negative (`V_a + V_b < V_ab`) is reported as an
/// error, never truncated to zero: `psi = (-1)^(a+b)` on a 10 by 10 grid has zero endpoint
/// sums, so `V = -(100/99) 100 / 100^2 < 0`.
#[test]
fn a_materially_negative_two_way_variance_is_refused_not_truncated() {
    let g = 10u32;
    let (mut first, mut second, mut psi) = (vec![], vec![], vec![]);
    for a in 0..g {
        for b in 0..g {
            first.push(a);
            second.push(100 + b);
            psi.push(if (a + b) % 2 == 0 { 1.0 } else { -1.0 });
        }
    }
    let table = contrast_table(&psi, vec![0; psi.len()]);
    let error =
        ClusterDml::dyadic(10, 2).unwrap().receipt(&table, &first, Some(&second)).unwrap_err();
    assert!(matches!(error, EstimationError::Stats(_)), "{error}");
    assert!(error.to_string().contains("materially negative"), "{error}");
}

/// Chains of shared endpoints form one unit: in each block a path of rows links first
/// endpoints through second endpoints (`(a0,b0), (a1,b0), (a1,b1), (a2,b1)`), so the block
/// is one component although no single endpoint appears in every row, and the repeated
/// endpoints of a block never reach another fold.
#[test]
fn a_chain_of_shared_endpoints_is_one_fold_unit() {
    let blocks = 25u32;
    let (mut first, mut second) = (vec![], vec![]);
    for k in 0..blocks {
        for (a, b) in [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2)] {
            first.push(4 * k + a);
            second.push(SECOND + 3 * k + b);
        }
    }
    let n = first.len();
    let spec = ClusterDml::dyadic(20, 4).unwrap();
    let units = spec.declare_units(Some(&first), Some(&second), n).unwrap();
    for k in 0..blocks as usize {
        let rows = &units[6 * k..6 * k + 6];
        assert!(rows.iter().all(|&u| u == rows[0]), "block {k} was split: {rows:?}");
        assert_eq!(rows[0], 4 * u32::try_from(k).unwrap());
    }
    assert_eq!(units.iter().collect::<std::collections::BTreeSet<_>>().len(), 25);
    // Reversing the rows names the same components.
    let first_r: Vec<u32> = first.iter().rev().copied().collect();
    let second_r: Vec<u32> = second.iter().rev().copied().collect();
    let units_r = spec.declare_units(Some(&first_r), Some(&second_r), n).unwrap();
    assert_eq!(units_r.iter().rev().copied().collect::<Vec<_>>(), units.to_vec());
}

/// With every second endpoint its own label the two-way construction collapses to the
/// one-way cluster route: the same folds, the same point bit for bit, and a receipt equal to
/// the one-way sandwich (`V_b` and `V_ab` coincide and cancel).
#[test]
fn the_two_way_route_reduces_to_the_one_way_route_for_a_trivial_second_dimension() {
    let raw = draw(40, 10, 3);
    let singles: Vec<u32> = (0..u32::try_from(raw.t.len()).unwrap()).map(|i| SECOND + i).collect();
    let two = Raw { second: singles, ..raw.clone() };
    let one_way = run(&declared(&raw, 20), &raw, 6).unwrap();
    let two_way = run(&declared_two_way(&two, 20, 4), &two, 6).unwrap();
    assert_eq!(one_way.ate.to_bits(), two_way.ate.to_bits());
    assert_eq!(table(&one_way).fold_ids, table(&two_way).fold_ids);
    let se_one = ClusterDml::new(20).unwrap().receipt(table(&one_way), &raw.cluster, None).unwrap();
    let se_two = ClusterDml::dyadic(20, 4)
        .unwrap()
        .receipt(table(&two_way), &two.cluster, Some(&two.second))
        .unwrap();
    assert!(
        (se_one.cluster_sandwich_se - se_two.cluster_sandwich_se).abs()
            <= 1e-12 * se_one.cluster_sandwich_se,
        "{} vs {}",
        se_one.cluster_sandwich_se,
        se_two.cluster_sandwich_se
    );
}

/// One giant component (a bridge row per block joins all blocks, or one third of the rows
/// share a second endpoint) and an entity in both endpoint roles stay closed with
/// `dyadic_dependence_not_supported`, before any fit.
#[test]
fn unsupported_dyadic_structures_are_refused() {
    let (blocks, na, nb) = (30usize, 3usize, 4usize);
    let raw = draw_two_way(blocks, na, nb, 5);
    let ok = run(&declared_two_way(&raw, 20, 4), &raw, 1);
    assert!(ok.is_ok(), "{:?}", ok.err());

    // A bridge: the first row of each block reuses the previous block's second endpoint.
    let mut bridged = raw.clone();
    for k in 1..blocks {
        bridged.second[k * na * nb] = raw.second[(k - 1) * na * nb];
    }
    let error = run(&declared_two_way(&bridged, 20, 4), &bridged, 1).unwrap_err();
    code_of(&error, "dyadic_dependence_not_supported");
    assert!(
        error
            .to_string()
            .contains(antecedent_core::reason_details::cluster_dml::DYADIC_GIANT_COMPONENT),
        "{error}"
    );

    // One third of the rows share one second endpoint: a component larger than a fold's share.
    let mut heavy = raw.clone();
    let hub = raw.second[0];
    for slot in heavy.second.iter_mut().take(10 * na * nb) {
        *slot = hub;
    }
    let error = run(&declared_two_way(&heavy, 20, 4), &heavy, 1).unwrap_err();
    code_of(&error, "dyadic_dependence_not_supported");
    assert!(
        error
            .to_string()
            .contains(antecedent_core::reason_details::cluster_dml::DYADIC_GIANT_COMPONENT),
        "{error}"
    );

    // An entity that is a first endpoint of some rows and a second endpoint of others.
    let mut shared = raw.clone();
    shared.second[0] = raw.cluster[5];
    let error = run(&declared_two_way(&shared, 20, 4), &shared, 1).unwrap_err();
    code_of(&error, "dyadic_dependence_not_supported");
    assert!(
        error
            .to_string()
            .contains(antecedent_core::reason_details::cluster_dml::DYADIC_SHARED_NAMESPACE),
        "{error}"
    );
    let fit = run(&declared_two_way(&raw, 20, 4), &raw, 1).unwrap();
    let error = ClusterDml::dyadic(20, 4)
        .unwrap()
        .receipt(table(&fit), &shared.cluster, Some(&shared.second))
        .unwrap_err();
    code_of(&error, "dyadic_dependence_not_supported");
}

/// Too few labels at an endpoint, too few components per fold, a missing or misplaced second
/// label set and out-of-range declarations are typed refusals.
#[test]
fn two_way_declarations_below_their_minimum_or_incomplete_are_refused() {
    // 12 blocks over 5 folds leave the smallest fold 2 components: below the default 4.
    let raw = draw_two_way(12, 3, 4, 8);
    let error = run(&declared_two_way(&raw, 20, 4), &raw, 1).unwrap_err();
    code_of(&error, "too_few_clusters");
    assert!(
        error
            .to_string()
            .contains(antecedent_core::reason_details::cluster_dml::TOO_FEW_COMPONENTS),
        "{error}"
    );
    assert!(run(&declared_two_way(&raw, 20, 2), &raw, 1).is_ok());

    // 90 first endpoints are below a declared minimum of 100.
    let raw = draw_two_way(30, 3, 4, 8);
    let error = run(&declared_two_way(&raw, 100, 4), &raw, 1).unwrap_err();
    code_of(&error, "too_few_clusters");
    assert!(error.to_string().contains("first-endpoint clusters"), "{error}");

    let no_second = AipwAte { cluster_ids_second: None, ..declared_two_way(&raw, 20, 4) };
    code_of(&run(&no_second, &raw, 1).unwrap_err(), "required_option_missing");
    let mut short = raw.second.clone();
    short.pop();
    let misaligned = AipwAte { cluster_ids_second: Some(short), ..declared_two_way(&raw, 20, 4) };
    let error = run(&misaligned, &raw, 1).unwrap_err();
    assert!(error.to_string().contains("cluster_ids_second length"), "{error}");
    let stray = AipwAte { cluster_ids_second: Some(raw.second.clone()), ..declared(&raw, 20) };
    code_of(&run(&stray, &raw, 1).unwrap_err(), "invalid_argument");

    code_of(&ClusterDml::dyadic(9, 4).unwrap_err(), "invalid_argument");
    code_of(&ClusterDml::dyadic(20, 1).unwrap_err(), "invalid_argument");
    let keys = [
        ClusterDml::new(20).unwrap().canonical_key(),
        ClusterDml::dyadic(20, 4).unwrap().canonical_key(),
        ClusterDml::dyadic(20, 5).unwrap().canonical_key(),
        ClusterDml::dyadic(25, 4).unwrap().canonical_key(),
    ];
    assert_eq!(keys.iter().collect::<std::collections::BTreeSet<_>>().len(), 4);
    // The cluster key is the one written before the dyadic unit existed.
    assert_eq!(keys[0], "cluster_dml.aipw.v1;unit=cluster;min_clusters=20");
}

/// A cluster or dependence option on the flexible-learner estimators is a typed refusal with a
/// registered reason code and its detail, never ignored.
#[test]
fn flexible_learner_estimators_refuse_a_cluster_option_with_a_typed_reason() {
    for estimator in ["dml", "dr.learner", "causal.forest"] {
        for option in ["cluster_ids", "cluster_dml", "multiway_ids"] {
            let error = flexible_learner_dependence_refusal(estimator, option);
            assert!(
                matches!(&error, EstimationError::Refused { code, .. } if *code == "route_not_supported"),
                "{error}"
            );
            let text = error.to_string();
            assert!(
                text.contains(
                    antecedent_core::reason_details::cluster_dml::FLEXIBLE_LEARNER_NOT_SUPPORTED
                ),
                "{text}"
            );
            assert!(text.contains(estimator) && text.contains(option), "{text}");
        }
    }
}

// ---- cluster-summed joint covariance (retarget of a cluster-DML table) -----------------------

#[test]
fn clustered_posterior_mean_stays_near_the_cross_fitted_score() {
    let raw = draw(24, 8, 5);
    let fit = run(&declared(&raw, 10), &raw, 5).unwrap();
    let t = table(&fit);
    let mean = score_contrast_posterior(
        t.column(0).unwrap(),
        t.column(1).unwrap(),
        PosteriorRequest::IndependentNormal { scale: 1e6 },
        ScoreNamespace::Clustered,
    )
    .unwrap();
    assert!((mean - fit.ate).abs() < 1e-6, "{mean} vs {}", fit.ate);
}

#[test]
fn clustered_posterior_refuses_an_external_power_prior() {
    let error = score_contrast_posterior(
        &[0.0, 1.0],
        &[1.0, 2.0],
        PosteriorRequest::ExternalPower,
        ScoreNamespace::Clustered,
    )
    .unwrap_err();
    let EstimationError::Refused { message, .. } = error else { panic!("expected a refusal") };
    assert!(
        message
            .contains(antecedent_core::reason_details::clustered_posterior::EXTERNAL_POWER_PRIOR),
        "{message}"
    );
}

#[test]
fn clustered_posterior_consumer_replays_the_shrunk_score_mean() {
    let produced = score_contrast_posterior(
        &[0.0, 1.0, 0.5],
        &[1.0, 2.0, 2.5],
        PosteriorRequest::IndependentNormal { scale: 1.0 },
        ScoreNamespace::Clustered,
    )
    .unwrap();
    let mean = 4.0 / 3.0;
    let variance = [1.0, 1.0, 2.0].iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 2.0;
    let weight = (3.0 / variance) / (3.0 / variance + 1.0);
    assert!((produced - weight * mean).abs() < 1e-12);
}
