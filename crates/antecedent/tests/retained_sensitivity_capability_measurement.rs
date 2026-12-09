//! Known-truth assays of the retained sensitivity ranges a prepared study publishes.
//!
//! Each test calls `PreparedStudy::sensitivity_range` or `sensitivity_vector_range`, the routes a
//! user reaches, on a fixture with a known generating law, and scores the published assumption
//! range against values written here without the kernel: least squares and weighted least
//! squares by the normal equations, the E-value `RR + sqrt(RR (RR - 1))` at `RR = exp(0.91 d)`
//! (`VanderWeele` and Ding 2017), the robustness value `(sqrt(f^4 + 4 f^2) - f^2) / 2` at
//! `f = |t| / sqrt(dof)` (Cinelli and Hazlett 2020), the indirect effect `a gamma` at `rho = 0`
//! and its break-even residual correlation (Imai, Keele and Yamamoto 2010), the stratified
//! contrast at `Lambda = 1`, and sample quantiles of the posterior draws the range reads. The
//! marginal structural model fixtures have period parameters 2 and 1.5 by construction.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "the fixtures are small and use model notation"
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::sensitivity_range::{
    MsmRefitRequest, SensitivityRangeOutcome, SensitivityRangeRequest, SensitivityVectorOutcome,
    SensitivityVectorRequest, sensitivity_vector_range,
};
use antecedent::{BayesianConfig, InferenceMode, PreparedStudy, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, LongitudinalRegimeMethod,
    LongitudinalRegimeQuery, MediationContrast, MediationQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_validate::{MediationComponent, MediationPath, MsmSensitivitySpec};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product: &'static str, inference: &str, values: &[f64]) {
    assert!(values.iter().all(|value| value.is_finite()), "{test}: scored values are finite");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: "SensitivityRange".into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: inference.into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x5245_5441)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Run `body` on a thread with the stack a prepared study result needs in a debug build.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

fn close(a: f64, b: f64, relative: f64) -> bool {
    (a - b).abs() <= relative * a.abs().max(b.abs()).max(1e-12)
}

fn check(got: f64, want: f64, relative: f64, what: &str) {
    assert!(close(got, want, relative), "{what}: {got} against {want}");
}

/// `SplitMix64` uniform stream.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * w).cos()
    }

    fn bernoulli(&mut self, p: f64) -> f64 {
        if self.next() < p { 1.0 } else { 0.0 }
    }
}

fn dag(variables: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(variables);
    for &(a, b) in edges {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph
}

fn prepared(
    data: &TabularData,
    graph: Dag,
    query: CausalQuery,
    inference: InferenceMode,
) -> (PreparedStudy, StudyResult) {
    let context = ctx();
    let prepared = Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&context)
        .unwrap();
    let result = prepared.estimate(data, &context).unwrap();
    (prepared, result)
}

// ------------------------------------------------------------------ closed forms written here

/// Solve the square system `a x = b` by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let p = b.len();
    for k in 0..p {
        let pivot = (k..p).max_by(|&x, &z| a[x][k].abs().total_cmp(&a[z][k].abs())).unwrap();
        a.swap(k, pivot);
        b.swap(k, pivot);
        for i in k + 1..p {
            let factor = a[i][k] / a[k][k];
            for j in k..p {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = vec![0.0; p];
    for k in (0..p).rev() {
        let tail: f64 = (k + 1..p).map(|j| a[k][j] * x[j]).sum();
        x[k] = (b[k] - tail) / a[k][k];
    }
    x
}

/// The inverse of a small symmetric positive definite matrix, column by column.
fn inverse(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let p = matrix.len();
    let columns: Vec<Vec<f64>> = (0..p)
        .map(|j| solve(matrix.to_vec(), (0..p).map(|i| if i == j { 1.0 } else { 0.0 }).collect()))
        .collect();
    (0..p).map(|i| (0..p).map(|j| columns[j][i]).collect()).collect()
}

/// Weighted least squares of `y` on `columns` (unit weights when `weights` is `None`): the
/// coefficients, the residuals and the inverse of the weighted Gram matrix.
fn wls(
    columns: &[&[f64]],
    y: &[f64],
    weights: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let p = columns.len();
    let n = y.len();
    let w = |r: usize| weights.map_or(1.0, |w| w[r]);
    let gram: Vec<Vec<f64>> = (0..p)
        .map(|i| {
            (0..p).map(|j| (0..n).map(|r| w(r) * columns[i][r] * columns[j][r]).sum()).collect()
        })
        .collect();
    let moment: Vec<f64> =
        (0..p).map(|i| (0..n).map(|r| w(r) * columns[i][r] * y[r]).sum()).collect();
    let beta = solve(gram.clone(), moment);
    let residuals =
        (0..n).map(|r| y[r] - (0..p).map(|j| beta[j] * columns[j][r]).sum::<f64>()).collect();
    (beta, residuals, inverse(&gram))
}

/// Ordinary least squares: the coefficients and the residual sum of squares.
fn ols(columns: &[&[f64]], y: &[f64]) -> (Vec<f64>, f64) {
    let (beta, residuals, _) = wls(columns, y, None);
    (beta, residuals.iter().map(|e| e * e).sum())
}

/// `t` of the coefficient of `column` in `y ~ columns + column` from the two residual sums of
/// squares, on `n - p` degrees of freedom.
fn t_and_dof(columns: &[&[f64]], column: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let mut full: Vec<&[f64]> = columns.to_vec();
    full.push(column);
    let (beta, rss_full) = ols(&full, y);
    let (_, rss_reduced) = ols(columns, y);
    let dof = (y.len() - full.len()) as f64;
    let t = (dof * (rss_reduced - rss_full) / rss_full).sqrt();
    (beta[full.len() - 1], t, dof)
}

/// The robustness value `RV_1` of Cinelli and Hazlett (2020).
fn robustness_value(t: f64, dof: f64) -> f64 {
    let f2 = t * t / dof;
    0.5 * ((f2 * f2 + 4.0 * f2).sqrt() - f2)
}

/// The E-value of a risk ratio.
fn evalue(rr: f64) -> f64 {
    let rr = if rr >= 1.0 { rr } else { 1.0 / rr };
    rr + (rr * (rr - 1.0)).sqrt()
}

/// The risk ratio of a standardized mean difference.
fn risk_ratio(d: f64) -> f64 {
    (0.91 * d).exp()
}

/// Sample median (the mean of the two central order statistics for an even count).
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 { sorted[n / 2] } else { 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]) }
}

fn mean_and_mcse(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (variance / n).sqrt())
}

// ------------------------------------------------------------------ fixtures

/// `t` (0/1), `y`, `z1`, `z2`: both covariates confound the treatment and the outcome.
struct Confounded {
    t: Vec<f64>,
    y: Vec<f64>,
    z1: Vec<f64>,
    z2: Vec<f64>,
}

impl Confounded {
    fn new(n: usize, seed: u64) -> Self {
        let mut s = Stream(seed);
        let (mut t, mut y, mut z1, mut z2) = (vec![], vec![], vec![], vec![]);
        for _ in 0..n {
            let a = s.normal();
            let b = s.normal();
            let treated = s.bernoulli(1.0 / (1.0 + (-(0.6 * a + 0.5 * b)).exp()));
            t.push(treated);
            y.push(0.7 * treated + 0.8 * a + 0.6 * b + s.normal());
            z1.push(a);
            z2.push(b);
        }
        Self { t, y, z1, z2 }
    }

    fn table(&self) -> TabularData {
        TabularData::from_f64_columns([
            ("t", self.t.as_slice()),
            ("y", self.y.as_slice()),
            ("z1", self.z1.as_slice()),
            ("z2", self.z2.as_slice()),
        ])
        .unwrap()
    }

    fn full(&self, inference: InferenceMode) -> (PreparedStudy, StudyResult) {
        prepared(
            &self.table(),
            dag(4, &[(2, 0), (2, 1), (3, 0), (3, 1), (0, 1)]),
            CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(v(0), v(1))),
            inference,
        )
    }

    /// The study whose graph omits `z2`'s edges, so it adjusts for `z1` alone.
    fn short(&self) -> (PreparedStudy, StudyResult) {
        prepared(
            &self.table(),
            dag(4, &[(2, 0), (2, 1), (0, 1)]),
            CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(v(0), v(1))),
            InferenceMode::Frequentist,
        )
    }

    fn column(&self, id: VariableId) -> &[f64] {
        match id.raw() {
            0 => &self.t,
            1 => &self.y,
            2 => &self.z1,
            _ => &self.z2,
        }
    }

    fn adjustment<'a>(&'a self, result: &StudyResult) -> Vec<&'a [f64]> {
        result.estimand.adjustment_set.iter().map(|id| self.column(*id)).collect()
    }
}

/// `t` (0/1), `m`, `y`: `t -> m -> y` and `t -> y`, indirect effect `0.7 * 0.9`.
struct Mediated {
    t: Vec<f64>,
    m: Vec<f64>,
    y: Vec<f64>,
}

impl Mediated {
    fn new(n: usize, seed: u64) -> Self {
        let mut s = Stream(seed);
        let (mut t, mut m, mut y) = (vec![], vec![], vec![]);
        for _ in 0..n {
            let treated = s.bernoulli(0.5);
            let mediator = 0.7 * treated + s.normal();
            t.push(treated);
            m.push(mediator);
            y.push(0.2 * treated + 0.9 * mediator + s.normal());
        }
        Self { t, m, y }
    }

    fn study(&self) -> (PreparedStudy, StudyResult) {
        let data = TabularData::from_f64_columns([
            ("t", self.t.as_slice()),
            ("m", self.m.as_slice()),
            ("y", self.y.as_slice()),
        ])
        .unwrap();
        prepared(
            &data,
            dag(3, &[(0, 1), (0, 2), (1, 2)]),
            CausalQuery::Mediation(MediationQuery::binary(
                v(0),
                v(2),
                [v(1)],
                MediationContrast::NaturalIndirect,
            )),
            InferenceMode::Frequentist,
        )
    }
}

/// `t` (0/1), `m`, `y1`, `y2`: one mediator, two outcomes.
struct TwoMediatedOutcomes {
    t: Vec<f64>,
    m: Vec<f64>,
    y1: Vec<f64>,
    y2: Vec<f64>,
}

impl TwoMediatedOutcomes {
    fn new(n: usize, seed: u64) -> Self {
        let mut s = Stream(seed);
        let (mut t, mut m, mut y1, mut y2) = (vec![], vec![], vec![], vec![]);
        for _ in 0..n {
            let treated = s.bernoulli(0.5);
            let mediator = 0.7 * treated + s.normal();
            t.push(treated);
            m.push(mediator);
            y1.push(0.2 * treated + 0.9 * mediator + s.normal());
            y2.push(0.5 * treated + 0.3 * mediator + s.normal());
        }
        Self { t, m, y1, y2 }
    }

    fn study(&self, outcome: u32) -> (PreparedStudy, StudyResult) {
        let data = TabularData::from_f64_columns([
            ("t", self.t.as_slice()),
            ("m", self.m.as_slice()),
            ("y1", self.y1.as_slice()),
            ("y2", self.y2.as_slice()),
        ])
        .unwrap();
        prepared(
            &data,
            dag(4, &[(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]),
            CausalQuery::Mediation(MediationQuery::binary(
                v(0),
                v(outcome),
                [v(1)],
                MediationContrast::NaturalIndirect,
            )),
            InferenceMode::Frequentist,
        )
    }

    fn column(&self, id: VariableId) -> &[f64] {
        match id.raw() {
            0 => &self.t,
            1 => &self.m,
            2 => &self.y1,
            _ => &self.y2,
        }
    }
}

/// `t` (0/1), `y` in `{0, 1, 2, 3}`, `z` in `{0, 1, 2}`.
struct Stratified {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

impl Stratified {
    fn new(n: usize, seed: u64) -> Self {
        let mut s = Stream(seed);
        let (mut t, mut y, mut z) = (vec![], vec![], vec![]);
        for _ in 0..n {
            let stratum = (s.next() * 3.0).floor().min(2.0);
            let treated = s.bernoulli(0.3 + 0.2 * stratum);
            let outcome = (0.8 * treated + 0.6 * stratum + 1.2 * s.next()).floor().min(3.0);
            t.push(treated);
            y.push(outcome);
            z.push(stratum);
        }
        Self { t, y, z }
    }

    fn study(&self) -> (PreparedStudy, StudyResult) {
        let data = TabularData::from_f64_columns([
            ("t", self.t.as_slice()),
            ("y", self.y.as_slice()),
            ("z", self.z.as_slice()),
        ])
        .unwrap();
        prepared(
            &data,
            dag(3, &[(2, 0), (2, 1), (0, 1)]),
            CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(v(0), v(1))),
            InferenceMode::Frequentist,
        )
    }
}

/// A two-period sequentially randomized trial with known logistic treatment probabilities in
/// the measured history. The marginal structural model `E[Y(a1, a2)] = 1 + 2 a1 + 1.5 a2` holds
/// exactly: the history `l1` enters the outcome but is not affected by either treatment, and
/// `l2` is affected by `a1` but does not enter the outcome.
struct Regime {
    y: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    query: LongitudinalRegimeQuery,
}

const MSM_TRUTH: [f64; 2] = [2.0, 1.5];

impl Regime {
    fn new(n: usize, seed: u64) -> Self {
        let logistic = |x: f64| 1.0 / (1.0 + (-x).exp());
        let mut s = Stream(seed);
        let (mut y, mut l1, mut l2) = (vec![], vec![], vec![]);
        let (mut history, mut probabilities) = (vec![], vec![]);
        for _ in 0..n {
            let first = s.normal();
            let p1 = logistic(0.8 * first);
            let a1 = s.bernoulli(p1).to_bits() == 1.0_f64.to_bits();
            let second = 0.5 * f64::from(a1) + s.normal();
            let p2 = logistic(0.8 * second);
            let a2 = s.bernoulli(p2).to_bits() == 1.0_f64.to_bits();
            y.push(
                1.0 + MSM_TRUTH[0] * f64::from(a1)
                    + MSM_TRUTH[1] * f64::from(a2)
                    + 0.8 * first
                    + s.normal(),
            );
            l1.push(first);
            l2.push(second);
            history.extend([a1, a2]);
            probabilities.extend([p1, p2]);
        }
        let query = LongitudinalRegimeQuery {
            calibration_design: None,
            outcome: v(0),
            method: LongitudinalRegimeMethod::MarginalStructuralModel,
            period_outcome_predictions: None,
            known_fixed_outcome_predictions: false,
            stabilizing_numerator_probabilities: Some(Arc::from([0.5, 0.5])),
            q_predictions: None,
            observation_history: None,
            prediction_fold_ids: None,
            periods: 2,
            treatment_history: history.into(),
            regime_actions: vec![false; 2 * n].into(),
            treatment_probabilities: probabilities.into(),
            censoring_probabilities: vec![1.0; 2 * n].into(),
            outcome_observed: vec![true; n].into(),
            subject_ids: (0..n)
                .map(|i| Arc::<str>::from(format!("s{i}")))
                .collect::<Vec<_>>()
                .into(),
            fold_ids: (0..n).map(|i| (i % 5) as u32).collect::<Vec<_>>().into(),
            excluded_fold_predictions: false,
            probabilities_known_by_design: true,
            minimum_probability: 0.01,
            rule_id: None,
            rule_version: None,
            rule_provenance: None,
        };
        Self { y, l1, l2, query }
    }

    fn study(&self) -> (PreparedStudy, StudyResult) {
        let data = TabularData::from_f64_columns([
            ("outcome", self.y.as_slice()),
            ("l1", self.l1.as_slice()),
            ("l2", self.l2.as_slice()),
        ])
        .unwrap();
        let context = ctx();
        let prepared = Study::tabular(data.clone())
            .query(CausalQuery::LongitudinalRegime(self.query.clone()))
            .build()
            .unwrap()
            .prepare(&context)
            .unwrap();
        let result = prepared.estimate(&data, &context).unwrap();
        (prepared, result)
    }

    /// Exposures and stabilized weights `prod_t 0.5 / P(A_t = a_t | history)`.
    fn design(&self) -> (Vec<Vec<f64>>, Vec<f64>) {
        let n = self.y.len();
        let mut exposures = vec![Vec::with_capacity(n), Vec::with_capacity(n)];
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let mut weight = 1.0;
            for t in 0..2 {
                let j = 2 * i + t;
                let a = self.query.treatment_history[j];
                let p = self.query.treatment_probabilities[j];
                weight *= if a { 0.5 / p } else { 0.5 / (1.0 - p) };
                exposures[t].push(f64::from(a));
            }
            weights.push(weight);
        }
        (exposures, weights)
    }

    /// The weighted least-squares fit of `outcome ~ 1 + A_1 + A_2`, written out here: the
    /// coefficients, the residuals, the inverse weighted Gram matrix and the
    /// heteroskedasticity-robust standard errors of the two period parameters (sandwich with
    /// the `n / (n - p)` correction over positively weighted rows).
    fn fit(&self, weights: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>, [f64; 2]) {
        let (exposures, _) = self.design();
        let ones = vec![1.0; self.y.len()];
        let (beta, residuals, inv) = wls(
            &[ones.as_slice(), exposures[0].as_slice(), exposures[1].as_slice()],
            &self.y,
            Some(weights),
        );
        let mut meat = vec![vec![0.0; 3]; 3];
        for i in 0..self.y.len() {
            let x = [1.0, exposures[0][i], exposures[1][i]];
            let w2r2 = (weights[i] * residuals[i]).powi(2);
            for a in 0..3 {
                for b in 0..3 {
                    meat[a][b] += w2r2 * x[a] * x[b];
                }
            }
        }
        let positive = weights.iter().filter(|w| **w > 0.0).count() as f64;
        let correction = positive / (positive - 3.0);
        let mut se = [0.0; 2];
        for t in 0..2 {
            let j = t + 1;
            let mut variance = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    variance += inv[j][a] * meat[a][b] * inv[b][j];
                }
            }
            se[t] = (correction * variance).sqrt();
        }
        (beta, residuals, inv, se)
    }
}

fn effective_size(weights: &[f64]) -> f64 {
    let total: f64 = weights.iter().sum();
    total * total / weights.iter().map(|w| w * w).sum::<f64>()
}

// ------------------------------------------------------------------ point and fixed-fit ranges

#[doc = "antecedent-measurement-group 2251 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_e_value sensitivity.retained_evalue.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_evalue_is_the_closed_form_of_the_standardized_effect.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_evalue_is_the_closed_form_of_the_standardized_effect() {
    on_large_stack(|| {
        let fixture = Confounded::new(400, 0x3100);
        let (study, result) = fixture.full(InferenceMode::Frequentist);
        let effect = result.estimate().as_effect().unwrap().clone();
        let outcome =
            study.sensitivity_range(&result, &SensitivityRangeRequest::EValue, &ctx()).unwrap();
        let SensitivityRangeOutcome::EValue { residual_sd, bounds, range, .. } = outcome else {
            panic!("an E-value outcome");
        };
        let n = fixture.t.len();
        let ones = vec![1.0; n];
        let mut columns: Vec<&[f64]> = vec![ones.as_slice(), fixture.t.as_slice()];
        columns.extend(fixture.adjustment(&result));
        let p = columns.len();
        let (_, rss) = ols(&columns, &fixture.y);
        let sd = (rss / (n - p) as f64).sqrt();
        check(residual_sd, sd, 1e-9, "residual sd");
        let d = effect.ate / sd;
        let point = evalue(risk_ratio(d));
        check(bounds.point, point, 1e-9, "point E-value");
        let s = effect.se_bootstrap().unwrap_or(effect.se_analytic()) / sd;
        let (low, high) = ((0.91 * d - 1.78 * s).exp(), (0.91 * d + 1.78 * s).exp());
        let nearest = if d >= 0.0 { low.max(1.0) } else { high.min(1.0) };
        let limit = if nearest.to_bits() == 1.0_f64.to_bits() { 1.0 } else { evalue(nearest) };
        check(bounds.limit.unwrap(), limit, 1e-9, "limit E-value");
        check(range.break_even.unwrap(), point, 1e-12, "break-even");
        score(
            "design_based.retained_sensitivity_e_value",
            "retained_evalue_is_the_closed_form_of_the_standardized_effect",
            "sensitivity.retained_evalue.assumption_range",
            "Frequentist",
            &[residual_sd, bounds.point, bounds.limit.unwrap(), range.break_even.unwrap()],
        );
    });
}

#[doc = "antecedent-measurement-group 2252 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_omitted_variable_bias sensitivity.retained_omitted_variable_bias.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_omitted_variable_bias_is_the_short_long_gap.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_omitted_variable_bias_is_the_short_long_gap() {
    on_large_stack(|| {
        let fixture = Confounded::new(400, 0x3101);
        let (study, result) = fixture.short();
        assert_eq!(result.estimand.adjustment_set.to_vec(), vec![v(2)], "adjusts for z1 only");
        let outcome = study
            .sensitivity_range(&result, &SensitivityRangeRequest::omitted_variable_bias(), &ctx())
            .unwrap();
        let SensitivityRangeOutcome::OmittedVariableBias { fit, range, .. } = outcome else {
            panic!("an omitted-variable-bias outcome");
        };
        let ones = vec![1.0; fixture.t.len()];
        let (one, t, y, z1, z2) = (
            ones.as_slice(),
            fixture.t.as_slice(),
            fixture.y.as_slice(),
            fixture.z1.as_slice(),
            fixture.z2.as_slice(),
        );
        let (short, tstat, dof) = t_and_dof(&[one, z1], t, y);
        let (long, _) = ols(&[one, t, z1, z2], y);
        // Sample partial R²s of the omitted z2: with the treatment given z1, and with the
        // outcome given the treatment and z1.
        let (_, d_reduced) = ols(&[one, z1], t);
        let (_, d_full) = ols(&[one, z1, z2], t);
        let (_, y_reduced) = ols(&[one, t, z1], y);
        let (_, y_full) = ols(&[one, t, z1, z2], y);
        let r2dz = 1.0 - d_full / d_reduced;
        let r2yz = 1.0 - y_full / y_reduced;
        check(fit.summary.estimate, short, 1e-9, "short coefficient");
        check(fit.summary.dof, dof, 1e-12, "residual degrees of freedom");
        check(fit.summary.estimate / fit.summary.standard_error, tstat, 1e-9, "t statistic");
        let gap = (short - long[1]).abs();
        assert!(gap > 0.05, "the omitted confounder moves the estimate: {gap}");
        let bound = fit.summary.bias_bound(r2dz, r2yz);
        check(bound, gap, 1e-7, "bias bound against the short-long gap");
        let rv = robustness_value(tstat, dof);
        check(range.break_even.unwrap(), rv, 1e-9, "robustness value");
        // The extreme-scenario curve at R²dz = 0.5 and R²yz = 1: estimate minus se sqrt(dof).
        let at_half = range
            .tested
            .iter()
            .find(|p| p.parameter.to_bits() == 0.5_f64.to_bits())
            .unwrap()
            .target;
        let se = short / tstat;
        check(at_half, short - se * dof.sqrt(), 1e-9, "adjusted estimate at 0.5");
        score(
            "design_based.retained_sensitivity_omitted_variable_bias",
            "retained_omitted_variable_bias_is_the_short_long_gap",
            "sensitivity.retained_omitted_variable_bias.assumption_range",
            "Frequentist",
            &[fit.summary.estimate, bound, range.break_even.unwrap(), at_half],
        );
    });
}

#[doc = "antecedent-measurement-group 2253 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_mediation_correlation sensitivity.retained_mediation_correlation.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_mediation_correlation_matches_the_residual_correlation.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_correlation_matches_the_residual_correlation() {
    on_large_stack(|| {
        let fixture = Mediated::new(500, 0x3102);
        let (study, result) = fixture.study();
        let n = fixture.t.len();
        let ones = vec![1.0; n];
        let (one, t, m, y) =
            (ones.as_slice(), fixture.t.as_slice(), fixture.m.as_slice(), fixture.y.as_slice());
        let (a, med_residuals, _) = wls(&[one, t], m, None);
        let (total, total_residuals, _) = wls(&[one, t], y, None);
        let (gamma, _) = ols(&[one, t, m], y);
        let rss_m: f64 = med_residuals.iter().map(|e| e * e).sum();
        let rss_t: f64 = total_residuals.iter().map(|e| e * e).sum();
        let cross: f64 = med_residuals.iter().zip(&total_residuals).map(|(p, q)| p * q).sum();
        let rho_tilde = cross / (rss_t.sqrt() * rss_m.sqrt());

        let outcome =
            study.sensitivity_range(&result, &SensitivityRangeRequest::Mediation, &ctx()).unwrap();
        let range = outcome.range().unwrap().clone();
        let at_zero = range.tested.iter().find(|p| p.parameter == 0.0).unwrap().target;
        check(at_zero, a[1] * gamma[2], 1e-9, "indirect effect at rho = 0");
        check(range.break_even.unwrap(), rho_tilde, 1e-9, "indirect break-even");

        // The direct effect `beta_1 - A (rho_tilde - rho k / sqrt(1 - rho^2))` vanishes at
        // `rho = w / sqrt(1 + w^2)`, `w = (rho_tilde - beta_1 / A) / k`.
        let outcome = study
            .sensitivity_range(
                &result,
                &SensitivityRangeRequest::MediationComponent(MediationComponent::Direct),
                &ctx(),
            )
            .unwrap();
        let SensitivityRangeOutcome::MediationComponent { components, range: direct } = outcome
        else {
            panic!("a mediation component outcome");
        };
        check(components.total_effect, total[1], 1e-9, "total effect");
        let scale = a[1] * (rss_t / rss_m).sqrt();
        let k = (1.0 - rho_tilde * rho_tilde).sqrt();
        let w = (rho_tilde - total[1] / scale) / k;
        let direct_break_even = w / (1.0 + w * w).sqrt();
        check(direct.break_even.unwrap(), direct_break_even, 1e-9, "direct break-even");
        score(
            "design_based.retained_sensitivity_mediation_correlation",
            "retained_mediation_correlation_matches_the_residual_correlation",
            "sensitivity.retained_mediation_correlation.assumption_range",
            "Frequentist",
            &[at_zero, range.break_even.unwrap(), direct.break_even.unwrap()],
        );
    });
}

#[doc = "antecedent-measurement-group 2254 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_mediation_path_ovb sensitivity.retained_mediation_path_ovb.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_mediation_path_ovb_matches_the_mediator_coefficient.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_path_ovb_matches_the_mediator_coefficient() {
    on_large_stack(|| {
        let fixture = Mediated::new(500, 0x3103);
        let (study, result) = fixture.study();
        let outcome = study
            .sensitivity_range(
                &result,
                &SensitivityRangeRequest::mediation_path(MediationPath::MediatorOutcome),
                &ctx(),
            )
            .unwrap();
        let SensitivityRangeOutcome::MediationPath { paths, range } = outcome else {
            panic!("a mediation path outcome");
        };
        let ones = vec![1.0; fixture.t.len()];
        let (gamma, tstat, dof) = t_and_dof(
            &[ones.as_slice(), fixture.t.as_slice()],
            fixture.m.as_slice(),
            fixture.y.as_slice(),
        );
        check(paths.mediator_outcome.estimate, gamma, 1e-9, "mediator-outcome coefficient");
        check(paths.mediator_outcome.dof, dof, 1e-12, "degrees of freedom");
        let rv = robustness_value(tstat, dof);
        check(range.break_even.unwrap(), rv, 1e-9, "robustness value");
        score(
            "design_based.retained_sensitivity_mediation_path_ovb",
            "retained_mediation_path_ovb_matches_the_mediator_coefficient",
            "sensitivity.retained_mediation_path_ovb.assumption_range",
            "Frequentist",
            &[paths.mediator_outcome.estimate, range.break_even.unwrap()],
        );
    });
}

#[doc = "antecedent-measurement-group 2255 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.retained_mediation_component_e_value_range sensitivity.retained_mediation_component_evalue.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_mediation_component_evalue_is_the_closed_form_per_outcome.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_component_evalue_is_the_closed_form_per_outcome() {
    on_large_stack(|| {
        let fixture = TwoMediatedOutcomes::new(500, 0x3104);
        let (s1, r1) = fixture.study(2);
        let (s2, r2) = fixture.study(3);
        let coordinates = [(&s1, &r1), (&s2, &r2)];
        let outcome = sensitivity_vector_range(
            &coordinates,
            &SensitivityVectorRequest::MediationComponentEValue,
            &ctx(),
        )
        .unwrap();
        let SensitivityVectorOutcome::EValue { standardized, bounds, range } = outcome else {
            panic!("a component E-value outcome");
        };
        let n = fixture.t.len();
        let ones = vec![1.0; n];
        let mut points = Vec::new();
        for (k, (result, y)) in [(&r1, &fixture.y1), (&r2, &fixture.y2)].into_iter().enumerate() {
            let mut columns: Vec<&[f64]> = vec![ones.as_slice(), fixture.t.as_slice()];
            columns.extend(result.estimand.adjustment_set.iter().map(|id| fixture.column(*id)));
            let p = columns.len();
            let (_, rss) = ols(&columns, y);
            let sd = (rss / (n - p) as f64).sqrt();
            check(standardized[k].2, sd, 1e-9, "residual sd");
            let effect = result.mediation().unwrap().effect.ate;
            let point = evalue(risk_ratio(effect / sd));
            check(bounds[k].point, point, 1e-9, "point E-value");
            points.push(point);
        }
        let weakest = points.iter().copied().fold(f64::INFINITY, f64::min);
        check(range.break_even.unwrap(), weakest, 1e-12, "break-even at the weakest outcome");
        score(
            "propagation_chain.retained_mediation_component_e_value_range",
            "retained_mediation_component_evalue_is_the_closed_form_per_outcome",
            "sensitivity.retained_mediation_component_evalue.assumption_range",
            "Frequentist",
            &[standardized[0].2, standardized[1].2, bounds[0].point, bounds[1].point, weakest],
        );
    });
}

#[doc = "antecedent-measurement-group 2256 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.retained_mediation_component_bias_range sensitivity.retained_mediation_component_ovb.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_mediation_component_ovb_matches_the_mediator_coefficients.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_component_ovb_matches_the_mediator_coefficients() {
    on_large_stack(|| {
        let fixture = TwoMediatedOutcomes::new(500, 0x3105);
        let (s1, r1) = fixture.study(2);
        let (s2, r2) = fixture.study(3);
        let coordinates = [(&s1, &r1), (&s2, &r2)];
        let request = SensitivityVectorRequest::MediationComponentOvb {
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
        };
        let outcome = sensitivity_vector_range(&coordinates, &request, &ctx()).unwrap();
        let SensitivityVectorOutcome::OmittedVariableBias { summaries, range } = outcome else {
            panic!("a component omitted-variable-bias outcome");
        };
        let ones = vec![1.0; fixture.t.len()];
        let mut values = Vec::new();
        let mut weakest = f64::INFINITY;
        for (k, y) in [&fixture.y1, &fixture.y2].into_iter().enumerate() {
            let (gamma, tstat, dof) =
                t_and_dof(&[ones.as_slice(), fixture.t.as_slice()], fixture.m.as_slice(), y);
            check(summaries[k].estimate, gamma, 1e-9, "mediator-outcome coefficient");
            check(summaries[k].dof, dof, 1e-12, "degrees of freedom");
            weakest = weakest.min(robustness_value(tstat, dof));
            values.push(summaries[k].estimate);
        }
        check(range.break_even.unwrap(), weakest, 1e-9, "smallest robustness value");
        values.push(range.break_even.unwrap());
        score(
            "propagation_chain.retained_mediation_component_bias_range",
            "retained_mediation_component_ovb_matches_the_mediator_coefficients",
            "sensitivity.retained_mediation_component_ovb.assumption_range",
            "Frequentist",
            &values,
        );
    });
}

#[doc = "antecedent-measurement-group 2549 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.retained_e_value_range sensitivity.retained_evalue_vector.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_evalue_vector_is_the_weakest_closed_form.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_evalue_vector_is_the_weakest_closed_form() {
    on_large_stack(|| {
        let fixtures = [Confounded::new(400, 0x3106), Confounded::new(400, 0x3107)];
        let prepared_pair: Vec<_> =
            fixtures.iter().map(|fixture| fixture.full(InferenceMode::Frequentist)).collect();
        let coordinates: Vec<(&PreparedStudy, &StudyResult)> =
            prepared_pair.iter().map(|(study, result)| (study, result)).collect();
        let outcome =
            sensitivity_vector_range(&coordinates, &SensitivityVectorRequest::EValue, &ctx())
                .unwrap();
        let SensitivityVectorOutcome::EValue { standardized, bounds, range } = outcome else {
            panic!("an E-value outcome");
        };
        let mut values = Vec::new();
        let (mut weakest_point, mut weakest_limit) = (f64::INFINITY, f64::INFINITY);
        for (k, fixture) in fixtures.iter().enumerate() {
            let result = &prepared_pair[k].1;
            let effect = result.estimate().as_effect().unwrap().clone();
            let n = fixture.t.len();
            let ones = vec![1.0; n];
            let mut columns: Vec<&[f64]> = vec![ones.as_slice(), fixture.t.as_slice()];
            columns.extend(fixture.adjustment(result));
            let p = columns.len();
            let (_, rss) = ols(&columns, &fixture.y);
            let sd = (rss / (n - p) as f64).sqrt();
            check(standardized[k].2, sd, 1e-9, "residual sd");
            let d = effect.ate / sd;
            let point = evalue(risk_ratio(d));
            check(bounds[k].point, point, 1e-9, "point E-value");
            let s = effect.se_bootstrap().unwrap_or(effect.se_analytic()) / sd;
            let (low, high) = ((0.91 * d - 1.78 * s).exp(), (0.91 * d + 1.78 * s).exp());
            let nearest = if d >= 0.0 { low.max(1.0) } else { high.min(1.0) };
            let limit = if nearest.to_bits() == 1.0_f64.to_bits() { 1.0 } else { evalue(nearest) };
            check(bounds[k].limit.unwrap(), limit, 1e-9, "limit E-value");
            weakest_point = weakest_point.min(point);
            weakest_limit = weakest_limit.min(limit);
            values.extend([sd, point, limit]);
        }
        check(range.break_even.unwrap(), weakest_point, 1e-12, "break-even at the weakest outcome");
        check(
            range.break_even_significance.unwrap(),
            weakest_limit,
            1e-12,
            "significance break-even at the weakest outcome",
        );
        values.extend([weakest_point, weakest_limit]);
        score(
            "propagation_chain.retained_e_value_range",
            "retained_evalue_vector_is_the_weakest_closed_form",
            "sensitivity.retained_evalue_vector.assumption_range",
            "Frequentist",
            &values,
        );
    });
}

#[doc = "antecedent-measurement-group 2550 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.retained_mediation_correlation_range sensitivity.retained_mediation_correlation_vector.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_mediation_correlation_vector_is_the_nearest_residual_correlation.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_correlation_vector_is_the_nearest_residual_correlation() {
    on_large_stack(|| {
        let fixture = TwoMediatedOutcomes::new(500, 0x3108);
        let (s1, r1) = fixture.study(2);
        let (s2, r2) = fixture.study(3);
        let coordinates = [(&s1, &r1), (&s2, &r2)];
        let n = fixture.t.len();
        let ones = vec![1.0; n];
        let (one, t, m) = (ones.as_slice(), fixture.t.as_slice(), fixture.m.as_slice());
        let (a, med_residuals, _) = wls(&[one, t], m, None);
        let rss_m: f64 = med_residuals.iter().map(|e| e * e).sum();
        // Per outcome: the total effect, the residual correlation and the Imai, Keele and
        // Yamamoto direct-effect break-even, each written out from the normal equations.
        let (mut totals, mut rho_tildes, mut direct_break_evens) = (vec![], vec![], vec![]);
        for y in [&fixture.y1, &fixture.y2] {
            let (total, total_residuals, _) = wls(&[one, t], y, None);
            let rss_t: f64 = total_residuals.iter().map(|e| e * e).sum();
            let cross: f64 = med_residuals.iter().zip(&total_residuals).map(|(p, q)| p * q).sum();
            let rho_tilde = cross / (rss_t.sqrt() * rss_m.sqrt());
            let scale = a[1] * (rss_t / rss_m).sqrt();
            let k = (1.0 - rho_tilde * rho_tilde).sqrt();
            let w = (rho_tilde - total[1] / scale) / k;
            totals.push(total[1]);
            rho_tildes.push(rho_tilde);
            direct_break_evens.push(w / (1.0 + w * w).sqrt());
        }
        let nearest = |values: &[f64]| {
            values.iter().copied().min_by(|p, q| p.abs().total_cmp(&q.abs())).unwrap()
        };

        let outcome = sensitivity_vector_range(
            &coordinates,
            &SensitivityVectorRequest::MediationComponent(MediationComponent::Indirect),
            &ctx(),
        )
        .unwrap();
        let SensitivityVectorOutcome::MediationComponent { components, range: indirect } = outcome
        else {
            panic!("a mediation component outcome");
        };
        for k in 0..2 {
            check(components[k].total_effect, totals[k], 1e-9, "total effect");
        }
        let at_zero = indirect.tested.iter().find(|p| p.parameter == 0.0).unwrap().target;
        check(at_zero, 1.0, 1e-9, "every coordinate keeps its whole indirect effect at rho = 0");
        let indirect_break_even = nearest(&rho_tildes);
        check(indirect.break_even.unwrap(), indirect_break_even, 1e-9, "indirect break-even");

        let outcome = sensitivity_vector_range(
            &coordinates,
            &SensitivityVectorRequest::MediationComponent(MediationComponent::Direct),
            &ctx(),
        )
        .unwrap();
        let SensitivityVectorOutcome::MediationComponent { range: direct, .. } = outcome else {
            panic!("a mediation component outcome");
        };
        let direct_break_even = nearest(&direct_break_evens);
        check(direct.break_even.unwrap(), direct_break_even, 1e-9, "direct break-even");
        score(
            "propagation_chain.retained_mediation_correlation_range",
            "retained_mediation_correlation_vector_is_the_nearest_residual_correlation",
            "sensitivity.retained_mediation_correlation_vector.assumption_range",
            "Frequentist",
            &[
                totals[0],
                totals[1],
                at_zero,
                indirect.break_even.unwrap(),
                direct.break_even.unwrap(),
            ],
        );
    });
}

#[doc = "antecedent-measurement-group 2551 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.retained_mediation_path_bias_range sensitivity.retained_mediation_path_ovb_vector.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_mediation_path_ovb_vector_is_the_smallest_robustness_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_path_ovb_vector_is_the_smallest_robustness_value() {
    on_large_stack(|| {
        let fixture = TwoMediatedOutcomes::new(500, 0x3109);
        let (s1, r1) = fixture.study(2);
        let (s2, r2) = fixture.study(3);
        let coordinates = [(&s1, &r1), (&s2, &r2)];
        let request = SensitivityVectorRequest::MediationPath {
            path: MediationPath::MediatorOutcome,
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
        };
        let outcome = sensitivity_vector_range(&coordinates, &request, &ctx()).unwrap();
        let SensitivityVectorOutcome::MediationPath { paths, range } = outcome else {
            panic!("a mediation path outcome");
        };
        let ones = vec![1.0; fixture.t.len()];
        let mut values = Vec::new();
        let mut weakest = f64::INFINITY;
        for (k, y) in [&fixture.y1, &fixture.y2].into_iter().enumerate() {
            let (gamma, tstat, dof) =
                t_and_dof(&[ones.as_slice(), fixture.t.as_slice()], fixture.m.as_slice(), y);
            check(paths[k].mediator_outcome.estimate, gamma, 1e-9, "mediator-outcome coefficient");
            check(paths[k].mediator_outcome.dof, dof, 1e-12, "degrees of freedom");
            weakest = weakest.min(robustness_value(tstat, dof));
            values.push(paths[k].mediator_outcome.estimate);
        }
        check(range.break_even.unwrap(), weakest, 1e-9, "smallest robustness value");
        values.push(range.break_even.unwrap());
        score(
            "propagation_chain.retained_mediation_path_bias_range",
            "retained_mediation_path_ovb_vector_is_the_smallest_robustness_value",
            "sensitivity.retained_mediation_path_ovb_vector.assumption_range",
            "Frequentist",
            &values,
        );
    });
}

#[doc = "antecedent-measurement-group 2552 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.retained_omitted_variable_bias_range sensitivity.retained_omitted_variable_bias_vector.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_omitted_variable_bias_vector_is_the_weakest_short_model.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_omitted_variable_bias_vector_is_the_weakest_short_model() {
    on_large_stack(|| {
        let fixtures = [Confounded::new(400, 0x310A), Confounded::new(400, 0x310B)];
        let prepared_pair: Vec<_> = fixtures.iter().map(Confounded::short).collect();
        let coordinates: Vec<(&PreparedStudy, &StudyResult)> =
            prepared_pair.iter().map(|(study, result)| (study, result)).collect();
        let request = SensitivityVectorRequest::OmittedVariableBias {
            q: 1.0,
            alpha: 0.05,
            r2yz_extreme: 1.0,
        };
        let outcome = sensitivity_vector_range(&coordinates, &request, &ctx()).unwrap();
        let SensitivityVectorOutcome::OmittedVariableBias { summaries, range } = outcome else {
            panic!("an omitted-variable-bias outcome");
        };
        let mut values = Vec::new();
        let (mut weakest_value, mut weakest_share) = (f64::INFINITY, f64::INFINITY);
        for (k, fixture) in fixtures.iter().enumerate() {
            let ones = vec![1.0; fixture.t.len()];
            let (short, tstat, dof) = t_and_dof(
                &[ones.as_slice(), fixture.z1.as_slice()],
                fixture.t.as_slice(),
                fixture.y.as_slice(),
            );
            check(summaries[k].estimate, short, 1e-9, "short coefficient");
            check(summaries[k].dof, dof, 1e-12, "residual degrees of freedom");
            weakest_value = weakest_value.min(robustness_value(tstat, dof));
            // At R2dz = 0.5 and R2yz = 1 the adjusted estimate is the estimate less
            // `se sqrt(dof)`, so the share of the estimate left is `1 - sqrt(dof) / t`.
            weakest_share = weakest_share.min(1.0 - dof.sqrt() / tstat);
            values.push(summaries[k].estimate);
        }
        check(range.break_even.unwrap(), weakest_value, 1e-9, "smallest robustness value");
        let at_half = range
            .tested
            .iter()
            .find(|p| p.parameter.to_bits() == 0.5_f64.to_bits())
            .unwrap()
            .target;
        check(at_half, weakest_share, 1e-9, "weakest share left at 0.5");
        values.extend([range.break_even.unwrap(), at_half]);
        score(
            "propagation_chain.retained_omitted_variable_bias_range",
            "retained_omitted_variable_bias_vector_is_the_weakest_short_model",
            "sensitivity.retained_omitted_variable_bias_vector.assumption_range",
            "Frequentist",
            &values,
        );
    });
}

#[doc = "antecedent-measurement-group 2257 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_empirical_msm sensitivity.retained_empirical_msm.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_empirical_msm_at_lambda_one_is_the_stratified_contrast.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_empirical_msm_at_lambda_one_is_the_stratified_contrast() {
    on_large_stack(|| {
        let fixture = Stratified::new(600, 0x3106);
        let (study, result) = fixture.study();
        let outcome = study
            .sensitivity_range(
                &result,
                &SensitivityRangeRequest::MarginalSensitivity(MsmSensitivitySpec::new(2.0)),
                &ctx(),
            )
            .unwrap();
        let SensitivityRangeOutcome::MarginalSensitivity { result: bounds, .. } = outcome else {
            panic!("a marginal sensitivity outcome");
        };
        let n = fixture.z.len() as f64;
        let mut contrast = 0.0;
        for stratum in [0.0_f64, 1.0, 2.0] {
            let mean = |arm: f64| {
                let values: Vec<f64> = (0..fixture.z.len())
                    .filter(|&r| {
                        fixture.z[r].to_bits() == stratum.to_bits()
                            && fixture.t[r].to_bits() == arm.to_bits()
                    })
                    .map(|r| fixture.y[r])
                    .collect();
                values.iter().sum::<f64>() / values.len() as f64
            };
            let mass =
                fixture.z.iter().filter(|&&z| z.to_bits() == stratum.to_bits()).count() as f64 / n;
            contrast += mass * (mean(1.0) - mean(0.0));
        }
        check(bounds.identified, contrast, 1e-12, "identified contrast");
        let first = bounds.grid[0];
        assert_eq!(first.lambda.to_bits(), 1.0_f64.to_bits());
        check(first.lower, contrast, 1e-12, "lower bound at Lambda = 1");
        check(first.upper, contrast, 1e-12, "upper bound at Lambda = 1");
        assert!(
            bounds.grid.windows(2).all(|w| w[1].lower <= w[0].lower && w[1].upper >= w[0].upper)
        );
        score(
            "design_based.retained_sensitivity_empirical_msm",
            "retained_empirical_msm_at_lambda_one_is_the_stratified_contrast",
            "sensitivity.retained_empirical_msm.assumption_range",
            "Frequentist",
            &[bounds.identified, first.lower, first.upper],
        );
    });
}

// ------------------------------------------------------------------ posterior ranges

#[doc = "antecedent-measurement-group 2258 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_e_value_posterior sensitivity.retained_evalue_posterior.assumption_range cov.sensitivity_range.not_applicable.bayesian.none.l95.retained_evalue_posterior_matches_the_draw_quantiles.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_evalue_posterior_matches_the_draw_quantiles() {
    on_large_stack(|| {
        let fixture = Confounded::new(400, 0x3107);
        let inference = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400));
        let (study, result) = fixture.full(inference);
        let posterior = result.posterior.as_ref().unwrap();
        let effect = posterior.draws.column(posterior.effect_column().unwrap()).unwrap().to_vec();
        let variance_column = posterior
            .draws
            .schema
            .quantities
            .iter()
            .position(|q| matches!(q, antecedent_prob::PosteriorQuantityKind::ResidualVariance))
            .expect("a Gaussian outcome model retains its residual variance");
        let variance = posterior.draws.column(variance_column).unwrap().to_vec();
        let outcome = study
            .sensitivity_range(
                &result,
                &SensitivityRangeRequest::EValuePosterior { level: LEVEL },
                &ctx(),
            )
            .unwrap();
        let SensitivityRangeOutcome::EValuePosterior { draws, summary, range } = outcome else {
            panic!("a posterior E-value outcome");
        };
        let standardized: Vec<f64> =
            effect.iter().zip(&variance).map(|(e, v)| e / v.sqrt()).collect();
        for (got, want) in draws.iter().zip(&standardized) {
            check(*got, *want, 1e-12, "standardized draw");
        }
        let ratios: Vec<f64> = standardized.iter().map(|d| risk_ratio(*d)).collect();
        let centre = median(&ratios);
        check(summary.median_risk_ratio[0], centre, 1e-12, "posterior median risk ratio");
        check(summary.bounds[0].point, evalue(centre), 1e-9, "E-value of the median");
        check(range.break_even.unwrap(), evalue(centre), 1e-9, "break-even");
        // At strength 1 the bounding factor is 1: the posterior probability of the median's side.
        let side = ratios.iter().filter(|rr| if centre >= 1.0 { **rr > 1.0 } else { **rr < 1.0 });
        let probability = side.count() as f64 / ratios.len() as f64;
        assert_eq!(summary.retention[0].0.to_bits(), 1.0_f64.to_bits());
        check(summary.retention[0].1, probability, 1e-12, "retention at strength 1");
        score(
            "design_based.retained_sensitivity_e_value_posterior",
            "retained_evalue_posterior_matches_the_draw_quantiles",
            "sensitivity.retained_evalue_posterior.assumption_range",
            "Bayesian",
            &[summary.median_risk_ratio[0], summary.bounds[0].point, summary.retention[0].1],
        );
    });
}

#[doc = "antecedent-measurement-group 2259 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_omitted_variable_bias_posterior sensitivity.retained_omitted_variable_bias_posterior.assumption_range cov.sensitivity_range.not_applicable.bayesian.none.l95.retained_omitted_variable_bias_posterior_matches_the_hand_bias_scale.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_omitted_variable_bias_posterior_matches_the_hand_bias_scale() {
    on_large_stack(|| {
        let fixture = Confounded::new(400, 0x3108);
        let inference = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400));
        let (study, result) = fixture.full(inference);
        let posterior = result.posterior.as_ref().unwrap();
        let effect = posterior.draws.column(posterior.effect_column().unwrap()).unwrap().to_vec();
        let variance_column = posterior
            .draws
            .schema
            .quantities
            .iter()
            .position(|q| matches!(q, antecedent_prob::PosteriorQuantityKind::ResidualVariance))
            .expect("a Gaussian outcome model retains its residual variance");
        let variance = posterior.draws.column(variance_column).unwrap().to_vec();
        let request = SensitivityRangeRequest::OmittedVariableBiasPosterior {
            level: LEVEL,
            r2yz_extreme: 1.0,
        };
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::OmittedVariableBiasPosterior {
            coefficients,
            bias_scale,
            range,
        } = outcome
        else {
            panic!("a posterior omitted-variable-bias outcome");
        };
        assert_eq!(coefficients, effect);
        // sd(T | adjustment) on the linear-adjustment degrees of freedom, by hand.
        let n = fixture.t.len();
        let ones = vec![1.0; n];
        let mut columns: Vec<&[f64]> = vec![ones.as_slice()];
        columns.extend(fixture.adjustment(&result));
        let (_, rss) = ols(&columns, &fixture.t);
        let treatment_sd = (rss / (n - columns.len() - 1) as f64).sqrt();
        let hand_scale: Vec<f64> = variance.iter().map(|v| v.sqrt() / treatment_sd).collect();
        for (got, want) in bias_scale.iter().zip(&hand_scale) {
            check(*got, *want, 1e-9, "bias scale");
        }
        let centre = median(&coefficients);
        let direction = if centre >= 0.0 { 1.0 } else { -1.0 };
        // At R²dz = 0 nothing moves: the share left is one and the probability is the
        // posterior probability of the median's side.
        let at_zero = range.tested.iter().find(|p| p.parameter == 0.0).unwrap();
        let kept = coefficients.iter().filter(|b| direction * **b > 0.0).count() as f64;
        check(at_zero.test.unwrap(), kept / coefficients.len() as f64, 1e-12, "probability at 0");
        // At R²dz = 0.5 and R²yz = 1 every draw moves toward zero by its whole bias scale.
        let at_half =
            range.tested.iter().find(|p| p.parameter.to_bits() == 0.5_f64.to_bits()).unwrap();
        let moved: Vec<f64> =
            coefficients.iter().zip(&hand_scale).map(|(b, scale)| direction * b - scale).collect();
        check(at_half.target, median(&moved) / centre.abs(), 1e-9, "share left at 0.5");
        score(
            "design_based.retained_sensitivity_omitted_variable_bias_posterior",
            "retained_omitted_variable_bias_posterior_matches_the_hand_bias_scale",
            "sensitivity.retained_omitted_variable_bias_posterior.assumption_range",
            "Bayesian",
            &[at_zero.test.unwrap(), at_half.target, bias_scale[0]],
        );
    });
}

#[doc = "antecedent-measurement-group 2260 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_mediation_correlation_posterior sensitivity.retained_mediation_correlation_posterior.assumption_range cov.sensitivity_range.not_applicable.bayesian.none.l95.retained_mediation_correlation_posterior_matches_the_draw_formula.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_correlation_posterior_matches_the_draw_formula() {
    on_large_stack(|| {
        let fixture = Mediated::new(500, 0x3109);
        let (study, result) = fixture.study();
        let request = SensitivityRangeRequest::MediationPosterior {
            component: MediationComponent::Indirect,
            level: LEVEL,
            draws: 600,
        };
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::MediationPosterior { posterior, range, .. } = outcome else {
            panic!("a mediation posterior outcome");
        };
        let draws = posterior.beta_mediator.len();
        // Per draw, the indirect effect at rho = 0 is a gamma.
        let products: Vec<f64> = (0..draws)
            .map(|d| posterior.beta_mediator[d] * posterior.mediator_outcome[d])
            .collect();
        for d in 0..draws {
            let acme = posterior.beta_mediator[d] * posterior.sigma_total[d]
                / posterior.sigma_mediator[d]
                * posterior.rho_tilde[d];
            check(acme, products[d], 1e-9, "indirect effect at rho = 0");
        }
        // The reference posterior of the mediator regression is centred at least squares.
        let ones = vec![1.0; fixture.t.len()];
        let (a, _) = ols(&[ones.as_slice(), fixture.t.as_slice()], &fixture.m);
        let (mean, mcse) = mean_and_mcse(&posterior.beta_mediator);
        assert!((mean - a[1]).abs() <= 5.0 * mcse, "posterior mean {mean} against {}", a[1]);
        let centre = median(&products);
        let direction = centre.signum();
        let at_zero = range.tested.iter().find(|p| p.parameter == 0.0).unwrap();
        let kept = products.iter().filter(|x| direction * **x > 0.0).count() as f64;
        check(at_zero.test.unwrap(), kept / draws as f64, 1e-12, "probability at rho = 0");
        // At rho = 0.3, the Imai-Keele-Yamamoto curve per draw.
        let rho = 0.3_f64;
        let moved: Vec<f64> = (0..draws)
            .map(|d| {
                let scale = posterior.beta_mediator[d] * posterior.sigma_total[d]
                    / posterior.sigma_mediator[d];
                let r = posterior.rho_tilde[d];
                direction * scale * (r - rho * ((1.0 - r * r) / (1.0 - rho * rho)).sqrt())
            })
            .collect();
        let at_rho = range.tested.iter().find(|p| p.parameter.to_bits() == rho.to_bits()).unwrap();
        check(at_rho.target, median(&moved) / centre.abs(), 1e-9, "share left at rho = 0.3");
        score(
            "design_based.retained_sensitivity_mediation_correlation_posterior",
            "retained_mediation_correlation_posterior_matches_the_draw_formula",
            "sensitivity.retained_mediation_correlation_posterior.assumption_range",
            "Bayesian",
            &[at_zero.test.unwrap(), at_rho.target, mean],
        );
    });
}

#[doc = "antecedent-measurement-group 2261 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_mediation_component_e_value_posterior sensitivity.retained_mediation_component_evalue_posterior.assumption_range cov.sensitivity_range.not_applicable.bayesian.none.l95.retained_mediation_component_evalue_posterior_matches_the_draw_quantiles.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_component_evalue_posterior_matches_the_draw_quantiles() {
    on_large_stack(|| {
        let fixture = Mediated::new(500, 0x3110);
        let (study, result) = fixture.study();
        let request = SensitivityRangeRequest::MediationComponentEValuePosterior {
            component: MediationComponent::Indirect,
            level: LEVEL,
            draws: 600,
        };
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::MediationPosterior { posterior, evalue: summary, range } =
            outcome
        else {
            panic!("a mediation posterior outcome");
        };
        let summary = summary.expect("the E-value analysis reports its summary");
        // Each draw of a gamma over the total-effect regression's residual sd of the same draw.
        let ratios: Vec<f64> = (0..posterior.beta_mediator.len())
            .map(|d| {
                risk_ratio(
                    posterior.beta_mediator[d] * posterior.mediator_outcome[d]
                        / posterior.sigma_total[d],
                )
            })
            .collect();
        let centre = median(&ratios);
        check(summary.median_risk_ratio[0], centre, 1e-9, "posterior median risk ratio");
        check(summary.bounds[0].point, evalue(centre), 1e-9, "E-value of the median");
        check(range.break_even.unwrap(), evalue(centre), 1e-9, "break-even");
        let side = ratios.iter().filter(|rr| if centre >= 1.0 { **rr > 1.0 } else { **rr < 1.0 });
        let probability = side.count() as f64 / ratios.len() as f64;
        check(summary.retention[0].1, probability, 1e-12, "retention at strength 1");
        score(
            "design_based.retained_sensitivity_mediation_component_e_value_posterior",
            "retained_mediation_component_evalue_posterior_matches_the_draw_quantiles",
            "sensitivity.retained_mediation_component_evalue_posterior.assumption_range",
            "Bayesian",
            &[summary.median_risk_ratio[0], summary.bounds[0].point, summary.retention[0].1],
        );
    });
}

#[doc = "antecedent-measurement-group 2262 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_mediation_component_ovb_posterior sensitivity.retained_mediation_component_ovb_posterior.assumption_range cov.sensitivity_range.not_applicable.bayesian.none.l95.retained_mediation_component_ovb_posterior_matches_the_hand_mediator_scale.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_mediation_component_ovb_posterior_matches_the_hand_mediator_scale() {
    on_large_stack(|| {
        let fixture = Mediated::new(500, 0x3111);
        let (study, result) = fixture.study();
        let request = SensitivityRangeRequest::MediationComponentOvbPosterior {
            level: LEVEL,
            r2yz_extreme: 1.0,
            draws: 600,
        };
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::MediationPosterior { posterior, range, .. } = outcome else {
            panic!("a mediation posterior outcome");
        };
        // sd(M | T) on the outcome regression's degrees of freedom, by hand.
        let n = fixture.t.len();
        let ones = vec![1.0; n];
        let (_, rss) = ols(&[ones.as_slice(), fixture.t.as_slice()], &fixture.m);
        let mediator_scale = (rss / (n - 3) as f64).sqrt();
        check(posterior.mediator_scale, mediator_scale, 1e-9, "mediator scale");
        let coefficients = &posterior.mediator_outcome;
        let scale: Vec<f64> = posterior.sigma_outcome.iter().map(|s| s / mediator_scale).collect();
        let draws = coefficients.len() as f64;
        let centre = median(coefficients);
        let direction = if centre >= 0.0 { 1.0 } else { -1.0 };
        let at_zero = range.tested.iter().find(|p| p.parameter == 0.0).unwrap();
        let kept = coefficients.iter().filter(|b| direction * **b > 0.0).count() as f64;
        check(at_zero.test.unwrap(), kept / draws, 1e-12, "probability at 0");
        let at_half =
            range.tested.iter().find(|p| p.parameter.to_bits() == 0.5_f64.to_bits()).unwrap();
        let moved: Vec<f64> =
            coefficients.iter().zip(&scale).map(|(b, s)| direction * b - s).collect();
        check(at_half.target, median(&moved) / centre.abs(), 1e-9, "share left at 0.5");
        score(
            "design_based.retained_sensitivity_mediation_component_ovb_posterior",
            "retained_mediation_component_ovb_posterior_matches_the_hand_mediator_scale",
            "sensitivity.retained_mediation_component_ovb_posterior.assumption_range",
            "Bayesian",
            &[posterior.mediator_scale, at_zero.test.unwrap(), at_half.target],
        );
    });
}

// ------------------------------------------------------------------ marginal structural model

#[doc = "antecedent-measurement-group 2263 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_msm_parameters_ovb sensitivity.retained_msm_parameters_ovb.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_msm_parameters_ovb_matches_weighted_least_squares.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_msm_parameters_ovb_matches_weighted_least_squares() {
    on_large_stack(|| {
        let fixture = Regime::new(800, 0x3112);
        let (study, result) = fixture.study();
        let request =
            SensitivityRangeRequest::MsmParameters { q: 1.0, alpha: 0.05, r2yz_extreme: 1.0 };
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::MsmParameters { summaries, weights, range } = outcome else {
            panic!("an MSM parameter outcome");
        };
        let (_, hand_weights) = fixture.design();
        for (got, want) in weights.iter().zip(&hand_weights) {
            check(*got, *want, 1e-12, "stabilized weight");
        }
        let (beta, _, _, se) = fixture.fit(&hand_weights);
        let dof = effective_size(&hand_weights) - 3.0;
        let mut weakest = f64::INFINITY;
        let mut values = Vec::new();
        for t in 0..2 {
            check(summaries[t].estimate, beta[t + 1], 1e-9, "period parameter");
            check(summaries[t].standard_error, se[t], 1e-9, "robust standard error");
            check(summaries[t].dof, dof, 1e-9, "effective degrees of freedom");
            // The generating law: the period parameters are 2 and 1.5.
            assert!(
                (beta[t + 1] - MSM_TRUTH[t]).abs() <= 5.0 * se[t],
                "period {t}: {} against {}",
                beta[t + 1],
                MSM_TRUTH[t]
            );
            weakest = weakest.min(robustness_value(beta[t + 1] / se[t], dof));
            values.extend([summaries[t].estimate, summaries[t].standard_error]);
        }
        check(range.break_even.unwrap(), weakest, 1e-9, "smallest robustness value");
        values.push(range.break_even.unwrap());
        score(
            "design_based.retained_sensitivity_msm_parameters_ovb",
            "retained_msm_parameters_ovb_matches_weighted_least_squares",
            "sensitivity.retained_msm_parameters_ovb.assumption_range",
            "Frequentist",
            &values,
        );
    });
}

#[doc = "antecedent-measurement-group 2264 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_msm_parameters_e_value sensitivity.retained_msm_parameters_evalue.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_msm_parameters_evalue_matches_the_weighted_residual_scale.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_msm_parameters_evalue_matches_the_weighted_residual_scale() {
    on_large_stack(|| {
        let fixture = Regime::new(800, 0x3113);
        let (study, result) = fixture.study();
        let outcome = study
            .sensitivity_range(&result, &SensitivityRangeRequest::MsmParameterEValue, &ctx())
            .unwrap();
        let SensitivityRangeOutcome::MsmParameterEValue { summaries, residual_sd, bounds, range } =
            outcome
        else {
            panic!("an MSM E-value outcome");
        };
        let (_, weights) = fixture.design();
        let (beta, residuals, _, _) = fixture.fit(&weights);
        let total: f64 = weights.iter().sum();
        let sd =
            (residuals.iter().zip(&weights).map(|(r, w)| w * r * r).sum::<f64>() / total).sqrt();
        check(residual_sd, sd, 1e-9, "weighted residual sd");
        let mut points = Vec::new();
        for t in 0..2 {
            check(summaries[t].estimate, beta[t + 1], 1e-9, "period parameter");
            let point = evalue(risk_ratio(beta[t + 1] / sd));
            check(bounds[t].point, point, 1e-9, "point E-value");
            points.push(point);
        }
        let weakest = points.iter().copied().fold(f64::INFINITY, f64::min);
        check(range.break_even.unwrap(), weakest, 1e-12, "break-even at the weakest period");
        score(
            "design_based.retained_sensitivity_msm_parameters_e_value",
            "retained_msm_parameters_evalue_matches_the_weighted_residual_scale",
            "sensitivity.retained_msm_parameters_evalue.assumption_range",
            "Frequentist",
            &[residual_sd, bounds[0].point, bounds[1].point, weakest],
        );
    });
}

#[doc = "antecedent-measurement-group 2265 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_msm_parameters_refit_ovb sensitivity.retained_msm_parameters_refit_ovb.assumption_range cov.sensitivity_range.not_applicable.frequentist.none.l95.retained_msm_parameters_refit_recovers_the_generating_parameters.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_msm_parameters_refit_recovers_the_generating_parameters() {
    on_large_stack(|| {
        let fixture = Regime::new(800, 0x3114);
        let (study, result) = fixture.study();
        // The denominator models are the correctly specified logistic regressions on the
        // measured history; the numerators are the marginal probabilities.
        let mut refit = MsmRefitRequest::new(vec![vec![], vec![]], vec![vec![v(1)], vec![v(2)]], 7);
        refit.replicates = 99;
        let request = SensitivityRangeRequest::MsmParametersRefittingWeights(refit);
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::MsmParametersRefittingWeights { fit, range } = outcome else {
            panic!("an MSM refit outcome");
        };
        assert_eq!(fit.replicates.0 + fit.replicates.1, 99);
        assert!(fit.replicates.0 >= 90, "replicates {:?}", fit.replicates);
        let mut weakest = f64::INFINITY;
        let mut values = Vec::new();
        for t in 0..2 {
            let summary = fit.refit[t];
            // The generating law: the period parameters are 2 and 1.5.
            assert!(
                (summary.estimate - MSM_TRUTH[t]).abs() <= 5.0 * summary.standard_error,
                "period {t}: {} (se {}) against {}",
                summary.estimate,
                summary.standard_error,
                MSM_TRUTH[t]
            );
            weakest = weakest
                .min(robustness_value(summary.estimate / summary.standard_error, summary.dof));
            values.extend([summary.estimate, summary.standard_error]);
        }
        check(range.break_even.unwrap(), weakest, 1e-9, "smallest robustness value");
        values.push(range.break_even.unwrap());
        score(
            "design_based.retained_sensitivity_msm_parameters_refit_ovb",
            "retained_msm_parameters_refit_recovers_the_generating_parameters",
            "sensitivity.retained_msm_parameters_refit_ovb.assumption_range",
            "Frequentist",
            &values,
        );
    });
}

/// The posterior of the weighted design, written out here: the weights normalized to the
/// effective size, the weighted least-squares fit under them, its residual sum of squares,
/// `n_eff - 3` degrees of freedom and the exposures' residual scales (Frisch-Waugh:
/// `RSS(A_t ~ 1 + A_-t) = 1 / [(X^T W X)^-1]_tt`).
fn msm_posterior_closed_form(fixture: &Regime) -> (Vec<f64>, f64, f64, [f64; 2]) {
    let (_, weights) = fixture.design();
    let total: f64 = weights.iter().sum();
    let effective = effective_size(&weights);
    let normalized: Vec<f64> = weights.iter().map(|w| w * effective / total).collect();
    let (beta, residuals, inv, _) = fixture.fit(&normalized);
    let rss: f64 = residuals.iter().zip(&normalized).map(|(r, w)| w * r * r).sum();
    let dof = effective - 3.0;
    let scale = [(1.0 / (inv[1][1] * dof)).sqrt(), (1.0 / (inv[2][2] * dof)).sqrt()];
    (beta, rss, dof, scale)
}

#[doc = "antecedent-measurement-group 2266 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_msm_parameters_e_value_posterior sensitivity.retained_msm_parameters_evalue_posterior.assumption_range cov.sensitivity_range.not_applicable.bayesian.none.l95.retained_msm_parameters_evalue_posterior_matches_the_conjugate_fit.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_msm_parameters_evalue_posterior_matches_the_conjugate_fit() {
    on_large_stack(|| {
        let fixture = Regime::new(800, 0x3115);
        let (study, result) = fixture.study();
        let request =
            SensitivityRangeRequest::MsmParameterEValuePosterior { level: LEVEL, draws: 4000 };
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::MsmParameterPosterior { posterior, evalue: summary, range } =
            outcome
        else {
            panic!("an MSM posterior outcome");
        };
        let summary = summary.expect("the E-value analysis reports its summary");
        let (beta, rss, dof, _) = msm_posterior_closed_form(&fixture);
        check(posterior.dof, dof, 1e-12, "degrees of freedom");
        check(posterior.rss, rss, 1e-9, "weighted residual sum of squares");
        let mut points = Vec::new();
        let mut values = Vec::new();
        for t in 0..2 {
            check(posterior.estimates[t], beta[t + 1], 1e-9, "period parameter");
            let (mean, mcse) = mean_and_mcse(&posterior.coefficients[t]);
            assert!(
                (mean - beta[t + 1]).abs() <= 5.0 * mcse,
                "period {t}: posterior mean {mean} against {}",
                beta[t + 1]
            );
            let ratios: Vec<f64> = posterior.coefficients[t]
                .iter()
                .zip(&posterior.sigma)
                .map(|(b, s)| risk_ratio(b / s))
                .collect();
            let centre = median(&ratios);
            check(summary.median_risk_ratio[t], centre, 1e-9, "posterior median risk ratio");
            check(summary.bounds[t].point, evalue(centre), 1e-9, "E-value of the median");
            points.push(evalue(centre));
            values.extend([posterior.estimates[t], summary.median_risk_ratio[t]]);
        }
        let weakest = points.iter().copied().fold(f64::INFINITY, f64::min);
        check(range.break_even.unwrap(), weakest, 1e-9, "break-even at the weakest period");
        values.push(range.break_even.unwrap());
        score(
            "design_based.retained_sensitivity_msm_parameters_e_value_posterior",
            "retained_msm_parameters_evalue_posterior_matches_the_conjugate_fit",
            "sensitivity.retained_msm_parameters_evalue_posterior.assumption_range",
            "Bayesian",
            &values,
        );
    });
}

#[doc = "antecedent-measurement-group 2267 once"]
#[doc = "antecedent-measurement-assay capability:design_based.retained_sensitivity_msm_parameters_ovb_posterior sensitivity.retained_msm_parameters_ovb_posterior.assumption_range cov.sensitivity_range.not_applicable.bayesian.none.l95.retained_msm_parameters_ovb_posterior_matches_the_exposure_scale.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn retained_msm_parameters_ovb_posterior_matches_the_exposure_scale() {
    on_large_stack(|| {
        let fixture = Regime::new(800, 0x3116);
        let (study, result) = fixture.study();
        let request = SensitivityRangeRequest::MsmParametersOvbPosterior {
            level: LEVEL,
            r2yz_extreme: 1.0,
            draws: 4000,
        };
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::MsmParameterPosterior { posterior, evalue, range } = outcome
        else {
            panic!("an MSM posterior outcome");
        };
        assert!(evalue.is_none());
        let (beta, _, _, scale) = msm_posterior_closed_form(&fixture);
        let draws = posterior.sigma.len();
        let mut kept = vec![true; draws];
        let mut share = f64::INFINITY;
        for t in 0..2 {
            check(posterior.estimates[t], beta[t + 1], 1e-9, "period parameter");
            check(posterior.exposure_scale[t], scale[t], 1e-9, "exposure residual scale");
            let column = &posterior.coefficients[t];
            let centre = median(column);
            let direction = if centre >= 0.0 { 1.0 } else { -1.0 };
            for (flag, b) in kept.iter_mut().zip(column) {
                *flag &= direction * b > 0.0;
            }
            // At R²dz = 0.5 and R²yz = 1 each draw moves toward zero by sigma / scale.
            let moved: Vec<f64> = column
                .iter()
                .zip(&posterior.sigma)
                .map(|(b, s)| direction * b - s / scale[t])
                .collect();
            share = share.min(median(&moved) / centre.abs());
        }
        let at_zero = range.tested.iter().find(|p| p.parameter == 0.0).unwrap();
        let probability = kept.iter().filter(|flag| **flag).count() as f64 / draws as f64;
        check(at_zero.test.unwrap(), probability, 1e-12, "joint probability at 0");
        let at_half =
            range.tested.iter().find(|p| p.parameter.to_bits() == 0.5_f64.to_bits()).unwrap();
        check(at_half.target, share, 1e-9, "smallest share left at 0.5");
        score(
            "design_based.retained_sensitivity_msm_parameters_ovb_posterior",
            "retained_msm_parameters_ovb_posterior_matches_the_exposure_scale",
            "sensitivity.retained_msm_parameters_ovb_posterior.assumption_range",
            "Bayesian",
            &[posterior.exposure_scale[0], posterior.exposure_scale[1], probability, share],
        );
    });
}
