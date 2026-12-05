//! Fixed retained-target refutation.
//!
//! A conjugate study of three hundred rows is refit at each declared prior-scale
//! factor. The compiled prior-sensitivity report equals the shift of those retained
//! draws, measured from their own means and covariance.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::{Arc, mpsc};

use antecedent::analysis::target_validation::{
    TargetRefitOptions, TargetRefutationConfig, TargetRefuterKind, TargetSuite,
    result_refutation_target,
};
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{AverageEffectQuery, CausalQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const ROWS: usize = 300;
const SEED: u64 = 16;
const DRAWS: usize = 200;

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

fn confounded(n: usize, seed: u64) -> TabularData {
    let mut stream = Stream(seed);
    let (mut treatment, mut outcome, mut first, mut second) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let a = stream.normal();
        let b = stream.normal();
        let treated = stream.bernoulli(1.0 / (1.0 + (-(0.6 * a + 0.5 * b)).exp()));
        treatment.push(treated);
        outcome.push(0.7 * treated + 0.8 * a + 0.6 * b + stream.normal());
        first.push(a);
        second.push(b);
    }
    TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z1", first.as_slice()),
        ("z2", second.as_slice()),
    ])
    .unwrap()
}

fn draws(result: &StudyResult) -> Vec<f64> {
    let posterior = result.posterior.as_ref().unwrap();
    posterior.draws.column(posterior.effect_column().unwrap()).unwrap().to_vec()
}

fn moments(draws: &[f64]) -> (f64, f64) {
    let count = draws.len();
    let mean = draws.iter().sum::<f64>() / count as f64;
    let variance = draws.iter().map(|draw| (draw - mean).powi(2)).sum::<f64>() / (count - 1) as f64;
    (mean, variance)
}

/// Largest Mahalanobis shift of an alternative posterior mean, in baseline
/// posterior standard deviations, from the retained draws alone.
fn shift_of(baseline: &[f64], alternatives: &[(Arc<str>, Vec<f64>)]) -> (f64, f64) {
    let (base_mean, base_variance) = moments(baseline);
    let mut worst = f64::NEG_INFINITY;
    let mut worst_mean = base_mean;
    for (_, draws) in alternatives {
        let (mean, _) = moments(draws);
        let shift = (mean - base_mean).abs() / base_variance.sqrt();
        if shift > worst {
            worst = shift;
            worst_mean = mean;
        }
    }
    (worst, worst_mean)
}

fn prior_comparison() -> (Vec<f64>, bool) {
    let data = confounded(ROWS, SEED);
    let context = ExecutionContext::for_tests(0x5345_4E53);
    let base = BayesianConfig::conjugate().n_draws(DRAWS);
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(2, 0), (2, 1), (3, 0), (3, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let build = |config: BayesianConfig| {
        Study::tabular(data.clone())
            .graph(graph.clone())
            .query(CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(
                VariableId::from_raw(0),
                VariableId::from_raw(1),
            )))
            .inference(InferenceMode::Bayesian(config))
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .prepare(&context)
            .unwrap()
    };
    let study = build(base.clone());
    let result = study.estimate(&data, &context).unwrap();
    let options = TargetRefitOptions::default();
    let outcome = study
        .refute_retained_target(
            &result,
            TargetSuite::Cheap,
            &TargetRefutationConfig { replicates: 2, ..TargetRefutationConfig::default() },
            &options,
            &context,
        )
        .unwrap();
    let compiled = outcome
        .run
        .reports
        .iter()
        .find(|report| report.kind == TargetRefuterKind::PriorSensitivity)
        .expect("the compiled prior-sensitivity report");
    let alternatives: Vec<(Arc<str>, Vec<f64>)> = options
        .prior_scale_factors
        .iter()
        .map(|&factor| {
            let mut config = base.clone();
            config.prior_scale *= factor;
            let refit = build(config).estimate(&data, &context).unwrap();
            (Arc::from(format!("prior_scale x{factor}")), draws(&refit))
        })
        .collect();
    let target = result_refutation_target(&result).unwrap();
    let baseline = draws(&result);
    assert_eq!(target.dimension(), 1, "this conjugate effect is one coordinate");
    let (shift, worst_mean) = shift_of(&baseline, &alternatives);
    let values: Vec<f64> =
        std::iter::once(compiled.statistic.value).chain(compiled.refuted.iter().copied()).collect();
    let passed = (compiled.statistic.value - shift).abs() <= 1e-9
        && compiled.refuted.len() == 1
        && (compiled.refuted[0] - worst_mean).abs() <= 1e-9
        && compiled.passed == (shift <= options.prior_shift_tolerance)
        && compiled.target.identity() == target.identity();
    (values, passed)
}

#[doc = "antecedent-measurement-group 2028 once"]
#[doc = "antecedent-measurement-assay capability:design_based.target_refutation_retained validate.target_refutation_retained.diagnostic cov.target_refutation_retained.not_applicable.frequentist.none.l95.prior_sensitivity_matches_the_direct_check.v2_validation_not_applicable.refit_draws"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn prior_sensitivity_matches_the_direct_check() {
    let test = "prior_sensitivity_matches_the_direct_check";
    let unit = "design_based.target_refutation_retained";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "conjugate_prior_scale_factors", interval: "none" },
        LEVEL,
    )
    .labelled("refit_draws")
    .measures("capability", unit)
    .for_product("validate.target_refutation_retained.diagnostic");
    let construction = Construction {
        query: "TargetRefutationRetained".into(),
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
        row_count: u64::try_from(ROWS).unwrap(),
        replicates_ok: None,
        posterior_draws: Some(u32::try_from(DRAWS).unwrap()),
        unidentified_mass: 0.0,
    };
    let (send, recv) = mpsc::channel();
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || send.send(prior_comparison()).unwrap())
        .unwrap()
        .join()
        .unwrap();
    let (values, passed) = recv.recv().unwrap();
    assert!(passed, "refit draws: {values:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_1e-9_of_the_retained_draw_shift");
}
