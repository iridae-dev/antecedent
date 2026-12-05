//! Coverage designs for the normal-approximation interval of randomized effects with missing
//! outcomes: responder weighting under outcomes missing at random given a baseline covariate,
//! and the responder difference in means under outcomes missing completely at random.
//!
//! The routes publish no interval until a record measures one. These designs score the
//! candidate construction `effect ± z_{0.975} · sqrt(variance)` from the estimator that
//! backs each route, on 600 participants (the grid varies the size), at effect 0.3 with 15%
//! of outcomes missing at random on the baseline. They are `#[ignore]`d measurement designs
//! registered in `assurance/measurement/measurement_groups.toml`; the coverage record is the only
//! missing piece. The fixed-seed truth checks of the same estimators are the unit tests of
//! `crates/antecedent-estimate/src/randomized_missing.rs` and
//! `crates/antecedent/tests/missing_data_routes.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::result::ImputationReport;
use antecedent::{RefuteSuite, Study, StudyResult};
use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::{ImputationSpec, TabularData};
use antecedent_estimate::randomized_missing::responder_weighted_itt;
use antecedent_kernels::standard_normal;
use common::measurement;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, Z95, grid_n, grid_seed,
    map_replicates, n_sim,
};

const INTERVAL: &str = "analytic_se";
const TRUTH: f64 = 0.3;

/// Which missingness mechanism a replicate draws.
#[derive(Clone, Copy)]
enum Mechanism {
    /// Responding depends on the baseline covariate, differently by arm.
    AtRandomGivenBaseline,
    /// Responding is independent of everything (15% missing).
    CompletelyAtRandom,
}

/// One replicate: the scored interval and the row count, or `None` when the fit refuses.
fn replicate(n: usize, seed: u64, mechanism: Mechanism) -> Option<((f64, f64), u64)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x4D01);
    let (mut y, mut seen, mut arm, mut x) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let treated = i % 2 == 1;
        let baseline = standard_normal(&mut rng);
        y.push(
            1.0 + TRUTH * f64::from(u8::from(treated)) + 1.2 * baseline + standard_normal(&mut rng),
        );
        let p = match mechanism {
            Mechanism::AtRandomGivenBaseline => {
                let eta = 1.7 - (0.6 + 0.3 * f64::from(u8::from(treated))) * baseline;
                1.0 / (1.0 + (-eta).exp())
            }
            Mechanism::CompletelyAtRandom => 0.85,
        };
        seen.push(rng.next_f64() < p);
        arm.push(treated);
        x.push(baseline);
    }
    let covariates: &[f64] = match mechanism {
        Mechanism::AtRandomGivenBaseline => &x,
        Mechanism::CompletelyAtRandom => &[],
    };
    let ncov = usize::from(matches!(mechanism, Mechanism::AtRandomGivenBaseline));
    let fit = responder_weighted_itt(&y, &seen, &arm, covariates, ncov).ok()?;
    let radius = Z95 * fit.variance.sqrt();
    Some(((fit.effect - radius, fit.effect + radius), n as u64))
}

fn construction(estimator: &str) -> Construction {
    Construction {
        query: "RandomizedEffect".into(),
        graph_class: "RandomizedTrial".into(),
        structure: "design".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: estimator.into(),
        interval_method: INTERVAL.into(),
        se_kind: "influence".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "randomized_itt".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

fn measure(test: &'static str, dgp: &'static str, estimator: &str, mechanism: Mechanism) {
    let n = grid_n(600);
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: INTERVAL }, REPORTED_LEVEL)
            .measures("capability", "estimate.uncertainty");
    for row in map_replicates(n_sim(), |rep| replicate(n, grid_seed(71_000 + rep), mechanism)) {
        let Some((interval, rows)) = row else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &construction(estimator),
            ScopeFacts {
                row_count: rows,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(interval), TRUTH);
    }
    tally.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn responder_weighted_mar_interval() {
    measure(
        "responder_weighted_mar_interval",
        "randomized_trial_attrition_mar_on_baseline",
        "randomized_responder_weighted",
        Mechanism::AtRandomGivenBaseline,
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn responder_complete_case_mcar_interval() {
    measure(
        "responder_complete_case_mcar_interval",
        "randomized_trial_attrition_mcar",
        "randomized_responder_complete_case",
        Mechanism::CompletelyAtRandom,
    );
}

const IMPUTATIONS: u32 = 6;
const EFFECT: f64 = 1.0;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x4D49_0003)
}

fn spec() -> ImputationSpec {
    ImputationSpec::new().with_imputations(IMPUTATIONS).with_iterations(4).with_seed(17)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(v(0), v(1))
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
}

/// Treatment `t`, outcome `y = t + 0.7 z + 1.2 w + e`, confounder `z` and a predictor `w` of the
/// outcome and of its missingness; `y` is missing at random given `w`, `z` for one row in ten.
fn raw_columns(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Stream(seed);
    let (mut t, mut y, mut z, mut w) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let zi = rng.normal();
        let wi = rng.normal();
        let ti = f64::from(u8::from(rng.next() < 1.0 / (1.0 + (-0.8 * zi).exp())));
        let yi = EFFECT * ti + 0.7 * zi + 1.2 * wi + rng.normal();
        let p_missing = 1.0 / (1.0 + (-(1.2 * wi - 0.6)).exp());
        y.push(if rng.next() < p_missing { f64::NAN } else { yi });
        z.push(if i % 10 == 3 { f64::NAN } else { zi });
        t.push(ti);
        w.push(wi);
    }
    vec![t, y, z, w]
}

fn report_of(result: &StudyResult) -> &ImputationReport {
    let missing = result.missing_data().as_ref().expect("a missing-data report");
    assert_eq!(missing.policy().name(), "multiple_imputation");
    missing.imputation.as_ref().expect("an imputation report")
}

/// The pooled interval `pooled ± t(0.975, df) sqrt(total)` of one multiple-imputation route.
fn pooled_interval(result: &StudyResult) -> Option<(f64, f64)> {
    let report = report_of(result);
    let effect = result.estimate().as_effect()?;
    let t = antecedent_stats::student_t_ppf(0.975, report.df?);
    let half = t * report.total.sqrt();
    (effect.ate.is_finite() && half.is_finite()).then_some((effect.ate - half, effect.ate + half))
}

fn named_table(names: &[&str], values: &[Vec<f64>]) -> TabularData {
    TabularData::from_f64_columns(names.iter().zip(values).map(|(n, c)| (*n, c.as_slice())))
        .unwrap()
}

/// Coverage of the effect `1.0` by Rubin's pooled interval of the matching and stratification
/// routes under multiple imputation.
///
/// Design: the [`raw_columns`] law at `n = 600` (`y = t + 0.7 z + 1.2 w + e`, logistic treatment
/// on `z`, `y` missing at random given `w`, one row in ten of `z` missing), six imputations, the
/// route's own pooled point and Rubin total variance; the band is `pooled +- t(0.975, df)
/// sqrt(total)` with the report's Rubin degrees of freedom, scored against `EFFECT` at level
/// `0.95`. The three estimators share one tally per estimator.
#[doc = "antecedent-measurement-group 2587 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn matching_and_stratification_pooled_intervals_cover_the_effect_l95() {
    let n = measurement::grid_n(600);
    for (estimator, name) in [
        (antecedent::EstimatorId::PropensityMatching, "propensity_matching"),
        (antecedent::EstimatorId::PropensityStratification, "propensity_stratification"),
        (antecedent::EstimatorId::DistanceMatching, "distance_matching"),
    ] {
        let mut tally = measurement::CoverageTally::new(
            format!("matching_and_stratification_pooled_intervals_cover_the_effect_l95_{name}"),
            0.95,
        );
        let bands = measurement::map_replicates(measurement::n_sim(), |rep| {
            let values = raw_columns(n, measurement::grid_seed(0x4D49_1000 + rep));
            let data = named_table(&["t", "y", "z", "w"], &values);
            let mut dag = antecedent_graph::Dag::empty();
            let ids: Vec<_> = (0..4)
                .map(|i| dag.add_node(antecedent_graph::NodeRef::Static(v(i))).unwrap())
                .collect();
            for (a, b) in [(2, 0), (2, 1), (0, 1), (3, 1)] {
                dag.insert_directed(ids[a], ids[b]).unwrap();
            }
            let result = Study::tabular(data)
                .query(query())
                .graph(dag)
                .estimator(estimator)
                .bootstrap_replicates(0)
                .refute(RefuteSuite::None)
                .missing(antecedent_data::MissingDeclaration::new(
                    antecedent_data::MissingPolicy::MultipleImputation(spec()),
                ))
                .build()
                .ok()?
                .run(&ctx())
                .ok()?;
            Some(pooled_interval(&result))
        });
        for band in bands {
            match band {
                Some(interval) => tally.record(interval, EFFECT),
                None => tally.skip(),
            }
        }
        tally.assert();
    }
}

/// Coverage of the mediated effect `0.6 * 0.5 = 0.3` by Rubin's pooled interval of the static
/// mediation decomposition under multiple imputation with a within-table bootstrap.
///
/// Design: `z -> t, m, y`, `t -> m, y`, `m -> y`. The equations are
/// `m = 0.6 t + 0.2 z + 0.3 e` and `y = 0.4 t + 0.5 m + 0.3 z + 0.2 e`. The outcome is missing
/// with probability logistic in `z - 0.8`, and the mediator is missing in 8% of rows.
/// six imputations each with a 40-replicate bootstrap standard error pooled by Rubin's rules; the
/// band is `pooled +- t(0.975, df) sqrt(total)` scored against `0.3` at level `0.95`.
#[doc = "antecedent-measurement-group 2588 once"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pooled_static_mediation_interval_covers_the_mediated_effect_l95() {
    use antecedent_core::{CausalQuery, Intervention, MediationContrast, MediationQuery, Value};
    let mut tally = measurement::CoverageTally::new(
        "pooled_static_mediation_interval_covers_the_mediated_effect_l95",
        0.95,
    );
    let bands = measurement::map_replicates(measurement::n_sim(), |rep| {
        let mut rng = Stream(measurement::grid_seed(0x4D49_2000 + rep));
        let (mut t, mut m, mut y, mut z) = (vec![], vec![], vec![], vec![]);
        for _ in 0..600 {
            let zi = rng.normal();
            let ti = 0.5 * zi + rng.normal();
            let mi = 0.6 * ti + 0.2 * zi + 0.3 * rng.normal();
            let yi = 0.4 * ti + 0.5 * mi + 0.3 * zi + 0.2 * rng.normal();
            y.push(if rng.next() < 1.0 / (1.0 + (-(zi - 0.8)).exp()) { f64::NAN } else { yi });
            m.push(if rng.next() < 0.08 { f64::NAN } else { mi });
            t.push(ti);
            z.push(zi);
        }
        let data = named_table(&["t", "m", "y", "z"], &[t, m, y, z]);
        let mut dag = antecedent_graph::Dag::with_variables(4);
        for (a, b) in [(3, 0), (3, 1), (3, 2), (0, 1), (0, 2), (1, 2)] {
            dag.insert_directed(
                antecedent_graph::DenseNodeId::from_raw(a),
                antecedent_graph::DenseNodeId::from_raw(b),
            )
            .unwrap();
        }
        let mut query = MediationQuery::binary(v(0), v(2), [v(1)], MediationContrast::Mediated);
        query.control = Intervention::set(v(0), Value::f64(0.0));
        query.active = Intervention::set(v(0), Value::f64(1.0));
        let declared = spec().with_bootstrap_replicates(40);
        let result = Study::tabular(data.clone())
            .graph(dag)
            .query(CausalQuery::Mediation(query))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .missing(antecedent_data::MissingDeclaration::new(
                antecedent_data::MissingPolicy::MultipleImputation(declared),
            ))
            .build()
            .ok()?
            .prepare(&ctx())
            .ok()?
            .estimate(&data, &ctx())
            .ok()?;
        Some(pooled_interval(&result))
    });
    for band in bands {
        match band {
            Some(interval) => tally.record(interval, 0.3),
            None => tally.skip(),
        }
    }
    tally.assert();
}
