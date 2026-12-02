//! Engineering tests of the surface `bootstrap_effect_precision.rs` covers. `bootstrap_effect_precision.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::cast_precision_loss, reason = "bounded simulation dimensions")]
#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;
#[path = "common/candidate_calibration.rs"]
mod candidate;
use antecedent_core::ExecutionContext;
use antecedent_estimate::latent_class_effects::{
    LatentClassConfig, LatentClassData, fit_latent_class_effects,
};
struct MixtureFixture {
    treatment: Vec<f64>,
    outcome: Vec<f64>,
    covariates: [Vec<f64>; 1],
    // Only the independent nonignored oracle reads labels; no estimator receives them.
    generating_class: Vec<usize>,
}
impl MixtureFixture {
    fn data(&self) -> LatentClassData<'_> {
        LatentClassData {
            treatment: &self.treatment,
            outcome: &self.outcome,
            covariates: &self.covariates,
        }
    }
}
fn mixture_fixture(n: usize, seed: u64) -> MixtureFixture {
    let mut rng = candidate::Generator::new(seed);
    let (mut a, mut x, mut y, mut classes) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for _ in 0..n {
        let av = rng.binary(0.5) as f64;
        let xv = (rng.uniform() * 3.).floor() - 1.;
        let second = rng.binary(0.4) == 1;
        a.push(av);
        x.push(xv);
        y.push((if second { 20. - 2. * av } else { av }) + 0.3 * xv + 0.5 * rng.normal());
        classes.push(usize::from(second));
    }
    MixtureFixture { treatment: a, outcome: y, covariates: [x], generating_class: classes }
}
fn mixture_config(seed: u64, bootstrap_replicates: usize) -> LatentClassConfig {
    let mut config = LatentClassConfig::new(2, seed).declare_conditional_randomization();
    config.restarts = 10;
    config.max_iterations = 500;
    config.tolerance = 1e-10;
    config.min_class_weight = 0.05;
    config.min_separation = 0.7;
    config.variance_floor = 1e-8;
    config.bootstrap_replicates = bootstrap_replicates;
    config
}

/// Three original point fits check supported design and an independent sufficient-
/// statistics oracle before measurement. No repeated calibration or bootstrap runs.
#[test]
fn latent_mixture_fixture_supported_design_and_independent_truth_prerequisite() {
    for n in [200, 400, 800] {
        let fixture = mixture_fixture(n, 0xB44C_0001);
        let points: std::collections::BTreeSet<_> = fixture
            .treatment
            .iter()
            .zip(&fixture.covariates[0])
            .map(|(a, x)| (a.to_bits(), x.to_bits()))
            .collect();
        assert_eq!(points.len(), 6, "all declared A/X points are represented");
        let config = mixture_config(0xB44C_0001, 0); // Prerequisite only, not SE measurement.
        assert!(config.initial_labels.is_none());
        let result =
            fit_latent_class_effects(&fixture.data(), &config, &ExecutionContext::for_tests(1))
                .expect("supported fixture must reach original point fitting");
        assert!(result.bootstrap.is_none());
        let mut oracle = Vec::new();
        for class in 0..2 {
            let rows: Vec<_> = fixture
                .generating_class
                .iter()
                .enumerate()
                .filter_map(|(i, c)| (*c == class).then_some(i))
                .collect();
            let count = rows.len() as f64;
            let a = rows.iter().map(|i| fixture.treatment[*i]).sum::<f64>() / count;
            let x = rows.iter().map(|i| fixture.covariates[0][*i]).sum::<f64>() / count;
            let y = rows.iter().map(|i| fixture.outcome[*i]).sum::<f64>() / count;
            let (mut aa, mut xx, mut ax, mut ay, mut xy) = (0., 0., 0., 0., 0.);
            for i in &rows {
                let da = fixture.treatment[*i] - a;
                let dx = fixture.covariates[0][*i] - x;
                let dy = fixture.outcome[*i] - y;
                aa += da * da;
                xx += dx * dx;
                ax += da * dx;
                ay += da * dy;
                xy += dx * dy;
            }
            let determinant = aa * xx - ax * ax;
            assert!(determinant > 0.);
            let effect = (ay * xx - xy * ax) / determinant;
            let covariate = (xy * aa - ay * ax) / determinant;
            oracle.push((
                effect,
                rows.len() as f64 / n as f64,
                y - effect * a - covariate * x,
                covariate,
            ));
        }
        oracle.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (actual, expected) in result.classes.iter().zip(&oracle) {
            assert!((actual.effect - expected.0).abs() < 1e-8);
            assert!((actual.weight - expected.1).abs() < 1e-8);
            assert!((actual.intercept - expected.2).abs() < 1e-8);
            assert!((actual.covariate_coefficients[0] - expected.3).abs() < 1e-8);
        }
        let average: f64 = oracle.iter().map(|r| r.0 * r.1).sum();
        assert!((result.mixture_average_effect - average).abs() < 1e-8);
        // Removing X must retain the original support refusal, not relax the guard.
        let unsupported = LatentClassData {
            treatment: &fixture.treatment,
            outcome: &fixture.outcome,
            covariates: &[],
        };
        let error =
            fit_latent_class_effects(&unsupported, &config, &ExecutionContext::for_tests(1))
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains(antecedent_core::reason_details::latent_class::DESIGN_SUPPORT_TOO_SMALL)
        );
    }
    // Independent finite population contrasts (noise mean zero) at each X point.
    let mut effects = [0.; 2];
    for (class, weight) in [(0, 0.6), (1, 0.4)] {
        for x in [-1., 0., 1.] {
            let mean = |a: f64| (if class == 0 { a } else { 20. - 2. * a }) + 0.3 * x;
            effects[class] += (mean(1.) - mean(0.)) / 3.;
        }
        assert!((effects[class] - (if class == 0 { 1. } else { -2. })).abs() < 1e-14);
        assert!(weight > 0.);
    }
    assert!((0.6 * effects[0] + 0.4 * effects[1] + 0.2).abs() < 1e-14);
}
