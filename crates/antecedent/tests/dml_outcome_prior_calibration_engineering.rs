//! Engineering tests of the surface `dml_outcome_prior_calibration.rs` covers. `dml_outcome_prior_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::{Dag, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::{AipwAte, DmlAte, HydrateMapping, OutcomePriorSource};
use antecedent_kernels::standard_normal;
use antecedent_prob::PosteriorQuantityKind;
use common::calibration::Z95;

const TRUTH: f64 = 2.0;

/// One replicate: simulate `n` rows, fit the prior-regularized cross-fitted AIPW and return its
/// normal interval with the row count.
fn replicate(n: usize, seed: u64, mean: [f64; 3], sd: [f64; 3]) -> Option<((f64, f64), u64)> {
    replicate_on(Route::Dml, n, seed, mean, sd)
}

/// The estimator that carries the prior.
#[allow(
    dead_code,
    reason = "a shape shared with dml_outcome_prior_calibration.rs, whose tests use the rest"
)]
#[derive(Clone, Copy)]
enum Route {
    /// The cross-fitted DML AIPW score.
    Dml,
    /// The cross-fitted AIPW estimator with no bootstrap.
    Aipw,
    /// The DML route under a composed external prior with named coordinates (the treatment
    /// coordinate has no outcome-regression column and is dropped).
    DmlComposed,
    /// The AIPW estimator route under the same composed prior.
    AipwComposed,
}

/// The composed prior of a named design: coordinates `intercept`, `coef_z0`, `coef_z1` on the
/// conjugate scale `V0 = sd^2`, plus a treatment coordinate the outcome regression lacks.
fn composed_source(mean: [f64; 3], sd: [f64; 3]) -> Option<OutcomePriorSource> {
    let mut prior = antecedent_prob::PriorSet::new();
    prior.push(antecedent_prob::PriorSpec::GaussianCoefficients(
        antecedent_prob::GaussianCoefficientPrior {
            mean: Arc::from(vec![mean[0], mean[1], mean[2], 2.0]),
            variance: Arc::from(vec![sd[0] * sd[0], sd[1] * sd[1], sd[2] * sd[2], 1.0]),
        },
    ));
    let names: Vec<Arc<str>> =
        ["intercept", "coef_z0", "coef_z1", "coef_t"].iter().map(|n| Arc::from(*n)).collect();
    OutcomePriorSource::from_composed(Some(Arc::from(names)), prior, "composed:calibration").ok()
}

fn replicate_on(
    route: Route,
    n: usize,
    seed: u64,
    mean: [f64; 3],
    sd: [f64; 3],
) -> Option<((f64, f64), u64)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x0FA1);
    let (mut t, mut y) = (vec![0.0; n], vec![0.0; n]);
    let (mut z0, mut z1) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z0[i] = standard_normal(&mut rng);
        z1[i] = standard_normal(&mut rng);
        let eta = 0.6 * z0[i] - 0.4 * z1[i];
        t[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp()));
        y[i] = TRUTH * t[i] + z0[i] + 0.5 * z1[i] + 0.5 * standard_normal(&mut rng);
    }
    let columns = [("t", t), ("y", y), ("z0", z0), ("z1", z1)];
    let borrowed: Vec<(&str, &[f64])> = columns.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).ok()?;
    let graph = Dag::from_named_edges(
        data.schema(),
        &[("z0", "t"), ("z1", "t"), ("z0", "y"), ("z1", "y"), ("t", "y")],
    )
    .ok()?;
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let names = ["intercept", "coef_z0", "coef_z1"];
    let mut quantities: Vec<PosteriorQuantityKind> = names
        .iter()
        .enumerate()
        .map(|(index, name)| PosteriorQuantityKind::Coefficient {
            index,
            name: Some(Arc::from(*name)),
        })
        .collect();
    quantities.push(PosteriorQuantityKind::ResidualVariance);
    let source = match route {
        Route::DmlComposed | Route::AipwComposed => composed_source(mean, sd)?,
        Route::Dml | Route::Aipw => OutcomePriorSource::new(
            quantities,
            vec![mean[0], mean[1], mean[2], 1.0],
            vec![sd[0], sd[1], sd[2], 0.0],
            None,
            HydrateMapping::IdenticalCoefficientSubspace,
            "blake3:calibration-source",
        )
        .ok()?,
    };
    let builder = Study::tabular(data).graph(graph).query(query).refute(RefuteSuite::None);
    // The prior-regularized estimate is the facade study's own run of the declared estimator.
    let builder = match route {
        Route::Dml | Route::DmlComposed => {
            builder.estimator(DmlAte::new().with_outcome_prior(source))
        }
        Route::Aipw | Route::AipwComposed => builder
            .estimator(AipwAte::new().with_bootstrap_replicates(0).with_outcome_prior(source)),
    };
    let result = builder.build().ok()?.run(&ExecutionContext::for_tests(seed)).ok()?;
    let fit = result.estimate().as_effect()?;
    let se = fit.se_analytic();
    (fit.ate.is_finite() && se.is_finite() && se > 0.0)
        .then_some(((fit.ate - Z95 * se, fit.ate + Z95 * se), n as u64))
}

/// Each scored interval is finite and ordered, and the fit is centred near the effect.
#[test]
fn the_scored_interval_is_ordered_and_centred_near_the_effect() {
    let ((lo, hi), rows) = replicate(1_500, 93_001, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0])
        .expect("a prior-regularized fit");
    assert_eq!(rows, 1_500);
    assert!(lo < hi);
    // One replicate: the centre lies within four standard errors of the effect (whether a
    // single interval covers is what the ignored coverage cells measure, not a smoke test).
    let se = (hi - lo) / (2.0 * 1.959_963_984_540_054);
    let centre = 0.5 * (lo + hi);
    assert!((centre - TRUTH).abs() < 4.0 * se, "[{lo}, {hi}] against the effect {TRUTH}");
}
