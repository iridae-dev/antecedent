//! Engineering tests of the surface `dml_outcome_prior_reference.rs` covers. `dml_outcome_prior_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    reason = "the references index small fixtures and solve 2 x 2 systems by name"
)]

#[path = "oracle_data/table_support.rs"]
mod table_support;

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, ExecutionContext, RoleHint, StreamDomain,
};
use antecedent_estimate::{
    DmlAte, DmlScore, HydrateMapping, OUTCOME_PRIOR_ASSUMPTION_ID, OutcomePriorSource,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::standard_normal;
use antecedent_learn::{LearnerSpec, LinearSpec};
use antecedent_prob::PosteriorQuantityKind;
use table_support::{id, table};

const FOLDS: usize = 4;

struct Draw {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

/// `z ~ N(0, 1)`, `P(T = 1 | z) = logistic(0.5 z)`, `Y = 1 + 2 T + 0.8 z + 0.5 e`.
fn draw(n: usize, seed: u64) -> Draw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x0DD);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = standard_normal(&mut rng);
        t[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-0.5 * z[i]).exp()));
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + 0.5 * standard_normal(&mut rng);
    }
    Draw { t, y, z }
}

fn setup(draw: &Draw) -> (antecedent_data::TabularData, IdentifiedEstimand, AverageEffectQuery) {
    let data = table(&[
        ("t", RoleHint::TreatmentCandidate, draw.t.clone()),
        ("y", RoleHint::OutcomeCandidate, draw.y.clone()),
        ("z", RoleHint::Context, draw.z.clone()),
    ]);
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from([id(2)]),
        ExprId::from_raw(0),
    );
    (data, estimand, AverageEffectQuery::binary_ate(id(0), id(1)))
}

/// Source summaries of a fitted outcome posterior: `intercept` and `coef_z2` (the design
/// names of a table whose covariate is the third column), on the conjugate scale of a unit
/// source residual variance so that `V0 = sd^2`.
fn source(mean: [f64; 2], sd: [f64; 2]) -> OutcomePriorSource {
    OutcomePriorSource::new(
        vec![
            PosteriorQuantityKind::Coefficient { index: 0, name: Some(Arc::from("intercept")) },
            PosteriorQuantityKind::Coefficient { index: 1, name: Some(Arc::from("coef_z2")) },
            PosteriorQuantityKind::ResidualVariance,
        ],
        vec![mean[0], mean[1], 1.0],
        vec![sd[0], sd[1], 0.0],
        None,
        HydrateMapping::IdenticalCoefficientSubspace,
        "blake3:reference-source",
    )
    .unwrap()
}

/// Posterior mode of one arm's `[1, z]` regression on `rows`, by an explicit 2 x 2 solve of
/// `(X'X + diag(1/V0)) b = X'y + diag(1/V0) m`.
fn arm_map(rows: &[usize], d: &Draw, mean: [f64; 2], v0: [f64; 2]) -> [f64; 2] {
    let (mut s1, mut sz, mut szz, mut sy, mut szy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &i in rows {
        s1 += 1.0;
        sz += d.z[i];
        szz += d.z[i] * d.z[i];
        sy += d.y[i];
        szy += d.z[i] * d.y[i];
    }
    let (a00, a01, a11) = (s1 + 1.0 / v0[0], sz, szz + 1.0 / v0[1]);
    let (b0, b1) = (sy + mean[0] / v0[0], szy + mean[1] / v0[1]);
    let det = a00 * a11 - a01 * a01;
    [(a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det]
}

#[test]
fn the_prior_is_recorded_in_the_assumptions_and_the_score_table_provenance() {
    let d = draw(60, 4_106);
    let (data, estimand, query) = setup(&d);
    let estimator =
        DmlAte::new().with_folds(FOLDS).with_outcome_prior(source([0.0, 1.0], [1.0, 1.0]));
    let problem = estimator.prepare(&data, &estimand, &query).unwrap();
    let fit = estimator
        .fit_kernel(&problem, &ExecutionContext::for_tests(4_106), AssumptionSet::new())
        .unwrap();
    assert!(fit.provenance.assumptions.entries.iter().any(|record| matches!(
        &record.assumption,
        antecedent_core::Assumption::PriorRestriction(prior)
            if prior.id.as_ref() == OUTCOME_PRIOR_ASSUMPTION_ID
    )));
    let table = fit.scores.table.as_ref().expect("a score table");
    assert!(
        table.nuisance_provenance.contains(
            "outcome=gaussian_prior_linear;prior=blake3:reference-source;mapping=identical"
        ),
        "{}",
        table.nuisance_provenance
    );
}

#[test]
fn a_very_wide_prior_returns_the_unpenalized_cross_fitted_estimate() {
    let d = draw(300, 4_103);
    let (data, estimand, query) = setup(&d);
    let ctx = ExecutionContext::for_tests(4_103);
    let plain = DmlAte::new().with_folds(FOLDS).with_outcome(LearnerSpec::Linear(LinearSpec {}));
    let reference = plain
        .fit_kernel(&plain.prepare(&data, &estimand, &query).unwrap(), &ctx, AssumptionSet::new())
        .unwrap();
    let wide = DmlAte::new().with_folds(FOLDS).with_outcome_prior(source([3.0, -7.0], [1e5, 1e5]));
    let fit = wide
        .fit_kernel(&wide.prepare(&data, &estimand, &query).unwrap(), &ctx, AssumptionSet::new())
        .unwrap();
    assert!((fit.ate - reference.ate).abs() <= 1e-6, "{} vs {}", fit.ate, reference.ate);
}

#[test]
fn a_prior_that_does_not_map_onto_the_outcome_design_is_refused_with_the_next_attempt() {
    let d = draw(80, 4_104);
    let (data, estimand, query) = setup(&d);
    let ctx = ExecutionContext::for_tests(4_104);
    // The source carries a treatment coefficient the per-arm outcome regression does not have.
    let three = OutcomePriorSource::new(
        vec![
            PosteriorQuantityKind::Coefficient { index: 0, name: Some(Arc::from("intercept")) },
            PosteriorQuantityKind::Coefficient { index: 1, name: Some(Arc::from("coef_t0")) },
            PosteriorQuantityKind::Coefficient { index: 2, name: Some(Arc::from("coef_z2")) },
        ],
        vec![0.0, 2.0, 0.8],
        vec![1.0, 1.0, 1.0],
        None,
        HydrateMapping::IdenticalCoefficientSubspace,
        "blake3:three",
    )
    .unwrap();
    let estimator = DmlAte::new().with_folds(FOLDS).with_outcome_prior(three);
    let problem = estimator.prepare(&data, &estimand, &query).unwrap();
    let refused = estimator.fit_kernel(&problem, &ctx, AssumptionSet::new()).unwrap_err();
    assert_eq!(refused.reason_code(), Some("quantity_semantics_mismatch"), "{refused}");
    assert!(refused.to_string().contains("PriorMapping.named_parameters"), "{refused}");
    // A named pairing of the two shared coordinates maps.
    let paired = OutcomePriorSource::new(
        vec![
            PosteriorQuantityKind::Coefficient { index: 0, name: Some(Arc::from("intercept")) },
            PosteriorQuantityKind::Coefficient { index: 1, name: Some(Arc::from("coef_t0")) },
            PosteriorQuantityKind::Coefficient { index: 2, name: Some(Arc::from("coef_z2")) },
        ],
        vec![0.0, 2.0, 0.8],
        vec![1.0, 1.0, 1.0],
        None,
        HydrateMapping::NamedParameters {
            pairs: vec![
                ("intercept".into(), "intercept".into()),
                ("coef_z2".into(), "coef_z2".into()),
            ],
        },
        "blake3:three",
    )
    .unwrap();
    let estimator = DmlAte::new().with_folds(FOLDS).with_outcome_prior(paired);
    let problem = estimator.prepare(&data, &estimand, &query).unwrap();
    estimator.fit_kernel(&problem, &ctx, AssumptionSet::new()).unwrap();
    // The partially linear score has no per-arm outcome regression to regularize.
    let plr = DmlAte::new()
        .with_folds(FOLDS)
        .with_score(DmlScore::PartiallyLinear)
        .with_outcome_prior(source([0.0, 0.0], [1.0, 1.0]));
    let problem = plr.prepare(&data, &estimand, &query).unwrap();
    let refused = plr.fit_kernel(&problem, &ctx, AssumptionSet::new()).unwrap_err();
    assert_eq!(refused.reason_code(), Some("route_not_supported"), "{refused}");
}

// -- Composed external priors with named coordinates ------------------------------------------

mod composed {
    use antecedent_prob::{GaussianCoefficientPrior, PriorSet, PriorSpec};

    use super::{
        Arc, AssumptionSet, DmlAte, Draw, ExecutionContext, FOLDS, OutcomePriorSource, arm_map,
        draw, setup,
    };

    fn names(items: &[&str]) -> Vec<Arc<str>> {
        items.iter().map(|name| Arc::from(*name)).collect()
    }

    /// The doubly robust estimate recomputed from the published propensities with the per-fold
    /// arm models solved by the independent 2 x 2 system of the composed prior's two mapped
    /// coordinates.
    fn hand_computed(
        fit: &antecedent_estimate::EffectEstimate,
        d: &Draw,
        mean: [f64; 2],
        v0: [f64; 2],
    ) {
        let n = d.t.len();
        let table = fit.scores.table.as_ref().expect("a score table");
        let mut phi = vec![0.0; n];
        for i in 0..n {
            let fold = table.fold_ids[i];
            let in_fold = |j: usize| table.fold_ids[j] == fold;
            let control: Vec<usize> = (0..n).filter(|&j| !in_fold(j) && d.t[j] < 0.5).collect();
            let treated: Vec<usize> = (0..n).filter(|&j| !in_fold(j) && d.t[j] > 0.5).collect();
            let (b0, b1) = (arm_map(&control, d, mean, v0), arm_map(&treated, d, mean, v0));
            let (mu0, mu1) = (b0[0] + b0[1] * d.z[i], b1[0] + b1[1] * d.z[i]);
            let mut e = table.propensities[n + i];
            if let Some(c) = table.propensity_clip {
                e = e.clamp(c, 1.0 - c);
            }
            phi[i] = (mu1 - mu0) + d.t[i] * (d.y[i] - mu1) / e
                - (1.0 - d.t[i]) * (d.y[i] - mu0) / (1.0 - e);
        }
        let expected = phi.iter().sum::<f64>() / n as f64;
        assert!((fit.ate - expected).abs() <= 1e-9, "{} vs {expected}", fit.ate);
    }

    #[test]
    fn an_unnamed_composed_prior_is_positional_and_a_prior_with_no_matching_names_is_refused() {
        let d = draw(60, 4_202);
        let (data, estimand, query) = setup(&d);
        let ctx = ExecutionContext::for_tests(4_202);
        let two = {
            let mut prior = PriorSet::new();
            prior.push(PriorSpec::GaussianCoefficients(
                GaussianCoefficientPrior::shared(2, 0.5, 0.4).unwrap(),
            ));
            prior
        };
        let positional =
            OutcomePriorSource::from_composed(None, two.clone(), "composed:two").unwrap();
        let estimator = DmlAte::new().with_folds(FOLDS).with_outcome_prior(positional);
        let problem = estimator.prepare(&data, &estimand, &query).unwrap();
        let fit = estimator.fit_kernel(&problem, &ctx, AssumptionSet::new()).unwrap();
        hand_computed(&fit, &d, [0.5, 0.5], [0.4, 0.4]);
        let stranger = OutcomePriorSource::from_composed(
            Some(Arc::from(names(&["alpha", "beta"]))),
            two,
            "composed:strangers",
        )
        .unwrap();
        let estimator = DmlAte::new().with_folds(FOLDS).with_outcome_prior(stranger);
        let problem = estimator.prepare(&data, &estimand, &query).unwrap();
        let refused = estimator.fit_kernel(&problem, &ctx, AssumptionSet::new()).unwrap_err();
        assert_eq!(refused.reason_code(), Some("quantity_semantics_mismatch"), "{refused}");
        assert!(refused.to_string().contains("coefficient_names"), "{refused}");
    }
}
