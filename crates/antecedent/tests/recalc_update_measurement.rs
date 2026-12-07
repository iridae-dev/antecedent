//! Updated posteriors against independent truth.
//!
//! The hierarchical publisher's updated moments are the hand posterior of a point-mass
//! between-group scale. The reweighted publisher's updated slope mean is scored against exact
//! grid enumeration of the logistic posterior over every observation: the published mean and the
//! standard error it carries form a 0.95 interval scored for coverage over seeds.
//! Each record scores only its own publisher.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::recalc_bayesian::PosteriorSummarySpec;
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent::analysis::recalc_update::{
    UpdateGlmFamily, UpdateLaw, UpdateModel, UpdateObservations, UpdateRequest, UpdateSession,
    UpdateStep, execute_update_with_receipt,
};
use antecedent_core::ExecutionContext;

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, Z95, grid_seed, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const INTERVAL: &str = "monte_carlo_wald_normal";

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    posterior: &'static str,
    rows: u64,
    tolerance: &'static str,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "enumerated_law", interval: "none" },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product(product);
    let construction = Construction {
        query: "RecalculationPoint".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: posterior.into(),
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
    tally.assert_exact_fixture(tolerance);
}

fn hierarchical(
    step: UpdateStep,
    ids: Vec<u64>,
    groups: &[&str],
    values: Vec<f64>,
    target: Option<String>,
) -> UpdateRequest {
    UpdateRequest {
        model: UpdateModel::HierarchicalNormal {
            within_variance: 1.0,
            grand_mean_prior: None,
            tau_support: vec![1.0],
            tau_probabilities: vec![1.0],
            target,
        },
        lineage: "cohort".into(),
        step,
        observations: UpdateObservations::Grouped {
            ids,
            groups: groups.iter().map(|g| (*g).to_owned()).collect(),
            values,
        },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

#[doc = "antecedent-measurement-group 2697 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_hierarchical_update hierarchical_update.1 cov.recalculation_point.not_applicable.bayesian.none.l95.hierarchical_update_matches_the_hand_posterior.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn hierarchical_update_matches_the_hand_posterior() {
    score(
        "propagation_chain.recalculation_hierarchical_update",
        "hierarchical_update.1",
        "hierarchical_update_matches_the_hand_posterior",
        "hierarchical_normal_exact_mixture_v1",
        3,
        "within_1e-12_of_the_hand_posterior",
        || {
            let ctx = ExecutionContext::for_tests(3);
            let mut values = Vec::new();
            for (target, mean, variance) in
                [(None, 12.0 / 7.0, 6.0 / 7.0), (Some("a".to_owned()), 18.0 / 7.0, 3.0 / 7.0)]
            {
                let mut session = UpdateSession::new();
                let first = hierarchical(
                    UpdateStep::Start,
                    vec![0, 1],
                    &["a", "b"],
                    vec![2.0, 0.0],
                    target.clone(),
                );
                execute_update_with_receipt(&mut session, &first, &ctx).unwrap();
                let next = hierarchical(UpdateStep::Append, vec![2], &["a"], vec![4.0], target);
                let law = execute_update_with_receipt(&mut session, &next, &ctx).unwrap().law;
                values.push(law.mean());
                values.push(law.standard_deviation());
                if (law.mean() - mean).abs() >= 1e-12
                    || (law.standard_deviation() - f64::sqrt(variance)).abs() >= 1e-12
                {
                    return (values, false);
                }
            }
            (values, true)
        },
    );
}

const INTERCEPT: f64 = 0.4;
const SLOPE: f64 = 1.1;

fn logistic_rows(from: u64, to: u64) -> (Vec<u64>, Vec<Vec<f64>>, Vec<f64>) {
    let (mut ids, mut design, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for i in from..to {
        let x = ((i * 37) % 101) as f64 / 50.0 - 1.0;
        let u = ((i * 7919 + 13) % 1000) as f64 / 1000.0;
        let p = 1.0 / (1.0 + (-(INTERCEPT + SLOPE * x)).exp());
        ids.push(i);
        design.push(vec![1.0, x]);
        outcomes.push(f64::from(u < p));
    }
    (ids, design, outcomes)
}

fn logistic_request(step: UpdateStep, from: u64, to: u64) -> UpdateRequest {
    let (ids, design, outcomes) = logistic_rows(from, to);
    UpdateRequest {
        model: UpdateModel::ReweightedGlm {
            family: UpdateGlmFamily::Logistic,
            prior_mean: vec![0.0, 0.0],
            prior_variance: vec![4.0, 4.0],
            n_draws: 20_000,
            min_ess_fraction: 0.05,
            target: 1,
        },
        lineage: "trial".into(),
        step,
        observations: UpdateObservations::Glm { ids, design, outcomes },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

/// Exact slope posterior mean and standard deviation by enumeration on a fine grid.
fn grid_slope(n: u64) -> (f64, f64) {
    let (_, design, outcomes) = logistic_rows(0, n);
    let (mut total, mut first, mut second) = (0.0, 0.0, 0.0);
    let steps = 400;
    for a in 0..=steps {
        let b0 = -6.0 + 12.0 * f64::from(a) / f64::from(steps);
        for b in 0..=steps {
            let b1 = -6.0 + 12.0 * f64::from(b) / f64::from(steps);
            let mut log_density = -0.5 * (b0 * b0 + b1 * b1) / 4.0;
            for (row, y) in design.iter().zip(&outcomes) {
                let eta = b0 * row[0] + b1 * row[1];
                log_density += y * eta - (1.0 + eta.exp()).ln();
            }
            let w = log_density.exp();
            total += w;
            first += w * b1;
            second += w * b1 * b1;
        }
    }
    let mean = first / total;
    (mean, (second / total - mean * mean).sqrt())
}

/// One replicate: the slope after appending twenty rows to a started state of forty, as the
/// normal interval of its published weighted mean at the standard error that mean carries.
fn slope_interval(seed: u64) -> Option<(f64, f64)> {
    let ctx = ExecutionContext::for_tests(seed);
    let mut session = UpdateSession::new();
    execute_update_with_receipt(&mut session, &logistic_request(UpdateStep::Start, 0, 40), &ctx)
        .ok()?;
    let updated = execute_update_with_receipt(
        &mut session,
        &logistic_request(UpdateStep::Append, 40, 60),
        &ctx,
    )
    .ok()?;
    let UpdateLaw::WeightedDraws { mean, standard_deviation, effective_sample_size, .. } =
        updated.law
    else {
        return None;
    };
    // The standard error of a self-normalized importance mean is the weighted standard
    // deviation over the square root of the effective sample size.
    let half = Z95 * standard_deviation / effective_sample_size.sqrt();
    Some((mean - half, mean + half))
}

#[doc = "antecedent-measurement-group 2698 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_reweighted_update reweighted_update.1 cov.recalculation_point.not_applicable.bayesian.monte_carlo_wald_normal.l95.reweighted_update_interval_covers_the_enumerated_posterior_mean.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn reweighted_update_interval_covers_the_enumerated_posterior_mean() {
    let unit = "propagation_chain.recalculation_reweighted_update";
    // The truth is the slope posterior mean by enumeration of the unnormalized posterior on a
    // fine grid over both coefficients, independent of the draws the route reweights.
    let (truth, _) = grid_slope(60);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "reweighted_update_interval_covers_the_enumerated_posterior_mean",
            dgp: "enumerated_law",
            interval: INTERVAL,
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("reweighted_update.1");
    let construction = Construction {
        query: "RecalculationPoint".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: String::new(),
        interval_method: INTERVAL.into(),
        se_kind: "monte_carlo".into(),
        dependence: "iid".into(),
        posterior: "laplace_importance_reweighted_draws_v1".into(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 60,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for run in map_replicates(n_sim(), |rep| slope_interval(grid_seed(93_000 + rep))) {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record(Some(interval), truth);
    }
    tally.assert();
}
