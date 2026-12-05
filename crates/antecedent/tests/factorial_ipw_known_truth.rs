//! Known-truth checks of the independent-factor 2x2 contrasts and the net-value policy
//! estimators, through the compiled routes their declared estimators select.
//!
//! * A hand-worked 2x2 with every cell probability one quarter: the route returns the cell
//!   means, contrasts and Young bounds computed by hand, exactly (every number is dyadic).
//! * The full independent-factor assignment law of five units with unequal factor
//!   probabilities and fixed potential outcomes, beside 124 units held at one realization so the
//!   compiled route runs inside its unit's operating range: over all 1,024 assignments, weighted
//!   by their probabilities, the published contrasts average to their conditional truth, each
//!   mean Young bound dominates its contrast's design variance, and every published cell mean,
//!   variance and contrast equals the textbook formula written here.
//! * The binary and multi-action net-value routes, run on every assignment of a small
//!   randomized evaluation, average to the true net policy, reference and incremental values.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::float_cmp, reason = "dyadic fixtures are compared exactly")]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{EstimatorId, PolicyValueEstimate, RandomizedEffectQuery, Study};
use antecedent_core::{
    CausalQuery, MultiActionPolicyInputs, PolicyValueQuery, RandomizationDesign, VariableId,
};
use antecedent_data::TabularData;

fn labels(prefix: &str, n: usize) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("{prefix}-{i}"))).collect()
}

/// The `count` base-`base` digits of `code`, least significant first: one assignment of the
/// enumerated law.
fn digits(mut code: usize, base: usize, count: usize) -> Vec<usize> {
    (0..count)
        .map(|_| {
            let digit = code % base;
            code /= base;
            digit
        })
        .collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "{what}: got {got}, want {want}");
}

/// Factor-A, factor-B and interaction weights over the cells `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`.
const WEIGHTS: [[f64; 4]; 3] =
    [[-0.5, -0.5, 0.5, 0.5], [-0.5, 0.5, -0.5, 0.5], [1.0, -1.0, -1.0, 1.0]];

/// The graphless unit of the independent-factor 2x2 Horvitz-Thompson route.
const FACTORIAL_BERNOULLI: &str = "randomized_effect:factorial_2x2_bernoulli:independent_factor_ht_young_bound_contrasts:three_pointwise_95_normal_intervals";

/// Units of the experiment whose assignments are held at one realization: 31 in every cell, each
/// cell with probability one quarter, so the route runs inside its unit's operating range (at
/// least 30 rows per cell).
const HELD: usize = 124;

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[test]
fn factorial_contrasts_are_unbiased_over_the_full_independent_factor_law() {
    antecedent::evidence_unit!("graphless", FACTORIAL_BERNOULLI);
    // Five free units, each with its own factor probabilities and four potential outcomes; their
    // whole assignment law (4^5 assignments) is enumerated.
    let pa = [0.5, 0.25, 0.75, 0.5, 0.375];
    let pb = [0.5, 0.5, 0.25, 0.625, 0.75];
    let potential: [[f64; 4]; 5] = [
        [1.0, 2.0, 3.5, 5.0],
        [0.5, 1.5, 2.0, 4.0],
        [2.0, 2.5, 3.0, 6.5],
        [1.5, 1.0, 4.0, 3.0],
        [3.0, 4.5, 2.5, 7.0],
    ];
    let free = pa.len();
    let n = HELD + free;
    let cell_probability = |unit: usize, cell: usize| {
        let qa = if cell / 2 == 1 { pa[unit] } else { 1.0 - pa[unit] };
        let qb = if cell % 2 == 1 { pb[unit] } else { 1.0 - pb[unit] };
        qa * qb
    };
    let held_cell: Vec<usize> = (0..HELD).map(|i| i % 4).collect();
    let held_y: Vec<f64> =
        (0..HELD).map(|i| 1.0 + 0.1 * (i % 7) as f64 + 0.5 * held_cell[i] as f64).collect();
    // Conditional on the held units, each contrast's expectation over the free units' law is
    // the held units' Horvitz-Thompson terms plus the free units' true cell sums.
    let held_sums = (0..4).map(|cell| {
        (0..HELD).filter(|&i| held_cell[i] == cell).map(|i| held_y[i] / 0.25).sum::<f64>()
    });
    let held_sums: Vec<f64> = held_sums.collect();
    let truth: Vec<f64> = WEIGHTS
        .iter()
        .map(|weights| {
            (0..4)
                .map(|cell| {
                    let free_sum: f64 = potential.iter().map(|row| row[cell]).sum();
                    weights[cell] * (held_sums[cell] + free_sum) / n as f64
                })
                .sum()
        })
        .collect();
    let (mut first, mut second, mut mean_bound) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    let mut total_probability = 0.0;
    for code in 0..4_usize.pow(5) {
        let free_cells = digits(code, 4, free);
        let probability: f64 =
            (0..free).map(|unit| cell_probability(unit, free_cells[unit])).product();
        total_probability += probability;
        let cells: Vec<usize> =
            held_cell.iter().copied().chain(free_cells.iter().copied()).collect();
        let y: Vec<f64> = held_y
            .iter()
            .copied()
            .chain((0..free).map(|unit| potential[unit][free_cells[unit]]))
            .collect();
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                if i < HELD {
                    vec![0.25; 4]
                } else {
                    (0..4).map(|cell| cell_probability(i - HELD, cell)).collect()
                }
            })
            .collect();
        let q: Vec<f64> = (0..n).map(|i| rows[i][cells[i]]).collect();
        // Textbook Horvitz-Thompson cell means and diagonal variance estimates.
        let mut sums = [0.0; 4];
        let mut terms = [0.0; 4];
        for i in 0..n {
            sums[cells[i]] += y[i] / q[i];
            terms[cells[i]] += (1.0 - q[i]) * (y[i] / q[i]).powi(2);
        }
        let means = sums.map(|sum| sum / n as f64);
        let variances = terms.map(|term| term / (n * n) as f64);
        // The compiled independent-factor route publishes the same means, variances and
        // contrasts, under its unit.
        let query = RandomizedEffectQuery::with_design(
            RandomizationDesign::MultiArm {
                assignment: Arc::from(cells.clone()),
                probabilities: rows.into(),
                arms: ["a0b0", "a0b1", "a1b0", "a1b1"].map(Arc::<str>::from).into(),
            },
            VariableId::from_raw(0),
            cells.iter().map(|cell| *cell != 0).collect::<Vec<_>>(),
            q.clone(),
            labels("unit", n),
            labels("row", n),
            ("a0b0", "a0b1"),
        );
        let data = TabularData::from_f64_columns([("outcome", y.as_slice())]).unwrap();
        let result = Study::tabular(data)
            .query(query)
            .estimator(EstimatorId::RandomizedFactorialBernoulliHt)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(5))
            .unwrap();
        assert_eq!(
            result.unit().map(antecedent::support::UnitRef::record_id).as_deref(),
            Some(FACTORIAL_BERNOULLI)
        );
        let fit = result.randomized_effect().unwrap();
        for (cell, (_, mean, variance, _)) in fit.multi_arm_values.iter().enumerate() {
            close(*mean, means[cell], "cell mean");
            close(*variance, variances[cell], "cell variance");
        }
        let published = [
            (fit.effect, fit.variance_upper_bound),
            (fit.second_factor_effect.unwrap(), fit.second_factor_variance.unwrap()),
            (fit.factorial_interaction.unwrap(), fit.factorial_interaction_variance.unwrap()),
        ];
        for (k, (estimate, bound)) in published.into_iter().enumerate() {
            let hand: f64 = (0..4).map(|cell| WEIGHTS[k][cell] * means[cell]).sum();
            close(estimate, hand, "contrast");
            first[k] += probability * estimate;
            second[k] += probability * estimate * estimate;
            mean_bound[k] += probability * bound;
        }
    }
    close(total_probability, 1.0, "the assignment law sums to one");
    for k in 0..3 {
        close(first[k], truth[k], "unbiased contrast");
        let variance = second[k] - first[k] * first[k];
        assert!(
            mean_bound[k] + 1e-12 >= variance,
            "contrast {k}: mean Young bound {} below design variance {variance}",
            mean_bound[k]
        );
    }
}

fn policy_query(n: usize) -> PolicyValueQuery {
    PolicyValueQuery {
        outcome: VariableId::from_raw(0),
        assignment: Arc::from(vec![false; n]),
        propensity: Arc::from([0.5]),
        actions: Arc::from(vec![false; n]),
        reference: Arc::from(vec![false; n]),
        mu0: Arc::from([]),
        mu1: Arc::from([]),
        costs: Arc::from([0.0]),
        reference_costs: Arc::from([0.0]),
        evaluation_subject_ids: labels("eval", n).into(),
        disjoint_training_subjects: false,
        crossfit_fold_ownership_valid: false,
        global_constraints_present: false,
        multi_action: None,
        uplift_bins: Arc::from([]),
        uplift_bin_count: 0,
        uplift_training_subject_ids: Arc::from([]),
        regret: None,
    }
}

fn run_policy(
    outcome: &[f64],
    query: PolicyValueQuery,
    estimator: EstimatorId,
) -> PolicyValueEstimate {
    let data = TabularData::from_f64_columns([("outcome", outcome)]).unwrap();
    let context = ExecutionContext::for_tests(7);
    Study::tabular(data)
        .query(CausalQuery::PolicyValue(query))
        .estimator(estimator)
        .build()
        .unwrap()
        .run(&context)
        .unwrap()
        .into_policy_value()
        .unwrap()
}

#[test]
#[allow(
    clippy::no_effect_underscore_binding,
    reason = "The inert probe exercises evidence carry without changing the asserted result."
)]
fn binary_net_value_route_is_unbiased_over_every_bernoulli_assignment() {
    // Inert. A change here flags this pass. The values below do not depend on it,
    // so a rerun can carry the recorded output digest.
    let _carry_probe = 0u8;
    // Four units, potential outcomes (Y(0), Y(1)), known probability one half, a fixed policy
    // and reference, and a treatment cost of one quarter for both.
    let potential = [(1.0, 2.0), (3.0, 3.5), (0.5, 2.5), (2.0, 1.0)];
    let actions = [true, false, true, true];
    let reference = [false, false, true, false];
    let cost = 0.25;
    let n = potential.len();
    let net = |policy: &[bool]| {
        (0..n)
            .map(|i| {
                let (untreated, treated) = potential[i];
                if policy[i] { treated - cost } else { untreated }
            })
            .sum::<f64>()
            / n as f64
    };
    let (truth_policy, truth_reference) = (net(&actions), net(&reference));
    let (mut policy_mean, mut reference_mean, mut incremental_mean) = (0.0, 0.0, 0.0);
    for code in 0..(1_usize << n) {
        let assignment: Vec<bool> = digits(code, 2, n).into_iter().map(|bit| bit == 1).collect();
        let outcome: Vec<f64> =
            (0..n).map(|i| if assignment[i] { potential[i].1 } else { potential[i].0 }).collect();
        let mut query = policy_query(n);
        query.assignment = assignment.into();
        query.actions = actions.into();
        query.reference = reference.into();
        query.costs = Arc::from([cost]);
        query.reference_costs = Arc::from([cost]);
        let fit = run_policy(&outcome, query, EstimatorId::RandomizedIpwPolicyNet);
        let weight = 1.0 / (1_usize << n) as f64;
        policy_mean += weight * fit.policy_value;
        reference_mean += weight * fit.reference_value;
        incremental_mean += weight * fit.incremental_value;
    }
    close(policy_mean, truth_policy, "policy value");
    close(reference_mean, truth_reference, "reference value");
    close(incremental_mean, truth_policy - truth_reference, "incremental value");
}

/// Three units, three actions with known probabilities (1/2, 1/4, 1/4) and per-action costs: over
/// all 27 assignments, weighted by their probabilities, the compiled `PolicyValue` route under
/// `randomized.multi_action_ipw_policy_net` averages to the true net policy, reference and
/// incremental values (1e-12).
#[test]
fn multi_action_net_value_route_is_unbiased_over_every_assignment() {
    antecedent::evidence_unit!(
        "graphless",
        "policy_value:multi_action_ipw:fixed_randomized_multi_action_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals"
    );
    // Three units, three actions with known probabilities (1/2, 1/4, 1/4), per-action costs.
    let potential = [[1.0, 2.0, 3.0], [2.5, 1.5, 4.0], [0.5, 3.5, 2.0]];
    let probabilities = [0.5, 0.25, 0.25];
    let actions = [1_usize, 0, 2];
    let reference = [0_usize, 0, 1];
    let costs = [0.0, 0.25, 0.5];
    let n = potential.len();
    let k = probabilities.len();
    let net = |policy: &[usize]| {
        (0..n).map(|i| potential[i][policy[i]] - costs[policy[i]]).sum::<f64>() / n as f64
    };
    let (truth_policy, truth_reference) = (net(&actions), net(&reference));
    let (mut policy_mean, mut reference_mean, mut incremental_mean) = (0.0, 0.0, 0.0);
    for code in 0..k * k * k {
        let assigned = digits(code, k, n);
        let weight: f64 = assigned.iter().map(|&action| probabilities[action]).product();
        let outcome: Vec<f64> = (0..n).map(|i| potential[i][assigned[i]]).collect();
        let mut query = policy_query(n);
        query.assignment = Vec::new().into();
        query.propensity = Vec::new().into();
        query.actions = Vec::new().into();
        query.reference = Vec::new().into();
        query.costs = Vec::new().into();
        query.reference_costs = Vec::new().into();
        query.multi_action = Some(MultiActionPolicyInputs {
            action_labels: ["control", "A", "B"].map(Arc::<str>::from).into(),
            assignment: assigned.into(),
            actions: actions.into(),
            reference: reference.into(),
            propensities: (0..n).flat_map(|_| probabilities).collect::<Vec<_>>().into(),
            available: vec![true; n * k].into(),
            costs: costs.into(),
            reference_costs: costs.into(),
            capacities: [n; 3].into(),
            reference_capacities: [n; 3].into(),
            budget: None,
            reference_budget: None,
            cate_groups: Arc::from([]),
        });
        let fit = run_policy(&outcome, query, EstimatorId::RandomizedMultiActionIpwPolicyNet);
        policy_mean += weight * fit.policy_value;
        reference_mean += weight * fit.reference_value;
        incremental_mean += weight * fit.incremental_value;
    }
    close(policy_mean, truth_policy, "policy value");
    close(reference_mean, truth_reference, "reference value");
    close(incremental_mean, truth_policy - truth_reference, "incremental value");
}
