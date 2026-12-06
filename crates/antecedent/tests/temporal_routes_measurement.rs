//! Repeated-sampling coverage of the intervals published by the retained sequential-contrast,
//! sequential-regime, policy-value and within-period history routes.
//!
//! Every design draws a fresh sample of a known data generating process in each replicate, runs the
//! public study flow, and scores the interval the route publishes at 0.95 against the analytic
//! target of that process:
//!
//! * the cross-fit Wald interval and the modular posterior of the sequential contrast of the two
//!   static regimes (treat at both decisions against treat at neither), on a panel whose
//!   propensities are logistic in bounded histories and whose outcome is linear in the measured
//!   history, so the contrast is `1.32 + 1.5`;
//! * the Bayesian-bootstrap posterior of a prespecified sequential regime value under known
//!   sequential randomization, with frozen Q predictions that are functions of the subject's own
//!   history only;
//! * the Bayesian-bootstrap posterior of a fixed binary policy's incremental value under known
//!   randomized assignment (independent score draws, so the target is the population value);
//! * the frequentist row-score intervals of the fixed randomized policy-value routes (binary IPW,
//!   held-out AIPW, cross-fitted AIPW, frozen-rank uplift, and multi-action value and CATE), on
//!   laws whose policy actions (or uplift bins) are drawn independently per row and whose
//!   outcomes carry unit-variance Gaussian noise, so the rows are independent draws and the
//!   row-score standard error targets the population policy, incremental, bin and CATE values;
//! * the finite-class regret interval, a Bonferroni max-t simultaneous bound that is conservative
//!   by construction, gated at least nominal (over-coverage is its claim, not a failure);
//! * the Newey-West fixed-b period interval of the within-period history match, scored against
//!   the population mean effect on the treated (the interval's sampling units are the periods, so
//!   its target is the expected matched contrast, not the effect on the units one sample
//!   happened to match), and the posterior of the within-period history outcome model, scored
//!   against the model's own effect on the treated units.
//!
//! These are design routes: they declare no graph and run no validation suite, and the runtime
//! keys them with no query. Each record is therefore keyed on the design axes: the query is
//! named here, the structure is `design` and no validation mode applies. The routes publish no
//! runtime interval binding for the Frequentist estimates (their primary estimate is not an
//! effect), so a Frequentist record also states the interval method, the standard-error kind
//! and the dependence of the interval the route's own fit publishes. Every other field of a
//! construction is the runtime's.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::{BayesianConfig, CausalContract, EstimatorId, InferenceMode, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, FixedCandidateRegretInputs, HistoryMatchQuery,
    LongitudinalRegimeMethod, LongitudinalRegimeQuery, MultiActionPolicyInputs, PolicyValueQuery,
    SequentialContrastQuery, VariableId,
};
use antecedent_data::TabularData;
use common::measurement::{
    Construction, CoverageSide, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian,
    grid_n, grid_seed, map_replicates, n_sim, stream_seed, uniform,
};
use common::measurement_bind::{constructions, graphless_publisher};

/// Interval method of the interval a route forms from its own standard error.
const NORMAL_INTERVAL: &str = "analytic_se";

/// Interval method of the equal-tailed posterior interval.
const POSTERIOR_INTERVAL: &str = "posterior_quantile";

/// Posterior draws of every Bayesian design.
const DRAWS: usize = 2_000;

/// Standard normal density at zero, `E[x 1{x > 0}]` for a standard normal `x`.
const NORMAL_DENSITY_AT_ZERO: f64 = 0.398_942_280_401_432_7;

type Reported = Vec<(Construction, ScopeFacts, &'static str)>;

/// One replicate that published an interval: the interval, the runtime's constructions of the
/// execution and the target the interval is scored against.
struct Scored {
    interval: (f64, f64),
    reported: Reported,
    truth: f64,
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn bayesian() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS))
}

fn graphless_constructions(contract: &CausalContract, result: &StudyResult) -> Option<Reported> {
    let publisher = graphless_publisher(result)?;
    let mut reported = constructions(contract, result);
    for (construction, _, _) in &mut reported {
        construction.unit = Some(publisher.clone());
    }
    Some(reported)
}

/// The equal-tailed posterior interval of the effect column, as the posterior summarizes it.
fn posterior_interval(result: &StudyResult) -> Option<(f64, f64)> {
    let posterior = result.posterior.as_ref()?;
    let column = posterior.effect_column()?;
    Some((posterior.summaries.q025[column], posterior.summaries.q975[column]))
}

/// The regret interval is a Bonferroni simultaneous bound. The effect estimate
/// carries no standard error, so the primary binding is `none`; the record names
/// the interval the route published.
fn simultaneous_construction(reported: Reported) -> Reported {
    reported
        .into_iter()
        .take(1)
        .map(|(mut construction, scope, validation)| {
            construction.interval_method = "simultaneous_band".into();
            construction.dependence = "iid".into();
            construction.se_kind = String::new();
            construction.reported_level = REPORTED_LEVEL;
            (construction, scope, validation)
        })
        .collect()
}

/// The runtime's construction of a Frequentist execution with the interval method, the
/// standard-error kind and the dependence of the interval the route's fit publishes.
fn normal_interval_construction(
    reported: Reported,
    se_kind: &'static str,
    dependence: &'static str,
) -> Reported {
    reported
        .into_iter()
        .take(1)
        .map(|(mut construction, scope, validation)| {
            construction.interval_method = NORMAL_INTERVAL.into();
            construction.se_kind = se_kind.into();
            construction.dependence = dependence.into();
            construction.reported_level = REPORTED_LEVEL;
            (construction, scope, validation)
        })
        .collect()
}

/// What one record is: the test, its data generating process, the query the design route
/// answers, and the interval method scored.
#[derive(Clone, Copy)]
struct Record {
    test: &'static str,
    dgp: &'static str,
    query: &'static str,
    interval: &'static str,
}

/// One labelled interval inside a replicate that publishes several.
struct Slot {
    label: Option<&'static str>,
    product: Option<&'static str>,
    /// A conservative interval's acceptance: at least nominal, with the binding side and the
    /// target the record states. `None` gates two-sided at the nominal level.
    one_sided: Option<(CoverageSide, &'static str)>,
}

/// The runtime constructions of one replicate and one `(interval, truth)` per [`Slot`].
struct Batch {
    reported: Reported,
    pieces: Vec<((f64, f64), f64)>,
}

/// Score `run` over the replicates against the record's interval method; a replicate that
/// publishes no interval is a skip, never a free pass.
fn measure(record: Record, seed: u64, run: impl Fn(u64) -> Option<Scored> + Sync) {
    measure_slots(
        record,
        seed,
        &[Slot { label: None, product: None, one_sided: None }],
        move |rep| {
            run(rep).map(|scored| Batch {
                reported: scored.reported,
                pieces: vec![(scored.interval, scored.truth)],
            })
        },
    );
}

/// [`measure`] for one execution that publishes several intervals. Each slot is its own record.
fn measure_slots(
    record: Record,
    seed: u64,
    slots: &[Slot],
    run: impl Fn(u64) -> Option<Batch> + Sync,
) {
    let Record { test, dgp, query, interval } = record;
    let runs = map_replicates(n_sim(), |rep| run(grid_seed(stream_seed(seed, rep))));
    for (index, slot) in slots.iter().enumerate() {
        let mut tally =
            CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL);
        if let Some(label) = slot.label {
            tally = tally.labelled(label);
        }
        if let Some(product) = slot.product {
            tally = tally.for_product(product);
        }
        for batch in &runs {
            let Some(batch) = batch else {
                tally.skip();
                continue;
            };
            let (interval_bounds, truth) = batch.pieces[index];
            let (construction, scope, _) = batch
                .reported
                .iter()
                .find(|(construction, _, _)| construction.interval_method == interval)
                .unwrap_or_else(|| panic!("the execution reported no {interval} interval"));
            // A design route has no graph and runs no validation suite.
            let mut construction = construction.clone();
            construction.query = query.into();
            construction.structure = "design".into();
            tally.bind_validation(&construction, *scope, "not_applicable");
            tally.record(Some(interval_bounds), truth);
        }
        match slot.one_sided {
            Some((side, target)) => tally.assert_one_sided(side, target),
            None => tally.assert(),
        }
    }
}

// ------------------------------------------------------------ sequential contrast

const SEQUENTIAL_BASE_N: usize = 400;

/// Contrast of the regime that treats at both decisions against the regime that treats at neither:
/// `E[Y(1, 1)] - E[Y(0, 0)] = (1 + 1.32 + 1.5) - 1`.
const SEQUENTIAL_CONTRAST_TRUTH: f64 = 1.32 + 1.5;

/// Evaluation folds of the cross-fit: each nuisance model is fitted on four fifths of the rows,
/// so the product of the propensity and conditional-mean errors the route's
/// `nuisance_product_rate` premise needs small stays small at the smallest sample measured.
const SEQUENTIAL_FOLDS: usize = 5;

/// A draw on `[-sqrt 3, sqrt 3]` (mean zero, unit variance) from a uniform draw on `[0, 1)`.
fn bounded(unit: f64) -> f64 {
    3.0_f64.sqrt() * (2.0 * unit - 1.0)
}

/// Columns `l0, a0, l1, a1, y`: `l0` uniform with unit variance,
/// `a0 ~ Bernoulli(expit(.5 l0))`, `l1 = .5 l0 + .8 a0 + .5 u` with `u` uniform with unit
/// variance, `a1 ~ Bernoulli(expit(.5 (l1 - .4)))` and `y = 1 + .5 l0 + a0 + 1.5 a1 + .4 l1 + e`.
/// Under sequential exchangeability given the measured history,
/// `E[Y(a0, a1)] = 1 + .5 E[l0] + a0 + 1.5 a1 + .4 (.5 E[l0] + .8 a0) = 1 + 1.32 a0 + 1.5 a1`.
///
/// The histories are bounded so that every action probability lies in `[.25, .75]`: the route
/// refuses a sample in which a fitted action probability leaves its declared floor, and an
/// unbounded history puts an extreme row's fitted probability outside `[.05, .95]` in a few
/// samples in a hundred.
fn sequential_panel(n: usize, seed: u64) -> TabularData {
    let mut normal = gaussian(stream_seed(seed, 0x5E01));
    let mut unit = uniform(seed, 0x5E02);
    let mut history = uniform(seed, 0x5E03);
    let (mut l0s, mut a0s, mut l1s, mut a1s, mut ys) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let l0 = bounded(history());
        let a0 = f64::from(unit() < expit(0.5 * l0));
        let l1 = 0.5 * l0 + 0.8 * a0 + 0.5 * bounded(history());
        let a1 = f64::from(unit() < expit(0.5 * (l1 - 0.4)));
        let y = 1.0 + 0.5 * l0 + a0 + 1.5 * a1 + 0.4 * l1 + normal();
        l0s.push(l0);
        a0s.push(a0);
        l1s.push(l1);
        a1s.push(a1);
        ys.push(y);
    }
    TabularData::from_f64_columns([
        ("l0", l0s.as_slice()),
        ("a0", a0s.as_slice()),
        ("l1", l1s.as_slice()),
        ("a1", a1s.as_slice()),
        ("y", ys.as_slice()),
    ])
    .expect("the simulated columns are finite and aligned")
}

fn sequential_query(n: usize) -> SequentialContrastQuery {
    SequentialContrastQuery {
        outcome: VariableId::from_raw(4),
        first_treatment: VariableId::from_raw(1),
        second_treatment: VariableId::from_raw(3),
        baseline: Arc::from([VariableId::from_raw(0)]),
        intermediate: Arc::from([VariableId::from_raw(2)]),
        active: [1, 1],
        control: [0, 0],
        fold_of_row: (0..n)
            .map(|row| u32::try_from(row % SEQUENTIAL_FOLDS).expect("a fold index fits"))
            .collect(),
        fold_count: u32::try_from(SEQUENTIAL_FOLDS).expect("the fold count fits"),
        min_probability: 0.05,
    }
}

/// One sequential-contrast replicate; the Frequentist interval is the published Wald interval.
fn run_sequential_contrast(seed: u64, bayesian_inference: bool) -> Option<Scored> {
    let n = grid_n(SEQUENTIAL_BASE_N);
    let data = sequential_panel(n, seed);
    let builder =
        Study::tabular(data.clone()).query(CausalQuery::SequentialContrast(sequential_query(n)));
    let builder = if bayesian_inference { builder.inference(bayesian()) } else { builder };
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = builder.build().ok()?.prepare(&ctx).ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    let reported = graphless_constructions(&contract, &result)?;
    let (interval, reported) = if bayesian_inference {
        (posterior_interval(&result)?, reported)
    } else {
        let [lower, upper] = result.sequential_contrast()?.interval?;
        ((lower, upper), normal_interval_construction(reported, "crossfit_score", "iid"))
    };
    Some(Scored { interval, reported, truth: SEQUENTIAL_CONTRAST_TRUTH })
}

/// The cross-fit Wald interval of the sequential contrast.
#[doc = "antecedent-measurement-group 1404 grid"]
#[doc = "antecedent-measurement-assay graphless:sequential_contrast:two_decision_always_versus_never:crossfit_augmented_scores_wald:pointwise_95_normal_interval ~ cov.sequential_contrast.randomized_trial.frequentist.analytic_se.l95.sequential_crossfit_contrast_wald_interval_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sequential_crossfit_contrast_wald_interval_coverage() {
    measure(
        Record {
            test: "sequential_crossfit_contrast_wald_interval_coverage",
            dgp: "sequential_panel",
            query: "SequentialContrast",
            interval: NORMAL_INTERVAL,
        },
        0x5E0_0001,
        |seed| run_sequential_contrast(seed, false),
    );
}

/// The modular Bayesian-bootstrap posterior of the sequential contrast.
#[doc = "antecedent-measurement-group 1405 grid"]
#[doc = "antecedent-measurement-assay graphless:sequential_contrast:two_decision_always_versus_never:crossfit_augmented_scores_bayesian_bootstrap:pointwise_95_posterior_quantiles ~ cov.sequential_contrast.randomized_trial.bayesian.posterior_quantile.l95.bayesian_sequential_crossfit_contrast_posterior_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bayesian_sequential_crossfit_contrast_posterior_coverage() {
    measure(
        Record {
            test: "bayesian_sequential_crossfit_contrast_posterior_coverage",
            dgp: "sequential_panel",
            query: "SequentialContrast",
            interval: POSTERIOR_INTERVAL,
        },
        0x5E0_0002,
        |seed| run_sequential_contrast(seed, true),
    );
}

// ---------------------------------------------------------------- sequential regime

const REGIME_BASE_N: usize = 400;

/// `E[Y(1, 1)]` of the regime that treats at both decisions: `1 + 1 + 1.5 + .4 (.8)`.
const REGIME_TRUTH: f64 = 3.5 + 0.32;

/// Fixed shrinkage of the true Q functions. The frozen predictions are wrong by a constant factor
/// and depend only on the subject's own history, never on any fitted model, so they are
/// subject-excluded and the augmented score stays unbiased under the known randomization.
const Q_SHRINK: f64 = 0.75;

/// A two-decision trial with known sequential randomization (each action is a fair coin): the
/// outcome column and the retained regime query. `l1 = .5 l0 + .8 a0 + .5 e` and
/// `y = 1 + .5 l0 + a0 + 1.5 a1 + .4 l1 + e`.
fn regime_trial(n: usize, seed: u64) -> (TabularData, LongitudinalRegimeQuery) {
    let mut normal = gaussian(stream_seed(seed, 0x4E01));
    let mut unit = uniform(seed, 0x4E02);
    let mut outcome = Vec::with_capacity(n);
    let mut treatment = Vec::with_capacity(2 * n);
    let mut q = Vec::with_capacity(2 * n);
    for _ in 0..n {
        let l0 = normal();
        let a0 = unit() < 0.5;
        let l1 = 0.5 * l0 + 0.8 * f64::from(a0) + 0.5 * normal();
        let a1 = unit() < 0.5;
        outcome.push(1.0 + 0.5 * l0 + f64::from(a0) + 1.5 * f64::from(a1) + 0.4 * l1 + normal());
        treatment.extend([a0, a1]);
        // Q at each decision under the regime's action: E[Y | history, a1 = 1] and
        // E[Q1 | l0, a0 = 1], shrunk.
        q.push(Q_SHRINK * (3.82 + 0.7 * l0));
        q.push(Q_SHRINK * (2.5 + 0.5 * l0 + f64::from(a0) + 0.4 * l1));
    }
    let folds: Vec<u32> = (0..n).map(|i| u32::from(i % 2 == 1)).collect();
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())])
        .expect("the simulated column is finite");
    let query = LongitudinalRegimeQuery {
        calibration_design: None,
        outcome: VariableId::from_raw(0),
        method: LongitudinalRegimeMethod::SequentialDoublyRobust,
        period_outcome_predictions: None,
        known_fixed_outcome_predictions: false,
        stabilizing_numerator_probabilities: None,
        q_predictions: Some(Arc::from(q)),
        observation_history: Some(Arc::from(vec![true; 2 * n])),
        prediction_fold_ids: Some(Arc::from(folds.clone())),
        periods: 2,
        treatment_history: Arc::from(treatment),
        regime_actions: Arc::from(vec![true; 2 * n]),
        treatment_probabilities: Arc::from(vec![0.5; 2 * n]),
        censoring_probabilities: Arc::from(vec![1.0; 2 * n]),
        outcome_observed: Arc::from(vec![true; n]),
        subject_ids: (0..n).map(|i| Arc::<str>::from(format!("subject-{i}"))).collect(),
        fold_ids: Arc::from(folds),
        excluded_fold_predictions: true,
        probabilities_known_by_design: true,
        minimum_probability: 0.1,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    };
    (data, query)
}

fn run_regime(seed: u64) -> Option<Scored> {
    let (data, query) = regime_trial(grid_n(REGIME_BASE_N), seed);
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(query))
        .inference(bayesian())
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    Some(Scored {
        interval: posterior_interval(&result)?,
        reported: graphless_constructions(&contract, &result)?,
        truth: REGIME_TRUTH,
    })
}

/// The Bayesian-bootstrap posterior of the sequential doubly robust regime value.
#[doc = "antecedent-measurement-group 1406 grid"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_bayesian_bootstrap:conditional_q_pointwise_95_posterior_quantiles ~ cov.longitudinal_regime.randomized_trial.bayesian.posterior_quantile.l95.bayesian_sequential_regime_value_posterior_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bayesian_sequential_regime_value_posterior_coverage() {
    measure(
        Record {
            test: "bayesian_sequential_regime_value_posterior_coverage",
            dgp: "regime_trial",
            query: "LongitudinalRegime",
            interval: POSTERIOR_INTERVAL,
        },
        0x4E0_0001,
        run_regime,
    );
}

fn run_frequentist_regime(seed: u64) -> Option<Scored> {
    // The two-period interval is published from 500 subjects, so the base puts the smallest grid
    // point at that floor.
    let (data, query) = regime_trial(grid_n(1_000), seed);
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::LongitudinalRegime(query))
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("longitudinal.sequential_dr_regime"));
    let bounds = result.longitudinal_regime()?.value_interval_95?;
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    Some(Scored {
        interval: (bounds[0], bounds[1]),
        reported: normal_interval_construction(
            graphless_constructions(&contract, &result)?,
            "pointwise_subject_score_conditional_excluded_fold_q_95",
            "iid",
        ),
        truth: REGIME_TRUTH,
    })
}

#[doc = "antecedent-measurement-group 1964 grid"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval ~ cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.sequential_dr_regime_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sequential_dr_regime_interval() {
    measure(
        Record {
            test: "sequential_dr_regime_interval",
            dgp: "always_treat_regime_value_3_82",
            query: "LongitudinalRegime",
            interval: NORMAL_INTERVAL,
        },
        0x4E0_0002,
        run_frequentist_regime,
    );
}

// ---------------------------------------------------------------------- policy value

const POLICY_BASE_N: usize = 400;

/// Incremental value of treating when `x > 0` against treating no one:
/// `E[1{x > 0} (1 + .5 x)] = .5 + .5 E[x 1{x > 0}]`.
const POLICY_INCREMENTAL_TRUTH: f64 = 0.5 + 0.5 * NORMAL_DENSITY_AT_ZERO;

/// A randomized trial with a fair-coin assignment: `x ~ N(0, 1)` and
/// `y = 1 + x + a (1 + .5 x) + e`. The fixed policy treats when `x > 0`; the reference treats no
/// one. The units are drawn independently, so the scores are independent and the population value
/// is the target.
fn policy_trial(n: usize, seed: u64) -> (TabularData, PolicyValueQuery) {
    let mut normal = gaussian(stream_seed(seed, 0x7A01));
    let mut unit = uniform(seed, 0x7A02);
    let (mut outcome, mut assignment, mut actions) = (vec![], vec![], vec![]);
    for _ in 0..n {
        let x = normal();
        let assigned = unit() < 0.5;
        outcome.push(1.0 + x + f64::from(assigned) * (1.0 + 0.5 * x) + normal());
        assignment.push(assigned);
        actions.push(x > 0.0);
    }
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())])
        .expect("the simulated column is finite");
    let query = PolicyValueQuery {
        outcome: VariableId::from_raw(0),
        assignment: Arc::from(assignment),
        propensity: Arc::from([0.5]),
        actions: Arc::from(actions),
        reference: Arc::from(vec![false; n]),
        mu0: Arc::from([]),
        mu1: Arc::from([]),
        costs: Arc::from([0.0]),
        reference_costs: Arc::from([0.0]),
        evaluation_subject_ids: (0..n).map(|i| Arc::<str>::from(format!("subject-{i}"))).collect(),
        disjoint_training_subjects: false,
        crossfit_fold_ownership_valid: false,
        global_constraints_present: false,
        multi_action: None,
        uplift_bins: Arc::from([]),
        uplift_bin_count: 0,
        uplift_training_subject_ids: Arc::from([]),
        regret: None,
    };
    (data, query)
}

fn run_policy(seed: u64) -> Option<Scored> {
    let (data, query) = policy_trial(grid_n(POLICY_BASE_N), seed);
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::PolicyValue(query))
        .inference(bayesian())
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    Some(Scored {
        interval: posterior_interval(&result)?,
        reported: graphless_constructions(&contract, &result)?,
        truth: POLICY_INCREMENTAL_TRUTH,
    })
}

/// The Bayesian-bootstrap posterior of the incremental value of a fixed binary policy.
#[doc = "antecedent-measurement-group 1407 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw:fixed_randomized_ipw_scores_bayesian_bootstrap:incremental_pointwise_95_posterior_quantiles ~ cov.policy_value.randomized_trial.bayesian.posterior_quantile.l95.bayesian_binary_policy_value_posterior_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bayesian_binary_policy_value_posterior_coverage() {
    measure(
        Record {
            test: "bayesian_binary_policy_value_posterior_coverage",
            dgp: "policy_trial",
            query: "PolicyValue",
            interval: POSTERIOR_INTERVAL,
        },
        0x7A0_0001,
        run_policy,
    );
}

// ------------------------------------------------------------------ history routes

/// `E[s | treated]` for a score `s ~ N(0, 1)` treated with probability `expit(.8 s)`:
/// `2 E[s expit(.8 s)]` (the treated share is one half by symmetry), by the trapezoid rule on
/// `[-10, 10]`.
fn treated_mean_score() -> f64 {
    const STEPS: u32 = 200_000;
    let width = 20.0 / f64::from(STEPS);
    let integrand = |s: f64| s * expit(0.8 * s) * (-0.5 * s * s).exp();
    let inner: f64 = (1..STEPS).map(|k| integrand(-10.0 + width * f64::from(k))).sum();
    let ends = 0.5 * (integrand(-10.0) + integrand(10.0));
    2.0 * width * (inner + ends) / (2.0 * std::f64::consts::PI).sqrt()
}

/// A panel of calendar periods of independent units.
struct HistoryPanel {
    data: TabularData,
    score: Vec<f64>,
    treated: Vec<bool>,
    period: Vec<usize>,
}

/// Columns `h0, h1, y, treated, period`: a unit's score `s ~ N(0, 1)` is the mean of its two
/// history values `s +- .3 e`, treatment is `Bernoulli(expit(.8 s))`, and
/// `y = .5 period + .5 s + treated (1 + 2 s) + e`. The effect of a treated unit is `1 + 2 s`.
fn history_panel(periods: usize, per_period: usize, seed: u64) -> HistoryPanel {
    let mut normal = gaussian(stream_seed(seed, 0x4801));
    let mut unit = uniform(seed, 0x4802);
    let (mut h0, mut h1, mut y, mut t, mut p) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut score, mut treated, mut period) = (vec![], vec![], vec![]);
    for index in 0..periods {
        for _ in 0..per_period {
            let s = normal();
            let spread = 0.3 * normal();
            let arm = unit() < expit(0.8 * s);
            let outcome =
                0.5 * index as f64 + 0.5 * s + if arm { 1.0 + 2.0 * s } else { 0.0 } + normal();
            h0.push(s + spread);
            h1.push(s - spread);
            y.push(outcome);
            t.push(f64::from(arm));
            p.push(index as f64);
            score.push(f64::midpoint(s + spread, s - spread));
            treated.push(arm);
            period.push(index);
        }
    }
    let data = TabularData::from_f64_columns([
        ("h0", h0.as_slice()),
        ("h1", h1.as_slice()),
        ("y", y.as_slice()),
        ("treated", t.as_slice()),
        ("period", p.as_slice()),
    ])
    .expect("the simulated columns are finite and aligned");
    HistoryPanel { data, score, treated, period }
}

fn history_query() -> HistoryMatchQuery {
    HistoryMatchQuery {
        outcome: VariableId::from_raw(2),
        treated: VariableId::from_raw(3),
        history: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
        period: Some(VariableId::from_raw(4)),
        weight: None,
        caliper: None,
    }
}

const MATCH_PERIODS: usize = 8;
const MATCH_PERIOD_BASE_UNITS: usize = 100;

/// One matched-contrast replicate: the period interval against `truth`, the population mean
/// effect `1 + 2 E[s | treated]` on the treated. Every period holds controls, so every treated
/// unit is matched and the matched contrast estimates that mean; the interval treats the periods
/// as the sampling units, so the variation of the treated units' own effects between periods is
/// part of what it covers.
fn run_history_match(seed: u64, truth: f64) -> Option<Scored> {
    let panel = history_panel(MATCH_PERIODS, grid_n(MATCH_PERIOD_BASE_UNITS), seed);
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(panel.data.clone())
        .query(CausalQuery::HistoryMatch(history_query()))
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&panel.data, &ctx).ok()?;
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    let fit = result.history_match()?;
    let interval = (fit.interval_lower?, fit.interval_upper?);
    Some(Scored {
        interval,
        reported: normal_interval_construction(
            graphless_constructions(&contract, &result)?,
            "newey_west_fixed_b",
            "period",
        ),
        truth,
    })
}

/// The Newey-West fixed-b period interval of the within-period history match.
#[doc = "antecedent-measurement-group 1408 grid"]
#[doc = "antecedent-measurement-assay graphless:history_match:within_period_nearest_history:period_newey_west_fixed_b:pointwise_95_fixed_b_interval ~ cov.history_match.randomized_trial.frequentist.analytic_se.l95.period_history_contrast_period_interval_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn period_history_contrast_period_interval_coverage() {
    let truth = 1.0 + 2.0 * treated_mean_score();
    measure(
        Record {
            test: "period_history_contrast_period_interval_coverage",
            dgp: "history_panel",
            query: "HistoryMatch",
            interval: NORMAL_INTERVAL,
        },
        0x480_0001,
        |seed| run_history_match(seed, truth),
    );
}

const MODEL_PERIODS: usize = 3;
const MODEL_PERIOD_BASE_UNITS: usize = 60;

/// The model's effect on the treated units of the periods that hold both arms: the unit effect
/// `1 + 2 s` averaged over those treated units, which is the treatment coefficient of the model
/// whose interaction is centred at their mean score.
fn effect_on_treated(panel: &HistoryPanel) -> f64 {
    let holds_both = |period: usize| {
        let arms = panel.period.iter().zip(&panel.treated).filter(|(p, _)| **p == period);
        let (mut treated, mut control) = (false, false);
        for (_, &arm) in arms {
            treated |= arm;
            control |= !arm;
        }
        treated && control
    };
    let used: Vec<f64> = (0..panel.score.len())
        .filter(|&row| panel.treated[row] && holds_both(panel.period[row]))
        .map(|row| 1.0 + 2.0 * panel.score[row])
        .collect();
    used.iter().sum::<f64>() / used.len() as f64
}

fn run_history_outcome_model(seed: u64) -> Option<Scored> {
    let panel = history_panel(MODEL_PERIODS, grid_n(MODEL_PERIOD_BASE_UNITS), seed);
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(panel.data.clone())
        .query(CausalQuery::HistoryMatch(history_query()))
        .inference(bayesian())
        .estimator(EstimatorId::BayesianPeriodHistoryOutcomeModel)
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&panel.data, &ctx).ok()?;
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    Some(Scored {
        interval: posterior_interval(&result)?,
        reported: graphless_constructions(&contract, &result)?,
        truth: effect_on_treated(&panel),
    })
}

/// The posterior of the within-period history outcome model's effect on the treated.
#[doc = "antecedent-measurement-group 1409 grid"]
#[doc = "antecedent-measurement-assay graphless:history_match:within_period_history_outcome_model:conjugate_gaussian_period_outcome_model_prior_scale_10:pointwise_95_posterior_quantiles ~ cov.history_match.randomized_trial.bayesian.posterior_quantile.l95.bayesian_period_history_outcome_model_posterior_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bayesian_period_history_outcome_model_posterior_coverage() {
    measure(
        Record {
            test: "bayesian_period_history_outcome_model_posterior_coverage",
            dgp: "history_panel",
            query: "HistoryMatch",
            interval: POSTERIOR_INTERVAL,
        },
        0x480_0002,
        run_history_outcome_model,
    );
}

// ------------------------------------------------------- frequentist policy value

/// Control and treated arm means of the constant-effect binary laws: `Y(a) = 1 + 2 a`.
const ARM_MEAN: [f64; 2] = [1.0, 3.0];

/// Action means of the multi-action law, control then A then B.
const ACTION_MEAN: [f64; 3] = [1.0, 2.0, 4.0];

const VALUE_SLOTS: [Slot; 2] = [
    Slot { label: Some("policy"), product: Some("policy_value"), one_sided: None },
    Slot { label: Some("incremental"), product: Some("incremental_value"), one_sided: None },
];

/// Probability that the fixed binary policy treats a row. The policy is a function of a
/// covariate the route never sees, drawn independently per row, so its actions are iid
/// `Bernoulli(1/3)` and independent of the randomized assignment.
const POLICY_TREAT_PROBABILITY: f64 = 1.0 / 3.0;

/// Population policy value of the binary law: `E[Y(pi)] = 1 + 2 P(pi = 1) = 1 + 2/3 = 5/3`.
const BINARY_POLICY_TRUTH: f64 =
    ARM_MEAN[0] + (ARM_MEAN[1] - ARM_MEAN[0]) * POLICY_TREAT_PROBABILITY;

/// Population incremental value against treating no one: `E[Y(pi)] - E[Y(0)] = 2/3`.
const BINARY_INCREMENTAL_TRUTH: f64 = BINARY_POLICY_TRUTH - ARM_MEAN[0];

fn bernoulli(n: usize, seed: u64) -> Vec<bool> {
    let mut draw = uniform(seed, 0xB401);
    (0..n).map(|_| draw() < 0.5).collect()
}

/// `Y = mu(A) + e` with `e ~ N(0, 1)` independent of everything else, so the AIPW residuals are
/// not identically zero and the row scores vary within an arm.
fn arm_outcomes(assignment: &[bool], seed: u64) -> Vec<f64> {
    let mut noise = gaussian(stream_seed(seed, 0xB404));
    assignment.iter().map(|&treated| ARM_MEAN[usize::from(treated)] + noise()).collect()
}

/// The policy's iid `Bernoulli(1/3)` actions.
fn policy_actions(n: usize, seed: u64) -> Vec<bool> {
    let mut draw = uniform(seed, 0xB403);
    (0..n).map(|_| draw() < POLICY_TREAT_PROBABILITY).collect()
}

fn subject_ids(n: usize) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("subject-{i}"))).collect()
}

fn binary_query(
    assignment: Vec<bool>,
    actions: Vec<bool>,
    mu0: Vec<f64>,
    mu1: Vec<f64>,
    disjoint: bool,
    crossfit: bool,
) -> PolicyValueQuery {
    let n = assignment.len();
    PolicyValueQuery {
        outcome: VariableId::from_raw(0),
        assignment: assignment.into(),
        propensity: Arc::from([0.5]),
        actions: actions.into(),
        reference: Arc::from(vec![false; n]),
        mu0: mu0.into(),
        mu1: mu1.into(),
        costs: Arc::from([0.0]),
        reference_costs: Arc::from([0.0]),
        evaluation_subject_ids: subject_ids(n).into(),
        disjoint_training_subjects: disjoint,
        crossfit_fold_ownership_valid: crossfit,
        global_constraints_present: false,
        multi_action: None,
        uplift_bins: Arc::from([]),
        uplift_bin_count: 0,
        uplift_training_subject_ids: Arc::from([]),
        regret: None,
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn execute_policy(
    data: TabularData,
    query: PolicyValueQuery,
    seed: u64,
    estimator: &str,
    unit: &str,
) -> Option<(antecedent::PolicyValueEstimate, Reported)> {
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::PolicyValue(query))
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    assert_eq!(result.logical_plan.estimator.as_deref(), Some(estimator));
    assert_eq!(
        result.unit().map(|found| format!("{}:{}", found.kind(), found.record_id())).as_deref(),
        Some(unit)
    );
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    let value = result.policy_value()?.clone();
    Some((value, graphless_constructions(&contract, &result)?))
}

fn value_batch(
    value: &antecedent::PolicyValueEstimate,
    reported: Reported,
    policy: f64,
    incremental: f64,
    extra: Vec<((f64, f64), f64)>,
) -> Option<Batch> {
    let policy_interval = value.policy_interval_95?;
    let incremental_interval = value.incremental_interval_95?;
    let se_kind = match value.uncertainty.as_ref() {
        "ipw_row_score_standard_error_independent_subjects" => {
            "ipw_row_score_standard_error_independent_subjects"
        }
        "row_score_standard_error_independent_subjects" => {
            "row_score_standard_error_independent_subjects"
        }
        "multi_action_ipw_row_score_standard_error_independent_subjects" => {
            "multi_action_ipw_row_score_standard_error_independent_subjects"
        }
        other => panic!("the policy route published an unexpected uncertainty {other}"),
    };
    let mut pieces = vec![
        ((policy_interval[0], policy_interval[1]), policy),
        ((incremental_interval[0], incremental_interval[1]), incremental),
    ];
    pieces.extend(extra);
    Some(Batch { reported: normal_interval_construction(reported, se_kind, "iid"), pieces })
}

fn crossfit_means(assignment: &[bool], outcomes: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    const FOLDS: usize = 5;
    let n = outcomes.len();
    let mut mu0 = vec![0.0; n];
    let mut mu1 = vec![0.0; n];
    for held in 0..FOLDS {
        let (mut treated_sum, mut treated_n, mut control_sum, mut control_n) =
            (0.0, 0_usize, 0.0, 0_usize);
        for i in 0..n {
            if i % FOLDS == held {
                continue;
            }
            if assignment[i] {
                treated_sum += outcomes[i];
                treated_n += 1;
            } else {
                control_sum += outcomes[i];
                control_n += 1;
            }
        }
        if treated_n == 0 || control_n == 0 {
            return None;
        }
        let (treated_mean, control_mean) =
            (treated_sum / treated_n as f64, control_sum / control_n as f64);
        for i in 0..n {
            if i % FOLDS == held {
                mu1[i] = treated_mean;
                mu0[i] = control_mean;
            }
        }
    }
    Some((mu0, mu1))
}

fn binary_value_batch(
    n: usize,
    seed: u64,
    estimator: &str,
    unit: &str,
    nuisance: Nuisance,
) -> Option<Batch> {
    let assignment = bernoulli(n, seed);
    let actions = policy_actions(n, seed);
    let outcomes = arm_outcomes(&assignment, seed);
    let (mu0, mu1, disjoint, crossfit) = match nuisance {
        Nuisance::Ipw => (Vec::new(), Vec::new(), false, false),
        Nuisance::HeldOut => (vec![ARM_MEAN[0]; n], vec![ARM_MEAN[1]; n], true, false),
        Nuisance::Crossfit => {
            let (mu0, mu1) = crossfit_means(&assignment, &outcomes)?;
            (mu0, mu1, false, true)
        }
    };
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).ok()?;
    let query = binary_query(assignment, actions, mu0, mu1, disjoint, crossfit);
    let (value, reported) = execute_policy(data, query, seed, estimator, unit)?;
    value_batch(&value, reported, BINARY_POLICY_TRUTH, BINARY_INCREMENTAL_TRUTH, Vec::new())
}

#[derive(Clone, Copy)]
enum Nuisance {
    Ipw,
    HeldOut,
    Crossfit,
}

fn record(test: &'static str, dgp: &'static str) -> Record {
    Record { test, dgp, query: "PolicyValue", interval: NORMAL_INTERVAL }
}

#[doc = "antecedent-measurement-group 1947 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw:fixed_randomized_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals policy_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.binary_ipw_policy_intervals.v2_validation_not_applicable.policy"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw:fixed_randomized_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals incremental_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.binary_ipw_policy_intervals.v2_validation_not_applicable.incremental"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn binary_ipw_policy_intervals() {
    let n = grid_n(300);
    measure_slots(
        record("binary_ipw_policy_intervals", "constant_arm_means_iid_policy_gaussian_noise"),
        0xB40_0001,
        &VALUE_SLOTS,
        move |seed| {
            binary_value_batch(
                n,
                seed,
                "randomized.ipw_policy",
                "graphless:policy_value:binary_ipw:fixed_randomized_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals",
                Nuisance::Ipw,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 1948 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw:fixed_held_out_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals policy_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.held_out_aipw_policy_intervals.v2_validation_not_applicable.policy"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw:fixed_held_out_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals incremental_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.held_out_aipw_policy_intervals.v2_validation_not_applicable.incremental"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn held_out_aipw_policy_intervals() {
    let n = grid_n(600);
    measure_slots(
        record("held_out_aipw_policy_intervals", "constant_arm_means_iid_policy_gaussian_noise"),
        0xB40_0002,
        &VALUE_SLOTS,
        move |seed| {
            binary_value_batch(
                n,
                seed,
                "randomized.dr_policy",
                "graphless:policy_value:binary_aipw:fixed_held_out_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals",
                Nuisance::HeldOut,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 1949 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw_crossfit:fixed_crossfit_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals policy_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.crossfit_aipw_policy_intervals.v2_validation_not_applicable.policy"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw_crossfit:fixed_crossfit_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals incremental_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.crossfit_aipw_policy_intervals.v2_validation_not_applicable.incremental"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn crossfit_aipw_policy_intervals() {
    let n = grid_n(600);
    measure_slots(
        record("crossfit_aipw_policy_intervals", "constant_arm_means_iid_policy_gaussian_noise"),
        0xB40_0003,
        &VALUE_SLOTS,
        move |seed| {
            binary_value_batch(
                n,
                seed,
                "randomized.dr_policy",
                "graphless:policy_value:binary_aipw_crossfit:fixed_crossfit_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals",
                Nuisance::Crossfit,
            )
        },
    );
}

/// Each row's frozen-rank bin is drawn iid `Bernoulli(1/2)`; bin 0 has treatment effect 2 and
/// bin 1 effect 0.5, both on a control mean of 1, with `N(0, 1)` outcome noise. The policy
/// treats bin 0. Population truths: bin contrasts 2 and 0.5; policy value
/// `E[Y(pi)] = 1 + P(bin 0) 2 = 2`; incremental value against treating no one `2 - 1 = 1`.
const UPLIFT_POLICY_TRUTH: f64 = 1.0 + 0.5 * 2.0;

fn uplift_law(n: usize, seed: u64, aipw: bool) -> Option<Batch> {
    let assignment = bernoulli(n, seed);
    let mut bin_draw = uniform(seed, 0xB405);
    let bins = (0..n).map(|_| usize::from(bin_draw() >= 0.5)).collect::<Vec<_>>();
    let actions = bins.iter().map(|&bin| bin == 0).collect::<Vec<_>>();
    let mut noise = gaussian(stream_seed(seed, 0xB406));
    let outcomes = assignment
        .iter()
        .zip(&bins)
        .map(|(&treated, &bin)| {
            1.0 + if treated { if bin == 0 { 2.0 } else { 0.5 } } else { 0.0 } + noise()
        })
        .collect::<Vec<_>>();
    let policy = UPLIFT_POLICY_TRUTH;
    let (mu0, mu1) = if aipw {
        (
            (0..n).map(|_| 1.0).collect::<Vec<_>>(),
            bins.iter().map(|&bin| if bin == 0 { 3.0 } else { 1.5 }).collect::<Vec<_>>(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut query = binary_query(assignment, actions, mu0, mu1, aipw, false);
    query.uplift_bins = bins.into();
    query.uplift_bin_count = 2;
    query.uplift_training_subject_ids = Arc::from([Arc::<str>::from("rank-train")]);
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).ok()?;
    let (estimator, unit) = if aipw {
        (
            "randomized.dr_policy",
            "graphless:policy_value:binary_aipw_uplift:fixed_held_out_randomized_aipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals",
        )
    } else {
        (
            "randomized.ipw_policy",
            "graphless:policy_value:binary_ipw_uplift:fixed_randomized_ipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals",
        )
    };
    let (value, reported) = execute_policy(data, query, seed, estimator, unit)?;
    let bins = &value.uplift_bins;
    if bins.len() != 2 {
        return None;
    }
    let extra = [2.0, 0.5]
        .into_iter()
        .enumerate()
        .map(|(index, truth)| {
            let bounds = bins[index].interval_95?;
            Some(((bounds[0], bounds[1]), truth))
        })
        .collect::<Option<Vec<_>>>()?;
    value_batch(&value, reported, policy, policy - 1.0, extra)
}

const UPLIFT_SLOTS: [Slot; 4] = [
    Slot { label: Some("policy"), product: Some("policy_value"), one_sided: None },
    Slot { label: Some("incremental"), product: Some("incremental_value"), one_sided: None },
    Slot { label: Some("bin_0"), product: Some("uplift_bin"), one_sided: None },
    Slot { label: Some("bin_1"), product: Some("uplift_bin"), one_sided: None },
];

#[doc = "antecedent-measurement-group 1950 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw_uplift:fixed_randomized_ipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals policy_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.binary_ipw_uplift_intervals.v2_validation_not_applicable.policy"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw_uplift:fixed_randomized_ipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals incremental_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.binary_ipw_uplift_intervals.v2_validation_not_applicable.incremental"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw_uplift:fixed_randomized_ipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals uplift_bin cov.policy_value.randomized_trial.frequentist.analytic_se.l95.binary_ipw_uplift_intervals.v2_validation_not_applicable.bin_0"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw_uplift:fixed_randomized_ipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals uplift_bin cov.policy_value.randomized_trial.frequentist.analytic_se.l95.binary_ipw_uplift_intervals.v2_validation_not_applicable.bin_1"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn binary_ipw_uplift_intervals() {
    // The production route needs at least 300 subjects in each random bin.
    let n = grid_n(1_200).max(900);
    measure_slots(
        record("binary_ipw_uplift_intervals", "iid_two_bin_effects_2_and_0_5_gaussian_noise"),
        0xB40_0004,
        &UPLIFT_SLOTS,
        move |seed| uplift_law(n, seed, false),
    );
}

#[doc = "antecedent-measurement-group 1951 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw_uplift:fixed_held_out_randomized_aipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals policy_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.held_out_aipw_uplift_intervals.v2_validation_not_applicable.policy"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw_uplift:fixed_held_out_randomized_aipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals incremental_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.held_out_aipw_uplift_intervals.v2_validation_not_applicable.incremental"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw_uplift:fixed_held_out_randomized_aipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals uplift_bin cov.policy_value.randomized_trial.frequentist.analytic_se.l95.held_out_aipw_uplift_intervals.v2_validation_not_applicable.bin_0"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_aipw_uplift:fixed_held_out_randomized_aipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals uplift_bin cov.policy_value.randomized_trial.frequentist.analytic_se.l95.held_out_aipw_uplift_intervals.v2_validation_not_applicable.bin_1"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn held_out_aipw_uplift_intervals() {
    let n = grid_n(1_200).max(900);
    measure_slots(
        record("held_out_aipw_uplift_intervals", "iid_two_bin_effects_2_and_0_5_gaussian_noise"),
        0xB40_0005,
        &UPLIFT_SLOTS,
        move |seed| uplift_law(n, seed, true),
    );
}

/// One of three actions drawn uniformly, as the policy's iid actions and the randomized
/// assignment both are.
fn uniform_action(draw: &mut impl FnMut() -> f64) -> usize {
    let u = draw();
    if u < 1.0 / 3.0 {
        0
    } else if u < 2.0 / 3.0 {
        1
    } else {
        2
    }
}

/// Population policy value of the multi-action law with iid uniform policy actions:
/// `E[Y(pi)] = (1 + 2 + 4) / 3 = 7/3`.
const MULTI_POLICY_TRUTH: f64 = (ACTION_MEAN[0] + ACTION_MEAN[1] + ACTION_MEAN[2]) / 3.0;

fn multi_law(n: usize, seed: u64, cate: bool) -> Option<Batch> {
    let mut draw = uniform(seed, 0xB402);
    let assignment = (0..n).map(|_| uniform_action(&mut draw)).collect::<Vec<_>>();
    let mut policy_draw = uniform(seed, 0xB407);
    let actions = (0..n).map(|_| uniform_action(&mut policy_draw)).collect::<Vec<_>>();
    let mut noise = gaussian(stream_seed(seed, 0xB408));
    let outcomes =
        assignment.iter().map(|&action| ACTION_MEAN[action] + noise()).collect::<Vec<_>>();
    let policy = MULTI_POLICY_TRUTH;
    let groups = if cate { vec![Arc::<str>::from("g0"); n] } else { Vec::new() };
    let query = PolicyValueQuery {
        outcome: VariableId::from_raw(0),
        assignment: Arc::from([]),
        propensity: Arc::from([]),
        actions: Arc::from([]),
        reference: Arc::from([]),
        mu0: Arc::from([]),
        mu1: Arc::from([]),
        costs: Arc::from([]),
        reference_costs: Arc::from([]),
        evaluation_subject_ids: subject_ids(n).into(),
        disjoint_training_subjects: false,
        crossfit_fold_ownership_valid: false,
        global_constraints_present: false,
        multi_action: Some(MultiActionPolicyInputs {
            action_labels: ["control", "A", "B"].map(Arc::<str>::from).into(),
            assignment: assignment.into(),
            actions: actions.into(),
            reference: vec![0; n].into(),
            propensities: vec![1.0 / 3.0; n * 3].into(),
            available: vec![true; n * 3].into(),
            costs: [0.0; 3].into(),
            reference_costs: [0.0; 3].into(),
            capacities: [n; 3].into(),
            reference_capacities: [n; 3].into(),
            budget: None,
            reference_budget: None,
            cate_groups: groups.into(),
        }),
        uplift_bins: Arc::from([]),
        uplift_bin_count: 0,
        uplift_training_subject_ids: Arc::from([]),
        regret: None,
    };
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).ok()?;
    let (estimator, unit) = if cate {
        (
            "randomized.multi_action_ipw_policy",
            "graphless:policy_value:multi_action_ipw_cate:fixed_randomized_multi_action_ipw_fixed_group_scores:paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals",
        )
    } else {
        (
            "randomized.multi_action_ipw_policy",
            "graphless:policy_value:multi_action_ipw:fixed_randomized_multi_action_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals",
        )
    };
    let (value, reported) = execute_policy(data, query, seed, estimator, unit)?;
    let extra = if cate {
        let truths = [1.0, 3.0];
        value
            .multi_action_cate
            .iter()
            .zip(truths)
            .enumerate()
            .map(|(index, (point, truth))| {
                assert_eq!(point.action, ["A", "B"][index]);
                let bounds = point.interval_95?;
                Some(((bounds[0], bounds[1]), truth))
            })
            .collect::<Option<Vec<_>>>()?
    } else {
        Vec::new()
    };
    value_batch(&value, reported, policy, policy - ACTION_MEAN[0], extra)
}

const CATE_SLOTS: [Slot; 4] = [
    Slot { label: Some("policy"), product: Some("policy_value"), one_sided: None },
    Slot { label: Some("incremental"), product: Some("incremental_value"), one_sided: None },
    Slot { label: Some("action_a"), product: Some("multi_action_cate"), one_sided: None },
    Slot { label: Some("action_b"), product: Some("multi_action_cate"), one_sided: None },
];

#[doc = "antecedent-measurement-group 1952 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:multi_action_ipw:fixed_randomized_multi_action_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals policy_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.multi_action_ipw_policy_intervals.v2_validation_not_applicable.policy"]
#[doc = "antecedent-measurement-assay graphless:policy_value:multi_action_ipw:fixed_randomized_multi_action_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals incremental_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.multi_action_ipw_policy_intervals.v2_validation_not_applicable.incremental"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn multi_action_ipw_policy_intervals() {
    let n = grid_n(648);
    measure_slots(
        record("multi_action_ipw_policy_intervals", "action_means_1_2_4_iid_policy_gaussian_noise"),
        0xB40_0006,
        &VALUE_SLOTS,
        move |seed| multi_law(n, seed, false),
    );
}

#[doc = "antecedent-measurement-group 1953 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:multi_action_ipw_cate:fixed_randomized_multi_action_ipw_fixed_group_scores:paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals policy_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.multi_action_cate_intervals.v2_validation_not_applicable.policy"]
#[doc = "antecedent-measurement-assay graphless:policy_value:multi_action_ipw_cate:fixed_randomized_multi_action_ipw_fixed_group_scores:paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals incremental_value cov.policy_value.randomized_trial.frequentist.analytic_se.l95.multi_action_cate_intervals.v2_validation_not_applicable.incremental"]
#[doc = "antecedent-measurement-assay graphless:policy_value:multi_action_ipw_cate:fixed_randomized_multi_action_ipw_fixed_group_scores:paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals multi_action_cate cov.policy_value.randomized_trial.frequentist.analytic_se.l95.multi_action_cate_intervals.v2_validation_not_applicable.action_a"]
#[doc = "antecedent-measurement-assay graphless:policy_value:multi_action_ipw_cate:fixed_randomized_multi_action_ipw_fixed_group_scores:paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals multi_action_cate cov.policy_value.randomized_trial.frequentist.analytic_se.l95.multi_action_cate_intervals.v2_validation_not_applicable.action_b"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn multi_action_cate_intervals() {
    let n = grid_n(648);
    measure_slots(
        record(
            "multi_action_cate_intervals",
            "action_means_1_2_4_iid_policy_one_group_gaussian_noise",
        ),
        0xB40_0007,
        &CATE_SLOTS,
        move |seed| multi_law(n, seed, true),
    );
}

/// Even rows gain 2 from treatment and odd rows lose 1, with a treatment cost of 0.2.
/// The class oracle treats only the even rows. Treat-all is 0.6 behind that oracle at every even `n`.
const ORACLE_REGRET_TRUTH: f64 = 0.6;

fn finite_class_regret(n: usize, seed: u64) -> Option<Batch> {
    let mut draw = uniform(seed, 0x6D3A);
    let assignment = (0..n).map(|_| draw() < 0.5).collect::<Vec<_>>();
    let outcome = assignment
        .iter()
        .enumerate()
        .map(|(i, &treated)| {
            1.0 + f64::from(i % 2 == 1) * 0.5
                + if treated { if i % 2 == 0 { 2.0 } else { -1.0 } } else { 0.0 }
                + 2.0 * (draw() - 0.5)
        })
        .collect::<Vec<_>>();
    let candidates = [
        vec![false; n],
        vec![true; n],
        (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>(),
        (0..n).map(|i| i % 2 == 1).collect::<Vec<_>>(),
    ]
    .into_iter()
    .map(Arc::<[bool]>::from)
    .collect::<Vec<_>>();
    let mut query = binary_query(assignment, vec![true; n], Vec::new(), Vec::new(), false, false);
    query.costs = Arc::from([0.2]);
    query.regret = Some(FixedCandidateRegretInputs {
        candidates: candidates.into(),
        selected_index: 1,
        training_subject_ids: Arc::from([Arc::<str>::from("selection-training")]),
    });
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())]).ok()?;
    let (value, reported) = execute_policy(
        data,
        query,
        seed,
        "randomized.ipw_policy",
        "graphless:policy_value:binary_ipw_regret:fixed_randomized_ipw_finite_class_scores:finite_class_regret_simultaneous_95_normal_interval",
    )?;
    let bounds = value.regret.as_ref()?.interval_95;
    Some(Batch {
        reported: simultaneous_construction(reported),
        pieces: vec![((bounds[0], bounds[1]), ORACLE_REGRET_TRUTH)],
    })
}

#[doc = "antecedent-measurement-group 1961 grid"]
#[doc = "antecedent-measurement-assay graphless:policy_value:binary_ipw_regret:fixed_randomized_ipw_finite_class_scores:finite_class_regret_simultaneous_95_normal_interval finite_class_regret_simultaneous_95_normal_interval cov.policy_value.randomized_trial.frequentist.simultaneous_band.l95.finite_class_regret_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn finite_class_regret_interval() {
    let n = grid_n(800);
    measure_slots(
        Record {
            test: "finite_class_regret_interval",
            dgp: "even_subgroup_oracle_gap_0_6",
            query: "PolicyValue",
            interval: "simultaneous_band",
        },
        0xB40_0008,
        // The Bonferroni max-t band is conservative by construction: its acceptance is at least
        // nominal, so the expected over-coverage is the claim rather than a failure.
        &[Slot {
            label: None,
            product: Some("finite_class_regret_simultaneous_95_normal_interval"),
            one_sided: Some((
                CoverageSide::Upper,
                "class-oracle regret of the selected policy inside the simultaneous band",
            )),
        }],
        move |seed| finite_class_regret(n, seed),
    );
}
