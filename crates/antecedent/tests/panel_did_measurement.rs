//! Coverage designs for the whole-procedure intervals of the difference-in-differences routes
//! beyond the retained two-period score interval: the heterogeneity-robust staggered rollout
//! (three estimators, both resampling schemes, both frequentist comparison groups), the
//! covariate-adjusted two-period route (three nuisance methods), the augmented panel with
//! supplied nuisance predictions, and the two Bayesian routes (the rollout's Bayesian
//! bootstrap credible interval and the two-period Normal-Inverse-Gamma posterior).
//!
//! Every design draws a panel whose parallel-trends assumption holds exactly and whose target
//! is known by construction, runs the public route, and scores the interval the route publishes
//! for its scalar summary at the reported 95% level:
//!
//! * rollout: every unit draws its cohort (never treated, adopting at 2 or at 4) with equal
//!   probability, over five periods with effect `3 * (period - cohort)`. The resample redraws
//!   whole units with their cohort, so the interval targets the population aggregate, whose
//!   cohort shares are equal: the six post-adoption cells `0, 3, 6, 9` and `0, 3` average to
//!   `3.5`. Fixing the cohort sizes instead would remove the cohort-share variation the
//!   resample includes, and the interval would cover a fixed-share target too often.
//! * covariate-adjusted: the effect on the treated is `2`, the untreated change is
//!   `1 + x` and the treated share follows `logistic(x)`, so the conditional-trends, logistic
//!   propensity and linear change models all hold. The covariate is uniform with unit
//!   variance, so the propensity stays inside `(0.15, 0.85)`: the overlap the route declares
//!   is bounded away from one, which an unbounded covariate would not give.
//! * augmented panel: the supplied propensity and untreated-change prediction are the true
//!   functions of the covariate, so the interval's blind spot (the predictions' own estimation
//!   error) is absent by construction; the effect on the treated is `1.5`.
//! * Bayesian two-period: homoskedastic normal changes, the difference in mean changes is `2`.
//!
//! The frequentist rollout, covariate-adjusted and augmented routes publish their resampled
//! interval on a payload and no scalar interval on the effect, so the runtime's calibration key
//! names no interval method for them. Their records take the runtime's key for everything it
//! reports (graph class, estimator, identification, functional) and declare the interval
//! as the pointwise interval from a whole-cluster resampled standard error, the way the
//! weighted panel design declares its cluster interval. The Bayesian routes bind the runtime's
//! posterior-quantile key. A design route has no graph and runs no validation suite, so every
//! record is keyed on the design axes: the query's name, structure `design`, validation
//! `not_applicable`. A replicate that publishes no interval is a skip.
//!
//! The designs are `#[ignore]`d measurement designs run by `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::{BayesianConfig, InferenceMode, PanelDidQuery, Study, StudyResult};
use antecedent_core::{
    CausalRng, DidAggregation, DidComparisonGroup, DidNuisanceMethod, DidResamplingScheme,
    ExecutionContext, HeterogeneityRobustDid, RolloutDidEstimator, VariableId,
};
use antecedent_data::TabularData;
use antecedent_kernels::{sigmoid, standard_normal};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed,
};
use common::measurement_bind::{constructions, graphless_publisher};

/// Interval method of the resampled routes' pointwise interval.
const RESAMPLED: &str = "bootstrap_se";
/// Interval method of the Bayesian routes.
const POSTERIOR: &str = "posterior_quantile";
/// Whole-cluster resamples per replicate of the frequentist routes.
const RESAMPLES: u32 = 199;
/// Posterior draws per replicate of the Bayesian routes: the count a posterior support row is
/// stated from.
const DRAWS: usize = 2_000;
/// Query name of every record.
const QUERY: &str = "PanelDid";
/// A design route runs no validation suite.
const NO_VALIDATION: &str = "not_applicable";
/// Simple aggregate of the rollout design.
const ROLLOUT_TRUTH: f64 = 3.5;
/// Effect on the treated of the covariate-adjusted design.
const ADJUSTED_TRUTH: f64 = 2.0;
/// Effect on the treated of the augmented panel design.
const AUGMENTED_TRUTH: f64 = 1.5;
/// Difference in mean changes of the two-period Bayesian design.
const TWO_PERIOD_TRUTH: f64 = 2.0;
const OUTCOME: VariableId = VariableId::from_raw(0);

/// One replicate's scored interval and the construction the runtime reported for it.
struct Scored {
    interval: (f64, f64),
    truth: f64,
    construction: Construction,
    scope: ScopeFacts,
    validation: &'static str,
}

/// Score `interval` against `truth` under the runtime's primary key for `result`, with the
/// interval fields a resampled route does not report declared as the pointwise interval of a
/// whole-cluster resample.
fn resampled(
    study: &Study,
    result: &StudyResult,
    interval: [f64; 2],
    truth: f64,
    replicates_ok: Option<u32>,
) -> Option<Scored> {
    let (mut construction, mut scope, _) =
        constructions(&study.inspect().ok()?, result).into_iter().next()?;
    construction.unit = Some(graphless_publisher(result)?);
    construction.query = QUERY.into();
    construction.structure = "design".into();
    construction.interval_method = RESAMPLED.into();
    construction.se_kind = String::new();
    construction.dependence = "cluster".into();
    construction.reported_level = REPORTED_LEVEL;
    scope.replicates_ok = replicates_ok;
    Some(Scored {
        interval: (interval[0], interval[1]),
        truth,
        construction,
        scope,
        validation: NO_VALIDATION,
    })
}

/// Score `interval` against `truth` under the runtime's posterior-quantile key for `result`.
fn posterior(
    study: &Study,
    result: &StudyResult,
    interval: (f64, f64),
    truth: f64,
) -> Option<Scored> {
    let (mut construction, scope, _) = constructions(&study.inspect().ok()?, result)
        .into_iter()
        .find(|(construction, _, _)| construction.interval_method == POSTERIOR)?;
    construction.unit = Some(graphless_publisher(result)?);
    construction.query = QUERY.into();
    construction.structure = "design".into();
    Some(Scored { interval, truth, construction, scope, validation: NO_VALIDATION })
}

/// Measure one design: every replicate is bound to the record's construction and scored.
fn measure(
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    replicate: impl Fn(u64) -> Option<Scored> + Sync,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL);
    for row in map_replicates(n_sim(), replicate) {
        // A replicate that publishes no interval is a skip (a miss), never a free pass.
        let Some(scored) = row else {
            tally.skip();
            continue;
        };
        tally.bind_validation(&scored.construction, scored.scope, scored.validation);
        tally.record(Some(scored.interval), scored.truth);
    }
    tally.assert();
}

// ------------------------------------------------------------------ staggered rollout

/// `units` units over five periods, each drawing its cohort (never treated, adopting at 2 or
/// at 4) with equal probability; the unit effect is `3 * (period - cohort)` from adoption on.
fn staggered(
    units: usize,
    rng: &mut CausalRng,
) -> (TabularData, Vec<Arc<str>>, Vec<i64>, Vec<i64>) {
    const COHORTS: [i64; 3] = [0, 2, 4];
    let count = units;
    let (mut y, mut units, mut periods, mut cohorts) = (vec![], vec![], vec![], vec![]);
    for i in 0..count {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a uniform draw on [0, 1) scaled by 3 is a nonnegative cohort index below 3"
        )]
        let cohort = COHORTS[((rng.next_f64() * 3.0) as usize).min(2)];
        let label: Arc<str> = Arc::from(format!("c{cohort}_{i:05}"));
        let alpha = standard_normal(rng);
        for period in 1..=5_i64 {
            let effect =
                if cohort > 0 && period >= cohort { 3.0 * (period - cohort) as f64 } else { 0.0 };
            y.push(alpha + 0.5 * period as f64 + effect + standard_normal(rng));
            units.push(Arc::clone(&label));
            periods.push(period);
            cohorts.push(cohort);
        }
    }
    let data = TabularData::from_f64_columns([("y", y.as_slice())]).expect("rollout outcome");
    (data, units, periods, cohorts)
}

fn rollout_spec(
    estimator: RolloutDidEstimator,
    comparison: DidComparisonGroup,
) -> HeterogeneityRobustDid {
    HeterogeneityRobustDid {
        estimator,
        comparison,
        aggregation: DidAggregation::Simple,
        ..HeterogeneityRobustDid::default()
    }
}

fn rollout_query(
    units: Vec<Arc<str>>,
    periods: Vec<i64>,
    cohorts: Vec<i64>,
    spec: HeterogeneityRobustDid,
) -> PanelDidQuery {
    PanelDidQuery::heterogeneity_robust(OUTCOME, units.clone(), units, periods, cohorts, spec)
}

fn rollout_interval(
    spec: HeterogeneityRobustDid,
    scheme: DidResamplingScheme,
    unit_count: usize,
    seed_base: u64,
    rep: u64,
) -> Option<Scored> {
    let seed = grid_seed(seed_base + rep);
    let mut rng = CausalRng::from_seed(seed);
    let (data, units, periods, cohorts) = staggered(unit_count, &mut rng);
    let query = rollout_query(units, periods, cohorts, spec).with_resampling(scheme, RESAMPLES);
    let study = Study::tabular(data).query(query).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    let rollout = result.quasi_rollout()?;
    let interval = rollout.overall()?.interval?;
    resampled(&study, &result, interval, ROLLOUT_TRUTH, Some(rollout.replicates_ok))
}

/// Callaway-Sant'Anna group-time contrasts against not-yet-treated units, simple aggregate,
/// multiplier refit.
#[doc = "antecedent-measurement-group 1420 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:staggered_heterogeneity_robust:callaway_santanna_not_yet_treated_cluster_multiplier_refit:simple_aggregate_pointwise_95_student_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.rollout_callaway_santanna_not_yet_treated_multiplier_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rollout_callaway_santanna_not_yet_treated_multiplier_interval() {
    measure(
        "rollout_callaway_santanna_not_yet_treated_multiplier_interval",
        "staggered_three_cohort_heterogeneous_effects_known_simple_aggregate",
        RESAMPLED,
        |rep| {
            rollout_interval(
                rollout_spec(
                    RolloutDidEstimator::CallawaySantAnna,
                    DidComparisonGroup::NotYetTreated,
                ),
                DidResamplingScheme::ClusterMultiplier,
                3 * grid_n(60).max(54),
                810_000,
                rep,
            )
        },
    );
}

/// Callaway-Sant'Anna group-time contrasts against never-treated units, simple aggregate,
/// whole-cluster bootstrap refit.
#[doc = "antecedent-measurement-group 1421 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:staggered_heterogeneity_robust:callaway_santanna_never_treated_cluster_bootstrap_refit:simple_aggregate_pointwise_95_student_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.rollout_callaway_santanna_never_treated_bootstrap_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rollout_callaway_santanna_never_treated_bootstrap_interval() {
    measure(
        "rollout_callaway_santanna_never_treated_bootstrap_interval",
        "staggered_three_cohort_heterogeneous_effects_known_simple_aggregate",
        RESAMPLED,
        |rep| {
            rollout_interval(
                rollout_spec(
                    RolloutDidEstimator::CallawaySantAnna,
                    DidComparisonGroup::NeverTreated,
                ),
                DidResamplingScheme::ClusterBootstrap,
                3 * grid_n(60),
                820_000,
                rep,
            )
        },
    );
}

/// Sun-Abraham interaction-weighted contrasts against never-treated units, simple aggregate,
/// multiplier refit.
#[doc = "antecedent-measurement-group 1422 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:staggered_heterogeneity_robust:sun_abraham_never_treated_cluster_multiplier_refit:simple_aggregate_pointwise_95_student_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.rollout_sun_abraham_multiplier_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rollout_sun_abraham_multiplier_interval() {
    // The returned interval requires 135 clusters and at least 35 units in each arm.
    let unit_count = 3 * grid_n(60).max(54);
    measure(
        "rollout_sun_abraham_multiplier_interval",
        "staggered_three_cohort_heterogeneous_effects_known_simple_aggregate",
        RESAMPLED,
        |rep| {
            rollout_interval(
                rollout_spec(RolloutDidEstimator::SunAbraham, DidComparisonGroup::NeverTreated),
                DidResamplingScheme::ClusterMultiplier,
                unit_count,
                830_000,
                rep,
            )
        },
    );
}

/// Untreated two-way fixed-effects imputation, simple aggregate, multiplier refit.
#[doc = "antecedent-measurement-group 1423 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:staggered_heterogeneity_robust:imputation_not_yet_treated_cluster_multiplier_refit:simple_aggregate_pointwise_95_student_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.rollout_imputation_multiplier_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rollout_imputation_multiplier_interval() {
    measure(
        "rollout_imputation_multiplier_interval",
        "staggered_three_cohort_heterogeneous_effects_known_simple_aggregate",
        RESAMPLED,
        |rep| {
            rollout_interval(
                rollout_spec(RolloutDidEstimator::Imputation, DidComparisonGroup::NotYetTreated),
                DidResamplingScheme::ClusterMultiplier,
                3 * grid_n(60).max(54),
                840_000,
                rep,
            )
        },
    );
}

// ------------------------------------------------------ covariate-adjusted two-period

#[allow(
    clippy::float_cmp,
    reason = "The support diagnostics encode exact integer counts and a binary panel flag."
)]
fn adjusted_attempt(
    nuisance: DidNuisanceMethod,
    n: usize,
    seed_base: u64,
    rep: u64,
) -> Result<Option<Scored>, &'static str> {
    let seed = grid_seed(seed_base.wrapping_add(rep));
    let mut rng = CausalRng::from_seed(seed);
    let assignment_slope =
        if nuisance == DidNuisanceMethod::InverseProbabilityWeighting { 0.75 } else { 1.0 };
    let (mut y, mut x, mut treated, mut post, mut units) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        // Uniform on (-sqrt 3, sqrt 3): unit variance and a propensity bounded away from one.
        let covariate = 3.0_f64.sqrt() * (2.0 * rng.next_f64() - 1.0);
        let d = rng.next_f64() < sigmoid(assignment_slope * covariate);
        let alpha = standard_normal(&mut rng) + covariate;
        let label: Arc<str> = Arc::from(format!("s{i:05}"));
        for after in [false, true] {
            let trend = if after { 1.0 + covariate } else { 0.0 };
            let effect = if d && after { ADJUSTED_TRUTH } else { 0.0 };
            y.push(alpha + trend + effect + 0.5 * standard_normal(&mut rng));
            x.push(covariate);
            treated.push(d);
            post.push(after);
            units.push(Arc::clone(&label));
        }
    }
    let data = TabularData::from_f64_columns([("y", y.as_slice()), ("x", x.as_slice())])
        .map_err(|_| "invalid synthetic panel")?;
    let query = PanelDidQuery::covariate_adjusted_two_period(
        OUTCOME,
        treated,
        post,
        units.clone(),
        units,
        vec![VariableId::from_raw(1)],
        nuisance,
    )
    .with_resampling(DidResamplingScheme::ClusterMultiplier, RESAMPLES);
    let study = Study::tabular(data).query(query).build().map_err(|_| "study did not build")?;
    let result = study.run(&ExecutionContext::for_tests(seed)).map_err(|_| "study did not run")?;
    let rollout = result.quasi_rollout().ok_or("missing rollout")?;
    let overall = rollout.overall().ok_or("missing overall estimate")?;
    let interval = overall.interval.ok_or("missing interval")?;
    if let Some(scored) =
        resampled(&study, &result, interval, ADJUSTED_TRUTH, Some(rollout.replicates_ok))
    {
        return Ok(Some(scored));
    }
    let largest =
        rollout.diagnostic("comparison_propensity_max").ok_or("missing overlap diagnostic")?;
    // Treat only the documented fitted-overlap boundary as a refusal. A missing
    // publisher for any other reason is a broken study, not a retryable panel.
    let units = rollout.diagnostic("units").ok_or("missing unit count")?;
    let clusters = rollout.diagnostic("clusters").ok_or("missing cluster count")?;
    let treated = rollout.diagnostic("treated_units").ok_or("missing treated count")?;
    let control = rollout.diagnostic("never_treated_units").ok_or("missing comparison count")?;
    let rows = rollout.diagnostic("rows_read").ok_or("missing read count")?;
    let supplied = rollout.diagnostic("rows_supplied").ok_or("missing supplied count")?;
    let otherwise_admitted = overall.standard_error.is_some()
        && units >= 200.0
        && clusters == units
        && treated >= 85.0
        && control >= 85.0
        && rows == supplied
        && rollout.diagnostic("balanced_panel") == Some(1.0)
        && rollout.replicates_ok >= 199;
    if largest.is_finite()
        && largest > 0.9
        && largest < 1.0
        && otherwise_admitted
        && graphless_publisher(&result).is_none()
    {
        return Ok(None);
    }
    Err("no published construction within declared overlap support")
}

// Keep the original all-attempt scoring for the inverse-probability study.
fn adjusted_interval(
    nuisance: DidNuisanceMethod,
    n: usize,
    seed_base: u64,
    rep: u64,
) -> Option<Scored> {
    adjusted_attempt(nuisance, n, seed_base, rep).ok().flatten()
}

/// Coverage conditional on the fitted-overlap support that publishes the interval.
/// Unsupported panels are counted separately, not treated as interval misses.
fn measure_adjusted(test: &'static str, nuisance: DidNuisanceMethod, n: usize, seed_base: u64) {
    let runs = map_replicates(n_sim(), |rep| {
        for refused in 0..1024_u64 {
            let candidate =
                if refused == 0 { rep } else { stream_seed(seed_base.wrapping_add(rep), refused) };
            match adjusted_attempt(nuisance, n, seed_base, candidate) {
                Ok(Some(scored)) => return (refused, scored),
                Ok(None) => {}
                Err(reason) => panic!("{test}: unexpected panel failure: {reason}"),
            }
        }
        panic!("{test}: no admitted panel after 1024 attempts in replicate {rep}");
    });
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "two_period_conditional_trends_logistic_assignment_known_effect_on_treated_given_fitted_overlap",
            interval: RESAMPLED,
        },
        REPORTED_LEVEL,
    );
    let mut refusals = CoverageTally::new(format!("{test}_overlap_refusals"), REPORTED_LEVEL);
    for (refused, scored) in runs {
        tally.absorb(&refused);
        refusals.record(Some((0.0, f64::from(u32::try_from(refused).expect("retry limit")))), 0.0);
        tally.bind_validation(&scored.construction, scored.scope, scored.validation);
        tally.record(Some(scored.interval), scored.truth);
    }
    tally.assert_with_overlap_refusals(&refusals);
}

/// Outcome regression of the untreated change on the covariate, multiplier refit of the
/// nuisance fit and the 2x2.
#[doc = "antecedent-measurement-group 1424 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:covariate_adjusted_two_period:outcome_regression_cluster_multiplier_refit:pointwise_95_student_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.covariate_adjusted_outcome_regression_multiplier_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn covariate_adjusted_outcome_regression_multiplier_interval() {
    // The returned interval requires 200 clusters and at least 85 units in each arm.
    let n = grid_n(400).max(300);
    measure_adjusted(
        "covariate_adjusted_outcome_regression_multiplier_interval",
        DidNuisanceMethod::OutcomeRegression,
        n,
        850_000,
    );
}

/// Inverse-probability weighting of the untreated change by the logistic cohort propensity,
/// multiplier refit.
/// The assignment slope of three quarters gives true propensities between 0.21 and 0.79,
/// leaving room for fitted propensity variation within the route's overlap requirement.
#[doc = "antecedent-measurement-group 1425 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:covariate_adjusted_two_period:inverse_probability_weighting_cluster_multiplier_refit:pointwise_95_student_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.covariate_adjusted_inverse_probability_multiplier_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn covariate_adjusted_inverse_probability_multiplier_interval() {
    measure(
        "covariate_adjusted_inverse_probability_multiplier_interval",
        "two_period_conditional_trends_logistic_three_quarter_slope_known_effect_on_treated",
        RESAMPLED,
        |rep| {
            adjusted_interval(
                DidNuisanceMethod::InverseProbabilityWeighting,
                grid_n(400).max(300),
                9_860_000,
                rep,
            )
        },
    );
}

/// The doubly robust combination of both nuisance fits, multiplier refit.
#[doc = "antecedent-measurement-group 1426 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:covariate_adjusted_two_period:doubly_robust_cluster_multiplier_refit:pointwise_95_student_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.covariate_adjusted_doubly_robust_multiplier_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn covariate_adjusted_doubly_robust_multiplier_interval() {
    measure_adjusted(
        "covariate_adjusted_doubly_robust_multiplier_interval",
        DidNuisanceMethod::DoublyRobust,
        grid_n(400).max(300),
        870_000,
    );
}

// ----------------------------------------------------------------- augmented panel

/// Supplied nuisance predictions equal to the true propensity `0.25 + 0.5 x` and the true
/// untreated change `x`; the whole-cluster bootstrap holds them fixed.
fn augmented_interval(rep: u64) -> Option<Scored> {
    let seed = grid_seed(880_000 + rep);
    let mut rng = CausalRng::from_seed(seed);
    let n = grid_n(400);
    let (mut pre, mut post, mut p, mut m, mut treated, mut ids) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let x = rng.next_f64();
        let propensity = 0.25 + 0.5 * x;
        let d = rng.next_f64() < propensity;
        let base = standard_normal(&mut rng);
        pre.push(base);
        post.push(
            base + x + if d { AUGMENTED_TRUTH } else { 0.0 } + 0.2 * standard_normal(&mut rng),
        );
        p.push(propensity);
        m.push(x);
        treated.push(d);
        ids.push(Arc::<str>::from(format!("s{i:05}")));
    }
    let data = TabularData::from_f64_columns([
        ("pre", pre.as_slice()),
        ("post", post.as_slice()),
        ("p", p.as_slice()),
        ("m0", m.as_slice()),
    ])
    .ok()?;
    let query = PanelDidQuery::augmented_panel(
        VariableId::from_raw(1),
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        VariableId::from_raw(3),
        treated,
        ids.clone(),
        ids,
        true,
    )
    .with_resampling(DidResamplingScheme::ClusterBootstrap, RESAMPLES);
    let study = Study::tabular(data).query(query).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    let interval = result.panel_did()?.interval_95?;
    resampled(&study, &result, interval, AUGMENTED_TRUTH, None)
}

#[doc = "antecedent-measurement-group 1427 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:augmented_panel:whole_cluster_bootstrap_supplied_nuisance_held_fixed:pointwise_95_normal_interval ~ cov.panel_did.randomized_trial.frequentist.bootstrap_se.l95.augmented_panel_true_nuisance_bootstrap_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn augmented_panel_true_nuisance_bootstrap_interval() {
    measure(
        "augmented_panel_true_nuisance_bootstrap_interval",
        "two_period_panel_true_propensity_and_untreated_change_supplied_known_effect_on_treated",
        RESAMPLED,
        augmented_interval,
    );
}

// ---------------------------------------------------------------- Bayesian routes

/// Bayesian bootstrap credible interval of the rollout's simple aggregate: flat-Dirichlet
/// whole-unit weights, the whole group-time procedure refit per draw.
fn bayesian_rollout_interval(rep: u64) -> Option<Scored> {
    let seed = grid_seed(890_000 + rep);
    let mut rng = CausalRng::from_seed(seed);
    let (data, units, periods, cohorts) = staggered(3 * grid_n(60).max(54), &mut rng);
    let query = rollout_query(
        units,
        periods,
        cohorts,
        rollout_spec(RolloutDidEstimator::CallawaySantAnna, DidComparisonGroup::NotYetTreated),
    );
    let study = Study::tabular(data)
        .query(query)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS)))
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    let [lower, upper] = result.quasi_rollout()?.overall()?.interval?;
    posterior(&study, &result, (lower, upper), ROLLOUT_TRUTH)
}

#[doc = "antecedent-measurement-group 1428 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:staggered_heterogeneity_robust:bayesian_bootstrap_callaway_santanna_not_yet_treated:simple_aggregate_pointwise_95_posterior_quantiles ~ cov.panel_did.randomized_trial.bayesian.posterior_quantile.l95.bayesian_rollout_bootstrap_credible_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bayesian_rollout_bootstrap_credible_interval() {
    measure(
        "bayesian_rollout_bootstrap_credible_interval",
        "staggered_three_cohort_heterogeneous_effects_known_simple_aggregate",
        POSTERIOR,
        bayesian_rollout_interval,
    );
}

/// Normal-Inverse-Gamma posterior of the difference in mean changes of independent units:
/// the equal-tailed 95% interval of the effect column.
fn bayesian_two_period_interval(rep: u64) -> Option<Scored> {
    let seed = grid_seed(900_000 + rep);
    let mut rng = CausalRng::from_seed(seed);
    let per_arm = grid_n(30);
    let (mut subjects, mut treated, mut post, mut outcome) = (vec![], vec![], vec![], vec![]);
    for unit in 0..2 * per_arm {
        let active = unit >= per_arm;
        let before = 1.0 + standard_normal(&mut rng);
        let change =
            0.7 + if active { TWO_PERIOD_TRUTH } else { 0.0 } + 0.5 * standard_normal(&mut rng);
        for after in [false, true] {
            subjects.push(Arc::<str>::from(format!("s{unit}")));
            treated.push(active);
            post.push(after);
            outcome.push(if after { before + change } else { before });
        }
    }
    let data = TabularData::from_f64_columns([("y", outcome.as_slice())]).ok()?;
    let clusters = subjects.clone();
    let query = PanelDidQuery::new(OUTCOME, treated, post, subjects, clusters);
    let study = Study::tabular(data)
        .query(query)
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().prior_scale(100.0).n_draws(DRAWS),
        ))
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    let posterior_fit = result.posterior.as_ref()?;
    let column = posterior_fit.effect_column()?;
    let interval = (posterior_fit.summaries.q025[column], posterior_fit.summaries.q975[column]);
    posterior(&study, &result, interval, TWO_PERIOD_TRUTH)
}

#[doc = "antecedent-measurement-group 1429 grid"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:panel_2x2:normal_inverse_gamma_change_score_posterior_prior_scale_100:pointwise_95_posterior_quantiles ~ cov.panel_did.randomized_trial.bayesian.posterior_quantile.l95.bayesian_two_period_posterior_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bayesian_two_period_posterior_interval() {
    measure(
        "bayesian_two_period_posterior_interval",
        "two_period_independent_units_homoskedastic_normal_changes_known_difference",
        POSTERIOR,
        bayesian_two_period_interval,
    );
}

/// The CR1 routes publish a normal interval from the cluster sandwich, not a resample.
const CLUSTER_NORMAL: &str = "analytic_se";
const CLUSTER_TRUTH: f64 = 2.0;

fn cluster_scored(
    study: &Study,
    result: &StudyResult,
    interval: [f64; 2],
    truth: f64,
) -> Option<Scored> {
    let (mut construction, scope, _) =
        constructions(&study.inspect().ok()?, result).into_iter().next()?;
    construction.unit = Some(graphless_publisher(result)?);
    construction.query = QUERY.into();
    construction.structure = "design".into();
    construction.interval_method = CLUSTER_NORMAL.into();
    construction.se_kind = String::new();
    construction.dependence = "cluster".into();
    construction.reported_level = REPORTED_LEVEL;
    Some(Scored {
        interval: (interval[0], interval[1]),
        truth,
        construction,
        scope,
        validation: NO_VALIDATION,
    })
}

fn panel_change_score_interval(seed: u64) -> Option<Scored> {
    let clusters_per_arm = 30;
    let mut subjects = Vec::new();
    let mut clusters = Vec::new();
    let mut treated = Vec::new();
    let mut post = Vec::new();
    let mut baseline = Vec::new();
    for cluster in 0..2 * clusters_per_arm {
        let active = cluster >= clusters_per_arm;
        for subject in 0..2 {
            for after in [false, true] {
                subjects.push(Arc::<str>::from(format!("subject-{cluster}-{subject}")));
                clusters.push(Arc::<str>::from(format!("cluster-{cluster}")));
                treated.push(active);
                post.push(after);
                baseline.push(cluster as f64 * 0.01 + f64::from(subject) * 0.1);
            }
        }
    }
    let mut rng = CausalRng::from_seed(seed);
    let mut outcome = baseline;
    for cluster in 0..2 * clusters_per_arm {
        let cluster_shock = standard_normal(&mut rng);
        for subject in 0..2 {
            let row = (cluster * 2 + subject) * 2;
            outcome[row + 1] += 0.5
                + if treated[row] { CLUSTER_TRUTH } else { 0.0 }
                + cluster_shock
                + 0.5 * standard_normal(&mut rng);
        }
    }
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())]).ok()?;
    let query = PanelDidQuery::new(OUTCOME, treated, post, subjects, clusters);
    let study = Study::tabular(data).query(query).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    let interval = result.panel_did()?.interval_95?;
    cluster_scored(&study, &result, interval, CLUSTER_TRUTH)
}

fn repeated_cross_section_interval(seed: u64) -> Option<Scored> {
    let rows_per_cell = 40;
    let mut treated = Vec::new();
    let mut post = Vec::new();
    let mut subjects = Vec::new();
    let mut clusters = Vec::new();
    for group in [false, true] {
        for after in [false, true] {
            for row in 0..rows_per_cell {
                treated.push(group);
                post.push(after);
                subjects.push(Arc::<str>::from(format!("subject-{group}-{after}-{row}")));
                clusters.push(Arc::<str>::from(format!("cluster-{group}-{after}-{row}")));
            }
        }
    }
    let mut rng = CausalRng::from_seed(seed);
    let outcome: Vec<f64> = treated
        .iter()
        .zip(&post)
        .map(|(&active, &after)| {
            f64::from(active)
                + 0.5 * f64::from(after)
                + CLUSTER_TRUTH * f64::from(active && after)
                + standard_normal(&mut rng)
        })
        .collect();
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())]).ok()?;
    let query = PanelDidQuery::repeated_cross_section(OUTCOME, treated, post, subjects, clusters);
    let study = Study::tabular(data).query(query).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    let interval = result.panel_did()?.interval_95?;
    cluster_scored(&study, &result, interval, CLUSTER_TRUTH)
}

fn staggered_event_study_interval(seed: u64) -> Option<Scored> {
    let clusters_per_group = 24;
    let mut subjects = Vec::new();
    let mut clusters = Vec::new();
    let mut periods = Vec::new();
    let mut cohorts = Vec::new();
    for (group, cohort) in [("control", 0_i64), ("treated", 3)] {
        for cluster in 0..clusters_per_group {
            let id = Arc::<str>::from(format!("{group}-{cluster}"));
            for period in 1..=4_i64 {
                subjects.push(id.clone());
                clusters.push(id.clone());
                periods.push(period);
                cohorts.push(cohort);
            }
        }
    }
    let mut rng = CausalRng::from_seed(seed);
    let outcome: Vec<f64> = periods
        .iter()
        .zip(&cohorts)
        .map(|(&period, &cohort)| {
            0.5 * period as f64
                + if cohort == 3 && period >= 3 { CLUSTER_TRUTH } else { 0.0 }
                + standard_normal(&mut rng)
        })
        .collect();
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())]).ok()?;
    let query = PanelDidQuery::staggered_event_study(OUTCOME, subjects, clusters, periods, cohorts);
    let study = Study::tabular(data).query(query).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    let interval = result.panel_did()?.interval_95?;
    cluster_scored(&study, &result, interval, CLUSTER_TRUTH)
}

#[doc = "antecedent-measurement-group 1937 once"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:panel_2x2:cluster_change_scores_cr1:pointwise_95_normal_interval ~ cov.panel_did.randomized_trial.frequentist.analytic_se.l95.panel_2x2_cluster_change_score_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn panel_2x2_cluster_change_score_interval() {
    measure(
        "panel_2x2_cluster_change_score_interval",
        "two_period_panel_parallel_trends_effect_2",
        CLUSTER_NORMAL,
        panel_change_score_interval,
    );
}

#[doc = "antecedent-measurement-group 1938 once"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:repeated_cross_section_2x2:four_cell_cluster_scores_cr1:pointwise_95_normal_interval ~ cov.panel_did.randomized_trial.frequentist.analytic_se.l95.repeated_cross_section_cluster_score_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn repeated_cross_section_cluster_score_interval() {
    measure(
        "repeated_cross_section_cluster_score_interval",
        "repeated_cross_section_parallel_trends_effect_2",
        CLUSTER_NORMAL,
        repeated_cross_section_interval,
    );
}

#[doc = "antecedent-measurement-group 1939 once"]
#[doc = "antecedent-measurement-assay graphless:difference_in_differences:staggered_event_study:never_treated_event_study_cluster_cr1:post_adoption_event_time_pointwise_95_normal_intervals ~ cov.panel_did.randomized_trial.frequentist.analytic_se.l95.staggered_event_study_cluster_score_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn staggered_event_study_cluster_score_interval() {
    measure(
        "staggered_event_study_cluster_score_interval",
        "never_treated_event_study_parallel_trends_effect_2",
        CLUSTER_NORMAL,
        staggered_event_study_interval,
    );
}

/// The static two-way fixed-effects coefficient is biased for the heterogeneous simple aggregate.
///
/// Design: the staggered rollout design (`staggered`, `ROLLOUT_TRUTH = 3.5`). By
/// Frisch-Waugh-Lovell the coefficient tends to `sum(D~ tau) / sum(D~^2)` over the expected
/// panel, `D~ = D - unit mean - period mean + grand mean` of the post-adoption indicator `D`
/// and `tau = 3 (period - cohort)` the cell effect. With equal cohort shares the three cohort
/// rows of `D~` over periods 1..5 are `(.4, .067, .067, -.267, -.267)` (never treated),
/// `(-.4, .267, .267, -.067, -.067)` (adopting at 2) and `(0, -.333, -.333, .333, .333)`
/// (adopting at 4), giving `sum(D~ tau) = (-.2 + 1.0) / 3` and `sum(D~^2) = 1.0667 / 3`, so the
/// limit is `0.8 / 1.0667 = 0.75`, a bias of `-2.75` from 3.5. Unit effects drop out because
/// `D~` sums to zero within a unit. The influence of a unit is `s = sum_t D~ u` with `u` the
/// fixed-effects residual: its noise part has variance `E[sum D~^2] = 0.3556` and its
/// misfit part (cohort-specific effects against one coefficient) `E[m^2] = (0 + .25 + .25) / 3
/// = 0.1667`, so the coefficient's standard deviation is `sqrt((0.3556 + 0.1667) / 0.3556^2 / n)
/// = 2.03 / sqrt(n)` for `n` units, at most `0.175` at the smallest grid size (`n = 135`). The
/// claim "the coefficient is more than 2.0 from 3.5" fails only when it falls below 1.5, which
/// is `0.75 / 0.175 = 4.3` standard deviations below its limit. A replicate succeeds when
/// `|twfe - 3.5| > 2`, and the floor is 0.99. A replicate without the diagnostic is a skip
/// and a miss.
#[doc = "antecedent-measurement-group 2627 grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rollout_two_way_fixed_effects_is_biased_for_the_simple_aggregate() {
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(840_000 + rep);
        let mut rng = CausalRng::from_seed(seed);
        let (data, units, periods, cohorts) = staggered(3 * grid_n(60), &mut rng);
        let spec =
            rollout_spec(RolloutDidEstimator::CallawaySantAnna, DidComparisonGroup::NotYetTreated);
        let query = rollout_query(units, periods, cohorts, spec)
            .with_resampling(DidResamplingScheme::ClusterMultiplier, 99);
        let study = Study::tabular(data).query(query).build().ok()?;
        let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
        let twfe = result.quasi_rollout()?.diagnostic("twfe_static_coefficient")?;
        Some((twfe - ROLLOUT_TRUTH).abs() > 2.0)
    });
    let mut tally =
        CoverageTally::new("rollout_two_way_fixed_effects_bias_exceeds_two::l99_gate", 0.99);
    for run in &runs {
        match run {
            // A biased replicate is scored as the covered 0.5 in the unit interval.
            Some(biased) => tally.record(Some((0.0, 1.0)), if *biased { 0.5 } else { 2.0 }),
            None => tally.skip(),
        }
    }
    tally.assert_at_least();
}
