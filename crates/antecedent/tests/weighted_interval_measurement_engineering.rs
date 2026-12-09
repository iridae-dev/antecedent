//! Engineering tests of the surface `weighted_interval_measurement.rs` covers. `weighted_interval_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::{PanelDidQuery, Study};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalRng, ExecutionContext, StreamDomain, TargetPopulation,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::{
    AipwAte, AipwWorkspace, AnalyticSeKind, ClusterDml, DistanceMatching, DmlAte, DrLearner,
    EffectEstimate, EstimationWorkspace, GlmAdjustmentAte, GlmAdjustmentWorkspace,
    LinearAdjustmentAte, OverlapPolicy, PropensityEstimationWorkspace, PropensityMatching,
    PropensityStratification, PropensityWeighting, SamplingWeights,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::{sigmoid, standard_normal};
use antecedent_stats::GlmFamily;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, Z95, validation_seed,
};

const INTERVAL: &str = "analytic_se";
const T: VariableId = VariableId::from_raw(0);
const Y: VariableId = VariableId::from_raw(1);
const Z: VariableId = VariableId::from_raw(2);
/// Population units per cluster of the clustered designs (about eight are sampled).
const CLUSTER_POPULATION: usize = 32;

/// Population subjects per cluster of the panel design (about four are sampled).
const PANEL_CLUSTER_POPULATION: usize = 16;

/// Sampled units with their inverse-inclusion-probability weights and cluster labels.
struct Sample {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
    cluster: Vec<u32>,
}

/// How the outcome depends on the treatment.
#[derive(Clone, Copy)]
enum Effect {
    /// `Y = z + T + noise`, noise scale rising in `|z|`: a correctly specified linear model.
    Constant,
    /// `Y = z + (1 + z/2) T + noise`: the population average effect differs from the sampled one.
    Heterogeneous,
}

/// One super-population unit: its covariate, treatment, outcome and inclusion probability. The
/// covariate carries half of its cluster's `shock`, which also enters the outcome.
fn population_unit(rng: &mut CausalRng, shock: f64, effect: Effect) -> (f64, f64, f64, f64) {
    let z = standard_normal(rng) + 0.5 * shock;
    let t = f64::from(rng.next_f64() < sigmoid(-0.3 + 0.8 * z));
    let noise = standard_normal(rng);
    let y = match effect {
        Effect::Constant => z + t + shock + (0.5 + 0.5 * z.abs()) * noise,
        Effect::Heterogeneous => z + (1.0 + 0.5 * z) * t + shock + 0.7 * noise,
    };
    (z, t, y, sigmoid(-1.4 + z))
}

/// Draw `n` sampled units by Poisson sampling from the super-population. With `clustered`, the
/// population is made of clusters of [`CLUSTER_POPULATION`] units sharing a cluster effect on
/// the covariate and the outcome, and each unit of a cluster is included independently, so a
/// cluster's sampled size varies with its effect and the weights represent the population the
/// effect and the truth are defined on. (Stopping each cluster after a fixed number of
/// inclusions would give a cluster with a low inclusion rate more population units than one
/// with a high rate, which tilts the weighted population away from the one the truth speaks
/// for.) The final cluster is cut at `n` rows.
fn sample(n: usize, seed: u64, effect: Effect, clustered: bool) -> Sample {
    let mut rng = ExecutionContext::for_tests(validation_seed(seed))
        .rng
        .stream_for(StreamDomain::Test, 0x5A01);
    let mut out = Sample { t: vec![], y: vec![], z: vec![], w: vec![], cluster: vec![] };
    let mut group = 0_u32;
    while out.t.len() < n {
        let (shock, units) =
            if clustered { (standard_normal(&mut rng), CLUSTER_POPULATION) } else { (0.0, 1) };
        for _ in 0..units {
            let (z, t, y, inclusion) = population_unit(&mut rng, shock, effect);
            if rng.next_f64() < inclusion {
                out.t.push(t);
                out.y.push(y);
                out.z.push(z);
                out.w.push(1.0 / inclusion);
                out.cluster.push(group);
            }
        }
        group += 1;
    }
    for column in [&mut out.t, &mut out.y, &mut out.z, &mut out.w] {
        column.truncate(n);
    }
    out.cluster.truncate(n);
    out
}

fn table(sample: &Sample) -> Option<(TabularData, IdentifiedEstimand)> {
    let data = TabularData::from_f64_columns([
        ("t", sample.t.as_slice()),
        ("y", sample.y.as_slice()),
        ("z", sample.z.as_slice()),
    ])
    .ok()?;
    let estimand =
        IdentifiedEstimand::backdoor("backdoor.adjustment", Arc::from([Z]), ExprId::from_raw(0));
    Some((data, estimand))
}

fn query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(T, Y)
}

fn no_clip() -> OverlapPolicy {
    OverlapPolicy::RequireDiagnostics { clip: None, trim: None }
}

/// The scored interval `effect ± z_{0.975} · se`, or `None` when the fit has no usable SE.
fn interval(effect: &EffectEstimate) -> Option<(f64, f64)> {
    let se = effect.se_analytic();
    (effect.ate.is_finite() && se.is_finite() && se > 0.0)
        .then_some((effect.ate - Z95 * se, effect.ate + Z95 * se))
}

fn scored_cluster_reference_for_protocol(
    fit: Option<EffectEstimate>,
    rows: usize,
    protocol: u32,
) -> Option<((f64, f64), u64)> {
    if protocol == 1 {
        return scored(fit, rows);
    }
    let fit = fit?;
    let df = fit.uncertainty.analytic.reference_df?;
    let critical = antecedent_stats::student_t_ppf(f64::midpoint(1.0, REPORTED_LEVEL), df);
    let se = fit.se_analytic();
    (df.is_finite()
        && df > 0.0
        && critical.is_finite()
        && se.is_finite()
        && se > 0.0
        && fit.ate.is_finite())
    .then_some(((fit.ate - critical * se, fit.ate + critical * se), rows as u64))
}

fn cluster_reference_construction_for_protocol(estimator: &str, protocol: u32) -> Construction {
    if protocol == 1 {
        return construction(estimator, "cluster", "cluster", "AverageEffect");
    }
    let mut basis = construction_for(
        estimator,
        "cluster",
        "cluster",
        "AverageEffect",
        "all_observed.mean+reference=cluster_df",
    );
    basis.interval_method = "student_analytic".into();
    basis
}

fn linear(sample: &Sample, cluster: bool) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let mut estimator = LinearAdjustmentAte::new()
        .with_bootstrap_replicates(0)
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    if cluster {
        estimator = estimator
            .with_se_kind(AnalyticSeKind::Cluster)
            .with_source_cluster_ids(sample.cluster.clone());
    } else {
        estimator = estimator.with_se_kind(AnalyticSeKind::Hc1);
    }
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut EstimationWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

fn weighting(sample: &Sample, cluster: bool) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let mut estimator = PropensityWeighting::new()
        .with_bootstrap_replicates(0)
        .with_covariate_balance(true)
        .with_overlap(no_clip())
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    if cluster {
        estimator = estimator.with_source_cluster_ids(sample.cluster.clone());
    }
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

fn stratification(sample: &Sample) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator = PropensityStratification::new()
        .with_bootstrap_replicates(0)
        .with_overlap(no_clip())
        .with_n_strata(10)
        .with_regression_adjustment(true)
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

fn matching(sample: &Sample) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator = PropensityMatching::new()
        .with_population_variance(true)
        .with_overlap(no_clip())
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

fn aipw(sample: &Sample) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator = AipwAte::new()
        .with_bootstrap_replicates(0)
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut AipwWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

fn glm(sample: &Sample, family: GlmFamily) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator = GlmAdjustmentAte::new()
        .with_bootstrap_replicates(0)
        .with_family(family)
        .with_se_kind(AnalyticSeKind::Hc1)
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut GlmAdjustmentWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

fn distance_matching(sample: &Sample) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator = DistanceMatching::new()
        .with_population_variance(true)
        .with_overlap(no_clip())
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

fn dml(sample: &Sample, partially_linear: bool) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let mut estimator =
        DmlAte::new().with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    if partially_linear {
        estimator = estimator.with_score(antecedent_estimate::DmlScore::PartiallyLinear);
    }
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator.fit_kernel(&prepared, &ExecutionContext::for_tests(1), AssumptionSet::new()).ok()
}

fn dr_learner(sample: &Sample) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator =
        DrLearner::new().with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator.fit_kernel(&prepared, &ExecutionContext::for_tests(1), AssumptionSet::new()).ok()
}

/// AIPW on the in-sample route: a treated or untreated target, or a trimmed ATE.
fn aipw_in_sample(
    sample: &Sample,
    target: TargetPopulation,
    overlap: OverlapPolicy,
) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator = AipwAte::new()
        .with_bootstrap_replicates(0)
        .with_overlap(overlap)
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?);
    let prepared =
        estimator.prepare(&data, &estimand, &query().with_target_population(target)).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut AipwWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

/// Cross-fitted AIPW with whole-cluster folds and the weighted cluster sandwich.
fn aipw_cluster_dml(sample: &Sample) -> Option<EffectEstimate> {
    let (data, estimand) = table(sample)?;
    let estimator = AipwAte::new()
        .with_bootstrap_replicates(0)
        .with_sampling_weights(SamplingWeights::new(sample.w.clone()).ok()?)
        .with_cluster_dml(ClusterDml::new(20).ok()?)
        .with_source_cluster_ids(sample.cluster.clone());
    let prepared = estimator.prepare(&data, &estimand, &query()).ok()?;
    estimator
        .fit_kernel(
            &prepared,
            &mut AipwWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()
}

/// Bernoulli-randomized trial on sampled units: assignment is independent of everything with
/// probability one half, so the weights are the only thing separating the sample from the
/// population.
fn randomized(sample: &Sample, seed: u64) -> Option<((f64, f64), u64)> {
    let mut rng = ExecutionContext::for_tests(validation_seed(seed))
        .rng
        .stream_for(StreamDomain::Test, 0x5A02);
    let n = sample.t.len();
    let assigned: Vec<bool> = (0..n).map(|_| rng.next_f64() < 0.5).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| {
            let z = sample.z[i];
            z + if assigned[i] { 1.0 + 0.5 * z } else { 0.0 } + 0.7 * standard_normal(&mut rng)
        })
        .collect();
    let fit = antecedent_estimate::randomized_neyman::weighted_itt(
        &outcome,
        &assigned,
        &vec![0.5; n],
        &sample.w,
    )?;
    let radius = Z95 * fit.variance.sqrt();
    Some(((fit.effect - radius, fit.effect + radius), n as u64))
}

/// Two-period panel: cluster-level treatment, a baseline effect of `z`, and a post-period change
/// that carries the heterogeneous effect. Each cluster holds [`PANEL_CLUSTER_POPULATION`]
/// population subjects, each included independently, so the weights represent a fixed
/// population and the truth is its effect (a fixed number of inclusions per cluster would give
/// low-inclusion clusters more population subjects).
fn panel(clusters_per_arm: usize, seed: u64) -> Option<((f64, f64), u64)> {
    let mut rng = ExecutionContext::for_tests(validation_seed(seed))
        .rng
        .stream_for(StreamDomain::Test, 0x5A03);
    let (mut subjects, mut clusters, mut treated, mut post) = (vec![], vec![], vec![], vec![]);
    let (mut outcome, mut weights) = (vec![], vec![]);
    let mut subject = 0_usize;
    for cluster in 0..2 * clusters_per_arm {
        let active = cluster >= clusters_per_arm;
        let shock = 0.6 * standard_normal(&mut rng);
        for _ in 0..PANEL_CLUSTER_POPULATION {
            let z = standard_normal(&mut rng) + 0.5 * shock;
            let inclusion = sigmoid(-1.4 + z);
            if rng.next_f64() >= inclusion {
                continue;
            }
            let weight = 1.0 / inclusion;
            let baseline = z + 0.5 * standard_normal(&mut rng);
            let effect = if active { 1.0 + 0.5 * z } else { 0.0 };
            let change = 0.3 + effect + shock + 0.5 * standard_normal(&mut rng);
            for (after, value) in [(false, baseline), (true, baseline + change)] {
                subjects.push(Arc::<str>::from(format!("s{subject}")));
                clusters.push(Arc::<str>::from(format!("c{cluster}")));
                treated.push(active);
                post.push(after);
                outcome.push(value);
                weights.push(weight);
            }
            subject += 1;
        }
    }
    let n = outcome.len();
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())])
        .ok()?
        .with_weights(Arc::from(weights))
        .ok()?;
    let query = PanelDidQuery::new(VariableId::from_raw(0), treated, post, subjects, clusters);
    let result = Study::tabular(data)
        .query(query)
        .build()
        .ok()?
        .run(&ExecutionContext::for_tests(validation_seed(seed)))
        .ok()?;
    let fit = result.panel_did()?;
    let radius = Z95 * fit.standard_error;
    Some(((fit.effect - radius, fit.effect + radius), n as u64))
}

fn construction(estimator: &str, se_kind: &str, dependence: &str, query: &str) -> Construction {
    construction_for(estimator, se_kind, dependence, query, "all_observed.mean")
}

/// [`construction`] for a functional other than the average over all rows: `functional` is the
/// unweighted label (population, outcome functional and any overlap policy), to which the
/// sampling-weights suffix is added.
fn construction_for(
    estimator: &str,
    se_kind: &str,
    dependence: &str,
    query: &str,
    functional: &str,
) -> Construction {
    Construction {
        query: query.into(),
        graph_class: if query == "AverageEffect" { "Dag" } else { "RandomizedTrial" }.into(),
        structure: if query == "AverageEffect" { "fixed" } else { "design" }.into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: estimator.into(),
        interval_method: INTERVAL.into(),
        se_kind: se_kind.into(),
        dependence: dependence.into(),
        posterior: String::new(),
        functional: format!("{functional}+{}", antecedent::estimator_spec::SAMPLING_WEIGHTS_LABEL),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

/// Preserve collected raw-construction records when a gate measures its declared upgrade.
fn analytic_tally(test: &'static str, dgp: &'static str, basis: &Construction) -> CoverageTally {
    let interval = match basis.interval_method.as_str() {
        "student_analytic" => "student_analytic",
        _ => INTERVAL,
    };
    let tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL);
    if basis.functional.contains("matching=population_linear") {
        tally.labelled("population_linear")
    } else if basis.functional.contains("stratification=regression_linear_hc3") {
        tally.labelled("regression_linear_hc3")
    } else {
        tally
    }
}

#[test]
fn upgraded_weighted_constructions_preserve_legacy_record_identity() {
    for (estimator, test, functional, suffix) in [
        (
            "propensity.matching",
            "weighted_matching_interval",
            "all_observed.mean+matching=population_linear",
            "population_linear",
        ),
        (
            "distance.matching",
            "weighted_distance_matching_interval",
            "all_observed.mean+matching=population_linear",
            "population_linear",
        ),
        (
            "propensity.stratification",
            "weighted_stratification_interval",
            "all_observed.mean+stratification=regression_linear_hc3",
            "regression_linear_hc3",
        ),
    ] {
        let raw = construction(estimator, "homoskedastic", "iid", "AverageEffect");
        let upgraded =
            construction_for(estimator, "homoskedastic", "iid", "AverageEffect", functional);
        let mut old = analytic_tally(test, "identity_probe", &raw);
        let mut new = analytic_tally(test, "identity_probe", &upgraded);
        let facts = ScopeFacts {
            row_count: 1200,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        };
        old.bind(&raw, facts);
        new.bind(&upgraded, facts);
        let old_id = old.record_id().unwrap();
        let new_id = new.record_id().unwrap();
        assert_ne!(old_id, new_id, "an upgraded method must preserve the collected raw record");
        assert_eq!(new_id, format!("{old_id}.{suffix}"));
    }
    let mut basis = construction_for(
        "propensity.weighting",
        "",
        "iid",
        "AverageEffect",
        "all_observed.mean+weighting=balanced_linear_hc3",
    );
    let mut ids = Vec::new();
    for method in ["balanced_population_score", "balanced_population_linear_score"] {
        basis.interval_method = method.into();
        let mut tally = CoverageTally::for_record(
            RecordKey {
                test: "weighted_ipw_hajek_interval",
                dgp: "identity_probe",
                interval: method,
            },
            REPORTED_LEVEL,
        );
        tally.bind_validation(
            &basis,
            ScopeFacts {
                row_count: 1200,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        ids.push(tally.record_id().unwrap());
    }
    assert_ne!(ids[0], ids[1], "the new model variance must preserve old Satterthwaite records");
}

#[test]
fn cluster_scoring_uses_the_published_student_reference_and_preserves_normal_evidence() {
    let mut fit = EffectEstimate::new(2.0, 0.5, AssumptionSet::new(), no_clip());
    fit.uncertainty.analytic.reference_df = Some(4.0);
    let normal = interval(&fit).unwrap();
    let student = scored_cluster_reference_for_protocol(Some(fit), 17, 2).unwrap();
    let critical = antecedent_stats::student_t_ppf(0.975, 4.0);
    assert_eq!(student.1, 17);
    assert!((student.0.0 - (2.0 - critical * 0.5)).abs() < 1e-12);
    assert!(student.0.0 < normal.0 && student.0.1 > normal.1);
    let raw = construction("aipw", "cluster", "cluster", "AverageEffect");
    let upgraded = cluster_reference_construction_for_protocol("aipw", 2);
    let mut ids = Vec::new();
    for basis in [raw, upgraded] {
        let mut tally =
            analytic_tally("weighted_aipw_cluster_dml_interval", "identity_probe", &basis);
        tally.bind_validation(
            &basis,
            ScopeFacts {
                row_count: 1200,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        ids.push(tally.record_id().unwrap());
    }
    assert_ne!(ids[0], ids[1]);
}

fn scored(fit: Option<EffectEstimate>, rows: usize) -> Option<((f64, f64), u64)> {
    Some((interval(&fit?)?, rows as u64))
}

/// Every scored interval is finite and ordered, and the sampling weights enter the fit.
///
/// Whether the centres land near the population effect and the intervals hold it is a
/// statistical claim about these estimators under informative sampling. It is measured by
/// repeated sampling in `weighted_interval_measurement.rs`, one group per route
/// (`weighted_linear_adjustment_hc1_interval`, `weighted_linear_adjustment_cluster_interval`,
/// `weighted_ipw_hajek_interval`, `weighted_ipw_hajek_cluster_interval`,
/// `weighted_aipw_interval`, `weighted_stratification_interval`, `weighted_matching_interval`,
/// `weighted_randomized_itt_interval`, `weighted_distance_matching_interval`,
/// `weighted_dml_aipw_interval`, `weighted_dr_learner_interval`,
/// `weighted_glm_gaussian_interval`, `weighted_aipw_att_interval`,
/// `weighted_aipw_trimmed_interval`, `weighted_aipw_cluster_dml_interval` and
/// `weighted_panel_did_interval`), not read off these fixed seeds.
#[test]
fn the_scored_intervals_are_ordered_and_the_weights_enter_the_fit() {
    let heterogeneous = sample(3_000, 91_001, Effect::Heterogeneous, false);
    let constant = sample(3_000, 91_002, Effect::Constant, false);
    let clustered = sample(3_000, 91_003, Effect::Heterogeneous, true);
    let fits = [
        scored(linear(&constant, false), 3_000),
        scored(linear(&clustered, true), 3_000),
        scored(weighting(&heterogeneous, false), 3_000),
        scored(weighting(&clustered, true), 3_000),
        scored(aipw(&heterogeneous), 3_000),
        scored(stratification(&heterogeneous), 3_000),
        scored(matching(&heterogeneous), 3_000),
        randomized(&heterogeneous, 91_004),
        scored(distance_matching(&heterogeneous), 3_000),
        scored(dml(&heterogeneous, false), 3_000),
        scored(dr_learner(&heterogeneous), 3_000),
        scored(glm(&constant, GlmFamily::GaussianIdentity), 3_000),
        scored(aipw_in_sample(&constant, TargetPopulation::Treated, no_clip()), 3_000),
        scored(
            aipw_in_sample(
                &constant,
                TargetPopulation::AllObserved,
                OverlapPolicy::RequireDiagnostics { clip: None, trim: Some(0.05) },
            ),
            3_000,
        ),
        scored(aipw_cluster_dml(&clustered), 3_000),
    ];
    for fit in fits {
        let ((lo, hi), _) = fit.expect("a weighted fit");
        assert!(lo.is_finite() && hi.is_finite() && lo < hi);
    }
    let ((lo, hi), rows) = panel(40, 91_005).expect("a weighted panel fit");
    assert!(rows > 320 && rows % 2 == 0);
    assert!(lo.is_finite() && hi.is_finite() && lo < hi);

    // The same rows with unit weights: the weights are read, so the fits differ.
    let unweighted = Sample {
        t: heterogeneous.t.clone(),
        y: heterogeneous.y.clone(),
        z: heterogeneous.z.clone(),
        w: vec![1.0; heterogeneous.w.len()],
        cluster: heterogeneous.cluster.clone(),
    };
    for (weighted, plain) in [
        (linear(&heterogeneous, false), linear(&unweighted, false)),
        (weighting(&heterogeneous, false), weighting(&unweighted, false)),
        (aipw(&heterogeneous), aipw(&unweighted)),
    ] {
        let (weighted, plain) = (weighted.expect("a weighted fit"), plain.expect("a unit fit"));
        assert!(weighted.ate.is_finite() && plain.ate.is_finite());
        assert_ne!(weighted.ate.to_bits(), plain.ate.to_bits(), "the weights are ignored");
    }
}

#[test]
fn historical_cluster_protocol_replays_the_raw_normal_interval_and_original_identity() {
    let mut fit = EffectEstimate::new(2.0, 0.5, AssumptionSet::new(), no_clip());
    fit.uncertainty.analytic.reference_df = Some(4.0);
    // The exact constant used by the historical producer, independently of dispatch.
    let historical_critical = 1.959_963_984_540_054_f64;
    let expected = (2.0 - historical_critical * 0.5, 2.0 + historical_critical * 0.5);
    let replay = scored_cluster_reference_for_protocol(Some(fit), 17, 1).unwrap();
    assert_eq!(replay.0.0.to_bits(), expected.0.to_bits());
    assert_eq!(replay.0.1.to_bits(), expected.1.to_bits());
    assert_eq!(replay.1, 17);
    for estimator in ["aipw", "dml", "dr.learner"] {
        let original = construction(estimator, "cluster", "cluster", "AverageEffect");
        let replay = cluster_reference_construction_for_protocol(estimator, 1);
        assert_eq!(replay.functional, original.functional);
        assert_eq!(replay.interval_method, original.interval_method);
        assert_eq!(replay.estimator, original.estimator);
        assert_eq!(replay.se_kind, original.se_kind);
        let current = cluster_reference_construction_for_protocol(estimator, 2);
        assert_ne!(replay.functional, current.functional);
        assert_ne!(replay.interval_method, current.interval_method);
    }
}
