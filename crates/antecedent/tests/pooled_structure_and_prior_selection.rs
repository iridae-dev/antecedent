//! A structure posterior pooled over completed tables is accepted with its provenance, and a
//! power-prior discount is selected from the study's own table.
//!
//! * The pooled accepted posterior is the engine's equal-weight mixture of the per-table
//!   posteriors, atom for atom, and a study built on it carries the search, its declared structure
//!   prior and the pooling over imputations in its contract exactly as a single compiled run's
//!   posterior does.
//! * The selection run by a study equals the selection run by hand on the same design and, on an
//!   intercept-only target with a known residual variance, the closed-form normal-normal
//!   empirical-Bayes selection (marginal likelihood of the target mean on the grid, the
//!   precision-weighted power-prior composition, and the conditional and uniform intervals), a
//!   discrepant source is discounted below a concordant one, and the selection is recorded in the
//!   assumptions of the result; with a diffuse prior the prior-regularized estimate for a weighted
//!   target equals the unregularized one.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    deprecated,
    reason = "these tests call the direct discovery functions the compiled route is compared with"
)]
#![allow(clippy::cast_possible_truncation, reason = "small graph node counts")]
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "integration test with a planted truth and a hand-composed reference"
)]
mod common;

use std::sync::Arc;

use antecedent::discovery::{
    BayesianDiscoverParams, EdgePriors, GraphPrior, discover_pooled_exact_dag_posterior,
};
use antecedent::inference::{
    AlphaCriterion, AlphaSelectionOptions, KernelFamily, LinearTarget, TransportKernel,
    select_linear_prior,
};
use antecedent::{
    AverageEffectQuery, DiscoverySpec, OutcomePriorSelection, RefuteSuite, Study,
    WeightedTargetDeclaration,
};
use antecedent_core::{Assumption, ExecutionContext, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::AipwAte;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_prob::{
    ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior, PriorSet, PriorSpec,
};
use common::measurement::{
    Construction, CoverageSide, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian,
    grid_n, grid_seed, map_replicates, n_sim, uniform,
};

const ROWS: usize = 2_000;
const TABLES: usize = 4;

fn v(raw: usize) -> VariableId {
    VariableId::from_raw(u32::try_from(raw).unwrap())
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn variables() -> Vec<VariableId> {
    vec![v(0), v(1), v(2)]
}

/// `z -> t -> y` and `z -> y`, with the effect of `t` equal to `1 + 0.5 z`.
fn table(seed: u64) -> TabularData {
    let mut normal = gaussian(seed);
    let mut next = uniform(seed, 1);
    let z: Vec<f64> = (0..ROWS).map(|_| normal()).collect();
    let t: Vec<f64> =
        z.iter().map(|&zi| f64::from(u8::from(next() < 1.0 / (1.0 + (-0.8 * zi).exp())))).collect();
    let y: Vec<f64> =
        (0..ROWS).map(|i| 0.5 * z[i] + t[i] * (1.0 + 0.5 * z[i]) + 0.5 * normal()).collect();
    TabularData::from_f64_columns([("z", z.as_slice()), ("t", t.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn tables() -> Vec<TabularData> {
    (0..TABLES as u64).map(|k| table(300 + k)).collect()
}

fn params() -> BayesianDiscoverParams {
    BayesianDiscoverParams {
        prior: GraphPrior::uniform()
            .with_edge_priors(EdgePriors::new(vec![(v(1), v(2), 0.5), (v(2), v(1), 0.02)])),
        ..BayesianDiscoverParams::default()
    }
}

fn dag(edges: &[(usize, usize)]) -> Dag {
    let mut dag = Dag::with_variables(3);
    for &(a, b) in edges {
        dag.insert_directed(DenseNodeId::from_raw(a as u32), DenseNodeId::from_raw(b as u32))
            .unwrap();
    }
    dag
}

// ---- pooled provenance --------------------------------------------------------------------

/// A structure posterior pooled over completed tables is the engine's equal-weight mixture atom for
/// atom and is accepted with the search, its declared structure prior, the pooling rule, the
/// imputation count and what produced the tables, whose digest changes with each.
#[test]
fn the_pooled_accepted_posterior_is_the_engine_mixture_with_its_provenance() {
    antecedent::evidence_unit!("capability", "graph_imputation.pooled_imputation_posterior");
    let tables = tables();
    let spec = DiscoverySpec::exact_dag_posterior(params());
    let accepted = spec
        .pooled_posterior(&tables, &variables(), Some("a measurement declaration"), &ctx())
        .unwrap();
    let engine =
        discover_pooled_exact_dag_posterior(&tables, &variables(), &params(), &ctx()).unwrap();
    assert_eq!(accepted.posterior().atoms().as_ref(), engine.atoms().as_ref());
    assert_eq!(accepted.posterior().weights().as_ref(), engine.weights().as_ref());
    // Independent of the pooling code: the mass of each pooled graph is the hand-computed mean
    // of its masses in the per-table exact posteriors (zero where a table does not carry it).
    let singles: Vec<_> = tables
        .iter()
        .map(|table| {
            antecedent::discovery::discover_exact_dag_posterior(
                table,
                &variables(),
                &params(),
                &ctx(),
            )
            .unwrap()
        })
        .collect();
    for (atom, weight) in
        accepted.posterior().atoms().iter().zip(accepted.posterior().weights().iter())
    {
        let mean = singles
            .iter()
            .map(|single| {
                single
                    .atoms()
                    .iter()
                    .zip(single.weights().iter())
                    .find(|(candidate, _)| *candidate == atom)
                    .map_or(0.0, |(_, w)| *w)
            })
            .sum::<f64>()
            / TABLES as f64;
        assert!((weight - mean).abs() < 1e-12, "{weight} vs {mean}");
    }

    let provenance = accepted.provenance();
    assert_eq!(&*provenance.method, "exact_dag_posterior");
    assert_eq!(provenance.review.as_ref(), "posterior");
    let prior = provenance.structure_prior.as_deref().expect("the declared structure prior");
    assert!(prior.contains("v1->v2:0.5"), "{prior}");
    let pooling = provenance.pooling.as_ref().expect("the pooling over imputations");
    assert_eq!(pooling.imputations, TABLES as u64);
    assert_eq!(&*pooling.source, "a measurement declaration");
    assert_eq!(&*pooling.method, "equal_weight_mixture_of_per_imputation_posteriors");

    // The identity changes with the pooling, the source and the tables, and is reproducible.
    let again = spec
        .pooled_posterior(&tables, &variables(), Some("a measurement declaration"), &ctx())
        .unwrap();
    assert_eq!(again.provenance().digest(), provenance.digest());
    let other_source =
        spec.pooled_posterior(&tables, &variables(), Some("another declaration"), &ctx()).unwrap();
    assert_ne!(other_source.provenance().digest(), provenance.digest());
    let fewer = spec
        .pooled_posterior(&tables[..2], &variables(), Some("a measurement declaration"), &ctx())
        .unwrap();
    assert_ne!(fewer.provenance().digest(), provenance.digest());
    let mut unpooled = provenance.clone();
    unpooled.pooling = None;
    assert_ne!(unpooled.digest(), provenance.digest());
    assert!(provenance.statement().contains("pooled over 4 imputations"));
}

#[test]
fn a_study_on_the_pooled_posterior_carries_the_provenance_like_a_compiled_one() {
    let tables = tables();
    let spec = DiscoverySpec::exact_dag_posterior(params());
    let accepted = spec.pooled_posterior(&tables, &variables(), None, &ctx()).unwrap();
    let digest = accepted.provenance().digest();
    let study = Study::tabular(tables[0].clone())
        .accepted_graph_posterior(accepted.clone())
        .refute(RefuteSuite::None)
        .query(AverageEffectQuery::binary_ate(v(1), v(2)))
        .build()
        .unwrap();
    let contract = study.prepare(&ctx()).unwrap().inspect().unwrap();
    let carried = contract.structure_provenance.as_ref().expect("the structure provenance");
    assert_eq!(carried.digest(), digest);
    assert_eq!(carried.pooling, accepted.provenance().pooling);
    // A study on the same atoms supplied by hand carries none.
    let plain = Study::tabular(tables[0].clone())
        .graph_posterior(accepted.posterior().clone())
        .refute(RefuteSuite::None)
        .query(AverageEffectQuery::binary_ate(v(1), v(2)))
        .build()
        .unwrap();
    assert!(plain.prepare(&ctx()).unwrap().inspect().unwrap().structure_provenance.is_none());
}

// ---- alpha selection in the study ---------------------------------------------------------

fn gaussian_prior(mean: Vec<f64>, variance: Vec<f64>) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(mean),
        variance: Arc::from(variance),
    }));
    prior
}

fn source(id: &str, mean: [f64; 2], variance: [f64; 2]) -> ExternalPriorSource {
    ExternalPriorSource {
        id: Arc::from(id),
        prior: gaussian_prior(mean.to_vec(), variance.to_vec()),
        weight: ExternalPriorWeight::power(1.0).unwrap(),
        ess: None,
    }
}

fn names() -> Vec<Arc<str>> {
    vec![Arc::from("intercept"), Arc::from("coef_z")]
}

fn selection(sources: Vec<ExternalPriorSource>) -> OutcomePriorSelection {
    OutcomePriorSelection::new(
        sources,
        gaussian_prior(vec![0.0; 2], vec![100.0; 2]),
        names(),
        AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes),
    )
    .unwrap()
}

/// The pooled regression of `y` on `(1, z)` has intercept about 0.5 and slope about 0.75.
fn concordant() -> ExternalPriorSource {
    source("concordant", [0.5, 0.75], [0.01, 0.01])
}

/// The power-prior discount a study selects on its own table equals the selection run by hand on
/// the same design, with the same composed prior and selection identity.
#[test]
fn the_study_selection_equals_the_selection_run_by_hand_on_the_same_design() {
    antecedent::evidence_unit!("capability", "associational.outcome_prior_alpha_selection");
    let data = table(77);
    let resolved = selection(vec![concordant()]).resolve_in(&data, v(2), &ctx()).unwrap();

    let z = data.float64_values(v(0)).unwrap();
    let y = data.float64_values(v(2)).unwrap();
    let design: Vec<f64> = z.iter().flat_map(|&zi| [1.0, zi]).collect();
    let mean_z = z.iter().sum::<f64>() / z.len() as f64;
    let (composed, report) = select_linear_prior(
        &[concordant()],
        &gaussian_prior(vec![0.0; 2], vec![100.0; 2]),
        LinearTarget { x: &design, y: &y, n_rows: z.len(), n_cols: 2, functional: &[1.0, mean_z] },
        &AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes),
    )
    .unwrap();
    assert_eq!(resolved.report, report);
    assert_eq!(resolved.report.provenance_id(), report.provenance_id());
    assert_eq!(resolved.composed.prior, composed.prior);
    assert_eq!(resolved.composed.coefficient_names.as_deref().map(<[_]>::len), Some(2));

    closed_form_selection_on_a_known_variance_intercept();
}

/// The study's empirical-Bayes selection against the normal-normal closed form.
///
/// Target `y_i = mu + e_i`, `e_i ~ N(0, 1)` known, 50 rows with mean exactly 1. Baseline
/// `mu ~ N(0, 1e4)`; one source `N(1.3, 0.04)` raised to the power `alpha`, so the composed prior
/// has precision `1e-4 + alpha / 0.04` and the precision-weighted mean. Given `alpha` the target
/// mean is `N(m_alpha, v_alpha + 1 / n)` and the rest of the likelihood does not involve `alpha`,
/// so type-II maximum likelihood over the grid `0, 0.05, ..., 1` maximizes
/// `log N(ybar; m_alpha, v_alpha + 1 / n)`. At the selected `alpha` the posterior of `mu` is normal
/// with precision `1 / v + n` and the precision-weighted mean; the conditional interval is its
/// equal-tailed 95% interval, and the reported (uniform) interval is the `alpha = 0` interval
/// widened to contain that estimate. Every quantity is derived here from those definitions.
fn closed_form_selection_on_a_known_variance_intercept() {
    const N: usize = 50;
    const Z975: f64 = 1.959_963_984_540_054;
    let (ybar, source_mean, source_variance, base_mean, base_variance) =
        (1.0, 1.3, 0.04, 0.0, 1.0e4);
    // Deviations of +-0.5 around the mean: their sum is exactly zero at an even row count.
    let y: Vec<f64> = (0..N).map(|i| ybar + if i % 2 == 0 { 0.5 } else { -0.5 }).collect();
    let data = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    let mut baseline = gaussian_prior(vec![base_mean], vec![base_variance]);
    baseline.push(PriorSpec::KnownResidualVariance(1.0));
    let source = ExternalPriorSource {
        id: Arc::from("closed_form_source"),
        prior: gaussian_prior(vec![source_mean], vec![source_variance]),
        weight: ExternalPriorWeight::power(1.0).unwrap(),
        ess: None,
    };
    let resolve = |options| {
        OutcomePriorSelection::new(
            vec![source.clone()],
            baseline.clone(),
            vec![Arc::from("intercept")],
            options,
        )
        .unwrap()
        .resolve_in(&data, v(0), &ctx())
    };
    let defaults = AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes);
    let resolved = resolve(defaults.clone()).unwrap();

    let n = N as f64;
    let composed = |alpha: f64| {
        let precision = 1.0 / base_variance + alpha / source_variance;
        (
            (base_mean / base_variance + alpha * source_mean / source_variance) / precision,
            1.0 / precision,
        )
    };
    let score = |alpha: f64| {
        let (mean, variance) = composed(alpha);
        let total = variance + 1.0 / n;
        -0.5 * (2.0 * std::f64::consts::PI * total).ln() - (ybar - mean).powi(2) / (2.0 * total)
    };
    // Keep the experiment fixed while changing the admissible choices.
    for grid in [vec![0.0, 0.25, 1.0], vec![0.0, 0.5, 1.0], vec![0.0, 0.25, 0.5, 0.75, 1.0]] {
        let expected = *grid.iter().max_by(|a, b| score(**a).total_cmp(&score(**b))).unwrap();
        let actual = resolve(AlphaSelectionOptions { grid: grid.clone(), ..defaults.clone() })
            .unwrap()
            .report;
        assert_eq!(actual.selected_alpha.to_bits(), expected.to_bits(), "alpha_grid_selection");
        assert_eq!(
            actual.sensitivity.iter().map(|row| row.alpha).collect::<Vec<_>>(),
            grid,
            "alpha_grid_positions"
        );
        assert_eq!(actual.sensitivity[actual.selected_index].alpha.to_bits(), expected.to_bits());
    }
    for grid in [vec![0.0, 0.5, 0.25, 1.0], vec![0.0, 0.5, 0.5, 1.0]] {
        let error = resolve(AlphaSelectionOptions { grid, ..defaults.clone() });
        assert!(
            matches!(error, Err(antecedent::CausalError::Rejected(ref failure))
            if matches!(failure.cause(), antecedent::error::CompileCause::Probability(
                antecedent_prob::ProbError::InvalidPrior { message: "alpha grid must be strictly increasing and inside [0, 1]" }
            ))),
            "alpha_grid_admission: {error:?}"
        );
    }
    let mut scored: Vec<(f64, f64)> =
        (0..=20).map(|i| f64::from(i) / 20.0).map(|alpha| (score(alpha), alpha)).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    // The best grid point wins by far more than any tie rule or rounding could decide.
    assert!(scored[0].0 - scored[1].0 > 1e-5, "{scored:?}");
    let alpha = scored[0].1;
    assert_eq!(alpha.to_bits(), 0.55_f64.to_bits(), "the closed form selects 0.55 on this design");
    let report = &resolved.report;
    assert_eq!(report.selected_alpha.to_bits(), alpha.to_bits());
    let (prior_mean, prior_variance) = composed(alpha);
    let gaussian = resolved.composed.prior.gaussian_coefficients().expect("a Gaussian prior");
    assert!((gaussian.mean[0] - prior_mean).abs() < 1e-12, "{} vs {prior_mean}", gaussian.mean[0]);
    assert!(
        (gaussian.variance[0] - prior_variance).abs() < 1e-12 * prior_variance,
        "{} vs {prior_variance}",
        gaussian.variance[0]
    );
    let posterior = |mean: f64, variance: f64| {
        let precision = 1.0 / variance + n;
        let centre = (mean / variance + n * ybar) / precision;
        let half = Z975 / precision.sqrt();
        (centre, (centre - half, centre + half))
    };
    let (estimate, conditional) = posterior(prior_mean, prior_variance);
    let (_, target_only) = posterior(base_mean, base_variance);
    let uniform = (target_only.0.min(estimate), target_only.1.max(estimate));
    let near = |got: f64, want: f64, what: &str| {
        assert!((got - want).abs() < 1e-9, "{what}: {got} vs {want}");
    };
    near(report.estimate, estimate, "estimate");
    near(report.conditional_interval.0, conditional.0, "conditional lower");
    near(report.conditional_interval.1, conditional.1, "conditional upper");
    near(report.uniform_interval.0, uniform.0, "uniform lower");
    near(report.uniform_interval.1, uniform.1, "uniform upper");
    assert_eq!(report.discrepancy_bound, None);
    near(report.interval.0, uniform.0, "reported lower");
    near(report.interval.1, uniform.1, "reported upper");
    assert_eq!(report.level.to_bits(), 0.95_f64.to_bits());
}

fn measure_outcome_alpha_selection(
    test: &'static str,
    design: &'static str,
    interval: &'static str,
    product: &'static str,
    discrepancy_se: f64,
    bound_se: Option<f64>,
) {
    let rows = grid_n(128);
    let truth = 1.0;
    let outcome_se = 1.0 / (rows as f64).sqrt();
    let mut baseline = gaussian_prior(vec![0.0], vec![1.0e4]);
    baseline.push(PriorSpec::KnownResidualVariance(1.0));
    let source = ExternalPriorSource {
        id: Arc::from("displaced_source"),
        prior: gaussian_prior(vec![truth + discrepancy_se * outcome_se], vec![outcome_se.powi(2)]),
        weight: ExternalPriorWeight::power(1.0).unwrap(),
        ess: None,
    };
    let mut options = AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes);
    options.discrepancy_bound = bound_se.map(|bound| bound * outcome_se);
    let selection =
        OutcomePriorSelection::new(vec![source], baseline, vec![Arc::from("intercept")], options)
            .unwrap();
    let mut construction = Construction {
        query: "PowerPriorSelection".into(),
        graph_class: "none".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: "outcome_prior_selection".into(),
        interval_method: interval.into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "conjugate_normal".into(),
        functional: product.into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    };
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: design, interval }, REPORTED_LEVEL)
            .measures("capability", "associational.outcome_prior_alpha_selection");
    let scope = ScopeFacts {
        row_count: rows as u64,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for resolved in map_replicates(n_sim(), |rep| {
        let mut normal = gaussian(grid_seed(0xA120_1700 + rep));
        let y = (0..rows).map(|_| truth + normal()).collect::<Vec<_>>();
        let table = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
        selection.resolve_in(&table, v(0), &ctx())
    }) {
        let resolved = resolved.expect("the exact outcome selection completed");
        assert_eq!(resolved.report.level.to_bits(), REPORTED_LEVEL.to_bits());
        let (lower, upper) = resolved.report.interval;
        construction.unit = resolved
            .publication_unit()
            .map(|unit| format!("{}\t{}", unit.kind(), unit.record_id()));
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record(Some((lower, upper)), truth);
    }
    tally.assert_one_sided(CoverageSide::Lower, design);
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 1854 grid"]
#[doc = "antecedent-measurement-assay capability:associational.outcome_prior_alpha_selection prior.outcome_alpha_selection.uniform_interval cov.power_prior_selection.none.bayesian.alpha_selected_uniform.l95.outcome_prior_selection_uniform_interval_l95.v2_validation_not_applicable"]
fn outcome_prior_selection_uniform_interval_l95() {
    measure_outcome_alpha_selection(
        "outcome_prior_selection_uniform_interval_l95",
        "normal_mean_1_source_displaced_4_se",
        "alpha_selected_uniform",
        "prior.outcome_alpha_selection.uniform_interval",
        4.0,
        None,
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 1855 grid"]
#[doc = "antecedent-measurement-assay capability:associational.outcome_prior_alpha_selection prior.outcome_alpha_selection.bias_aware_interval cov.power_prior_selection.none.bayesian.alpha_selected_bias_aware.l95.outcome_prior_selection_bias_aware_interval_l95.v2_validation_not_applicable"]
fn outcome_prior_selection_bias_aware_interval_l95() {
    measure_outcome_alpha_selection(
        "outcome_prior_selection_bias_aware_interval_l95",
        "normal_mean_1_source_displaced_half_se",
        "alpha_selected_bias_aware",
        "prior.outcome_alpha_selection.bias_aware_interval",
        0.5,
        Some(1.0),
    );
}

fn target() -> WeightedTargetDeclaration {
    WeightedTargetDeclaration::kernel(
        TransportKernel::new(KernelFamily::Gaussian, 0.8).unwrap(),
        vec![v(0)],
        vec![0.3],
        None,
    )
    .unwrap()
}

fn effect(study: &Study) -> (f64, Vec<String>) {
    let result = study.run(&ctx()).unwrap();
    let effect = result.estimate().as_effect().unwrap();
    let ids = effect
        .provenance
        .assumptions
        .entries
        .iter()
        .filter_map(|record| match &record.assumption {
            Assumption::PriorRestriction(declared) => Some(declared.id.to_string()),
            _ => None,
        })
        .collect();
    (effect.ate, ids)
}

/// A prior-regularized cross-fitted AIPW estimate for a kernel-weighted target equals the
/// unregularized one when the sources are diffuse, and the selected discount is recorded in the
/// assumptions of the result.
#[test]
fn the_selection_is_recorded_and_a_diffuse_prior_leaves_the_weighted_estimate_unchanged() {
    let data = table(79);
    let build = || {
        Study::tabular(data.clone())
            .graph(dag(&[(0, 1), (0, 2), (1, 2)]))
            .refute(RefuteSuite::None)
            .weighted_target(target())
            .query(AverageEffectQuery::binary_ate(v(1), v(2)))
    };
    let (plain, plain_ids) =
        effect(&build().estimator(AipwAte::new().with_bootstrap_replicates(0)).build().unwrap());
    assert!(plain_ids.iter().all(|id| !id.starts_with("power_prior_alpha_selected")));
    // The weighted target is the Gaussian kernel `exp(-(z - 0.3)^2 / (2 * 0.8^2))` over
    // `z ~ N(0, 1)`: a normal with mean `0.3 / 0.64 / (1 + 1 / 0.64)`, so the planted effect
    // `1 + 0.5 z` averages to `1 + 0.5 * 0.182927 = 1.091463`. The doubly robust estimate on
    // 2,000 rows (correct logistic propensity) has a standard error of about 0.03; 0.15 is five.
    let weighted_truth = 1.0 + 0.5 * (0.3 / 0.64) / (1.0 + 1.0 / 0.64);
    assert!(
        (plain - weighted_truth).abs() < 0.15,
        "the weighted estimate {plain} against the closed form {weighted_truth}"
    );

    // Sources so diffuse that any discount leaves the regression where the data put it.
    let diffuse = selection(vec![
        source("diffuse-a", [0.0, 0.0], [1e12, 1e12]),
        source("diffuse-b", [1.0, 1.0], [1e12, 1e12]),
    ]);
    let (regularized, ids) = effect(
        &build()
            .estimator(AipwAte::new().with_bootstrap_replicates(0))
            .outcome_prior_selection(diffuse)
            .build()
            .unwrap(),
    );
    assert!(
        ids.iter().any(|id| id.starts_with("power_prior_alpha_selected:criterion=empirical_bayes")),
        "{ids:?}"
    );
    assert!(ids.iter().any(|id| id == antecedent_estimate::OUTCOME_PRIOR_ASSUMPTION_ID), "{ids:?}");
    assert!(
        (regularized - plain).abs() < 1e-3,
        "the diffuse-prior estimate {regularized} against the unregularized {plain}"
    );
    assert_eq!(antecedent::data::TableView::row_count(&data), ROWS);
}
