//! Twin equality of the target-native check kernels and the compiled refuters that run them.
//!
//! The deprecated direct entries (`finite_difference_consistency`, `local_linearity`,
//! `posterior_predictive_target_check`) evaluate a caller-supplied response or caller-supplied
//! draws. The compiled refuter (`refute_prepared_target`) calls the same kernel on the study's
//! own fitted response and reference-model draws. Each test reads that response, or those draws,
//! through the refit the compiled path builds and hands them to the kernel directly, then
//! asserts that the compiled report equals the kernel's: the original and refuted vectors by
//! `to_bits()`, the joint statistic, and the verdict.
//!
//! Seeds: both paths run under one context; the reference-model draws come from the refuter's
//! own keyed streams (`target_refuter_stream`), so the replicates are the same draws.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::RefuteSuite;
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::Dag;

type PerturbationCase = (&'static str, fn(u32) -> TargetPerturbation);

/// `y = 5 + 2a - 0.5b + e`, `a` confounded by `b`; the derivative of `E[y | do(a)]` is 2.
fn fixture(n: u32) -> (TabularData, Dag) {
    let b: Vec<f64> = (0..n).map(|i| (f64::from(i) * 1.13).cos()).collect();
    let a: Vec<f64> = (0..n)
        .zip(&b)
        .map(|(i, b)| {
            2.0 + 0.5 * b + (f64::from(i) * 0.71).sin() + 0.2 * (f64::from(i) * 0.13).cos()
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .zip(a.iter().zip(&b))
        .map(|(i, (a, b))| 5.0 + 2.0 * a - 0.5 * b + 0.3 * (f64::from(i) * 2.39).sin())
        .collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (source, target) in [(1, 0), (0, 2), (1, 2)] {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    (data, graph)
}

fn derivative_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::PointDerivative {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(0),
        at: 2.0,
        order: 1,
        scale: DerivativeScale::Identity,
    })
}

fn prepared(data: &TabularData, graph: &Dag, ctx: &ExecutionContext) -> PreparedStudy {
    crate::Study::tabular(data.clone())
        .graph(graph.clone())
        .query(CausalQuery::Response(derivative_query()))
        .response_options(ContinuousResponseOptions { bandwidth: Some(0.35), ..Default::default() })
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
}

/// The refit `refute_prepared_target` builds for `result`.
fn refit<'a>(
    prepared: &'a PreparedStudy,
    result: &'a StudyResult,
    data: &'a TabularData,
    config: &TargetRefutationConfig,
    ctx: &ExecutionContext,
) -> PreparedRefit<'a> {
    let target = result_refutation_target(result).unwrap();
    let (_, _, original) = result_target_values(result).unwrap();
    PreparedRefit {
        prepared,
        result,
        data: PreparedTargetData::Tabular(data),
        target,
        member: None,
        temporal_budget: prepared.study().temporal_validation_budget.clone().unwrap_or_else(|| {
            antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits())
        }),
        original,
        treatment: result.treatment.unwrap(),
        outcome: result.outcome,
        options: TargetRefitOptions::default(),
        replicates: config.replicates,
        alpha: config.alpha,
        curve: std::cell::OnceCell::new(),
        cells: std::cell::OnceCell::new(),
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn same_report(compiled: &TargetRefutationReport, direct: &TargetRefutationReport) {
    assert_eq!(compiled.kind, direct.kind);
    assert_eq!(bits(&compiled.original), bits(&direct.original), "original");
    assert_eq!(bits(&compiled.refuted), bits(&direct.refuted), "refuted");
    assert_eq!(compiled.statistic, direct.statistic, "statistic");
    assert_eq!(compiled.passed, direct.passed, "passed");
    assert_eq!(compiled.informative, direct.informative, "informative");
}

#[test]
fn the_compiled_finite_difference_check_is_the_kernel_on_the_studys_own_response() {
    let (data, graph) = fixture(500);
    let ctx = ExecutionContext::for_tests(61);
    let prepared = prepared(&data, &graph, &ctx);
    let result = prepared.estimate(&data, &ctx).unwrap();
    let config = TargetRefutationConfig { replicates: 12, ..TargetRefutationConfig::default() };

    let outcome = refute_prepared_target(
        &prepared,
        &result,
        PreparedTargetData::Tabular(&data),
        TargetSuite::Cheap,
        &config,
        &TargetRefitOptions::default(),
        &ctx,
    )
    .unwrap();
    let compiled = outcome
        .run
        .reports
        .iter()
        .find(|r| r.kind == TargetRefuterKind::FiniteDifferenceConsistency)
        .expect("the cheap suite runs the finite-difference check on a derivative");

    let direct_refit = refit(&prepared, &result, &data, &config, &ctx);
    let (nodes, reported, step) = direct_refit.response_curve(&ctx).unwrap();
    assert_eq!(reported.len(), 1, "a point derivative has one horizon");
    let direct = finite_difference_consistency(
        |offset| direct_refit.node_mean(&nodes, offset, 0),
        &[DerivativeCheckPoint { x: 0.0, reported: reported[0] }],
        step,
        direct_refit.options.derivative_tolerance,
    )
    .unwrap();
    let direct = direct_refit
        .merge_coordinates(
            TargetRefuterKind::FiniteDifferenceConsistency,
            vec![DerivativeCoordinate::FiniteDifference(direct)],
        )
        .unwrap();
    same_report(compiled, &direct);
}

#[test]
fn the_compiled_local_linearity_check_is_the_kernel_on_the_studys_own_response() {
    let (data, graph) = fixture(500);
    let ctx = ExecutionContext::for_tests(67);
    let prepared = prepared(&data, &graph, &ctx);
    let result = prepared.estimate(&data, &ctx).unwrap();
    let config = TargetRefutationConfig::default();

    let compiled = refit(&prepared, &result, &data, &config, &ctx)
        .derivative_check(TargetRefuterKind::LocalLinearity, &ctx)
        .unwrap();

    let direct_refit = refit(&prepared, &result, &data, &config, &ctx);
    let (nodes, _, step) = direct_refit.response_curve(&ctx).unwrap();
    let direct = local_linearity(
        |offset| direct_refit.node_mean(&nodes, offset, 0),
        &[0.0],
        step,
        direct_refit.options.linearity_tolerance,
        1e-9,
    )
    .unwrap();
    let direct = direct_refit
        .merge_coordinates(
            TargetRefuterKind::LocalLinearity,
            vec![DerivativeCoordinate::Linearity(direct)],
        )
        .unwrap();
    same_report(&compiled, &direct);
}

#[test]
fn the_compiled_posterior_predictive_check_is_the_kernel_on_the_studys_own_draws() {
    let (data, graph) = fixture(300);
    let ctx = ExecutionContext::for_tests(71);
    let prepared = prepared(&data, &graph, &ctx);
    let result = prepared.estimate(&data, &ctx).unwrap();
    let config = TargetRefutationConfig { replicates: 6, ..TargetRefutationConfig::default() };

    let compiled =
        refit(&prepared, &result, &data, &config, &ctx).posterior_predictive(&ctx).unwrap();

    let direct_refit = refit(&prepared, &result, &data, &config, &ctx);
    let (draws, replicated) = direct_refit.tabular_predictive_replicates(&data, &ctx).unwrap();
    let direct = posterior_predictive_target_check(&PosteriorPredictiveTarget {
        target: &direct_refit.target,
        observed: &direct_refit.original,
        draws: &draws,
        replicated: &replicated,
        alpha: direct_refit.alpha,
    })
    .unwrap();
    same_report(&compiled, &direct);
}

/// FNV-1a over the bit patterns of `values`.
fn bits_digest(values: &[f64]) -> u64 {
    values.iter().fold(0xCBF2_9CE4_8422_2325_u64, |hash, value| {
        value
            .to_bits()
            .to_le_bytes()
            .iter()
            .fold(hash, |hash, byte| (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01B3))
    })
}

/// The continuous outcome keeps the linear-Gaussian reference model: its draws and replicates
/// are the ones the model produced before the reference model followed the outcome's type.
#[test]
fn a_continuous_outcome_keeps_the_linear_gaussian_reference_replicates() {
    let (data, graph) = fixture(300);
    let ctx = ExecutionContext::for_tests(71);
    let prepared = prepared(&data, &graph, &ctx);
    let result = prepared.estimate(&data, &ctx).unwrap();
    let config = TargetRefutationConfig { replicates: 6, ..TargetRefutationConfig::default() };
    let refit = refit(&prepared, &result, &data, &config, &ctx);
    let (draws, replicated) = refit.tabular_predictive_replicates(&data, &ctx).unwrap();
    assert_eq!(
        (bits_digest(&draws), bits_digest(&replicated)),
        (CONTINUOUS_DRAWS_DIGEST, CONTINUOUS_REPLICATES_DIGEST),
        "draws {draws:?} replicated {replicated:?}"
    );
}

const CONTINUOUS_DRAWS_DIGEST: u64 = 16_772_804_156_492_748_260;
const CONTINUOUS_REPLICATES_DIGEST: u64 = 9_819_610_197_052_084_271;

/// Cell-count refits of a discrete functional target against the whole-program row refits they
/// replace: the same refuter on the same table, the cell refit drawing its perturbed table as
/// counts, the row refit perturbing and re-running the program on the rows. Their values must
/// share one law (two-sample Kolmogorov-Smirnov at the 0.001 level, conservative for the
/// discrete law of a count table).
mod cell_refits {
    use super::*;
    use crate::{BayesianConfig, InferenceMode};
    use antecedent_core::PathSpecificEffectQuery;
    use antecedent_graph::Cpdag;

    const REPLICATES: u64 = 300;

    fn bernoulli(p: f64, level: usize) -> f64 {
        if level == 1 { p } else { 1.0 - p }
    }

    /// `T -> A`, `T -> B`, `A -> Y`, `B -> Y`: `rows` rows of the observational law of
    /// `(t, a, b, y)`, each cell holding its rounded expected count.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "cell counts are rounded expected frequencies of a probability in [0, 1]"
    )]
    fn routed(rows: f64) -> TabularData {
        let mut columns: [Vec<f64>; 4] = Default::default();
        for cell in 0..16_usize {
            let [t, a, b, y] = [(cell >> 3) & 1, (cell >> 2) & 1, (cell >> 1) & 1, cell & 1];
            let p = bernoulli(0.5, t)
                * bernoulli(0.15 + 0.4 * t as f64, a)
                * bernoulli(0.2 + 0.5 * t as f64, b)
                * bernoulli(0.05 + 0.3 * a as f64 + 0.2 * b as f64 + 0.25 * (a * b) as f64, y);
            let count = (rows * p).round() as usize;
            for (column, level) in columns.iter_mut().zip([t, a, b, y]) {
                column.extend(std::iter::repeat_n(level as f64, count));
            }
        }
        TabularData::from_f64_columns([
            ("t", columns[0].as_slice()),
            ("a", columns[1].as_slice()),
            ("b", columns[2].as_slice()),
            ("y", columns[3].as_slice()),
        ])
        .unwrap()
    }

    fn class_study(
        data: &TabularData,
        inference: InferenceMode,
        ctx: &ExecutionContext,
    ) -> PreparedStudy {
        let mut graph = Cpdag::with_variables(4);
        for (from, to) in [(0, 1), (0, 2), (1, 3), (2, 3)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let query =
            PathSpecificEffectQuery::binary(VariableId::from_raw(0), VariableId::from_raw(3))
                .with_path_nodes([VariableId::from_raw(1)])
                .with_max_len(4);
        crate::Study::tabular(data.clone())
            .graph(graph)
            .query(CausalQuery::PathSpecific(query))
            .inference(inference)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .prepare(ctx)
            .unwrap()
    }

    /// Two-sample Kolmogorov-Smirnov distance, the empirical distributions compared after every
    /// run of tied values.
    fn ks(mut a: Vec<f64>, mut b: Vec<f64>) -> f64 {
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        #[allow(clippy::cast_precision_loss, reason = "replicate counts")]
        let (na, nb) = (a.len() as f64, b.len() as f64);
        let (mut i, mut j, mut distance) = (0, 0, 0.0_f64);
        while i < a.len() && j < b.len() {
            let x = a[i].min(b[j]);
            while i < a.len() && a[i] <= x {
                i += 1;
            }
            while j < b.len() && b[j] <= x {
                j += 1;
            }
            #[allow(clippy::cast_precision_loss, reason = "replicate counts")]
            let gap = (i as f64 / na - j as f64 / nb).abs();
            distance = distance.max(gap);
        }
        distance
    }

    fn values(
        refit: &PreparedRefit<'_>,
        data: &TabularData,
        perturbation: impl Fn(u32) -> TargetPerturbation,
        seed: u64,
        ctx: &ExecutionContext,
    ) -> Vec<f64> {
        (0..REPLICATES)
            .map(|replicate| {
                let mut rng = CausalRng::from_seed(seed + replicate);
                let index = u32::try_from(replicate).unwrap();
                let values = refit.tabular_refit(data, perturbation(index), &mut rng, ctx).unwrap();
                assert_eq!(values.len(), 1);
                values[0]
            })
            .collect()
    }

    fn same_law_as_row_refits(inference: InferenceMode, seed: u64) {
        let data = routed(3000.0);
        let ctx = ExecutionContext::for_tests(seed);
        let prepared = class_study(&data, inference, &ctx);
        let result = prepared.estimate(&data, &ctx).unwrap();
        let config = TargetRefutationConfig::default();
        let cells = refit(&prepared, &result, &data, &config, &ctx);
        let rows = refit(&prepared, &result, &data, &config, &ctx);
        // The row twin keeps the whole-program refit.
        rows.cells.set(None).ok().unwrap();
        #[allow(clippy::cast_precision_loss, reason = "replicate counts")]
        let critical = 1.95 * (2.0 / REPLICATES as f64).sqrt();
        let perturbations: [PerturbationCase; 4] = [
            ("placebo treatment", |replicate| TargetPerturbation::PlaceboTreatment { replicate }),
            ("placebo outcome", |replicate| TargetPerturbation::PlaceboOutcome { replicate }),
            ("subset", |replicate| TargetPerturbation::Subset { replicate, fraction: 0.8 }),
            ("bootstrap", |replicate| TargetPerturbation::Bootstrap { replicate }),
        ];
        for (slot, (name, perturbation)) in perturbations.into_iter().enumerate() {
            let offset = 1_000 * u64::try_from(slot).unwrap();
            let by_cells = values(&cells, &data, perturbation, seed + offset, &ctx);
            assert!(
                matches!(cells.cells.get(), Some(Some(_))),
                "{name}: the discrete class target refits as cell counts"
            );
            let by_rows = values(&rows, &data, perturbation, seed + offset + 500, &ctx);
            assert!(by_cells.iter().chain(&by_rows).all(|value| value.is_finite()), "{name}");
            let distance = ks(by_cells, by_rows);
            assert!(distance < critical, "{name}: KS {distance} >= {critical}");
        }
    }

    /// The per-fit values of a cell refit are served from the handle's store to a later refit of
    /// the same counts, and every refit value is bit-identical with and without the store.
    #[test]
    fn bayesian_cell_refit_values_served_from_the_store_equal_fresh_ones() {
        use crate::analysis::prepared::base_reuse::{BaseFits, served_values, within};
        let data = routed(3000.0);
        let ctx = ExecutionContext::for_tests(7_301);
        let inference =
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(20).prior_scale(10.0));
        let prepared = class_study(&data, inference, &ctx);
        let result = prepared.estimate(&data, &ctx).unwrap();
        let config = TargetRefutationConfig::default();
        let perturbations: [PerturbationCase; 4] = [
            ("placebo treatment", |replicate| TargetPerturbation::PlaceboTreatment { replicate }),
            ("placebo outcome", |replicate| TargetPerturbation::PlaceboOutcome { replicate }),
            ("subset", |replicate| TargetPerturbation::Subset { replicate, fraction: 0.8 }),
            ("bootstrap", |replicate| TargetPerturbation::Bootstrap { replicate }),
        ];
        let run = || {
            let cells = refit(&prepared, &result, &data, &config, &ctx);
            let mut out = Vec::new();
            for (_, perturbation) in perturbations {
                for replicate in 0..8_u32 {
                    let mut rng = CausalRng::from_seed(11 + u64::from(replicate));
                    let refitted =
                        cells.tabular_refit(&data, perturbation(replicate), &mut rng, &ctx);
                    out.extend(bits(&refitted.unwrap()));
                }
            }
            assert!(matches!(cells.cells.get(), Some(Some(_))), "the target refits as cell counts");
            out
        };
        let fresh = run();
        let fits = Arc::new(BaseFits::default());
        let first = within(&fits, run);
        assert!(fits.kept_values() > 0, "the values were kept");
        let served = served_values();
        let second = within(&fits, run);
        assert!(served_values() > served, "the second pass was served");
        assert_eq!(fresh, first);
        assert_eq!(fresh, second);
    }

    #[test]
    fn class_path_cell_refits_follow_the_law_of_row_refits() {
        same_law_as_row_refits(InferenceMode::Frequentist, 7_001);
    }

    #[test]
    fn bayesian_class_path_cell_refits_follow_the_law_of_row_refits() {
        same_law_as_row_refits(
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(20).prior_scale(10.0)),
            7_103,
        );
    }

    /// A row-resampled program keeps its refits on the rows unless every fit it runs is a
    /// discrete plug-in whose value it publishes: the plug-in on the unperturbed cells is the
    /// published value, to rounding.
    #[test]
    fn a_cell_refit_reproduces_the_published_target_on_the_unperturbed_cells() {
        let data = routed(3000.0);
        let ctx = ExecutionContext::for_tests(7_211);
        let prepared = class_study(&data, InferenceMode::Frequentist, &ctx);
        let result = prepared.estimate(&data, &ctx).unwrap();
        let refit = refit(&prepared, &result, &data, &TargetRefutationConfig::default(), &ctx);
        let laws = refit.cell_laws(&data, &ctx).expect("the class target refits as cell counts");
        let base = laws.rows.base();
        let value = laws.evaluate("rows", &laws.rows, &base, &ctx).unwrap();
        assert!(
            (value[0] - refit.original[0]).abs() <= 1e-9 * refit.original[0].abs().max(1.0),
            "{} vs {}",
            value[0],
            refit.original[0]
        );
    }
}
