//! Engineering tests of the surface `temporal_admg_route_evidence.rs` covers. `temporal_admg_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::too_many_lines, reason = "one loop covers every supported coordinate")]

use std::sync::Arc;

use antecedent::{
    BayesianConfig, CausalPosterior, CellStatus, EstimatorId, IdentifierId, InferenceMode,
    RefuteSuite, Study, SupportCell, TransportTrialSpec,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Lag,
    ResponseFunctional, ResponseQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, DenseNodeId, TemporalAdmg};

/// Two Bayesian-bootstrap posteriors of the same study under different seeds estimate the same
/// expectation, so their means differ only by Monte-Carlo error: the difference of the means of
/// `n1` and `n2` independent draws has sd `sqrt(sd1^2 / n1 + sd2^2 / n2)`, and `k = 5` of them
/// (two-sided failure ~ 6e-7) bound it, with `sd1` and `sd2` the sds of the draws themselves.
/// Unlike a comparison with the plug-in value, this does not depend on the second-order bias of
/// the weighted functional (which is not derived here).
fn assert_seed_stable(first: &CausalPosterior, second: &CausalPosterior) {
    let (c1, c2) = (
        first.effect_column().expect("an effect column"),
        second.effect_column().expect("an effect column"),
    );
    #[allow(clippy::cast_precision_loss, reason = "a draw count")]
    let variance = |posterior: &CausalPosterior, column: usize| {
        let sd = posterior.summaries.sd[column];
        sd * sd / posterior.summaries.n_draws as f64
    };
    let tolerance = 5.0 * (variance(first, c1) + variance(second, c2)).sqrt();
    let gap = (first.summaries.mean[c1] - second.summaries.mean[c2]).abs();
    assert!(
        gap < tolerance,
        "posterior means differ by {gap} across seeds (tolerance {tolerance})"
    );
}

fn load_pin(path: &str) -> serde_json::Value {
    match path {
        "assurance/verification/conformance/estimate/admg_frontdoor_functional" => serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
        ))
        .unwrap(),
        "assurance/verification/conformance/estimate/admg_frontdoor_distribution" => serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/admg_frontdoor_distribution/expected.json"
        ))
        .unwrap(),
        "assurance/verification/conformance/estimate/staged_transport" => serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/staged_transport/expected.json"
        ))
        .unwrap(),
        "assurance/verification/conformance/estimate/bayesian_trial_transport" => serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/bayesian_trial_transport/expected.json"
        ))
        .unwrap(),
        other => panic!("unloaded fixture {other}"),
    }
}

fn expand(pin: &serde_json::Value) -> (TabularData, Admg) {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|value| value.as_str().unwrap()).collect();
    let mut values = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let data = TabularData::from_f64_columns(
        columns.iter().zip(&values).map(|(name, column)| (*name, column.as_slice())),
    )
    .unwrap();
    let node = |name: &str| {
        DenseNodeId::from_raw(
            u32::try_from(columns.iter().position(|column| *column == name).unwrap()).unwrap(),
        )
    };
    let mut graph = Admg::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        graph
            .insert_directed(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        graph
            .insert_bidirected(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    (data, graph)
}

fn lift(graph: &Admg) -> TemporalAdmg {
    TemporalAdmg::from_static_contemporaneous(graph).unwrap()
}

fn inference_of(bayesian: bool, draws: usize) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
    } else {
        InferenceMode::Frequentist
    }
}

/// One series of `n` consecutive times. Treatment is held in runs of 25 and the outcome noise is
/// AR(0.9), so the per-row influence of the trial-to-target contrast is strongly serially
/// dependent. The trial indicator is an independent coin per row, and the supplied selection and
/// treatment probabilities are the true 0.5.
#[allow(clippy::cast_precision_loss, reason = "a uniform draw from the top 53 bits of a word")]
fn dependent_transport_vectors(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut uniform = move || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let (mut a, mut y, mut trial) = (Vec::new(), Vec::new(), Vec::new());
    let (mut arm, mut noise) = (0.0_f64, 0.0_f64);
    for row in 0..n {
        if row % 25 == 0 {
            arm = if uniform() < 0.5 { 1.0 } else { 0.0 };
        }
        let normal =
            (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
        noise = 0.9 * noise + (1.0_f64 - 0.81).sqrt() * normal;
        a.push(arm);
        y.push(arm + noise);
        trial.push(if uniform() < 0.5 { 1.0 } else { 0.0 });
    }
    (a, y, trial)
}

/// [`dependent_transport_vectors`] as a table with the true 0.5 probabilities.
fn dependent_transport_series(n: usize) -> TabularData {
    let (a, y, trial) = dependent_transport_vectors(n);
    let half = vec![0.5; n];
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("y", y.as_slice()),
        ("trial", trial.as_slice()),
        ("s", half.as_slice()),
        ("e", half.as_slice()),
    ])
    .unwrap()
}

fn transport_study(
    data: &TabularData,
    graph: impl antecedent::IntoGraphInput,
    bayesian: bool,
) -> antecedent::StudyResult {
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    let query = antecedent_core::TransportQuery::new(
        response,
        "trial",
        "target",
        [VariableId::from_raw(0)],
    );
    Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Transport(query))
        .selection_targets(Arc::from([]))
        .transport_trial(TransportTrialSpec {
            trial: VariableId::from_raw(2),
            selection_probability: VariableId::from_raw(3),
            treatment_probability: VariableId::from_raw(4),
        })
        .inference(if bayesian {
            InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(2_000))
        } else {
            InferenceMode::Frequentist
        })
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(11_019))
        .unwrap()
}

/// Per-row influence of the trial-to-target contrast with the true 0.5 probabilities:
/// `+-2 y` on trial rows (`+` treated) and `-ipw` on target rows. `trial` and `a` are 0/1
/// indicators.
fn independent_influence(a: &[f64], y: &[f64], trial: &[f64], ipw: f64) -> Vec<f64> {
    (0..y.len())
        .map(
            |t| {
                if trial[t] > 0.5 {
                    if a[t] > 0.5 { 2.0 * y[t] } else { -2.0 * y[t] }
                } else {
                    -ipw
                }
            },
        )
        .collect()
}

/// The independent-row standard error of the same contrast: the root of the summed squared
/// influence over the target count (the delta-method error a static ADMG reports).
fn independent_row_se(a: &[f64], y: &[f64], trial: &[f64], ipw: f64) -> f64 {
    let target_n = trial.iter().filter(|&&t| t == 0.0).count() as f64;
    independent_influence(a, y, trial, ipw).iter().map(|psi| psi * psi).sum::<f64>().sqrt()
        / target_n
}

/// Equal-weighted cosine standard error of the trial-to-target contrast, recomputed from the
/// raw columns: the per-row influence is `+-(1 - s) / s / e * y` on trial rows (`+` treated;
/// with `s = e = 1/2` that is `+-2 y`) and `-ipw` on target rows; `terms` cosine projections
/// `sqrt(2/n) sum_t psi_t cos(pi j (t + 1/2) / n)` give the long-run variance as the mean of
/// their squares, and the error is `sqrt(n * variance) / target_n`.
fn independent_ewc_se(a: &[f64], y: &[f64], trial: &[f64], ipw: f64, terms: usize) -> f64 {
    let n = y.len();
    let target_n = trial.iter().filter(|&&t| t == 0.0).count() as f64;
    let psi = independent_influence(a, y, trial, ipw);
    let nf = n as f64;
    let mean_square = (1..=terms)
        .map(|j| {
            let projection: f64 = psi
                .iter()
                .enumerate()
                .map(|(t, v)| v * (std::f64::consts::PI * j as f64 * (t as f64 + 0.5) / nf).cos())
                .sum();
            2.0 / nf * projection * projection
        })
        .sum::<f64>()
        / terms as f64;
    (nf * mean_square).sqrt() / target_n
}

/// A temporal transport reports an interval that respects the serial dependence of its rows: the
/// frequentist standard error is the equal-weighted cosine long-run variance of the per-row
/// influence on the terms its two-thirds rule gives, and the Bayesian interval is the posterior of one Dirichlet weight
/// per circular block. Both are wider than the same rows read as independent, which a static
/// ADMG does. Both are unsupported with calibration `not_measured`.
#[test]
fn temporal_admg_transport_reports_a_serial_dependence_aware_interval() {
    let data = dependent_transport_series(1000);
    let mut admg = Admg::with_variables(5);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let temporal = lift(&admg);

    let series = transport_study(&data, temporal.clone(), false);
    let rows = transport_study(&data, admg.clone(), false);
    let series_effect = series.estimate().as_effect().expect("a temporal transport effect");
    let rows_effect = rows.estimate().as_effect().expect("a static transport effect");
    // No lag is declared: the route reports the equal-weighted cosine error on
    // floor(0.4 * 1000^(2/3)) = 40 terms (1000^(2/3) = 100).
    assert!(matches!(
        series_effect.uncertainty.analytic.kind,
        Some(antecedent_estimate::AnalyticSeKind::SeriesEwc { terms: 40 })
    ));
    let (a, y, trial) = dependent_transport_vectors(1000);
    let recomputed = independent_ewc_se(&a, &y, &trial, series_effect.ate, 40);
    assert!(
        (series_effect.uncertainty.analytic.se - recomputed).abs() < 1e-9 * recomputed,
        "route {} vs independent {recomputed}",
        series_effect.uncertainty.analytic.se
    );
    assert!(
        (series_effect.ate - rows_effect.ate).abs() < 1e-12,
        "the point estimate is the same contrast"
    );
    let (series_se, rows_se) =
        (series_effect.uncertainty.analytic.se, rows_effect.uncertainty.analytic.se);
    assert!(series_se.is_finite() && rows_se.is_finite() && rows_se > 0.0);
    // The static route's independent-row error is the root of the summed squared influence
    // over the target count; both errors are exact on this fixed table. Whether the cosine
    // error is wider than the independent-row error is then a fact of the two recomputed values
    // (the same influence read as independent versus long-run), not a sampled claim.
    let independent_rows = independent_row_se(&a, &y, &trial, series_effect.ate);
    assert!(
        (rows_se - independent_rows).abs() < 1e-9 * independent_rows,
        "route {rows_se} vs independent {independent_rows}"
    );
    assert!(
        recomputed > independent_rows,
        "equal-weighted cosine {recomputed} vs independent rows {independent_rows}"
    );

    let series_posterior = transport_study(&data, temporal, true);
    let rows_posterior = transport_study(&data, admg, true);
    let sd = |result: &antecedent::StudyResult| {
        let posterior = result.posterior.as_ref().expect("a transport posterior");
        let column = posterior.effect_column().expect("the transported effect");
        posterior.summaries.sd[column]
    };
    // Each posterior sd is taken from 2000 draws, so it carries a relative Monte-Carlo error of
    // about 1 / sqrt(2 * 2000) = 1.6%; the block posterior is wider than the row posterior
    // whenever the long-run inflation of the influence exceeds 1 by more than five such errors
    // of their ratio, 1 + 5 * sqrt(2) * 1.6% = 1.11, which the exact standard errors above
    // (`recomputed / independent_rows`) must exceed for the ordering to be asserted.
    let margin = 1.0 + 5.0 * 2.0_f64.sqrt() / (2.0_f64 * 2000.0).sqrt();
    assert!(
        recomputed / independent_rows > margin,
        "inflation {} is not above the Monte-Carlo margin {margin}",
        recomputed / independent_rows
    );
    assert!(
        sd(&series_posterior) > sd(&rows_posterior),
        "block posterior {} vs row posterior {}",
        sd(&series_posterior),
        sd(&rows_posterior)
    );
}

#[test]
fn repeated_variable_temporal_admg_is_refused() {
    let mut graph = TemporalAdmg::empty();
    let past = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let now = graph.add_lagged(VariableId::from_raw(0), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(past, now).unwrap();
    assert!(graph.project_preserving_functional().is_err());
    let data =
        TabularData::from_f64_columns([("t", &[0.0, 1.0][..]), ("y", &[0.0, 1.0][..])]).unwrap();
    let query =
        AverageEffectQuery::with_levels(VariableId::from_raw(0), VariableId::from_raw(1), 0.0, 1.0);
    let built = Study::tabular(data).graph(graph).query(query).build();
    let Err(error) = built.and_then(|study| study.prepare(&ExecutionContext::for_tests(11_019)))
    else {
        panic!("a repeated variable must not identify as a different estimand");
    };
    let text = error.to_string();
    assert!(
        text.contains("preserves the functional only when each variable appears once"),
        "{text}"
    );
}

#[test]
fn temporal_admg_temporal_contrasts_are_typed_boundaries() {
    // A pulse, sustained or temporal conditional contrast on a TemporalAdmg executes on its
    // unrolled window and is supported with the temporal mediation on that window (known truth in
    // `temporal_window_route_evidence`), as the contemporaneous projection is.
    let mediation = antecedent::support::classify(
        SupportCell::from_labels(
            "TemporalMediationEffect",
            "TemporalAdmg",
            "explicit",
            "Frequentist",
            "none",
        )
        .expect("support axis"),
    );
    assert!(matches!(mediation, CellStatus::Supported), "{mediation:?}");
    for query in ["PulseEffect", "SustainedEffect", "TemporalConditionalPulse"] {
        for structure in ["explicit", "accepted"] {
            for inference in ["Frequentist", "Bayesian"] {
                let status = antecedent::support::classify(
                    SupportCell::from_labels(query, "TemporalAdmg", structure, inference, "none")
                        .expect("support axis"),
                );
                assert!(
                    matches!(status, CellStatus::Supported),
                    "{query}:{structure}:{inference} is supported on its window: {status:?}"
                );
            }
        }
    }
    let projection = antecedent::support::classify(
        SupportCell::from_labels("AverageEffect", "TemporalAdmg", "explicit", "Bayesian", "none")
            .expect("support axis"),
    );
    assert!(matches!(projection, CellStatus::Supported), "{projection:?}");
    // The same contrast on a graph with no latent confounding over time is supported.
    let on_temporal_dag = antecedent::support::classify(
        SupportCell::from_labels("PulseEffect", "TemporalDag", "explicit", "Frequentist", "none")
            .expect("support axis"),
    );
    assert!(matches!(on_temporal_dag, CellStatus::Supported), "{on_temporal_dag:?}");
}

#[test]
fn response_curve_refuters_are_supported_on_temporal_admg() {
    let status = antecedent::support::classify(
        SupportCell::from_labels(
            "ResponseCurve",
            "TemporalAdmg",
            "explicit",
            "Frequentist",
            "cheap",
        )
        .expect("support axis"),
    );
    assert_eq!(
        status,
        CellStatus::Supported,
        "a curve is refuted by refitting the whole curve on perturbed data: {status:?}"
    );
    let static_on_temporal_dag = antecedent::support::classify(
        SupportCell::from_labels(
            "ConditionalEffect",
            "TemporalDag",
            "explicit",
            "Frequentist",
            "none",
        )
        .expect("support axis"),
    );
    assert!(matches!(static_on_temporal_dag, CellStatus::NotApplicable { .. }));
    let distribution_cheap = antecedent::support::classify(
        SupportCell::from_labels(
            "InterventionalDistribution",
            "TemporalAdmg",
            "explicit",
            "Frequentist",
            "cheap",
        )
        .expect("support axis"),
    );
    assert!(
        matches!(distribution_cheap, CellStatus::Supported),
        "distribution cheap is supported on TemporalAdmg: {distribution_cheap:?}"
    );
    let transport_on_temporal_dag = antecedent::support::classify(
        SupportCell::from_labels(
            "TransportQuery",
            "TemporalDag",
            "explicit",
            "Frequentist",
            "none",
        )
        .expect("support axis"),
    );
    assert!(matches!(transport_on_temporal_dag, CellStatus::NotSupported));
    let curve_posterior_cheap = antecedent::support::classify(
        SupportCell::from_labels(
            "ResponseCurve",
            "TemporalAdmg",
            "graph_posterior",
            "Frequentist",
            "cheap",
        )
        .expect("support axis"),
    );
    assert!(
        matches!(curve_posterior_cheap, CellStatus::Supported),
        "the graph-posterior curve refuter state is supported: {curve_posterior_cheap:?}"
    );
}

/// The front-door fixture's rows in a fixed scrambled time order (a prime stride over
/// the expanded contingency table), so consecutive rows are not copies of one cell.
fn frontdoor_series() -> (TabularData, Admg, f64) {
    let pin = load_pin("assurance/verification/conformance/estimate/admg_frontdoor_functional");
    let (_, graph) = expand(&pin);
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|value| value.as_str().unwrap()).collect();
    let mut values = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let n = values[0].len();
    // Within `n + 1` consecutive candidates one is 1 modulo `n`, hence coprime to it.
    let stride = (7919..=7919 + n).find(|stride| gcd(*stride, n) == 1).unwrap();
    let order: Vec<usize> = (0..n).map(|row| (row * stride) % n).collect();
    let shuffled: Vec<Vec<f64>> =
        values.iter().map(|column| order.iter().map(|&row| column[row]).collect()).collect();
    let data = TabularData::from_f64_columns(
        columns.iter().zip(&shuffled).map(|(name, column)| (*name, column.as_slice())),
    )
    .unwrap();
    let expected = pin["frequentist"]["expected_ate"].as_f64().unwrap();
    (data, graph, expected)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn projected_ate(
    data: &TabularData,
    temporal: &TemporalAdmg,
    (bayesian, replicates): (bool, u32),
    design: Option<antecedent_core::DeclaredSamplingDesign>,
    ctx: &ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let query =
        AverageEffectQuery::with_levels(VariableId::from_raw(0), VariableId::from_raw(2), 0.0, 1.0);
    let builder = Study::tabular(data.clone())
        .query(query)
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalEffect)
        .inference(inference_of(bayesian, 400))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .graph(temporal.clone());
    let builder = match design {
        Some(design) => builder.sampling_design(design),
        None => builder,
    };
    builder.build()?.run(ctx)
}

#[test]
fn temporal_admg_projection_resamples_blocks_of_the_series() {
    let (data, graph, expected) = frontdoor_series();
    let temporal = lift(&graph);
    let ctx = ExecutionContext::for_tests(17);
    // Frequentist: the whole plug-in is refit on circular blocks of consecutive rows.
    let frequentist = projected_ate(&data, &temporal, (false, 199), None, &ctx).unwrap();
    assert!((frequentist.effect() - expected).abs() < 1e-9);
    let binding = frequentist.interval().as_ref().expect("an interval binding");
    assert_eq!(binding.method, antecedent_core::IntervalMethod::CircularBlockSe);
    assert_eq!(binding.dependence, "circular_block:row_block");
    let se = frequentist.estimate().as_effect().unwrap().se_bootstrap().expect("a block SE");
    assert!(se.is_finite() && se > 0.0, "se {se}");
    // The same replicates for any thread budget.
    let mut parallel = ExecutionContext::for_tests(17);
    parallel.parallelism =
        antecedent_core::Parallelism::bounded(antecedent_core::NonZeroThreadCount::new(4).unwrap());
    let threaded = projected_ate(&data, &temporal, (false, 199), None, &parallel).unwrap();
    assert_eq!(
        threaded.estimate().as_effect().unwrap().se_bootstrap().map(f64::to_bits),
        Some(se.to_bits())
    );
    // Bayesian: one Dirichlet weight per block of consecutive rows.
    let bayesian = projected_ate(&data, &temporal, (true, 0), None, &ctx).unwrap();
    let posterior = bayesian.posterior.as_ref().expect("a block Bayesian-bootstrap posterior");
    let column = posterior.effect_column().expect("an effect column");
    assert!(posterior.summaries.sd[column] > 0.0);
    // That the posterior mean sits at the plug-in value is the second-order bias of a weighted
    // functional plus Monte-Carlo error; only the Monte-Carlo part is derived here (the same
    // study under another seed). Accuracy of the Bayesian block bootstrap against a truth is
    // measured by repeated sampling, not on this one fixed table.
    let reseeded =
        projected_ate(&data, &temporal, (true, 0), None, &ExecutionContext::for_tests(18)).unwrap();
    assert_seed_stable(posterior, reseeded.posterior.as_ref().expect("a posterior"));
    // The frequentist block-bootstrap error (199 refits) and the Bayesian block posterior sd
    // (400 draws) estimate the same sampling sd on the same blocks, so their ratio is
    // within the Monte-Carlo error of two standard deviations: relative errors
    // 1 / sqrt(2 * 199) and 1 / sqrt(2 * 400), whose root-sum-square times k = 5 bounds
    // |ln(se / sd)|. The Dirichlet(1) weights differ from the multinomial ones by a factor
    // sqrt(n / (n + 1)), which is below the bound's resolution.
    let log_tolerance = 5.0 * (1.0 / (2.0 * 199.0) + 1.0 / (2.0 * 400.0_f64)).sqrt();
    assert!(
        (se / posterior.summaries.sd[column]).ln().abs() < log_tolerance,
        "block SE {se} vs block posterior sd {}",
        posterior.summaries.sd[column]
    );
    // A declared independent-subject or clustered-panel design refuses: a row-level draw
    // is not allowed under either, and the table carries no subject or cluster labels to
    // draw whole units from. The refusal is typed and names the next attempt; without
    // replicates the frequentist point stands under the trajectory design only.
    for design in [
        antecedent_core::DeclaredSamplingDesign::IndependentSubjectTrajectories,
        antecedent_core::DeclaredSamplingDesign::ClusteredPanel,
    ] {
        let refused = projected_ate(&data, &temporal, (false, 199), Some(design), &ctx)
            .expect_err("a row draw under a subject or cluster design is refused");
        let message = refused.to_string();
        assert!(message.contains("option_not_applicable"), "{design:?}: {message}");
        assert!(message.contains("no subject or cluster labels"), "{design:?}: {message}");
        assert!(message.contains("Next attempt: declare a dependent series"), "{message}");
        let bayesian_refused =
            projected_ate(&data, &temporal, (true, 0), Some(design), &ctx).unwrap_err();
        assert!(bayesian_refused.to_string().contains("Next attempt"), "{bayesian_refused}");
        let point = projected_ate(&data, &temporal, (false, 0), Some(design), &ctx);
        if design == antecedent_core::DeclaredSamplingDesign::ClusteredPanel {
            // No analytic error on this route reads the cluster declaration, so a point
            // without replicates would publish the independent-rows error as the clustered
            // one; it is refused instead.
            let message =
                point.expect_err("an unread clustered-panel declaration is refused").to_string();
            assert!(message.contains("option_not_applicable"), "{message}");
        } else {
            assert!((point.unwrap().effect() - expected).abs() < 1e-9);
        }
    }
}

/// Pulse, sustained and conditional contrasts on one series under a `TemporalAdmg`: the template
/// is unrolled over the periods the policy needs, the contrast is identified on that window, and
/// the identified functional is evaluated on the lag-aligned window table. The cell is supported
/// (its known truth is the temporal window fixture); the expected values below are counted from
/// the series, not from the engine.
mod window_contrast {
    use super::assert_seed_stable;
    use antecedent::{BayesianConfig, CellStatus, InferenceMode, RefuteSuite, Study, StudyResult};
    use antecedent_core::{
        DeclaredSamplingDesign, ExecutionContext, Lag, TemporalEffectQuery, TemporalPolicy,
        VariableId,
    };
    use antecedent_data::TimeSeriesData;
    use antecedent_graph::TemporalAdmg;
    use antecedent_io::replay_analysis_result;

    const DISCLOSURE: &str = "estimate.temporal_admg.window";

    fn v(raw: u32) -> VariableId {
        VariableId::from_raw(raw)
    }

    /// `x(t-1) -> y(t)` and `w(t-1) -> y(t)`; optionally `x(t-1) <-> y(t)`.
    fn template(confounded: bool) -> TemporalAdmg {
        let mut graph = TemporalAdmg::empty();
        let x1 = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
        let w1 = graph.add_lagged(v(2), Lag::from_raw(1)).unwrap();
        let y0 = graph.add_lagged(v(1), Lag::CONTEMPORANEOUS).unwrap();
        graph.insert_directed(x1, y0).unwrap();
        graph.insert_directed(w1, y0).unwrap();
        if confounded {
            graph.insert_bidirected(x1, y0).unwrap();
        }
        graph
    }

    /// A deterministic bit stream.
    fn bits(len: usize, seed: u32) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f64::from((state >> 16) & 1)
            })
            .collect()
    }

    /// `y(t) = x(t-1)` where `w(t-1) = 1` and `0` elsewhere, flipped at four times.
    fn series(len: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, TimeSeriesData) {
        let x = bits(len, 0x9E37_79B9);
        let w = bits(len, 0x85EB_CA6B);
        let y: Vec<f64> = (0..len)
            .map(|t| {
                let drive = if t > 0 && (w[t - 1] - 1.0).abs() < 1e-12 { x[t - 1] } else { 0.0 };
                if [9, 33, 71, 120].contains(&t) { 1.0 - drive } else { drive }
            })
            .collect();
        let data = TimeSeriesData::from_f64_columns(
            [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
            1,
        )
        .unwrap();
        (x, y, w, data)
    }

    /// The treatment at time `t` on the outcome at time `t + 1`.
    fn next_period() -> TemporalEffectQuery {
        TemporalEffectQuery::pulse(v(0), v(1), 1.0).with_horizon_steps(2)
    }

    fn study(
        data: &TimeSeriesData,
        graph: TemporalAdmg,
        query: TemporalEffectQuery,
        inference: InferenceMode,
        replicates: u32,
    ) -> Study {
        Study::series(data.clone())
            .graph(graph)
            .temporal_query(query)
            .inference(inference)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(replicates)
            .build()
            .unwrap()
    }

    /// The pulse contrast the window identifies: `w(t)` is a parent of `y(t+1)` with no parent
    /// of its own in the window, so the identified functional is
    /// `sum_w P(w) (E[y(t+1) | x(t)=1, w(t)=w] - E[y(t+1) | x(t)=0, w(t)=w])` with `P(w)` the
    /// law of `w(t)` over the window positions.
    fn counted_contrast(x: &[f64], y: &[f64], w: &[f64]) -> f64 {
        counted_conditional(x, y, w)
    }

    /// `E[y(t+1) | x(t) = 1] - E[y(t+1) | x(t) = 0]` over the window positions, which does not
    /// adjust for `w(t)` and so is not the identified contrast (it differs in a finite sample).
    fn naive_contrast(x: &[f64], y: &[f64]) -> f64 {
        let mean = |level: f64| {
            let rows: Vec<f64> = (1..x.len() - 1)
                .filter(|t| (x[*t] - level).abs() < 1e-12)
                .map(|t| y[t + 1])
                .collect();
            rows.iter().sum::<f64>() / rows.len() as f64
        };
        mean(1.0) - mean(0.0)
    }

    /// The same contrast within each level of the modifier read at the treated time, averaged
    /// over the modifier's law across the window positions.
    fn counted_conditional(x: &[f64], y: &[f64], w: &[f64]) -> f64 {
        let positions: Vec<usize> = (1..x.len() - 1).collect();
        let mean = |level: f64, stratum: f64| {
            let rows: Vec<f64> = positions
                .iter()
                .filter(|t| (x[**t] - level).abs() < 1e-12 && (w[**t] - stratum).abs() < 1e-12)
                .map(|t| y[*t + 1])
                .collect();
            rows.iter().sum::<f64>() / rows.len() as f64
        };
        [0.0, 1.0]
            .into_iter()
            .map(|stratum| {
                let weight = positions.iter().filter(|t| (w[**t] - stratum).abs() < 1e-12).count()
                    as f64
                    / positions.len() as f64;
                weight * (mean(1.0, stratum) - mean(0.0, stratum))
            })
            .sum()
    }

    fn discloses(result: &StudyResult) -> bool {
        result.diagnostics.iter().any(|diagnostic| diagnostic.code.as_ref() == DISCLOSURE)
    }

    #[test]
    fn a_pulse_is_the_counted_contrast_and_stays_unsupported() {
        let (x, y, w, data) = series(300);
        let counted = counted_contrast(&x, &y, &w);
        assert!(counted > 0.2 && counted < 0.8, "{counted}");
        let built = study(&data, template(false), next_period(), InferenceMode::Frequentist, 0);
        assert_eq!(built.support_status(), Some(CellStatus::Supported));
        let ctx = ExecutionContext::for_tests(31_001);
        let plan = built.compile(&ctx).unwrap();
        assert_eq!(plan.lowered().unwrap().route(), "TemporalEffectAdmg");
        let result = built.run(&ctx).unwrap();
        assert!((result.effect() - counted).abs() < 1e-12, "{} vs {counted}", result.effect());
        assert_eq!(result.support_status(), Some(CellStatus::Supported));
        assert!(discloses(&result));
        assert_eq!(result.lowered_program_identity(), plan.lowered_program_identity());
        // The prepared handle freezes the identification and reproduces the point; the artifact
        // names the unfolded window coordinates and survives a round trip.
        let mut prepared = built.prepare(&ctx).unwrap();
        let again = prepared.estimate_series(&data, &ctx).unwrap();
        assert!((again.effect() - counted).abs() < 1e-12);
        assert!(again.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
        let artifact =
            prepared.encode_contracted_result(&again, "temporal_admg_pulse", &ctx).unwrap();
        let consumed = replay_analysis_result(&artifact).unwrap();
        assert_eq!(consumed.body.estimate, Some(again.effect()));
        assert!(matches!(
            prepared.retained_operation(),
            antecedent::analysis::RetainedOperation::TemporalAdmgEffect
        ));
        let (changed_x, changed_y, changed_w, changed) = series(320);
        let expected =
            study(&changed, template(false), next_period(), InferenceMode::Frequentist, 0)
                .run(&ctx)
                .unwrap();
        let refreshed = prepared.refresh_series(changed, &ctx).unwrap();
        assert_eq!(refreshed.effect().to_bits(), expected.effect().to_bits());
        assert!(
            (refreshed.effect() - counted_contrast(&changed_x, &changed_y, &changed_w)).abs()
                < 1e-12
        );
        assert_eq!(
            refreshed.lowered_program_identity(),
            prepared.plan().lowered_program_identity()
        );
        let artifact = prepared
            .encode_contracted_result(&refreshed, "retained-temporal-admg-refresh", &ctx)
            .unwrap();
        let consumed = replay_analysis_result(&artifact).unwrap();
        assert_eq!(consumed.body.estimate, Some(refreshed.effect()));
    }

    #[test]
    fn overlapping_windows_are_resampled_in_blocks_and_never_row_by_row() {
        let (x, y, w, data) = series(300);
        let counted = counted_contrast(&x, &y, &w);
        let ctx = ExecutionContext::for_tests(31_002);
        let result = study(&data, template(false), next_period(), InferenceMode::Frequentist, 60)
            .run(&ctx)
            .unwrap();
        assert!((result.effect() - counted).abs() < 1e-12);
        let effect = result.estimate().as_effect().unwrap();
        assert_eq!(
            effect.uncertainty.block.family,
            Some(antecedent_estimate::CircularBlockFamily::RowBlock)
        );
        let se = effect.se_bootstrap().expect("a block bootstrap standard error");
        assert!(se.is_finite() && se > 0.0, "{se}");
        // The window spans three times, so a block is at least three windows long.
        let disclosure = result
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.code.as_ref() == DISCLOSURE)
            .expect("the window disclosure");
        let block: usize = disclosure
            .fields
            .iter()
            .find(|(key, _)| key.as_ref() == "block_length")
            .map(|(_, value)| value.parse().unwrap())
            .expect("the block length is disclosed");
        assert!(block >= 3, "{block}");
        // A declared independent-subject or clustered design refuses a row-level draw.
        for design in [
            DeclaredSamplingDesign::IndependentSubjectTrajectories,
            DeclaredSamplingDesign::ClusteredPanel,
        ] {
            let refused = Study::series(data.clone())
                .graph(template(false))
                .temporal_query(next_period())
                .refute(RefuteSuite::None)
                .bootstrap_replicates(20)
                .sampling_design(design)
                .build()
                .unwrap()
                .run(&ctx)
                .unwrap_err()
                .to_string();
            assert!(refused.contains("Next attempt"), "{design:?}: {refused}");
        }
    }

    #[test]
    fn the_bayesian_form_shares_one_dirichlet_weight_per_block() {
        let (x, y, w, data) = series(300);
        let counted = counted_contrast(&x, &y, &w);
        let ctx = ExecutionContext::for_tests(31_003);
        let inference = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400));
        let result = study(&data, template(false), next_period(), inference, 0).run(&ctx).unwrap();
        let posterior = result.posterior.as_ref().expect("a block Bayesian-bootstrap posterior");
        let column = posterior.effect_column().expect("an effect column");
        assert!(posterior.summaries.sd[column] > 0.0);
        // Monte-Carlo agreement of the same study under another seed (see `assert_seed_stable`).
        let inference = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400));
        let reseeded = study(&data, template(false), next_period(), inference, 0)
            .run(&ExecutionContext::for_tests(31_103))
            .unwrap();
        assert_seed_stable(posterior, reseeded.posterior.as_ref().expect("a posterior"));
        assert!(discloses(&result));
        assert_eq!(result.support_status(), Some(CellStatus::Supported));
    }

    #[test]
    fn a_conditional_contrast_is_idc_on_the_same_window() {
        let (x, y, w, data) = series(400);
        let counted = counted_conditional(&x, &y, &w);
        let unconditional = naive_contrast(&x, &y);
        assert!((counted - unconditional).abs() > 1e-3, "the modifier must matter");
        let query = next_period().with_effect_modifiers([v(2)]);
        let ctx = ExecutionContext::for_tests(31_004);
        let built = study(&data, template(false), query, InferenceMode::Frequentist, 0);
        assert_eq!(built.support_status(), Some(CellStatus::Supported));
        let result = built.run(&ctx).unwrap();
        assert!((result.effect() - counted).abs() < 1e-12, "{} vs {counted}", result.effect());
        assert!(discloses(&result));
        // The conditional contrast is a sealed artifact an independent consumer reads back.
        let prepared = built.prepare(&ctx).unwrap();
        let again = prepared.estimate_series(&data, &ctx).unwrap();
        assert!((again.effect() - counted).abs() < 1e-12);
        let artifact = prepared
            .encode_contracted_result(&again, "temporal_admg_conditional_pulse", &ctx)
            .unwrap();
        let consumed = replay_analysis_result(&artifact).unwrap();
        assert_eq!(consumed.body.estimate, Some(again.effect()));
    }

    #[test]
    fn a_conditional_sustained_contrast_is_idc_on_the_same_window() {
        let (x, y, w, data) = series(400);
        let query = TemporalEffectQuery::pulse(v(0), v(1), 1.0)
            .with_policy(TemporalPolicy::sustained(0, 1))
            .with_horizon_steps(2)
            .with_effect_modifiers([v(2)]);
        let ctx = ExecutionContext::for_tests(31_008);
        let built = study(&data, template(false), query, InferenceMode::Frequentist, 0);
        let result = built.run(&ctx).unwrap();
        assert!(result.effect().is_finite());
        assert!(
            (result.effect() - counted_conditional(&x, &y, &w)).abs() < 1e-12,
            "{} vs {}",
            result.effect(),
            counted_conditional(&x, &y, &w)
        );
        assert!(discloses(&result));
        let prepared = built.prepare(&ctx).unwrap();
        let again = prepared.estimate_series(&data, &ctx).unwrap();
        let artifact = prepared
            .encode_contracted_result(&again, "temporal_admg_conditional_sustained", &ctx)
            .unwrap();
        let consumed = replay_analysis_result(&artifact).unwrap();
        assert_eq!(consumed.body.estimate, Some(again.effect()));
    }

    #[test]
    fn a_sustained_contrast_sets_every_treated_period() {
        let (x, y, w, data) = series(300);
        // x(t-1) -> y(t) only: treating x at t and t+1 and reading y at t+1 equals the pulse at t,
        // and the treatment at t+1 does not reach y(t+1).
        let query = TemporalEffectQuery::pulse(v(0), v(1), 1.0)
            .with_policy(TemporalPolicy::sustained(0, 1))
            .with_horizon_steps(2);
        let ctx = ExecutionContext::for_tests(31_005);
        let result = study(&data, template(false), query.clone(), InferenceMode::Frequentist, 0)
            .run(&ctx)
            .unwrap();
        assert!(result.effect().is_finite());
        assert!(
            (result.effect() - counted_contrast(&x, &y, &w)).abs() < 1e-12,
            "{} vs {}",
            result.effect(),
            counted_contrast(&x, &y, &w)
        );
        assert!(discloses(&result));
        let built = study(&data, template(false), query, InferenceMode::Frequentist, 0);
        let prepared = built.prepare(&ctx).unwrap();
        let again = prepared.estimate_series(&data, &ctx).unwrap();
        let artifact =
            prepared.encode_contracted_result(&again, "temporal_admg_sustained", &ctx).unwrap();
        let consumed = replay_analysis_result(&artifact).unwrap();
        assert_eq!(consumed.body.estimate, Some(again.effect()));
    }

    #[test]
    fn a_window_that_holds_a_hedge_is_refused_with_the_variables_and_the_next_attempts() {
        let (_, _, _, data) = series(200);
        let built = study(&data, template(true), next_period(), InferenceMode::Frequentist, 0);
        let ctx = ExecutionContext::for_tests(31_006);
        for refusal in
            [built.run(&ctx).unwrap_err().to_string(), built.prepare(&ctx).unwrap_err().to_string()]
        {
            assert!(refusal.contains("effect_not_identified"), "{refusal}");
            assert!(refusal.contains("hedge") && refusal.contains('@'), "{refusal}");
            assert!(refusal.contains("next attempts"), "{refusal}");
        }
    }

    #[test]
    fn a_modifier_the_treatment_reaches_is_refused_with_its_next_attempt() {
        let (_, _, _, data) = series(200);
        let mut graph = template(false);
        // x(t) -> w(t): the modifier read at the treated time is a consequence of the treatment.
        let x0 = graph.add_lagged(v(0), Lag::CONTEMPORANEOUS).unwrap();
        let w0 = graph.add_lagged(v(2), Lag::CONTEMPORANEOUS).unwrap();
        graph.insert_directed(x0, w0).unwrap();
        let query = next_period().with_effect_modifiers([v(2)]);
        let ctx = ExecutionContext::for_tests(31_007);
        let refusal = study(&data, graph, query, InferenceMode::Frequentist, 0)
            .run(&ctx)
            .unwrap_err()
            .to_string();
        assert!(refusal.contains("descendant") && refusal.contains("next attempt"), "{refusal}");
    }

    fn study_with_suite(
        data: &TimeSeriesData,
        query: TemporalEffectQuery,
        inference: InferenceMode,
        suite: RefuteSuite,
    ) -> Study {
        Study::series(data.clone())
            .graph(template(false))
            .temporal_query(query)
            .inference(inference)
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
    }

    fn refuters(result: &StudyResult) -> Vec<&str> {
        result.refutations.iter().map(|report| report.refuter.as_ref()).collect()
    }

    #[test]
    fn cheap_and_full_validation_run_the_window_native_suite_on_both_inferences() {
        let (x, y, w, data) = series(300);
        let counted = counted_contrast(&x, &y, &w);
        for bayesian in [false, true] {
            for (suite, expected) in [
                (RefuteSuite::None, Vec::new()),
                (RefuteSuite::Cheap, vec!["window.stretch_80", "window.placebo_treatment"]),
                (
                    RefuteSuite::Full,
                    vec![
                        "window.stretch_80",
                        "window.stretch_50",
                        "window.placebo_treatment",
                        "window.split_half",
                    ],
                ),
            ] {
                let inference = if bayesian {
                    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200))
                } else {
                    InferenceMode::Frequentist
                };
                let built = study_with_suite(&data, next_period(), inference, suite);
                assert_eq!(built.support_status(), Some(CellStatus::Supported));
                let ctx = ExecutionContext::for_tests(31_010);
                let result = built.run(&ctx).unwrap();
                assert_eq!(refuters(&result), expected, "bayesian={bayesian} suite={suite:?}");
                if bayesian {
                    let inference =
                        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200));
                    let reseeded = study_with_suite(&data, next_period(), inference, suite)
                        .run(&ExecutionContext::for_tests(31_110))
                        .unwrap();
                    assert_seed_stable(
                        result.posterior.as_ref().expect("a posterior"),
                        reseeded.posterior.as_ref().expect("a posterior"),
                    );
                } else {
                    assert!((result.effect() - counted).abs() < 1e-12, "{}", result.effect());
                }
                assert!(discloses(&result));
                for report in &result.refutations {
                    assert!(
                        (report.original_ate - result.effect()).abs() < 1e-12
                            || report.refuter.as_ref() == "window.split_half"
                    );
                    assert!((0.0..=1.0).contains(&report.comparison), "{report:?}");
                }
                // Rotating the treatment removes every link to the outcome. That the rotated
                // contrast is indistinguishable from zero, and that the placebo verdict is not a
                // rejection of a null series, is measured by
                // `window_placebo_refuter_does_not_reject_a_null_series` in
                // `temporal_counterfactual_measurement.rs`.
                if let Some(placebo) = result
                    .refutations
                    .iter()
                    .find(|report| report.refuter.as_ref() == "window.placebo_treatment")
                {
                    assert_eq!(placebo.replicates, 20);
                    assert!(placebo.refuted_ate.is_finite(), "{}", placebo.refuted_ate);
                    assert!(
                        (placebo.refuted_ate - counted).abs() > 1e-9,
                        "the rotated series is refit, not the original"
                    );
                }
            }
        }
    }

    #[test]
    fn a_series_whose_effect_vanishes_halfway_fails_the_split_half_check() {
        let len = 400;
        let x = bits(len, 0x9E37_79B9);
        let w = bits(len, 0x85EB_CA6B);
        let y: Vec<f64> = (0..len)
            .map(|t| {
                if t > 0 && t < len / 2 && (w[t - 1] - 1.0).abs() < 1e-12 { x[t - 1] } else { 0.0 }
            })
            .collect();
        let data = TimeSeriesData::from_f64_columns(
            [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
            1,
        )
        .unwrap();
        // The series has `len - 2` windows (positions 1..=len - 2, each reading `y` one step
        // after the treated period), so the check's first half is the first `(len - 2) / 2`
        // windows: positions 1..=len / 2 - 1, the counted positions of the first `len / 2 + 1`
        // observations.
        let half_observations = len / 2 + 1;
        let first_half = counted_contrast(
            &x[..half_observations],
            &y[..half_observations],
            &w[..half_observations],
        );
        assert!(first_half > 0.3, "{first_half}");
        let ctx = ExecutionContext::for_tests(31_011);
        let result =
            study_with_suite(&data, next_period(), InferenceMode::Frequentist, RefuteSuite::Full)
                .run(&ctx)
                .unwrap();
        let split = result
            .refutations
            .iter()
            .find(|report| report.refuter.as_ref() == "window.split_half")
            .expect("the split-half report");
        assert!(split.informative);
        assert!(!split.passed, "{split:?}");
        assert!(split.comparison < 0.01, "{}", split.comparison);
        // The first half recovers the counted contrast of its own stretch; the second is nil.
        assert!((split.original_ate - first_half).abs() < 1e-12, "{}", split.original_ate);
        assert!(split.refuted_ate.abs() < 1e-9, "{}", split.refuted_ate);
        // The pooled contrast sits between the halves, so the pooled stretch refits cannot see
        // the break: only the split-half check does.
        let pooled = result.effect();
        assert!(pooled > 0.1 && pooled < first_half, "{pooled} vs {first_half}");
    }

    #[test]
    fn a_graph_the_series_does_not_describe_and_a_history_cap_are_refused_at_compile() {
        let (_, _, _, data) = series(100);
        let ctx = ExecutionContext::for_tests(31_008);
        let capped = study(
            &data,
            template(false),
            next_period().with_max_history_lag(Some(1)),
            InferenceMode::Frequentist,
            0,
        );
        let refusal = capped.compile(&ctx).unwrap_err().to_string();
        assert!(refusal.contains("option_not_applicable"), "{refusal}");
        let mut outside = TemporalAdmg::empty();
        let a = outside.add_lagged(v(0), Lag::from_raw(1)).unwrap();
        let b = outside.add_lagged(v(7), Lag::CONTEMPORANEOUS).unwrap();
        outside.insert_directed(a, b).unwrap();
        let query = TemporalEffectQuery::pulse(v(0), v(7), 1.0).with_horizon_steps(2);
        let refusal = study(&data, outside, query, InferenceMode::Frequentist, 0)
            .compile(&ctx)
            .unwrap_err()
            .to_string();
        assert!(refusal.contains("unknown_variable"), "{refusal}");
    }
}
