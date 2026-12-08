//! Engineering tests of the surface `mixture_interval_measurement.rs` covers. `mixture_interval_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    unused_doc_comments,
    reason = "calibration declarations on macro invocations are read from the source text"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::discovery::GraphPosterior;
use antecedent::validate::PredictiveCheckKind;
use antecedent::{BayesianConfig, ClassPrior, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, Lag, MediationContrast, MediationQuery, ResponseValue,
    TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};
use antecedent_identify::IdentificationStatus;
use common::fixtures::{
    self, B2, DBN_IDENTIFIED_MASS, DBN_UNIDENTIFIED_MASS, DBN_WEIGHTS, PAG_UNIDENTIFIED_MASS,
    circle_pag, confounded_cpdag, confounded_series, heterogeneous_dbn, mediation_cpdag_two,
    mediation_series, pag_series, two_lag_dag, two_lag_series,
};
use common::measurement::{CoverageTally, gated, gaussian, grid_n};

const N: usize = 160;
const DRAWS: usize = 1000;
/// Effect in the single-lag `noisy_xy` DGP.
const XY_TRUTH: f64 = 0.8;

// ---------------------------------------------------------------------------
// Data, queries, graphs
// ---------------------------------------------------------------------------

fn noisy_xy(n: usize, seed: u64) -> TimeSeriesData {
    let mut gauss = gaussian(seed);
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = 0.4 * gauss();
        y[t] = XY_TRUTH * x[t - 1] + 0.35 * gauss();
    }
    TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

fn pulse_query() -> TemporalEffectQuery {
    TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1)
}

fn multi_sustained() -> TemporalEffectQuery {
    TemporalEffectQuery::sustained(VariableId::from_raw(0), VariableId::from_raw(1), -2, 1.0)
        .with_policy(TemporalPolicy::sustained(-2, -1))
        .with_horizon_steps(1)
}

fn mediated_query() -> CausalQuery {
    CausalQuery::Mediation(
        MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            MediationContrast::Mediated,
        )
        .with_horizons(vec![1])
        .unwrap(),
    )
}

fn xy_dag() -> TemporalDag {
    let mut g = TemporalDag::empty();
    let x1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(x1, y0).unwrap();
    g
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(8.0))
}

// ---------------------------------------------------------------------------
// Runners
// ---------------------------------------------------------------------------

/// Run a study and keep it beside its result, so a coverage tally can bind
/// the execution to the construction the runtime reported.
fn run_study(study: Study, ctx_seed: u64) -> (Study, StudyResult) {
    let result = study.run(&ExecutionContext::for_tests(ctx_seed)).unwrap();
    (study, result)
}

fn run_dbn_study(
    data: TimeSeriesData,
    query: TemporalEffectQuery,
    gp: GraphPosterior,
    inference: InferenceMode,
    boot: u32,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph_posterior(gp)
        .temporal_query(query)
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .unwrap();
    run_study(study, ctx_seed)
}

fn run_dbn(
    data: TimeSeriesData,
    query: TemporalEffectQuery,
    gp: GraphPosterior,
    inference: InferenceMode,
    boot: u32,
    ctx_seed: u64,
) -> StudyResult {
    run_dbn_study(data, query, gp, inference, boot, ctx_seed).1
}

fn run_freq_dbn(
    data: TimeSeriesData,
    query: TemporalEffectQuery,
    gp: GraphPosterior,
    boot: u32,
    ctx_seed: u64,
) -> StudyResult {
    run_dbn(data, query, gp, InferenceMode::Frequentist, boot, ctx_seed)
}

fn run_freq_class_study(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    boot: u32,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph(graph.into())
        .query(query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .unwrap();
    run_study(study, ctx_seed)
}

fn run_freq_class(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    boot: u32,
    ctx_seed: u64,
) -> StudyResult {
    run_freq_class_study(data, graph, query, boot, ctx_seed).1
}

fn run_bayes_study(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    prior: Option<ClassPrior>,
    suite: RefuteSuite,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let mut builder = Study::series(data).graph(graph.into()).query(query).inference(bayes());
    if let Some(prior) = prior {
        builder = builder.class_prior(prior);
    }
    let study = builder.refute(suite).bootstrap_replicates(0).build().unwrap();
    run_study(study, ctx_seed)
}

fn run_bayes(
    data: TimeSeriesData,
    graph: impl Into<antecedent::AcceptedGraph>,
    query: CausalQuery,
    prior: Option<ClassPrior>,
    suite: RefuteSuite,
    ctx_seed: u64,
) -> StudyResult {
    run_bayes_study(data, graph, query, prior, suite, ctx_seed).1
}

// ---------------------------------------------------------------------------
// Reported intervals
// ---------------------------------------------------------------------------

fn diagnostic_field(result: &StudyResult, code: &str, key: &str) -> Option<f64> {
    let diag = result.diagnostics.iter().find(|d| d.code.as_ref() == code)?;
    let prefix = format!("{key}=");
    diag.message
        .split(|c: char| c == ';' || c == ',' || c.is_whitespace())
        .find_map(|part| part.strip_prefix(prefix.as_str()))
        .and_then(|value| value.parse::<f64>().ok())
}

// ---------------------------------------------------------------------------
// Frequentist DBN posterior (shared circular block)
// ---------------------------------------------------------------------------

/// The gate rule of `common::measurement` on fixed counts: the two-sided band,
/// the recheck request below it, and the one-sided precision floor from 1000
/// replicates.
#[test]
fn calibration_rule_band_recheck_and_precision_floor() {
    use common::measurement::{
        PRECISION_N_SIM, RECHECK_N_SIM, coverage_band, needs_recheck, precision_floor,
    };
    let (lo, hi) = coverage_band(400, 0.9);
    assert!((lo - 0.855).abs() < 1e-3 && (hi - 0.945).abs() < 1e-3);
    assert!(precision_floor(400, 0.9).is_none());
    assert!(needs_recheck(400, 0.9, 0.875) && !needs_recheck(400, 0.9, 0.885));
    assert!(needs_recheck(400, 0.95, 0.925) && !needs_recheck(400, 0.95, 0.935));
    let floor = precision_floor(RECHECK_N_SIM, 0.9).unwrap();
    assert!((floor - 0.8866).abs() < 1e-3, "{floor}");
    assert!((precision_floor(RECHECK_N_SIM, 0.95).unwrap() - 0.9403).abs() < 1e-3);
    assert!(precision_floor(PRECISION_N_SIM, 0.9).is_some());
    assert!(!needs_recheck(RECHECK_N_SIM, 0.9, 0.8));
    // The intermediate look still asks for a recheck beyond the margin, on either side, and
    // decides a rate within it; its floor and ceiling are those of 1000 replicates.
    assert!(
        needs_recheck(PRECISION_N_SIM, 0.9, 0.875) && needs_recheck(PRECISION_N_SIM, 0.9, 0.925)
    );
    assert!(
        !needs_recheck(PRECISION_N_SIM, 0.9, 0.885) && !needs_recheck(PRECISION_N_SIM, 0.9, 0.915)
    );
    assert!((precision_floor(PRECISION_N_SIM, 0.95).unwrap() - 0.9362).abs() < 1e-3);
    // The floor is inside the two-sided band at the recheck count.
    let (lo, _) = coverage_band(RECHECK_N_SIM, 0.9);
    assert!(floor > lo);
    // A tally at the recheck count that sits 2 points low fails the floor.
    let mut tally = CoverageTally::new("rule", 0.9);
    for i in 0..RECHECK_N_SIM {
        tally.record(Some((0.0, 1.0)), if i % 50 < 44 { 0.5 } else { 2.0 });
    }
    assert!((tally.rate() - 0.88).abs() < 1e-9);
    assert!(gated(|| std::panic::catch_unwind(|| tally.assert())).is_err());
}

// Serially dependent errors (AR(1) in the exogenous confounder and the
// outcome innovation). The shared circular block is the dependence-honest
// interval these cells support, so these assert nominal coverage.

// ---------------------------------------------------------------------------
// Frequentist temporal class envelopes (shared circular block)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Bayesian TemporalDag (staged path)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Frequentist twins of the single-atom TemporalDag graph-posterior response
// templates above. The same posterior (`single_atom_xy_dbn_posterior`, one
// fully identified atom, weight [1.0]) and the same `noisy_xy` DGP, but under
// `InferenceMode::Frequentist` with a circular-block bootstrap: a single
// identified atom mixes to `StructuralAggregationPolicy::SameEstimandWeightedMean`
// and publishes the shared `circular_block_se` interval rather than a posterior
// quantile. The exact truth is the same structural value (`XY_TRUTH = 0.8`),
// because the estimand is unchanged by the inference mode.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Bayesian class-prior / DBN mixtures (BMA posterior, θ_G target)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Fixture truths that depend on enumeration order (pinned below)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Non-ignored fixture sanity
// ---------------------------------------------------------------------------

const SANITY_N: usize = 20_000;

fn close(label: &str, got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{label}: got {got}, want {want} ± {tol}");
}

fn atom_values(result: &StudyResult) -> Vec<Option<f64>> {
    result
        .structural_response
        .as_ref()
        .expect("structural atoms")
        .atoms
        .iter()
        .map(|atom| match atom.value {
            Some(ResponseValue::Scalar(v)) => Some(v),
            _ => None,
        })
        .collect()
}

#[test]
fn heterogeneous_dbn_fixture_has_disagreeing_atoms_and_unidentified_mass() {
    for rho in [0.0, 0.5] {
        let data = confounded_series(SANITY_N, B2, rho, 1);
        let [ta, tb] = fixtures::dbn_pulse_atom_truths(rho);
        let a = run_freq_dbn(data.clone(), pulse_query(), fixtures::dbn_atom_a_only(), 0, 41);
        let b = run_freq_dbn(data.clone(), pulse_query(), fixtures::dbn_atom_b_only(), 0, 41);
        // Closeness of each atom's estimate to its probability limit is a coverage claim measured
        // by groups 240 to 243 (`frequentist_dbn_*_nominal_90_coverage`) in
        // mixture_interval_measurement.rs.
        assert!(tb - ta > 0.4, "DBN atoms must disagree materially");
        let mix = run_freq_dbn(data.clone(), pulse_query(), heterogeneous_dbn(), 0, 41);
        close(
            "DBN mixture = frozen-weight mean of atom fits",
            mix.estimate().as_effect().unwrap().ate,
            (DBN_WEIGHTS[0] * a.estimate().as_effect().unwrap().ate
                + DBN_WEIGHTS[1] * b.estimate().as_effect().unwrap().ate)
                / DBN_IDENTIFIED_MASS,
            1e-10,
        );
        let [ma, mb] = fixtures::dbn_multistep_atom_truths(rho);
        // The multi-step atom estimates against these limits are measured by group 242
        // (`frequentist_dbn_multistep_sustained_shared_block_nominal_90_coverage`).
        assert!(mb - ma > 0.3, "DBN multi-step atoms must disagree materially");
    }
}

/// The Frequentist DBN path exposes its mass split on the
/// `estimate.dbn_posterior.frequentist` diagnostic and as `GraphDependent`
/// status; the Bayesian path on `posterior.unidentified_mass`. Both must equal
/// the fixture's known unidentified weight.
#[test]
fn dbn_mixture_functional_retains_unidentified_mass() {
    let data = confounded_series(grid_n(N), B2, 0.0, 3);
    let freq = run_freq_dbn(data.clone(), pulse_query(), heterogeneous_dbn(), 8, 41);
    assert_eq!(freq.identification.status, IdentificationStatus::GraphDependent);
    let code = "estimate.dbn_posterior.frequentist";
    let unidentified = diagnostic_field(&freq, code, "unidentified_mass").expect("mass field");
    let identified = diagnostic_field(&freq, code, "identified_mass").expect("mass field");
    close("Frequentist unidentified mass", unidentified, DBN_UNIDENTIFIED_MASS, 1e-12);
    close("Frequentist identified mass", identified, DBN_IDENTIFIED_MASS, 1e-12);
    let bayes = run_dbn(data, pulse_query(), heterogeneous_dbn(), bayes(), 0, 41);
    let post = bayes.posterior.as_ref().expect("DBN BMA posterior");
    close("Bayesian unidentified mass", post.unidentified_mass, DBN_UNIDENTIFIED_MASS, 1e-12);
}

/// The shared circular-block SE on frozen weights must carry the cross-atom
/// covariance. With every atom refit on the same resample, the mixture SE lies
/// strictly between the independent-atom combination `sqrt(Σ (w̄_g se_g)²)`
/// (what bootstrapping atoms separately would give) and the comonotone bound
/// `Σ w̄_g se_g` (Cauchy–Schwarz: a frozen-weight mean can never exceed its
/// largest atom SE, so "exceeds each atom's own SE" is read as exceeding each
/// atom's weighted within-atom contribution and their independent combination).
///
/// The DBN atoms' estimates are only mildly correlated on this fixture
/// (sampling correlation ≈ 0.17 between the adjusted and unadjusted slopes), so
/// the shared SE sits a few percent above the independent combination. The
/// 1.1× margin the CPDAG pin uses was only reachable while the raw-row resample
/// inflated every mixture SE; the strict inequality is what the
/// positive cross-atom covariance implies.
#[test]
fn heterogeneous_dbn_shared_block_se_carries_cross_atom_covariance() {
    let data = confounded_series(grid_n(N), B2, 0.0, 5);
    let boot = 99;
    let mix = run_freq_dbn(data.clone(), pulse_query(), heterogeneous_dbn(), boot, 41);
    let a = run_freq_dbn(data.clone(), pulse_query(), fixtures::dbn_atom_a_only(), boot, 41);
    let b = run_freq_dbn(data, pulse_query(), fixtures::dbn_atom_b_only(), boot, 41);
    let se = mix.estimate().as_effect().unwrap().se_bootstrap().expect("shared-block SE");
    let se_a = a.estimate().as_effect().unwrap().se_bootstrap().expect("atom A SE");
    let se_b = b.estimate().as_effect().unwrap().se_bootstrap().expect("atom B SE");
    let (wa, wb) = (DBN_WEIGHTS[0] / DBN_IDENTIFIED_MASS, DBN_WEIGHTS[1] / DBN_IDENTIFIED_MASS);
    let independent = ((wa * se_a).powi(2) + (wb * se_b).powi(2)).sqrt();
    eprintln!("DBN shared SE {se:.5}; atoms {se_a:.5}, {se_b:.5}; independent {independent:.5}");
    assert!(se > wa * se_a && se > wb * se_b);
    assert!(se > independent, "shared SE {se} must exceed independent {independent}");
    assert!(se <= wa * se_a + wb * se_b + 1e-12, "Cauchy–Schwarz bound violated");
}

#[test]
fn heterogeneous_cpdag_fixture_has_disagreeing_completions() {
    for rho in [0.0, 0.5] {
        let data = confounded_series(SANITY_N, 0.0, rho, 7);
        let result = run_freq_class(
            data,
            confounded_cpdag(),
            CausalQuery::TemporalEffect(pulse_query()),
            0,
            41,
        );
        let values = atom_values(&result);
        let truths = fixtures::cpdag_completion_truths(rho);
        assert_eq!(values.len(), 2, "two completions");
        // Each completion's estimate against its limit is measured by groups 250 and 251
        // (`frequentist_temporal_cpdag_*_envelope_nominal_90_coverage`).
        for value in &values {
            assert!(value.expect("identified").is_finite());
        }
        assert!(truths[0] - truths[1] > 0.4);
        let structural = result.structural_response.as_ref().unwrap();
        assert_eq!(structural.unidentified_mass, 0.0);
        close(
            "CPDAG mixture",
            result.estimate().as_effect().unwrap().ate,
            f64::midpoint(values[0].unwrap(), values[1].unwrap()),
            1e-10,
        );
    }
}

#[test]
fn heterogeneous_cpdag_shared_block_se_carries_cross_atom_covariance() {
    let data = confounded_series(grid_n(N), 0.0, 0.0, 9);
    let boot = 99;
    let query = CausalQuery::TemporalEffect(pulse_query());
    let mix = run_freq_class(data.clone(), confounded_cpdag(), query.clone(), boot, 41);
    let a = run_freq_class(
        data.clone(),
        fixtures::confounded_cpdag_oriented(false),
        query.clone(),
        boot,
        41,
    );
    let b = run_freq_class(data, fixtures::confounded_cpdag_oriented(true), query, boot, 41);
    let values = atom_values(&mix);
    close(
        "oriented t->z matches completion 0",
        a.estimate().as_effect().unwrap().ate,
        values[0].unwrap(),
        1e-10,
    );
    close(
        "oriented z->t matches completion 1",
        b.estimate().as_effect().unwrap().ate,
        values[1].unwrap(),
        1e-10,
    );
    let se = mix.estimate().as_effect().unwrap().se_bootstrap().expect("shared-block SE");
    let se_a = a.estimate().as_effect().unwrap().se_bootstrap().expect("completion 0 SE");
    let se_b = b.estimate().as_effect().unwrap().se_bootstrap().expect("completion 1 SE");
    let independent = ((0.5 * se_a).powi(2) + (0.5 * se_b).powi(2)).sqrt();
    eprintln!("CPDAG shared SE {se:.5}; atoms {se_a:.5}, {se_b:.5}; independent {independent:.5}");
    assert!(se > 0.5 * se_a && se > 0.5 * se_b);
    assert!(se > 1.1 * independent, "shared SE {se} must exceed independent {independent}");
    assert!(se <= 0.5 * se_a + 0.5 * se_b + 1e-12, "Cauchy–Schwarz bound violated");
}

/// `circle_pag`: two completions from one circle mark, one identified through
/// MAG adjustment and one not amenable. Pins enumeration order, the identified
/// atom's plim, and the retained unidentified mass. Disagreeing identified PAG
/// completions are covered by `fixtures::chain_pag` in
/// `temporal_class_measurement.rs`.
#[test]
fn circle_pag_fixture_identifies_one_completion_and_retains_mass() {
    let data = pag_series(SANITY_N, 11);
    let result =
        run_freq_class(data, circle_pag(), CausalQuery::TemporalEffect(pulse_query()), 0, 41);
    let values = atom_values(&result);
    let truths = fixtures::pag_completion_truths();
    assert_eq!(values.len(), truths.len(), "two PAG completions");
    for (value, truth) in values.iter().zip(&truths) {
        match truth {
            // The identified completion's estimate against its limit is measured by group 255
            // (`frequentist_temporal_pag_pulse_envelope_nominal_90_coverage`).
            Some(_) => assert!(value.expect("identified").is_finite()),
            None => assert!(value.is_none(), "completion must stay unidentified"),
        }
    }
    let structural = result.structural_response.as_ref().unwrap();
    assert_eq!(structural.unidentified_mass, PAG_UNIDENTIFIED_MASS);
    assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
}

/// Two completions whose mediated effects necessarily agree (see
/// `fixtures::mediation_cpdag_two`); each keeps its own composed posterior.
/// With or without mediator-outcome confounding the estimate is the path
/// product: the mediation adjustment set blocks `m <- z[t-1] -> w[t-1] -> y`.
#[test]
fn mediation_cpdag_fixture_has_two_completions_with_own_posteriors() {
    for kappa in [0.0, fixtures::MED_KAPPA] {
        let data = mediation_series(SANITY_N, kappa, 13);
        let result =
            run_bayes(data, mediation_cpdag_two(), mediated_query(), None, RefuteSuite::None, 41);
        // The two completions share the same mediation design (per this fixture's own
        // docstring), so the class collapses to one canonical shared-design contrast instead
        // of the cross-design NaN sentinel. Its closeness to the analytic truth is measured by
        // `bayesian_temporal_cpdag_mediation_envelope_nominal_90_coverage` and
        // `bayesian_temporal_cpdag_mediation_unconfounded_nominal_90_coverage` in
        // mixture_interval_measurement.rs.
        assert!(result.estimate().as_effect().unwrap().ate.is_finite(), "kappa={kappa}");
        let atoms = &result.structural_response.as_ref().expect("atoms").atoms;
        assert_eq!(atoms.len(), 2, "two completions");
        let values: Vec<f64> = atoms
            .iter()
            .map(|atom| {
                assert!(atom.posterior.is_some(), "each completion keeps its own posterior");
                match atom.value {
                    Some(ResponseValue::Scalar(v)) => v,
                    _ => panic!("completion must be identified"),
                }
            })
            .collect();
        close("completions agree", values[0], values[1], 0.01);
    }
}

/// Mediation `Study` on `fixtures::mediation_dag` at `kappa != 0`.
fn run_confounded_mediation(
    n: usize,
    contrast: MediationContrast,
    inference: InferenceMode,
    boot: u32,
    data_seed: u64,
    ctx_seed: u64,
) -> StudyResult {
    run_confounded_mediation_study(n, contrast, inference, boot, data_seed, ctx_seed).1
}

fn run_confounded_mediation_study(
    n: usize,
    contrast: MediationContrast,
    inference: InferenceMode,
    boot: u32,
    data_seed: u64,
    ctx_seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(mediation_series(n, fixtures::MED_KAPPA, data_seed))
        .graph(fixtures::mediation_dag())
        .query(CausalQuery::Mediation(
            MediationQuery::binary(
                VariableId::from_raw(0),
                VariableId::from_raw(2),
                [VariableId::from_raw(1)],
                contrast,
            )
            .with_horizons(vec![1])
            .unwrap(),
        ))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(boot)
        .build()
        .unwrap();
    run_study(study, ctx_seed)
}

/// With the mediator-outcome confounder `w[t-1]` present (`kappa =
/// 0.5`), a plain `TemporalDag` recovers Total, Direct and Mediated in both
/// inference modes, for every requested contrast, and reports the adjustment
/// set it used. Adjusting only the `t -> y` back-door set (empty) gave
/// Mediated ≈ `mediation_backdoor_only_plim(0.5)` ≈ 0.519 against a truth of
/// 0.300.
#[test]
fn confounded_mediation_recovers_total_direct_mediated_in_both_modes() {
    let truths = [
        (MediationContrast::Total, fixtures::mediation_total_truth()),
        (MediationContrast::Direct, fixtures::mediation_direct_truth()),
        (MediationContrast::Mediated, fixtures::mediation_truth()),
    ];
    for inference in [InferenceMode::Frequentist, bayes()] {
        for (contrast, _) in truths {
            let label = format!("{inference:?} {contrast:?}");
            let result = run_confounded_mediation(SANITY_N, contrast, inference.clone(), 0, 13, 41);
            // Recovery of Total, Direct and Mediated is measured by group 269 (Bayesian, on this
            // confounded fixture) and group 273 (frequentist, single atom) in
            // mixture_interval_measurement.rs.
            assert!(result.estimate().as_effect().unwrap().ate.is_finite(), "{label}");
            let slice = &result.mediation_grid().expect("mediation grid").slices[0];
            let adjustment: Vec<(u32, i32)> =
                slice.adjustment.iter().map(|k| (k.variable.raw(), k.offset)).collect();
            assert_eq!(adjustment, vec![(3, -1), (4, -1)], "{label}: S(1) = {{z[t-1], w[t-1]}}");
            let point = &slice.estimate;
            for part in [point.total, point.direct, point.mediated] {
                assert!(part.unwrap().is_finite(), "{label}");
            }
            assert!(
                result.identification.required_assumptions.entries.iter().any(|a| matches!(
                    &a.assumption,
                    antecedent_core::Assumption::Custom { id, description }
                        if id.as_ref() == "temporal_mediation.adjustment_sets"
                            && description.contains("S = {v3[t-1], v4[t-1]}")
                )),
                "{label}: the adjustment sets must be recorded as an assumption"
            );
        }
    }
    // Same fixture, the pre-fix plim: the gap the gate found.
    assert!(
        (fixtures::mediation_backdoor_only_plim(fixtures::MED_KAPPA) - fixtures::mediation_truth())
            .abs()
            > 0.2
    );
}

#[test]
fn two_lag_fixture_composes_both_lags() {
    let data = two_lag_series(SANITY_N, 17);
    let result =
        run_freq_class(data, two_lag_dag(), CausalQuery::TemporalEffect(multi_sustained()), 0, 41);
    // Recovery of B1 + B2 by the multi-step Sustained effect is measured by group 257
    // (`bayesian_temporal_dag_multistep_sustained_nominal_90_coverage`) on this fixture.
    assert!(result.estimate().as_effect().unwrap().ate.is_finite());
}

#[test]
fn bayesian_full_pins_numeric_ppc_summary() {
    let result = run_bayes(
        noisy_xy(grid_n(N), 7),
        xy_dag(),
        CausalQuery::TemporalEffect(pulse_query()),
        None,
        RefuteSuite::Full,
        41,
    );
    assert!(
        result.predictive_checks.iter().any(|c| c.kind == PredictiveCheckKind::Prior),
        "full must run prior PPC"
    );
    let ppc = result
        .predictive_checks
        .iter()
        .find(|c| c.kind == PredictiveCheckKind::Posterior)
        .expect("full must run posterior PPC");
    assert!(result.posterior.as_ref().and_then(|p| p.prior_sensitivity.as_ref()).is_some());
    assert!(ppc.p_value.is_finite());
    assert!(ppc.predictive_mean.is_finite());
    assert!(ppc.predictive_sd.is_finite());
    assert!(ppc.n_sims >= 64, "PPC must run a numeric simulation, n_sims={}", ppc.n_sims);
    // That the predictive mean agrees with the observed mean up to Monte Carlo error, and that a
    // correct model is not rejected beyond the check's level, are measured over repeated samples
    // by `bayesian_posterior_predictive_check_of_a_correct_model_agrees_and_rarely_rejects` in
    // `mixture_interval_measurement.rs`.
    assert!((0.0..=1.0).contains(&ppc.p_value), "p-value {}", ppc.p_value);
}
