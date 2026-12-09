//! Pulse and single-step sustained effects on a supplied or accepted `TemporalDag`, one design
//! per estimator.
//!
//! * `temporal.linear.adjustment`: the deterministic orthogonal-design series of
//!   `assurance/verification/conformance/response/temporal_dose_horizon`
//!   (`y_i = 1 + 2 t_(i-1) + 3 t_(i-2)`), whose lag-one contrast is exactly 2; the sustained
//!   window at one lag names the same estimand as the pulse. From `manufacturing_temporal.rs`.
//! * `bayesian.temporal.gcomp`: the noise-free `temporal_pulse` series
//!   (`defect_t = 0.9 pressure_(t-1)`) for the pulse and the seeded `temporal_sustained` series
//!   (`defect_t = 0.7 pressure_(t-2) + eps_t`) for the sustained window, both under
//!   `assurance/verification/conformance/bayesian`. From `bayesian.rs`.
//! * `temporal.glm_link_contrast` and `bayesian.temporal.glm_link_contrast`: the two-group
//!   logistic panel whose probability-scale contrast is `0.6 - 0.3`, in closed form for the
//!   frequentist route and as the push-forward of the Laplace posterior for the Bayesian one.
//!   From `temporal_glm_link_contrast_known_truth.rs` and
//!   `bayesian_temporal_glm_link_contrast_known_truth.rs`.
//! * `temporal.lagged_instrument` and `bayesian.temporal.lagged_instrument`: the exactly
//!   balanced instrument design whose Wald ratio is the structural effect 2. From
//!   `temporal_lagged_instrument_known_truth.rs` and
//!   `bayesian_temporal_lagged_instrument_known_truth.rs`.
//! * `bayesian.temporal.white_innovation_linear`: a declared white-innovation premise on an
//!   autoregressive treatment, whose posterior is the least-squares posterior of the lag-aligned
//!   regression. From `bayesian_temporal_white_innovation_known_truth.rs`.
//!
//! The pulse and the sustained window at the same single lag name the same estimand, so the
//! estimators that the sources pin on both queries share one truth.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "deterministic fixture counts are small and the 2x2 algebra uses textbook names"
)]

use std::sync::Arc;

use antecedent::estimate::InnovationWhitenessGate;
use antecedent::support::SupportQuery as Q;
use antecedent::validate::PredictiveCheckKind as FacadeKind;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, IdentifierId, InferenceMode, RefuteSuite, Study,
    StudyBuilder, StudyResult,
};
use antecedent_core::{
    CausalQuery, CausalSchemaBuilder, Lag, MeasurementSpec, RoleHint, SmallRoleSet,
    TemporalEffectQuery, TemporalPolicy, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, PanelData, PanelUnit, SamplingRegularity,
    TimeIndex, TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{TemporalDag, ensure_lagged};
use antecedent_prob::BayesLikelihood;

use crate::matrix_harness::{Case, Run};

fn with_graph(builder: StudyBuilder, graph: TemporalDag, case: &Case) -> StudyBuilder {
    if case.accepted() {
        builder.graph(AcceptedGraph::temporal_dag(graph))
    } else {
        builder.graph(graph)
    }
}

fn sustained_query_kind(case: &Case) -> Result<bool, String> {
    match case.query() {
        Q::PulseEffect => Ok(false),
        Q::SustainedEffect => Ok(true),
        _ => Err(case.no_design()),
    }
}

/// The explicit or accepted `TemporalDag` cases of a pulse or sustained query.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let sustained = sustained_query_kind(case)?;
    match case.estimator {
        EstimatorId::TemporalLinearAdjustment => Ok(dose_horizon(case, sustained)),
        EstimatorId::BayesianTemporalGcomp => Ok(bayesian_gcomp(case, sustained)),
        EstimatorId::TemporalGlmLinkContrast => Ok(glm_link(case, sustained, false)),
        EstimatorId::BayesianTemporalGlmLinkContrast => Ok(glm_link(case, sustained, true)),
        EstimatorId::TemporalLaggedInstrument => Ok(lagged_instrument(case, sustained, false)),
        EstimatorId::BayesianTemporalLaggedInstrument => {
            Ok(lagged_instrument(case, sustained, true))
        }
        EstimatorId::BayesianTemporalWhiteInnovation => Ok(white_innovation(case, sustained)),
        _ => Err(case.no_design()),
    }
}

// ---------------------------------------------------------------------------
// temporal.linear.adjustment: the dose-horizon orthogonal design.
// ---------------------------------------------------------------------------

fn dose_horizon_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/temporal_dose_horizon/expected.json"
    ))
    .unwrap()
}

fn dose_horizon_series() -> (TimeSeriesData, TemporalDag) {
    let fixture = dose_horizon_fixture();
    let n = usize::try_from(fixture["generation"]["n"].as_u64().unwrap()).unwrap();
    let t: Vec<f64> = (0..n)
        .map(|i| match i % 4 {
            0 | 2 => 0.0,
            1 => 1.0,
            _ => -1.0,
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 2.0 * i.checked_sub(1).map_or(0.0, |j| t[j])
                + 3.0 * i.checked_sub(2).map_or(0.0, |j| t[j])
        })
        .collect();

    let mut builder = CausalSchemaBuilder::new();
    builder
        .add_variable(
            "t",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    builder
        .add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    let schema = builder.build().unwrap();
    let columns = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(t), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let series = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();

    let mut graph = TemporalDag::empty();
    let t1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let t2 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(2)).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_directed(t2, y0).unwrap();
    (series, graph)
}

fn dose_horizon_query(sustained: bool) -> TemporalEffectQuery {
    if sustained {
        let mut q = TemporalEffectQuery::sustained(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            0,
            1.0,
        );
        q.policy = TemporalPolicy::sustained(-1, -1);
        q.horizon_steps = 1;
        q
    } else {
        TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
            .with_policy(TemporalPolicy::pulse(-1))
            .with_horizon_steps(1)
    }
}

fn dose_horizon(case: &Case, sustained: bool) -> Run {
    let (series, graph) = dose_horizon_series();
    let builder = with_graph(Study::series(series), graph, case)
        .temporal_query(dose_horizon_query(sustained))
        .bootstrap_replicates(0);
    Run::new(builder, 7, move |case, result| {
        let fixture = dose_horizon_fixture();
        let atol = fixture["tolerance"]["atol"].as_f64().unwrap();
        let key = if sustained { "sustained_effect_projection" } else { "pulse_effect_projection" };
        let truth = fixture["contract"][key]["contrast"].as_f64().unwrap();
        let ate = result.estimate().as_effect().unwrap().ate;
        // The structural contrast is exactly 2.0 on the orthogonal-design series.
        assert!((ate - 2.0).abs() < 1e-6, "ate={ate}");
        assert!((ate - truth).abs() <= atol, "{key}: ate={ate} truth={truth}");
        match case.suite() {
            RefuteSuite::None => {}
            RefuteSuite::Cheap => assert_cheap_refuters(result),
            _ => assert_full_refuters(result),
        }
    })
}

/// A cheap suite on a temporal-unfolded design runs the E-value alone: the overlap check is not
/// applicable to a lag-aligned design, and its per-run skip is a diagnostic. No analytic standard
/// error exists for a temporal estimate and no replicates run, so the E-value is not informative.
fn assert_cheap_refuters(result: &StudyResult) {
    let names: Vec<&str> = result.refutations.iter().map(|r| r.refuter.as_ref()).collect();
    assert_eq!(names, vec!["sensitivity.evalue"], "{names:?}");
    assert!(!result.refutations[0].informative);
    let skip = result
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == "refute.validator.not_applicable")
        .expect("the overlap skip is disclosed");
    assert!(
        skip.fields.iter().any(|(k, v)| k.as_ref() == "validator" && v.as_ref() == "overlap"),
        "{:?}",
        skip.fields
    );
}

/// The full suite runs the falsification then the stability group to completion; the
/// contiguous-window data subset refits the noise-free law exactly.
fn assert_full_refuters(result: &StudyResult) {
    let names: Vec<&str> = result.refutations.iter().map(|r| r.refuter.as_ref()).collect();
    assert_eq!(
        names,
        vec![
            "unobserved.common_cause",
            "sensitivity.evalue",
            "sensitivity.linear",
            "sensitivity.partial_linear",
            "sensitivity.nonparametric",
            "placebo.treatment",
            "random.common_cause",
            "dummy.outcome",
            "bootstrap.ci_coverage",
            "data.subset",
        ]
    );
    assert!(
        !result.diagnostics.iter().any(|d| {
            d.code.as_ref() == "refute.validator.failed"
                && d.fields.iter().any(|(key, value)| {
                    key.as_ref() == "reason" && value.contains("treatment_level_undeclared")
                })
        }),
        "no refuter may refuse the dose as an undeclared treatment level"
    );
    for (name, report) in names.iter().zip(result.refutations.iter()) {
        if *name == "sensitivity.linear" || *name == "sensitivity.partial_linear" {
            assert!((report.original_ate - 2.0).abs() < 1e-6, "{name}: {}", report.original_ate);
        }
    }
    let subset = result
        .refutations
        .iter()
        .find(|r| r.refuter.as_ref() == "data.subset")
        .expect("data.subset refuter must have run");
    assert!((subset.original_ate - 2.0).abs() < 1e-6, "{}", subset.original_ate);
    assert!((subset.refuted_ate - 2.0).abs() < 1e-6, "{}", subset.refuted_ate);
    assert!(subset.comparison.is_finite() && (0.0..=1.0).contains(&subset.comparison));
    assert!(subset.passed);
    assert_eq!(subset.replicates, 20);
}

// ---------------------------------------------------------------------------
// bayesian.temporal.gcomp: the pulse and sustained conformance series.
// ---------------------------------------------------------------------------

fn bayesian_fixture(sustained: bool) -> serde_json::Value {
    serde_json::from_str(if sustained {
        include_str!(
            "../../../../../assurance/verification/conformance/bayesian/temporal_sustained/expected.json"
        )
    } else {
        include_str!(
            "../../../../../assurance/verification/conformance/bayesian/temporal_pulse/expected.json"
        )
    })
    .unwrap()
}

fn two_variable_schema() -> antecedent_core::CausalSchema {
    let mut b = CausalSchemaBuilder::new();
    b.add_variable(
        "pressure",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.add_variable(
        "defect",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.build().unwrap()
}

fn hourly_series(pressure: Vec<f64>, defect: Vec<f64>) -> TimeSeriesData {
    let n = pressure.len();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                Arc::from(pressure),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(1),
                Arc::from(defect),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(two_variable_schema(), cols, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex {
            regularity: SamplingRegularity::Regular { interval_ns: 3_600_000_000_000 },
            length: n,
        },
    )
    .unwrap()
}

/// The `temporal_pulse` series and lag-1 graph: `defect_t = ate pressure_(t-1)`,
/// `pressure_t = sin(0.04 t)`.
fn pulse_scm_series(n: usize, true_ate: f64) -> (TimeSeriesData, TemporalDag) {
    let mut pressure = vec![0.0; n];
    let mut defect = vec![0.0; n];
    for t in 1..n {
        pressure[t] = ((t as f64) * 0.04).sin();
        defect[t] = true_ate * pressure[t - 1];
    }
    let mut g = TemporalDag::empty();
    let p1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let d0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(p1, d0).unwrap();
    (hourly_series(pressure, defect), g)
}

/// The pulse series is noise free, so the conjugate posterior mean sits within this of the
/// generating coefficient.
const PULSE_EXACT_TOL: f64 = 1e-3;

/// Fixed-seed generator so the sustained series' additive noise is exactly reproducible.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform double in `(0, 1]`.
    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let v = (bits as f64) / (1u64 << 53) as f64;
        1.0 - v
    }

    /// Standard-normal sample via Box-Muller.
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

const SUSTAINED_NOISE_SD: f64 = 0.05;
const SUSTAINED_NOISE_SEED: u64 = 0xA5EC_0DEF_5EED_0002;

/// The `temporal_sustained` series and lag-2 graph: `defect_t = 0.7 pressure_(t-2) + eps_t`
/// with `eps` of standard deviation 0.05 from a fixed-seed stream.
fn sustained_scm_series(n: usize, true_effect: f64) -> (TimeSeriesData, TemporalDag) {
    let mut pressure = vec![0.0; n];
    let mut defect = vec![0.0; n];
    let mut rng = SplitMix64(SUSTAINED_NOISE_SEED);
    let noise: Vec<f64> = (0..n).map(|_| SUSTAINED_NOISE_SD * rng.next_gaussian()).collect();
    for t in 2..n {
        pressure[t] = ((t as f64) * 0.04).sin();
        defect[t] = true_effect * pressure[t - 2] + noise[t];
    }
    pressure[0] = 0.0;
    pressure[1] = (0.04_f64).sin();
    let mut g = TemporalDag::empty();
    let p2 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(2)).unwrap();
    let d0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(p2, d0).unwrap();
    (hourly_series(pressure, defect), g)
}

fn bayesian_gcomp(case: &Case, sustained: bool) -> Run {
    let expected = bayesian_fixture(sustained);
    let true_ate = expected["expected_ate"].as_f64().unwrap();
    let n = usize::try_from(expected["n"].as_u64().unwrap()).unwrap();
    let n_draws = usize::try_from(expected["n_draws"].as_u64().unwrap()).unwrap();
    let (series, graph, query) = if sustained {
        let (series, graph) = sustained_scm_series(n, true_ate);
        let query = TemporalEffectQuery::sustained(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            -2,
            1.0,
        )
        .with_policy(TemporalPolicy::sustained(-2, -2))
        .with_horizon_steps(1);
        (series, graph, query)
    } else {
        let (series, graph) = pulse_scm_series(n, true_ate);
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1);
        (series, graph, query)
    };
    let builder = with_graph(Study::series(series), graph, case)
        .temporal_query(query)
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(n_draws).prior_scale(100.0),
        ))
        .bootstrap_replicates(0);
    Run::new(builder, 42, move |case, result| {
        let expected = bayesian_fixture(sustained);
        let tol = expected["tolerance"].as_f64().unwrap();
        let post = result.posterior.as_ref().expect("posterior");
        let mean = post.summaries.mean[post.effect_column().unwrap()];
        assert!((mean - true_ate).abs() < tol, "mean={mean} expected={true_ate}");
        let names: Vec<&str> = result.refutations.iter().map(|r| r.refuter.as_ref()).collect();
        let has_check = |kind| result.predictive_checks.iter().any(|c| c.kind == kind);
        if sustained {
            // Noise sd 0.05 gives a slope standard error of about 0.0035, so the mean stays
            // within 0.01 of 0.7; the 0.05 band would also admit a lag-1 or shrunk estimate.
            assert!((mean - true_ate).abs() < 0.01, "mean={mean}");
        } else {
            assert!((mean - true_ate).abs() < PULSE_EXACT_TOL, "noise-free mean={mean}");
        }
        match case.suite() {
            RefuteSuite::None => {
                assert!(names.is_empty(), "{names:?}");
                assert!(result.predictive_checks.is_empty());
            }
            suite => {
                assert!(has_check(FacadeKind::Prior), "prior PPC must run");
                assert!(has_check(FacadeKind::Posterior), "posterior PPC must run");
                if sustained {
                    assert!(names.contains(&"prior_predictive"), "{names:?}");
                    assert!(names.contains(&"posterior_predictive"), "{names:?}");
                    assert!(result.refutations.iter().all(|r| r.comparison.is_finite()));
                    // Prior sensitivity is full-only; cheap must not add it.
                    assert_eq!(
                        names.iter().any(|name| name.contains("prior_sensitivity")),
                        suite == RefuteSuite::Full,
                        "{names:?}"
                    );
                } else {
                    assert!(names.contains(&"sensitivity.evalue"), "{names:?}");
                    assert!(!names.contains(&"overlap.assessment"), "{names:?}");
                    assert_eq!(names.contains(&"data.subset"), suite == RefuteSuite::Full);
                    assert_eq!(
                        post.prior_sensitivity.is_some(),
                        suite == RefuteSuite::Full,
                        "prior sensitivity runs under full only"
                    );
                }
                if sustained && suite == RefuteSuite::Full {
                    let subset = result
                        .refutations
                        .iter()
                        .find(|r| r.refuter.as_ref() == "data.subset")
                        .expect("data.subset refuter must have run under full");
                    assert!(
                        (subset.original_ate - 0.703_788_026_715_305_8).abs() < 1e-9,
                        "{}",
                        subset.original_ate
                    );
                    assert!(
                        (subset.refuted_ate - 0.702_501_070_382_850_9).abs() < 1e-6,
                        "{}",
                        subset.refuted_ate
                    );
                    assert!(
                        (subset.comparison - 0.627_739_960_950_259_2).abs() < 1e-6,
                        "{}",
                        subset.comparison
                    );
                    assert!(subset.passed);
                    assert_eq!(subset.replicates, 20);
                    assert!(
                        result
                            .refutations
                            .iter()
                            .any(|r| r.refuter.as_ref() == "bootstrap.ci_coverage")
                    );
                }
            }
        }
    })
}

// ---------------------------------------------------------------------------
// The two-group logistic panel: glm link contrast.
// ---------------------------------------------------------------------------

const GROUP: usize = 100;
const UNTREATED_RESPONDERS: usize = 30;
const TREATED_RESPONDERS: usize = 60;
const STEPS: usize = 3;
const PRIOR_SD: f64 = 1.0;
const GLM_DRAWS: usize = 8000;
const REFERENCE_DRAWS: usize = 400_000;

struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Each unit: `x = [x0, 0, 0]`, `y = [0, y1, 0]`; the decision row is the second one.
fn panel() -> PanelData {
    let mut members = Vec::new();
    for (treated, responders) in [(0.0, UNTREATED_RESPONDERS), (1.0, TREATED_RESPONDERS)] {
        for index in 0..GROUP {
            let mut x = vec![0.0; STEPS];
            let mut c = vec![0.0; STEPS];
            let mut y = vec![0.0; STEPS];
            x[0] = treated;
            c[0] = if index % 2 == 0 { 1.0 } else { -1.0 };
            y[1] = f64::from(u8::from(index < responders));
            let series = TimeSeriesData::from_f64_columns(
                [("x", x.as_slice()), ("c", c.as_slice()), ("y", y.as_slice())],
                1,
            )
            .unwrap();
            members.push(PanelUnit { unit_id: u32::try_from(members.len()).unwrap(), series });
        }
    }
    PanelData::try_new(Arc::from(members)).unwrap()
}

/// `c_{t-1} -> x_{t-1}`, `c_{t-1} -> y_t`, `x_{t-1} -> y_t`.
fn panel_graph() -> TemporalDag {
    let mut g = TemporalDag::empty();
    let c1 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::from_raw(1)).unwrap();
    let x1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(c1, x1).unwrap();
    g.insert_directed(c1, y0).unwrap();
    g.insert_directed(x1, y0).unwrap();
    g
}

fn panel_query(sustained: bool) -> CausalQuery {
    let base = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(2), 1.0)
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1));
    CausalQuery::TemporalEffect(if sustained {
        base.with_policy(TemporalPolicy::sustained(-1, -1))
    } else {
        base.with_policy(TemporalPolicy::pulse(-1))
    })
}

/// Newton mode and Hessian of the logistic log posterior under the `N(0, PRIOR_SD^2)` prior.
fn mode_and_hessian() -> ([f64; 2], [[f64; 2]; 2]) {
    let n = GROUP as f64;
    let (s0, s1) = (UNTREATED_RESPONDERS as f64, TREATED_RESPONDERS as f64);
    let prec = 1.0 / (PRIOR_SD * PRIOR_SD);
    let hessian = |b: &[f64; 2]| {
        let (p0, p1) = (sigmoid(b[0]), sigmoid(b[0] + b[1]));
        let (w0, w1) = (p0 * (1.0 - p0), p1 * (1.0 - p1));
        [[n * w0 + n * w1 + prec, n * w1], [n * w1, n * w1 + prec]]
    };
    let mut b = [0.0_f64; 2];
    for _ in 0..100 {
        let (p0, p1) = (sigmoid(b[0]), sigmoid(b[0] + b[1]));
        let g = [(s0 - n * p0) + (s1 - n * p1) - prec * b[0], (s1 - n * p1) - prec * b[1]];
        let h = hessian(&b);
        let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
        b[0] += (h[1][1] * g[0] - h[0][1] * g[1]) / det;
        b[1] += (h[0][0] * g[1] - h[1][0] * g[0]) / det;
    }
    (b, hessian(&b))
}

/// Mean and standard deviation of the contrast under `N(mode, H^-1)` from a long reference
/// sample.
fn reference_posterior() -> (f64, f64) {
    let (mode, h) = mode_and_hessian();
    let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
    let cov = [[h[1][1] / det, -h[0][1] / det], [-h[1][0] / det, h[0][0] / det]];
    let l00 = cov[0][0].sqrt();
    let l10 = cov[1][0] / l00;
    let l11 = (cov[1][1] - l10 * l10).sqrt();
    // The covariate is balanced within each group and within responders, so its score at zero
    // vanishes, the mode has a zero coefficient, and its Hessian block is decoupled.
    let n = GROUP as f64;
    let (p0, p1) = (sigmoid(mode[0]), sigmoid(mode[0] + mode[1]));
    let c_sd =
        (n * p0 * (1.0 - p0) + n * p1 * (1.0 - p1) + 1.0 / (PRIOR_SD * PRIOR_SD)).recip().sqrt();
    let mut rng = Lcg(7);
    let (mut sum, mut sum_sq) = (0.0, 0.0);
    for _ in 0..REFERENCE_DRAWS {
        let (z0, z1) = (rng.normal(), rng.normal());
        let b0 = mode[0] + l00 * z0;
        let b1 = mode[1] + l10 * z0 + l11 * z1;
        let bc = c_sd * rng.normal();
        // The covariate is +1 on half the rows and -1 on the other half.
        let contrast = 0.5
            * ((sigmoid(b0 + b1 + bc) - sigmoid(b0 + bc))
                + (sigmoid(b0 + b1 - bc) - sigmoid(b0 - bc)));
        sum += contrast;
        sum_sq += contrast * contrast;
    }
    let n = REFERENCE_DRAWS as f64;
    let mean = sum / n;
    (mean, (sum_sq / n - mean * mean).sqrt())
}

fn glm_link(case: &Case, sustained: bool, bayesian: bool) -> Run {
    let base = with_graph(Study::panel(panel()), panel_graph(), case)
        .query(panel_query(sustained))
        .estimator(case.estimator)
        .bootstrap_replicates(0);
    if !bayesian {
        let builder = base.inference(InferenceMode::Frequentist);
        return Run::new(builder, 4, |_, result| {
            let (p0, p1, n) = (
                UNTREATED_RESPONDERS as f64 / GROUP as f64,
                TREATED_RESPONDERS as f64 / GROUP as f64,
                GROUP as f64,
            );
            let truth = p1 - p0;
            let truth_se = (p1 * (1.0 - p1) / n + p0 * (1.0 - p0) / n).sqrt();
            let estimate = result.estimate().as_effect().unwrap();
            assert!((estimate.ate - truth).abs() < 1e-8, "{}", estimate.ate);
            assert!(
                (estimate.se_analytic() - truth_se).abs() < 1e-8,
                "se {} vs {truth_se}",
                estimate.se_analytic()
            );
            assert!(result.posterior.is_none(), "frequentist route");
        });
    }
    let config = BayesianConfig::laplace()
        .likelihood(BayesLikelihood::BernoulliLogit)
        .prior_scale(PRIOR_SD)
        .n_draws(GLM_DRAWS);
    let builder = base.inference(InferenceMode::Bayesian(config));
    Run::new(builder, 4, |_, result| {
        let (reference_mean, reference_sd) = reference_posterior();
        // The N(0, 1) prior shrinks the logit coefficients, so the contrast at the mode lies
        // below the observed proportions' difference 0.3 and above the half-way point 0.2.
        let (mode, _) = mode_and_hessian();
        let at_mode = sigmoid(mode[0] + mode[1]) - sigmoid(mode[0]);
        assert!(at_mode > 0.2 && at_mode < 0.3, "{at_mode}");
        let mean_tolerance = 6.0 * reference_sd / (GLM_DRAWS as f64).sqrt()
            + 5.0 * reference_sd / (REFERENCE_DRAWS as f64).sqrt();
        let posterior = result.posterior.as_ref().expect("a Bayesian study keeps draws");
        let column = posterior.effect_column().unwrap();
        let mean = posterior.summaries.mean[column];
        let sd = posterior.summaries.sd[column];
        assert!(
            (mean - reference_mean).abs() < mean_tolerance,
            "mean {mean} vs reference {reference_mean} (+/- {mean_tolerance})"
        );
        assert!((sd / reference_sd - 1.0).abs() < 0.1, "sd {sd} vs reference {reference_sd}");
        assert_eq!(posterior.draws.n_draws, GLM_DRAWS);
    })
}

// ---------------------------------------------------------------------------
// The exactly balanced lagged-instrument design.
// ---------------------------------------------------------------------------

/// Rows: `ROWS` aligned Wald rows (a multiple of the period 4) plus horizon 1 plus lag 1.
const ROWS: usize = 400;
const N: usize = ROWS + 2;
const X: u32 = 0;
const Y: u32 = 1;
const Z: u32 = 2;
const U: u32 = 3;
const STRUCTURAL: f64 = 2.0;
const IV_DRAWS: usize = 4000;

/// `x_s = 0.9 z_{s-1} + 0.8 u_s + 0.3 w_{s-1}`, `y_t = 2 x_{t-1} + u_{t-1} + 0.3 w_{t-2}`.
fn iv_columns() -> [Vec<f64>; 4] {
    let cosine = [1.0, 0.0, -1.0, 0.0];
    let sine = [0.0, 1.0, 0.0, -1.0];
    let z: Vec<f64> = (0..N).map(|s| cosine[s % 4]).collect();
    let u: Vec<f64> = (0..N).map(|s| if s % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let x: Vec<f64> =
        (0..N).map(|s| 0.9 * cosine[(s + 3) % 4] + 0.8 * u[s] + 0.3 * sine[(s + 3) % 4]).collect();
    let y: Vec<f64> = (0..N)
        .map(|t| if t == 0 { 0.0 } else { 2.0 * x[t - 1] + u[t - 1] + 0.3 * sine[(t + 2) % 4] })
        .collect();
    [x, y, z, u]
}

fn iv_data(columns: &[Vec<f64>; 4]) -> TimeSeriesData {
    TimeSeriesData::from_f64_columns(
        [
            ("x", columns[0].as_slice()),
            ("y", columns[1].as_slice()),
            ("z", columns[2].as_slice()),
            ("u", columns[3].as_slice()),
        ],
        1,
    )
    .unwrap()
}

/// `z_{t-2} -> x_{t-1} -> y_t`, `u_{t-1} -> x_{t-1}`, `u_{t-1} -> y_t`.
fn iv_graph() -> TemporalDag {
    let mut g = TemporalDag::empty();
    let mut node = |variable: u32, lag: u32| {
        ensure_lagged(&mut g, VariableId::from_raw(variable), Lag::from_raw(lag)).unwrap()
    };
    let (z2, x1, y0, u1) = (node(Z, 2), node(X, 1), node(Y, 0), node(U, 1));
    g.insert_directed(z2, x1).unwrap();
    g.insert_directed(x1, y0).unwrap();
    g.insert_directed(u1, x1).unwrap();
    g.insert_directed(u1, y0).unwrap();
    g
}

fn iv_query(sustained: bool) -> CausalQuery {
    let base = TemporalEffectQuery::pulse(VariableId::from_raw(X), VariableId::from_raw(Y), 1.0)
        .with_horizon_steps(1);
    CausalQuery::TemporalEffect(if sustained {
        base.with_policy(TemporalPolicy::sustained(-1, -1))
    } else {
        base.with_policy(TemporalPolicy::pulse(-1))
    })
}

/// Wald ratio, its homoskedastic standard error, and the relative first-stage standard error
/// `se_pi / pi`, over rows `k = 0..ROWS` pairing `z_k`, `x_{k+1}` and `y_{k+2}`.
fn closed_form(columns: &[Vec<f64>; 4]) -> (f64, f64, f64) {
    let pick =
        |c: &[f64], offset: usize| -> Vec<f64> { (0..ROWS).map(|k| c[k + offset]).collect() };
    let (zs, xs, ys) = (pick(&columns[2], 0), pick(&columns[0], 1), pick(&columns[1], 2));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (zm, xm, ym) = (mean(&zs), mean(&xs), mean(&ys));
    let szz: f64 = zs.iter().map(|z| (z - zm).powi(2)).sum();
    let szx: f64 = zs.iter().zip(&xs).map(|(z, x)| (z - zm) * (x - xm)).sum();
    let szy: f64 = zs.iter().zip(&ys).map(|(z, y)| (z - zm) * (y - ym)).sum();
    let effect = szy / szx;
    let df = (ROWS - 2) as f64;
    let structural_rss: f64 =
        xs.iter().zip(&ys).map(|(x, y)| (y - (ym - effect * xm) - effect * x).powi(2)).sum();
    let se = (structural_rss / df * szz / (szx * szx)).sqrt();
    let pi = szx / szz;
    let first_stage_rss: f64 =
        zs.iter().zip(&xs).map(|(z, x)| (x - xm - pi * (z - zm)).powi(2)).sum();
    let relative_pi_se = (first_stage_rss / df / szz).sqrt() / pi.abs();
    (effect, se, relative_pi_se)
}

fn lagged_instrument(case: &Case, sustained: bool, bayesian: bool) -> Run {
    let columns = iv_columns();
    let base = with_graph(Study::series(iv_data(&columns)), iv_graph(), case)
        .query(iv_query(sustained))
        .identifier(IdentifierId::TemporalIvUnfolded)
        .estimator(case.estimator)
        .bootstrap_replicates(0);
    if !bayesian {
        let builder = base.inference(InferenceMode::Frequentist);
        return Run::new(builder, 2, move |_, result| {
            let (wald, wald_se, _) = closed_form(&columns);
            assert!((wald - STRUCTURAL).abs() < 1e-9, "the balanced design must be exact: {wald}");
            assert!(wald_se > 0.0);
            let estimate = result.estimate().as_effect().unwrap();
            assert!((estimate.ate - STRUCTURAL).abs() < 1e-9, "{}", estimate.ate);
            assert!(
                (estimate.se_analytic() - wald_se).abs() < 1e-9,
                "se {} vs {wald_se}",
                estimate.se_analytic()
            );
            assert!(result.posterior.is_none(), "frequentist route");
        });
    }
    let builder = base.inference(InferenceMode::Bayesian(
        BayesianConfig::conjugate().prior_scale(1.0e3).n_draws(IV_DRAWS),
    ));
    Run::new(builder, 2, move |_, result| {
        let (wald, wald_se, relative_pi_se) = closed_form(&columns);
        assert!((wald - STRUCTURAL).abs() < 1e-9, "the balanced design must be exact: {wald}");
        assert!(wald_se > 0.0);
        let tolerance = 6.0 * wald_se / (IV_DRAWS as f64).sqrt()
            + 2.0 * STRUCTURAL * relative_pi_se * relative_pi_se
            + 1e-6;
        let posterior = result.posterior.as_ref().expect("a Bayesian study keeps draws");
        let column = posterior.effect_column().unwrap();
        let mean = posterior.summaries.mean[column];
        assert!((mean - STRUCTURAL).abs() < tolerance, "mean {mean} (+/- {tolerance})");
        assert!(
            posterior.summaries.q025[column] < STRUCTURAL
                && STRUCTURAL < posterior.summaries.q975[column],
            "the 95% interval must cover the structural effect"
        );
        assert_eq!(posterior.draws.n_draws, IV_DRAWS);
    })
}

// ---------------------------------------------------------------------------
// A declared white-innovation premise.
// ---------------------------------------------------------------------------

const WHITE_N: usize = 400;
const WHITE_DRAWS: usize = 20_000;

/// `x_t = 0.5 x_{t-1} + noise`, `y_t = 0.8 x_{t-1} + e_t` with `e` iid normal.
fn white_series() -> (Vec<f64>, Vec<f64>) {
    let mut rng = Lcg(2);
    let (mut x, mut y) = (vec![0.0; WHITE_N], vec![0.0; WHITE_N]);
    let mut previous = 0.0_f64;
    for t in 0..WHITE_N {
        previous = 0.5 * previous + rng.normal();
        x[t] = previous;
        y[t] = if t > 0 { 0.8 * x[t - 1] } else { 0.0 } + rng.normal();
    }
    (x, y)
}

/// Least-squares coefficient on `x_{t-1}`, its standard error and `Sxx` for rows `t = 1..N`.
fn ols(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = (WHITE_N - 1) as f64;
    let (xs, ys) = (&x[..WHITE_N - 1], &y[1..]);
    let (xm, ym) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let sxx: f64 = xs.iter().map(|v| (v - xm).powi(2)).sum();
    let sxy: f64 = xs.iter().zip(ys).map(|(a, b)| (a - xm) * (b - ym)).sum();
    let beta = sxy / sxx;
    let rss: f64 = xs.iter().zip(ys).map(|(a, b)| (b - ym - beta * (a - xm)).powi(2)).sum();
    (beta, (rss / (n - 2.0) / sxx).sqrt(), sxx)
}

/// `x_{t-1} -> y_t`.
fn white_graph() -> TemporalDag {
    let mut g = TemporalDag::empty();
    let x1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(x1, y0).unwrap();
    g
}

fn white_innovation(case: &Case, sustained: bool) -> Run {
    let (x, y) = white_series();
    let data =
        TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap();
    // The premise is the one way to reach this estimator: the dispatch guard refuses a bare
    // estimator selection naming it.
    let config = BayesianConfig::conjugate()
        .n_draws(WHITE_DRAWS)
        .prior_scale(1.0e3)
        .white_innovation(InnovationWhitenessGate { max_lag: 6, level: 0.01 });
    let builder = with_graph(Study::series(data), white_graph(), case)
        .query(iv_white_query(sustained))
        .inference(InferenceMode::Bayesian(config))
        .bootstrap_replicates(0);
    Run::new(builder, 11, move |_, result| {
        let (beta, se, sxx) = ols(&x, &y);
        let mean_tolerance =
            5.0 * se / (WHITE_DRAWS as f64).sqrt() + beta.abs() / (1.0e6 * sxx) + 1e-9;
        let expected_sd = se * (397.0_f64 / 395.0).sqrt();
        let posterior = result.posterior.as_ref().expect("a Bayesian study keeps draws");
        let column = posterior.effect_column().unwrap();
        let mean = posterior.summaries.mean[column];
        let sd = posterior.summaries.sd[column];
        assert!(
            (mean - beta).abs() < mean_tolerance,
            "mean {mean} vs least squares {beta} (+/- {mean_tolerance})"
        );
        assert!((sd / expected_sd - 1.0).abs() < 0.05, "sd {sd} vs closed form {expected_sd}");
        assert!(
            posterior.diagnostics.notes.iter().any(|n| n.starts_with("white_innovation")),
            "the residual whiteness test must be recorded"
        );
        assert_eq!(posterior.draws.n_draws, WHITE_DRAWS);
    })
}

fn iv_white_query(sustained: bool) -> CausalQuery {
    let base = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_horizon_steps(1);
    CausalQuery::TemporalEffect(if sustained {
        base.with_policy(TemporalPolicy::sustained(-1, -1))
    } else {
        base.with_policy(TemporalPolicy::pulse(-1))
    })
}
