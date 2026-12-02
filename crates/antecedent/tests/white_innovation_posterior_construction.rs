//! Independent construction check of the untempered white-innovation posterior.
//!
//! Under the declared premise the lag-aligned rows `y_t = b0 + b1 x_{t-1} + e_t`, `e_t ~ N(0, s2)`,
//! are independent Gaussian terms, so with the isotropic coefficient prior `b | s2 ~ N(0, s2 c0^2 I)`
//! and the weakly informative `s2 ~ Inv-Gamma(1e-3, 1e-3)` the posterior is the exact
//! Normal-Inverse-Gamma one:
//!
//! ```text
//! P  = X'X + I / c0^2,   Vn = P^-1,   mn = Vn X'y,
//! an = a0 + n / 2,       bn = b0 + (y'y - mn' X'y) / 2,
//! ```
//!
//! and the marginal of `b1` is Student-t with `2 an` degrees of freedom, location `mn[1]` and
//! `Var(b1) = bn / (an - 1) * Vn[1][1]`. The reference below forms these from the raw series with
//! explicit 2 x 2 algebra; the prior scale is small enough (`c0 = 0.1`) that the posterior is visibly
//! shrunk away from least squares, so a flat or tempered construction cannot pass.
//!
//! The route publishes `DRAWS` independent exact draws, so the published summaries are Monte Carlo
//! estimates. Tolerances are Monte Carlo standard errors, not loosened constants: the mean is within
//! `5 sd / sqrt(DRAWS)` (the standard error of a mean of independent draws is `sd / sqrt(DRAWS)`)
//! and the standard deviation within `4 / sqrt(DRAWS)` relative (the relative standard error of a
//! near-Gaussian sample standard deviation is `1 / sqrt(2 DRAWS)`, so the bound is 5.6 standard
//! errors). The draws are seeded, so the outcome is deterministic.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "integration test builds deterministic fixtures from small counts"
)]

use std::sync::Arc;

use antecedent::estimate::InnovationWhitenessGate;
use antecedent::support::{Construction, SupportStructure, SupportValidation, construction_cells};
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    Assumption, CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Lag, ResponseFunctional,
    ResponseIdentification, ResponseQuery, ResponseValue, TemporalEffectQuery, TemporalPolicy,
    TemporalResponseSpec, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};

const N: usize = 400;
const DRAWS: usize = 200_000;
/// Draws of the cells that also run a validation suite, which re-runs the whole executor.
const MATRIX_DRAWS: usize = 20_000;
/// Isotropic coefficient prior scale: `V0 = PRIOR_SCALE^2 I`.
const PRIOR_SCALE: f64 = 0.1;
/// Inverse-Gamma shape and scale of the weakly informative residual-variance prior.
const A0: f64 = 1e-3;
const B0: f64 = 1e-3;
const ASSUMPTION: &str = "bayes.temporal.white_innovation_likelihood";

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

/// `x_t = 0.5 x_{t-1} + noise`, `y_t = 0.8 x_{t-1} + e_t` with `e` white.
fn series() -> (Vec<f64>, Vec<f64>) {
    let mut rng = Lcg(2);
    let (mut x, mut y) = (vec![0.0; N], vec![0.0; N]);
    let mut previous = 0.0_f64;
    for t in 0..N {
        previous = 0.5 * previous + rng.normal();
        x[t] = previous;
        y[t] = if t > 0 { 0.8 * x[t - 1] } else { 0.0 } + rng.normal();
    }
    (x, y)
}

fn lag_one_graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph
}

/// The exact Normal-Inverse-Gamma posterior of the slope on `x_{t-1}` and of the line `b0 + b1 d`
/// at `dose`, for rows `t = 1..N`: `(mean, sd)` of each, and the least-squares slope.
struct Exact {
    slope: (f64, f64),
    least_squares: f64,
    /// `(m0, m1)` and `Vn`, `bn / (an - 1)` for lines at other doses.
    location: (f64, f64),
    covariance: (f64, f64, f64),
    scale: f64,
}

impl Exact {
    fn line(&self, dose: f64) -> (f64, f64) {
        let (v00, v01, v11) = self.covariance;
        let mean = self.location.0 + self.location.1 * dose;
        let variance = self.scale * (v00 + 2.0 * dose * v01 + dose * dose * v11);
        (mean, variance.sqrt())
    }
}

fn exact_posterior(x: &[f64], y: &[f64]) -> Exact {
    let n = (N - 1) as f64;
    let (xs, ys) = (&x[..N - 1], &y[1..]);
    let sx: f64 = xs.iter().sum();
    let sxx: f64 = xs.iter().map(|v| v * v).sum();
    let sy: f64 = ys.iter().sum();
    let sxy: f64 = xs.iter().zip(ys).map(|(a, b)| a * b).sum();
    let syy: f64 = ys.iter().map(|v| v * v).sum();
    // P = X'X + I / c0^2 and its inverse.
    let ridge = 1.0 / (PRIOR_SCALE * PRIOR_SCALE);
    let (p00, p01, p11) = (n + ridge, sx, sxx + ridge);
    let det = p00 * p11 - p01 * p01;
    let (v00, v01, v11) = (p11 / det, -p01 / det, p00 / det);
    let m0 = v00 * sy + v01 * sxy;
    let m1 = v01 * sy + v11 * sxy;
    let a_n = A0 + n / 2.0;
    let b_n = B0 + (syy - (m0 * sy + m1 * sxy)) / 2.0;
    let scale = b_n / (a_n - 1.0);
    // Unpenalised slope from X'X b = X'y.
    let det_ols = n * sxx - sx * sx;
    Exact {
        slope: (m1, (scale * v11).sqrt()),
        least_squares: (n * sxy - sx * sy) / det_ols,
        location: (m0, m1),
        covariance: (v00, v01, v11),
        scale,
    }
}

fn has_white_innovation_assumption(posterior: &antecedent::CausalPosterior) -> bool {
    posterior.assumptions.entries.iter().any(|record| {
        matches!(
            &record.assumption,
            Assumption::ParametricRestriction(p) if p.id.as_ref() == ASSUMPTION
        )
    })
}

/// Run the cell `<kind>/TemporalDag/<structure>/Bayesian/<validation>` of the white-innovation
/// posterior and compare what it publishes with the exact posterior. A pulse and a one-step
/// sustained effect read the slope; a response curve reads the line `b0 + b1 x` on its grid.
fn check_cell(kind: &str, accepted: bool, suite: RefuteSuite, validation: &str, draws: usize) {
    let (x, y) = series();
    let exact = exact_posterior(&x, &y);
    let structure = if accepted { "accepted" } else { "explicit" };
    let id = format!(
        "{kind}/TemporalDag/{structure}/Bayesian/{validation}#untempered_white_innovation_posterior"
    );
    let data =
        TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap();
    let grid = [0.0_f64, 1.0];
    let query = match kind {
        "PulseEffect" => CausalQuery::TemporalEffect(
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1),
        ),
        "SustainedEffect" => CausalQuery::TemporalEffect(
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::sustained(-1, -1))
                .with_horizon_steps(1),
        ),
        _ => CausalQuery::Response(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: VariableId::from_raw(1),
                treatment: ContinuousDomain::new(
                    VariableId::from_raw(0),
                    GridSpec::Values(Arc::from(grid.to_vec())),
                ),
            })
            .with_temporal(
                TemporalResponseSpec::new(vec![1], TemporalPolicy::pulse(-1), None).unwrap(),
            ),
        ),
    };
    let config = BayesianConfig::conjugate()
        .n_draws(draws)
        .prior_scale(PRIOR_SCALE)
        .white_innovation(InnovationWhitenessGate { max_lag: 6, level: 0.01 });
    let builder = Study::series(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::temporal_dag(lag_one_graph()))
    } else {
        builder.graph(lag_one_graph())
    };
    let result = builder
        .query(query)
        .inference(InferenceMode::Bayesian(config))
        .refute(suite)
        .bootstrap_replicates(0)
        .build()
        .unwrap_or_else(|e| panic!("{id}: build: {e}"))
        .run(&ExecutionContext::for_tests(11))
        .unwrap_or_else(|e| panic!("{id}: run: {e}"));
    assert_eq!(
        result.unit().map(antecedent::support::UnitRef::record_id).as_deref(),
        Some(id.as_str())
    );
    antecedent::evidence_unit!("construction", &id);
    let root = (draws as f64).sqrt();

    if kind == "ResponseCurve" {
        let values = match &result.response().expect("a response").estimate {
            ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) => {
                mean.to_vec()
            }
            other => panic!("{id}: expected a published surface, got {other:?}"),
        };
        assert_eq!(values.len(), grid.len(), "{id}");
        for (value, dose) in values.iter().zip(grid) {
            let (ref_mean, ref_sd) = exact.line(dose);
            assert!(
                (value - ref_mean).abs() < 5.0 * ref_sd / root,
                "{id}: curve at {dose}: {value} vs exact {ref_mean}"
            );
        }
        return;
    }
    let posterior = result.posterior.as_ref().expect("a Bayesian study retains its posterior");
    assert!(has_white_innovation_assumption(posterior), "{id}");
    assert_eq!(posterior.draws.n_draws, draws, "{id}");
    let column = posterior.effect_column().expect("effect column");
    let (mean, sd) = (posterior.summaries.mean[column], posterior.summaries.sd[column]);
    let (ref_mean, ref_sd) = exact.slope;
    if validation == "none" && !accepted {
        // The prior is informative enough that the exact posterior is far from least squares in
        // Monte Carlo units, so neither a flat-prior nor a tempered fit can match the reference.
        assert!(
            (ref_mean - exact.least_squares).abs() > 20.0 * ref_sd / root,
            "{id}: shrinkage {ref_mean} vs {}",
            exact.least_squares
        );
    }
    assert!((mean - ref_mean).abs() < 5.0 * ref_sd / root, "{id}: mean {mean} vs exact {ref_mean}");
    assert!((sd / ref_sd - 1.0).abs() < 4.0 / root, "{id}: sd {sd} vs exact {ref_sd}");
}

#[test]
fn the_untempered_posterior_is_the_exact_normal_inverse_gamma_posterior_of_the_lag_window() {
    // The cell the check was written for, at its full draw count and its shrinkage guard.
    check_cell("PulseEffect", false, RefuteSuite::None, "none", DRAWS);
    // Every other cell of the construction's scope at a draw count that keeps validation cheap.
    let cells = construction_cells(Construction::UntemperedWhiteInnovationPosterior);
    assert!(!cells.is_empty(), "the construction applies to no coordinate");
    for cell in cells {
        let (kind, validation) = (cell.query.as_str(), cell.validation.as_str());
        let accepted = match cell.structure {
            SupportStructure::Explicit => false,
            SupportStructure::Accepted => true,
            other => panic!("{cell:?}: no fixture supplies the {other:?} structure"),
        };
        if kind == "PulseEffect" && !accepted && validation == "none" {
            continue;
        }
        check_cell(kind, accepted, suite(cell.validation), validation, MATRIX_DRAWS);
    }
}

fn suite(validation: SupportValidation) -> RefuteSuite {
    match validation {
        SupportValidation::None => RefuteSuite::None,
        SupportValidation::Cheap => RefuteSuite::Cheap,
        SupportValidation::Full => RefuteSuite::Full,
        other => panic!("no refutation suite for {other:?}"),
    }
}
