//! Programmable interventions: value expressions compiled into overlays and executed by
//! the shared column kernel, with dependency validation and per-route support.
#![allow(
    clippy::float_cmp,
    reason = "the kernel is bit-identical to the interpreter and to hand arithmetic, so equality is exact"
)]

use std::sync::Arc;

use antecedent_core::{CausalRng, ExecutionContext, Intervention, ValueExpr, VariableId};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, ConditionEvidence, MechanismSlot,
    MechanismWorkspace, ValueBatch, sample_conditional_interventional_reported,
    sample_interventional, sample_observational,
};

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn model(n: u32, edges: &[(u32, u32)], slots: Vec<MechanismSlot>) -> CompiledCausalModel {
    let mut graph = Dag::with_variables(n);
    for &(from, to) in edges {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    CompiledCausalModel::compile(graph)
        .unwrap()
        .with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) })
}

fn gaussian(intercept: f64, coeffs: &[f64], sigma: f64) -> MechanismSlot {
    MechanismSlot::LinearGaussian { intercept, coeffs: Arc::from(coeffs.to_vec()), sigma }
}

/// price(0) -> demand(1) -> revenue(2), price -> revenue; the second revenue parent is
/// whichever the compiled gather lists second, so coefficients are aligned by lookup.
fn pricing_chain() -> (CompiledCausalModel, [f64; 2]) {
    let edges = [(0, 1), (0, 2), (1, 2)];
    let probe = model(3, &edges, vec![MechanismSlot::Vacant; 3]);
    let parents = probe.gather_for(DenseNodeId::from_raw(2)).unwrap().parents.clone();
    // revenue = 3 + 0.5 * price + 2 * demand + noise
    let by_parent = |dense: &DenseNodeId| if dense.as_usize() == 0 { 0.5 } else { 2.0 };
    let coeffs = [by_parent(&parents[0]), by_parent(&parents[1])];
    let slots =
        vec![gaussian(11.0, &[], 2.0), gaussian(50.0, &[-0.8], 1.0), gaussian(3.0, &coeffs, 0.5)];
    (model(3, &edges, slots), [0.5, 2.0])
}

fn column(batch: &ValueBatch, node: usize) -> Vec<f64> {
    batch.column(node).unwrap().to_vec()
}

fn draw(model: &CompiledCausalModel, interventions: &[Intervention], n: usize) -> ValueBatch {
    let mut rng = CausalRng::from_seed(20_260);
    let mut ws = MechanismWorkspace::default();
    sample_interventional(
        model,
        interventions,
        n,
        &mut rng,
        &mut ws,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn observe(model: &CompiledCausalModel, n: usize) -> ValueBatch {
    let mut rng = CausalRng::from_seed(20_260);
    let mut ws = MechanismWorkspace::default();
    sample_observational(model, n, &mut rng, &mut ws, &ExecutionContext::for_tests(1)).unwrap()
}

#[test]
fn a_price_floor_holds_for_every_realized_price_and_flows_downstream_on_the_same_noise() {
    let (model, [price_to_revenue, demand_to_revenue]) = pricing_chain();
    let n = 50_000;
    let floor =
        ValueExpr::constant(10.0).max(ValueExpr::constant(0.85).mul(ValueExpr::generated()));
    let policy = [Intervention::transform(var(0), floor)];

    let base = observe(&model, n);
    let after = draw(&model, &policy, n);
    let (p0, d0, r0) = (column(&base, 0), column(&base, 1), column(&base, 2));
    let (p1, d1, r1) = (column(&after, 0), column(&after, 1), column(&after, 2));

    // Independent hand simulation. The transform draws no randomness, so the same seed
    // gives the same noise; each downstream value moves by its mechanism's response to the
    // upstream change and nothing else.
    let mut held = 0usize;
    for i in 0..n {
        let expected = 10.0_f64.max(0.85 * p0[i]);
        assert_eq!(p1[i].to_bits(), expected.to_bits(), "row {i}");
        assert!(p1[i] >= 10.0);
        held += usize::from(p1[i] == 10.0);
        let demand = d0[i] - 0.8 * (p1[i] - p0[i]);
        assert!((d1[i] - demand).abs() < 1e-9, "demand row {i}");
        let revenue =
            r0[i] + price_to_revenue * (p1[i] - p0[i]) + demand_to_revenue * (d1[i] - d0[i]);
        assert!((r1[i] - revenue).abs() < 1e-9, "revenue row {i}");
    }
    let independent_count = p0.iter().filter(|p| 0.85 * **p < 10.0).count();
    assert_eq!(held, independent_count);
    assert!(
        held > n / 10 && held < n * 9 / 10,
        "the floor must bind on a non-trivial share of draws, got {held} of {n}"
    );
}

// -- Measurement designs: the moments of program draws against their Gaussian closed forms ------
//
// Each design is one seeded draw of `n` rows; the tolerance is four standard errors of the
// statistic, derived from the model's variances (stated beside each check), never read off the
// output. They are measurements of the sampler, not engineering checks: the row-for-row
// identities live in `intervention_programs_engineering.rs`.

/// Standard normal distribution function (Abramowitz and Stegun 7.1.26, |error| < 1.5e-7).
fn normal_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * (x.abs() / std::f64::consts::SQRT_2));
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = 1.0 - poly * (-(x * x) / 2.0).exp();
    0.5 * (1.0 + erf.copysign(x))
}

fn libm_erf(x: f64) -> f64 {
    2.0 * normal_cdf(x * std::f64::consts::SQRT_2) - 1.0
}

fn normal_pdf(x: f64) -> f64 {
    (-(x * x) / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// `|got - truth| <= 4 se`.
fn within_four_se(label: &str, got: f64, truth: f64, se: f64) {
    assert!((got - truth).abs() <= 4.0 * se, "{label}: {got} vs {truth} (4 se = {})", 4.0 * se);
}

fn mean_of(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn variance_of(v: &[f64]) -> f64 {
    let m = mean_of(v);
    v.iter().map(|p| (p - m).powi(2)).sum::<f64>() / v.len() as f64
}

fn corr_of(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean_of(a), mean_of(b));
    let cov: f64 = a.iter().zip(b).map(|(p, q)| (p - ma) * (q - mb)).sum();
    let va: f64 = a.iter().map(|p| (p - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|q| (q - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

/// z -> x = 0.7 z + 0.5 e -> y = 1 - 2 x + 0.3 e', one draw of 20 000 rows per program.
///
/// Gaussian closed forms and standard errors (n = 20 000):
/// - the assignment `x := 1` gives `y ~ N(-1, 0.3^2)`: mean se `0.3 / sqrt(n)`, variance
///   `0.09` with se `0.09 sqrt(2 / n)`, and `corr(z, y) = 0` with se `1 / sqrt(n)`;
/// - the transform `x := x + 1` keeps `x = 0.7 z + 0.5 e + 1`, so `corr(z, x) = rho =
///   0.7 / sqrt(0.74)` with se `(1 - rho^2) / sqrt(n)`, and `Var(y) = 4 * 0.74 + 0.09 = 3.05`
///   with se `3.05 sqrt(2 / n)`.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn a_transform_keeps_the_noise_and_incoming_edges_while_an_assignment_replaces_them_in_moments() {
    let slots =
        vec![gaussian(0.0, &[], 1.0), gaussian(0.0, &[0.7], 0.5), gaussian(1.0, &[-2.0], 0.3)];
    let model = model(3, &[(0, 1), (1, 2)], slots);
    let n = 20_000;
    let nf = n as f64;
    let base = observe(&model, n);
    let z0 = column(&base, 0);
    let shifted = draw(
        &model,
        &[Intervention::transform(var(1), ValueExpr::generated().add(ValueExpr::constant(1.0)))],
        n,
    );
    let assigned = draw(&model, &[Intervention::assign(var(1), ValueExpr::constant(1.0))], n);
    let (xt, yt) = (column(&shifted, 1), column(&shifted, 2));
    let ya = column(&assigned, 2);

    within_four_se("mean y under assignment", mean_of(&ya), -1.0, 0.3 / nf.sqrt());
    let rho = 0.7 / (0.49_f64 + 0.25).sqrt();
    within_four_se("corr(z, x) under transform", corr_of(&z0, &xt), rho, (1.0 - rho * rho) / nf.sqrt());
    within_four_se("corr(z, y) under assignment", corr_of(&z0, &ya), 0.0, 1.0 / nf.sqrt());
    within_four_se(
        "var y under assignment",
        variance_of(&ya),
        0.09,
        0.09 * (2.0 / nf).sqrt(),
    );
    within_four_se(
        "var y under transform",
        variance_of(&yt),
        3.05,
        3.05 * (2.0 / nf).sqrt(),
    );
}

/// `x ~ N(0, 1)` clipped to `[-1, 1]` over 40 000 rows: the clipped share is binomial with
/// `p = 2 (1 - Phi(1))`, se `sqrt(p (1 - p) / n)`.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn the_clipped_mass_is_the_gaussian_tail_probability() {
    let slots = vec![gaussian(0.0, &[], 1.0), gaussian(0.0, &[], 1.0)];
    let model = model(2, &[], slots);
    let n = 40_000;
    let clipped = draw(
        &model,
        &[Intervention::transform(
            var(1),
            ValueExpr::generated().clip(ValueExpr::constant(-1.0), ValueExpr::constant(1.0)),
        )],
        n,
    );
    let xc = column(&clipped, 1);
    let mass = xc.iter().filter(|v| v.abs() == 1.0).count() as f64 / n as f64;
    let p = 2.0 * (1.0 - normal_cdf(1.0));
    within_four_se("clipped mass", mass, p, (p * (1.0 - p) / n as f64).sqrt());
}

/// Price floor `max(10, 0.85 P)` with `P ~ N(11, 2^2)` over 200 000 rows. With `F` the floored
/// price, `E F = c + (mu - c) Phi(d) + sigma phi(d)` for `0.85 P ~ N(mu, sigma^2)`,
/// `d = (mu - c) / sigma`. Demand is `50 - 0.8 F + e` and revenue `3 + 0.5 F + 2 demand + e'`.
/// The floor is 1-Lipschitz in `P`, so `sd F <= 1.7` (the sd of `0.85 P`), which bounds the
/// standard errors: demand `sqrt((0.8 * 1.7)^2 + 1)`, revenue `sqrt((1.1 * 1.7)^2 + 4 + 0.25)`.
/// The effect against the unintervened run shares its noise, so it is exactly `-0.8 (F - P)`
/// with `sd (F - P) <= 2`.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn downstream_means_under_a_price_floor_match_the_closed_form_expectation() {
    let (model, _) = pricing_chain();
    let n = 200_000;
    let root = (n as f64).sqrt();
    let floor =
        ValueExpr::constant(10.0).max(ValueExpr::constant(0.85).mul(ValueExpr::generated()));
    let base = observe(&model, n);
    let after = draw(&model, &[Intervention::transform(var(0), floor)], n);
    let mean = |batch: &ValueBatch, node: usize| mean_of(&column(batch, node));

    let (mu, sigma, c) = (0.85 * 11.0, 0.85 * 2.0, 10.0);
    let d = (mu - c) / sigma;
    let floored_price = c + (mu - c) * normal_cdf(d) + sigma * normal_pdf(d);
    let demand = 50.0 - 0.8 * floored_price;
    let revenue = 3.0 + 0.5 * floored_price + 2.0 * demand;
    within_four_se("price", mean(&after, 0), floored_price, 1.7 / root);
    within_four_se(
        "demand",
        mean(&after, 1),
        demand,
        ((0.8_f64 * 1.7).powi(2) + 1.0).sqrt() / root,
    );
    within_four_se(
        "revenue",
        mean(&after, 2),
        revenue,
        ((1.1_f64 * 1.7).powi(2) + 4.25).sqrt() / root,
    );
    let effect = mean(&after, 1) - mean(&base, 1);
    within_four_se("demand effect", effect, 0.8 * (11.0 - floored_price), 0.8 * 2.0 / root);
}

/// `x ~ N(0.5, 1)`, the program `2 x + 1` gives `N(2, 4)` over 200 000 rows: mean se
/// `2 / sqrt(n)`, variance se `4 sqrt(2 / n)`; the flag `x > 1.5` has rate `Phi(0.25)` with
/// binomial se.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn affine_and_comparison_programs_have_their_gaussian_closed_forms() {
    let slots = vec![gaussian(0.5, &[], 1.0), MechanismSlot::Constant { value: 0.0 }];
    let model = model(2, &[], slots);
    let n = 200_000;
    let nf = n as f64;
    let affine = ValueExpr::constant(2.0).mul(ValueExpr::generated()).add(ValueExpr::constant(1.0));
    let flag = ValueExpr::var(var(0)).gt(ValueExpr::constant(1.5)).indicator();
    let batch = draw(
        &model,
        &[Intervention::transform(var(0), affine), Intervention::assign(var(1), flag)],
        n,
    );
    let x = column(&batch, 0);
    within_four_se("mean", mean_of(&x), 2.0, 2.0 / nf.sqrt());
    within_four_se("variance", variance_of(&x), 4.0, 4.0 * (2.0 / nf).sqrt());
    let rate = mean_of(&column(&batch, 1));
    let p = normal_cdf(0.25);
    within_four_se("flag rate", rate, p, (p * (1.0 - p) / nf).sqrt());
}

/// z ~ N(0, 1), x = 0.8 z + 0.5 e, y = x + 0.5 e'; condition on `y = 0.5` and apply the
/// transform `x := x + 1`. The retained rows carry `x - 1 - 0.8 z = e`, with posterior
/// `e | y ~ N(m, s^2)`, `m = -0.5 * 0.25 / 1.14`, `s^2 = 0.25 - 0.25^2 / 1.14` (the sum
/// `0.8 z + e + eta` has variance 1.14), so `E |e|` is the folded-normal mean. The rows are a
/// likelihood-weighting resample: the standard error is `sd(|e|) sqrt(1 / ESS + 1 / rows)`
/// with the effective sample size the pass reports (the rows themselves if it rejected).
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn the_conditional_sampler_residual_follows_the_conditional_posterior() {
    let slots =
        vec![gaussian(0.0, &[], 1.0), gaussian(0.0, &[0.8], 0.5), gaussian(0.0, &[1.0], 0.5)];
    let model = model(3, &[(0, 1), (1, 2)], slots);
    let ctx = ExecutionContext::for_tests(9);
    let mut ws = MechanismWorkspace::default();
    let mut rng = CausalRng::from_seed(11);
    let evidence_nodes = [DenseNodeId::from_raw(2)];
    let evidence_values = [0.5];
    let evidence = ConditionEvidence { nodes: &evidence_nodes, values: &evidence_values };
    let bump =
        Intervention::transform(var(1), ValueExpr::generated().add(ValueExpr::constant(1.0)));
    let rows = 2_000;
    let (batch, report) = sample_conditional_interventional_reported(
        &model,
        std::slice::from_ref(&bump),
        &evidence,
        rows,
        &mut rng,
        &mut ws,
        &ctx,
    )
    .unwrap();
    let z = column(&batch, 0);
    let x = column(&batch, 1);
    let unexplained: f64 = x.iter().zip(&z).map(|(x, z)| x - 1.0 - 0.8 * z).map(f64::abs).sum();
    let mean_e = -0.5 * 0.25 / 1.14;
    let var_e = 0.25_f64 - 0.0625 / 1.14;
    let sd_e = var_e.sqrt();
    let ratio = mean_e / sd_e;
    let phi = |t: f64| 0.5 * (1.0 + libm_erf(t / std::f64::consts::SQRT_2));
    let folded = sd_e * (2.0 / std::f64::consts::PI).sqrt() * (-(ratio * ratio) / 2.0).exp()
        + mean_e * (1.0 - 2.0 * phi(-ratio));
    // Var |e| = E e^2 - (E |e|)^2 with E e^2 = m^2 + s^2.
    let sd_abs = (mean_e * mean_e + var_e - folded * folded).sqrt();
    let ess = report.effective_sample_size.unwrap_or(rows as f64);
    let se = sd_abs * (1.0 / ess + 1.0 / rows as f64).sqrt();
    within_four_se("E|x - 1 - 0.8 z|", unexplained / rows as f64, folded, se);
}
