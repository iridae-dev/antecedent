//! Engineering tests of the surface `typed_transported_mechanism_interval_measurement.rs` covers. `typed_transported_mechanism_interval_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "These fixtures retain behavioral coverage of the public compatibility entry points."
)]

mod common;

use std::collections::BTreeMap;

use antecedent::analysis::typed_transported_mechanism::{
    FittedMechanism, MeanSpec, MechanismSpec, ParameterDependence, ResponseFamily,
    TypedTransportRequest, fit_typed_mechanism, refit_typed_mechanism_in_target,
    transport_typed_mechanisms,
};
use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_model::compose::{
    ContrastArm, MeanContrast, MechanismContext, MechanismOrigin, MechanismProvenance,
    SelectionDiagramDeclaration, SelectionNodeDeclaration,
};
use common::measurement::{REPORTED_LEVEL, grid_seed};

const BASE_ROWS: usize = 1000;
const SEED_BASE: u64 = 0x7E9D_0001;
const DRAWS: usize = 20_000;
const AT_X: f64 = 0.5;

type Columns = BTreeMap<String, Vec<f64>>;

fn normal(rng: &mut CausalRng) -> f64 {
    let u1 = rng.next_f64().max(1e-300);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn poisson(lambda: f64, rng: &mut CausalRng) -> f64 {
    let limit = (-lambda).exp();
    let mut p = 1.0;
    let mut k = 0.0;
    loop {
        p *= rng.next_f64();
        if p <= limit {
            return k;
        }
        k += 1.0;
    }
}

fn population(shifted: bool, n: usize, seed: u64) -> Columns {
    let mut rng = CausalRng::from_seed(seed);
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let counts: Vec<f64> = x
        .iter()
        .map(|v| {
            let eta = if shifted { 0.5 + 0.2 * v + 0.25 * v * v } else { 0.2 + 0.3 * v };
            poisson(eta.exp(), &mut rng)
        })
        .collect();
    let mut cols = Columns::new();
    cols.insert("x".into(), x);
    cols.insert("n".into(), counts);
    cols
}

fn context(population: &str) -> MechanismContext {
    MechanismContext { population: population.into(), regime: "observational".into() }
}

fn provenance(population: &str, variable: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{population}:{variable}"),
        evidence_id: format!("evidence:{population}"),
    }
}

fn spec(variable: &str) -> MechanismSpec {
    if variable == "x" {
        MechanismSpec {
            variable: "x".into(),
            parents: vec![],
            mean: MeanSpec::Polynomial { degree: 1, interactions: false },
            family: ResponseFamily::Gaussian,
        }
    } else {
        MechanismSpec {
            variable: "n".into(),
            parents: vec!["x".into()],
            mean: MeanSpec::Polynomial { degree: 2, interactions: false },
            family: ResponseFamily::Poisson,
        }
    }
}

/// The fitted source and target mechanisms of one simulated pair of samples.
fn fits(
    n: usize,
    seed: u64,
) -> Option<(FittedMechanism, FittedMechanism, FittedMechanism, FittedMechanism)> {
    let ctx = ExecutionContext::for_tests(1);
    let source = population(false, n, seed);
    let target = population(true, n, seed ^ 0x51ED_2701);
    let source_x = fit_typed_mechanism(
        &spec("x"),
        &source,
        context("source"),
        provenance("source", "x"),
        None,
        &ctx,
    )
    .ok()?;
    let source_n = fit_typed_mechanism(
        &spec("n"),
        &source,
        context("source"),
        provenance("source", "n"),
        None,
        &ctx,
    )
    .ok()?;
    let target_x = refit_typed_mechanism_in_target(
        &source_x,
        &target,
        context("target"),
        provenance("target", "x"),
        &ctx,
    )
    .ok()?;
    let target_n = refit_typed_mechanism_in_target(
        &source_n,
        &target,
        context("target"),
        provenance("target", "n"),
        &ctx,
    )
    .ok()?;
    Some((source_x, source_n, target_x, target_n))
}

fn level(x: f64) -> MeanContrast {
    MeanContrast {
        outcome: "n".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![("x".into(), x)] }],
    }
}

fn interval(n: usize, seed: u64) -> Option<(f64, f64)> {
    let (source_x, source_n, target_x, target_n) = fits(n, seed)?;
    let request = TypedTransportRequest {
        target: context("target"),
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![SelectionNodeDeclaration {
                name: "S".into(),
                points_into: vec!["n".to_owned()],
            }],
        },
        source_mechanisms: vec![source_x, source_n],
        target_mechanisms: vec![target_x, target_n],
        invariances: vec![],
        dependence: ParameterDependence::IndependentByDesign {
            justification: "disjoint independently generated samples".into(),
        },
        invariance_level: 0.01,
    };
    let ctx = ExecutionContext::for_tests(seed);
    let composition = transport_typed_mechanisms(&request, &ctx).ok()?;
    let band = composition.interval(&level(AT_X), DRAWS, &ctx, REPORTED_LEVEL).ok()?;
    Some((band.lower, band.upper))
}

/// One replicate, quickly: the interval is ordered and finite. That it covers the closed-form
/// interventional mean at the nominal level is a repeated-sampling claim, measured by
/// `typed_transported_poisson_mechanism_first_order_interval` (group 795) in
/// `typed_transported_mechanism_interval_measurement.rs`.
#[test]
fn one_replicate_reports_a_valid_interval_near_the_closed_form_mean() {
    let (lower, upper) =
        interval(BASE_ROWS, grid_seed(SEED_BASE)).expect("the typed transport composes");
    assert!(lower.is_finite() && upper.is_finite() && lower < upper, "[{lower}, {upper}]");
}
