//! Programmable interventions: value expressions compiled into overlays and executed by
//! the shared column kernel, with dependency validation and per-route support.
#![allow(
    clippy::float_cmp,
    reason = "the kernel is bit-identical to the interpreter and to hand arithmetic, so equality is exact"
)]

use std::sync::Arc;

use antecedent_core::{
    CausalRng,
    ExecutionContext, Intervention, ValueExpr, VariableId,
};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, MechanismSlot,
    MechanismWorkspace, ValueBatch,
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

