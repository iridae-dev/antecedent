//! Selective execution over finite causal laws and retained provider callbacks.
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(not(test), no_main)]

use std::collections::BTreeMap;

use antecedent::analysis::recalc_composite::{CompositeError, CompositeRequest, CompositeSession};
use antecedent::analysis::recalc_external::{CallbackPolicy, ExternalMeanProvider};
use antecedent::analysis::recalc_receipt::{RecalcRequestCode, RecalcRunError, UtilitySpec};
use antecedent::analysis::recalc_static::{self, StaticResponseRequest, StaticResponseSession};
use antecedent::analysis::recalc_temporal::{
    self, TemporalFunctional, TemporalHistoryWire, TemporalRequest, TemporalRunError,
    TemporalSession, TemporalUnitWire,
};
use antecedent_contract::{ExternalProgramClaim, ProgramBinding};
use antecedent_core::recalc::Branch;
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_design::composition_boundary::SupportPolicy;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_graph::{Admg, DenseNodeId};

#[path = "../../../crates/antecedent/tests/common/external_callback_fixture.rs"]
mod reference;

fn static_request() -> StaticResponseRequest {
    let mut columns: Vec<(String, Vec<f64>)> =
        ["t", "m", "y"].iter().map(|name| ((*name).into(), Vec::new())).collect();
    for (t, ones) in [20_u32, 50, 80].into_iter().enumerate() {
        for row in 0..100_u32 {
            let m = f64::from(u32::from(row < ones));
            columns[0].1.push(f64::from(u32::try_from(t).unwrap()));
            columns[1].1.push(m);
            columns[2].1.push(2.0 + 4.0 * m);
        }
    }
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    StaticResponseRequest {
        columns: columns.into(),
        graph,
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(2),
        support: vec![0.0, 1.0, 2.0],
        actions: vec![0.0, 1.0, 2.0],
        baseline: 0,
        active: 1,
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

fn temporal_request(functional: TemporalFunctional) -> TemporalRequest {
    let mut units = Vec::new();
    for s0 in 0..2 {
        for a1 in 0..2 {
            for a2 in 0..2 {
                for ul in 0..4 {
                    for uy in 0..20 {
                        let l2 = u32::from(ul < s0 + a1 + 1);
                        let y = f64::from(uy < 2 + 4 * a1 + 3 * l2 + 5 * a2 + 2 * s0 + 2 * s0 * a1);
                        let history = TemporalHistoryWire::two_step(0, s0, a1, l2, a2, y);
                        units.push(TemporalUnitWire {
                            unit_id: u64::try_from(units.len()).unwrap(),
                            histories: vec![
                                history.clone(),
                                TemporalHistoryWire { time_id: 2, ..history },
                            ],
                        });
                    }
                }
            }
        }
    }
    TemporalRequest {
        edges: vec![(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
        bidirected: vec![],
        selection_targets: vec![0],
        horizon: 2,
        lag_alignment: vec![0, 1, 2, 2, 2],
        period: (0, 5),
        units,
        snapshot_id: "enumerated-dependent-source".into(),
        initial_state: [0.2, 0.8],
        initial_state_id: "given-target-law".into(),
        functional,
        benefit_per_unit: 2.,
        cost: 0.5,
    }
}

fn decision_contract(binding: &ProgramBinding) -> DecisionContract {
    let costs = [0.0, 1.0, 3.0];
    let names = ["wait", "treat", "extend"];
    DecisionContract {
        actions: binding
            .expected_quantities()
            .into_iter()
            .enumerate()
            .map(|(i, q)| DecisionAction {
                id: names[i].into(),
                kind: ActionKind::Intervention,
                inputs: vec![q],
                utility: UtilityExpr::difference(
                    UtilityExpr::Input(0),
                    UtilityExpr::Const(costs[i]),
                ),
            })
            .collect(),
        utility_units: "net benefit".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    }
}

fn composite_fixture(
    ctx: &ExecutionContext,
) -> (CompositeSession, CompositeRequest, reference::Provider, reference::Provider) {
    let request = static_request();
    let mut native = StaticResponseSession::new();
    let out =
        recalc_static::execute_static_response_with_receipt(&mut native, &request, ctx).unwrap();
    for (actual, expected) in out.means.iter().zip([2.8, 4.0, 5.2]) {
        assert!((actual - expected).abs() < 1e-12);
    }
    assert!(native.producing_receipt().unwrap().totals().factor_builds > 0);
    let result = native.result().unwrap();
    let contract = result.executed_contract().unwrap();
    let graph_id = format!("graph:{}", contract.identities.identification);
    let binding = ProgramBinding {
        contract_id: antecedent_io::external_binding_wire::native_contract_identity(
            &graph_id,
            result.response().unwrap().identification_status.as_str(),
            None,
        )
        .unwrap(),
        graph_id,
        treatment_id: "t".into(),
        outcome_id: "y".into(),
        population_id: "target".into(),
        intervention_kind: "do".into(),
        horizon: 0,
        dose_grid: vec![0.0, 1.0, 2.0],
        dose_units: "dimensionless".into(),
        outcome_units: "dimensionless".into(),
        functional_id: "mean".into(),
        transform_id: "identity".into(),
    };
    let mut externals = Vec::new();
    for branch in [0, 1] {
        let mut e = reference::request(branch, CallbackPolicy::Deterministic);
        e.program = binding.clone();
        e.claim = ExternalProgramClaim::declared_by(&binding);
        e.contract.graph_id.clone_from(&binding.graph_id);
        e.contract.estimand = binding.expected_quantities();
        e.descriptor.identity.request_id = binding.identity();
        e.descriptor.identity.provider_id = format!("provider-{branch}");
        externals.push(e);
    }
    let p1 = reference::Provider::new(&externals[0]);
    let p2 = reference::Provider::new(&externals[1]);
    let decision_contract = decision_contract(&binding);
    let session = CompositeSession::from_native(native, &request, ctx).unwrap();
    (
        session,
        CompositeRequest {
            native: request,
            native_program: binding,
            externals,
            decision_contract,
            support_policy: SupportPolicy::require_all(),
            input_order: vec!["native".into(), "external.0".into(), "external.1".into()],
        },
        p1,
        p2,
    )
}

fn static_response(unusual: bool, seed: u64) {
    let ctx = ExecutionContext::production(seed, 1);
    let mut request = static_request();
    let mut session = StaticResponseSession::new();
    let first =
        recalc_static::execute_static_response_with_receipt(&mut session, &request, &ctx).unwrap();
    assert!((first.contrast - 1.2).abs() < 1e-12);
    if unusual {
        request.support.swap(0, 1);
        assert!(matches!(
            recalc_static::execute_static_response_with_receipt(&mut session, &request, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::StaticInvalidQuery))
        ));
        request.support.swap(0, 1);
    }
    let second =
        recalc_static::execute_static_response_with_receipt(&mut session, &request, &ctx).unwrap();
    assert_eq!(first.contrast.to_bits(), second.contrast.to_bits());
    assert_eq!(second.receipt.totals().factor_builds, 0);
}

fn temporal_response(unusual: bool, seed: u64) {
    let ctx = ExecutionContext::production(seed, 1);
    let mut request =
        temporal_request(TemporalFunctional::Effect { active: vec![1, 1], control: vec![0, 0] });
    let mut session = TemporalSession::new();
    let first =
        recalc_temporal::execute_temporal_with_receipt(&mut session, &request, &ctx).unwrap();
    assert!((first.recalc.law.ate - 0.5675).abs() < 1e-10);
    if unusual {
        request.horizon = 1;
        assert!(matches!(
            recalc_temporal::execute_temporal_with_receipt(&mut session, &request, &ctx),
            Err(TemporalRunError::Io(antecedent_io::IoError::Refused { code: "route_not_supported", message }))
                if message == antecedent_core::reason_details::temporal_refresh::LAG_ALIGNMENT_CHANGED
        ));
        request.horizon = 2;
    }
    let second =
        recalc_temporal::execute_temporal_with_receipt(&mut session, &request, &ctx).unwrap();
    assert_eq!(second.recalc.law.ate.to_bits(), first.recalc.law.ate.to_bits());
    assert_eq!(second.recalc.receipt.totals().factor_builds, 0);
}

fn composite(unusual: bool, seed: u64) {
    let ctx = ExecutionContext::production(seed, 1);
    let (mut session, mut request, mut first_provider, mut second_provider) =
        composite_fixture(&ctx);
    let mut providers: BTreeMap<Branch, &mut dyn ExternalMeanProvider> = BTreeMap::new();
    providers.insert(request.externals[0].branch, &mut first_provider);
    providers.insert(request.externals[1].branch, &mut second_provider);
    let first = CompositeSession::execute(&mut session, &request, &mut providers, &ctx).unwrap();
    assert_eq!(first.receipt.totals().external_invocations, 2);
    if unusual {
        let removed = request.input_order.pop().unwrap();
        assert!(matches!(
            CompositeSession::execute(&mut session, &request, &mut providers, &ctx),
            Err(CompositeError::Request(
                antecedent_core::reason_details::composite_recalc::REQUEST_UNSUPPORTED
            ))
        ));
        request.input_order.push(removed);
    }
    let second = CompositeSession::execute(&mut session, &request, &mut providers, &ctx).unwrap();
    assert_eq!(second.receipt.totals().external_invocations, 0);
    assert_eq!(second.receipt.totals().decisions, 0);
    drop(providers);
    assert_eq!(first_provider.calls + second_provider.calls, 2);
}

#[test]
fn static_response_refuses_an_unsorted_support_grid_and_reuses_the_original() {
    static_response(true, 7);
}

#[test]
fn temporal_response_refuses_an_incompatible_horizon_without_replacing_the_history() {
    temporal_response(true, 731);
}

#[test]
fn composite_recalculation_requires_every_input_before_invoking_providers() {
    composite(true, 7);
}

#[cfg(not(test))]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let Some((&lane, payload)) = data.split_first() else { return };
    let seed = payload.iter().take(8).fold(0_u64, |acc, byte| (acc << 8) | u64::from(*byte));
    let unusual = payload.first().is_some_and(|byte| byte & 1 != 0);
    match lane % 3 {
        0 => static_response(unusual, seed),
        1 => temporal_response(unusual, seed),
        _ => composite(unusual, seed),
    }
});
