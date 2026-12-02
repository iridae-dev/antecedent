//! Checked whole-history recalculation against an independently enumerated longitudinal SCM.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::recalc_temporal::{
    TemporalFunctional, TemporalHistoryWire, TemporalOutcome, TemporalRequest, TemporalSession,
    TemporalUnitWire, execute_temporal_with_receipt,
};
use antecedent_core::ExecutionContext;
use antecedent_expr::execution_counts::count_static_work;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(731)
}
fn pin(group: &str, key: &str) -> f64 {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/recalculation/temporal_history/expected.json"
    ))
    .unwrap();
    oracle[group][key].as_f64().unwrap()
}
fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} versus {expected}");
}
// Exogenous UL is uniform on 0..4, UY uniform on 0..20. Each unit supplies
// two identical histories: treating those histories as independent is incorrect.
fn request(functional: TemporalFunctional) -> TemporalRequest {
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
fn effect() -> TemporalRequest {
    request(TemporalFunctional::Effect { active: vec![1, 1], control: vec![0, 0] })
}
// Integrate the structural conditional probabilities, without invoking either engine.
fn mean(a1: f64, a2: f64, p1: f64) -> f64 {
    0.1375 + 0.2375 * a1 + 0.25 * a2 + 0.1375 * p1 + 0.1 * p1 * a1
}
fn run(session: &mut TemporalSession, request: &TemporalRequest) -> TemporalOutcome {
    let ((result, measured), checks) =
        antecedent_identify::execution_counts::count_checked_identifications(|| {
            count_static_work(|| execute_temporal_with_receipt(session, request, &ctx()))
        });
    let result = result.unwrap();
    let totals = result.recalc.receipt.totals();
    assert_eq!(totals.identifications, checks);
    assert_eq!(totals.factor_builds, measured.factor_builds);
    assert_eq!(totals.program_compilations, measured.program_compilations);
    assert_eq!(totals.provider_bindings, measured.provider_bindings);
    assert_eq!(totals.factor_evaluations, measured.factor_evaluations);
    assert_eq!(totals.integrations, measured.integrations);
    assert_eq!(totals.provider_calls, measured.provider_calls);
    assert_eq!(totals.law_summaries, measured.law_summaries);
    assert_eq!(totals.model_fits, 0);
    assert_eq!(totals.reweights, 0);
    assert!(result.recalc.law.std_error.is_nan());
    result
}

#[test]
fn temporal_history_response_and_effect_match_enumerated_longitudinal_truth() {
    antecedent::evidence_unit!("capability", "recalculation.temporal");
    for sequence in [[0, 0], [0, 1], [1, 0], [1, 1]] {
        let r = request(TemporalFunctional::Response { sequence: sequence.to_vec() });
        let result = run(&mut TemporalSession::new(), &r);
        close(result.means[0], mean(f64::from(sequence[0]), f64::from(sequence[1]), 0.8));
        close(
            result.means[0],
            pin("target_p1_0_8", &format!("response_{}{}", sequence[0], sequence[1])),
        );
        close(result.recalc.law.ate, result.means[0]);
        assert_eq!(result.recalc.receipt.totals().factor_builds, 2);
        assert!(result.recalc.receipt.totals().integrations > 0);
    }
    let result = run(&mut TemporalSession::new(), &effect());
    close(result.means[0], pin("target_p1_0_8", "response_11"));
    close(result.means[1], pin("target_p1_0_8", "response_00"));
    close(result.recalc.law.ate, pin("target_p1_0_8", "effect_11_vs_00"));
    assert_eq!(result.recalc.receipt.totals().factor_builds, 3);
}
