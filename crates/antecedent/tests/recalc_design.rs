//! Checked design-effect recalculation against independent structural and covariance truth.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::recalc_design::{
    DesignModel, DesignRequest, DesignSession, execute_design_with_receipt,
};
use antecedent::analysis::recalc_receipt::{RecalcOutcome, UtilitySpec};
use antecedent_core::ExecutionContext;
use antecedent_stats::fit_counts::count_least_squares_solves;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(119)
}
fn utility() -> UtilitySpec {
    UtilitySpec { benefit_per_unit: 2., cost: 0.5 }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a} vs {b}");
}
fn request(
    model: DesignModel,
    columns: Vec<(String, Vec<f64>)>,
    edges: Vec<(u32, u32)>,
) -> DesignRequest {
    DesignRequest {
        columns: columns.into(),
        edges,
        treatment: 0,
        outcome: 1,
        model,
        utility: utility(),
    }
}
fn iv(strength: f64) -> DesignRequest {
    let (mut z, mut t, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..20 {
        for instrument in [0., 1.] {
            for confounder in [-1., 1.] {
                for error in [-1., 1.] {
                    // A dose whose levels do not include the contrasted 0 and 1: a discrete
                    // treatment with levels beyond the contrasted pair is refused, and the slope
                    // per unit is unchanged by the shift.
                    let treatment = strength * instrument + confounder + 0.5;
                    z.push(instrument);
                    t.push(treatment);
                    y.push(2. * treatment + 0.3 * confounder + 0.4 * error);
                }
            }
        }
    }
    request(
        DesignModel::Iv2Sls { instrument: 2 },
        vec![("t".into(), t), ("y".into(), y), ("z".into(), z)],
        vec![(2, 0), (0, 1)],
    )
}
fn frontdoor() -> DesignRequest {
    let (mut t, mut m, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..10 {
        for treatment in [0., 1.] {
            for disturbance in [-1., 1.] {
                for error in [-1., 1.] {
                    let mediator = 0.5 * treatment + disturbance;
                    t.push(treatment);
                    m.push(mediator);
                    y.push(3. * mediator + 0.4 * error);
                }
            }
        }
    }
    request(
        DesignModel::Frontdoor { mediator: 2 },
        vec![("t".into(), t), ("y".into(), y), ("m".into(), m)],
        vec![(0, 2), (2, 1)],
    )
}
fn rd() -> DesignRequest {
    let (mut t, mut r, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..20 {
        for running in [-0.5, -0.25, 0.25, 0.5] {
            for error in [-1., 1.] {
                let treatment = f64::from(running >= 0.);
                t.push(treatment);
                r.push(running);
                y.push(
                    1. + 2.5 * treatment + 0.3 * running + 0.8 * treatment * running + 0.4 * error,
                );
            }
        }
    }
    request(
        DesignModel::Rd { running_variable: 2, cutoff: 0., bandwidth: 1. },
        vec![("t".into(), t), ("y".into(), y), ("r".into(), r)],
        vec![(2, 0), (0, 1), (2, 1)],
    )
}
fn run(s: &mut DesignSession, r: &DesignRequest) -> RecalcOutcome {
    let (outcome, solves) =
        count_least_squares_solves(|| execute_design_with_receipt(s, r, &ctx()));
    let outcome = outcome.unwrap();
    assert_eq!(
        solves,
        outcome.receipt.totals().model_fits,
        "source solver observer agrees with actual receipt"
    );
    outcome
}
fn same(a: &RecalcOutcome, b: &RecalcOutcome) {
    close(a.law.ate, b.law.ate);
    if a.law.std_error.is_nan() {
        assert!(b.law.std_error.is_nan());
    } else {
        close(a.law.std_error, b.law.std_error);
    }
    close(a.decision.net_benefit, b.decision.net_benefit);
}

#[test]
fn design_first_fits_match_iv_rd_frontdoor_structural_and_covariance_truth() {
    antecedent::evidence_unit!("capability", "recalculation.design_specific");
    for (r, truth, solves) in
        [(iv(1.), 2., None), (rd(), 2.5, Some(1)), (frontdoor(), 1.5, Some(2))]
    {
        let mut session = DesignSession::new();
        let first = run(&mut session, &r);
        close(first.law.ate, truth);
        assert_eq!(first.receipt.totals().identifications, 1);
        if let Some(solves) = solves {
            assert_eq!(first.receipt.totals().model_fits, solves);
        } else {
            assert!(first.receipt.totals().model_fits >= 2);
            assert!(first.law.std_error.is_nan());
            let d = session
                .result()
                .unwrap()
                .estimate()
                .as_effect()
                .unwrap()
                .diagnostics
                .first_stage
                .as_ref()
                .unwrap();
            assert!(d.anderson_rubin.is_some_and(|(lo, hi, _)| lo.is_finite() && hi.is_finite()));
        }
        if matches!(r.model, DesignModel::Rd { .. }) {
            close(first.law.std_error.powi(2), 0.04 * 160. / 156.);
        }
        if matches!(r.model, DesignModel::Frontdoor { .. }) {
            close(first.law.std_error.powi(2), 0.4505);
        }
        same(&first, &run(&mut DesignSession::new(), &r));
    }
}
