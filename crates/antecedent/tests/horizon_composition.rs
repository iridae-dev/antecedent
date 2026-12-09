//! Composition across the horizons of one temporal claim.
//!
//! Hand example. Two horizons whose joint replicates are `x_r` and `2 x_r + 1` (perfectly
//! coupled): the contrast `h2 - h1` is `x_r + 1`, with the spread of `x`, whereas independent
//! marginals of the same spreads would give `sqrt(var x + 4 var x)`. A response that retains no
//! joint realizations (horizons fit one by one) is refused rather than paired by draw index, and
//! the composed coordinate carries the horizon axis, so a record measured over one horizon set
//! is not another's.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::horizon_composition::{
    HORIZON_BLOCK_BOOTSTRAP_INTERVAL, HORIZON_BLOCK_WEIGHT_INTERVAL,
    horizon_composition_interval_in,
};
use antecedent_contract::PropagationOperation;
use antecedent_core::{
    AssumptionSet, CausalResponse, ContinuousDomain, DiagnosticScope, GridSpec,
    HorizonIdentification, IdentificationStatus, ResponseFunctional, ResponseIdentification,
    ResponseUncertainty, ResponseValue, SupportDiagnostic, SupportRegion, SupportReport,
    SupportStatus, VariableId,
};
use antecedent_estimate::{
    JOINT_HORIZON_DISPERSION, JOINT_HORIZON_INFLUENCE, JOINT_HORIZON_LAYOUT,
    JOINT_HORIZON_REPLICATES,
};

fn horizons(list: &[u32]) -> Arc<[HorizonIdentification]> {
    list.iter()
        .map(|&horizon| HorizonIdentification {
            horizon,
            status: IdentificationStatus::NonparametricallyIdentified,
            method: Arc::from("temporal.backdoor.unfolded"),
            adjustment: Arc::from([]),
        })
        .collect()
}

/// A one-dose, two-horizon mean curve; `replicates` is replicate-major over the two cells.
fn response(replicates: Option<&[[f64; 2]]>) -> CausalResponse {
    let mut support = SupportReport {
        status: SupportStatus::Supported,
        query_region: SupportRegion { minima: Arc::from([0.0]), maxima: Arc::from([0.0]) },
        point_status: None,
        diagnostics: Vec::new(),
        warnings: Vec::new(),
    };
    if let Some(rows) = replicates {
        support.diagnostics.push(SupportDiagnostic {
            id: Arc::from(JOINT_HORIZON_LAYOUT),
            values: Arc::from([rows.len() as f64, 2.0, 0.0, 1.0]),
            detail: Arc::from("layout"),
            scope: DiagnosticScope::Global,
        });
        support.diagnostics.push(SupportDiagnostic {
            id: Arc::from(JOINT_HORIZON_REPLICATES),
            values: rows.iter().flatten().copied().collect::<Vec<_>>().into(),
            detail: Arc::from("replicates"),
            scope: DiagnosticScope::Global,
        });
    }
    CausalResponse {
        estimand: ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0])),
            ),
        },
        identification_status: IdentificationStatus::NonparametricallyIdentified,
        estimate: ResponseIdentification::PointIdentified(ResponseValue::Surface {
            grid: Arc::from([0.0]),
            dimension: 1,
            mean: Arc::from([1.0, 3.0]),
        }),
        uncertainty: ResponseUncertainty::None,
        support,
        assumptions: AssumptionSet::new(),
        provenance_id: Arc::from("temporal.response.test"),
        horizon_identification: Some(horizons(&[1, 2])),
        interaction_structurally_zero: false,
    }
}

/// The response of the interval hand example: four joint replicates of two cells with centers
/// `(1, 3)`, raw deviations `u1 = (1, -1, 2, -2)` and `u2 = (3, 1, -1, -3)` published at the
/// per-cell kernel factors 2 and 4, and the dispersion and influence readings given.
fn interval_response(weighted: bool, influence: &[f64], rows: usize) -> CausalResponse {
    let published = [[3.0, 15.0], [-1.0, 7.0], [5.0, -1.0], [-3.0, -9.0]];
    let mut response = response(Some(&published));
    response.support.diagnostics.push(SupportDiagnostic {
        id: Arc::from(JOINT_HORIZON_DISPERSION),
        values: Arc::from([
            3.0,
            rows as f64,
            1.3,
            1.25,
            if weighted { 1.0 } else { 0.0 },
            5.0,
            2.0,
            4.0,
        ]),
        detail: Arc::from("dispersion"),
        scope: DiagnosticScope::Global,
    });
    response.support.diagnostics.push(SupportDiagnostic {
        id: Arc::from(JOINT_HORIZON_INFLUENCE),
        values: Arc::from(influence),
        detail: Arc::from("influence"),
        scope: DiagnosticScope::Global,
    });
    response
}

/// Hand construction of the composed interval. The contrast `h2 - h1` has point value
/// `3 - 1 = 2` and raw composed deviations `u2 - u1 = (2, 2, -3, -1)`: mean 0, sum of squares
/// 18, sample variance `18 / 3 = 6`. A six-row influence is below the eight rows a kernel-bias
/// fit needs, so the composed factor is exactly 1.
///
/// Bootstrap replicates: `2 -/+ z sqrt(6)`, `z = 1.959963984540054`.
/// Block-weight draws over 5 effective blocks with a fixed-b scale of 1.25 carried by the
/// draws: the reference is `t_4(0.975) / z * sqrt(6 / 4) / 1.25` with
/// `t_4(0.975) = 2.7764451051977934` (standard table value), so the standard error is
/// `sqrt(6) * 2.7764451051977934 / 1.959963984540054 * sqrt(1.5) / 1.25`.
#[test]
fn a_linear_composition_interval_equals_the_hand_construction() {
    let z = 1.959_963_984_540_054_f64;
    let short = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let bootstrap = horizon_composition_interval_in(
        &interval_response(false, &short, 6),
        0,
        &[-1.0, 1.0],
        PropagationOperation::Contrast,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    assert_eq!(bootstrap.construction, HORIZON_BLOCK_BOOTSTRAP_INTERVAL);
    assert!((bootstrap.center - 2.0).abs() < 1e-12);
    assert!((bootstrap.kernel_factor - 1.0).abs() < 1e-12);
    assert!((bootstrap.standard_error - 6.0_f64.sqrt()).abs() < 1e-12);
    assert!((bootstrap.lower - (2.0 - z * 6.0_f64.sqrt())).abs() < 1e-9);
    assert!((bootstrap.upper - (2.0 + z * 6.0_f64.sqrt())).abs() < 1e-9);
    assert_eq!((bootstrap.rows, bootstrap.replicates, bootstrap.effective_blocks), (6, 4, None));
    assert!(bootstrap.composed.coordinate.id().ends_with("|horizons=1,2"));
    antecedent::evidence_unit!("capability", "propagation_chain.horizon_composition_functional");

    let weights = horizon_composition_interval_in(
        &interval_response(true, &short, 6),
        0,
        &[-1.0, 1.0],
        PropagationOperation::Contrast,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let reference = 2.776_445_105_197_793_4 / z * 1.5_f64.sqrt() / 1.25;
    assert_eq!(weights.construction, HORIZON_BLOCK_WEIGHT_INTERVAL);
    assert_eq!(weights.effective_blocks, Some(5.0));
    assert!((weights.standard_error - 6.0_f64.sqrt() * reference).abs() < 1e-7);
    assert!((weights.upper - (2.0 + z * 6.0_f64.sqrt() * reference)).abs() < 1e-6);
    assert!((weights.lower - (2.0 - z * 6.0_f64.sqrt() * reference)).abs() < 1e-6);

    // A persistent composed influence widens the interval by its own kernel-bias factor, not
    // by the cells' factors: 40 rows of h2 influence in runs of five, h1 influence zero.
    let rows = 40;
    let runs: Vec<f64> = (0..rows).map(|t| if (t / 5) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let mut persistent = vec![0.0; rows];
    persistent.extend_from_slice(&runs);
    let widened = horizon_composition_interval_in(
        &interval_response(false, &persistent, rows),
        0,
        &[-1.0, 1.0],
        PropagationOperation::Contrast,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let factor = antecedent_estimate::kernel_bias_factor(&runs, 3);
    assert!(factor > 1.05, "a run-length-five influence is persistent at block 3: {factor}");
    assert!((widened.kernel_factor - factor).abs() < 1e-12);
    assert!((widened.standard_error - 6.0_f64.sqrt() * factor).abs() < 1e-9);

    // No readings, a nonlinear operation and too few weighted blocks have no interval.
    let rows4 = [[3.0, 15.0], [-1.0, 7.0], [5.0, -1.0], [-3.0, -9.0]];
    assert!(
        horizon_composition_interval_in(
            &response(Some(&rows4)),
            0,
            &[-1.0, 1.0],
            PropagationOperation::Contrast,
            &antecedent_core::ExecutionContext::for_tests(0)
        )
        .is_err()
    );
    assert!(
        horizon_composition_interval_in(
            &interval_response(false, &short, 6),
            0,
            &[-1.0, 1.0],
            PropagationOperation::NonlinearFunctional,
            &antecedent_core::ExecutionContext::for_tests(0)
        )
        .is_err()
    );
    let mut few = interval_response(true, &short, 6);
    let last = few.support.diagnostics.len() - 2;
    few.support.diagnostics[last].values = Arc::from([3.0, 6.0, 1.3, 1.25, 1.0, 2.0, 2.0, 4.0]);
    assert!(
        horizon_composition_interval_in(
            &few,
            0,
            &[-1.0, 1.0],
            PropagationOperation::Contrast,
            &antecedent_core::ExecutionContext::for_tests(0)
        )
        .is_err()
    );
}
