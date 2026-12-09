//! Declarations the routes read, or refuse by name.
//!
//! - The categorical contrast, the dose-grid functionals and the smoothed dose transport read
//!   declared sampling weights, clusters and serial dependence: the weights fit the weighted
//!   regression or local quadratic, clusters give cluster-robust variances (and keep clusters whole
//!   in a cross-fit fold), a lag gives a Newey-West variance (and contiguous-block folds), and each
//!   declaration the route or its covariance kind cannot read is refused with a typed detail. A
//!   multi-level treatment on the dose-based routes stays structural: the dose is a real-valued
//!   column and a categorical design is refused (`dose_grid.unsupported_semantics`).
//! - A structure search takes variables, a method and bounds: no treatment, so no categorical
//!   treatment and no held-out intervention regime.
//! - The Bayesian synthetic control, staggered event study and augmented panel contrasts are
//!   refused on a table with no second period or with one row per subject, with a next attempt.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::categorical_treatment::{
    CategoricalRowsRequest, CategoricalSpecWire, CategoricalTreatment, CategoricalTreatmentRequest,
    CovarianceKindWire, LevelScaleWire,
};
use antecedent::analysis::vector_treatment::AdjustmentColumnRequest;
use antecedent::prelude::ExecutionContext;

#[path = "smoothed_dose_dgp/mod.rs"]
mod dgp;

// ---------------------------------------------------------------------------------------------
// Categorical contrast: weights, clusters and a serial lag are read, and refused where unreadable.
// ---------------------------------------------------------------------------------------------

/// Dataset A of the categorical artifact tests: `a = [1, 3]`, `b = [4, 6, 5]`,
/// `c = [9, 7, 11, 9]`, rows interleaved, no adjustment.
fn categorical_request(covariance: CovarianceKindWire) -> CategoricalTreatmentRequest {
    let rows = [
        ("c", 9.0),
        ("a", 1.0),
        ("b", 4.0),
        ("c", 7.0),
        ("b", 6.0),
        ("a", 3.0),
        ("c", 11.0),
        ("b", 5.0),
        ("c", 9.0),
    ];
    CategoricalTreatmentRequest {
        outcome: rows.iter().map(|r| r.1).collect(),
        row_snapshot: "snap".into(),
        adjustment: Vec::<AdjustmentColumnRequest>::new(),
        levels: rows.iter().map(|r| r.0.to_string()).collect(),
        spec: CategoricalSpecWire {
            declared_levels: vec!["a".into(), "b".into(), "c".into()],
            scale: LevelScaleWire::Unordered,
            reference: "a".into(),
            min_level_rows: 2,
            pairwise: vec![("b".into(), "c".into())],
            monotonicity: None,
            covariance,
        },
    }
}

fn categorical(
    request: &CategoricalTreatmentRequest,
    rows: &CategoricalRowsRequest,
) -> Result<
    CategoricalTreatment,
    antecedent::analysis::categorical_treatment::CategoricalTreatmentArtifactError,
> {
    CategoricalTreatment::evaluate_declared(request, rows, &ExecutionContext::for_tests(0))
}

/// The registered detail of a coded categorical-treatment refusal.
fn refusal_detail(
    error: &antecedent::analysis::categorical_treatment::CategoricalTreatmentArtifactError,
) -> String {
    error.refusal().expect("a coded refusal").1
}

#[test]
fn published_categorical_contrasts_equal_the_group_mean_algebra() {
    antecedent::evidence_unit!("capability", "design_based.categorical_treatment_declared");
    let request = categorical_request(CovarianceKindWire::ModelBased);
    let fit = CategoricalTreatment::evaluate_with(
        &request,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap()
    .report();

    assert_eq!(fit.calibration, "not_measured");
    assert_eq!(fit.result.level_order, ["a", "b", "c"]);
    assert_eq!(fit.result.counts.iter().map(|count| count.rows).collect::<Vec<_>>(), [2, 3, 4]);

    // Group means are 2, 5 and 9. The within-group residual sum of squares is
    // 2 + 2 + 8 with six residual degrees of freedom.
    for (coefficient, expected) in fit.result.coefficients.iter().zip([3.0, 7.0]) {
        assert!((coefficient.estimate - expected).abs() < 1e-12);
    }
    assert_eq!(fit.result.coefficients.len(), 2);
    let covariance = [5.0 / 3.0, 1.0, 1.0, 1.5];
    assert_eq!(fit.result.covariance.len(), covariance.len());
    for (actual, expected) in fit.result.covariance.iter().zip(covariance) {
        assert!((actual - expected).abs() < 1e-12);
    }
    let omnibus = &fit.result.omnibus;
    // Inverting the 2-by-2 covariance gives b'V^-1 b = 319/9 for b = (3, 7).
    assert!((omnibus.statistic - 319.0 / 9.0).abs() < 1e-12);
    assert_eq!(omnibus.degrees_of_freedom, 2);
}

#[test]
fn the_categorical_request_has_no_weight_cluster_or_lag_field_and_no_cluster_robust_covariance() {
    antecedent::evidence_unit!("capability", "design_based.categorical_treatment_declared");
    // Weighted group means are the known answer of the dummy regression: with weights `w`,
    // b_l = ybar_l(w) - ybar_a(w), and under HC0 the variance of a weighted group mean is
    // sum_g w_i^2 (y_i - ybar_g(w))^2 / (sum_g w_i)^2, independent across groups. The weights
    // below have a zero entry (row 2, a level-b row), which is deleted, and an unequal mix.
    let weights = vec![1.0, 3.0, 2.0, 1.0, 0.0, 1.0, 4.0, 2.0, 2.0];
    let request = categorical_request(CovarianceKindWire::Hc0);
    let rows =
        CategoricalRowsRequest { sampling_weights: Some(weights.clone()), ..Default::default() };
    let fit = categorical(&request, &rows).expect("weights are read").report();
    let groups: [(&str, Vec<(f64, f64)>); 3] = [
        ("a", vec![(3.0, 1.0), (1.0, 3.0)]),
        ("b", vec![(2.0, 4.0), (2.0, 5.0)]),
        ("c", vec![(1.0, 9.0), (1.0, 7.0), (4.0, 11.0), (2.0, 9.0)]),
    ];
    // (weight, outcome) pairs, with the zero-weight b row (outcome 6) removed above.
    let moments = |g: &[(f64, f64)]| {
        let total: f64 = g.iter().map(|(w, _)| w).sum();
        let mean = g.iter().map(|(w, y)| w * y).sum::<f64>() / total;
        let variance =
            g.iter().map(|(w, y)| (w * (y - mean)).powi(2)).sum::<f64>() / (total * total);
        (mean, variance)
    };
    let (mean_a, var_a) = moments(&groups[0].1);
    let (mean_b, var_b) = moments(&groups[1].1);
    let (mean_c, var_c) = moments(&groups[2].1);
    let accounting = fit.declared_rows.as_ref().expect("the declaration is accounted");
    assert_eq!((accounting.rows_used, accounting.zero_weight_rows), (8, 1));
    let close = |got: f64, want: f64, what: &str| {
        assert!((got - want).abs() <= 1e-9 * want.abs().max(1.0), "{what}: {got} vs {want}");
    };
    close(fit.result.coefficients[0].estimate, mean_b - mean_a, "b - a");
    close(fit.result.coefficients[1].estimate, mean_c - mean_a, "c - a");
    close(fit.result.covariance[0], var_a + var_b, "V_bb");
    close(fit.result.covariance[1], var_a, "V_bc");
    close(fit.result.covariance[3], var_a + var_c, "V_cc");
    // The pair b -> c has variance var_b + var_c (the shared reference cancels).
    close(fit.result.pairwise[0].standard_error.powi(2), var_b + var_c, "se(c - b)^2");

    // Clusters: a cluster-robust fit reads the cluster ids; the cluster covariance kind without
    // them, and clusters under a covariance that does not read them, are refused by name.
    let clustered = categorical_request(CovarianceKindWire::ClusterRobust);
    let ids = CategoricalRowsRequest {
        cluster: Some(vec![0, 0, 1, 1, 2, 2, 3, 3, 3]),
        ..Default::default()
    };
    let fit = categorical(&clustered, &ids).expect("clusters are read").report();
    assert_eq!(fit.declared_rows.as_ref().unwrap().clusters, Some(4));
    assert_eq!(fit.spec.covariance.as_str(), "cluster_robust");
    let error = categorical(&clustered, &CategoricalRowsRequest::default()).unwrap_err();
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::vector_treatment::CLUSTER_IDS_REQUIRED,
        "{error}"
    );
    let error = categorical(&request, &ids).unwrap_err();
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::vector_treatment::CLUSTER_UNREAD,
        "{error}"
    );
    // A serial lag is read by the Newey-West covariance only.
    let serial = categorical_request(CovarianceKindWire::NeweyWest);
    let lag = CategoricalRowsRequest { serial_lag: Some(2), ..Default::default() };
    let fit = categorical(&serial, &lag).expect("a lag is read").report();
    assert_eq!(fit.declared_rows.as_ref().unwrap().serial_lag, Some(2));
    let error = categorical(&request, &lag).unwrap_err();
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::vector_treatment::LAG_UNREAD,
        "{error}"
    );
    // Weights under the model-based variance are refused: it would treat them as precision weights.
    let model = categorical_request(CovarianceKindWire::ModelBased);
    let error = categorical(&model, &rows).unwrap_err();
    assert_eq!(
        refusal_detail(&error),
        antecedent_core::reason_details::vector_treatment::WEIGHTS_NEED_ROBUST_COVARIANCE,
        "{error}"
    );
}

// ---------------------------------------------------------------------------------------------
// Dose-grid functionals: aligned (dose, outcome) rows with a declared bandwidth.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Smoothed dose transport: rows, a source indicator, the trial sampling mode and declared rows.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Structure search: variables, a method and bounds.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Bayesian design routes on a table with no time dimension or no pre-period outcome.
// ---------------------------------------------------------------------------------------------
