//! Verification of the reconciliation of a law over a declared aggregation structure.
//!
//! The method is minimum-trace projection reconciliation (Hyndman, Ahmed, Athanasopoulos and
//! Shang 2011; Wickramasuriya, Athanasopoulos and Hyndman 2019; for probabilistic forecasts
//! applied to joint draws, Panagiotelis, Athanasopoulos, Gamakumara and Hyndman 2021). With `S`
//! the summing matrix of the structure (the declared aggregate rows, then an identity row per
//! bottom series) and `W` the covariance of the base-forecast errors, every joint draw `y` of
//! the base law is mapped to `S G y` with `G = (S' W^-1 S)^-1 S' W^-1`. The route implements
//! three choices of `W`: the identity, a declared diagonal and a Schafer-Strimmer shrinkage
//! estimate from declared error rows. A supplied covariance that is not diagonal is not an
//! input of the route.
//!
//! The claims checked here are:
//!
//! * the reconciled draws and their bottom block equal the projection computed by Nixtla's
//!   `hierarchicalforecast` 1.5.3 `MinTrace` (and by the formula in NumPy) for the identity
//!   (`ols`), a declared diagonal (`wls_struct`, `wls_var`) and the shrinkage estimator
//!   (`mint_shrink`), on two hierarchies, one with a weighted aggregate row;
//! * every reconciled draw is coherent: each aggregate equals its weighted sum of the bottom
//!   values;
//! * the sample covariance of the reconciled draws equals `P Sigma P'` with `P = S G` and
//!   `Sigma` the sample covariance of the base draws, which the reference stores;
//! * a base law that is already coherent is a fixed point of the map;
//! * a two-level example worked by hand.
//!
//! The assumptions are those of the method: the base forecasts are unbiased, and `W` is the
//! caller's declaration; nothing about the coverage or calibration of the reconciled law is
//! claimed. A sample covariance matrix that is not shrunk (`mint_cov`) is not a variant of the
//! route.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, Reconciliation, ReconciliationDeclaration, StructureRow,
    StructureTerm, reconcile_law,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_design::law_vocabulary::declare_law;
use antecedent_model::reconcile::ErrorEstimator;
use antecedent_stats::result_law::{
    AlignmentKey, Basis, DrawsLaw, LawEvidence, Reading, ResultLaw, Subject,
};
use serde_json::Value;

/// Relative tolerance of a reconciled value, against `max(1, |reference|)`.
///
/// The reference formula and `hierarchicalforecast` agree to 1.6e-14 over the stored values for
/// the identity and the diagonal estimators (the generator asserts 1e-9 and records the
/// measured maximum). The route solves two triangular systems from a Cholesky factor where the
/// reference inverts, so its rounding differs by a factor of the condition number of
/// `S' W^-1 S`, at most a few tens for these structures, times machine precision, times the
/// magnitude of the draws (about 50): well below 1e-12. 1e-9 leaves three orders of margin and
/// any wrong weight, order of rows or estimator moves a value by 1e-3 or more.
const TOLERANCE: f64 = 1e-9;

/// Relative tolerance against the package's own shrinkage output, which adds a ridge of 2e-8 to
/// the diagonal of `W`; the generator measured the covariance difference at 1.3e-8 and the
/// reconciled difference at 7.7e-9, so 1e-6 is the bound used.
const PACKAGE_RIDGE_TOLERANCE: f64 = 1e-6;

fn context() -> ExecutionContext {
    ExecutionContext::for_tests(61)
}

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    let bound = tolerance * want.abs().max(1.0);
    assert!((got - want).abs() <= bound, "{what}: got {got}, reference {want}, bound {bound}");
}

fn reals(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|entry| entry.as_f64().unwrap()).collect()
}

fn rows(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().flat_map(reals).collect()
}

fn texts(value: &Value) -> Vec<String> {
    value.as_array().unwrap().iter().map(|entry| entry.as_str().unwrap().to_owned()).collect()
}

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// Reconcile `values` (row-major draws, one column per name) under `plan`.
fn reconcile(
    values: Vec<f64>,
    names: &[String],
    plan: &ReconciliationDeclaration,
) -> Reconciliation {
    let mut writer = CanonicalWriter::new("test.law_reconciliation.rows");
    writer.text("one realisation per row");
    let key = AlignmentKey::DeclaredBlock(SemanticDigest::from_bytes(writer.finish()));
    let law = ResultLaw::Draws(DrawsLaw::new(values, names.len(), None, key).unwrap());
    let quantities: Vec<ScientificQuantity> = names.iter().map(|name| quantity(name)).collect();
    let declared = declare_law(
        law,
        &quantities,
        Reading::Observational,
        Subject::Outcome,
        Basis::Predictive,
        LawEvidence::undeclared(),
    )
    .unwrap();
    match reconcile_law(declared.law(), declared.declaration(), names, plan, &context()) {
        Ok(reconciled) => reconciled,
        Err(refusal) => panic!("the reconciliation was refused: {refusal}"),
    }
}

fn plan_of(
    case: &Value,
    covariance: ErrorCovarianceDeclaration,
    draws: usize,
) -> ReconciliationDeclaration {
    ReconciliationDeclaration {
        bottom: texts(&case["bottom"]),
        aggregates: case["aggregates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| StructureRow {
                name: row["name"].as_str().unwrap().to_owned(),
                terms: row["terms"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|term| StructureTerm {
                        bottom: term["bottom"].as_str().unwrap().to_owned(),
                        weight: term["weight"].as_f64().unwrap(),
                    })
                    .collect(),
            })
            .collect(),
        covariance,
        draws,
        seed: 1,
    }
}

fn covariance_of(case: &Value, estimator: &str, reference: &Value) -> ErrorCovarianceDeclaration {
    match estimator {
        "identity" => ErrorCovarianceDeclaration::Identity,
        "variance_scaling_structural" | "variance_scaling_residual" => {
            ErrorCovarianceDeclaration::VarianceScaling {
                variances: reals(&reference["variances"]),
            }
        }
        "shrinkage" => {
            let names = texts(&case["row_names"]);
            let data = rows(&reference["error_rows"]);
            ErrorCovarianceDeclaration::Shrinkage { rows: data.len() / names.len(), names, data }
        }
        other => panic!("unknown estimator {other}"),
    }
}

/// Sample covariance (denominator `N - 1`) of row-major draws with `width` columns.
fn sample_covariance(values: &[f64], width: usize) -> Vec<f64> {
    let n = values.len() / width;
    let means: Vec<f64> =
        (0..width).map(|j| (0..n).map(|i| values[i * width + j]).sum::<f64>() / n as f64).collect();
    let mut cov = vec![0.0; width * width];
    for a in 0..width {
        for b in 0..width {
            let sum: f64 = (0..n)
                .map(|i| (values[i * width + a] - means[a]) * (values[i * width + b] - means[b]))
                .sum();
            cov[a * width + b] = sum / (n as f64 - 1.0);
        }
    }
    cov
}

/// Every aggregate equals the weighted sum of its bottom values, to the rounding of that sum.
fn assert_coherent(all: &[f64], summing: &[f64], width: usize, bottom: usize, label: &str) {
    for (draw, row) in all.chunks_exact(width).enumerate() {
        let aggregates = width - bottom;
        for (r, line) in summing.chunks_exact(bottom).enumerate() {
            let sum: f64 = line.iter().zip(&row[aggregates..]).map(|(s, b)| s * b).sum();
            let scale: f64 =
                line.iter().zip(&row[aggregates..]).map(|(s, b)| (s * b).abs()).sum::<f64>()
                    + row[r].abs();
            // (terms + 1) roundings of relative size 2^-53, with a margin of 8.
            let bound = 8.0 * (bottom as f64 + 1.0) * f64::EPSILON * scale;
            assert!(
                (row[r] - sum).abs() <= bound,
                "{label}: draw {draw}, row {r}: {} vs {sum}, bound {bound}",
                row[r]
            );
        }
    }
}

/// The reconciled draws and the bottom block equal the pinned package's and the formula's
/// projection; they are coherent; their sample covariance is `P Sigma P'`; a coherent base law is
/// a fixed point.
#[test]
fn law_reconciliation_agrees_with_pinned_hierarchicalforecast() {
    antecedent::evidence_unit!("capability", "propagation_chain.law_reconciliation");

    let document: Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/composition/law_reconciliation/expected.json"
    ))
    .unwrap();
    for case in document["cases"].as_array().unwrap() {
        let label = case["case"].as_str().unwrap();
        let names = texts(&case["row_names"]);
        let width = names.len();
        let bottom = texts(&case["bottom"]).len();
        let summing = rows(&case["summing_matrix"]);
        let base = rows(&case["base_draws"]);
        let n_draws = base.len() / width;
        let estimators = case["estimators"].as_object().unwrap();
        assert_eq!(estimators.len(), 4, "{label}: estimators");
        for (estimator, reference) in estimators {
            let what = format!("{label} / {estimator}");
            let plan = plan_of(case, covariance_of(case, estimator, reference), n_draws);
            let reconciled = reconcile(base.clone(), &names, &plan);
            assert_eq!(reconciled.row_names(), names.as_slice(), "{what}: row names");
            assert_eq!(reconciled.n_draws(), n_draws, "{what}: draw count");

            // The projection of every draw, all levels and bottom block.
            let all = reconciled.draws().values();
            let expected_all = rows(&reference["reconciled"]);
            assert_eq!(all.len(), expected_all.len(), "{what}: shape");
            for (index, (got, want)) in all.iter().zip(&expected_all).enumerate() {
                close(*got, *want, TOLERANCE, &format!("{what}: reconciled value {index}"));
            }
            let expected_bottom = rows(&reference["bottom"]);
            for (index, (got, want)) in
                reconciled.bottom_draws().values().iter().zip(&expected_bottom).enumerate()
            {
                close(*got, *want, TOLERANCE, &format!("{what}: bottom value {index}"));
            }

            // The pinned package's own output, for the estimators where it has one. Its
            // shrinkage adds a ridge to the covariance, so that comparison is looser.
            let package = rows(&reference["package_reconciled"]);
            let package_tolerance =
                if estimator == "shrinkage" { PACKAGE_RIDGE_TOLERANCE } else { TOLERANCE };
            for (index, (got, want)) in all.iter().zip(&package).enumerate() {
                close(*got, *want, package_tolerance, &format!("{what}: package value {index}"));
            }

            // Coherence of every reconciled draw.
            assert_coherent(all, &summing, width, bottom, &what);
            assert!(reconciled.coherence().max_violation() < 1e-9, "{what}: recorded violation");

            // The covariance of the reconciled law is P Sigma P'.
            let covariance = sample_covariance(all, width);
            let expected_covariance = rows(&reference["reconciled_sample_covariance"]);
            for (index, (got, want)) in covariance.iter().zip(&expected_covariance).enumerate() {
                close(*got, *want, TOLERANCE, &format!("{what}: reconciled covariance {index}"));
            }

            // The estimator that was used is recorded, with its intensity when shrunk.
            match (estimator.as_str(), reconciled.estimator()) {
                ("identity", ErrorEstimator::Identity) => {}
                (
                    "variance_scaling_structural" | "variance_scaling_residual",
                    ErrorEstimator::VarianceScaling,
                ) => {}
                ("shrinkage", ErrorEstimator::Shrinkage { lambda, raw_lambda, n_error_rows }) => {
                    close(*lambda, reference["lambda"].as_f64().unwrap(), TOLERANCE, "lambda");
                    close(
                        *raw_lambda,
                        reference["raw_lambda"].as_f64().unwrap(),
                        TOLERANCE,
                        "raw lambda",
                    );
                    assert_eq!(*n_error_rows, reference["error_rows"].as_array().unwrap().len());
                }
                (name, other) => panic!("{what}: estimator {name} recorded as {other:?}"),
            }

            // A coherent base law is a fixed point: the draws come back unchanged.
            let coherent: Vec<f64> = rows(&case["coherent_bottom_draws"])
                .chunks_exact(bottom)
                .flat_map(|b| {
                    let aggregates = width - bottom;
                    let mut row = vec![0.0; width];
                    for (r, line) in summing.chunks_exact(bottom).enumerate() {
                        row[r] = if r < aggregates {
                            line.iter().zip(b).map(|(s, v)| s * v).sum()
                        } else {
                            b[r - aggregates]
                        };
                    }
                    row
                })
                .collect();
            let fixed = reconcile(coherent.clone(), &names, &plan);
            for (index, (got, want)) in fixed.draws().values().iter().zip(&coherent).enumerate() {
                close(*got, *want, TOLERANCE, &format!("{what}: fixed point value {index}"));
            }
        }
    }
}

/// A two-level example worked by hand: `total = a + b`.
///
/// `S = [[1, 1], [1, 0], [0, 1]]` over the bottom series `a`, `b`, with rows `(total, a, b)`.
/// The two base draws are `(10, 3, 4)` and `(7, 5, 4)`; their incoherence `e = total - a - b`
/// is 3 and -2.
///
/// *Identity covariance.* `S'S = [[2, 1], [1, 2]]` with determinant 3 and inverse
/// `[[2, -1], [-1, 2]] / 3`. For the first draw `S'y = (total + a, total + b) = (13, 14)`, so
/// `b = ((26 - 14) / 3, (-13 + 28) / 3) = (4, 5)` and the reconciled draw is `(9, 4, 5)`. In
/// general `total' = total - e / 3`, `a' = a + e / 3`, `b' = b + e / 3`: the second draw,
/// `e = -2`, gives `(7 + 2/3, 5 - 2/3, 4 - 2/3) = (23/3, 13/3, 10/3)`, and `13/3 + 10/3 = 23/3`.
///
/// *Declared diagonal `W = diag(2, 1, 1)`.* `W^-1 = diag(1/2, 1, 1)`,
/// `S' W^-1 S = [[3/2, 1/2], [1/2, 3/2]]` with determinant 2 and inverse
/// `[[3/2, -1/2], [-1/2, 3/2]] / 2`. For the first draw `S' W^-1 y = (total / 2 + a,
/// total / 2 + b) = (8, 9)`, so `b = ((12 - 4.5) / 2, (-4 + 13.5) / 2) = (3.75, 4.75)` and the
/// reconciled draw is `(8.5, 3.75, 4.75)`. The incoherence is shared in proportion to `W`:
/// `total' = total - (2 / 4) e`, `a' = a + (1 / 4) e`, `b' = b + (1 / 4) e`. The second draw
/// gives `(7 + 1, 5 - 0.5, 4 - 0.5) = (8, 4.5, 3.5)`.
///
/// The covariance of the reconciled draws is `P Sigma P'` with `P = S G`: every reconciled
/// draw is `P y`, so the sample covariance of the two reconciled draws equals `P` applied to
/// the sample covariance of the two base draws. With the identity covariance `P y = y - (e / 3)
/// (1, -1, -1)`, so the reconciled draws `(9, 4, 5)` and `(23/3, 13/3, 10/3)` differ by
/// `(4/3, -1/3, 5/3)`, and the sample covariance with two draws (denominator 1) is the outer
/// product of that difference divided by two: its `(0, 0)` entry is `(16/9) / 2 = 8/9`.
#[test]
fn law_reconciliation_matches_the_hand_derived_two_level_example() {
    antecedent::evidence_unit!("capability", "propagation_chain.law_reconciliation");

    let names: Vec<String> = ["total", "a", "b"].map(str::to_owned).to_vec();
    let plan = |covariance| ReconciliationDeclaration {
        bottom: vec!["a".into(), "b".into()],
        aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
        covariance,
        draws: 2,
        seed: 1,
    };
    let base = vec![10.0, 3.0, 4.0, 7.0, 5.0, 4.0];

    let identity = reconcile(base.clone(), &names, &plan(ErrorCovarianceDeclaration::Identity));
    let want = [9.0, 4.0, 5.0, 23.0 / 3.0, 13.0 / 3.0, 10.0 / 3.0];
    for (index, (got, want)) in identity.draws().values().iter().zip(want).enumerate() {
        close(*got, want, 1e-12, &format!("identity: value {index}"));
    }
    let covariance = sample_covariance(identity.draws().values(), 3);
    close(covariance[0], 8.0 / 9.0, 1e-12, "identity: variance of the total");
    close(covariance[4], 1.0 / 18.0, 1e-12, "identity: variance of a");

    let diagonal = reconcile(
        base,
        &names,
        &plan(ErrorCovarianceDeclaration::VarianceScaling { variances: vec![2.0, 1.0, 1.0] }),
    );
    let want = [8.5, 3.75, 4.75, 8.0, 4.5, 3.5];
    for (index, (got, want)) in diagonal.draws().values().iter().zip(want).enumerate() {
        close(*got, want, 1e-12, &format!("diagonal: value {index}"));
    }
    for (index, (got, want)) in
        diagonal.bottom_draws().values().iter().zip([3.75, 4.75, 4.5, 3.5]).enumerate()
    {
        close(*got, want, 1e-12, &format!("diagonal: bottom value {index}"));
    }
}
