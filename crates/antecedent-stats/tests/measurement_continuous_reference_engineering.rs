//! Engineering tests of the surface `measurement_continuous_reference.rs` covers. `measurement_continuous_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::measurement_error::{
    ErrorVariance, LinearErrorData, LinearMoments, MeasurementErrorError,
    combine_imputations_linear, posterior_means, replicate_variance_components, rubin_combine,
};
use serde_json::Value;

fn reference() -> Value {
    serde_json::from_str(include_str!("oracle_data/measurement_continuous_reference.json"))
        .expect("frozen reference")
}

fn vec_of(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(|v| v.as_f64().expect("number")).collect()
}

fn counts_of(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("count")).expect("count fits"))
        .collect()
}

fn close(got: f64, want: f64, relative: f64, what: &str) {
    assert!((got - want).abs() <= 1e-13 + relative * want.abs(), "{what}: {got} vs {want}");
}

fn all_close(got: &[f64], want: &[f64], relative: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(*g, *w, relative, &format!("{what}[{i}]"));
    }
}

#[test]
fn unbalanced_replicates_give_the_one_way_random_effects_components() {
    let r = reference();
    let rep = &r["replicates"];
    let (c, influence) =
        replicate_variance_components(&vec_of(&rep["values"]), &counts_of(&rep["sizes"])).unwrap();
    close(c.within_variance, rep["within"].as_f64().unwrap(), 1e-12, "within");
    close(c.between_variance, rep["between"].as_f64().unwrap(), 1e-11, "between");
    close(c.intraclass_correlation, rep["icc"].as_f64().unwrap(), 1e-11, "icc");
    close(c.effective_replicates, rep["n0"].as_f64().unwrap(), 1e-12, "n0");
    close(c.grand_mean, rep["grand"].as_f64().unwrap(), 1e-12, "grand mean");
    close(
        c.within_variance_estimate_variance,
        rep["var_within"].as_f64().unwrap(),
        1e-11,
        "variance of the within variance",
    );
    assert_eq!(c.within_df.to_bits(), rep["df"].as_f64().unwrap().to_bits());
    all_close(&influence, &vec_of(&rep["xi"]), 1e-10, "influence");
}

#[test]
fn validation_error_variance_and_its_nonparametric_variance() {
    let r = reference();
    let v = &r["validation"];
    let (e, summary) = ErrorVariance::from_validation(&vec_of(&v["w"]), &vec_of(&v["x"])).unwrap();
    close(e.variance, v["variance"].as_f64().unwrap(), 1e-12, "variance");
    close(e.estimate_variance, v["estimate_variance"].as_f64().unwrap(), 1e-11, "its variance");
    assert!(e.influence.is_none(), "an independent validation sample retains no influence");
    close(summary.error_variance, e.variance, 0.0, "summary variance");
}

#[test]
fn a_reliability_at_or_below_zero_is_refused() {
    let r = reference();
    let main = &r["main"];
    let y = vec_of(&main["y"]);
    let w = vec_of(&main["wbar"]);
    let z = vec_of(&main["z"]);
    let counts = counts_of(&main["counts"]);
    let data = LinearErrorData {
        y: &y,
        w: &w,
        covariates: &z,
        covariate_count: 1,
        replicate_counts: Some(&counts),
    };
    // An error variance larger than the variance of W given the covariate leaves no latent signal.
    let huge = ErrorVariance::known(50.0, 0.0).unwrap();
    assert!(matches!(
        LinearMoments::accumulate(&data, &huge, 0.0),
        Err(MeasurementErrorError::ReliabilityNotPositive { reliability, floor })
            if reliability < 0.0 && floor == 0.0
    ));
}

#[test]
fn rubin_rules_combine_per_draw_fits_and_the_posterior_mean_is_the_draw_average() {
    let r = reference();
    let rub = &r["rubin"];
    let main = &r["main"];
    let draws: Vec<Vec<f64>> = rub["draws"].as_array().unwrap().iter().map(vec_of).collect();
    let flat: Vec<f64> = draws.iter().flatten().copied().collect();
    let combined =
        combine_imputations_linear(&vec_of(&main["y"]), &flat, draws.len(), &vec_of(&main["z"]), 1)
            .unwrap();
    all_close(&combined.coefficients, &vec_of(&rub["mean"]), 1e-10, "mean");
    all_close(&combined.within, &vec_of(&rub["within"]), 1e-9, "within");
    all_close(&combined.between, &vec_of(&rub["between"]), 1e-8, "between");
    all_close(&combined.covariance, &vec_of(&rub["total"]), 1e-8, "total");
    // The combination step alone reproduces the same numbers from the stored per-draw fits.
    let again = rubin_combine(&combined.draw_coefficients, &combined.draw_covariances).unwrap();
    assert_eq!(again.covariance, combined.covariance);
    all_close(
        &posterior_means(&flat, draws[0].len(), draws.len()).unwrap(),
        &vec_of(&rub["posterior_mean"]),
        1e-12,
        "posterior mean",
    );
    // One imputation cannot estimate the between-imputation variance.
    assert!(matches!(
        combine_imputations_linear(&vec_of(&main["y"]), &draws[0], 1, &vec_of(&main["z"]), 1),
        Err(MeasurementErrorError::InsufficientReplicates(
            "Rubin's rules need at least two imputations"
        ))
    ));
}
