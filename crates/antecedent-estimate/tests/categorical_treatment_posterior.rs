//! Categorical-treatment posterior against an independent derivation.
//!
//! Reference values come from an augmented-data least-squares route: the Normal-Inverse-Gamma
//! prior is written as pseudo-observations, the posterior mean is the least-squares solution of
//! the stacked system, `b_n = b0 + RSS_stacked / 2`, and the contrast quantiles are those of
//! `scipy.stats.t`. Dataset: `a = [1, 3]`, `b = [4, 6, 5]`, `c = [9, 7, 11, 9]` (rows
//! interleaved), reference `a`, level precision 0.5, intercept precision 0.01, `a0 = 2`,
//! `b0 = 1`. Then `a_n = 6.5` and `b_n = 16.515140670594`.

use antecedent_estimate::categorical_treatment::{
    CategoricalTreatmentInput, CategoricalTreatmentSpec, LevelScale,
};
use antecedent_estimate::categorical_treatment_posterior::{
    CategoricalPosteriorPrior, posterior_categorical_treatment,
};
use antecedent_estimate::vector_treatment::VectorCovariance;

#[path = "common/checks.rs"]
mod checks;

fn close(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() <= 1e-8, "{what}: {actual} vs {expected}");
}

fn input() -> CategoricalTreatmentInput<'static> {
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
    CategoricalTreatmentInput {
        outcome: rows.iter().map(|r| r.1).collect(),
        row_snapshot: "snap".into(),
        adjustment: vec![],
        levels: rows.iter().map(|r| r.0.to_string()).collect(),
    }
}

fn spec(scale: LevelScale) -> CategoricalTreatmentSpec {
    CategoricalTreatmentSpec {
        declared_levels: vec!["a".into(), "b".into(), "c".into()],
        scale,
        reference: "a".into(),
        min_level_rows: 2,
        pairwise: vec![("b".into(), "c".into())],
        monotonicity: None,
        covariance: VectorCovariance::ModelBased,
    }
}

fn prior() -> CategoricalPosteriorPrior {
    CategoricalPosteriorPrior {
        level_precision: 0.5,
        nuisance_precision: 0.01,
        variance_shape: 2.0,
        variance_scale: 1.0,
    }
}

#[test]
fn reported_contrast_intervals_equal_the_independent_student_t_quantiles() {
    // The interval each contrast reports is the equal-tailed 90% interval of the
    // independent scipy.stats.t quantiles pinned above, not a re-evaluation of the posterior.
    let posterior =
        posterior_categorical_treatment(&input(), &spec(LevelScale::Unordered), &prior(), 0.9)
            .unwrap();
    assert!((posterior.credible_level - 0.9).abs() < 1e-15);
    let pinned = [
        (&posterior.level_contrasts[0], -0.805_247_795_790, 3.345_577_036_554, "b - a"),
        (&posterior.level_contrasts[1], 2.884_143_902_253, 6.861_382_717_798, "c - a"),
        (&posterior.pairwise[0], 1.590_075_957_383, 5.615_121_421_905, "c - b"),
    ];
    for (contrast, lo, hi, what) in pinned {
        close(contrast.interval[0], lo, &format!("{what} reported lower"));
        close(contrast.interval[1], hi, &format!("{what} reported upper"));
    }
}
