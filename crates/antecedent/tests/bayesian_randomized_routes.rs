//! Bayesian arm contrasts and switchback effect of the randomized designs through the public
//! study facade. The two-arm Gaussian IPW pseudo-posterior is supported with calibration
//! `not_measured`; other constructions retain their separate scope. Each posterior is compared
//! with a reference computed outside the library (quadrature of the Beta and Student-t densities,
//! enumeration of the Beta-Binomial missing-count laws, exact conjugate moments, a whitened
//! least-squares derivation for the switchback), the retained artifact is read with an
//! independent loader, and every boundary is refused with its next attempt.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{
    BayesianConfig, CausalError, DesignPosteriorModel, EstimatorId, InferenceMode,
    RandomizedEffectQuery, Study, StudyResult,
};
use antecedent_core::{RandomizationDesign, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::randomized_posterior::ArmOutcomeModel;

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
}

fn units(n: usize, prefix: &str) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("{prefix}-{i}"))).collect()
}

fn bayes(model: Option<DesignPosteriorModel>) -> InferenceMode {
    let config = BayesianConfig::conjugate().n_draws(4000);
    InferenceMode::Bayesian(match model {
        Some(model) => config.design_model(model),
        None => config,
    })
}

fn column(result: &StudyResult, k: usize) -> (f64, f64, f64, f64) {
    let posterior = result.posterior.as_ref().expect("a posterior");
    let s = &posterior.summaries;
    (s.mean[k], s.sd[k], s.q025[k], s.q975[k])
}

mod dose_grid_route {
    //! The standalone Bayesian randomized dose-grid route (`bayesian.dose_grid`) through the
    //! facade: evaluated, exported, and consumed by a fresh reader that recomputes the
    //! posterior from the embedded table. The route has no `Study` query, so its retained
    //! artifact is the posterior-row artifact rather than an analysis-result body. The
    //! reference is the conjugate ridge posterior of the polynomial dose curve computed with
    //! numpy from the normal equations on the rescaled design, outside the library.
    #![allow(
        clippy::float_cmp,
        reason = "bit-identical replay of the stored posterior is the property under test"
    )]

    use antecedent::analysis::bayesian_posterior_row::{
        BayesianPosteriorRow, DOSE_GRID_POSTERIOR_ESTIMATOR, DoseGridPosteriorWire,
        PosteriorRowArtifactError, PosteriorRowConsumeLimits, PosteriorRowRequestWire,
        ResidualPriorWire,
    };
    use antecedent::prelude::ExecutionContext;

    use antecedent_io::dose_grid_functional_artifact::DoseFunctionalWire;

    const ROUTE: &str = "bayesian.dose_grid";
    const DOSE: [f64; 10] = [0.1, 0.5, 0.9, 1.4, 1.8, 2.2, 2.7, 3.1, 3.5, 3.9];
    const OUTCOME: [f64; 10] = [1.2, 1.9, 2.1, 3.0, 3.2, 3.1, 3.0, 2.6, 2.2, 1.5];

    fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
        assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
    }

    fn request(kind: &str) -> PosteriorRowRequestWire {
        let contrast = kind == "contrast";
        PosteriorRowRequestWire::DoseGrid(DoseGridPosteriorWire {
            design: "randomized_dose".into(),
            functional: DoseFunctionalWire {
                kind: kind.into(),
                from: contrast.then_some(1.0),
                to: contrast.then_some(3.0),
            },
            grid: if contrast { Vec::new() } else { vec![0.5, 2.0, 3.5] },
            support: (0.0, 4.0),
            coefficient_scales: vec![3.0, 2.0, 1.0],
            residual: ResidualPriorWire::KnownVariance(0.25),
            draws: 40_000,
            seed: 21,
            dose: DOSE.to_vec(),
            outcome: OUTCOME.to_vec(),
        })
    }

    fn live(kind: &str) -> BayesianPosteriorRow {
        let ctx = ExecutionContext::for_tests(0xD05E);
        BayesianPosteriorRow::evaluate_with_context(request(kind), &ctx).unwrap()
    }

    fn consume(bytes: &[u8]) -> Result<BayesianPosteriorRow, PosteriorRowArtifactError> {
        BayesianPosteriorRow::consume(bytes, PosteriorRowConsumeLimits::default())
    }

    #[derive(serde::Deserialize)]
    struct ExactConjugateMoments {
        mean: Vec<f64>,
        cov: Vec<f64>,
    }

    #[derive(serde::Deserialize)]
    struct ConjugateCase {
        name: String,
        dose: Vec<f64>,
        outcome: Vec<f64>,
        lo: f64,
        hi: f64,
        scales: Vec<f64>,
        functional: String,
        #[serde(default)]
        grid: Vec<f64>,
        from: Option<f64>,
        to: Option<f64>,
        known_variance: Option<f64>,
        expected: ExactConjugateMoments,
    }

    fn check_exact_conjugate_moments_across_the_reference_cases() {
        let cases: Vec<ConjugateCase> = serde_json::from_str(include_str!(
            "../../antecedent-estimate/tests/oracle_data/dose_grid_functional_bayesian_reference.json"
        ))
        .unwrap();
        let ctx = ExecutionContext::for_tests(0xD05E);
        let mut checked = 0;
        for case in cases {
            let Some(variance) = case.known_variance else { continue };
            let request = PosteriorRowRequestWire::DoseGrid(DoseGridPosteriorWire {
                design: "randomized_dose".into(),
                functional: DoseFunctionalWire {
                    kind: case.functional,
                    from: case.from,
                    to: case.to,
                },
                grid: case.grid,
                support: (case.lo, case.hi),
                coefficient_scales: case.scales,
                residual: ResidualPriorWire::KnownVariance(variance),
                draws: 256,
                seed: 7,
                dose: case.dose,
                outcome: case.outcome,
            });
            let row = BayesianPosteriorRow::evaluate_with_context(request, &ctx)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
            let published = row.result();
            let relative_tolerance = if case.name.starts_with("offset") { 1e-5 } else { 1e-8 };
            for (actual, expected, minimum_scale) in [
                (published.exact_mean.as_ref().unwrap(), &case.expected.mean, 1e-12_f64),
                (published.exact_covariance.as_ref().unwrap(), &case.expected.cov, 1e-300),
            ] {
                assert_eq!(actual.len(), expected.len(), "{}", case.name);
                let scale =
                    expected.iter().fold(minimum_scale, |scale, value| scale.max(value.abs()));
                for (&got, &want) in actual.iter().zip(expected) {
                    close(got, want, relative_tolerance * scale, &case.name);
                }
            }
            checked += 1;
        }
        assert_eq!(checked, 11);
    }

    #[test]
    fn the_bayesian_dose_grid_route_replays_to_the_conjugate_reference_through_a_fresh_consumer() {
        antecedent::evidence_unit!("capability", "estimate.dose_grid_posterior");
        assert_eq!(ROUTE, DOSE_GRID_POSTERIOR_ESTIMATOR);
        let references: [(&str, &[&str], &[f64], &[f64]); 3] = [
            (
                "level",
                &["level(0.5)", "level(2)", "level(3.5)"],
                &[2.018_449_65, 2.714_270_59, 2.318_891_91],
                &[
                    0.064_536_70,
                    0.016_412_15,
                    -0.005_911_84,
                    0.016_412_15,
                    0.041_541_01,
                    0.015_904_12,
                    -0.005_911_84,
                    0.015_904_12,
                    0.063_660_80,
                ],
            ),
            (
                "derivative",
                &["derivative(0.5)", "derivative(2)", "derivative(3.5)"],
                &[0.827_613_84, 0.100_147_42, -0.627_319_00],
                // Apply (0, 1/2, t), t = (d - 2)/2, to 0.25 * (X'X + diag(s^-2))^-1.
                &[
                    0.083_616_850_3,
                    0.015_526_759_9,
                    -0.052_563_330_5,
                    0.015_526_759_9,
                    0.015_557_910_1,
                    0.015_589_060_4,
                    -0.052_563_330_5,
                    0.015_589_060_4,
                    0.083_741_451_3,
                ],
            ),
            ("contrast", &["contrast(1->3)"], &[0.200_294_84], &[0.062_231_64]),
        ];
        for (kind, coordinates, mean, covariance) in references {
            let row = live(kind);
            assert_eq!(row.estimator(), ROUTE);
            let consumed = consume(&row.export().unwrap()).unwrap();
            // The consumed summaries are the live ones, bit for bit.
            assert_eq!(consumed.result(), row.result(), "{kind}: consumed equals live");
            assert_eq!(consumed.digests(), row.digests());
            let result = consumed.result();
            assert_eq!(result.coordinates, coordinates, "{kind}");
            assert!(!result.supported);
            assert_eq!(result.calibration, "not_measured");
            // And both equal the independent closed form.
            let exact = result.exact_mean.as_ref().unwrap();
            assert_eq!(exact.len(), coordinates.len(), "{kind}: exact mean length");
            assert_eq!(result.mean.len(), coordinates.len(), "{kind}: sampled mean length");
            for (got, want) in exact.iter().zip(mean) {
                close(*got, *want, 1e-7, kind);
            }
            for (got, want) in result.mean.iter().zip(mean) {
                close(*got, *want, 0.01, kind);
            }
            let width = coordinates.len();
            let exact_covariance = result.exact_covariance.as_ref().unwrap();
            let joint = result.covariance.as_ref().unwrap();
            assert_eq!(exact_covariance.len(), width * width, "{kind}: exact covariance size");
            assert_eq!(joint.len(), width * width, "{kind}: sampled covariance size");
            for (got, want) in exact_covariance.iter().zip(covariance) {
                close(*got, *want, 1e-7, kind);
            }
            for g in 0..width {
                let sd = covariance[g * width + g].sqrt();
                for h in 0..width {
                    let scale = sd * covariance[h * width + h].sqrt();
                    close(joint[g * width + h], covariance[g * width + h], 0.05 * scale, kind);
                }
                // The empirical 2.5% and 97.5% quantiles each have asymptotic Monte Carlo
                // standard error about 0.0134 * sd at 40,000 draws.
                close(result.lower[g], mean[g] - 1.959_963_984_54 * sd, 0.07 * sd, kind);
                close(result.upper[g], mean[g] + 1.959_963_984_54 * sd, 0.07 * sd, kind);
            }
        }
        check_exact_conjugate_moments_across_the_reference_cases();
    }
}
// ---------------------------------------------------------------- missing outcomes, weighted

fn run_weighted(
    data: &TabularData,
    query: RandomizedEffectQuery,
    inference: InferenceMode,
    estimator: Option<EstimatorId>,
    missing: Option<antecedent_data::MissingDeclaration>,
) -> Result<StudyResult, CausalError> {
    let ctx = ExecutionContext::for_tests(0xB1A6);
    let mut builder = Study::tabular(data.clone()).query(query).inference(inference);
    if let Some(estimator) = estimator {
        builder = builder.estimator(estimator);
    }
    if let Some(missing) = missing {
        builder = builder.missing(missing);
    }
    builder.build()?.prepare(&ctx)?.estimate(data, &ctx)
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "the fixture matches the optional missingness input used by its cases"
)]
fn inverse_probability(covariates: &[u32]) -> Option<antecedent_data::MissingDeclaration> {
    Some(
        antecedent_data::MissingDeclaration::new(
            antecedent_data::MissingPolicy::InverseProbabilityOfObservation,
        )
        .with_covariates(covariates.iter().map(|&c| VariableId::from_raw(c)).collect::<Vec<_>>()),
    )
}

/// Independent check previously cited by the claim of graphless
/// `randomized_effect:bernoulli:gaussian_ipow_modular_posterior:conditional_pseudo_posterior_pointwise_95_quantiles`,
/// graphless
/// `randomized_effect:complete:gaussian_ipow_modular_posterior:conditional_pseudo_posterior_pointwise_95_quantiles`;
/// kept a scientific row after the per-unit citation fields were removed.
#[test]
fn supported_ipow_posterior_recovers_the_causal_target_and_declared_prior_update() {
    // In each arm, half the units have baseline z=0 and half z=1, with
    // Y(a)=1+2a+5z+e and balanced e=+-1. Response is 3/4 vs 1/4 by z in
    // control, reversed in treatment. Thus complete-case bias is 2.5, while
    // the post-stratified arm contrast is exactly the structural effect 2.
    for design in
        [RandomizationDesign::Bernoulli, RandomizationDesign::Complete { treated_units: 64 }]
    {
        for pseudo_units in [0.001, 5.0] {
            let mut y = Vec::new();
            let mut z = Vec::new();
            let mut assigned = Vec::new();
            let mut independent_pseudo = [Vec::new(), Vec::new()];
            let mut responder_sums = [0.0; 2];
            let mut responder_counts = [0; 2];
            for unit in 0..64 {
                let baseline = usize::from(unit >= 32);
                for arm in 0..2 {
                    let count = if arm == baseline { 24 } else { 8 };
                    let pi = f64::from(count) / 32.0;
                    let seen = unit % 32 < count;
                    let centre = 1.0 + 2.0 * arm as f64 + 5.0 * baseline as f64;
                    let noise = if unit % 2 == 0 { -1.0 } else { 1.0 };
                    y.push(if seen { centre + noise } else { f64::NAN });
                    z.push(baseline as f64);
                    assigned.push(arm == 1);
                    independent_pseudo[arm].push(centre + if seen { noise / pi } else { 0.0 });
                    if seen {
                        responder_sums[arm] += centre + noise;
                        responder_counts[arm] += 1;
                    }
                }
            }
            let naive = responder_sums[1] / f64::from(responder_counts[1])
                - responder_sums[0] / f64::from(responder_counts[0]);
            assert!((naive - 4.5).abs() < 1e-12);
            let data =
                TabularData::from_f64_columns([("outcome", y.as_slice()), ("z", z.as_slice())])
                    .unwrap();
            let query = RandomizedEffectQuery::with_design(
                design.clone(),
                VariableId::from_raw(0),
                assigned,
                vec![0.5; 128],
                units(128, "unit"),
                units(128, "outcome"),
                ("control", "treated"),
            );
            let prior = antecedent_estimate::randomized_posterior::ArmNormalPrior {
                mean: 0.0,
                pseudo_units,
                variance_shape: 2.0,
                variance_scale: 1.0,
            };
            // Definition-level NIG update on independently derived saturated-stratum
            // pseudo-outcomes, without either product fitting routine.
            let moments: Vec<(f64, f64)> = independent_pseudo
                .iter()
                .map(|values| {
                    let n = values.len() as f64;
                    let mean = values.iter().sum::<f64>() / n;
                    let kappa = prior.pseudo_units + n;
                    let shape = prior.variance_shape + n / 2.0;
                    let scale = prior.variance_scale
                        + 0.5 * values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                        + prior.pseudo_units * n * (mean - prior.mean).powi(2) / (2.0 * kappa);
                    (
                        (prior.pseudo_units * prior.mean + n * mean) / kappa,
                        scale / (kappa * (shape - 1.0)),
                    )
                })
                .collect();
            let result = run_weighted(
                &data,
                query,
                bayes(Some(DesignPosteriorModel::ArmOutcome {
                    model: ArmOutcomeModel::Gaussian(prior),
                })),
                Some(EstimatorId::BayesianRandomizedSuperpopulation),
                inverse_probability(&[1]),
            )
            .unwrap();
            assert_eq!(result.support_status(), Some(antecedent::CellStatus::Supported));
            let (mean, sd, _, _) = column(&result, 0);
            close(mean, moments[1].0 - moments[0].0, 5e-3, "known-target posterior mean");
            close(sd, (moments[0].1 + moments[1].1).sqrt(), 6e-3, "known-target posterior spread");
            close(mean, 2.0 * 64.0 / (64.0 + pseudo_units), 5e-3, "declared prior shrinkage");
        }
    }
}
