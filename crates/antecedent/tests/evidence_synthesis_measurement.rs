//! Repeated-sampling coverage of the pooled-mean intervals of the evidence
//! ledger, whole method: independent studies generate raw rows, each study is
//! summarized (estimate and estimated sampling variance), the summaries are
//! registered as disjoint ledger sources, pooled through the session and the
//! interval is read from the session's own construction.
//!
//! Two constructions are measured over the advertised family of 5, 10, 15, 20,
//! 25 and 30 studies, each at three per-study sample sizes (`grid_n(100)`). The
//! records are keyed by the study-count range and by the observations of the
//! smallest study, so a count inside the range is supported only because every
//! count visited here passed:
//!
//! * fixed-effect inverse-variance pooling, Wald `z` interval, on homogeneous
//!   studies with unequal noise scales;
//! * equal-study Gaussian pooling with a study-level Student `t` interval,
//!   on studies whose true effects vary around one mean: moderate
//!   declared heterogeneity (between-study standard deviation half the typical
//!   study standard error), strong heterogeneity with a four-fold spread of
//!   study noise scales, and homogeneous studies (heterogeneity absent, where
//!   the interval must stay valid).
//!
//! The Gaussian study-level construction guarantees at least nominal coverage
//! for independent marginally Gaussian estimates with a common superpopulation
//! mean and arbitrary unequal variances (Ibragimov--Mueller 2010, section 2.1).
//! Its distinct `conservative_point` role tests the existing lower coverage
//! floor, retaining all original DGPs, seeds and reporting requirements. It
//! does not relabel the old DL/HKSJ construction as calibrated.
//!
//! The moderate-heterogeneity and fixed-effect designs also assert interval
//! usefulness: the median half-width stays within the acceptance ratio to the
//! root-mean-square study standard error at that study count.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};
use antecedent::{
    BetweenStudy, BorrowingRequest, DependenceRangeRequest, PoolingDeclaration, PoolingRequest,
    StudyBuilder, StudyEstimate, StudySummary, SynthesisValue,
};
use antecedent_core::ExecutionContext;
use antecedent_stats::synthesis::{MeanPrior, TauPrior};
use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_n, grid_seed, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const MEAN: f64 = 0.5;
/// Per-study sample size at the base grid point.
const STUDY_ROWS: usize = 100;

/// Normal measurements use the new method. Attestation replay derives this
/// override from a stored legacy construction, never from a desired outcome.
fn protocol_version() -> u32 {
    static VERSION: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VERSION.get_or_init(|| {
        let raw =
            std::env::var("ANTECEDENT_SYNTHESIS_PROTOCOL_VERSION").unwrap_or_else(|_| "2".into());
        raw.parse::<u32>()
            .ok()
            .filter(|version| matches!(version, 1 | 2))
            .unwrap_or_else(|| panic!("ANTECEDENT_SYNTHESIS_PROTOCOL_VERSION={raw}: want 1 or 2"))
    })
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// How the studies' true effects and noise scales are generated.
#[derive(Clone, Copy)]
struct Design {
    /// Fixed-effect Wald `z` (`true`) or conservative Gaussian study-level `t`.
    fixed_effect: bool,
    /// Between-study standard deviation as a multiple of the root-mean-square
    /// study standard error; zero is homogeneous.
    heterogeneity: f64,
    /// Study noise scales cycle through `1 + step * (0..cycle)`.
    scale_cycle: usize,
    scale_step: f64,
}

impl Design {
    /// Homogeneous studies, noise scales 1, 1.5 and 2.
    const FIXED_EFFECT: Self =
        Self { fixed_effect: true, heterogeneity: 0.0, scale_cycle: 3, scale_step: 0.5 };
    /// Declared heterogeneity of half the typical study standard error.
    const MODERATE: Self =
        Self { fixed_effect: false, heterogeneity: 0.5, scale_cycle: 3, scale_step: 0.5 };
    /// Heterogeneity twice the typical study standard error, noise scales 1 to 4.
    const STRONG: Self =
        Self { fixed_effect: false, heterogeneity: 2.0, scale_cycle: 4, scale_step: 1.0 };
    /// No heterogeneity under the random-effects construction.
    const ABSENT: Self =
        Self { fixed_effect: false, heterogeneity: 0.0, scale_cycle: 3, scale_step: 0.5 };

    fn scale(self, study: usize) -> f64 {
        1.0 + (study % self.scale_cycle) as f64 * self.scale_step
    }
}

/// One study's raw rows summarized: sample mean and estimated variance of it.
fn summarize(rng: &mut Rng, effect: f64, scale: f64, n: usize) -> (f64, f64) {
    let rows: Vec<f64> = (0..n).map(|_| effect + scale * rng.normal()).collect();
    let mean = rows.iter().sum::<f64>() / n as f64;
    let ss: f64 = rows.iter().map(|y| (y - mean) * (y - mean)).sum();
    (mean, ss / (n as f64 - 1.0) / n as f64)
}

/// One replicate: the interval construction and its half-width relative to the
/// root-mean-square study standard error.
fn replicate(
    design: Design,
    studies: usize,
    n: usize,
    seed: u64,
    replicate: u64,
) -> Option<(antecedent::analysis::evidence_ledger::PooledIntervalCandidate, f64)> {
    replicate_with_protocol(design, studies, n, seed, replicate, protocol_version())
}

fn replicate_with_protocol(
    design: Design,
    studies: usize,
    n: usize,
    seed: u64,
    replicate: u64,
    protocol: u32,
) -> Option<(antecedent::analysis::evidence_ledger::PooledIntervalCandidate, f64)> {
    let mut rng = Rng(grid_seed(seed + replicate));
    let mut session = StudyBuilder::evidence_ledger();
    let mut summaries = Vec::with_capacity(studies);
    let rms_scale =
        ((0..studies).map(|s| design.scale(s).powi(2)).sum::<f64>() / studies as f64).sqrt();
    let tau = design.heterogeneity * rms_scale / (n as f64).sqrt();
    for study in 0..studies {
        let rows: Vec<ObservationId> = (0..n)
            .map(|i| {
                ObservationId::from_key("study", &(((study as u64) << 32) | i as u64).to_le_bytes())
            })
            .collect();
        let source = session
            .add_source(
                SourceDeclaration::new(format!("study_{study}"), SourceKind::ObservationSet)
                    .with_observations(rows),
            )
            .ok()?;
        let effect = MEAN + tau * rng.normal();
        let (estimate, variance) = summarize(&mut rng, effect, design.scale(study), n);
        summaries.push(StudySummary { source, estimate, variance });
    }
    let rms_se =
        (summaries.iter().map(|s| s.variance).sum::<f64>() / summaries.len() as f64).sqrt();
    let ctx = ExecutionContext::for_tests(seed + replicate);
    // A predeclared consumer witness at the first counter of each legacy grid
    // exercises the actual artifact implementation without adding a serialization
    // workload to every Monte Carlo draw. The native producer/tally remains the
    // stored construction; this is not a new consumer-coverage claim.
    let witness =
        ((design.fixed_effect || protocol == 1) && replicate == 0).then(|| summaries.clone());
    let request = PoolingRequest { label: "pooled".to_owned(), summaries, replaces: None };
    let result = if design.fixed_effect {
        session.pool_summaries(request, PoolingDeclaration::Independent, &ctx).ok()?.result
    } else if protocol == 1 {
        session.random_effects(request, BetweenStudy::DerSimonianLaird, &ctx).ok()?.result
    } else {
        session.pool_gaussian_studies(request, &ctx).ok()?.result
    };
    let candidate = session.pooled_interval_candidate(result).ok()?;
    // The scored endpoints are the ones `pooled_interval` publishes (owned by
    // `propagation_chain.evidence_ledger_pooled_interval`); the candidate supplies the key they are bound under.
    let published = session
        .pooled_interval_in(result, &antecedent_core::ExecutionContext::for_tests(0))
        .ok()?;
    assert_eq!(published.method, candidate.method, "published construction changed");
    assert_eq!(published.lower.to_bits(), candidate.lower.to_bits(), "published lower changed");
    assert_eq!(published.upper.to_bits(), candidate.upper.to_bits(), "published upper changed");
    if let Some(summaries) = witness {
        let export = session
            .export("legacy-synthesis-calibration-replay")
            .expect("legacy synthesis producer must seal its real artifact");
        let consumed = antecedent::analysis::evidence_ledger::consume_evidence_ledger_artifact(
            &export.bytes,
            Some(&export.identity),
        )
        .expect("legacy synthesis artifact must independently replay");
        assert_eq!(consumed.identity(), export.identity);
        let recomputed = consumed
            .synthesis_of(result)
            .expect("consumer must recompute the original synthesis result");
        let mean = recomputed.values[0];
        let half = if design.fixed_effect {
            assert_eq!(recomputed.method, "fixed_effect_inverse_variance");
            antecedent_stats::normal_ppf(0.5 + LEVEL / 2.0) * recomputed.values[1].sqrt()
        } else {
            assert_eq!(recomputed.method, "random_effects_dersimonian_laird");
            let tau_squared = recomputed.values[2];
            let precision: Vec<f64> =
                summaries.iter().map(|s| 1.0 / (s.variance + tau_squared)).collect();
            let total: f64 = precision.iter().sum();
            let spread: f64 = precision
                .iter()
                .zip(&summaries)
                .map(|(w, s)| w * (s.estimate - mean) * (s.estimate - mean))
                .sum();
            let variance = (spread / (studies - 1) as f64).max(1.0) / total;
            antecedent_stats::student_t_ppf(0.5 + LEVEL / 2.0, (studies - 1) as f64)
                * variance.sqrt()
        };
        assert_eq!(mean.to_bits(), candidate.estimate.to_bits(), "consumer mean changed");
        assert_eq!(
            (mean - half).to_bits(),
            candidate.lower.to_bits(),
            "consumer lower endpoint changed"
        );
        assert_eq!(
            (mean + half).to_bits(),
            candidate.upper.to_bits(),
            "consumer upper endpoint changed"
        );
        eprintln!(
            "calibration-replay synthesis_artifact_verified method={} studies={studies} rows={n} first_counter=0",
            recomputed.method,
        );
    }
    let half_width = (candidate.upper - candidate.lower) / 2.0;
    Some((candidate, half_width / rms_se))
}

/// Largest median ratio of the interval half-width to the root-mean-square
/// study standard error accepted at a study count.
fn usefulness_bound(studies: usize) -> f64 {
    match studies {
        5 => 1.68,
        10 => 1.19,
        15 => 0.97,
        20 => 0.84,
        25 => 0.75,
        30 => 0.68,
        other => unreachable!("{other} studies are not in the measured family"),
    }
}

fn measure(
    design: Design,
    studies: usize,
    useful: bool,
    test: &'static str,
    dgp: &'static str,
    seed: u64,
) {
    eprintln!("measurement-protocol synthesis_source_version={}", protocol_version());
    let n = grid_n(STUDY_ROWS);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp,
            interval: if design.fixed_effect {
                "wald_z"
            } else if protocol_version() == 1 {
                "hksj_t"
            } else {
                "independent_gaussian_study_t"
            },
        },
        LEVEL,
    )
    .measures("capability", "propagation_chain.evidence_ledger_pooled_interval")
    .for_product(if design.fixed_effect {
        "evidence_ledger.pooled_interval.measured_mean"
    } else {
        "evidence_ledger.pooled_interval.equal_study_gaussian"
    });
    let replicates = map_replicates(n_sim(), |r| replicate(design, studies, n, seed, r));
    let mut ratios = Vec::with_capacity(replicates.len());
    for outcome in replicates {
        match outcome {
            Some((candidate, ratio)) => {
                let basis = &candidate.basis;
                let construction = Construction {
                    query: basis.query.to_string(),
                    graph_class: basis.graph_class.to_string(),
                    structure: basis.structure.to_string(),
                    modality: basis.modality.to_string(),
                    inference: basis.inference.to_string(),
                    estimator: basis.estimator.to_string(),
                    interval_method: basis.interval_method.to_string(),
                    se_kind: basis.se_kind.to_string(),
                    dependence: basis.dependence.to_string(),
                    posterior: basis.posterior.to_string(),
                    functional: basis.functional.to_string(),
                    identification: basis.identification.to_string(),
                    reported_level: candidate.level,
                    unit: Some(
                        "capability\tpropagation_chain.evidence_ledger_pooled_interval".into(),
                    ),
                };
                tally.bind_validation(
                    &construction,
                    ScopeFacts {
                        row_count: basis.row_count,
                        replicates_ok: None,
                        posterior_draws: None,
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                tally.record(Some((candidate.lower, candidate.upper)), MEAN);
                ratios.push(ratio);
            }
            None => tally.skip(),
        }
    }
    if design.fixed_effect || protocol_version() == 1 {
        tally.assert();
    } else {
        tally.assert_gaussian_study_t();
    }
    if useful {
        ratios.sort_by(f64::total_cmp);
        let median = ratios[ratios.len() / 2];
        let bound = usefulness_bound(studies);
        assert!(
            median <= bound,
            "{test}: median half-width is {median:.3} study standard errors, above {bound}"
        );
    }
}

// Claim: the 95% Wald `z` interval of the fixed-effect pooled mean covers the
// common effect of homogeneous studies of estimated variance.
#[doc = "antecedent-measurement-group 643 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.measured_mean cov.pooled_effect.no_graph.frequentist.wald_z.l95.pooled_fixed_effect_five_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_fixed_effect_five_studies() {
    measure(
        Design::FIXED_EFFECT,
        5,
        true,
        "pooled_fixed_effect_five_studies",
        "homogeneous_gaussian_studies_unequal_scale",
        0x5e10_0000,
    );
}

#[doc = "antecedent-measurement-group 644 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.measured_mean cov.pooled_effect.no_graph.frequentist.wald_z.l95.pooled_fixed_effect_ten_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_fixed_effect_ten_studies() {
    measure(
        Design::FIXED_EFFECT,
        10,
        true,
        "pooled_fixed_effect_ten_studies",
        "homogeneous_gaussian_studies_unequal_scale",
        0x5e10_0000 + 0x10000,
    );
}

#[doc = "antecedent-measurement-group 645 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.measured_mean cov.pooled_effect.no_graph.frequentist.wald_z.l95.pooled_fixed_effect_fifteen_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_fixed_effect_fifteen_studies() {
    measure(
        Design::FIXED_EFFECT,
        15,
        true,
        "pooled_fixed_effect_fifteen_studies",
        "homogeneous_gaussian_studies_unequal_scale",
        0x5e10_0000 + 0x20000,
    );
}

#[doc = "antecedent-measurement-group 646 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.measured_mean cov.pooled_effect.no_graph.frequentist.wald_z.l95.pooled_fixed_effect_twenty_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_fixed_effect_twenty_studies() {
    measure(
        Design::FIXED_EFFECT,
        20,
        true,
        "pooled_fixed_effect_twenty_studies",
        "homogeneous_gaussian_studies_unequal_scale",
        0x5e10_0000 + 0x30000,
    );
}

#[doc = "antecedent-measurement-group 647 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.measured_mean cov.pooled_effect.no_graph.frequentist.wald_z.l95.pooled_fixed_effect_twenty_five_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_fixed_effect_twenty_five_studies() {
    measure(
        Design::FIXED_EFFECT,
        25,
        true,
        "pooled_fixed_effect_twenty_five_studies",
        "homogeneous_gaussian_studies_unequal_scale",
        0x5e10_0000 + 0x40000,
    );
}

#[doc = "antecedent-measurement-group 648 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.measured_mean cov.pooled_effect.no_graph.frequentist.wald_z.l95.pooled_fixed_effect_thirty_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_fixed_effect_thirty_studies() {
    measure(
        Design::FIXED_EFFECT,
        30,
        true,
        "pooled_fixed_effect_thirty_studies",
        "homogeneous_gaussian_studies_unequal_scale",
        0x5e10_0000 + 0x50000,
    );
}

// Claim: the 95% Hartung-Knapp-Sidik-Jonkman interval of the random-effects
// pooled mean covers the mean of the study effects under declared heterogeneity.
#[doc = "antecedent-measurement-group 649 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_five_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_five_studies() {
    measure(
        Design::MODERATE,
        5,
        true,
        "pooled_random_effects_five_studies",
        "heterogeneous_gaussian_studies_unequal_scale",
        0x5e20_0000,
    );
}

#[doc = "antecedent-measurement-group 650 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_ten_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_ten_studies() {
    measure(
        Design::MODERATE,
        10,
        true,
        "pooled_random_effects_ten_studies",
        "heterogeneous_gaussian_studies_unequal_scale",
        0x5e20_0000 + 0x10000,
    );
}

#[doc = "antecedent-measurement-group 651 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_fifteen_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_fifteen_studies() {
    measure(
        Design::MODERATE,
        15,
        true,
        "pooled_random_effects_fifteen_studies",
        "heterogeneous_gaussian_studies_unequal_scale",
        0x5e20_0000 + 0x20000,
    );
}

#[doc = "antecedent-measurement-group 652 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_twenty_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_twenty_studies() {
    measure(
        Design::MODERATE,
        20,
        true,
        "pooled_random_effects_twenty_studies",
        "heterogeneous_gaussian_studies_unequal_scale",
        0x5e20_0000 + 0x30000,
    );
}

#[doc = "antecedent-measurement-group 653 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_twenty_five_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_twenty_five_studies() {
    measure(
        Design::MODERATE,
        25,
        true,
        "pooled_random_effects_twenty_five_studies",
        "heterogeneous_gaussian_studies_unequal_scale",
        0x5e20_0000 + 0x40000,
    );
}

#[doc = "antecedent-measurement-group 654 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_thirty_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_thirty_studies() {
    measure(
        Design::MODERATE,
        30,
        true,
        "pooled_random_effects_thirty_studies",
        "heterogeneous_gaussian_studies_unequal_scale",
        0x5e20_0000 + 0x50000,
    );
}

// Strong heterogeneity and a four-fold spread of noise scales: coverage only.
#[doc = "antecedent-measurement-group 655 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_strong_heterogeneity_five_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_strong_heterogeneity_five_studies() {
    measure(
        Design::STRONG,
        5,
        false,
        "pooled_random_effects_strong_heterogeneity_five_studies",
        "strongly_heterogeneous_gaussian_studies_wide_scale_spread",
        0x5e30_0000,
    );
}

#[doc = "antecedent-measurement-group 656 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_strong_heterogeneity_fifteen_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_strong_heterogeneity_fifteen_studies() {
    measure(
        Design::STRONG,
        15,
        false,
        "pooled_random_effects_strong_heterogeneity_fifteen_studies",
        "strongly_heterogeneous_gaussian_studies_wide_scale_spread",
        0x5e30_0000 + 0x20000,
    );
}

#[doc = "antecedent-measurement-group 657 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_strong_heterogeneity_thirty_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_strong_heterogeneity_thirty_studies() {
    measure(
        Design::STRONG,
        30,
        false,
        "pooled_random_effects_strong_heterogeneity_thirty_studies",
        "strongly_heterogeneous_gaussian_studies_wide_scale_spread",
        0x5e30_0000 + 0x50000,
    );
}

// No heterogeneity under the random-effects construction: the interval stays valid.
#[doc = "antecedent-measurement-group 658 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_homogeneous_five_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_homogeneous_five_studies() {
    measure(
        Design::ABSENT,
        5,
        false,
        "pooled_random_effects_homogeneous_five_studies",
        "homogeneous_gaussian_studies_unequal_scale_random_effects",
        0x5e40_0000,
    );
}

#[doc = "antecedent-measurement-group 659 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_homogeneous_fifteen_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_homogeneous_fifteen_studies() {
    measure(
        Design::ABSENT,
        15,
        false,
        "pooled_random_effects_homogeneous_fifteen_studies",
        "homogeneous_gaussian_studies_unequal_scale_random_effects",
        0x5e40_0000 + 0x20000,
    );
}

#[doc = "antecedent-measurement-group 660 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.equal_study_gaussian cov.pooled_effect.no_graph.frequentist.independent_gaussian_study_t.l95.pooled_random_effects_homogeneous_thirty_studies.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: final measurement only"]
fn pooled_random_effects_homogeneous_thirty_studies() {
    measure(
        Design::ABSENT,
        30,
        false,
        "pooled_random_effects_homogeneous_thirty_studies",
        "homogeneous_gaussian_studies_unequal_scale_random_effects",
        0x5e40_0000 + 0x50000,
    );
}

#[doc = "antecedent-measurement-group 2304 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.historical_strong_hksj_candidates cov.pooled_effect.no_graph.frequentist.hksj_t.l95.historical_hksj_candidate_covers_the_strong_heterogeneity_mean.v2_validation_not_applicable.five_studies"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_pooled_interval evidence_ledger.pooled_interval.historical_strong_hksj_candidates cov.pooled_effect.no_graph.frequentist.hksj_t.l95.historical_hksj_candidate_covers_the_strong_heterogeneity_mean.v2_validation_not_applicable.fifteen_studies"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn historical_hksj_candidate_covers_the_strong_heterogeneity_mean() {
    // The unchanged DerSimonian-Laird Hartung-Knapp-Sidik-Jonkman candidate of the closed
    // historical route, on strongly heterogeneous Gaussian studies (between-study standard
    // deviation twice the typical study standard error, noise scales 1 to 4). Truth is the
    // mean of the study effects, 0.5. Nominal 0.95 within 3 MCSE at each grid point.
    let test = "historical_hksj_candidate_covers_the_strong_heterogeneity_mean";
    let n = grid_n(STUDY_ROWS);
    for (studies, label, seed) in
        [(5, "five_studies", 0x5e50_0000_u64), (15, "fifteen_studies", 0x5e50_0000 + 0x20000)]
    {
        let mut tally = CoverageTally::for_record(
            RecordKey {
                test,
                dgp: "strongly_heterogeneous_gaussian_studies_wide_scale_spread",
                interval: "hksj_t",
            },
            LEVEL,
        )
        .labelled(label)
        .measures("capability", "propagation_chain.evidence_ledger_pooled_interval")
        .for_product("evidence_ledger.pooled_interval.historical_strong_hksj_candidates");
        let replicates = map_replicates(n_sim(), |r| {
            replicate_with_protocol(Design::STRONG, studies, n, seed, r, 1)
        });
        for outcome in replicates {
            let Some((candidate, _)) = outcome else {
                tally.skip();
                continue;
            };
            assert_eq!(candidate.method, "hksj_t", "{test}: the historical candidate");
            let basis = &candidate.basis;
            let construction = Construction {
                query: basis.query.to_string(),
                graph_class: basis.graph_class.to_string(),
                structure: basis.structure.to_string(),
                modality: basis.modality.to_string(),
                inference: basis.inference.to_string(),
                estimator: basis.estimator.to_string(),
                interval_method: basis.interval_method.to_string(),
                se_kind: basis.se_kind.to_string(),
                dependence: basis.dependence.to_string(),
                posterior: basis.posterior.to_string(),
                functional: basis.functional.to_string(),
                identification: basis.identification.to_string(),
                reported_level: candidate.level,
                unit: Some("capability\tpropagation_chain.evidence_ledger_pooled_interval".into()),
            };
            tally.bind_validation(
                &construction,
                ScopeFacts {
                    row_count: basis.row_count,
                    replicates_ok: None,
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
            tally.record(Some((candidate.lower, candidate.upper)), MEAN);
        }
        tally.assert();
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
/// Point against the constant the existing fixture already asserts.
fn score_known_point(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> f64 + Sync,
    truth: f64,
    rows: u64,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test: "known_point_matches_the_fixture", dgp, interval: "none" },
        LEVEL,
    )
    .labelled(label)
    .measures("capability", unit)
    .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| compute()) {
        let matched = (returned - truth).abs() <= 1e-12;
        assert!(matched, "{label}: {returned} vs {truth}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("absolute_error_of_the_published_point_at_most_1e-12");
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 1978 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_equal_study_gaussian evidence_ledger.equal_study_gaussian.product.1 cov.study_mean.not_applicable.frequentist.none.l95.known_point_matches_the_fixture.v2_validation_not_applicable.equal_study_gaussian"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_statistical_pooling evidence_ledger.statistical_pooling.point.1 cov.fixed_effect.not_applicable.frequentist.none.l95.known_point_matches_the_fixture.v2_validation_not_applicable.inverse_variance"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_random_effects evidence_ledger.random_effects.point.1 cov.random_effects.not_applicable.frequentist.none.l95.known_point_matches_the_fixture.v2_validation_not_applicable.dersimonian_laird"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_linear_moments joint_law.linear_moment_propagation.values.1 cov.linear_contrast.not_applicable.frequentist.none.l95.known_point_matches_the_fixture.v2_validation_not_applicable.linear_contrast"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_mixture joint_law.known_weight_mixture.values.1 cov.mixture.not_applicable.frequentist.none.l95.known_point_matches_the_fixture.v2_validation_not_applicable.known_weight_mixture"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_aligned_functional joint_law.aligned_nonlinear_functional.values.1 cov.aligned_functional.not_applicable.frequentist.none.l95.known_point_matches_the_fixture.v2_validation_not_applicable.aligned_product"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn known_point_matches_the_fixture() {
    score_known_point(
        "equal_study_gaussian",
        "propagation_chain.evidence_ledger_equal_study_gaussian",
        "evidence_ledger.equal_study_gaussian.product.1",
        "studies_1_4_7_unweighted_mean",
        "StudyMean",
        || pooled_estimate(&[1.0, 4.0, 7.0], &[1.0, 1.0, 1.0], PoolKind::EqualStudy),
        4.0,
        3,
    );
    score_known_point(
        "inverse_variance",
        "propagation_chain.evidence_ledger_statistical_pooling",
        "evidence_ledger.statistical_pooling.point.1",
        "two_study_inverse_variance",
        "FixedEffect",
        || pooled_estimate(&[1.0, 3.0], &[1.0, 4.0], PoolKind::InverseVariance),
        1.4,
        2,
    );
    score_known_point(
        "dersimonian_laird",
        "propagation_chain.evidence_ledger_random_effects",
        "evidence_ledger.random_effects.point.1",
        "two_study_equal_variance",
        "RandomEffects",
        || pooled_estimate(&[0.0, 3.0], &[1.0, 1.0], PoolKind::DerSimonianLaird),
        1.5,
        2,
    );
    score_known_point(
        "linear_contrast",
        "propagation_chain.joint_law_linear_moments",
        "joint_law.linear_moment_propagation.values.1",
        "contrast_mean_sx2_4_sy2_9_cov_3",
        "LinearContrast",
        || {
            use antecedent::analysis::joint_law_propagation::{
                LinearDependence, MomentInput, propagate_linear_moments,
            };
            use antecedent_contract::{InputRole, PropagationOperation};
            let inputs = [
                MomentInput {
                    id: "x".into(),
                    evidence_id: "sx".into(),
                    role: InputRole::Estimate,
                    mean: 5.0,
                },
                MomentInput {
                    id: "y".into(),
                    evidence_id: "sy".into(),
                    role: InputRole::Estimate,
                    mean: 2.0,
                },
            ];
            propagate_linear_moments(
                PropagationOperation::Contrast,
                &inputs,
                &[1.0, -1.0],
                &[4.0, 3.0, 3.0, 9.0],
                &LinearDependence::Covariance { id: "joint".into() },
                &ExecutionContext::for_tests(1),
            )
            .unwrap()
            .value("mean")
            .unwrap()
        },
        3.0,
        2,
    );
    score_known_point(
        "known_weight_mixture",
        "propagation_chain.joint_law_mixture",
        "joint_law.known_weight_mixture.values.1",
        "weights_0.25_0.75_components_0_and_4",
        "Mixture",
        || {
            use antecedent::analysis::joint_law_propagation::{
                MixtureComponent, propagate_mixture,
            };
            propagate_mixture(
                &[
                    MixtureComponent {
                        id: "a".into(),
                        evidence_id: "ea".into(),
                        weight: 0.25,
                        mean: 0.0,
                        variance: 1.0,
                    },
                    MixtureComponent {
                        id: "b".into(),
                        evidence_id: "eb".into(),
                        weight: 0.75,
                        mean: 4.0,
                        variance: 4.0,
                    },
                ],
                &ExecutionContext::for_tests(1),
            )
            .unwrap()
            .value("mean")
            .unwrap()
        },
        3.0,
        2,
    );
    score_known_point(
        "aligned_product",
        "propagation_chain.joint_law_aligned_functional",
        "joint_law.aligned_nonlinear_functional.values.1",
        "ten_row_joint_law_product",
        "AlignedFunctional",
        aligned_product,
        0.4,
        10,
    );
}

enum PoolKind {
    EqualStudy,
    InverseVariance,
    DerSimonianLaird,
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn pooled_estimate(estimates: &[f64], variances: &[f64], kind: PoolKind) -> f64 {
    use antecedent::analysis::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};
    use antecedent::{
        BetweenStudy, PoolingDeclaration, PoolingRequest, StudyBuilder, StudySummary,
        SynthesisValue,
    };

    let mut session = StudyBuilder::evidence_ledger();
    let summaries = estimates
        .iter()
        .zip(variances)
        .enumerate()
        .map(|(i, (&estimate, &variance))| {
            let start = u32::try_from(i * 20).unwrap();
            let rows: Vec<_> = (start..start + 20)
                .map(|k| ObservationId::from_key("cohort", &k.to_le_bytes()))
                .collect();
            let source = session
                .add_source(
                    SourceDeclaration::new(format!("study_{i}"), SourceKind::ObservationSet)
                        .with_observations(rows),
                )
                .unwrap();
            StudySummary { source, estimate, variance }
        })
        .collect();
    let request = PoolingRequest { label: "fixture".into(), summaries, replaces: None };
    let ctx = ExecutionContext::for_tests(1);
    let outcome = match kind {
        PoolKind::EqualStudy => session.pool_gaussian_studies(request, &ctx).unwrap(),
        PoolKind::InverseVariance => {
            session.pool_summaries(request, PoolingDeclaration::Independent, &ctx).unwrap()
        }
        PoolKind::DerSimonianLaird => {
            session.random_effects(request, BetweenStudy::DerSimonianLaird, &ctx).unwrap()
        }
    };
    match outcome.value {
        SynthesisValue::EqualStudyGaussian(fit) => fit.estimate,
        SynthesisValue::FixedEffect(fit) => fit.estimate,
        SynthesisValue::RandomEffects(fit) => fit.estimate,
        other => panic!("unexpected synthesis {other:?}"),
    }
}

fn aligned_product() -> f64 {
    use antecedent::analysis::joint_law_propagation::{
        PropagationDraws, ValueFunctional, propagate_aligned_functional,
    };
    use antecedent_contract::{PropagationOperation, QuantityRole, ScientificQuantity};
    use antecedent_io::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io::quantity_wire::DistributionMeaningWire;

    let xs = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let ys = [0.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0];
    let quantity = |name: &str| ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "1".into(),
        population_id: "cohort".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &[quantity("x"), quantity("y")],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-product".into(),
            provider_id: "engine".into(),
            rng_id: "splitmix-product".into(),
            snapshot_id: "product".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    let mut draws = Vec::new();
    for (x, y) in xs.iter().zip(ys) {
        draws.extend([*x, y]);
    }
    let artifact = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [xs.len(), 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::NativeSupported,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap();
    let x = PropagationDraws::from_artifact_column("x", &artifact, 0).unwrap();
    let y = PropagationDraws::from_artifact_column("y", &artifact, 1).unwrap();
    propagate_aligned_functional(
        PropagationOperation::Product,
        &x,
        &y,
        ValueFunctional::Product,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
    .value("mean")
    .unwrap()
}

fn ledger_source(label: &str, start: u32, end: u32) -> SourceDeclaration {
    let rows: Vec<_> =
        (start..end).map(|index| ObservationId::from_key("cohort", &index.to_le_bytes())).collect();
    SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(rows)
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score_published(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| compute()) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

#[doc = "antecedent-measurement-group 2011 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_hierarchical_borrowing evidence_ledger.hierarchical_borrowing.point.1 cov.hierarchical_borrowing.not_applicable.frequentist.none.l95.hierarchical_borrowing_matches_the_fixture.v2_validation_not_applicable.single_tau"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn hierarchical_borrowing_matches_the_fixture() {
    let truth = [
        (56.0 / 31.0, 1e-12),
        (30.0 / 31.0, 1e-12),
        (0.903_225_806_451_612_9, 1e-12),
        (1.870_967_741_935_483_8, 1e-12),
        (2.645_161_290_322_580_6, 1e-12),
        (0.741_935_483_870_967_7, 1e-12),
        (1.096_774_193_548_387, 1e-12),
        (1.419_354_838_709_677_5, 1e-12),
        (1.0, 0.0),
        (56.0 / 61.0, 1e-12),
        (30.0 / 61.0, 1e-12),
    ];
    score_published(
        "hierarchical_borrowing_matches_the_fixture",
        "single_tau",
        "propagation_chain.evidence_ledger_hierarchical_borrowing",
        "evidence_ledger.hierarchical_borrowing.point.1",
        "three_study_tau_one",
        "HierarchicalBorrowing",
        3,
        || {
            let mut session = StudyBuilder::evidence_ledger();
            let ids: Vec<_> = (0..3)
                .map(|index| {
                    session
                        .add_source(ledger_source(
                            &format!("study_{index}"),
                            index * 10,
                            (index + 1) * 10,
                        ))
                        .unwrap()
                })
                .collect();
            let studies: Vec<StudySummary> = [0.0, 2.0, 6.0]
                .into_iter()
                .zip([1.0, 2.0, 4.0])
                .zip(&ids)
                .map(|((estimate, variance), &source)| StudySummary { source, estimate, variance })
                .collect();
            let ctx = ExecutionContext::for_tests(1);
            let flat = session
                .hierarchical_borrowing(
                    BorrowingRequest {
                        label: "flat".into(),
                        priors: vec![],
                        likelihood: studies.clone(),
                        mean_prior: MeanPrior::Flat,
                        tau_prior: TauPrior { support: vec![1.0], probabilities: vec![1.0] },
                        replaces: None,
                    },
                    &ctx,
                )
                .unwrap();
            let SynthesisValue::Hierarchical(flat_fit) = &flat.value else {
                panic!("hierarchical")
            };
            let normal = session
                .hierarchical_borrowing(
                    BorrowingRequest {
                        label: "normal".into(),
                        priors: vec![],
                        likelihood: studies,
                        mean_prior: MeanPrior::Normal { mean: 0.0, variance: 1.0 },
                        tau_prior: TauPrior { support: vec![1.0], probabilities: vec![1.0] },
                        replaces: None,
                    },
                    &ctx,
                )
                .unwrap();
            let SynthesisValue::Hierarchical(normal_fit) = &normal.value else {
                panic!("hierarchical")
            };
            let mut returned = vec![flat_fit.mean, flat_fit.variance];
            returned.extend(flat_fit.study_means.iter().copied());
            returned.extend(flat_fit.study_variances.iter().copied());
            returned.push(flat_fit.tau_posterior[0]);
            returned.extend([normal_fit.mean, normal_fit.variance]);
            returned
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2012 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evidence_ledger_dependence_range evidence_ledger.dependence_range.point.1 cov.dependence_range.not_applicable.frequentist.none.l95.dependence_range_matches_the_fixture.v2_validation_not_applicable.interior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dependence_range_matches_the_fixture() {
    let truth = [
        (-1.0 / 7.0, 1e-12),
        (0.9, 0.0),
        (1.4, 1e-12),
        (0.0, 0.0),
        (1.0, 1e-12),
        (0.5, 1e-12),
        (19.0 / 35.0, 1e-12),
        (0.9, 0.0),
    ];
    score_published(
        "dependence_range_matches_the_fixture",
        "interior",
        "propagation_chain.evidence_ledger_dependence_range",
        "evidence_ledger.dependence_range.point.1",
        "two_study_correlation_range",
        "DependenceRange",
        2,
        || {
            let mut session = StudyBuilder::evidence_ledger();
            let first = session.add_source(ledger_source("s1", 0, 10)).unwrap();
            let second = session.add_source(ledger_source("s2", 10, 20)).unwrap();
            let outcome = session
                .dependence_range(
                    DependenceRangeRequest {
                        label: "range".into(),
                        studies: vec![
                            StudyEstimate { source: first, estimate: 1.0, standard_error: 1.0 },
                            StudyEstimate { source: second, estimate: 3.0, standard_error: 2.0 },
                        ],
                        rho_lo: 0.0,
                        rho_hi: 0.9,
                        replaces: None,
                    },
                    &ExecutionContext::for_tests(1),
                )
                .unwrap();
            let SynthesisValue::DependenceEnvelope(envelope) = &outcome.value else {
                panic!("envelope")
            };
            vec![
                envelope.estimate_min,
                envelope.rho_at_estimate_min,
                envelope.estimate_max,
                envelope.rho_at_estimate_max,
                envelope.variance_max,
                envelope.rho_at_variance_max,
                envelope.variance_min,
                envelope.rho_at_variance_min,
            ]
        },
        &truth,
    );
}
