//! Engineering tests of the surface `evidence_synthesis_measurement.rs` covers. `evidence_synthesis_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};
use antecedent::{BetweenStudy, PoolingDeclaration, PoolingRequest, StudyBuilder, StudySummary};
use antecedent_core::ExecutionContext;
use common::measurement::grid_seed;

const LEVEL: f64 = 0.95;
const MEAN: f64 = 0.5;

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

#[test]
fn legacy_synthesis_first_counter_roundtrips_the_real_artifact_without_changing_intervals() {
    for design in [Design::FIXED_EFFECT, Design::MODERATE, Design::STRONG] {
        for studies in [5, 15, 30] {
            let (candidate, _) = replicate_with_protocol(design, studies, 75, 91_100, 0, 1)
                .expect("legacy producer and artifact consumer");
            assert_eq!(candidate.method, if design.fixed_effect { "wald_z" } else { "hksj_t" });
        }
    }
}
