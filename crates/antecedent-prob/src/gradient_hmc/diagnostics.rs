//! Bounded summaries of plain No-U-Turn transitions.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

/// One phase of a No-U-Turn chain. Warmup and sampling are reported separately.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NutsPhaseDiagnostics {
    /// Number of completed transitions.
    pub transitions: usize,
    /// Transitions ending after an invalid leapfrog state or excess energy error.
    pub divergences: usize,
    /// Transitions stopping on a no-U-turn criterion.
    pub u_turns: usize,
    /// Transitions that completed the maximum allowed doublings. A U-turn can also occur then.
    pub max_depth_hits: usize,
    /// Transitions ending because the depth limit was exhausted before a U-turn or divergence.
    pub depth_limit_stops: usize,
    /// Number of attempted leapfrog steps, including steps that diverged.
    pub leapfrog_steps: u128,
    /// Step size used by the final transition in this phase, including jitter.
    pub last_step_size: Option<f64>,
    /// Mean acceptance statistic of trajectories in this phase.
    pub mean_acceptance: Option<f64>,
}

/// Diagnostics for an independent, zero-indexed No-U-Turn chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NutsChainDiagnostics {
    /// Chain index in the retained draws.
    pub chain: usize,
    /// Measures while adaptation was active.
    pub warmup: NutsPhaseDiagnostics,
    /// Measures after adaptation ended.
    pub sampling: NutsPhaseDiagnostics,
    /// Estimated energy Bayesian fraction of missing information, using only sampling energies.
    /// Missing for a non-finite, constant, or insufficient energy sequence. Values below 0.3
    /// can signal difficulty exploring the target's energy distribution.
    pub energy_bfmi: Option<f64>,
}

/// One plain No-U-Turn run's per-chain diagnostics, in chain order.
#[derive(Clone, Debug, PartialEq)]
pub struct NutsDiagnostics {
    /// Maximum allowed tree depth.
    pub max_depth: u32,
    /// One record for each chain.
    pub chains: Vec<NutsChainDiagnostics>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StopReason {
    Divergence,
    UTurn,
    DepthLimit,
}

#[derive(Clone, Copy)]
pub(super) struct TrajectoryDiagnostics {
    pub(super) reason: StopReason,
    pub(super) depth: u32,
    pub(super) steps: usize,
    pub(super) step_size: f64,
    pub(super) energy: f64,
}

#[derive(Default)]
struct EnergySeries {
    count: usize,
    mean: f64,
    centered_sum: f64,
    last: f64,
    difference_sum: f64,
}

impl EnergySeries {
    fn push(&mut self, energy: f64) {
        if self.count > 0 {
            self.difference_sum += (energy - self.last).powi(2);
        }
        self.count += 1;
        let delta = energy - self.mean;
        self.mean += delta / self.count as f64;
        self.centered_sum += delta * (energy - self.mean);
        self.last = energy;
    }

    fn bfmi(&self) -> Option<f64> {
        // Both sample moments use n − 1, so that factor cancels in their ratio.
        let estimate = self.difference_sum / self.centered_sum;
        (self.count >= 2 && self.centered_sum > 0.0 && estimate.is_finite()).then_some(estimate)
    }
}

#[derive(Default)]
struct PhaseAccumulator {
    summary: NutsPhaseDiagnostics,
    acceptance_sum: f64,
}

impl PhaseAccumulator {
    fn finish(mut self) -> NutsPhaseDiagnostics {
        if self.summary.transitions > 0 {
            self.summary.mean_acceptance =
                Some(self.acceptance_sum / self.summary.transitions as f64);
        }
        self.summary
    }
}

#[derive(Default)]
pub(super) struct ChainAccumulator {
    warmup: PhaseAccumulator,
    sampling: PhaseAccumulator,
    energy: EnergySeries,
}

impl ChainAccumulator {
    #[allow(clippy::too_many_arguments, reason = "carries the chain and phase of one transition")]
    pub(super) fn record(
        &mut self,
        chain: usize,
        warmup: bool,
        max_depth: u32,
        phase_transitions: usize,
        accept_prob: f64,
        trajectory: TrajectoryDiagnostics,
        ctx: &ExecutionContext,
    ) {
        let phase = if warmup {
            &mut self.warmup
        } else {
            self.energy.push(trajectory.energy);
            &mut self.sampling
        };
        let summary = &mut phase.summary;
        summary.transitions += 1;
        summary.leapfrog_steps += trajectory.steps as u128;
        summary.last_step_size = Some(trajectory.step_size);
        phase.acceptance_sum += accept_prob;
        summary.u_turns += usize::from(trajectory.reason == StopReason::UTurn);
        summary.depth_limit_stops += usize::from(trajectory.reason == StopReason::DepthLimit);
        let divergent = trajectory.reason == StopReason::Divergence;
        let hit_depth = trajectory.depth == max_depth;
        summary.divergences += usize::from(divergent);
        summary.max_depth_hits += usize::from(hit_depth);
        if let Some(progress) = &ctx.progress {
            let phase = if warmup { "warmup" } else { "sampling" };
            let fraction = summary.transitions as f64 / phase_transitions as f64;
            for (first, warning) in [
                (divergent && summary.divergences == 1, "divergence"),
                (hit_depth && summary.max_depth_hits == 1, "maximum tree depth"),
            ] {
                if first {
                    progress.report(fraction, &format!("NUTS chain {chain} {phase}: {warning}"));
                }
            }
        }
    }

    pub(super) fn finish(self, chain: usize) -> NutsChainDiagnostics {
        NutsChainDiagnostics {
            chain,
            warmup: self.warmup.finish(),
            sampling: self.sampling.finish(),
            energy_bfmi: self.energy.bfmi(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use antecedent_core::execution::{AdmissionPool, ProgressSink};
    use antecedent_core::{NonZeroThreadCount, Parallelism};

    use super::*;
    use crate::gradient_hmc::{
        NutsOptions, sample_nuts_dispersed_parallel, sample_nuts_with_diagnostics,
    };

    fn context(threads: u32) -> ExecutionContext {
        let mut ctx =
            ExecutionContext::for_tests(23).with_admission(AdmissionPool::fixed(threads, u64::MAX));
        ctx.parallelism = Parallelism::bounded(NonZeroThreadCount::new(threads).unwrap());
        ctx
    }

    fn options() -> NutsOptions {
        NutsOptions {
            chains: 4,
            warmup: 100,
            draws: 256,
            max_depth: 8,
            initial_step: 0.3,
            target_accept: 0.8,
        }
    }

    #[allow(clippy::unnecessary_wraps, reason = "matches the gradient target signature")]
    fn gaussian(x: &[f64]) -> Option<(f64, Vec<f64>)> {
        Some((-0.5 * x.iter().map(|x| x * x).sum::<f64>(), x.iter().map(|x| -x).collect()))
    }

    #[test]
    fn healthy_nuts_draws_and_reports_are_bit_identical_with_and_without_observation() {
        let options = options();
        let plain =
            sample_nuts_dispersed_parallel(&[0.0], 1.0, options, &context(1), &gaussian).unwrap();
        let (serial, serial_report) =
            sample_nuts_with_diagnostics(&[0.0], 1.0, options, &context(1), &gaussian).unwrap();
        let (parallel, parallel_report) =
            sample_nuts_with_diagnostics(&[0.0], 1.0, options, &context(4), &gaussian).unwrap();
        assert_eq!(plain.accepted, serial.accepted);
        assert_eq!(plain.accepted, parallel.accepted);
        for (expected, observed) in plain.samples.iter().zip(serial.samples).zip(parallel.samples) {
            assert_eq!(expected.0.to_bits(), expected.1.to_bits());
            assert_eq!(expected.0.to_bits(), observed.to_bits());
        }
        assert_eq!(serial_report, parallel_report);
        for (index, chain) in serial_report.chains.iter().enumerate() {
            assert_eq!(chain.chain, index);
            assert_eq!(chain.warmup.transitions, options.warmup);
            assert_eq!(chain.sampling.transitions, options.draws);
            assert_eq!(chain.sampling.divergences, 0);
            assert_eq!(chain.sampling.max_depth_hits, 0);
            assert_eq!(chain.sampling.u_turns, options.draws);
            assert!(chain.sampling.mean_acceptance.unwrap() > 0.5);
            assert!(chain.sampling.last_step_size.unwrap() > 0.0);
            assert!(chain.energy_bfmi.unwrap() > 0.3);
        }
    }

    #[derive(Default)]
    struct Progress {
        target_calls: AtomicUsize,
        alerts: Mutex<Vec<(usize, f64, String)>>,
    }

    impl ProgressSink for Progress {
        fn report(&self, fraction: f64, stage: &str) {
            self.alerts.lock().unwrap().push((
                self.target_calls.load(Ordering::Relaxed),
                fraction,
                stage.to_owned(),
            ));
        }
    }

    #[test]
    #[ignore = "timing harness: sampler timing and replay benchmark"]
    fn nuts_tree_benchmark() {
        use crate::gradient_hmc::sample_tempered_nuts_dispersed_parallel;
        use antecedent_core::{CanonicalWriter, SemanticDigest};
        use std::time::Instant;

        let center = [0.0; 8];
        let ordinary = NutsOptions { warmup: 1024, draws: 20_000, ..options() };
        for round in 0..8 {
            let start = Instant::now();
            let (draws, report) =
                sample_nuts_with_diagnostics(&center, 1.0, ordinary, &context(1), &gaussian)
                    .unwrap();
            let elapsed = start.elapsed().as_nanos();
            let mut record = CanonicalWriter::new("antecedent.bench.nuts_tree");
            record.reals(&draws.samples).text(&format!("{:?} {report:?}", draws.accepted));
            let digest = SemanticDigest::from_bytes(record.finish());
            println!("NUTS_TREE plain {round} {elapsed} {digest}");

            let tempered = NutsOptions { draws: 4000, ..ordinary };
            let start = Instant::now();
            let draws = sample_tempered_nuts_dispersed_parallel(
                &center,
                1.0,
                tempered,
                &[1.0, 0.5, 0.25],
                &context(1),
                &gaussian,
            )
            .unwrap();
            let elapsed = start.elapsed().as_nanos();
            let mut record = CanonicalWriter::new("antecedent.bench.nuts_tree.tempered");
            record.reals(&draws.samples).text(&format!("{:?}", draws.accepted));
            let digest = SemanticDigest::from_bytes(record.finish());
            println!("NUTS_TREE tempered {round} {elapsed} {digest}");
        }

        let progress = Arc::new(Progress::default());
        let mut ctx = context(1);
        ctx.progress = Some(progress.clone());
        let target = |x: &[f64]| {
            progress.target_calls.fetch_add(1, Ordering::Relaxed);
            gaussian(x)
        };
        let pathological =
            NutsOptions { chains: 2, initial_step: 1e5, warmup: 1, draws: 16, ..options() };
        let (draws, report) =
            sample_nuts_with_diagnostics(&[0.0], 0.01, pathological, &ctx, &target).unwrap();
        let alerts = progress.alerts.lock().unwrap();
        assert_eq!(alerts.len(), 4);
        let mut record = CanonicalWriter::new("antecedent.bench.nuts_tree.pathological");
        record.reals(&draws.samples).text(&format!("{:?} {report:?} {alerts:?}", draws.accepted));
        let digest = SemanticDigest::from_bytes(record.finish());
        println!("NUTS_TREE pathological {digest}");
    }

    #[test]
    fn pathology_reports_the_first_divergence_in_each_phase_while_the_chain_is_running() {
        let progress = Arc::new(Progress::default());
        let mut ctx = context(1);
        ctx.progress = Some(progress.clone());
        let target = |x: &[f64]| {
            progress.target_calls.fetch_add(1, Ordering::Relaxed);
            gaussian(x)
        };
        let options =
            NutsOptions { chains: 2, initial_step: 1e5, warmup: 1, draws: 16, ..options() };
        sample_nuts_dispersed_parallel(&[0.0], 0.01, options, &ctx, &target).unwrap();
        let (_, report) =
            sample_nuts_with_diagnostics(&[0.0], 0.01, options, &context(1), &gaussian).unwrap();
        let alerts = progress.alerts.lock().unwrap();
        assert_eq!(alerts.len(), 4, "bounded to one divergence alert per chain and phase");
        assert_eq!(alerts[0].0, 2, "first alert follows the first pathological leapfrog step");
        assert!(alerts[3].0 < progress.target_calls.load(Ordering::Relaxed));
        assert_eq!(alerts[0].2, "NUTS chain 0 warmup: divergence");
        assert_eq!(alerts[1].2, "NUTS chain 0 sampling: divergence");
        assert!((alerts[1].1 - 1.0 / options.draws as f64).abs() < f64::EPSILON);
        for chain in report.chains {
            assert_eq!(chain.warmup.divergences, 1);
            assert!(chain.sampling.divergences > 1);
            assert_eq!(chain.warmup.u_turns, 0);
            assert_eq!(chain.warmup.max_depth_hits, 0);
            assert_eq!(chain.warmup.leapfrog_steps, 1);
        }
    }

    #[test]
    fn a_completed_tree_at_the_depth_limit_is_distinct_from_a_divergence() {
        let options = NutsOptions { max_depth: 1, warmup: 0, initial_step: 1e-5, ..options() };
        let (_, report) =
            sample_nuts_with_diagnostics(&[0.0], 0.1, options, &context(1), &gaussian).unwrap();
        for chain in report.chains {
            assert_eq!(chain.sampling.divergences, 0);
            assert_eq!(chain.sampling.u_turns, 0);
            assert_eq!(chain.sampling.max_depth_hits, options.draws);
            assert_eq!(chain.sampling.depth_limit_stops, options.draws);
            assert_eq!(chain.sampling.leapfrog_steps, options.draws as u128);
            assert_eq!(chain.warmup, NutsPhaseDiagnostics::default());
        }
    }

    #[test]
    fn turning_on_the_last_allowed_doubling_also_counts_as_reaching_maximum_depth() {
        let options = NutsOptions { max_depth: 1, warmup: 0, initial_step: 1.0, ..options() };
        let (_, report) =
            sample_nuts_with_diagnostics(&[0.0], 1.0, options, &context(1), &gaussian).unwrap();
        for chain in report.chains {
            assert_eq!(chain.sampling.divergences, 0);
            assert!(chain.sampling.u_turns > 0);
            assert_eq!(chain.sampling.max_depth_hits, options.draws);
            assert_eq!(chain.sampling.u_turns + chain.sampling.depth_limit_stops, options.draws);
        }
    }

    #[test]
    fn streaming_energy_bfmi_matches_sample_moments() {
        let mut energy = EnergySeries::default();
        assert_eq!(energy.bfmi(), None);
        energy.push(1.0);
        energy.push(1.0);
        assert_eq!(energy.bfmi(), None);
        energy.push(2.0);
        energy.push(4.0);
        // Sum of successive squared differences = 5, sum about the mean = 6.
        assert!((energy.bfmi().unwrap() - 5.0 / 6.0).abs() < 1e-14);
        energy.push(f64::INFINITY);
        assert_eq!(energy.bfmi(), None);
    }

    #[test]
    #[ignore = "timing harness for manual release measurement of the NUTS diagnostic observer"]
    fn measure_nuts_telemetry() {
        use std::hint::black_box;
        use std::time::Instant;

        let options = NutsOptions { chains: 4, warmup: 400, draws: 12_000, ..options() };
        let center = [0.0; 8];
        let run = |observe| {
            let ctx = context(1);
            let start = Instant::now();
            if observe {
                black_box(sample_nuts_with_diagnostics(&center, 1.0, options, &ctx, &gaussian))
                    .unwrap();
            } else {
                black_box(sample_nuts_dispersed_parallel(&center, 1.0, options, &ctx, &gaussian))
                    .unwrap();
            }
            start.elapsed().as_secs_f64()
        };
        black_box(run(false));
        black_box(run(true));
        let mut plain = Vec::new();
        let mut with_diagnostics = Vec::new();
        for _ in 0..7 {
            plain.push(run(false));
            with_diagnostics.push(run(true));
            with_diagnostics.push(run(true));
            plain.push(run(false));
        }
        plain.sort_by(f64::total_cmp);
        with_diagnostics.sort_by(f64::total_cmp);
        let median = |times: &[f64]| (times[6] + times[7]) * 0.5;
        eprintln!(
            "released NUTS sampling, 4 x 12,000 draws: plain {:.3}s, telemetry {:.3}s ({:+.1}%)",
            median(&plain),
            median(&with_diagnostics),
            (median(&with_diagnostics) / median(&plain) - 1.0) * 100.0
        );
    }
}
