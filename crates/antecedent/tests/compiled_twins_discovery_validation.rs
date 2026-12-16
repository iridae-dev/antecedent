//! Twin equality of the discovery validation checks and their compiled route, and the checks'
//! answers on a series whose lag-one link is known.
//!
//! Each twin runs the `antecedent-validate` check directly, with the engine configured the way
//! the direct Python validators configure it, and the compiled check
//! (`Study::validate_discovery`) on a study whose temporal search carries the same parameters,
//! and asserts that the reports are the same: every frequency, rate and standard error compared
//! by `to_bits()` and the whole report by its exact `Debug` text, which prints every float to
//! its shortest round-trip form. The compiled check runs the same kernel with the same engine
//! configuration, so any difference is a bug.
//!
//! Seeds: the compiled check hands the kernel the context it was run with; the direct call and
//! the check share one context seed, and no child seed is derived.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::too_many_lines, reason = "integration test with deterministic fixtures")]

use std::sync::Arc;

use antecedent::analysis::discovery_validation::{DiscoveryCheck, DiscoveryCheckReport};
use antecedent::discovery::{
    BackgroundKnowledge, DiscoverParams, DiscoveryWorkspace, MultiDatasetConstraints, Pcmci,
};
use antecedent::discovery_defaults::{DEFAULT_MAX_COND_SIZE, pcmci_constraints, resolve_ci};
use antecedent::validate::{
    AlphaThresholdSensitivity, BlockBootstrapStability, CiTestSensitivity, FalsePositiveCheck,
    LagWindowSensitivity, NullTransform, SyntheticNullCalibration,
};
use antecedent::{DiscoverySpec, Study};
use antecedent_core::{CausalRng, ExecutionContext, VariableId};
use antecedent_data::{SamplingRegularity, TabularData, TimeIndex, TimeSeriesData};

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x5EED_0077)
}

fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

/// `x(t-1) -> y(t)` with coefficient 0.8 and noise scale 0.2; `x` is white noise.
fn lag1_series(n: usize, seed: u64) -> TimeSeriesData {
    let mut rng = CausalRng::from_seed(seed);
    let mut normal = || {
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = normal();
        y[t] = 0.8 * x[t - 1] + 0.2 * normal();
    }
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    TimeSeriesData::try_new(
        data.storage().clone(),
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

fn vars() -> Vec<VariableId> {
    vec![v(0), v(1)]
}

/// The parameters the direct Python validators fix: the default conditioning-set bound, no
/// background knowledge and no multi-dataset constraints.
fn params(max_lag: u32, alpha: f64, fdr: bool, ci: &str) -> DiscoverParams {
    DiscoverParams {
        max_lag,
        alpha,
        fdr: fdr.then(antecedent::inference::FdrAdjustment::bh),
        ci: resolve_ci(ci, None).unwrap(),
        multi_dataset: MultiDatasetConstraints::default(),
        max_cond_size: DEFAULT_MAX_COND_SIZE,
        knowledge: BackgroundKnowledge::default(),
    }
}

/// PCMCI as the direct validators build it.
fn direct_pcmci(max_lag: u32, alpha: f64, fdr: bool, ci: &str) -> Pcmci {
    Pcmci::new()
        .with_fdr(fdr)
        .with_constraints(pcmci_constraints(max_lag, alpha, DEFAULT_MAX_COND_SIZE))
        .with_ci(resolve_ci(ci, None).unwrap())
}

fn series_study(series: &TimeSeriesData, spec: DiscoverySpec) -> Study {
    Study::series(series.clone()).discovery(spec, vars()).build().unwrap()
}

fn compiled(study: &Study, check: DiscoveryCheck) -> DiscoveryCheckReport {
    let validation = study.validate_discovery(check, &ctx()).unwrap();
    assert_eq!(validation.lowered().route(), "DiscoveryValidation");
    validation.report().clone()
}

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

fn stability(report: DiscoveryCheckReport) -> antecedent::validate::DiscoveryStabilityReport {
    let DiscoveryCheckReport::Stability(report) = report else {
        panic!("a link-frequency check reports link frequencies");
    };
    report
}

#[test]
fn pcmci_checks_match_their_direct_validators() {
    on_large_stack(|| {
        let series = lag1_series(240, 41);
        let study = series_study(
            &series,
            DiscoverySpec::pcmci(params(1, 0.05, false, "parcorr"), "parcorr"),
        );
        let mut ws = DiscoveryWorkspace::default();

        let direct = BlockBootstrapStability {
            pcmci: direct_pcmci(1, 0.05, false, "parcorr"),
            replicates: 12,
            block_size: 20,
        }
        .run_kernel(&series, &vars(), &mut ws, &ctx())
        .unwrap();
        let twin = stability(compiled(
            &study,
            DiscoveryCheck::BlockBootstrap { replicates: 12, block_size: 20 },
        ));
        assert_eq!(
            bits(twin.frequencies.iter().map(|l| l.frequency)),
            bits(direct.frequencies.iter().map(|l| l.frequency))
        );
        assert_eq!(format!("{twin:?}"), format!("{direct:?}"));

        for transform in [NullTransform::ColumnPermute, NullTransform::PhaseRandomize] {
            let direct =
                FalsePositiveCheck::new(direct_pcmci(1, 0.05, false, "parcorr"), transform, 10)
                    .run_kernel(&series, &vars(), &mut ws, &ctx())
                    .unwrap();
            let DiscoveryCheckReport::FalsePositive(twin) =
                compiled(&study, DiscoveryCheck::FalsePositive { transform, replicates: 10 })
            else {
                panic!("the false-positive check reports a rate");
            };
            assert_eq!(twin.empirical_fpr.to_bits(), direct.empirical_fpr.to_bits());
            assert_eq!(twin.se.to_bits(), direct.se.to_bits());
            assert_eq!(twin.mean_edge_count.to_bits(), direct.mean_edge_count.to_bits());
            assert_eq!(format!("{twin:?}"), format!("{direct:?}"));
        }

        // A grid's study declares the grid's first point, as the direct validators do.
        let alphas: Arc<[f64]> = Arc::from([0.01, 0.05, 0.2]);
        let grid_study = series_study(
            &series,
            DiscoverySpec::pcmci(params(1, 0.01, false, "parcorr"), "parcorr"),
        );
        let direct = AlphaThresholdSensitivity::new(
            direct_pcmci(1, 0.01, false, "parcorr"),
            Arc::clone(&alphas),
        )
        .run_kernel(&series, &vars(), &mut ws, &ctx())
        .unwrap();
        let twin = stability(compiled(&grid_study, DiscoveryCheck::Alpha { alphas }));
        assert_eq!(format!("{twin:?}"), format!("{direct:?}"));

        let max_lags: Arc<[u32]> = Arc::from([1, 2, 3]);
        let direct = LagWindowSensitivity::new(
            direct_pcmci(1, 0.05, false, "parcorr"),
            Arc::clone(&max_lags),
        )
        .run_kernel(&series, &vars(), &mut ws, &ctx())
        .unwrap();
        let twin = stability(compiled(&study, DiscoveryCheck::LagWindow { max_lags }));
        assert_eq!(format!("{twin:?}"), format!("{direct:?}"));

        let ci_names: Arc<[Arc<str>]> =
            Arc::from([Arc::from("parcorr"), Arc::from("robust_parcorr")]);
        let direct =
            CiTestSensitivity::new(direct_pcmci(1, 0.05, false, "parcorr"), Arc::clone(&ci_names))
                .run_kernel(&series, &vars(), &mut ws, &ctx())
                .unwrap();
        let twin = stability(compiled(&study, DiscoveryCheck::CiTest { ci_names }));
        assert_eq!(format!("{twin:?}"), format!("{direct:?}"));

        let direct =
            SyntheticNullCalibration::new(direct_pcmci(1, 0.05, false, "parcorr"), 0.05, 8, 120, 3)
                .run_kernel(&mut ws, &ctx())
                .unwrap();
        let DiscoveryCheckReport::NullCalibration(twin) =
            compiled(&study, DiscoveryCheck::SyntheticNull { n_sim: 8, n_obs: 120, n_vars: 3 })
        else {
            panic!("the synthetic-null check reports a rate");
        };
        assert_eq!(twin.empirical_fpr.to_bits(), direct.empirical_fpr.to_bits());
        assert_eq!(twin.se.to_bits(), direct.se.to_bits());
        assert_eq!(format!("{twin:?}"), format!("{direct:?}"));
    });
}

/// Known truth: the lag-one link `x(t-1) -> y(t)` (coefficient 0.8, noise 0.2, 400 rows) is
/// selected by PCMCI on every block resample and at every level of the grid, and no other link
/// is selected at every level; the synthetic-null check runs at the study's own level.
#[test]
fn the_checks_find_the_known_lag_one_link() {
    antecedent::evidence_unit!("capability", "discovery.discovery_validation");
    on_large_stack(|| {
        let series = lag1_series(400, 59);
        let study = series_study(
            &series,
            DiscoverySpec::pcmci(params(1, 0.01, false, "parcorr"), "parcorr"),
        );
        let is_true_link = |link: &antecedent::discovery::LaggedLink| {
            link.source == v(0) && link.target == v(1) && link.source_lag.raw() == 1
        };

        let boot = stability(compiled(
            &study,
            DiscoveryCheck::BlockBootstrap { replicates: 20, block_size: 40 },
        ));
        let found = boot.frequencies.iter().find(|l| is_true_link(&l.link)).expect("the link");
        assert_eq!(
            found.frequency.to_bits(),
            1.0_f64.to_bits(),
            "the true link is selected on every resample"
        );

        let grid = stability(compiled(
            &study,
            DiscoveryCheck::Alpha { alphas: Arc::from([0.001, 0.01, 0.05]) },
        ));
        let found = grid.frequencies.iter().find(|l| is_true_link(&l.link)).expect("the link");
        assert_eq!(
            found.frequency.to_bits(),
            1.0_f64.to_bits(),
            "the true link is selected at every level"
        );
        assert!(
            grid.frequencies
                .iter()
                .filter(|l| l.frequency.to_bits() == 1.0_f64.to_bits())
                .all(|l| is_true_link(&l.link)),
            "only the true link is selected at every level: {grid:?}"
        );

        let DiscoveryCheckReport::NullCalibration(null) =
            compiled(&study, DiscoveryCheck::SyntheticNull { n_sim: 10, n_obs: 150, n_vars: 3 })
        else {
            panic!("the synthetic-null check reports a rate");
        };
        assert_eq!(null.alpha.to_bits(), 0.01_f64.to_bits(), "the null runs at the study's level");
        assert_eq!(null.n_sim, 10);
    });
}

#[test]
fn retained_validation_replays_the_program_and_checks_cancellation_per_run() {
    on_large_stack(|| {
        let series = lag1_series(240, 41);
        let study = series_study(
            &series,
            DiscoverySpec::pcmci(params(1, 0.05, false, "parcorr"), "parcorr"),
        );
        let check = DiscoveryCheck::BlockBootstrap { replicates: 12, block_size: 20 };
        let expected = study.validate_discovery(check.clone(), &ctx()).unwrap();
        let plan = study.prepare_discovery_validation(check, &ctx()).unwrap();
        assert_eq!(plan.lowered_identity(), expected.lowered_identity());
        drop(study);
        let cancelled = ctx();
        cancelled.cancellation.cancel();
        assert!(matches!(plan.run(&cancelled), Err(antecedent::CausalError::Cancelled { .. })));
        for _ in 0..2 {
            let actual = plan.run(&ctx()).unwrap();
            assert_eq!(actual.lowered_identity(), expected.lowered_identity());
            assert_eq!(actual.check(), expected.check());
            let actual = stability(actual.report().clone());
            let reference = stability(expected.report().clone());
            assert_eq!(
                bits(actual.frequencies.iter().map(|link| link.frequency)),
                bits(reference.frequencies.iter().map(|link| link.frequency))
            );
            assert_eq!(format!("{actual:?}"), format!("{reference:?}"));
        }
    });
}
