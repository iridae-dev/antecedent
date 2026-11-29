//! Repeated-sampling coverage of Frequentist `TemporalMediationEffect` on
//! a `TemporalCpdag` (explicit and accepted, validation none / cheap / full).
//!
//! The class of `common::fixtures::mediation_cpdag_two` has two completions
//! (`z@1 -> w@1`, `w@1 -> z@1`) that necessarily fit the same mediation design:
//! the same mediator and outcome parents and the same `S(h)`. When every
//! completion is identified and fits one design, the completion identified
//! set is a single contrast; at one horizon that contrast is the result's own
//! estimate under the design's circular-block SE (the `TemporalDag` route's
//! construction on the same stream), published beside the identified set. The
//! reported interval is `effect ± z·se_bootstrap` at
//! the Study's default 199 replicates; it is scored against the path-product
//! truth `fixtures::mediation_truth()` at 0.95 and at 0.90 from the same
//! replicates. Every tally is keyed through [`keyed`], this file's one
//! emission point; the construction each record describes is read from the
//! execution's own contract rather than declared there.
//!
//! The file also measures the interval an ordinary default Bayesian
//! `PulseEffect` on a `TemporalDag` reports: the facade's default Bayesian
//! configuration (Laplace backend, 1000 draws, prior scale 10 — Python
//! `Bayesian()`), whose posterior-quantile interval is scored at 0.95 and 0.90
//! on the driven-treatment Pulse law `common::driven_dgp::pulse_series` (iid
//! residuals, truth `BETA`), and the Frequentist `PulseEffect` on a `TemporalDag`
//! whose autoregressive treatment is identified by parent adjustment.
//!
//! Ignored tests run via `scripts/measure_calibration.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, MediationContrast, MediationQuery, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_estimate::{CircularBlockFamily, TemporalMediationUncertainty};
use common::calibration::{CoverageTally, RecordKey, grid_n, map_replicates, n_sim};
use common::calibration_bind::{bind_all, constructions};
use common::driven_dgp::{BETA, Scenario, pulse, pulse_dag, pulse_series};
use common::fixtures::{self, mediation_cpdag_two, mediation_series};
use common::persistent_dgp;
use common::reported::{
    GATE_LEVEL, REPORTED_LEVEL, gate, gate_at, normal_at, posterior_pair, record_pair, skip_pair,
};

const N: usize = 160;

/// This file's single coverage-record emission point. The construction a
/// record describes is read from the execution the tally scores (`bind`), not
/// declared here; `label` separates the two mediator-confounding designs the
/// same test name would otherwise collide on.
fn keyed(test: &'static str, label: &str, level: f64) -> CoverageTally {
    keyed_record(RecordKey { test, dgp: "mediation_series", interval: "circular_block_se" }, level)
        .labelled(label.to_owned())
}

fn keyed_record(key: RecordKey, level: f64) -> CoverageTally {
    CoverageTally::for_record(key, level)
}

fn mediation_query(contrast: MediationContrast) -> CausalQuery {
    CausalQuery::Mediation(
        MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            contrast,
        )
        .with_horizons(vec![1])
        .unwrap(),
    )
}

fn mediated_query() -> CausalQuery {
    mediation_query(MediationContrast::Mediated)
}

/// The mediation contrasts, each executed as its own query with its own record,
/// and the path-product truth each interval is scored against.
fn contrasts() -> [(&'static str, MediationContrast, f64); 3] {
    [
        ("total", MediationContrast::Total, fixtures::mediation_total_truth()),
        ("direct", MediationContrast::Direct, fixtures::mediation_direct_truth()),
        ("mediated", MediationContrast::Mediated, fixtures::mediation_truth()),
    ]
}

/// The executed study beside its result: [`bind_all`] reads the construction
/// from the study's own contract, so a record cannot describe another one.
fn run(
    data: TimeSeriesData,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    run_contrast(data, MediationContrast::Mediated, accepted, suite, seed)
}

fn run_contrast(
    data: TimeSeriesData,
    contrast: MediationContrast,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let builder = Study::series(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::temporal_cpdag(mediation_cpdag_two()).ok()?)
    } else {
        builder.graph(mediation_cpdag_two())
    };
    let study = builder.query(mediation_query(contrast)).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// `(effect, block SE)` of the single class slice.
fn slice_effect(result: &StudyResult) -> Option<(f64, f64)> {
    let slice = result.mediation_grid()?.slices.first()?;
    match slice.uncertainty {
        TemporalMediationUncertainty::FrequentistBlockBootstrap { requested: Some(se), .. } => {
            Some((slice.estimate.effect.ate, se))
        }
        _ => None,
    }
}

fn pair(result: &StudyResult) -> [Option<(f64, f64)>; 2] {
    slice_effect(result).map_or([None, None], |(effect, se)| {
        [normal_at(effect, se, REPORTED_LEVEL), normal_at(effect, se, GATE_LEVEL)]
    })
}

/// Total, Direct and Mediated coverage of the agreeing-completion class
/// interval, each contrast executed as its own query on the replicate's series
/// and bound to its own record (the Mediated record keeps `label`; the others
/// append their contrast). Sharing the series is valid because each tally scores
/// one functional of that draw against its own truth and is judged on its own
/// marginal coverage; the tallies are never combined into a joint claim.
fn mediation_coverage(test: &'static str, label: &str, kappa: f64, seed_base: u64) {
    let contrasts = contrasts();
    let mut tallies: Vec<[CoverageTally; 2]> = contrasts
        .iter()
        .map(|(name, _, _)| {
            let label =
                if *name == "mediated" { label.to_owned() } else { format!("{label} {name}") };
            [keyed(test, &label, REPORTED_LEVEL), keyed(test, &label, GATE_LEVEL)]
        })
        .collect();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = seed_base + rep;
        let data = mediation_series(grid_n(N), kappa, seed);
        let scored: Option<Vec<_>> = contrasts
            .iter()
            .map(|(_, contrast, _)| {
                let (study, result) =
                    run_contrast(data.clone(), *contrast, false, RefuteSuite::None, rep)?;
                let intervals = pair(&result);
                Some((study, result, intervals))
            })
            .collect();
        let scored = scored?;
        if rep == 0 {
            let intervals = scored[2].2;
            assert!(intervals[0].is_some(), "agreeing completions must publish the block interval");
            for (accepted, suite) in
                [(true, RefuteSuite::None), (false, RefuteSuite::Cheap), (false, RefuteSuite::Full)]
            {
                let (_, other) =
                    run(data.clone(), accepted, suite, rep).expect("supported coordinate");
                assert_eq!(pair(&other), intervals, "accepted={accepted} {suite:?}");
            }
        }
        Some(scored)
    });
    for replicate in &runs {
        for (i, (_, _, truth)) in contrasts.iter().enumerate() {
            let Some(scored) = replicate else {
                skip_pair(&mut tallies[i]);
                continue;
            };
            let (study, result, intervals) = &scored[i];
            let [first, second] = &mut tallies[i];
            bind_all(&mut [first, second], study, result);
            record_pair(&mut tallies[i], *intervals, *truth);
        }
    }
    let failures: Vec<String> = tallies
        .iter()
        .filter_map(|pair| {
            std::panic::catch_unwind(|| gate(pair, &[None, None])).err().map(|e| {
                e.downcast_ref::<String>().cloned().unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// Mediator–outcome confounding through `z[t-1] -> w[t-1] -> y`
/// (`kappa = MED_KAPPA`) that does not confound `t -> y`.
#[doc = "antecedent-calibration-group 569 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l90.temporal_cpdag_mediation_frequentist_confounded_nominal_coverage.v2_validation_none.kappa_med_kappa_direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_mediation_frequentist_confounded_nominal_coverage.v2_validation_none.kappa_med_kappa_direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l90.temporal_cpdag_mediation_frequentist_confounded_nominal_coverage.v2_validation_none.kappa_med_kappa"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_mediation_frequentist_confounded_nominal_coverage.v2_validation_none.kappa_med_kappa"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l90.temporal_cpdag_mediation_frequentist_confounded_nominal_coverage.v2_validation_none.kappa_med_kappa_total"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_mediation_frequentist_confounded_nominal_coverage.v2_validation_none.kappa_med_kappa_total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_mediation_frequentist_confounded_nominal_coverage() {
    mediation_coverage(
        "temporal_cpdag_mediation_frequentist_confounded_nominal_coverage",
        "kappa=MED_KAPPA",
        fixtures::MED_KAPPA,
        0x110_0401,
    );
}

/// The same class without mediator–outcome confounding (`kappa = 0`).
#[doc = "antecedent-calibration-group 570 grid"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l90.temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage.v2_validation_none.kappa_0_direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none direct.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage.v2_validation_none.kappa_0_direct"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l90.temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage.v2_validation_none.kappa_0"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none mediated.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage.v2_validation_none.kappa_0"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l90.temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage.v2_validation_none.kappa_0_total"]
#[doc = "antecedent-calibration-assay matrix:TemporalMediationEffect/TemporalCpdag/explicit/Frequentist/none total.all_observed cov.temporal_mediation_effect.temporal_cpdag.frequentist.circular_block_se.l95.temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage.v2_validation_none.kappa_0_total"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage() {
    mediation_coverage(
        "temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage",
        "kappa=0",
        0.0,
        0x110_0402 << 20,
    );
}

/// Driven-treatment Pulse law, iid residuals, base length 160 (grid 80, 160, 320).
const DEFAULT_PULSE: Scenario = Scenario { label: "iid n=160", rho: 0.0, n: N, seed: 0x110_0450 };

/// The facade's default Bayesian `PulseEffect` on a `TemporalDag`.
#[doc = "antecedent-calibration-group 571 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/explicit/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l90.pulse_effect_temporal_dag_bayesian_default_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/explicit/Bayesian/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.bayesian.posterior_quantile.l95.pulse_effect_temporal_dag_bayesian_default_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn pulse_effect_temporal_dag_bayesian_default_nominal_coverage() {
    let key = RecordKey {
        test: "pulse_effect_temporal_dag_bayesian_default_nominal_coverage",
        dgp: "crates/antecedent/tests/common/driven_dgp.rs::pulse_series",
        interval: "posterior_quantile",
    };
    let mut tallies = [keyed_record(key, REPORTED_LEVEL), keyed_record(key, GATE_LEVEL)];
    let scenario = Scenario { n: grid_n(DEFAULT_PULSE.n), ..DEFAULT_PULSE };
    let runs = map_replicates(n_sim(), |rep| {
        let seed = scenario.seed + rep;
        let study = Study::series(pulse_series(scenario, u32::try_from(rep).unwrap(), false))
            .graph(pulse_dag(false))
            .query(pulse(1))
            .inference(InferenceMode::Bayesian(BayesianConfig::laplace()))
            .refute(RefuteSuite::None)
            .build()
            .expect("the default Bayesian study builds");
        let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
        let column =
            result.posterior.as_ref().and_then(antecedent::CausalPosterior::effect_column)?;
        let intervals = posterior_pair(&result, column);
        Some((study, result, intervals))
    });
    for scored in &runs {
        let Some((study, result, intervals)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        let [first, second] = &mut tallies;
        bind_all(&mut [first, second], study, result);
        record_pair(&mut tallies, *intervals, BETA);
    }
    gate(&tallies, &[None, None]);
}

/// Base series length of the autoregressive-treatment Pulse (grid 120, 240, 480).
const AR_PULSE_N: usize = 240;

/// Frequentist `PulseEffect` on an explicit `TemporalDag` whose treatment is
/// autoregressive (`t[t-1] -> t[t]`) and confounded by `z[t-2]`
/// (`common::persistent_dgp::autoregressive_pulse_series`, truth `AR_BETA`).
/// Unfolding cannot certify the treatment's unbounded ancestry, so the pulse is
/// identified by adjusting for the treatment's parents `{t[t-2], z[t-2]}`
/// (`temporal.parent_adjustment`) and fitted by the temporal linear adjustment
/// under its circular-block SE at the Study's default replicates. The accepted
/// structure is checked to report the same interval on the first replicate.
#[doc = "antecedent-calibration-group 572 grid"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/explicit/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l90.pulse_effect_temporal_dag_autoregressive_parent_adjustment_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:PulseEffect/TemporalDag/explicit/Frequentist/none pulse.h1.all_observed cov.pulse_effect.temporal_dag.frequentist.circular_block_se.l95.pulse_effect_temporal_dag_autoregressive_parent_adjustment_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn pulse_effect_temporal_dag_autoregressive_parent_adjustment_nominal_coverage() {
    let key = RecordKey {
        test: "pulse_effect_temporal_dag_autoregressive_parent_adjustment_nominal_coverage",
        dgp: "crates/antecedent/tests/common/persistent_dgp.rs::autoregressive_pulse_series",
        interval: "circular_block_se",
    };
    let mut tallies = [keyed_record(key, REPORTED_LEVEL), keyed_record(key, GATE_LEVEL)];
    let n = grid_n(AR_PULSE_N);
    let graph = || persistent_dgp::autoregressive_pulse_dag(true, false);
    let run_pulse = |data: TimeSeriesData, accepted: bool, seed: u64| {
        let builder = Study::series(data);
        let builder = if accepted {
            builder.graph(AcceptedGraph::temporal_dag(graph()))
        } else {
            builder.graph(graph())
        };
        let study = builder
            .query(CausalQuery::TemporalEffect(persistent_dgp::pulse()))
            .refute(RefuteSuite::None)
            .build()
            .ok()?;
        let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
        Some((study, result))
    };
    let interval_pair = |result: &StudyResult| {
        result.estimate().as_effect().unwrap().se_bootstrap().map_or([None, None], |se| {
            [
                normal_at(result.estimate().as_effect().unwrap().ate, se, REPORTED_LEVEL),
                normal_at(result.estimate().as_effect().unwrap().ate, se, GATE_LEVEL),
            ]
        })
    };
    let runs = map_replicates(n_sim(), |rep| {
        let data = persistent_dgp::autoregressive_pulse_series(
            n,
            persistent_dgp::AR_PHI,
            false,
            0x110_0501 + rep,
        );
        let (study, result) = run_pulse(data.clone(), false, rep)?;
        let intervals = interval_pair(&result);
        if rep == 0 {
            assert!(
                result
                    .identification
                    .derivation
                    .steps
                    .iter()
                    .any(|step| step.rule.as_ref() == antecedent_identify::PARENT_ADJUSTMENT_RULE),
                "the construction under test is parent adjustment"
            );
            assert!(intervals[0].is_some(), "the circular-block interval must be published");
            let (_, accepted) = run_pulse(data, true, rep).expect("supported coordinate");
            assert_eq!(interval_pair(&accepted), intervals, "accepted structure");
        }
        Some((study, result, intervals))
    });
    for scored in &runs {
        let Some((study, result, intervals)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        let [first, second] = &mut tallies;
        bind_all(&mut [first, second], study, result);
        record_pair(&mut tallies, *intervals, persistent_dgp::AR_BETA);
    }
    gate_at(&tallies, &[[None, Some(0.935), None], [None, None, None]]);
}

/// The class slice's interval is the `TemporalDag` route's interval on the
/// completions' shared design: same point, same circular-block SE.
#[test]
fn temporal_cpdag_mediation_slice_interval_is_the_shared_design_interval() {
    let data = mediation_series(N, fixtures::MED_KAPPA, 11);
    let (_, class) = run(data.clone(), false, RefuteSuite::None, 3).unwrap();
    let (effect, se) = slice_effect(&class).expect("block interval on the class slice");
    let dag = Study::series(data)
        .graph(fixtures::mediation_dag())
        .query(mediated_query())
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(3))
        .unwrap();
    // The shared contrast is also near the path-product truth: 1.0 block SEs away here, so 2.5 SEs
    // admits the seeded draw and refuses a null (0.3 / 0.07 = 4.3 SEs) or doubled effect.
    assert!(
        se > 0.0 && (effect - fixtures::mediation_truth()).abs() < 2.5 * se,
        "{effect} +- {se}"
    );
    assert_eq!(effect, dag.estimate().as_effect().unwrap().ate, "same contrast");
    assert_eq!(
        Some(se),
        dag.estimate().as_effect().unwrap().se_bootstrap(),
        "same circular-block SE"
    );
}

/// The shared contrast is the class result's **own** estimate, so the reported
/// interval is the mediation circular-block SE a consumer can read, and the
/// identified set stays beside it. A class whose completion enumeration was
/// capped is not one contrast and keeps the unbanded set.
#[test]
fn temporal_cpdag_mediation_class_reports_the_circular_block_interval() {
    let data = mediation_series(N, fixtures::MED_KAPPA, 11);
    let (study, result) = run(data.clone(), false, RefuteSuite::None, 3).unwrap();
    let (effect, se) = slice_effect(&result).expect("block interval on the class slice");
    assert_eq!(
        result.estimate().as_effect().unwrap().ate,
        effect,
        "the shared contrast is the result's estimate"
    );
    assert_eq!(
        result.estimate().as_effect().unwrap().se_bootstrap(),
        Some(se),
        "under the shared circular-block SE"
    );
    assert_eq!(
        result.estimate().as_effect().unwrap().uncertainty.block.family,
        Some(CircularBlockFamily::Mediation),
        "keyed to the mediation block family"
    );
    assert!(result.mediation().is_some(), "the mediation record travels with the scalar");
    let contract = study.inspect().expect("inspect");
    let methods: Vec<String> = constructions(&contract, &result)
        .into_iter()
        .map(|(construction, _, _)| construction.interval_method)
        .collect();
    assert_eq!(methods, ["circular_block_se"], "the class publishes a readable interval");
    let set =
        result.mediation_grid().expect("grid").slices[0].identified_set.expect("identified set");
    assert_eq!((set.lower, set.upper), (effect, effect), "the set is that one contrast");

    // Capped enumeration: the examined completions are not the whole class, so
    // no single contrast is published and the set stays unbanded.
    let capped_study = Study::series(data)
        .graph(mediation_cpdag_two())
        .query(mediated_query())
        .refute(RefuteSuite::None)
        .max_completions(1)
        .build()
        .unwrap();
    let capped = capped_study.run(&ExecutionContext::for_tests(3)).unwrap();
    assert!(
        capped.estimate().as_effect().unwrap().ate.is_nan(),
        "a capped class publishes no scalar"
    );
    assert!(capped.mediation().is_none());
    let capped_contract = capped_study.inspect().expect("inspect");
    let capped_methods: Vec<String> = constructions(&capped_contract, &capped)
        .into_iter()
        .map(|(construction, _, _)| construction.interval_method)
        .collect();
    assert_eq!(capped_methods, ["none"], "a capped class reports no interval");
    assert!(
        capped
            .structural_response
            .as_ref()
            .is_some_and(|structural| structural.identified_set.is_some()),
        "the unbanded identified set is still reported"
    );
}
