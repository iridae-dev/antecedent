//! Exact complementary MZ transport checked against a closed-form target SCM.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(deprecated, reason = "exercises the direct prepared MZ Rust publisher")]

mod common;
#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod transport_fixture;

use antecedent::{StudyBuilder, consume_mz_transport_artifact};
use antecedent_core::{ExecutionContext, RegimeKind, Value};
use antecedent_expr::{Assignment, ExactEvaluationLimits};
use antecedent_identify::{
    MZ_TRANSPORT_DEFAULT_LIMITS, MzTransportDecision, bind_mz_transport_catalog,
    decide_mz_transport,
};
use antecedent_io::mz_transport_artifact::{
    MZ_NOMINAL_INTERVAL, MzTransportConsumeLimits, MzUncertaintyWire,
};
use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim, stream_seed,
};
use transport_fixture::mz_fixture::{
    X, Y, Z1, Z2, empirical, graph, query, source_a_scm, source_b_scm, sources, target_scm,
    with_studies,
};
use transport_fixture::z_scm::{Scm, Spec, bit, build, vid};

const UNIT: &str = "design_based.mz_transport_point";
const EMPIRICAL_UNIT: &str = "design_based.mz_transport_empirical";
const PRODUCT: &str = "mz_exact_target_distribution_and_contrast";
const ASSAY: &str = "complementary_mz_exact_point_accuracy";
const DGP: &str = "complementary_latent_binary_scm";
const LEVEL: f64 = 0.99;

fn target_readouts(probabilities: [f64; 7]) -> [f64; 5] {
    // Intervention on X cuts its equation. Z2 is then E1 for X=0 and E5
    // for X=1. Y equals Z2 if E6=1 and E2 otherwise. The exogenous bits
    // are independent, so marginalizing E6 suffices.
    let [_, p_e1, p_e2, _, _, p_e5, p_e6] = probabilities;
    let baseline = p_e6 * p_e1 + (1.0 - p_e6) * p_e2;
    let active = p_e6 * p_e5 + (1.0 - p_e6) * p_e2;
    [1.0 - baseline, baseline, 1.0 - active, active, p_e6 * (p_e5 - p_e1)]
}

fn target_for(probabilities: [f64; 7]) -> Scm {
    let mut target = target_scm();
    target.exo_p.copy_from_slice(&probabilities);
    target
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn prepare(
    target: Scm,
    count_per_law: Option<f64>,
    ctx: &ExecutionContext,
) -> (antecedent::PreparedMzTransport, u64) {
    // The populations share the exogenous distribution but differ at their
    // declared selection targets. Provide only complementary experiments.
    let [mut a, mut b] = [source_a_scm(), source_b_scm()];
    for source in [&mut a, &mut b] {
        source.exo_p.copy_from_slice(&target.exo_p);
    }
    let specs = [
        Spec { population: "target", kind: RegimeKind::Observational, assignments: vec![] },
        Spec { population: "a", kind: RegimeKind::Experimental, assignments: vec![(Z2, 0)] },
        Spec { population: "a", kind: RegimeKind::Experimental, assignments: vec![(Z2, 1)] },
        Spec { population: "b", kind: RegimeKind::Experimental, assignments: vec![(Z1, 0)] },
    ];
    let graph = graph();
    let (catalog, data) = build(
        &|population| match population {
            "a" => &a,
            "b" => &b,
            "target" => &target,
            _ => unreachable!("only three supplied populations"),
        },
        4,
        &specs,
        &["target", "a", "b"],
    );
    let (catalog, data) = if let Some(n) = count_per_law {
        let counted = empirical(&data, n);
        // These dyadic masses represent exact integer counts on the stated denominator.
        for (clean, counted_law) in data.laws().iter().zip(counted.laws()) {
            assert_eq!(clean.probabilities(), counted_law.probabilities());
        }
        (with_studies(&catalog), counted)
    } else {
        (catalog, data)
    };
    let MzTransportDecision::Identified { derivation, cited } =
        decide_mz_transport(&graph, &query(sources()), &catalog, MZ_TRANSPORT_DEFAULT_LIMITS, ctx)
            .unwrap()
    else {
        panic!("the complementary trial catalog must identify the target law");
    };
    assert_eq!(cited.len(), 3);
    let cited_source = |population: &str| {
        catalog
            .regimes
            .iter()
            .any(|regime| cited.contains(&regime.id) && regime.population.as_ref() == population)
    };
    assert!(cited_source("a") && cited_source("b"));
    let functional = bind_mz_transport_catalog(&graph, &derivation, &catalog).unwrap();
    let rows = data.laws().iter().map(|law| law.probabilities().len() as u64).sum();
    let prepare = if count_per_law.is_some() {
        StudyBuilder::mz_transport_empirical
    } else {
        StudyBuilder::mz_transport
    };
    let prepared = prepare(
        graph,
        functional,
        MZ_TRANSPORT_DEFAULT_LIMITS,
        data,
        [false, true].map(|x| Assignment::from_pairs([(vid(X), Value::Bool(x))])).to_vec(),
        ExactEvaluationLimits::default(),
        ctx,
    )
    .unwrap();
    (prepared, rows)
}

fn published_readouts(result: &antecedent::analysis::MzTransportResult) -> [f64; 5] {
    let distributions = result.distributions();
    assert_eq!(distributions.len(), 2);
    let mut out = [0.0; 5];
    for (arm, distribution) in distributions.iter().enumerate() {
        assert_eq!(distribution.outcomes.as_ref(), &[vid(Y)]);
        assert_eq!(distribution.atoms.len(), 2);
        assert_eq!(distribution.probabilities.len(), 2);
        for (index, (atom, mass)) in
            distribution.atoms.iter().zip(distribution.probabilities.iter()).enumerate()
        {
            assert_eq!(atom.as_ref(), &[Value::Bool(index != 0)]);
            out[2 * arm + index] = *mass;
        }
    }
    let contrasts = result.contrasts();
    assert_eq!(contrasts.len(), 1);
    assert_eq!((contrasts[0].request, contrasts[0].outcome), (1, vid(Y).raw()));
    out[4] = contrasts[0].estimate;
    out
}

fn agrees(actual: [f64; 5], truth: [f64; 5]) -> bool {
    actual.into_iter().zip(truth).all(|(a, b)| (a - b).abs() <= 1e-12)
}

#[test]
fn complementary_mz_point_matches_the_enumerated_target_arms_and_contrast() {
    antecedent::evidence_unit!("capability", "design_based.mz_transport_point");
    let probabilities = [0.28, 0.32, 0.51, 0.38, 0.35, 0.74, 0.48];
    let truth = target_readouts(probabilities);
    let model = target_for(probabilities);
    for x in [0, 1] {
        assert!((truth[2 * usize::from(x) + 1] - model.risk(&[(X, x)], Y)).abs() < 1e-14);
    }
    let joint = model.law(&[], &[X, Y]);
    assert!((joint[3] / (joint[2] + joint[3]) - truth[3]).abs() > 1e-3);

    let ctx = ExecutionContext::for_tests(811);
    let (prepared, rows) = prepare(target_for(probabilities), None, &ctx);
    assert_eq!(rows, 40);
    let result = prepared.estimate(&ctx).unwrap();
    assert_eq!(result.publication_unit(), Some(UNIT));
    let actual = published_readouts(&result);
    assert!(agrees(actual, truth), "{actual:?} vs {truth:?}");

    assert_eq!(result.uncertainty(), &MzUncertaintyWire::point_only());
    // Both sources can differ from the target in the Z1 mechanism. Change
    // only that target mechanism and thus the unused observational law.
    let mut altered = target_for(probabilities);
    altered.f[Z1] = Box::new(|_, e| bit((e[0] == 1 && e[3] == 0) || (e[1] == 1 && e[2] == 1)));
    assert_ne!(altered.law(&[], &[Z1, X, Z2, Y]), model.law(&[], &[Z1, X, Z2, Y]));
    let (other, _) = prepare(altered, None, &ctx);
    let other_result = other.estimate(&ctx).unwrap();
    // Equal points still have distinct retained preparations.
    assert_eq!(published_readouts(&other_result).map(f64::to_bits), actual.map(f64::to_bits));
    assert!(result.export(&other, &ctx).is_err());

    let bytes = result.export(&prepared, &ctx).unwrap();
    let replayed =
        consume_mz_transport_artifact(&bytes, MzTransportConsumeLimits::default(), &ctx).unwrap();
    assert_eq!(replayed.publication_unit(), None);
    assert!(agrees(published_readouts(&replayed), truth));
}

#[test]
fn complementary_counted_mz_point_matches_the_planted_rational_law() {
    antecedent::evidence_unit!("capability", "design_based.mz_transport_empirical");
    let probabilities = [0.5, 0.25, 0.5, 0.5, 0.5, 0.75, 0.5];
    let ctx = ExecutionContext::for_tests(812);
    let (prepared, _) = prepare(target_for(probabilities), Some(512.0), &ctx);
    let result = prepared.estimate(&ctx).unwrap();
    assert_eq!(result.publication_unit(), Some(EMPIRICAL_UNIT));
    assert!(agrees(published_readouts(&result), target_readouts(probabilities)));
    let uncertainty = result.uncertainty();
    assert_eq!(uncertainty.status, MZ_NOMINAL_INTERVAL);
    assert_eq!(uncertainty.coverage_target, Some(0.95));
    assert_eq!(
        uncertainty.replicates_ok + uncertainty.replicates_failed,
        uncertainty.replicates_requested
    );
    assert_eq!(uncertainty.mean_intervals.len(), 2);
    assert_eq!(uncertainty.contrast_intervals.len(), 1);
    let (request, outcome, lower, upper) = uncertainty.contrast_intervals[0];
    assert_eq!((request, outcome), (1, vid(Y).raw()));
    assert!(lower.is_finite() && upper.is_finite() && lower <= upper);
}

#[test]
fn degenerate_counted_mz_outcomes_have_exact_joint_bootstrap_endpoints() {
    antecedent::evidence_unit!("capability", "design_based.mz_transport_empirical");
    let probabilities = [0.5, 0.25, 0.0, 0.5, 0.5, 0.75, 0.0];
    let ctx = ExecutionContext::for_tests(813);
    let (prepared, _) = prepare(target_for(probabilities), Some(512.0), &ctx);
    let result = prepared.estimate(&ctx).unwrap();
    assert_eq!(result.publication_unit(), Some(EMPIRICAL_UNIT));
    assert!(agrees(published_readouts(&result), [1.0, 0.0, 1.0, 0.0, 0.0]));

    // Target Y and source a's experimentally observed Y are always zero.
    // Every successful resample therefore has zero risk in both arms and
    // zero contrast. All quantiles of these statistics are exactly zero.
    let interval = result.uncertainty();
    assert_eq!(interval.status, MZ_NOMINAL_INTERVAL);
    assert!(interval.replicates_ok > 0);
    assert_eq!(interval.mean_intervals, vec![vec![(vid(Y).raw(), 0.0, 0.0)]; 2]);
    assert_eq!(interval.contrast_intervals, vec![(1, vid(Y).raw(), 0.0, 0.0)]);
}

#[doc = "antecedent-measurement-group 1850 once"]
#[doc = "antecedent-measurement-assay capability:design_based.mz_transport_point mz_exact_target_distribution_and_contrast cov.classical_transport.admg.exact.none.l99.complementary_mz_exact_point_accuracy.v2_validation_not_applicable"]
#[test]
#[ignore = "performance: measure with assurance/measurement.sh"]
fn complementary_mz_exact_point_accuracy() {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: ASSAY, dgp: DGP, interval: "none" }, LEVEL);
    for (actual, success, rows, unit) in map_replicates(n_sim(), |replicate| {
        let ctx = ExecutionContext::for_tests(stream_seed(replicate, 0x9a0c_3541));
        let mut rng = ctx.rng.stream(35);
        let mut probabilities = std::array::from_fn(|_| 0.25 + 0.5 * rng.next_f64());
        probabilities[1] = 0.2 + 0.2 * rng.next_f64();
        probabilities[5] = 0.6 + 0.2 * rng.next_f64();
        if replicate % 2 == 0 {
            probabilities.swap(1, 5);
        }
        let (prepared, rows) = prepare(target_for(probabilities), None, &ctx);
        let result = prepared.estimate(&ctx).unwrap();
        assert_eq!(result.uncertainty(), &MzUncertaintyWire::point_only());
        let unit = result.publication_unit().expect("live exact MZ publisher");
        assert_eq!(unit, UNIT);
        let actual = published_readouts(&result);
        (actual, agrees(actual, target_readouts(probabilities)), rows, unit)
    }) {
        tally.bind_validation(
            &Construction {
                query: "ClassicalTransport".into(),
                graph_class: "Admg".into(),
                structure: "fixed".into(),
                modality: "exact_law".into(),
                inference: "Exact".into(),
                estimator: "transport.mz_exact_point".into(),
                interval_method: "none".into(),
                se_kind: String::new(),
                dependence: "complementary_exact_regimes".into(),
                posterior: String::new(),
                functional: PRODUCT.into(),
                identification: "point".into(),
                reported_level: LEVEL,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: rows,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record_performance(&actual[..], success);
    }
    tally.assert_performance("complete_target_laws_and_contrast_absolute_error_at_most_1e-12");
}
