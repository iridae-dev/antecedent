//! Engineering tests of the surface `longitudinal_joint_sensitivity.rs` covers. `longitudinal_joint_sensitivity.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::float_cmp, reason = "fixtures intentionally pin exact replay and declared values")]

use antecedent::analysis::longitudinal_joint_sensitivity::{
    JointSensitivityError, LongitudinalSensitivityPoint,
    LongitudinalSensitivitySpec, LongitudinalSubject, compile_longitudinal_joint_sensitivity,
    consume_longitudinal_joint_sensitivity,
};
use antecedent_core::{CausalRng, ExecutionContext};

fn declaration() -> LongitudinalSensitivitySpec {
    LongitudinalSensitivitySpec {
        population: "independent_baseline_population".into(),
        outcome: "reaction".into(),
        unit: "proportion".into(),
        assignment_limits: [[0.0, 0.055], [0.0, 0.055]],
        mnar_limits: [0.0, 0.10],
        outcome_support: Some([0.0, 1.0]),
        replicates: 199,
        level: 0.90,
        decision_threshold: Some(0.075),
        coverage_design: None,
    }
}

fn recorded_mean(w: u8, a0: u8, l1: u8) -> f64 {
    0.30 + 0.20 * f64::from(a0) + 0.04 * f64::from(l1) + 0.02 * f64::from(w)
}

fn observed_data() -> Vec<LongitudinalSubject> {
    let mut rows = Vec::new();
    for w in 0..2 {
        for a0 in 0..2 {
            for l1 in 0..2 {
                for a1 in 0..2 {
                    for copy in 0..40 {
                        rows.push(LongitudinalSubject {
                            subject: rows.len() as u64,
                            baseline: w,
                            treatment: [a0, a1],
                            intermediate: l1,
                            outcome: (copy % 4 != 0).then(|| recorded_mean(w, a0, l1)),
                        });
                    }
                }
            }
        }
    }
    rows
}

#[test]
fn shared_subject_bootstrap_matches_the_joint_supremum_order_statistic() {
    use antecedent_core::execution::StreamDomain;

    let ctx = ExecutionContext::for_tests(17);
    let spec = LongitudinalSensitivitySpec {
        level: 0.9025,
        assignment_limits: [[-0.02, 0.055], [-0.03, 0.04]],
        mnar_limits: [-0.04, 0.10],
        ..declaration()
    };
    let rows = observed_data();
    let plan = compile_longitudinal_joint_sensitivity(spec.clone(), rows.clone(), &ctx).unwrap();
    let fit = plan.execute(&ctx).unwrap();

    // Standardize each intervention mean directly from the sampled trajectories.
    // The observed means are constant within histories in this fixture. Refitting
    // still changes the baseline, assignment, history and recording frequencies.
    let means = |sample: &[&LongitudinalSubject], point: LongitudinalSensitivityPoint| {
        let mut contrast = 0.0;
        for a in 0..=1 {
            let sign = if a == 0 { -1.0 } else { 1.0 };
            for w in 0..=1 {
                let base: Vec<_> = sample.iter().filter(|r| r.baseline == w).collect();
                let first: Vec<_> = base.iter().filter(|r| r.treatment[0] == a).collect();
                let mut mean = 0.0;
                for l in 0..=1 {
                    let history: Vec<_> = first.iter().filter(|r| r.intermediate == l).collect();
                    let follows: Vec<_> = history.iter().filter(|r| r.treatment[1] == a).collect();
                    let missing = follows.iter().filter(|r| r.outcome.is_none()).count();
                    let history_mean = recorded_mean(w, a, l)
                        - sign
                            * (point.missingness * missing as f64 / follows.len() as f64
                                + point.assignment[1]
                                    * (1.0 - follows.len() as f64 / history.len() as f64));
                    mean += history_mean * history.len() as f64 / first.len() as f64;
                }
                mean -= sign * point.assignment[0] * (1.0 - first.len() as f64 / base.len() as f64);
                contrast += sign * mean * base.len() as f64 / sample.len() as f64;
            }
        }
        contrast
    };
    let original: Vec<_> = rows.iter().collect();
    let mut corners = Vec::new();
    for a0 in spec.assignment_limits[0] {
        for a1 in spec.assignment_limits[1] {
            for missingness in spec.mnar_limits {
                let point = LongitudinalSensitivityPoint { assignment: [a0, a1], missingness };
                corners.push((point, means(&original, point)));
            }
        }
    }
    let mut suprema = Vec::new();
    let n = rows.len() as u64;
    for draw in 0..199 {
        let mut rng = ctx.rng.stream_for(StreamDomain::external(0x4C4A_5345_4E53), draw);
        let sample: Vec<_> = (0..n)
            .map(|_| {
                let choice = rng.next_u64();
                // This fixed stream never hits the rejection tail of uniform sampling.
                assert!(choice < u64::MAX - u64::MAX % n);
                &rows[usize::try_from(choice % n).expect("the remainder is below the row count")]
            })
            .collect();
        let deviation = corners.iter().map(|&(p, center)| (means(&sample, p) - center).abs());
        suprema.push(deviation.fold(0.0, f64::max));
    }
    suprema.sort_by(f64::total_cmp);
    // 0.9025 * (199 + 1) is halfway between order statistics 180 and 181.
    let radius = f64::midpoint(suprema[179], suprema[180]);
    let report = fit.report();
    assert!((report.sampling_radius - radius).abs() < 1e-12);
    assert_eq!(report.corners.len(), corners.len());
    for (point, center) in &corners {
        let fitted = report.corners.iter().find(|c| c.departures == *point).unwrap();
        assert!((fitted.sampling_interval[0] - (center - radius)).abs() < 1e-12);
        assert!((fitted.sampling_interval[1] - (center + radius)).abs() < 1e-12);
    }
    let lo = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let hi = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
    for (interval, center) in report.extrema_intervals.into_iter().zip([lo, hi]) {
        assert!((interval[0] - (center - radius)).abs() < 1e-12);
        assert!((interval[1] - (center + radius)).abs() < 1e-12);
    }
}

#[test]
fn repeated_studies_cover_the_entire_surface_and_both_decision_extrema_jointly() {
    const STUDIES: u64 = 64;
    const N: u64 = 1024;
    let truth = |point: LongitudinalSensitivityPoint| {
        0.2 - point.assignment[0] - point.assignment[1] - 0.5 * point.missingness
    };
    let mut full_surface = 0;
    let mut joint_extrema = 0;
    let spec = declaration();
    for replicate in 0..STUDIES {
        let mut rng = CausalRng::from_seed(2_000 + replicate);
        let rows = (0..N)
            .map(|subject| {
                let mut bit = || u8::from(rng.next_f64() < 0.5);
                let (w, a0, l1, a1) = (bit(), bit(), bit(), bit());
                let outcome = (rng.next_f64() < 0.75)
                    .then(|| f64::from(rng.next_f64() < recorded_mean(w, a0, l1)));
                LongitudinalSubject {
                    subject,
                    baseline: w,
                    treatment: [a0, a1],
                    intermediate: l1,
                    outcome,
                }
            })
            .collect::<Vec<_>>();
        let ctx = ExecutionContext::for_tests(90_001 + replicate);
        let fit = compile_longitudinal_joint_sensitivity(spec.clone(), rows, &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap();
        let report = fit.report();
        let contains = |[lo, hi]: [f64; 2], value| lo <= value && value <= hi;
        full_surface += usize::from(
            report.corners.iter().all(|c| contains(c.sampling_interval, truth(c.departures))),
        );
        joint_extrema += usize::from(
            contains(report.extrema_intervals[0], 0.04)
                && contains(report.extrema_intervals[1], 0.20),
        );
    }
    eprintln!(
        "nominal 0.90, simult. surface {full_surface}/{STUDIES}, joint decision extrema {joint_extrema}/{STUDIES}"
    );
    // A broad Monte Carlo guard for this finite simulation, not a uniform guarantee.
    assert!(full_surface >= 50 && joint_extrema >= 50);
}

#[test]
fn public_compiler_checks_longitudinal_subject_and_refit_limits() {
    use antecedent_core::execution::AdmissionPool;

    let ctx = ExecutionContext::for_tests(41);
    let template = observed_data();
    let short = template[..15].to_vec();
    assert!(matches!(
        compile_longitudinal_joint_sensitivity(declaration(), short, &ctx),
        Err(JointSensitivityError::Invalid("target names, sampling design, or cohort size"))
    ));
    let few_refits = LongitudinalSensitivitySpec { replicates: 198, ..declaration() };
    assert!(matches!(
        compile_longitudinal_joint_sensitivity(few_refits, template.clone(), &ctx),
        Err(JointSensitivityError::Invalid("target names, sampling design, or cohort size"))
    ));

    let former_ceiling = LongitudinalSensitivitySpec { replicates: 2_001, ..declaration() };
    compile_longitudinal_joint_sensitivity(former_ceiling, template.clone(), &ctx).unwrap();
    let rows: Vec<_> = (0..100_001)
        .map(|i| LongitudinalSubject { subject: i as u64, ..template[i % template.len()] })
        .collect();
    compile_longitudinal_joint_sensitivity(declaration(), rows.clone(), &ctx).unwrap();
    let limited = ctx.with_admission(AdmissionPool::fixed(1, 1024));
    assert!(matches!(
        compile_longitudinal_joint_sensitivity(declaration(), rows, &limited),
        Err(JointSensitivityError::Resource(_))
    ));
}

#[test]
fn longitudinal_reader_checks_artifact_size_before_decoding() {
    let ctx = ExecutionContext::for_tests(1);
    let expected = antecedent_core::SemanticDigest::from_bytes([0; 32]);
    let bytes = vec![0; (16 << 20) + 1];
    let read = |body: &[u8]| consume_longitudinal_joint_sensitivity(body, expected, expected, &ctx);
    // A malformed body at the limit reaches the codec. One more byte stops before decode.
    assert!(matches!(read(&bytes[..bytes.len() - 1]), Err(JointSensitivityError::Wire(_))));
    assert!(matches!(
        read(&bytes), Err(JointSensitivityError::Resource(reason))
            if reason == "portable artifact exceeds byte bound"
    ));
}
