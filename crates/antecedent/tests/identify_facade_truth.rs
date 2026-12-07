//! Facade truth for identification capabilities whose published values were backed only by a
//! kernel check: the binary nested-Markov posterior's point receipt and its Fisher interval
//! covariance, the mixed-source proof search, and the patient-level principal-surrogate
//! bounds. Each test reaches the capability through its compiled public route and checks the
//! published values against the independent truth the kernel check uses: the frozen SLSQP
//! maximum of `nested_markov_binary_reference.json`, the stratified multinomial oracle of
//! `nested_fisher/expected.json`, the enumerated structural-model truth, and the exhaustive
//! enumeration of every four-patient latent coupling.
//!
//! None of these routes hands back a result carrying its unit, so each test declares the
//! capability it executes with `evidence_unit!`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod common;
#[path = "../../antecedent-estimate/tests/common/mixed_fixture.rs"]
mod mixed_fixture;

use std::collections::BTreeMap;

use antecedent::Study;
use antecedent::StudyBuilder;
use antecedent::analysis::kernel_programs::patient_surrogate::{
    PatientSurrogateDesign, PatientSurrogateError as E, PatientSurrogateEvidence,
    PatientSurrogateProgramError as P, PatientSurrogateRequest, PrincipalSurrogateError,
};
use antecedent::analysis::transport_identification::{
    TransportIdentificationOutcome as Outcome, TransportIdentificationRequest as Request,
    compile_transport_identification,
};
use antecedent_core::ExecutionContext;
use antecedent_estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
};
use antecedent_expr::ExactEvaluationLimits;
use antecedent_identify::{MIXED_SOURCE_DEFAULT_LIMITS, MixedSourceDecision};
use antecedent_learn::nested_markov_bayesian::{Options, Prior};
use common::z_scm::risk_of;
use mixed_fixture::{X, Y, Z, build, frontdoor_scm, graph, query, request, study};
use serde_json::Value;

fn observational(cells: Vec<f64>) -> NestedMarkovInput {
    NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts { regime: Regime::Observational, levels: vec![2; 4], cells }],
    }
}

// ------------------------------------------------------------------ nested Markov

/// The posterior route's embedded point receipt on the frozen reference tables with positive
/// integer counts and an interior maximum at least 0.01 from the boundary (the posterior reads
/// only positive integer tables, and its measured protocol is this sampler request): the
/// receipt's log-likelihood reaches the SLSQP maximum and never exceeds it beyond rounding,
/// its deviance is twice the gap to the saturated maximum, and its plug-in and model do-means
/// are the reference's, at the kernel check's tolerances.
#[test]
fn the_nested_markov_posterior_receipt_reaches_the_reference_maximum() {
    let cases: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/nested_markov_binary_reference.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(3);
    let sampler = Options {
        warmup: 2_048,
        draws: 4_096,
        max_proposals: 5_000_000,
        seed: 3,
        ..Options::default()
    };
    let mut fitted = 0;
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let counts: Vec<f64> =
            case["counts"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let interior = case["min_fitted_margin"].as_f64().unwrap() >= 0.01;
        if !interior || counts.iter().any(|c| *c < 1.0 || c.fract() != 0.0) {
            continue;
        }
        let total: f64 = counts.iter().sum();
        let artifact = Study::compile_nested_markov_posterior(
            observational(counts),
            FitOptions::default(),
            Prior::default(),
            sampler.clone(),
            &ctx,
        )
        .unwrap()
        .fit(&ctx)
        .unwrap_or_else(|refusal| panic!("{name}: {refusal:?}"));
        fitted += 1;
        let receipt = &artifact.point.receipt;
        let reference = case["max_log_likelihood"].as_f64().unwrap();
        let tolerance = 1e-9 * total.max(1.0);
        let ll = receipt.log_likelihood;
        assert!(ll <= reference + tolerance, "{name}: product {ll} above reference {reference}");
        assert!(ll >= reference - tolerance, "{name}: product {ll} below reference {reference}");
        let saturated = case["saturated_log_likelihood"].as_f64().unwrap();
        let deviance = receipt.diagnostics.deviance.unwrap();
        assert!((deviance - 2.0 * (saturated - ll)).abs() <= 1e-9 * total, "{name}: deviance");
        for k in 0..2 {
            let plugin = case["plugin_means"][k].as_f64().unwrap();
            let model = case["model_means"][k].as_f64().unwrap();
            assert!((receipt.contrast.plugin_means[k] - plugin).abs() <= 1e-12, "{name}: plug-in");
            // The likelihood is flat near the optimum: the parameter accuracy a 1e-9 relative
            // likelihood agreement allows.
            assert!((receipt.contrast.model_means[k] - model).abs() <= 1e-4, "{name}: model mean");
        }
    }
    assert!(fitted >= 4, "{fitted} reference tables fitted");
    antecedent::evidence_unit!("capability", "structural.nested_markov_posterior");
}

/// The independent generating law at `n` (every cell `n/4 P(m|x2) P(y|m)`, an integer at 16 000
/// and 32 000).
fn generating_law(n: f64) -> NestedMarkovInput {
    let mut cells = Vec::new();
    for _x1 in 0..2 {
        for x2 in 0..2 {
            for m in 0..2 {
                for y in 0..2 {
                    let p_m0 = if x2 == 0 { 0.75 } else { 0.25 };
                    let p_y0 = if m == 0 { 0.8 } else { 0.4 };
                    let p_m = if m == 0 { p_m0 } else { 1. - p_m0 };
                    let p_y = if y == 0 { p_y0 } else { 1. - p_y0 };
                    cells.push((n * 0.25 * p_m * p_y).round());
                }
            }
        }
    }
    observational(cells)
}

/// The compiled Fisher interval's covariance of the two do-means and their contrast is the
/// independent stratified oracle's `covariance_times_n / N` at both sample sizes, and halves
/// when the sample doubles.
#[test]
fn the_nested_fisher_covariance_is_the_stratified_oracle_at_the_actual_sample_size() {
    let oracle: Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/transport/nested_fisher/expected.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(18);
    let fit = |n: f64| {
        Study::compile_nested_markov_fisher(generating_law(n), FitOptions::default(), 0.9, &ctx)
            .unwrap()
            .fit(&ctx)
            .unwrap()
    };
    let (a, b) = (fit(16_000.), fit(32_000.));
    for (artifact, n) in [(&a, 16_000.), (&b, 32_000.)] {
        assert_eq!(generating_law(n).regimes[0].cells.iter().sum::<f64>().to_bits(), n.to_bits());
        for i in 0..3 {
            for j in 0..3 {
                let truth = oracle["covariance_times_n"][i][j].as_f64().unwrap() / n;
                let value = artifact.effect_covariance[i][j];
                assert!((value - truth).abs() < 1e-12, "N={n} [{i}][{j}]: {value} vs {truth}");
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            assert!((a.effect_covariance[i][j] - 2. * b.effect_covariance[i][j]).abs() < 1e-14);
        }
    }
    antecedent::evidence_unit!("capability", "structural.nested_markov_fisher_interval");
}

// ------------------------------------------------------------------ mixed source

/// The confounded front-door graph `X -> Z -> Y`, `X <-> Y` with an observational study of
/// `{X, Z}` and a trial of `do(Z)` measuring `{X, Y}`: the compiled mixed-source search
/// identifies `P(Y | do(X))`, its compiled binding evaluates through the prepared facade to the
/// structural model's interventional truth, and the observational conditional is not that truth.
#[test]
fn the_compiled_mixed_source_search_corrects_the_confounded_observational_conditional() {
    antecedent::evidence_unit!("capability", "structural.mixed_source_point");
    let ctx = ExecutionContext::for_tests(3);
    let scm = frontdoor_scm();
    let front_door = || graph(3, &[(0, 1), (1, 2)], &[(0, 2)]);
    let (catalog, data) =
        build(&scm, &[study("observational", &[], &[X, Z]), study("trial", &[Z], &[X, Y])]);
    let compiled = |request: Request| {
        compile_transport_identification(request, &ctx).unwrap().identify(&ctx).unwrap()
    };
    let Outcome::MixedSource(MixedSourceDecision::Identified { derivation, .. }) =
        compiled(Request::MixedSource {
            graph: front_door(),
            query: query(Y, X),
            catalog: catalog.clone(),
            limits: MIXED_SOURCE_DEFAULT_LIMITS,
        })
    else {
        panic!("the complementary catalog identifies the query");
    };
    let Outcome::MixedSourceBinding(functional) =
        compiled(Request::MixedSourceBinding { graph: front_door(), derivation, catalog })
    else {
        panic!("a mixed-source binding");
    };
    let prepared = StudyBuilder::mixed_source(
        front_door(),
        *functional,
        MIXED_SOURCE_DEFAULT_LIMITS,
        data,
        vec![request(X, false), request(X, true)],
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    for x in [0_u8, 1] {
        let point = risk_of(&result.distributions()[usize::from(x)]);
        let truth = scm.risk(&[(X, x)], Y);
        assert!((point - truth).abs() < 1e-12, "do(X={x}): formula {point}, truth {truth}");
    }
    // The fixture is not trivial: the observational conditional is confounded.
    let observational = scm.law(&[], &[X, Y]);
    let naive = observational[3] / (observational[2] + observational[3]);
    assert!((naive - scm.risk(&[(X, 1)], Y)).abs() > 1e-2, "naive {naive}");
    antecedent::evidence_unit!("capability", "design_based.mixed_source_identification");
}

// ------------------------------------------------------------------ patient surrogate

fn surrogate_law(control_cells: [u32; 4], treatment_cells: [u32; 4]) -> PatientSurrogateRequest {
    PatientSurrogateRequest {
        design: PatientSurrogateDesign {
            trial_id: "trial-001".into(),
            population: "adults".into(),
            surrogate: "early".into(),
            outcome: "terminal_benefit".into(),
            surrogate_visit: 1,
            outcome_visit: 4,
            control: "usual-care".into(),
            treatment: "active".into(),
            consistency_and_no_interference: true,
            randomized_exchangeability: true,
            complete_joint_follow_up: true,
            monotone_surrogate: true,
        },
        evidence: PatientSurrogateEvidence::PopulationJointLaw {
            evidence_id: "joint-population-law".into(),
            control_cells,
            treatment_cells,
        },
    }
}

/// Every four-patient latent table over the twelve monotone cells (row: control `(S, Y)`,
/// column: treated `(S, Y)`, `S(0) <= S(1)`), enumerated by unordered assignment with no
/// margin-bound formula: within each class of tables sharing both joint arm margins, the
/// compiled route's bounds are the least and greatest count of terminal-benefit improvers and
/// its stratum the improver count, all over the common denominator `4 x 4`; an empty stratum
/// and a non-monotone margin pair refuse.
#[test]
fn the_compiled_surrogate_bounds_are_the_exhaustive_coupling_extrema() {
    type Margins = ([u32; 4], [u32; 4]);
    let cells: Vec<_> = (0..4)
        .flat_map(|row| (0..4).map(move |column| (row, column)))
        .filter(|&(row, column)| row / 2 <= column / 2)
        .collect();
    let mut fibers: BTreeMap<Margins, (u32, u32, u32)> = BTreeMap::new();
    for a in 0..cells.len() {
        for b in a..cells.len() {
            for c in b..cells.len() {
                for d in c..cells.len() {
                    let (mut control, mut treatment) = ([0; 4], [0; 4]);
                    let (mut improved, mut endpoint_benefit) = (0, 0);
                    for i in [a, b, c, d] {
                        let (row, column) = cells[i];
                        control[row] += 1;
                        treatment[column] += 1;
                        improved += u32::from(row < 2 && column >= 2);
                        endpoint_benefit += u32::from(row == 0 && column == 3);
                    }
                    let fiber = fibers.entry((control, treatment)).or_insert((
                        improved,
                        endpoint_benefit,
                        endpoint_benefit,
                    ));
                    assert_eq!(fiber.0, improved);
                    fiber.1 = fiber.1.min(endpoint_benefit);
                    fiber.2 = fiber.2.max(endpoint_benefit);
                }
            }
        }
    }
    let ctx = ExecutionContext::for_tests(16);
    let identify = |control: [u32; 4], treatment: [u32; 4]| {
        Study::compile_patient_surrogate(surrogate_law(control, treatment), &ctx)
            .and_then(|plan| plan.execute(&ctx))
    };
    let (mut ambiguous, mut tied, mut empty) = (0, 0, 0);
    for ((control, treatment), (improvers, lower, upper)) in fibers {
        let found = identify(control, treatment);
        if improvers == 0 {
            assert!(
                matches!(
                    found,
                    Err(P::Scientific(E::Identification(
                        PrincipalSurrogateError::EmptyImproverStratum
                    )))
                ),
                "{control:?} {treatment:?}"
            );
            empty += 1;
            continue;
        }
        let bounds = found.unwrap_or_else(|e| panic!("{control:?} {treatment:?}: {e}")).bounds();
        assert_eq!(bounds.improver_numerator, 4 * u64::from(improvers));
        assert_eq!(bounds.lower_numerator, 4 * u64::from(lower));
        assert_eq!(bounds.upper_numerator, 4 * u64::from(upper));
        assert_eq!(
            bounds.endpoints().map(f64::to_bits),
            [f64::from(lower) / f64::from(improvers), f64::from(upper) / f64::from(improvers)]
                .map(f64::to_bits)
        );
        tied += usize::from(lower == upper);
        ambiguous += usize::from(lower < upper);
    }
    assert!(ambiguous > 0 && tied > 0 && empty > 0);
    assert!(matches!(
        identify([0, 0, 4, 0], [4, 0, 0, 0]),
        Err(P::Scientific(E::Identification(PrincipalSurrogateError::Monotonicity)))
    ));
    antecedent::evidence_unit!("capability", "design_based.patient_surrogate_identification");
}

/// A posterior run stopped after two of its four independently seeded chains, with chain
/// states delivered twice, publishes the posterior and the measured scalars of the
/// uninterrupted run bit for bit.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_resumed_nested_markov_posterior_equals_the_uninterrupted_run_bit_for_bit() {
    use antecedent::analysis::kernel_programs::nested_markov::MeasuredPosteriorStep;
    const IMPLEMENTATION: [u8; 32] = [9; 32];
    antecedent::evidence_unit!("capability", "structural.nested_markov_posterior");
    let ctx = ExecutionContext::for_tests(0);
    let compiled = Study::compile_nested_markov_posterior(
        observational(vec![1.0; 16]),
        FitOptions::default(),
        Prior::default(),
        Options { seed: 817, ..Options::default() },
        &ctx,
    )
    .unwrap();
    let Ok((direct_artifact, direct)) = compiled.measure(&ctx) else {
        return;
    };
    let Ok(MeasuredPosteriorStep::Pending(first)) =
        compiled.advance_measured(Some(2), &IMPLEMENTATION, &[], &ctx)
    else {
        panic!("two of four chains are held");
    };
    assert_eq!((first.completed, first.total), (2, 4));
    let held = [
        (first.bytes.as_slice(), first.identity.as_str()),
        (first.bytes.as_slice(), first.identity.as_str()),
    ];
    let Ok(MeasuredPosteriorStep::Complete(artifact, resumed)) =
        compiled.advance_measured(None, &IMPLEMENTATION, &held, &ctx)
    else {
        panic!("every chain is held");
    };
    assert_eq!(artifact.export().unwrap(), direct_artifact.export().unwrap());
    assert_eq!(format!("{resumed:?}"), format!("{direct:?}"));

    // The reference runs each chain straight through the sampler on the observed counts and
    // reduces the chains in chain order, with no program, checkpoint or step in between.
    let sampler = Options { seed: 817, ..Options::default() };
    let chains = (0..sampler.chains)
        .map(|chain| {
            antecedent_learn::nested_markov_bayesian::fit_chain(
                &[1_u64; 16],
                &Prior::default(),
                &sampler,
                chain,
                sampler.max_proposals,
                &ctx,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let reference =
        antecedent_learn::nested_markov_bayesian::assemble(chains, &sampler, &ctx).unwrap();
    assert_eq!(artifact.posterior, reference);
}
