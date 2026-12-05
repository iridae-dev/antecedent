//! Sampled counterfactual transport against independent finite-SCM truth.
//!
//! Every expected number is enumerated by the oracle from the target
//! population's structural model. The samples are multinomial draws of units
//! from the enumerated observed laws of each regime (the law of the observed
//! variables of units drawn from the structural model), so the sampling
//! distribution of the estimator is known and its truth is the enumerated
//! probability. Seeds are fixed; tolerances are declared before the run.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "bit-for-bit determinism assertions")]

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;
#[cfg(feature = "measurement-internal")]
#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;

use std::sync::Arc;

use antecedent_core::ExecutionContext;
use antecedent_estimate::EstimationError;
use antecedent_estimate::counterfactual_transport_sampled::{
    OverlapDeclaration, SampledAxis, SampledCounterfactualTransportEstimate, SampledRegimeCounts,
    SampledRegimeCountsParts, SampledTransportLimits, SampledTransportRequest, SamplingDesign,
    UnseenCellRule, estimate_sampled_counterfactual_transport,
};
use antecedent_expr::{ExactDiscreteLaw, ExactTransportData};
use antecedent_identify::{
    COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS, CounterfactualTransportDecision,
    CounterfactualTransportDerivation, identify_counterfactual_transport,
};
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, CaseGraph, ExpectedClass, Target, all_cases};
use finite_scm_oracle::{
    Atom, CfVar, EvidenceSpec, FiniteScm, Mechanism, Population, Setting, TargetQuery, bern,
};
#[cfg(feature = "measurement-internal")]
use measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim};

/// Absolute tolerance of a plug-in at the large-sample size below: about five
/// standard deviations of the least precise estimand of the named designs.
const PLUG_IN_TOLERANCE: f64 = 0.01;
/// Units per table of the large-sample designs.
const LARGE_N: u64 = 200_000;
/// Units per table of the sampling-variance design.
const MODEST_N: u64 = 1_500;
/// Replicates of the sampling-variance design.
const REPLICATES: u64 = 400;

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
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn multinomial(probabilities: &[f64], n: u64, rng: &mut Rng) -> Vec<u64> {
    let mut cumulative = Vec::with_capacity(probabilities.len());
    let mut running = 0.0;
    for p in probabilities {
        running += p;
        cumulative.push(running);
    }
    let last_positive = probabilities.iter().rposition(|p| *p > 0.0).expect("a law has mass");
    let mut counts = vec![0u64; probabilities.len()];
    for _ in 0..n {
        let u = rng.unit();
        let cell = cumulative.partition_point(|c| *c <= u).min(last_positive);
        counts[cell] += 1;
    }
    counts
}

fn table_of(law: &ExactDiscreteLaw, counts: Vec<u64>, structural: bool) -> SampledRegimeCounts {
    let zeros: Vec<usize> = if structural {
        law.probabilities().iter().enumerate().filter(|(_, p)| **p == 0.0).map(|(i, _)| i).collect()
    } else {
        Vec::new()
    };
    SampledRegimeCounts::try_new(SampledRegimeCountsParts {
        population: Arc::from(law.population()),
        regime: law.regime(),
        interventions: law
            .interventions()
            .iter()
            .map(|a| (a.variable, a.value.as_f64().expect("a finite level")))
            .collect(),
        axes: law
            .axes()
            .iter()
            .map(|a| SampledAxis {
                variable: a.variable,
                levels: a.values.iter().map(|v| v.as_f64().expect("a finite level")).collect(),
            })
            .collect(),
        counts,
        snapshot_identity: Arc::from(law.snapshot_identity()),
        design: SamplingDesign::IndependentUnits,
        structural_zeros: zeros,
    })
    .expect("a sampled table of an enumerated law is valid")
}

fn sample_laws(data: &ExactTransportData, n: u64, rng: &mut Rng) -> Vec<SampledRegimeCounts> {
    data.laws()
        .iter()
        .map(|law| table_of(law, multinomial(law.probabilities(), n, rng), true))
        .collect()
}

fn controllable_for(case: &Case) -> Vec<&'static str> {
    if case.name == "missing_interventional_evidence" {
        vec!["X"]
    } else {
        adapter::evidence_controllable(case)
    }
}

fn identify(case: &Case, target: &Target) -> CounterfactualTransportDecision {
    let problem = adapter::problem(case);
    let catalog = adapter::catalog(case);
    let sources = adapter::sources(case, &controllable_for(case));
    let query = adapter::query(case, &target.query, sources);
    identify_counterfactual_transport(
        &problem,
        &query,
        &catalog.catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ExecutionContext::for_tests(1),
    )
    .expect("a fixture is a valid request")
}

fn derive(case: &Case, target: &Target) -> CounterfactualTransportDerivation {
    match identify(case, target) {
        CounterfactualTransportDecision::Identified(derivation) => *derivation,
        other => panic!("{} / {}: expected a derivation, got {other:?}", case.name, target.label),
    }
}

fn case_named(name: &str) -> Case {
    all_cases().into_iter().find(|c| c.name == name).expect("fixture exists")
}

fn request(tables: Vec<SampledRegimeCounts>, rule: UnseenCellRule) -> SampledTransportRequest {
    SampledTransportRequest {
        tables,
        overlap: OverlapDeclaration::all_independent(),
        unseen_rule: rule,
        limits: SampledTransportLimits::default(),
    }
}

fn estimate(
    derivation: &CounterfactualTransportDerivation,
    tables: Vec<SampledRegimeCounts>,
    rule: UnseenCellRule,
) -> Result<SampledCounterfactualTransportEstimate, EstimationError> {
    estimate_sampled_counterfactual_transport(
        derivation,
        &request(tables, rule),
        &ExecutionContext::for_tests(7),
    )
}

fn point(estimate: &SampledCounterfactualTransportEstimate) -> f64 {
    estimate.point.as_ref().expect("a plug-in point").probability
}

/// The tables a derivation cites; evidence it does not read is refused by the
/// route, so a request carries exactly the cited tables.
fn cited_only(
    derivation: &CounterfactualTransportDerivation,
    tables: &[SampledRegimeCounts],
) -> Vec<SampledRegimeCounts> {
    tables
        .iter()
        .filter(|t| {
            derivation
                .cited
                .iter()
                .any(|c| c.regime == t.regime() && c.population.as_ref() == t.population())
        })
        .cloned()
        .collect()
}

fn laws_of(case: &Case) -> ExactTransportData {
    let adapted = adapter::catalog(case);
    adapter::laws(case, &adapted)
}

#[test]
fn natural_direct_and_indirect_effects_converge_to_the_enumerated_contrasts() {
    let case = case_named("nonlinear_mediation_covariate_shift");
    let data = laws_of(&case);
    let mut rng = Rng(77);
    let tables = sample_laws(&data, LARGE_N, &mut rng);
    let value = |label: &str| {
        let target = case.targets.iter().find(|t| t.label == label).unwrap();
        let derivation = derive(&case, target);
        let cited = cited_only(&derivation, &tables);
        point(&estimate(&derivation, cited, UnseenCellRule::Refuse).unwrap())
    };
    let truth = |label: &str| {
        case.targets.iter().find(|t| t.label == label).unwrap().expected_value.unwrap()
    };
    let nde = value("Y_{x1,M_{x0}}") - value("Y_{x0,M_{x0}}");
    let nie = value("Y_{x0,M_{x1}}") - value("Y_{x0,M_{x0}}");
    let nde_truth = truth("Y_{x1,M_{x0}}") - truth("Y_{x0,M_{x0}}");
    let nie_truth = truth("Y_{x0,M_{x1}}") - truth("Y_{x0,M_{x0}}");
    // A contrast of two estimates has up to twice the variance of one.
    let tolerance = 1.5 * PLUG_IN_TOLERANCE;
    assert!((nde - nde_truth).abs() <= tolerance, "NDE {nde} vs {nde_truth}");
    assert!((nie - nie_truth).abs() <= tolerance, "NIE {nie} vs {nie_truth}");
    assert!(nde_truth.abs() > 1e-3 && nie_truth.abs() > 1e-3, "the contrasts are not degenerate");
}

#[test]
fn reported_standard_error_matches_the_empirical_standard_deviation_of_the_estimator() {
    let case = case_named("joint_counterfactual_two_source_regimes");
    let adapted = adapter::catalog(&case);
    let data = adapter::laws(&case, &adapted);
    let target = &case.targets[0];
    let derivation = derive(&case, target);
    let truth = target.expected_value.unwrap();
    let mut estimates = Vec::new();
    let mut standard_errors = Vec::new();
    for replicate in 0..REPLICATES {
        let mut rng = Rng(50_000 + replicate);
        let tables = cited_only(&derivation, &sample_laws(&data, MODEST_N, &mut rng));
        let result = estimate(&derivation, tables, UnseenCellRule::Refuse).unwrap();
        estimates.push(point(&result));
        standard_errors.push(result.inference.standard_error.as_ref().unwrap().value);
    }
    let n = estimates.len() as f64;
    let mean = estimates.iter().sum::<f64>() / n;
    let sd = (estimates.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let mean_se = standard_errors.iter().sum::<f64>() / n;
    let ratio = mean_se / sd;
    assert!(
        (ratio - 1.0).abs() <= 0.20,
        "mean reported standard error {mean_se} against empirical sd {sd} (ratio {ratio})"
    );
    // The plug-in is consistent: the mean is within the Monte Carlo band of the
    // truth plus an O(1/n) bias allowance declared in advance.
    assert!(
        (mean - truth).abs() <= 4.0 * sd / n.sqrt() + 0.004,
        "mean {mean} against enumerated {truth} (sd {sd})"
    );
}

fn chain_case() -> Case {
    let scm = FiniteScm::new()
        .exo("Ux", bern(0.5))
        .exo("Um", bern(0.25))
        .exo("Uy", bern(0.125))
        .endo("X", 2, Mechanism::new(|_, u| u[0]))
        .endo("M", 2, Mechanism::new(|v, u| v[0] ^ u[1]))
        .endo("Y", 2, Mechanism::new(|v, u| v[1] ^ u[2]));
    let populations = vec![Population::new("pop", scm)];
    let query = TargetQuery::new("pop", vec![Atom::new(CfVar::under("Y", &[("X", 1)]), 1)], vec![]);
    let expected_value = query.value(&populations);
    Case {
        name: "chain_unread_coordinate",
        derivation: "X -> M -> Y without confounding: P(y | do(x)) = sum_m P(m | x) P(y | m); the \
                     factor of Y reads M only, so its sampled conditional on (X, M) differs \
                     across X by noise and is pooled over X",
        graph: CaseGraph {
            observed: vec!["X", "M", "Y"],
            directed: vec![("X", "M"), ("M", "Y")],
            bidirected: vec![],
            selection: vec![],
        },
        populations,
        target_population: "pop",
        evidence: vec![EvidenceSpec::new("pop", &[], &["X", "M", "Y"])],
        targets: vec![Target {
            label: "Y_{x1}=1",
            query,
            expected_value,
            class: ExpectedClass::Identified,
        }],
        alternative: None,
    }
}

#[test]
fn a_factor_that_reads_fewer_coordinates_than_its_table_is_pooled_not_refused() {
    let case = chain_case();
    let data = laws_of(&case);
    let derivation = derive(&case, &case.targets[0]);
    let truth = case.targets[0].expected_value.unwrap();
    let mut rng = Rng(404);
    let tables = cited_only(&derivation, &sample_laws(&data, 20_000, &mut rng));
    let counts = tables[0].counts().to_vec();
    let result = estimate(&derivation, tables, UnseenCellRule::Refuse).unwrap();
    // Cells are ordered X (slowest), M, Y. The independent hand computation of
    // sum_m N(x=1,m)/N(x=1) * N(m,y=1)/N(m) from the same counts.
    let n = |x: usize, m: usize, y: usize| counts[x * 4 + m * 2 + y] as f64;
    let mut by_hand = 0.0;
    for m in 0..2 {
        let n_x1: f64 =
            (0..2).flat_map(|mm| (0..2).map(move |y| (mm, y))).map(|(mm, y)| n(1, mm, y)).sum();
        let n_x1m: f64 = (0..2).map(|y| n(1, m, y)).sum();
        let n_m: f64 =
            (0..2).flat_map(|x| (0..2).map(move |y| (x, y))).map(|(x, y)| n(x, m, y)).sum();
        let n_my1: f64 = (0..2).map(|x| n(x, m, 1)).sum();
        by_hand += (n_x1m / n_x1) * (n_my1 / n_m);
    }
    assert!(
        (point(&result) - by_hand).abs() <= 1e-9,
        "pooled factor {} against the hand computation {by_hand}",
        point(&result)
    );
    assert!(result.repairs.averaged_factors > 0, "the unread coordinate was averaged and reported");
    assert!((point(&result) - truth).abs() <= PLUG_IN_TOLERANCE, "{} vs {truth}", point(&result));
}

/// Name of the coverage-specific mediation design below.
const COVERAGE_MEDIATION_CASE: &str = "coverage_mediation_covariate_shift";

/// A binary-mediator mediation design with covariate shift in `Z`, built for
/// coverage measurement: `Z = Uz` (source `P(Uz = 1) = 1/2`, target `3/4`),
/// `X = Z xor Ux`, `M = X xor Z xor Um`, `Y = [M or (X and Z)] xor Uy`, with
/// `P(Ux = 1) = P(Um = 1) = P(Uy = 1) = 7/16`. Every factor of the observed
/// joint is `7/16` or `9/16`, so the rarest source cell has mass
/// `1/2 * (7/16)^3 = 0.0419` and the target `Z` table has cells `1/4` and `3/4`.
/// The selection node flags only `Z`; the structure is the shared mediation
/// design (`Z -> X`, `Z -> M`, `Z -> Y`, `X -> M`, `X -> Y`, `M -> Y`), so
/// `Y_{x,M_{x'}} = sum_{z,m} P(y | x, m, z) P(m | x', z) P*(z)` is identified.
fn coverage_mediation_population(uz: f64) -> FiniteScm {
    FiniteScm::new()
        .exo("Uz", bern(uz))
        .exo("Ux", bern(0.4375))
        .exo("Um", bern(0.4375))
        .exo("Uy", bern(0.4375))
        .endo("Z", 2, Mechanism::new(|_, u| u[0]))
        .endo("X", 2, Mechanism::new(|v, u| v[0] ^ u[1]))
        .endo("M", 2, Mechanism::new(|v, u| (v[1] + v[0] + u[2]) % 2))
        .endo("Y", 2, Mechanism::new(|v, u| usize::from(v[2] + v[1] * v[0] >= 1) ^ u[3]))
}

fn coverage_mediation_case() -> Case {
    let populations = vec![
        Population::new("source", coverage_mediation_population(0.5)),
        Population::new("target", coverage_mediation_population(0.75)),
    ];
    let query = TargetQuery::new(
        "target",
        vec![Atom::new(
            CfVar::nested(
                "Y",
                vec![("X", Setting::Level(1)), ("M", Setting::cf(CfVar::under("M", &[("X", 0)])))],
            ),
            1,
        )],
        vec![],
    );
    let expected_value = query.value(&populations);
    Case {
        name: COVERAGE_MEDIATION_CASE,
        derivation: "Markovian mediation with a binary mediator and an or-threshold outcome; \
                     selection on Z only; Y_{x,M_{x'}} = sum_{z,m} P(y|x,m,z)P(m|x',z)P*(z); \
                     every cell of every estimated table has mass at least 0.04",
        graph: CaseGraph {
            observed: vec!["Z", "X", "M", "Y"],
            directed: vec![("Z", "X"), ("Z", "M"), ("Z", "Y"), ("X", "M"), ("X", "Y"), ("M", "Y")],
            bidirected: vec![],
            selection: vec![("S_Z", "Z")],
        },
        target_population: "target",
        evidence: vec![
            EvidenceSpec::new("source", &[], &["Z", "X", "M", "Y"]),
            EvidenceSpec::new("target", &[], &["Z"]),
        ],
        targets: vec![Target {
            label: "Y_{x1,M_{x0}}",
            query,
            expected_value,
            class: ExpectedClass::Identified,
        }],
        populations,
        alternative: None,
    }
}

#[cfg(feature = "measurement-internal")]
fn measure_sampled_transport_coverage(
    case_name: &str,
    target_label: &str,
    test: &'static str,
    dgp: &'static str,
    seed: u64,
    expected_id: &str,
) {
    use antecedent_estimate::counterfactual_transport_sampled::sampled_transport_interval;

    let case = if case_name == COVERAGE_MEDIATION_CASE {
        coverage_mediation_case()
    } else {
        case_named(case_name)
    };
    let target = case.targets.iter().find(|target| target.label == target_label).unwrap();
    assert_eq!(target.class, ExpectedClass::Identified);
    let truth = target.expected_value.expect("the oracle supplies an exact target truth");
    let derivation = derive(&case, target);
    let data = laws_of(&case);
    // The allocation names 250, 1000 and 4000 units per table. Use that exact
    // grid rather than the shared default so collected scopes match the plan.
    let n = [250_u64, 1_000, 4_000][measurement::grid_point()];
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "delta_method_wald" }, 0.95)
            .measures("capability", "structural.sampled_counterfactual_transport_interval");
    let construction = Construction {
        query: "CounterfactualTransport".to_owned(),
        graph_class: "Admg".to_owned(),
        structure: "Fixed".to_owned(),
        modality: "Discrete".to_owned(),
        inference: "Frequentist".to_owned(),
        estimator: "sampled_counterfactual_transport".to_owned(),
        interval_method: "delta_method_wald".to_owned(),
        se_kind: "delta_method_multinomial_central_difference".to_owned(),
        dependence: "independent_units".to_owned(),
        posterior: String::new(),
        functional: derivation.query.canonical_text(),
        identification: "point".to_owned(),
        reported_level: 0.95,
        unit: None,
    };
    let results = map_replicates(n_sim(), |replicate| {
        let mut rng = Rng(measurement::grid_seed(seed + replicate));
        let tables = cited_only(&derivation, &sample_laws(&data, n, &mut rng));
        let ctx = ExecutionContext::for_tests(seed + replicate);
        derivation.replay_checked(&ctx).expect("the stored identified derivation replays");
        let result = estimate(&derivation, tables, UnseenCellRule::Refuse).ok()?;
        let interval = sampled_transport_interval(&derivation, &result, 0.95).ok()?;
        Some((result, interval))
    });
    for result in results {
        match result {
            Some((estimate, interval)) => {
                assert!(estimate.point.is_some());
                assert!(estimate.inference.standard_error.is_some());
                assert_eq!(interval.method, "delta_wald_clamped");
                tally.bind_validation(
                    &construction,
                    ScopeFacts {
                        row_count: n,
                        replicates_ok: None,
                        posterior_draws: None,
                        unidentified_mass: 0.0,
                    },
                    &interval.basis.validation,
                );
                tally.record(Some((interval.lower, interval.upper)), truth);
            }
            None => tally.skip(),
        }
    }
    assert_eq!(
        tally.record_id().as_deref(),
        Some(format!("{expected_id}.v2_validation_not_applicable").as_str())
    );
    tally.assert();
}

/// Calibration design. Claim: the 95% delta-method Wald interval of a sampled
/// natural-effect transport functional covers the enumerated target truth.
/// Whole method: identify, sample tables, `UnseenCellRule::Refuse`, delta-method
/// standard error, clamped Wald interval. Truth: the finite SCM of
/// [`coverage_mediation_case`], enumerated by the oracle. Dependence: independent
/// units per table. Sizes: 250, 1000 and 4000 units per table. Support range:
/// every positive-probability cell of every estimated table has mass at least
/// [`MIN_COVERAGE_CELL_MASS`] (asserted by
/// `the_coverage_mediation_design_gives_every_positive_cell_at_least_the_required_mass`),
/// so the unseen-cell refusal is a negligible skip and the claim is not
/// conditioned on a data event; sparser designs are outside the claim.
#[cfg(feature = "measurement-internal")]
#[test]
#[ignore = "measurement: final measurement only"]
fn sampled_mediation_covariate_shift() {
    measure_sampled_transport_coverage(
        COVERAGE_MEDIATION_CASE,
        "Y_{x1,M_{x0}}",
        "sampled_mediation_covariate_shift",
        "finite_scm_mediation_covariate_shift",
        0x71a0_0000,
        "cov.counterfactual_transport.admg.frequentist.delta_method_wald.l95.sampled_mediation_covariate_shift",
    );
}

#[cfg(feature = "measurement-internal")]
#[test]
#[ignore = "measurement: final measurement only"]
fn sampled_two_source_joint() {
    measure_sampled_transport_coverage(
        "joint_counterfactual_two_source_regimes",
        "Y_{x1}=1,X=0",
        "sampled_two_source_joint",
        "finite_scm_two_source_joint_counterfactual_transport",
        0x71a1_0000,
        "cov.counterfactual_transport.admg.frequentist.delta_method_wald.l95.sampled_two_source_joint",
    );
}

#[cfg(feature = "measurement-internal")]
#[test]
#[ignore = "measurement: final measurement only"]
fn sampled_latent_district() {
    measure_sampled_transport_coverage(
        "transportable_latent_district",
        "Y_{x1}=1",
        "sampled_latent_district",
        "finite_scm_frontdoor_latent_district",
        0x71a2_0000,
        "cov.counterfactual_transport.admg.frequentist.delta_method_wald.l95.sampled_latent_district",
    );
}

/// Calibration design. Claim: the 95% delta-method Wald interval of the sampled
/// effect of treatment on the treated, transported to a selected target
/// population, covers the enumerated target truth. Whole method and sizes as
/// `sampled_mediation_covariate_shift`. Truth: the finite SCM of
/// `effect_of_treatment_on_treated_with_selection`, enumerated by the oracle.
/// Dependence: independent units per table. A replicate whose estimated tables
/// leave a cell unseen refuses and is skipped, so the claim is over replicates
/// the estimator answers.
#[cfg(feature = "measurement-internal")]
#[test]
#[ignore = "measurement: final measurement only"]
fn sampled_ett_selection() {
    measure_sampled_transport_coverage(
        "effect_of_treatment_on_treated_with_selection",
        "P(Y_{x1}=1 | X=0)",
        "sampled_ett_selection",
        "finite_scm_ett_with_selection",
        0x71a3_0000,
        "cov.counterfactual_transport.admg.frequentist.delta_method_wald.l95.sampled_ett_selection",
    );
}

// -- exact multiprecision delta-method reference ---------------------------------------------------
// `oracle_data/sampled_transport_delta_reference.py` evaluates the chain functional
// P(y = 1 | do(x = 1)) = sum_m P(m | x = 1) P(y = 1 | m) on given cell counts, differentiates its
// homogeneous extension to 50 digits, forms the multinomial delta variance
// (1/N) [sum p g^2 - (sum p g)^2] and the Wald interval clamped to [0, 1], and freezes the roundings.

#[test]
fn delta_standard_error_and_clamped_wald_interval_equal_the_multiprecision_reference() {
    use antecedent_estimate::counterfactual_transport_sampled::sampled_transport_interval;
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("oracle_data/sampled_transport_delta_reference.json"))
            .unwrap();
    let case = chain_case();
    let data = laws_of(&case);
    let derivation = derive(&case, &case.targets[0]);
    let mut clamped = (false, false);
    for reference in &cases {
        let name = reference["name"].as_str().unwrap();
        let counts: Vec<u64> =
            reference["counts"].as_array().unwrap().iter().map(|c| c.as_u64().unwrap()).collect();
        let tables = cited_only(
            &derivation,
            &data.laws().iter().map(|law| table_of(law, counts.clone(), false)).collect::<Vec<_>>(),
        );
        let result = estimate(&derivation, tables, UnseenCellRule::Refuse).unwrap();
        let want_point = reference["point"].as_f64().unwrap();
        let want_se = reference["se"].as_f64().unwrap();
        assert!(
            (point(&result) - want_point).abs() <= 1e-12,
            "{name} point {} vs {want_point}",
            point(&result)
        );
        let se = result.inference.standard_error.as_ref().unwrap().value;
        assert!((se - want_se).abs() <= 1e-6 * want_se, "{name} se {se} vs {want_se}");
        let interval = sampled_transport_interval(&derivation, &result, 0.95).unwrap();
        let (lower, upper) =
            (reference["lower"].as_f64().unwrap(), reference["upper"].as_f64().unwrap());
        assert!(
            (interval.lower - lower).abs() <= 1e-6 * want_se.max(1e-3),
            "{name} lower {} vs {lower}",
            interval.lower
        );
        assert!(
            (interval.upper - upper).abs() <= 1e-6 * want_se.max(1e-3),
            "{name} upper {} vs {upper}",
            interval.upper
        );
        assert!(interval.lower >= 0.0 && interval.upper <= 1.0);
        clamped.0 |= reference["lower_clamped"].as_bool().unwrap() && interval.lower == 0.0;
        clamped.1 |= reference["upper_clamped"].as_bool().unwrap() && interval.upper == 1.0;
        // Another level is reported too: calibration annotates and never gates. The half-width
        // is the standard normal 90% quantile times the reference standard error.
        let wide = sampled_transport_interval(&derivation, &result, 0.9).unwrap();
        let z90 = 1.644_853_626_951_472_2;
        let want_lower = (want_point - z90 * want_se).max(0.0);
        let want_upper = (want_point + z90 * want_se).min(1.0);
        assert!((wide.lower - want_lower).abs() <= 1e-6 * want_se.max(1e-3), "{name} 90% lower");
        assert!((wide.upper - want_upper).abs() <= 1e-6 * want_se.max(1e-3), "{name} 90% upper");
    }
    assert_eq!(clamped, (true, true), "both clamps are exercised");
}
