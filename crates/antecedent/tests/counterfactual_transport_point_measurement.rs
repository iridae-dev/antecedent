//! Fixed counterfactual transport.
//!
//! The front-door latent district is enumerated by the independent finite SCM:
//! source covariate weight 0.25, target weight 0.5, selection on the mediator,
//! and a bidirected edge between treatment and outcome. The published
//! probability is that enumeration.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

mod common;

use antecedent::{
    CounterfactualTransportOptions, CounterfactualTransportPreparation,
    prepare_counterfactual_transport,
};
use antecedent_core::ExecutionContext;
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::transportable_latent_district;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

#[doc = "antecedent-measurement-group 2023 once"]
#[doc = "antecedent-measurement-assay capability:design_based.counterfactual_transport_evaluation counterfactual.transport_general.point.1 cov.counterfactual_transport.not_applicable.frequentist.none.l95.front_door_district_matches_the_fixture.v2_validation_not_applicable.enumerated"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn front_door_district_matches_the_fixture() {
    let case = transportable_latent_district();
    let target = &case.targets[0];
    let truth = target.expected_value.expect("the district probability is defined");
    let options = CounterfactualTransportOptions {
        variable_names: case.graph.observed.iter().map(|name| (*name).to_owned()).collect(),
        ..CounterfactualTransportOptions::default()
    };
    let problem = adapter::problem(&case);
    let adapted = adapter::catalog(&case);
    let sources = adapter::sources(&case, &adapter::evidence_controllable(&case));
    let query = adapter::query(&case, &target.query, sources);
    let laws = adapter::laws(&case, &adapted);
    let prepared = match prepare_counterfactual_transport(
        &problem,
        &query,
        &adapted.catalog,
        None,
        &options,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
    {
        CounterfactualTransportPreparation::Identified(prepared) => *prepared,
        CounterfactualTransportPreparation::ProvenNonTransportable(_) => {
            panic!("the front-door district is identified")
        }
    };
    let test = "front_door_district_matches_the_fixture";
    let unit = "design_based.counterfactual_transport_evaluation";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "front_door_latent_district", interval: "none" },
        LEVEL,
    )
    .labelled("enumerated")
    .measures("capability", unit)
    .for_product("counterfactual.transport_general.point.1");
    let construction = Construction {
        query: "CounterfactualTransport".into(),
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
        row_count: 8,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let result = prepared.evaluate(&laws, &ExecutionContext::for_tests(1)).unwrap();
        vec![result.probability()]
    }) {
        let matched = returned.len() == 1 && (returned[0] - truth).abs() <= 1e-12;
        assert!(matched, "enumerated: {returned:?} vs {truth}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_the_enumerated_tolerance");
}

// ---------------------------------------------------------------------------------------------
// Sampled counterfactual transport against independent finite-SCM truth.
//
// Every expected number is enumerated by the oracle from the target population's structural
// model. The samples are multinomial draws of units from the enumerated observed laws of each
// regime, so the sampling distribution of the estimator is known and its truth is the enumerated
// probability. Whole method: identify, sample tables, `UnseenCellRule::Refuse`, delta-method
// standard error, clamped Wald interval. Sizes: 250, 1000 and 4000 units per table.
// ---------------------------------------------------------------------------------------------

struct SampledRng(u64);

impl SampledRng {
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

fn sampled_multinomial(probabilities: &[f64], n: u64, rng: &mut SampledRng) -> Vec<u64> {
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

fn sampled_table_of(
    law: &antecedent_expr::ExactDiscreteLaw,
    counts: Vec<u64>,
) -> antecedent_estimate::counterfactual_transport_sampled::SampledRegimeCounts {
    use antecedent_estimate::counterfactual_transport_sampled::{
        SampledAxis, SampledRegimeCounts, SampledRegimeCountsParts, SamplingDesign,
    };
    let zeros: Vec<usize> = law
        .probabilities()
        .iter()
        .enumerate()
        .filter(|(_, p)| **p == 0.0)
        .map(|(i, _)| i)
        .collect();
    SampledRegimeCounts::try_new(SampledRegimeCountsParts {
        population: std::sync::Arc::from(law.population()),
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
        snapshot_identity: std::sync::Arc::from(law.snapshot_identity()),
        design: SamplingDesign::IndependentUnits,
        structural_zeros: zeros,
    })
    .expect("a sampled table of an enumerated law is valid")
}

/// A binary-mediator mediation design with covariate shift in `Z`, built for coverage
/// measurement: `Z = Uz` (source `P(Uz = 1) = 1/2`, target `3/4`), `X = Z xor Ux`,
/// `M = X xor Z xor Um`, `Y = [M or (X and Z)] xor Uy`, with `P(Ux = 1) = P(Um = 1) = P(Uy = 1)
/// = 7/16`. The selection node flags only `Z`; `Y_{x,M_{x'}}` is identified.
fn sampled_coverage_mediation_population(uz: f64) -> finite_scm_oracle::FiniteScm {
    use finite_scm_oracle::{FiniteScm, Mechanism, bern};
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

const SAMPLED_COVERAGE_MEDIATION_CASE: &str = "coverage_mediation_covariate_shift";

fn sampled_coverage_mediation_case() -> counterfactual_transport_cases::Case {
    use counterfactual_transport_cases::{Case, CaseGraph, ExpectedClass, Target};
    use finite_scm_oracle::{Atom, CfVar, EvidenceSpec, Population, Setting, TargetQuery};
    let populations = vec![
        Population::new("source", sampled_coverage_mediation_population(0.5)),
        Population::new("target", sampled_coverage_mediation_population(0.75)),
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
        name: SAMPLED_COVERAGE_MEDIATION_CASE,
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

/// The published sampled estimate, its sealed-artifact interval and the calibration basis the
/// route reports the interval under, as one replicate of the whole method.
struct SampledReplicate {
    estimate: antecedent_estimate::counterfactual_transport_sampled::SampledCounterfactualTransportEstimate,
    lower: f64,
    upper: f64,
    basis: antecedent_io_core::calibration::CalibrationBasisWire,
}

/// One sampled replicate through the compiled estimate and the compiled interval of its sealed
/// artifact. `None` when a route refuses the draw.
fn sampled_replicate(
    derivation: &antecedent_identify::CounterfactualTransportDerivation,
    data: &antecedent_expr::ExactTransportData,
    n: u64,
    seed: u64,
) -> Option<SampledReplicate> {
    use antecedent::Study;
    use antecedent_estimate::counterfactual_transport_sampled::{
        OverlapDeclaration, SampledTransportLimits, SampledTransportRequest, UnseenCellRule,
    };
    use antecedent_io::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportConsumeLimits;
    let mut rng = SampledRng(seed);
    let tables: Vec<_> = data
        .laws()
        .iter()
        .map(|law| sampled_table_of(law, sampled_multinomial(law.probabilities(), n, &mut rng)))
        .collect();
    // The tables a derivation cites; evidence it does not read is refused by the route.
    let cited: Vec<_> = tables
        .iter()
        .filter(|table| {
            derivation.cited.iter().any(|cited| {
                cited.regime == table.regime() && cited.population.as_ref() == table.population()
            })
        })
        .cloned()
        .collect();
    let ctx = ExecutionContext::for_tests(seed);
    let request = SampledTransportRequest {
        tables: cited,
        overlap: OverlapDeclaration::all_independent(),
        unseen_rule: UnseenCellRule::Refuse,
        limits: SampledTransportLimits::default(),
    };
    let compiled = Study::compile_sampled_counterfactual_transport(
        derivation.clone(),
        request,
        Vec::new(),
        &ctx,
    )
    .ok()?;
    let (artifact, estimate) = compiled.estimate(&ctx).ok()?;
    let bytes = artifact.export().ok()?;
    let interval = Study::compile_sampled_counterfactual_transport_interval(
        &bytes,
        artifact.identity(),
        SampledCounterfactualTransportConsumeLimits::default(),
        &ctx,
    )
    .ok()?;
    let measured = interval.measure(&ctx).ok()?;
    let scalar = measured.report().scalars.first()?;
    Some(SampledReplicate {
        estimate,
        lower: scalar.lower,
        upper: scalar.upper,
        basis: scalar.calibration.basis.clone()?,
    })
}

/// The identified derivation of `case`'s target, its enumerated truth and the enumerated laws.
fn sampled_design(
    case_name: &str,
    target_label: &str,
) -> (
    antecedent_identify::CounterfactualTransportDerivation,
    antecedent_expr::ExactTransportData,
    f64,
) {
    use antecedent_identify::{
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS, CounterfactualTransportDecision,
        identify_counterfactual_transport,
    };
    let case = if case_name == SAMPLED_COVERAGE_MEDIATION_CASE {
        sampled_coverage_mediation_case()
    } else {
        counterfactual_transport_cases::all_cases()
            .into_iter()
            .find(|c| c.name == case_name)
            .expect("fixture exists")
    };
    let target = case.targets.iter().find(|target| target.label == target_label).unwrap();
    assert_eq!(target.class, counterfactual_transport_cases::ExpectedClass::Identified);
    let truth = target.expected_value.expect("the oracle supplies an exact target truth");
    let problem = adapter::problem(&case);
    let catalog = adapter::catalog(&case);
    let sources = adapter::sources(&case, &adapter::evidence_controllable(&case));
    let query = adapter::query(&case, &target.query, sources);
    let derivation = match identify_counterfactual_transport(
        &problem,
        &query,
        &catalog.catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ExecutionContext::for_tests(1),
    )
    .expect("a fixture is a valid request")
    {
        CounterfactualTransportDecision::Identified(derivation) => *derivation,
        other => panic!("{case_name} / {target_label}: expected a derivation, got {other:?}"),
    };
    let data = adapter::laws(&case, &catalog);
    (derivation, data, truth)
}

fn sampled_construction(
    derivation: &antecedent_identify::CounterfactualTransportDerivation,
    interval: &str,
    unit: &str,
) -> Construction {
    Construction {
        query: "CounterfactualTransport".to_owned(),
        graph_class: "Admg".to_owned(),
        structure: "Fixed".to_owned(),
        modality: "Discrete".to_owned(),
        inference: "Frequentist".to_owned(),
        estimator: "sampled_counterfactual_transport".to_owned(),
        interval_method: interval.to_owned(),
        se_kind: "delta_method_multinomial_central_difference".to_owned(),
        dependence: "independent_units".to_owned(),
        posterior: String::new(),
        functional: derivation.query.canonical_text(),
        identification: "point".to_owned(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

/// The 95% delta-method Wald interval of a sampled counterfactual transport functional covers the
/// enumerated target truth.
fn measure_sampled_transport_coverage(
    case_name: &str,
    target_label: &str,
    test: &'static str,
    dgp: &'static str,
    seed: u64,
) {
    let unit = "structural.sampled_counterfactual_transport_interval";
    let (derivation, data, truth) = sampled_design(case_name, target_label);
    // The allocation names 250, 1000 and 4000 units per table.
    let n = [250_u64, 1_000, 4_000][common::measurement::grid_point()];
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "delta_method_wald" }, LEVEL)
            .measures("capability", unit)
            .for_product("counterfactual_transport_sampled.interval");
    let results = map_replicates(common::measurement::n_sim(), |replicate| {
        sampled_replicate(&derivation, &data, n, common::measurement::grid_seed(seed + replicate))
    });
    for result in results {
        let Some(replicate) = result else {
            tally.skip();
            continue;
        };
        assert!(replicate.estimate.point.is_some());
        assert!(replicate.estimate.inference.standard_error.is_some());
        let key = replicate.basis.key;
        tally.bind_validation(
            &Construction {
                query: key.query,
                graph_class: key.graph_class,
                structure: key.structure,
                modality: key.modality,
                inference: key.inference,
                estimator: key.estimator,
                interval_method: key.interval_method,
                se_kind: key.se_kind,
                dependence: key.dependence,
                posterior: key.posterior,
                functional: key.functional,
                identification: key.identification,
                reported_level: key.level,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: n,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            if key.validation.is_empty() { "unknown" } else { &key.validation },
        );
        tally.record(Some((replicate.lower, replicate.upper)), truth);
    }
    tally.assert();
}

/// The sampled plug-in point of the same designs lies within four delta-method standard errors of
/// the enumerated truth in at least the frozen share of replicates.
fn measure_sampled_transport_point(
    case_name: &str,
    target_label: &str,
    test: &'static str,
    dgp: &'static str,
    seed: u64,
) {
    let unit = "structural.sampled_counterfactual_transport";
    let (derivation, data, truth) = sampled_design(case_name, target_label);
    let n = [250_u64, 1_000, 4_000][common::measurement::grid_point()];
    let construction = Construction {
        interval_method: "none".to_owned(),
        ..sampled_construction(&derivation, "none", unit)
    };
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .measures("capability", unit)
        .for_product("counterfactual_transport_sampled.point");
    let results = map_replicates(common::measurement::n_sim(), |replicate| {
        sampled_replicate(&derivation, &data, n, common::measurement::grid_seed(seed + replicate))
    });
    for result in results {
        let Some(SampledReplicate { estimate, .. }) = result else {
            tally.skip();
            continue;
        };
        let point = estimate.point.as_ref().expect("a plug-in point").probability;
        let standard_error = estimate.inference.standard_error.expect("a delta standard error");
        tally.bind_validation(
            &construction,
            ScopeFacts {
                row_count: n,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        let within = (point - truth).abs() <= 4.0 * standard_error.value.max(1e-12);
        tally.record_performance(&point, within);
    }
    tally.assert_performance("sampled_point_within_four_standard_errors_of_the_enumerated_truth");
}

#[doc = "antecedent-measurement-group 2357 grid"]
#[doc = "antecedent-measurement-assay capability:structural.sampled_counterfactual_transport_interval counterfactual_transport_sampled.interval cov.counterfactual_transport.admg.frequentist.delta_method_wald.l95.sampled_mediation_covariate_shift.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sampled_mediation_covariate_shift() {
    measure_sampled_transport_coverage(
        SAMPLED_COVERAGE_MEDIATION_CASE,
        "Y_{x1,M_{x0}}",
        "sampled_mediation_covariate_shift",
        "finite_scm_mediation_covariate_shift",
        0x71a0_0000,
    );
}

#[doc = "antecedent-measurement-group 2358 grid"]
#[doc = "antecedent-measurement-assay capability:structural.sampled_counterfactual_transport_interval counterfactual_transport_sampled.interval cov.counterfactual_transport.admg.frequentist.delta_method_wald.l95.sampled_two_source_joint.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sampled_two_source_joint() {
    measure_sampled_transport_coverage(
        "joint_counterfactual_two_source_regimes",
        "Y_{x1}=1,X=0",
        "sampled_two_source_joint",
        "finite_scm_two_source_joint_counterfactual_transport",
        0x71a1_0000,
    );
}

#[doc = "antecedent-measurement-group 2359 grid"]
#[doc = "antecedent-measurement-assay capability:structural.sampled_counterfactual_transport_interval counterfactual_transport_sampled.interval cov.counterfactual_transport.admg.frequentist.delta_method_wald.l95.sampled_latent_district.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sampled_latent_district() {
    measure_sampled_transport_coverage(
        "transportable_latent_district",
        "Y_{x1}=1",
        "sampled_latent_district",
        "finite_scm_frontdoor_latent_district",
        0x71a2_0000,
    );
}

#[doc = "antecedent-measurement-group 2360 grid"]
#[doc = "antecedent-measurement-assay capability:structural.sampled_counterfactual_transport counterfactual_transport_sampled.point cov.counterfactual_transport.admg.frequentist.none.l95.sampled_latent_district_point.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sampled_latent_district_point() {
    measure_sampled_transport_point(
        "transportable_latent_district",
        "Y_{x1}=1",
        "sampled_latent_district_point",
        "finite_scm_frontdoor_latent_district",
        0x71a3_0000,
    );
}
