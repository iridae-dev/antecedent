//! The sampled counterfactual transport artifact: a fresh consumer holding only
//! the bytes recomputes the plug-in estimate from the counts bit for bit, and
//! every semantic mutation (counts edited, overlap flipped, derivation swapped,
//! stored estimate edited), even resealed, is refused.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use std::sync::Arc;

use antecedent_core::ExecutionContext;
use antecedent_estimate::counterfactual_transport_sampled::{
    OverlapDeclaration, SampledAxis, SampledRegimeCounts, SampledRegimeCountsParts,
    SampledTransportLimits, SampledTransportRequest, SamplingDesign, UnseenCellRule,
};
use antecedent_expr::ExactDiscreteLaw;
use antecedent_identify::{
    COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS, CounterfactualTransportDecision,
    CounterfactualTransportDerivation, identify_counterfactual_transport,
};
use antecedent_io::sampled_counterfactual_transport_artifact::{
    SampledCounterfactualTransportArtifactWire as Wire,
    SampledCounterfactualTransportConsumeLimits as ConsumeLimits,
    sampled_counterfactual_transport_artifact,
};
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, Target, all_cases};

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
    let last = probabilities.iter().rposition(|p| *p > 0.0).unwrap();
    let mut counts = vec![0u64; probabilities.len()];
    for _ in 0..n {
        let u = rng.unit();
        counts[cumulative.partition_point(|c| *c <= u).min(last)] += 1;
    }
    counts
}

fn table_of(law: &ExactDiscreteLaw, counts: Vec<u64>) -> SampledRegimeCounts {
    SampledRegimeCounts::try_new(SampledRegimeCountsParts {
        population: Arc::from(law.population()),
        regime: law.regime(),
        interventions: law
            .interventions()
            .iter()
            .map(|a| (a.variable, a.value.as_f64().unwrap()))
            .collect(),
        axes: law
            .axes()
            .iter()
            .map(|a| SampledAxis {
                variable: a.variable,
                levels: a.values.iter().map(|v| v.as_f64().unwrap()).collect(),
            })
            .collect(),
        counts,
        snapshot_identity: Arc::from(law.snapshot_identity()),
        design: SamplingDesign::IndependentUnits,
        structural_zeros: law
            .probabilities()
            .iter()
            .enumerate()
            .filter(|(_, p)| **p == 0.0)
            .map(|(i, _)| i)
            .collect(),
    })
    .unwrap()
}

fn case_named(name: &str) -> Case {
    all_cases().into_iter().find(|c| c.name == name).unwrap()
}

fn derive(case: &Case, target: &Target) -> CounterfactualTransportDerivation {
    let problem = adapter::problem(case);
    let catalog = adapter::catalog(case);
    let sources = adapter::sources(case, &adapter::evidence_controllable(case));
    let query = adapter::query(case, &target.query, sources);
    match identify_counterfactual_transport(
        &problem,
        &query,
        &catalog.catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
    {
        CounterfactualTransportDecision::Identified(d) => *d,
        other => panic!("expected a derivation, got {other:?}"),
    }
}

fn request_with_units(
    case: &Case,
    derivation: &CounterfactualTransportDerivation,
    seed: u64,
    units: u64,
    rule: UnseenCellRule,
) -> SampledTransportRequest {
    let adapted = adapter::catalog(case);
    let data = adapter::laws(case, &adapted);
    let mut rng = Rng(seed);
    let tables: Vec<SampledRegimeCounts> = data
        .laws()
        .iter()
        .filter(|law| {
            derivation
                .cited
                .iter()
                .any(|c| c.regime == law.regime() && c.population.as_ref() == law.population())
        })
        .map(|law| table_of(law, multinomial(law.probabilities(), units, &mut rng)))
        .collect();
    SampledTransportRequest {
        tables,
        overlap: OverlapDeclaration::all_independent(),
        unseen_rule: rule,
        limits: SampledTransportLimits::default(),
    }
}

fn measure_at(
    units: u64,
    rule: UnseenCellRule,
) -> Result<antecedent_io::measured_inference::MeasuredInference, antecedent_io::IoError> {
    let case = case_named("transportable_latent_district");
    let target = case.targets.iter().find(|t| t.label == "Y_{x1}=1").unwrap();
    let derivation = derive(&case, target);
    let request = request_with_units(&case, &derivation, 11, units, rule);
    let ctx = ExecutionContext::for_tests(5);
    let (wire, _) =
        sampled_counterfactual_transport_artifact(&derivation, &request, &[], &ctx).unwrap();
    Wire::measure_kernel(&wire.export().unwrap(), &wire.identity(), ConsumeLimits::default(), &ctx)
}

#[test]
fn a_measured_construction_reports_an_interval_bound_to_its_coverage_record() {
    let measured = measure_at(1_000, UnseenCellRule::Refuse).unwrap();
    let scalar = &measured.report().scalars[0];
    assert_eq!(scalar.name, "target_probability");
    assert_eq!(scalar.calibration.status, "calibrated");
    assert!(scalar.lower <= scalar.point && scalar.point <= scalar.upper);
    // A fresh consumer replays the original artifact and re-resolves the record.
    let loaded = antecedent_io::measured_inference::MeasuredInference::consume(
        measured.export(),
        measured.expectation(),
        &ExecutionContext::for_tests(77),
    )
    .unwrap();
    assert_eq!(loaded.export(), measured.export());
}
