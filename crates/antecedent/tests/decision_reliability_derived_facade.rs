//! Facade integration of derived decision-reliability uncertainty: three separate
//! components for a hand-enumerated law, the producer connection, the coverage design as
//! data and the refusals each carries.
//!
//! Hand oracle: the four-state law of the point-diagnostic tests repeated ten times
//! (forty draws, serially independent, shared simulation, law declared known):
//! * A = (3, 3, 2, 2), B = (2, 1, 3, 2), C = (1, 2, 1, 2): utilities 5/2, 2, 3/2.
//! * Sample variance of A is 40 * (1/4) / 39, so its standard error is `0.5 / sqrt(39)`.
//! * A - B is (1, 2, -1, 0) repeated: mean 1/2, population variance 5/4, standard error
//!   `sqrt(1.25 / 39)`; A - C is (2, 1, 1, 0): mean 1, population variance 1/2.
//! * P(best): A 7/12, B 1/3, C 1/12; its Wilson interval at effective sample size 40 is
//!   computed below from the closed form.
//! * Normal quantiles: `z(0.975) = 1.959964`; the Bonferroni quantile for three
//!   candidates at the 95% level, `z(1 - 0.05 / 6) = 2.39398`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "the direct facade path is the oracle this file checks")]

use antecedent::analysis::decision_reliability::{
    CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
    IntervalMultiplicity, IntervalRequest, RankingRequest, ReliabilityRequest, SourceParadigm,
    StreamId, StreamPurpose, WithinStreamDependence,
};
use antecedent::analysis::decision_reliability_programs::compile_decision_reliability_derivation;
use antecedent_core::ExecutionContext;

const SE_A: f64 = 0.080_064_076_902_543_43; // 0.5 / sqrt(39)
const Z_975: f64 = 1.959_963_984_540_054;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn repeated(pattern: [f64; 4], times: usize) -> Vec<f64> {
    (0..times).flat_map(|_| pattern).collect()
}

fn law(times: usize) -> DecisionDraws {
    let n = 4 * times;
    let segment = DrawSegment::whole(StreamId::new(1, StreamPurpose::Selection, 0, "states"), n);
    let candidate = |id: &str, pattern: [f64; 4]| CandidateDraws {
        id: id.to_owned(),
        utilities: repeated(pattern, times),
        segment: segment.clone(),
    };
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "enumerated_finite_law".into(),
        source: SourceParadigm::KnownLaw,
        coupling: CandidateCoupling::SharedSimulation,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: vec![
            candidate("A", [3.0, 3.0, 2.0, 2.0]),
            candidate("B", [2.0, 1.0, 3.0, 2.0]),
            candidate("C", [1.0, 2.0, 1.0, 2.0]),
        ],
    }
}

fn request() -> ReliabilityRequest {
    ReliabilityRequest {
        ranking: Some(RankingRequest::default()),
        ..ReliabilityRequest::expected_utility()
    }
}

#[test]
fn simultaneous_multiplicity_widens_every_numerical_interval() {
    antecedent::evidence_unit!("capability", "propagation_chain.decision_reliability_derivation");
    // The compiled derivation passes its unit's support gate and calls the derivation kernel
    // with these inputs.
    let derive = |interval: IntervalRequest| {
        compile_decision_reliability_derivation(law(10), None, request(), interval, &ctx())
            .unwrap()
            .execute(&ctx())
            .unwrap()
    };
    let marginal = derive(IntervalRequest::marginal(0.95));
    let simultaneous =
        derive(IntervalRequest { level: 0.95, multiplicity: IntervalMultiplicity::Simultaneous });
    let width = |d: &antecedent::analysis::decision_reliability::DerivedUncertainty| {
        let a = d.numerical.utilities.iter().find(|u| u.id == "A").unwrap();
        a.interval.upper - a.interval.lower
    };
    assert!(width(&simultaneous) > width(&marginal));
    // Eight reported intervals: the per-interval level is 1 - 0.05 / 8.
    let a = simultaneous.numerical.utilities.iter().find(|u| u.id == "A").unwrap();
    assert!((a.interval.level - (1.0 - 0.05 / 8.0)).abs() < 1e-12);
    // The Bonferroni half-width is z(1 - 0.05 / 16) * SE_A, z = 2.734368786533177 (scipy ppf).
    assert!((width(&simultaneous) - 2.0 * 2.734_368_786_533_177 * SE_A).abs() < 1e-5);
    assert!((width(&marginal) - 2.0 * Z_975 * SE_A).abs() < 1e-6);
}
