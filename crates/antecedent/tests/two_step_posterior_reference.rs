//! The two-step temporal transport route under a Dirichlet posterior mean, through the public
//! `posterior_point::dirichlet_supported` route that publishes
//! `structural.two_step_temporal_bayesian`, against the enumerated interventional truth of the
//! target dynamic SCM (`antecedent-estimate/tests/common/temporal_fixture.rs`).
//!
//! Every supplied source and target law is the exact preimage of the enumerated law under the
//! update: over the `K` positive cells `w = u (1 + K c) - c`, so the Dirichlet mean
//! `(w + c) / (sum w + K c) = u (1 + K c) / (1 + K c) = u` (the positive `u` sum to one), while
//! structural zeros stay zero. The truth is the enumerated target SCM, which the route never
//! sees; the route (the published mean of every law, then the identified whole-sequence
//! functional through the public temporal transport facade) must return it for every action
//! sequence, and the supplied laws must differ from the enumerated ones.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod estimate_common;

use antecedent::StudyBuilder;
use antecedent::analysis::posterior_point;
use antecedent_core::{ExecutionContext, SearchLimits};
use antecedent_estimate::posterior_mean::{DirichletNamespace, PosteriorRequest};
use antecedent_expr::{ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData};
use estimate_common::temporal_fixture::{
    catalog, laws, sequence, source_scm, spec, target_scm, truth,
};

const BUDGET: SearchLimits = SearchLimits { operations: 100_000, depth: 256 };

/// The tiny Dirichlet concentration of the fixture.
const CONCENTRATION: f64 = 1e-6;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

#[test]
fn two_step_route_on_dirichlet_updated_laws_equals_the_target_interventional_truth() {
    antecedent::evidence_unit!("capability", "structural.two_step_temporal_bayesian");
    let c = CONCENTRATION;
    let data = laws(&source_scm(), &target_scm(), &[]);
    let mut moved = 0.0_f64;
    let updated_laws: Vec<ExactDiscreteLaw> = data
        .laws()
        .iter()
        .map(|law| {
            let u = law.probabilities();
            let k = u.iter().filter(|p| **p > 0.0).count() as f64;
            let counts: Vec<f64> = u
                .iter()
                .map(|&p| {
                    if p > 0.0 {
                        let w = p * (1.0 + k * c) - c;
                        assert!(w >= 0.0, "cell {p} is below the update floor");
                        moved = moved.max((w - p).abs());
                        w
                    } else {
                        0.0
                    }
                })
                .collect();
            let mean = posterior_point::dirichlet_supported(
                &counts,
                PosteriorRequest::IndependentNormal { scale: c },
                DirichletNamespace::TwoStepTemporal,
                &ctx(),
            )
            .unwrap_or_else(|err| panic!("the published Dirichlet mean refused: {err:?}"));
            for (m, p) in mean.iter().zip(u) {
                assert!((m - p).abs() < 1e-12, "{m} vs {p}");
            }
            ExactDiscreteLaw::try_new(
                law.population(),
                law.regime(),
                law.interventions().to_vec(),
                law.axes().to_vec(),
                mean,
                law.snapshot_identity(),
                law.tolerance(),
            )
            .unwrap()
        })
        .collect();
    assert!(moved > 1e-8, "the update must be nontrivial: {moved}");
    let updated = ExactTransportData::try_new(updated_laws, data.max_support_rows()).unwrap();
    for (a1, a2) in [(0_u8, 0_u8), (0, 1), (1, 0), (1, 1)] {
        let seq = sequence(f64::from(a1), f64::from(a2));
        let report = StudyBuilder::temporal_transport_sequence(
            &spec(),
            antecedent::SequenceEndpoints { sequence: &seq, source: "source", target: "target" },
            antecedent::EvidenceSearch { catalog: catalog(), budget: BUDGET },
            updated.clone(),
            ExactEvaluationLimits::default(),
            &ctx(),
        )
        .expect("prepared")
        .estimate(&ctx())
        .expect("estimate");
        let expected = truth(&target_scm(), [a1, a2]);
        // The update is exact to rounding, so the sequence functional agrees to 1e-9.
        assert!((report.mean - expected).abs() < 1e-9, "{a1}{a2}: {} vs {expected}", report.mean);
    }
}
