//! Prepared lifecycle, refresh and independent artifact consumption of a
//! mixed-source proof-search formula.
//!
//! The fixture is the confounded front-door graph `X -> Z -> Y`, `X <-> Y`: an
//! observational study measures `{X, Z}` and a trial of `do(Z)` measures
//! `{X, Y}`. Every law is enumerated from one structural model.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod common;
#[path = "../../antecedent-estimate/tests/common/mixed_fixture.rs"]
mod mixed_fixture;

use antecedent::{PreparedMixedSource, StudyBuilder};
use antecedent_core::{EvidenceCatalog, ExecutionContext};
use antecedent_expr::{ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::{
    MIXED_SOURCE_DEFAULT_LIMITS, MixedSourceDecision, bind_mixed_source_catalog,
    decide_mixed_source,
};
use common::z_scm::risk_of;
use mixed_fixture::{X, Y, Z, build, frontdoor_scm, graph, query, request, study};

fn graph_x() -> antecedent_graph::Admg {
    graph(3, &[(0, 1), (1, 2)], &[(0, 2)])
}

fn evidence() -> (EvidenceCatalog, ExactTransportData) {
    build(&frontdoor_scm(), &[study("observational", &[], &[X, Z]), study("trial", &[Z], &[X, Y])])
}

fn prepare(
    catalog: &EvidenceCatalog,
    data: ExactTransportData,
    requests: Vec<antecedent_expr::Assignment>,
) -> PreparedMixedSource {
    let ctx = ExecutionContext::for_tests(7);
    let MixedSourceDecision::Identified { derivation, .. } =
        decide_mixed_source(&graph_x(), &query(Y, X), catalog, MIXED_SOURCE_DEFAULT_LIMITS, &ctx)
            .unwrap()
    else {
        panic!("the complementary catalog identifies");
    };
    let functional = bind_mixed_source_catalog(&graph_x(), &derivation, catalog).unwrap();
    StudyBuilder::mixed_source(
        graph_x(),
        functional,
        MIXED_SOURCE_DEFAULT_LIMITS,
        data,
        requests,
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap()
}

fn truth(x: u8) -> f64 {
    frontdoor_scm().risk(&[(X, x)], Y)
}

#[test]
fn estimate_runs_the_retained_plan_after_builder_disposal() {
    antecedent::evidence_unit!("capability", "structural.mixed_source_point");
    let prepared = {
        let (catalog, data) = evidence();
        prepare(&catalog, data, vec![request(X, false), request(X, true)])
    };
    assert_eq!(prepared.plans().len(), 2);
    let result = prepared.estimate(&ExecutionContext::for_tests(1)).unwrap();
    for x in [0u8, 1] {
        let point = risk_of(&result.distributions()[usize::from(x)]);
        assert!((point - truth(x)).abs() < 1e-12, "do(X={x}): {point} vs {}", truth(x));
    }
}
