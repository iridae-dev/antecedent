//! Conditional ADMG transport against the enumerated target law.
//!
//! `X -> Y -> W` with `X <-> Y`, and the target's `W` mechanism selected.
//! `P*(y | do(x), w)` is the target joint under `do(x)`, normalized at `w`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

#[path = "../../antecedent-estimate/tests/common/admg_conditional_scm.rs"]
mod admg_conditional_scm;

use admg_conditional_scm::{Scm, query, request};
use antecedent::StudyBuilder;
use antecedent_core::ExecutionContext;
use antecedent_expr::ExactEvaluationLimits;
use antecedent_identify::{
    ADMG_CONDITIONAL_DEFAULT_LIMITS, ConditionalTransportDecision,
    decide_admg_conditional_transport,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const LEVELS: [usize; 4] = [0b000, 0b001, 0b100, 0b101];

fn model() -> Scm {
    Scm {
        n: 3,
        directed: vec![(0, 1), (1, 2)],
        bidirected: vec![(0, 1)],
        selected: vec![2],
        params: 1,
        target_zero: Vec::new(),
    }
}

#[doc = "antecedent-measurement-group 2105 once"]
#[doc = "antecedent-measurement-assay capability:structural.admg_conditional_transport transport.admg_conditional.values.1 cov.admg_conditional.not_applicable.frequentist.none.l95.admg_conditional_matches_the_enumerated_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn admg_conditional_matches_the_enumerated_law() {
    let unit = "structural.admg_conditional_transport";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "admg_conditional_matches_the_enumerated_law",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("transport.admg_conditional.values.1");
    let ctx = ExecutionContext::for_tests(5);
    let model = model();
    let (catalog, data) = model.catalog_and_laws();
    let ConditionalTransportDecision::Identified(bound) = decide_admg_conditional_transport(
        &model.diagram(),
        &query(&[1], &[0], &[2]),
        &catalog,
        ADMG_CONDITIONAL_DEFAULT_LIMITS,
        &ctx,
    )
    .expect("identified") else {
        panic!("the conditional query identifies");
    };
    let result = StudyBuilder::admg_conditional_transport(
        model.diagram(),
        *bound,
        ADMG_CONDITIONAL_DEFAULT_LIMITS,
        data,
        LEVELS.iter().map(|level| request(&[0], &[2], *level)).collect(),
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .expect("prepared")
    .estimate(&ctx)
    .expect("estimate");
    let mut values = Vec::new();
    let mut matched = result.distributions().len() == LEVELS.len();
    for (distribution, level) in result.distributions().iter().zip(LEVELS) {
        let truth = model.truth(&[1], &[0], &[2], level).expect("positive mass");
        matched &= distribution.probabilities.len() == truth.len()
            && distribution
                .probabilities
                .iter()
                .zip(&truth)
                .all(|(got, want)| (got - want).abs() < 1e-12);
        values.extend(distribution.probabilities.iter().copied());
    }
    assert!(matched, "{values:?}");
    tally.bind_validation(
        &Construction {
            query: "AdmgConditional".into(),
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
        },
        ScopeFacts {
            row_count: 8,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
