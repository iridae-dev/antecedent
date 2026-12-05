//! Two-step temporal transport against the enumerated target means.
//!
//! The source and target differ at the initial state and at the step-2
//! covariate. Each sequence mean is the target structural model with those
//! two actions set.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod estimate_common;

use antecedent::StudyBuilder;
use antecedent_core::{ExecutionContext, SearchLimits};
use antecedent_expr::ExactEvaluationLimits;
use estimate_common::temporal_fixture::{
    catalog, laws, sequence, source_scm, spec, target_scm, truth,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const SEQUENCES: [(f64, f64); 2] = [(1.0, 0.0), (0.0, 1.0)];

#[doc = "antecedent-measurement-group 2108 once"]
#[doc = "antecedent-measurement-assay capability:structural.two_step_temporal_estimate transport.two_step_temporal.values.1 cov.two_step_temporal.not_applicable.frequentist.none.l95.two_step_matches_the_enumerated_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn two_step_matches_the_enumerated_means() {
    let unit = "structural.two_step_temporal_estimate";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "two_step_matches_the_enumerated_means",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("transport.two_step_temporal.values.1");
    let ctx = ExecutionContext::for_tests(3);
    let data = laws(&source_scm(), &target_scm(), &[]);
    let mut values = Vec::new();
    for (first, second) in SEQUENCES {
        let report = StudyBuilder::temporal_transport_sequence(
            &spec(),
            antecedent::SequenceEndpoints {
                sequence: &sequence(first, second),
                source: "source",
                target: "target",
            },
            antecedent::EvidenceSearch {
                catalog: catalog(),
                budget: SearchLimits { operations: 100_000, depth: 256 },
            },
            data.clone(),
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .expect("prepared")
        .estimate(&ctx)
        .expect("estimate");
        values.push(report.mean);
    }
    let expected = [truth(&target_scm(), [1, 0]), truth(&target_scm(), [0, 1])];
    let matched = values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12);
    assert!(matched, "{values:?} vs {expected:?}");
    tally.bind_validation(
        &Construction {
            query: "TwoStepTemporal".into(),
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
            row_count: 64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
