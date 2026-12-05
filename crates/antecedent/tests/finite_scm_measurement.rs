//! Finite-SCM contrasts against the mechanism table.
//!
//! `M`'s table is indexed `u * 2 + x`. With `P(U_M) = [0.3, 0.4, 0.1, 0.2]`,
//! `P(M = 1 | X = 0) = 0.3` and `P(M = 1 | X = 1) = 0.6`. `Y` equals `M` with
//! probability `0.75` and `X` with probability `0.25`, so
//! `E[Y | do(X = x), M ~ do(X = s)] = 0.75 P(M = 1 | s) + 0.25 x`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::Study;
use antecedent::analysis::cross_world_execution::{
    ExogenousInference, ExogenousVariable, FactualUnit, FiniteExecutionRequest, FiniteQuantity,
    FiniteScm, FiniteVariable, FiniteWorld, NoiseCoupling, WorldRoute,
};
use antecedent_contract::RequestedReading;
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn mediation() -> FiniteScm {
    FiniteScm {
        population: "trial-population".to_owned(),
        history: "baseline-regime".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.5, 0.5] },
            ExogenousVariable { name: "u_m".to_owned(), pmf: vec![0.3, 0.4, 0.1, 0.2] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: vec![0.75, 0.25] },
        ],
        variables: vec![
            FiniteVariable {
                name: "x".to_owned(),
                levels: 2,
                parents: vec![],
                exogenous: 0,
                table: vec![0, 1],
            },
            FiniteVariable {
                name: "m".to_owned(),
                levels: 2,
                parents: vec![0],
                exogenous: 1,
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
            FiniteVariable {
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0, 1],
                exogenous: 2,
                table: vec![0, 1, 0, 1, 0, 0, 1, 1],
            },
        ],
    }
}

fn request(worlds: Vec<FiniteWorld>, plus: usize, minus: usize) -> FiniteExecutionRequest {
    let scm = mediation();
    FiniteExecutionRequest {
        evidence_history: scm.history.clone(),
        scm,
        units: vec![FactualUnit { unit: "cohort-mean".to_owned(), observed: vec![] }],
        worlds,
        quantity: FiniteQuantity::MeanContrast { plus: (plus, 2), minus: (minus, 2) },
        coupling: NoiseCoupling::SharedAbducedExogenous,
        exogenous: ExogenousInference::ExactEnumeration,
        target_population: None,
        reading: RequestedReading::Point,
    }
}

fn direct_worlds() -> Vec<FiniteWorld> {
    vec![
        FiniteWorld {
            name: "x1_with_m_of_x0".to_owned(),
            interventions: vec![(0, 1)],
            routes: vec![WorldRoute { parent: 1, child: 2, source: 1 }],
        },
        FiniteWorld { name: "x0".to_owned(), interventions: vec![(0, 0)], routes: vec![] },
    ]
}

fn indirect_worlds() -> Vec<FiniteWorld> {
    vec![
        FiniteWorld {
            name: "x0_with_m_of_x1".to_owned(),
            interventions: vec![(0, 0)],
            routes: vec![WorldRoute { parent: 1, child: 2, source: 1 }],
        },
        FiniteWorld { name: "x1".to_owned(), interventions: vec![(0, 1)], routes: vec![] },
        FiniteWorld { name: "x0".to_owned(), interventions: vec![(0, 0)], routes: vec![] },
    ]
}

/// `P(M = 1 | X = x)` from `table[u * 2 + x]` and the mediator's exogenous pmf.
fn mediator_probability(x: usize) -> f64 {
    let pmf = [0.3, 0.4, 0.1, 0.2];
    let table = [0u8, 0, 0, 1, 1, 0, 1, 1];
    pmf.iter().enumerate().filter(|(u, _)| table[u * 2 + x] == 1).map(|(_, p)| p).sum()
}

/// `0.75 P(M = 1 | source) + 0.25 * x`.
fn expected_mean(x: f64, source: usize) -> f64 {
    0.75 * mediator_probability(source) + 0.25 * x
}

fn finite_construction(unit: &str) -> Construction {
    Construction {
        query: "FiniteScm".into(),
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
    }
}

#[doc = "antecedent-measurement-group 2100 once"]
#[doc = "antecedent-measurement-assay capability:structural.cross_world_finite_execution cross_world_execution.finite_markovian_scm.values.1 cov.finite_scm.not_applicable.frequentist.none.l95.finite_scm_matches_the_mechanism_table.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn finite_scm_matches_the_mechanism_table() {
    let unit = "structural.cross_world_finite_execution";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "finite_scm_matches_the_mechanism_table",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("cross_world_execution.finite_markovian_scm.values.1");
    let ctx = ExecutionContext::for_tests(21);
    let direct =
        Study::compile_cross_world_execution((&request(direct_worlds(), 0, 1)).into(), &ctx)
            .expect("direct program")
            .seal(&ctx)
            .expect("direct seal");
    let indirect =
        Study::compile_cross_world_execution((&request(indirect_worlds(), 0, 2)).into(), &ctx)
            .expect("indirect program")
            .seal(&ctx)
            .expect("indirect seal");
    let values = vec![direct.result().value, indirect.result().value];
    let expected = [
        expected_mean(1.0, 0) - expected_mean(0.0, 0),
        expected_mean(0.0, 1) - expected_mean(0.0, 0),
    ];
    assert!(
        values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12),
        "{values:?} vs {expected:?}"
    );
    tally.bind_validation(
        &Construction {
            query: "FiniteScm".into(),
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
            row_count: 1,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

#[doc = "antecedent-measurement-group 2498 once"]
#[doc = "antecedent-measurement-assay capability:temporal.cross_world_finite_scm_resume cross_world_execution.finite_markovian_scm.values.1 cov.finite_scm.not_applicable.frequentist.none.l95.finite_scm_resume_matches_the_mechanism_table.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn finite_scm_resume_matches_the_mechanism_table() {
    let unit = "temporal.cross_world_finite_scm_resume";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "finite_scm_resume_matches_the_mechanism_table",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("cross_world_execution.finite_markovian_scm.values.1");
    let ctx = ExecutionContext::for_tests(22);
    let mut sealed =
        Study::compile_cross_world_execution((&request(direct_worlds(), 0, 1)).into(), &ctx)
            .expect("direct program")
            .seal(&ctx)
            .expect("direct seal");
    // An action-only change: the indirect contrast resumes on the verified abduction.
    let resumed = sealed.resume(&request(indirect_worlds(), 0, 2), &ctx).expect("resume");
    assert_eq!(resumed.work.abductions, 0, "the resume reuses the verified abduction");
    let values = vec![resumed.value];
    let expected = [expected_mean(0.0, 1) - expected_mean(0.0, 0)];
    assert!(
        values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12),
        "{values:?} vs {expected:?}"
    );
    tally.bind_validation(
        &finite_construction(unit),
        ScopeFacts {
            row_count: 1,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
