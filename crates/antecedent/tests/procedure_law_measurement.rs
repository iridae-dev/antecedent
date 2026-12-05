//! Exact procedure laws and repeated-measures design effects.
//!
//! A follow-up look after two delayed assignments to one arm is Bin(2, 0.4),
//! so two successes have probability 0.16. A resource cap at the first look
//! stops on one atom of mass 1 before any outcome. Two UCB1 pulls leave one
//! unit on each arm, and both succeeding has probability 0.4 * 0.6. A unit
//! mean of four compound-symmetric measurements has variance
//! `2 * (1 + 3 * 0.3) / 4 = 0.95` and design effect `1.9`. An AR(1) mean of
//! three measurements has variance `5.5 / 9`, and its GLS variance is
//! `1.5 / 2.5 = 0.6`. A cluster mean is `0.5 + 1.5 / 5 = 0.8` with design
//! effect `2`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::adaptive_procedure_declaration::AdaptiveProcedure;
use antecedent::analysis::adaptive_procedure_report::{
    RepeatedMeasuresProcedure, RepeatedMeasuresReportBody, RepeatedMeasuresReportRequest,
};
use antecedent::inference::adaptive_inference::{
    AnalysisEstimator, AssignmentRule, ExposureModel, FinalAnalysis, FinalSelection,
    OutcomeObservation, OutcomeStructure, ProcedureDeclaration, RepeatedMeasuresDeclaration,
    StoppingRule, UnitAssignment, UnitSummary, WithinUnitCorrelation,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn declare_law(
    assignment: AssignmentRule,
    enrolment: Vec<u32>,
    observation: OutcomeObservation,
    stopping: StoppingRule,
) -> AdaptiveProcedure {
    AdaptiveProcedure::declare(ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        observation: Some(observation),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(stopping),
        selection: Some(FinalSelection::NoSelection),
    })
    .expect("the declaration names every element")
}

fn law_values(ctx: &ExecutionContext) -> Vec<f64> {
    let follow_up = declare_law(
        AssignmentRule::Fixed { probabilities: vec![1.0, 0.0] },
        vec![2, 0],
        OutcomeObservation::delayed(1),
        StoppingRule::NoStopping,
    )
    .law(&[0.4, 0.5], ctx)
    .unwrap();
    let two_successes: f64 = follow_up
        .law
        .atoms
        .iter()
        .filter(|atom| atom.cell_counts(0).0 == 2)
        .map(|atom| atom.probability)
        .sum();
    let revealed = f64::from(follow_up.law.atoms[0].cell_units(0));

    let stopped = declare_law(
        AssignmentRule::Fixed { probabilities: vec![0.5, 0.5] },
        vec![2, 2],
        OutcomeObservation::delayed(1),
        StoppingRule::ResourceCap { max_units: 2 },
    )
    .law(&[0.4, 0.5], ctx)
    .unwrap();
    let atom = &stopped.law.atoms[0];
    let unseen: f64 = atom.observed.iter().map(|count| f64::from(*count)).sum();

    let ucb = declare_law(
        AssignmentRule::UpperConfidenceBound { exploration: 2.0 },
        vec![1, 1],
        OutcomeObservation::COMPLETE,
        StoppingRule::NoStopping,
    )
    .law(&[0.4, 0.6], ctx)
    .unwrap();
    let both: f64 = ucb
        .law
        .atoms
        .iter()
        .filter(|atom| atom.cell_counts(0).0 == 1 && atom.cell_counts(1).0 == 1)
        .map(|atom| atom.probability)
        .sum();
    let first = &ucb.law.atoms[0];
    vec![
        two_successes,
        revealed,
        atom.probability,
        f64::from(atom.enrolled),
        unseen,
        both,
        f64::from(first.cell_units(0)),
        f64::from(first.cell_units(1)),
    ]
}

fn repeated(
    measurements: u32,
    variance: f64,
    correlation: WithinUnitCorrelation,
    summary: UnitSummary,
) -> RepeatedMeasuresDeclaration {
    RepeatedMeasuresDeclaration {
        arms: 2,
        assignment: Some(UnitAssignment::Fixed { probabilities: vec![0.5, 0.5] }),
        enrolment: Some(vec![10]),
        lag_looks: 0,
        structure: Some(OutcomeStructure::RepeatedMeasures {
            measurements,
            variance,
            correlation: Some(correlation),
        }),
        analysis: Some(FinalAnalysis {
            estimator: AnalysisEstimator::ClusterRobust { summary },
            plus: 1,
            minus: 0,
        }),
        stopping: Some(StoppingRule::NoStopping),
    }
}

fn closed_form(declaration: RepeatedMeasuresDeclaration, ctx: &ExecutionContext) -> [f64; 4] {
    let report = RepeatedMeasuresProcedure::declare(declaration)
        .expect("the declaration names every element")
        .report(&RepeatedMeasuresReportRequest::ClosedForm { arm_means: vec![0.0, 2.0] }, ctx)
        .unwrap();
    let RepeatedMeasuresReportBody::ClosedForm {
        marginal_variance,
        unit_summary_variance,
        design_effect,
        contrast_value,
        ..
    } = report.body
    else {
        panic!("the closed-form request returns the closed forms");
    };
    [marginal_variance, unit_summary_variance, design_effect, contrast_value]
}

fn design_values(ctx: &ExecutionContext) -> Vec<f64> {
    let compound = closed_form(
        repeated(4, 2.0, WithinUnitCorrelation::CompoundSymmetric { rho: 0.3 }, UnitSummary::Mean),
        ctx,
    );
    let autoregressive = closed_form(
        repeated(3, 1.0, WithinUnitCorrelation::Autoregressive { rho: 0.5 }, UnitSummary::Mean),
        ctx,
    );
    let generalized = closed_form(
        repeated(3, 1.0, WithinUnitCorrelation::Autoregressive { rho: 0.5 }, UnitSummary::Gls),
        ctx,
    );
    let cluster = closed_form(
        RepeatedMeasuresDeclaration {
            arms: 2,
            assignment: Some(UnitAssignment::Fixed { probabilities: vec![0.5, 0.5] }),
            enrolment: Some(vec![10]),
            lag_looks: 0,
            structure: Some(OutcomeStructure::Hierarchical {
                members: 5,
                between_variance: Some(0.5),
                within_variance: Some(1.5),
            }),
            analysis: Some(FinalAnalysis {
                estimator: AnalysisEstimator::ClusterRobust { summary: UnitSummary::Mean },
                plus: 1,
                minus: 0,
            }),
            stopping: Some(StoppingRule::NoStopping),
        },
        ctx,
    );
    vec![
        compound[1],
        compound[2],
        compound[0],
        compound[3],
        autoregressive[1],
        generalized[1],
        cluster[1],
        cluster[2],
        cluster[0],
    ]
}

fn score(
    test: &'static str,
    product: &'static str,
    unit: &'static str,
    query: &'static str,
    got: &[f64],
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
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
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    let values = got.to_vec();
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

#[doc = "antecedent-measurement-group 2145 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_procedure_law adaptive_inference.procedure_law.values.1 cov.procedure_law.not_applicable.frequentist.none.l95.terminal_law_matches_the_hand_probabilities.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn terminal_law_matches_the_hand_probabilities() {
    let got = law_values(&ExecutionContext::for_tests(3));
    let want = [0.16, 2.0, 1.0, 2.0, 0.0, 0.24, 1.0, 1.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    score(
        "terminal_law_matches_the_hand_probabilities",
        "adaptive_inference.procedure_law.values.1",
        "propagation_chain.adaptive_procedure_law",
        "ProcedureLaw",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2146 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.adaptive_repeated_measures adaptive_inference.procedure_repeated_measures.values.1 cov.repeated_measures_design.not_applicable.frequentist.none.l95.design_effects_match_the_hand_variances.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn design_effects_match_the_hand_variances() {
    let got = design_values(&ExecutionContext::for_tests(3));
    let want = [0.95, 1.9, 2.0, 2.0, 5.5 / 9.0, 0.6, 0.8, 2.0, 2.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    score(
        "design_effects_match_the_hand_variances",
        "adaptive_inference.procedure_repeated_measures.values.1",
        "propagation_chain.adaptive_repeated_measures",
        "RepeatedMeasuresDesign",
        &got,
    );
}
