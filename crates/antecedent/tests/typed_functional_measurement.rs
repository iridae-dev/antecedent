//! Two source-fixed decision publishers.
//!
//! A finite law puts mass 1/4 at 0 and 3/4 at 2, so the expectation is 3/2,
//! the variance is 3/4, P(Y >= 1) is 3/4 and the median is 2. On the joint
//! rows (0, 2) and (2, 0) the product utility is 0 and the constant utility is 1.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::claim_decision_programs::{
    ContractSource, compile_contract_decision, compile_decision_functional,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    StructuralPolicy, Tail, UtilityExpr,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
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
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn law(columns: &[ScientificQuantity], rows: &[&[f64]]) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "structure".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration".into(),
            causal_contract_id: "checked".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows.len(), columns.len()],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        rows.iter().flat_map(|row| row.iter().copied()).collect(),
    )
    .unwrap()
}

fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
    DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
}

fn contract(actions: Vec<DecisionAction>) -> DecisionContract {
    DecisionContract {
        actions,
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

#[doc = "antecedent-measurement-group 2134 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_functional_value decision_functionals.1 cov.functional.not_applicable.frequentist.none.l95.functionals_match_the_finite_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn functionals_match_the_finite_law() {
    let y = quantity("y");
    let rows: [&[f64]; 4] = [&[0.0], &[2.0], &[2.0], &[2.0]];
    let declared = law(std::slice::from_ref(&y), &rows);
    let contract = contract(vec![
        action("Y", vec![y.clone()], UtilityExpr::Input(0)),
        action("Z", vec![y], UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0))),
    ]);
    let ctx = ExecutionContext::for_tests(7);
    let value = |functional: DecisionFunctional| {
        compile_decision_functional(contract.clone(), "Y", functional, declared.clone(), &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap()
            .value
    };
    let got = vec![
        value(DecisionFunctional::Expectation),
        value(DecisionFunctional::Variance),
        value(DecisionFunctional::Probability { threshold: 1.0, tail: Tail::Upper }),
        value(DecisionFunctional::Quantile { p: 0.5 }),
    ];
    let want = [1.5, 0.75, 0.75, 2.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    score(
        "propagation_chain.decision_functional_value",
        "functionals_match_the_finite_law",
        "decision_functionals.1",
        "Functional",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2135 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.contract_law_decision decision_contract.1 cov.contract.not_applicable.frequentist.none.l95.contract_utilities_match_the_joint_rows.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn contract_utilities_match_the_joint_rows() {
    let x = quantity("x");
    let y = quantity("y");
    let k = ScientificQuantity {
        variable_id: "k".into(),
        regime_id: "do(t=0)".into(),
        ..quantity("k")
    };
    let declared = law(&[x.clone(), y.clone(), k.clone()], &[&[0.0, 2.0, 5.0], &[2.0, 0.0, 5.0]]);
    let contract = contract(vec![
        action(
            "A",
            vec![x.clone(), y],
            UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
        ),
        action(
            "B",
            vec![k],
            UtilityExpr::sum(
                UtilityExpr::Const(1.0),
                UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
            ),
        ),
        action("X", vec![x], UtilityExpr::Input(0)),
    ]);
    let ctx = ExecutionContext::for_tests(7);
    let decided = compile_contract_decision(contract, ContractSource::Law(declared), &ctx)
        .unwrap()
        .execute(&ctx)
        .unwrap();
    let got: Vec<f64> = decided.actions.iter().map(|action| action.expected_utility).collect();
    let want = [0.0, 1.0, 1.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    score(
        "propagation_chain.contract_law_decision",
        "contract_utilities_match_the_joint_rows",
        "decision_contract.1",
        "Contract",
        &got,
    );
}
