//! Fixed observation-query checks.
//!
//! The screening posterior is 2/13 after one positive and 0.0081/0.010575 after
//! two. Moving 0.2 to 0.8 needs a Bayes factor of 16, and the binary signal
//! reaches 0.5 in two readings. On the confounded tables, P(Y=1 | S=1) is 0.78
//! and P(Y=1 | do(S=1)) is 0.6.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::observation_evidence::{
    required_bayes_factor, required_observations_binary_signal, required_observations_conjugate,
};
use antecedent::analysis::observation_posterior::{
    FiniteBayesInput, conjugate_posterior, finite_posterior,
};
use antecedent::analysis::observation_query::Direction;
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    InferenceBasis, MechanismDeclaration, MechanismOriginKind, ObservedSlot, QuantityRole,
    ScientificQuantity, SlotProvenance, SlotValue,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::{Domain, TabularRow};

use common::calibration::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const TOLERANCE: f64 = 1e-12;

fn near(got: f64, want: f64) -> bool {
    (got - want).abs() <= TOLERANCE
}

fn screening() -> FiniteBayesInput {
    FiniteBayesInput {
        hypotheses: vec!["ill".into(), "well".into()],
        prior: vec![0.01, 0.99],
        observation_levels: vec!["neg".into(), "pos".into()],
        likelihood: vec![0.1, 0.9, 0.95, 0.05],
    }
}

fn posterior_of(observations: &[&str]) -> (f64, f64, f64) {
    let claim = finite_posterior(
        &screening(),
        &observations.iter().map(|level| (*level).to_owned()).collect::<Vec<_>>(),
        InferenceBasis::DeclaredModel,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let posterior = claim.posterior().unwrap();
    let ill = posterior.iter().find(|(name, _)| name == "ill").unwrap().1;
    let well = posterior.iter().find(|(name, _)| name == "well").unwrap().1;
    (ill, well, claim.evidence_probability().unwrap())
}

fn construction(unit: &str, query: &str) -> Construction {
    Construction {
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
    }
}

fn scope(rows: u64) -> ScopeFacts {
    ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    }
}

fn score(
    unit: &'static str,
    product: &'static str,
    query: &'static str,
    test: &'static str,
    dgp: &'static str,
    label: &'static str,
    rows: u64,
    target: &'static str,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = construction(unit, query);
    let rows = scope(rows);
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(&construction, rows, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture(target);
}

#[doc = "antecedent-calibration-group 2038 once"]
#[doc = "antecedent-calibration-assay capability:observation_query.posterior_update observation_query.posterior_update.exact.1 cov.observation_posterior.not_applicable.frequentist.none.l95.screening_posterior_matches_the_hand_update.v2_validation_not_applicable.hand_bayes"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn screening_posterior_matches_the_hand_update() {
    score(
        "observation_query.posterior_update",
        "observation_query.posterior_update.exact.1",
        "ObservationPosterior",
        "screening_posterior_matches_the_hand_update",
        "screening_test",
        "hand_bayes",
        2,
        "within_1e-12_of_the_hand_posterior",
        || {
            let (ill, well, evidence) = posterior_of(&["pos"]);
            let (two_ill, two_well, two_evidence) = posterior_of(&["pos", "pos"]);
            let (none_ill, _, none_evidence) = posterior_of(&[]);
            let (order_a, _, evidence_a) = posterior_of(&["pos", "neg", "pos"]);
            let (order_b, _, evidence_b) = posterior_of(&["neg", "pos", "pos"]);
            let conjugate = conjugate_posterior(
                1.0,
                1.0,
                7,
                3,
                InferenceBasis::DeclaredModel,
                &ExecutionContext::for_tests(1),
            )
            .unwrap()
            .conjugate_posterior()
            .unwrap();
            let ill_mass = 0.01 * 0.9 * 0.9 * 0.1;
            let well_mass = 0.99 * 0.05 * 0.05 * 0.95;
            let passed = near(ill, 2.0 / 13.0)
                && near(well, 11.0 / 13.0)
                && near(evidence, 0.0585)
                && near(two_ill, 0.0081 / 0.010_575)
                && near(two_well, 1.0 - 0.0081 / 0.010_575)
                && near(two_evidence, 0.010_575)
                && near(none_ill, 0.01)
                && near(none_evidence, 1.0)
                && near(order_a, order_b)
                && near(evidence_a, evidence_b)
                && near(order_a, ill_mass / (ill_mass + well_mass))
                && near(conjugate.0, 8.0)
                && near(conjugate.1, 4.0)
                && near(conjugate.2, 2.0 / 3.0);
            (
                vec![
                    ill,
                    well,
                    evidence,
                    two_ill,
                    two_well,
                    two_evidence,
                    none_ill,
                    none_evidence,
                    order_a,
                    order_b,
                    evidence_a,
                    evidence_b,
                    conjugate.0,
                    conjugate.1,
                    conjugate.2,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-calibration-group 2039 once"]
#[doc = "antecedent-calibration-assay capability:observation_query.evidence_requirement observation_query.evidence_requirement.exact.1 cov.observation_evidence.not_applicable.frequentist.none.l95.evidence_counts_match_the_closed_form.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn evidence_counts_match_the_closed_form() {
    score(
        "observation_query.evidence_requirement",
        "observation_query.evidence_requirement.exact.1",
        "ObservationEvidence",
        "evidence_counts_match_the_closed_form",
        "declared_signal",
        "closed_form",
        1,
        "within_1e-12_of_the_hand_counts",
        || {
            let ctx = ExecutionContext::for_tests(1);
            let raised = required_bayes_factor(0.2, 0.8, Direction::Raise, &ctx).unwrap();
            let lowered = required_bayes_factor(0.8, 0.2, Direction::Lower, &ctx).unwrap();
            let satisfied = required_bayes_factor(0.8, 0.5, Direction::Raise, &ctx).unwrap();
            let two = required_observations_binary_signal(
                0.01,
                0.5,
                Direction::Raise,
                0.9,
                0.05,
                100,
                InferenceBasis::DeclaredModel,
                &ctx,
            )
            .unwrap()
            .required_observations()
            .unwrap();
            let one = required_observations_binary_signal(
                0.5,
                0.9,
                Direction::Raise,
                0.9,
                0.1,
                100,
                InferenceBasis::DeclaredModel,
                &ctx,
            )
            .unwrap()
            .required_observations()
            .unwrap();
            let successes = required_observations_conjugate(
                1.0,
                1.0,
                0.9,
                Direction::Raise,
                1000,
                InferenceBasis::DeclaredModel,
                &ctx,
            )
            .unwrap()
            .required_observations()
            .unwrap();
            let failures = required_observations_conjugate(
                1.0,
                1.0,
                0.1,
                Direction::Lower,
                1000,
                InferenceBasis::DeclaredModel,
                &ctx,
            )
            .unwrap()
            .required_observations()
            .unwrap();
            let strong = required_observations_conjugate(
                3.0,
                1.0,
                0.95,
                Direction::Raise,
                1000,
                InferenceBasis::DeclaredModel,
                &ctx,
            )
            .unwrap()
            .required_observations()
            .unwrap();
            let passed = near(raised.required_factor().unwrap(), 16.0)
                && near(lowered.required_factor().unwrap(), 1.0 / 16.0)
                && near(satisfied.required_factor().unwrap(), 1.0)
                && two.0 == 2
                && near(two.1, (324.0 / 99.0) / (1.0 + 324.0 / 99.0))
                && one.0 == 1
                && near(one.1, 0.9)
                && successes.0 == 8
                && near(successes.1, 0.9)
                && failures.0 == 8
                && near(failures.1, 0.1)
                && strong.0 == 16;
            (
                vec![
                    raised.required_factor().unwrap(),
                    lowered.required_factor().unwrap(),
                    satisfied.required_factor().unwrap(),
                    two.0 as f64,
                    two.1,
                    one.0 as f64,
                    one.1,
                    successes.0 as f64,
                    successes.1,
                    failures.0 as f64,
                    failures.1,
                    strong.0 as f64,
                ],
                passed,
            )
        },
    );
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: match variable {
            "S" => QuantityRole::Treatment,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: "category".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn table_input(variable: &str, parents: &[&str], rows: &[(&[&str], [f64; 2])]) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: parents.iter().map(|parent| quantity(parent)).collect(),
            conditioning_variable_ids: parents.iter().map(|parent| (*parent).to_owned()).collect(),
            origin: MechanismOriginKind::Declared,
            artifact_id: format!("declared:{variable}"),
            evidence_id: format!("assumed:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|(config, probability)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|(parent, level)| ((*parent).to_owned(), (*level).to_owned()))
                        .collect(),
                    probabilities: vec![
                        ("0".to_owned(), probability[0]),
                        ("1".to_owned(), probability[1]),
                    ],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|parent| ((*parent).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn confounded() -> PreparedMechanismComposition {
    let mechanisms = vec![
        table_input("Z", &[], &[(&[], [0.5, 0.5])]),
        table_input("S", &["Z"], &[(&["0"], [0.8, 0.2]), (&["1"], [0.2, 0.8])]),
        table_input(
            "Y",
            &["S", "Z"],
            &[
                (&["0", "0"], [0.9, 0.1]),
                (&["0", "1"], [0.5, 0.5]),
                (&["1", "0"], [0.7, 0.3]),
                (&["1", "1"], [0.1, 0.9]),
            ],
        ),
    ];
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: true,
        },
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn recorded(variable: &str, level: &str) -> ObservedSlot {
    ObservedSlot {
        variable_id: variable.into(),
        level: level.into(),
        provenance: SlotProvenance::Recorded,
        value: SlotValue::Direct,
    }
}

fn outcome(levels: &[(String, f64)]) -> f64 {
    levels.iter().find(|(name, _)| name == "1").unwrap().1
}

#[doc = "antecedent-calibration-group 2040 once"]
#[doc = "antecedent-calibration-assay capability:observation_query.finite_law_conditioning observation_query.finite_law_conditioning.exact.1 cov.observation_conditioning.not_applicable.frequentist.none.l95.confounded_pair_matches_the_hand_enumeration.v2_validation_not_applicable.hand_enumeration"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn confounded_pair_matches_the_hand_enumeration() {
    score(
        "observation_query.finite_law_conditioning",
        "observation_query.finite_law_conditioning.exact.1",
        "ObservationConditioning",
        "confounded_pair_matches_the_hand_enumeration",
        "confounded_binary_tables",
        "hand_enumeration",
        8,
        "within_1e-12_of_the_hand_enumeration",
        || {
            let prepared = confounded();
            let ctx = ExecutionContext::for_tests(1);
            let treated = prepared.condition_on("Y", &[recorded("S", "1")], &ctx).unwrap();
            let control = prepared.condition_on("Y", &[recorded("S", "0")], &ctx).unwrap();
            let intervened = prepared.intervene_on("Y", &[("S".into(), "1".into())], &ctx).unwrap();
            let control_do = prepared.intervene_on("Y", &[("S".into(), "0".into())], &ctx).unwrap();
            let paired = prepared
                .condition_versus_intervene("Y", &[("S".into(), "1".into())], &ctx)
                .unwrap();
            let (conditional, interventional, difference) = paired.paired().unwrap();
            let treated_outcome = outcome(&treated.conditional_levels().unwrap());
            let control_outcome = outcome(&control.conditional_levels().unwrap());
            let intervened_outcome = outcome(&intervened.interventional_levels().unwrap());
            let control_do_outcome = outcome(&control_do.interventional_levels().unwrap());
            let conditional_outcome = outcome(&conditional);
            let interventional_outcome = outcome(&interventional);
            let passed = near(treated_outcome, 0.78)
                && near(treated.evidence_probability().unwrap(), 0.5)
                && near(control_outcome, 0.18)
                && near(intervened_outcome, 0.6)
                && near(control_do_outcome, 0.3)
                && near(conditional_outcome, 0.78)
                && near(interventional_outcome, 0.6)
                && near(difference, 0.18);
            (
                vec![
                    treated_outcome,
                    treated.evidence_probability().unwrap(),
                    control_outcome,
                    intervened_outcome,
                    control_do_outcome,
                    conditional_outcome,
                    interventional_outcome,
                    difference,
                ],
                passed,
            )
        },
    );
}
