//! Fixed observation-query checks.
//!
//! The screening posterior is 2/13 after one positive and 0.0081/0.010575 after
//! two. Moving 0.2 to 0.8 needs a Bayes factor of 16, and the binary signal
//! reaches 0.5 in two readings. On the confounded tables, P(Y=1 | S=1) is 0.78
//! and P(Y=1 | do(S=1)) is 0.6.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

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

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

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

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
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

#[doc = "antecedent-measurement-group 2038 once"]
#[doc = "antecedent-measurement-assay capability:structural.observation_posterior_update observation_query.posterior_update.exact.1 cov.observation_posterior.not_applicable.frequentist.none.l95.screening_posterior_matches_the_hand_update.v2_validation_not_applicable.hand_bayes"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn screening_posterior_matches_the_hand_update() {
    score(
        "structural.observation_posterior_update",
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

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2039 once"]
#[doc = "antecedent-measurement-assay capability:structural.observation_evidence_requirement observation_query.evidence_requirement.exact.1 cov.observation_evidence.not_applicable.frequentist.none.l95.evidence_counts_match_the_closed_form.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn evidence_counts_match_the_closed_form() {
    score(
        "structural.observation_evidence_requirement",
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

#[doc = "antecedent-measurement-group 2040 once"]
#[doc = "antecedent-measurement-assay capability:structural.declared_observation observation_query.finite_law_conditioning.exact.1 cov.observation_conditioning.not_applicable.frequentist.none.l95.confounded_pair_matches_the_hand_enumeration.v2_validation_not_applicable.hand_enumeration"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn confounded_pair_matches_the_hand_enumeration() {
    score(
        "structural.declared_observation",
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

// ---------------------------------------------------------------------------------------------
// Whole-method coverage of the posterior interval of a count-fitted finite table model: fit every
// conditional from a sample (Dirichlet posterior per parent configuration), condition on the
// evidence by exact enumeration, and score the equal-tailed posterior quantiles of
// `P(Y = 1 | evidence)` against the value under the true tables.
//
// * `confounded_signal`: a common cause `Z` of `S` and `Y` with `S -> Y`, evidence `S = 1`, so
//   `P(Y | S)` and `P(Y | do(S))` differ.
// * `measured_signal`: the same model with a measured signal `M` of `S` with known sensitivity
//   0.90 and specificity 0.85 (a declared node), evidence `M = 1`.
// ---------------------------------------------------------------------------------------------

const COUNT_FITTED_DRAWS: u32 = 2000;
const COUNT_FITTED_PRIOR: f64 = 1.0;
const COUNT_FITTED_SENSITIVITY: f64 = 0.90;
const COUNT_FITTED_SPECIFICITY: f64 = 0.85;

/// True tables: `P(Z=1)`, `P(S=1 | Z)`, `P(Y=1 | Z, S)` indexed `z * 2 + s`.
const COUNT_TRUTH_Z: f64 = 0.4;
const COUNT_TRUTH_S_GIVEN_Z: [f64; 2] = [0.25, 0.7];
const COUNT_TRUTH_Y_GIVEN_ZS: [f64; 4] = [0.15, 0.4, 0.45, 0.8];

fn count_fitted_signal() -> antecedent_estimate::count_fitted_posterior::CountNode {
    use antecedent_estimate::count_fitted_posterior::{CountNode, NodeTable};
    CountNode {
        cardinality: 2,
        parents: vec![1],
        table: NodeTable::Declared(vec![
            COUNT_FITTED_SPECIFICITY,
            1.0 - COUNT_FITTED_SPECIFICITY,
            1.0 - COUNT_FITTED_SENSITIVITY,
            COUNT_FITTED_SENSITIVITY,
        ]),
    }
}

fn count_fitted_query(signal: bool) -> antecedent_estimate::count_fitted_posterior::PosteriorQuery {
    antecedent_estimate::count_fitted_posterior::PosteriorQuery {
        target: 2,
        level: 1,
        evidence: vec![if signal { (3, 1) } else { (1, 1) }],
    }
}

/// The value under the true tables, from the same enumeration with declared nodes.
fn count_fitted_true_value(signal: bool) -> f64 {
    use antecedent_estimate::count_fitted_posterior::{CountFittedModel, CountNode, NodeTable};
    let row = |p: f64| [1.0 - p, p];
    let mut nodes = vec![
        CountNode {
            cardinality: 2,
            parents: vec![],
            table: NodeTable::Declared(row(COUNT_TRUTH_Z).to_vec()),
        },
        CountNode {
            cardinality: 2,
            parents: vec![0],
            table: NodeTable::Declared(
                COUNT_TRUTH_S_GIVEN_Z.iter().flat_map(|&p| row(p)).collect(),
            ),
        },
        CountNode {
            cardinality: 2,
            parents: vec![0, 1],
            table: NodeTable::Declared(
                COUNT_TRUTH_Y_GIVEN_ZS.iter().flat_map(|&p| row(p)).collect(),
            ),
        },
    ];
    if signal {
        nodes.push(count_fitted_signal());
    }
    CountFittedModel::new(nodes, 0)
        .expect("true model")
        .point(&count_fitted_query(signal), COUNT_FITTED_PRIOR)
        .expect("true value")
}

/// One sample of `n` rows run through the compiled count-fitted interval: the published
/// interval and the calibration basis the route reports it under. `None` when the route refuses.
fn count_fitted_replicate(
    signal: bool,
    level: f64,
    n: usize,
    seed: u64,
) -> Option<(f64, f64, antecedent_io_core::calibration::CalibrationBasisWire)> {
    use antecedent::Study;
    use antecedent::analysis::count_fitted_observation::{
        CountFittedNodeWire, CountFittedObservation,
    };
    let mut draw = common::measurement::uniform(seed, 0xC0F1);
    let (mut z, mut s, mut y) = (vec![0_u64; 2], vec![0_u64; 4], vec![0_u64; 8]);
    for _ in 0..n {
        let zi = usize::from(draw() < COUNT_TRUTH_Z);
        let si = usize::from(draw() < COUNT_TRUTH_S_GIVEN_Z[zi]);
        let yi = usize::from(draw() < COUNT_TRUTH_Y_GIVEN_ZS[zi * 2 + si]);
        z[zi] += 1;
        s[zi * 2 + si] += 1;
        y[(zi * 2 + si) * 2 + yi] += 1;
    }
    let levels = || vec!["0".to_owned(), "1".to_owned()];
    let fitted = |name: &str, parents: Vec<u32>, counts: Vec<u64>| CountFittedNodeWire {
        name: name.into(),
        levels: levels(),
        parents,
        counts: Some(counts),
        declared_bits: None,
    };
    let mut nodes =
        vec![fitted("Z", vec![], z), fitted("S", vec![0], s), fitted("Y", vec![0, 1], y)];
    if signal {
        nodes.push(CountFittedNodeWire {
            name: "M".into(),
            levels: levels(),
            parents: vec![1],
            counts: None,
            declared_bits: Some(
                [
                    COUNT_FITTED_SPECIFICITY,
                    1.0 - COUNT_FITTED_SPECIFICITY,
                    1.0 - COUNT_FITTED_SENSITIVITY,
                    COUNT_FITTED_SENSITIVITY,
                ]
                .iter()
                .map(|p| p.to_bits())
                .collect(),
            ),
        });
    }
    let evidence = [if signal { ("M", "1") } else { ("S", "1") }]
        .map(|(node, level)| (node.to_owned(), level.to_owned()));
    let observation =
        CountFittedObservation::new(nodes, n as u64, "Y", "1", &evidence, Some(seed)).ok()?;
    let observation = observation.with_draws(COUNT_FITTED_DRAWS).ok()?;
    let run = Study::compile_count_fitted_interval(observation, level)
        .ok()?
        .execute(&ExecutionContext::for_tests(seed))
        .ok()?;
    let scalar = run.measured.report().scalars.first()?;
    Some((scalar.lower, scalar.upper, scalar.calibration.basis.clone()?))
}

/// The posterior interval of the count-fitted observation query at `level`, scored against the
/// true tables' value.
fn measure_count_fitted(test: &'static str, dgp: &'static str, signal: bool, level: f64) {
    let unit = "structural.count_fitted_interval";
    let n = common::measurement::grid_n(300);
    let truth = count_fitted_true_value(signal);
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "posterior_quantile" }, level)
            .measures("capability", unit)
            .for_product(
                "observation_query.calibrated_probability.count_fitted_posterior_interval.1",
            );
    let runs = common::measurement::map_replicates(common::measurement::n_sim(), |rep| {
        count_fitted_replicate(signal, level, n, common::measurement::grid_seed(0x5b_0000 + rep))
    });
    for run in runs {
        let Some((lower, upper, basis)) = run else {
            tally.skip();
            continue;
        };
        let key = basis.key;
        tally.bind_validation(
            &Construction {
                query: key.query,
                graph_class: key.graph_class,
                structure: key.structure,
                modality: key.modality,
                inference: key.inference,
                estimator: key.estimator,
                interval_method: key.interval_method,
                se_kind: key.se_kind,
                dependence: key.dependence,
                posterior: key.posterior,
                functional: key.functional,
                identification: key.identification,
                reported_level: key.level,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: basis.scope.row_count,
                replicates_ok: basis.scope.replicates_ok,
                posterior_draws: basis.scope.posterior_draws,
                unidentified_mass: basis.scope.unidentified_mass,
            },
            if key.validation.is_empty() { "unknown" } else { &key.validation },
        );
        tally.record(Some((lower, upper)), truth);
    }
    tally.assert();
}

const CONFOUNDED_SIGNAL_DGP: &str =
    "common_cause_z_of_s_and_y_with_s_to_y_counts_fitted_dirichlet_posterior_evidence_s1";
const MEASURED_SIGNAL_DGP: &str =
    "common_cause_z_of_s_and_y_with_declared_measured_signal_se_090_sp_085_evidence_m1";

#[doc = "antecedent-measurement-group 2344 grid"]
#[doc = "antecedent-measurement-assay capability:structural.count_fitted_interval observation_query.calibrated_probability.count_fitted_posterior_interval.1 cov.observation_conditional_probability.not_applicable.bayesian.posterior_quantile.l90.count_fitted_confounded_signal_l90.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn count_fitted_confounded_signal_l90() {
    measure_count_fitted("count_fitted_confounded_signal_l90", CONFOUNDED_SIGNAL_DGP, false, 0.90);
}

#[doc = "antecedent-measurement-group 2345 grid"]
#[doc = "antecedent-measurement-assay capability:structural.count_fitted_interval observation_query.calibrated_probability.count_fitted_posterior_interval.1 cov.observation_conditional_probability.not_applicable.bayesian.posterior_quantile.l95.count_fitted_confounded_signal_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn count_fitted_confounded_signal_l95() {
    measure_count_fitted("count_fitted_confounded_signal_l95", CONFOUNDED_SIGNAL_DGP, false, 0.95);
}

#[doc = "antecedent-measurement-group 2346 grid"]
#[doc = "antecedent-measurement-assay capability:structural.count_fitted_interval observation_query.calibrated_probability.count_fitted_posterior_interval.1 cov.observation_conditional_probability.not_applicable.bayesian.posterior_quantile.l90.count_fitted_measured_signal_l90.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn count_fitted_measured_signal_l90() {
    measure_count_fitted("count_fitted_measured_signal_l90", MEASURED_SIGNAL_DGP, true, 0.90);
}

#[doc = "antecedent-measurement-group 2347 grid"]
#[doc = "antecedent-measurement-assay capability:structural.count_fitted_interval observation_query.calibrated_probability.count_fitted_posterior_interval.1 cov.observation_conditional_probability.not_applicable.bayesian.posterior_quantile.l95.count_fitted_measured_signal_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn count_fitted_measured_signal_l95() {
    measure_count_fitted("count_fitted_measured_signal_l95", MEASURED_SIGNAL_DGP, true, 0.95);
}
