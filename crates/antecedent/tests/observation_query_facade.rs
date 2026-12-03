//! Facade integration of observation-conditioned queries: conditioning and
//! intervention computed from one declared causal model and kept distinct in
//! identity and value, the refusals a smuggled intervention, a measured value
//! used as the construct and an unreachable level owe, and an artifact an
//! independent consumer replays.
//!
//! Hand-computed oracle (all binary, levels "0" / "1"):
//!   Z ~ Bernoulli(0.5); P(S=1 | Z) = 0.2, 0.8; P(Y=1 | S, Z) = 0.1, 0.5, 0.3, 0.9
//!   keyed (S=0,Z=0), (0,1), (1,0), (1,1)
//!   P(Y=1 | S=1) = 0.78, P(Y=1 | do(S=1)) = 0.6, P(S=1) = 0.5
//!   P(Y=1 | S=0) = 0.18, P(Y=1 | do(S=0)) = 0.3
//! Measured construct (prevalence 0.1, P(Y=1 | C) = 0.1, 0.7, sensitivity 0.9,
//! specificity 0.8):
//!   P(C=1 | M=1) = 1/3, P(Y=1 | M=1) = 0.3, P(Y=1 | C=1) = 0.7.

use antecedent::analysis::fitted_dependent_measurement::FittedDependentMeasurementRequest;
use antecedent::analysis::observation_query::{
    ContinuousAssignments, DependentMeasuredObservationRequest, DependentMeasurementWire,
    ObservationRequest, ParameterRedrawRequest, RedrawPrior, consume_observation_query_artifact,
    retain_counts,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, ObservationOperation, ObservedSlot, QuantityRole,
    ScientificQuantity, SlotProvenance, SlotValue,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::{Domain, TabularRow};

const TOL: f64 = 1e-12;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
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
            parents: parents.iter().map(|p| quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Declared,
            artifact_id: format!("declared:{variable}"),
            evidence_id: format!("assumed:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|(config, p)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|(parent, l)| ((*parent).to_owned(), (*l).to_owned()))
                        .collect(),
                    probabilities: vec![("0".to_owned(), p[0]), ("1".to_owned(), p[1])],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|p| ((*p).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn request_of(mechanisms: Vec<MechanismInput>) -> MechanismCompositionRequest {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: true,
    }
}

fn confounded() -> PreparedMechanismComposition {
    StudyBuilder::mechanism_composition(
        request_of(vec![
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
        ]),
        &ctx(),
    )
    .unwrap()
}

fn construct_model() -> PreparedMechanismComposition {
    StudyBuilder::mechanism_composition(
        request_of(vec![
            table_input("C", &[], &[(&[], [0.9, 0.1])]),
            table_input("Y", &["C"], &[(&["0"], [0.9, 0.1]), (&["1"], [0.3, 0.7])]),
        ]),
        &ctx(),
    )
    .unwrap()
}

fn direct(variable: &str, level: &str) -> ObservedSlot {
    ObservedSlot {
        variable_id: variable.into(),
        level: level.into(),
        provenance: SlotProvenance::Recorded,
        value: SlotValue::Direct,
    }
}

/// The new fitted dependent-indicator compiler's posterior-mean plug-in probability is checked
/// against a hand-computed binary construct calculation; the source test also binds posterior draws
/// and independent artifact replay. This row is unearned until the scientific-record runner
/// executes it.
#[test]
fn fitted_joint_error_table_propagates_labelled_count_uncertainty() {
    let prepared = construct_model();
    let observation = DependentMeasuredObservationRequest {
        outcome: "Y".into(),
        observed: Vec::new(),
        measured: vec![pair("assay_a", "1"), pair("assay_b", "1")],
        interventions: Vec::new(),
        error_law: DependentMeasurementWire {
            construct: "C".into(),
            population_id: "pop".into(),
            regime_id: "observational".into(),
            evidence_id: "labelled-joint-validation".into(),
            indicator_ids: vec!["assay_a".into(), "assay_b".into()],
            indicator_levels: vec![vec!["0".into(), "1".into()], vec!["0".into(), "1".into()]],
            construct_levels: vec!["0".into(), "1".into()],
            probability_bits: Vec::new(),
        },
    };
    let request = FittedDependentMeasurementRequest {
        observation,
        counts: vec![70, 10, 10, 10, 5, 5, 5, 85],
        prior_alpha: 1.0,
        draws: 16,
        seed: 91,
    };
    let plan = prepared
        .compile_fitted_dependent_measurement(request.clone())
        .expect("fitted measurement compiler");
    assert_eq!(plan.plan_view().route().as_str(), "FittedDependentMeasuredObservation");
    let report = plan.execute(&ctx()).expect("posterior measurement draws");
    let construct_posterior = (0.1 * 86.0) / (0.9 * 11.0 + 0.1 * 86.0);
    near(report.plug_in[1], 0.1 * (1.0 - construct_posterior) + 0.7 * construct_posterior);
    assert_eq!(report.posterior_draws.len(), 16);
    assert!(report.posterior_draws.iter().all(|row| row.len() == 2));
    assert_eq!(report.calibration, "not_measured");
    let interval = report.nominal_interval("1", 0.95).expect("uncalibrated posterior interval");
    assert!(interval.lower < interval.upper);
    assert_eq!(interval.calibration, "not_measured");
    let artifact = plan.export(&report, &ctx()).expect("fitted artifact");
    assert_eq!(
        plan.consume(&artifact, plan.lowered().identity(), &ctx()).expect("fitted replay"),
        report
    );
    let mut changed = request;
    changed.counts[7] += 1;
    let other =
        prepared.compile_fitted_dependent_measurement(changed).expect("changed validation counts");
    assert_ne!(plan.lowered().identity(), other.lowered().identity());
}

fn pair(variable: &str, level: &str) -> (String, String) {
    (variable.to_owned(), level.to_owned())
}

// -------------------------------------------------- continuous evidence and redraw

fn confounded_counts() -> Vec<antecedent::analysis::observation_query::RetainedMechanismWire> {
    let count = |a: u64, b: u64| vec![("0".to_owned(), a), ("1".to_owned(), b)];
    let config = |pairs: &[(&str, &str)]| {
        pairs.iter().map(|(p, l)| ((*p).to_owned(), (*l).to_owned())).collect::<Vec<_>>()
    };
    vec![
        retain_counts("Z", vec![(vec![], count(100, 100))]),
        retain_counts(
            "S",
            vec![(config(&[("Z", "0")]), count(160, 40)), (config(&[("Z", "1")]), count(40, 160))],
        ),
        retain_counts(
            "Y",
            vec![
                (config(&[("S", "0"), ("Z", "0")]), count(45, 5)),
                (config(&[("S", "0"), ("Z", "1")]), count(25, 25)),
                (config(&[("S", "1"), ("Z", "0")]), count(35, 15)),
                (config(&[("S", "1"), ("Z", "1")]), count(5, 45)),
            ],
        ),
    ]
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the rank is a rounded non-negative position inside the sorted draws"
)]
fn quantile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn dirichlet_table_redraw_agrees_with_the_count_fitted_posterior_and_labels_its_spread() {
    antecedent::evidence_unit!("capability", "structural.fitted_dependent_measured_observation");
    use antecedent_estimate::count_fitted_posterior::{
        CountFittedModel, CountNode, NodeTable, PosteriorQuery,
    };
    let prepared = confounded();
    let draws = 8000;
    let claim = prepared
        .observe_with_parameter_uncertainty(
            &ParameterRedrawRequest {
                request: ObservationRequest {
                    operation: ObservationOperation::Conditioning,
                    outcome: "Y".into(),
                    conditioning: vec![direct("S", "1")],
                    interventions: Vec::new(),
                    continuous: ContinuousAssignments::default(),
                },
                retained: confounded_counts(),
                prior: RedrawPrior::default(),
                draws,
                seed: 17,
            },
            &ctx(),
        )
        .unwrap();
    assert_eq!(claim.operation(), "parameter_redraw");
    let aligned = claim.parameter_draws().unwrap();
    assert_eq!(aligned.quantities, ["probability:0", "probability:1"]);
    assert_eq!(aligned.draws, draws as usize);
    assert_eq!(aligned.values.len(), 2 * draws as usize);
    assert_eq!(aligned.reading, "uncalibrated_spread");
    // The point value is the declared tables' own: P(Y=1 | S=1) = 0.78.
    near(aligned.point[1], 0.78);
    // One draw produced both levels, so every row is one distribution.
    for row in aligned.values.chunks(2) {
        assert!((row[0] + row[1] - 1.0).abs() < 1e-12);
    }

    // Against the count-fitted posterior of the estimator on the same counts and prior.
    let node = |cardinality: usize, parents: Vec<usize>, counts: Vec<u64>| CountNode {
        cardinality,
        parents,
        table: NodeTable::Counts(counts),
    };
    let model = CountFittedModel::new(
        vec![
            node(2, vec![], vec![100, 100]),
            node(2, vec![0], vec![160, 40, 40, 160]),
            node(2, vec![1, 0], vec![45, 5, 25, 25, 35, 15, 5, 45]),
        ],
        200,
    )
    .unwrap();
    let query = PosteriorQuery { target: 2, level: 1, evidence: vec![(1, 1)] };
    let reference = model.posterior_interval(&query, 0.90, 1.0, 8000, 3).unwrap();
    let mut column = aligned.column(1);
    column.sort_by(f64::total_cmp);
    assert!((quantile(&column, 0.05) - reference.lower).abs() < 0.02);
    assert!((quantile(&column, 0.95) - reference.upper).abs() < 0.02);
    let (mean, spread) = aligned.spread(1);
    assert!((mean - reference.point).abs() < 0.01, "{mean} vs {}", reference.point);
    assert!(spread > 0.0 && spread.is_finite());

    // Independent Beta quadrature integrates the conditional probability on
    // each table realization; a ratio of posterior-mean tables is a different
    // target. No product sampler or graph evaluator supplies these moments.
    let independent: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/composition/dirichlet_conditioning/expected.json"
    ))
    .unwrap();
    let expected = &independent["outputs"]["condition_s1"];
    let expected_mean = expected["mean"].as_f64().unwrap();
    let expected_sd = expected["sd"].as_f64().unwrap();
    let budget = &independent["product_check"];
    assert_eq!(budget["conditioning_draws"], draws);
    assert_eq!(budget["conditioning_seed"], 17);
    let mean_bound =
        budget["mean_standard_errors"].as_f64().unwrap() * expected_sd / f64::from(draws).sqrt();
    assert!((mean - expected_mean).abs() < mean_bound, "{mean} vs {expected_mean}");
    assert!(
        (spread / expected_sd - 1.0).abs() < budget["relative_sd_tolerance"].as_f64().unwrap(),
        "{spread} vs {expected_sd}"
    );

    // The same draws as the repo's distribution artifact, jointly aligned.
    let distribution = claim.distribution().unwrap();
    assert_eq!(distribution.alignment_identity().unwrap(), aligned.alignment_identity);

    // The unqualified interval of a declared model stays refused; the parameter interval of
    // the redrawn quantity is reported with its calibration annotation.
    assert!(claim.interval().is_err());
    let interval = claim
        .parameter_interval("probability:1", "aligned_draw_equal_tail_exchangeable_rank", 200)
        .unwrap();
    let (lower, upper) = interval.bounds.expect("the draw construction reports its bounds");
    assert!(lower <= upper);

    // Same seed, same draws; the claim replays from its artifact.
    let again = prepared
        .observe_with_parameter_uncertainty(
            &ParameterRedrawRequest {
                request: ObservationRequest {
                    operation: ObservationOperation::Conditioning,
                    outcome: "Y".into(),
                    conditioning: vec![direct("S", "1")],
                    interventions: Vec::new(),
                    continuous: ContinuousAssignments::default(),
                },
                retained: confounded_counts(),
                prior: RedrawPrior::default(),
                draws,
                seed: 17,
            },
            &ctx(),
        )
        .unwrap();
    assert_eq!(again.identity(), claim.identity());
    assert_eq!(again.result(), claim.result());
    let bytes = claim.export().unwrap();
    assert!(consume_observation_query_artifact(&bytes, Some(claim.identity()), &ctx()).is_ok());
}
