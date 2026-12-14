//! Compiled measured observations, policy evaluation, and law-graph refresh.
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(not(test), no_main)]

use antecedent::analysis::law_plan::{
    CompiledLawPlan, LawPlan, LawPlanNode, LawPlanOperation, NodeRecalcStatus,
};
use antecedent::analysis::nowcast::{
    LatentSeries, NowcastDeclaration, NowcastScope, NowcastTarget, ObservedSeries,
    StateSpaceDeclaration, StructureRow, TargetTerm, WindowKind,
};
use antecedent::analysis::observation_query::{
    JointMeasuredObservationPlan, JointMeasuredObservationRequest,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    MeasuredIndicator, MechanismDeclaration, MechanismOriginKind, ObservedSlot, QuantityRole,
    ScientificQuantity, SlotProvenance, SlotValue,
};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_model::compose::{Domain, TabularRow};

#[cfg(not(test))]
use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
#[cfg(not(test))]
use antecedent::analysis::observational_policy::{
    CompiledObservationalPolicy, ObservationalPolicyRequest, ObservationalPolicySpecWire,
    compile_observational_policy,
};
#[cfg(not(test))]
use antecedent_core::CausalRng;
#[cfg(not(test))]
use antecedent_kernels::{sigmoid, standard_normal};

fn level(levels: &[(String, f64)], name: &str) -> f64 {
    levels.iter().find(|(l, _)| l == name).map(|(_, p)| *p).unwrap()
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

fn construct_model(ctx: &ExecutionContext) -> PreparedMechanismComposition {
    StudyBuilder::mechanism_composition(
        request_of(vec![
            table_input("C", &[], &[(&[], [0.9, 0.1])]),
            table_input("Y", &["C"], &[(&["0"], [0.9, 0.1]), (&["1"], [0.3, 0.7])]),
        ]),
        ctx,
    )
    .unwrap()
}

fn representation() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "assay".into(), version: 1 }
}

fn assay_model(population: &str) -> MeasurementModel {
    MeasurementModel {
        model_id: "assay-validation".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "test_result".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "category".into(),
        },
        construct: MeasurementVariable {
            id: "C".into(),
            kind: MeasurementKind::LatentScientific,
            units: "category".into(),
        },
        binding: MeasurementBinding {
            population_id: population.into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.9,
                specificity: 0.8,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: representation(),
        evidence: ParameterEvidence::Declared { declarer: "lab".into() },
    }
}

fn measured(model: Option<MeasurementModel>, recorded: &str) -> ObservedSlot {
    ObservedSlot {
        variable_id: "C".into(),
        level: recorded.into(),
        provenance: SlotProvenance::Recorded,
        value: SlotValue::Measured(MeasuredIndicator {
            indicator_id: "test_result".into(),
            kind: MeasurementKind::NoisyMisclassified,
            model,
            positive_level: Some("1".into()),
            representation: representation(),
        }),
    }
}

fn measured_observation(ctx: &ExecutionContext, sensitivity: f64, omit_dependence: bool) {
    let prepared = construct_model(ctx);
    let first = measured(Some(assay_model("pop")), "1");
    let mut second_model = assay_model("pop");
    second_model.model_id = "assay-validation-2".into();
    second_model.indicator.id = "test_result_2".into();
    if let MeasurementParameters::Binary { rates, .. } = &mut second_model.parameters {
        rates[0].sensitivity = sensitivity;
    }
    let mut second = measured(Some(second_model), "1");
    if let SlotValue::Measured(indicator) = &mut second.value {
        indicator.indicator_id = "test_result_2".into();
    }
    let mut request = JointMeasuredObservationRequest {
        outcome: "Y".into(),
        conditioning: vec![second, first],
        interventions: Vec::new(),
        dependence: "conditionally_independent_given_construct".into(),
    };
    let plan = prepared.compile_joint_measured_observation(&request).unwrap();
    let claim = JointMeasuredObservationPlan::execute(&plan, ctx).unwrap();
    let positive_when_absent = 0.9 * 0.2 * 0.2;
    let positive_when_present = 0.1 * 0.9 * sensitivity;
    let expected = (0.1 * positive_when_absent + 0.7 * positive_when_present)
        / (positive_when_absent + positive_when_present);
    assert!((level(&claim.conditional_levels().unwrap(), "1") - expected).abs() < 1e-12);
    if omit_dependence {
        request.dependence.clear();
        let refusal = prepared.compile_joint_measured_observation(&request).err().unwrap();
        assert_eq!(refusal.code(), "invalid_argument");
        assert_eq!(
            refusal.details(),
            [antecedent_core::reason_details::observation_query::INVALID_DECLARATION,]
        );
    }
}

fn observed(name: &str, latent: &str, value: f64) -> ObservedSeries {
    ObservedSeries {
        name: name.into(),
        latent: latent.into(),
        kind: WindowKind::EndOfWindow,
        length: 1,
        stride: 1,
        offset: 0,
        allow_incomplete_trailing: false,
        variance: 1.0,
        values: vec![Some(value)],
    }
}

fn target(name: &str, terms: &[(&str, f64)]) -> NowcastTarget {
    NowcastTarget::Weighted {
        name: name.into(),
        terms: terms
            .iter()
            .map(|(latent, weight)| TargetTerm {
                latent: (*latent).into(),
                period: 0,
                weight: *weight,
            })
            .collect(),
    }
}

fn declaration(value: f64) -> NowcastDeclaration {
    NowcastDeclaration {
        model: StateSpaceDeclaration {
            n_states: 2,
            n_shocks: 2,
            transition: vec![1.0, 0.0, 0.0, 1.0],
            disturbance_loading: vec![1.0, 0.0, 0.0, 1.0],
            state_cov: vec![1.0, 0.0, 0.0, 1.0],
            initial_mean: vec![0.0, 0.0],
            initial_cov: vec![1.0, 0.0, 0.0, 1.0],
            state_input: vec![],
        },
        clock: 1,
        latent: vec![LatentSeries::selecting("a", 2, 0), LatentSeries::selecting("b", 2, 1)],
        observed: vec![observed("oa", "a", value), observed("ob", "b", 3.0)],
        targets: vec![
            target("total", &[("a", 1.0), ("b", 1.0)]),
            target("a", &[("a", 1.0)]),
            target("b", &[("b", 1.0)]),
        ],
        scope: NowcastScope {
            population: "population".into(),
            regime: "regime".into(),
            units: "units".into(),
            intervention: "none".into(),
            evidence: vec![],
        },
        smooth: false,
        reconciliation: None,
    }
}

fn law_plan(value: f64) -> LawPlan {
    LawPlan {
        nodes: vec![
            LawPlanNode {
                id: "forecast".into(),
                operation: LawPlanOperation::Nowcast { declaration: Box::new(declaration(value)) },
            },
            LawPlanNode {
                id: "independent".into(),
                operation: LawPlanOperation::Nowcast { declaration: Box::new(declaration(1.0)) },
            },
            LawPlanNode {
                id: "sum".into(),
                operation: LawPlanOperation::Aggregate {
                    input: "forecast".into(),
                    rows: vec![StructureRow::sum_of("a_plus_b", &["a", "b"])],
                },
            },
        ],
        output: "sum".into(),
    }
}

fn aggregate_refresh(ctx: &ExecutionContext, replacement: f64) {
    let initial = law_plan(1.0).compile(ctx).unwrap();
    let first = CompiledLawPlan::execute(&initial, ctx).unwrap();
    let unchanged = CompiledLawPlan::recalculate(&initial, &first, ctx).unwrap();
    assert!(
        unchanged.recalculation().unwrap().iter().all(|n| n.status == NodeRecalcStatus::Reused)
    );

    let changed = law_plan(replacement).compile(ctx).unwrap();
    let refreshed = CompiledLawPlan::recalculate(&changed, &first, ctx).unwrap();
    let [forecast, independent, sum] = refreshed.recalculation().unwrap() else {
        panic!("one receipt row per law-plan node");
    };
    assert!(matches!(&forecast.status, NodeRecalcStatus::Recomputed { origin, via: None, .. }
        if origin == "forecast"));
    assert_eq!(independent.status, NodeRecalcStatus::Reused);
    assert!(matches!(&sum.status, NodeRecalcStatus::Recomputed { origin, via: Some(via), .. }
        if origin == "forecast" && via == "forecast"));
    let clean = CompiledLawPlan::execute(&changed, ctx).unwrap();
    assert_eq!(refreshed.output().law().content_digest(), clean.output().law().content_digest());
    let mean = refreshed.output().law().law().mean().unwrap();
    assert!((mean[0] - (replacement + 3.0) / 2.0).abs() < 1e-12);
    let original = first.output().law().law().mean().unwrap();
    assert!((original[0] - 2.0).abs() < 1e-12);
}

#[cfg(not(test))]
fn policy_request(spec: ObservationalPolicySpecWire) -> ObservationalPolicyRequest {
    let mut rng = CausalRng::from_seed(6);
    let (mut outcome, mut treatment, mut z, mut policy) = (vec![], vec![], vec![], vec![]);
    for _ in 0..1200 {
        let zi = standard_normal(&mut rng);
        let a = f64::from(u8::from(rng.next_f64() < sigmoid(zi)));
        outcome.push(1.0 + zi + 1.5 * zi * a + 0.5 * standard_normal(&mut rng));
        treatment.push(a);
        policy.push(f64::from(u8::from(zi > 0.0)));
        z.push(zi);
    }
    let mut spec = spec;
    if spec.evaluation.as_deref() == Some("prespecified") {
        spec.policy_actions = Some(policy);
    }
    ObservationalPolicyRequest {
        outcome,
        treatment,
        adjustment: vec![AdjustmentColumn { name: "z".into(), values: z }],
        spec,
    }
}

#[cfg(not(test))]
fn policy_spec(evaluation: &str) -> ObservationalPolicySpecWire {
    ObservationalPolicySpecWire {
        support: Some(vec![0.0, 1.0]),
        objective: Some("maximize".into()),
        evaluation: Some(evaluation.into()),
        policy_origin: Some("prespecified".into()),
        evaluation_fraction: Some(0.4),
        seed: 2,
        ..ObservationalPolicySpecWire::default()
    }
}

#[cfg(not(test))]
fn observational_policy(different_seed: bool, perturbation: f64) {
    let mut request = policy_request(policy_spec("held_out"));
    request.outcome[0] += perturbation;
    let ctx = ExecutionContext::production(request.spec.seed, 1);
    let plan = compile_observational_policy(request, &ctx).unwrap();
    if different_seed {
        let other = ExecutionContext::production(3, 1);
        assert!(CompiledObservationalPolicy::execute(&plan, &other).is_err());
    } else {
        let report = CompiledObservationalPolicy::execute(&plan, &ctx).unwrap();
        assert_eq!(report.calibration, "not_measured");
    }
}

#[test]
fn joint_measured_observation_requires_an_explicit_dependence_premise() {
    measured_observation(&ExecutionContext::for_tests(1), 0.7, true);
}

#[test]
fn law_plan_refresh_recomputes_the_changed_forecast_and_its_aggregate_only() {
    aggregate_refresh(&ExecutionContext::for_tests(1), 1.5);
}

#[cfg(not(test))]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let &[lane, value, ..] = data else { return };
    let fraction = f64::from(value) / 255.0;
    let ctx = ExecutionContext::production(1, 1);
    match lane % 3 {
        0 => measured_observation(&ctx, 0.65 + 0.3 * fraction, lane & 4 != 0),
        1 => aggregate_refresh(&ctx, 1.125 + fraction),
        _ => observational_policy(lane & 4 != 0, fraction - 0.5),
    }
});
