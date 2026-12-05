// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::events::{
    EventError, EventWindow, MarkPrototype, MarkedHistory, MarkedParameters, PreparedMarkedDraw,
};
use antecedent::analysis::fitted_dependent_measurement::{
    CompiledFittedDependentMeasurement, FittedDependentMeasurementError,
    FittedDependentMeasurementRequest,
};
use antecedent::analysis::observation_query::{
    DependentMeasuredObservationRequest, DependentMeasurementWire,
};
use antecedent::error::CausalError;
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource, Study,
    StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::{Domain, TabularRow};

pub fn context() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

pub fn is_marked_cancellation(error: &EventError) -> bool {
    matches!(error, EventError::Compiler(CausalError::Cancelled { stage: "event process" }))
}

pub fn is_measurement_cancellation(error: &FittedDependentMeasurementError) -> bool {
    matches!(
        error,
        FittedDependentMeasurementError::Observation(refusal)
            if refusal.code() == antecedent_core::reason_code!("cancelled_no_claim")
    )
}

pub fn marked_draw(
    ctx: &ExecutionContext,
    baseline: f64,
    paths: usize,
    max_events: usize,
    seed: u64,
) -> Result<PreparedMarkedDraw, EventError> {
    let history = MarkedHistory {
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 1.0 },
        left: vec![],
        events: vec![],
        prototypes: vec![MarkPrototype { source: vec![1.0], target: vec![1.0], mass: 1.0 }],
    };
    Study::prepare_marked_draw(
        history,
        MarkedParameters { baseline: vec![baseline], excitation: vec![0.2], decay: vec![1.0] },
        EventWindow { start: 1.0, end: 2.0 },
        paths,
        max_events,
        seed,
        ctx,
    )
}

fn quantity(variable: &str, role: QuantityRole) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role,
        units: "category".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn table(output: ScientificQuantity, parent: Option<ScientificQuantity>) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    let parents: Vec<_> = parent.into_iter().collect();
    let parent_domains: Vec<_> = parents
        .iter()
        .map(|parent| (parent.variable_id.clone(), Domain::Levels(levels.clone())))
        .collect();
    let probabilities: &[[f64; 2]] =
        if parents.is_empty() { &[[0.9, 0.1]] } else { &[[0.9, 0.1], [0.3, 0.7]] };
    let rows = probabilities
        .iter()
        .enumerate()
        .map(|(index, row)| TabularRow {
            parent_levels: parents
                .iter()
                .map(|parent| (parent.variable_id.clone(), levels[index].clone()))
                .collect(),
            probabilities: levels.iter().cloned().zip(row.iter().copied()).collect(),
        })
        .collect();
    MechanismInput {
        declaration: MechanismDeclaration {
            artifact_id: format!("declared:{}", output.variable_id),
            evidence_id: format!("assumed:{}", output.variable_id),
            conditioning_variable_ids: parents.iter().map(|p| p.variable_id.clone()).collect(),
            output,
            parents,
            origin: MechanismOriginKind::Declared,
            latent_causes: vec![],
        },
        source: MechanismSource::DeclaredTable { levels: levels.clone(), rows },
        output_support: Domain::Levels(levels),
        parent_domains,
        uncertainty: None,
        latent_loadings: vec![],
    }
}

pub fn fitted_measurement(
    ctx: &ExecutionContext,
    counts: Vec<u64>,
    draws: u32,
    prior_alpha: f64,
    seed: u64,
) -> Result<CompiledFittedDependentMeasurement, FittedDependentMeasurementError> {
    let construct = quantity("C", QuantityRole::Covariate);
    let outcome = quantity("Y", QuantityRole::Outcome);
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![table(construct.clone(), None), table(outcome, Some(construct))],
        edges: vec![("C".into(), "Y".into())],
        admissions: vec![],
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: true,
    };
    let prepared = StudyBuilder::mechanism_composition(request, ctx).expect("fixed binary model");
    let levels = || vec!["0".into(), "1".into()];
    prepared.compile_fitted_dependent_measurement(FittedDependentMeasurementRequest {
        observation: DependentMeasuredObservationRequest {
            outcome: "Y".into(),
            observed: vec![],
            measured: vec![("assay_a".into(), "1".into()), ("assay_b".into(), "1".into())],
            interventions: vec![],
            error_law: DependentMeasurementWire {
                construct: "C".into(),
                population_id: "pop".into(),
                regime_id: "observational".into(),
                evidence_id: "labelled-joint-validation".into(),
                indicator_ids: vec!["assay_a".into(), "assay_b".into()],
                indicator_levels: vec![levels(), levels()],
                construct_levels: levels(),
                probability_bits: vec![],
            },
        },
        counts,
        prior_alpha,
        draws,
        seed,
    })
}
