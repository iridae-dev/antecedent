//! Python bridge for decisions across a range of preferences, and for learning those
//! preferences from recorded choices.
//!
//! Python declares the value model, the actions, an optional measure over the preference set
//! and the recorded choices as JSON. The validation, the route, every verdict, the learning,
//! the accepted-preferences lifecycle, the artifacts and every refusal are Rust's: a refusal
//! comes back as the structured JSON of the underlying error, with its registered code and
//! detail. A malformed wire (a bridge fault, not a scientific refusal) raises a value error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod learning;

use antecedent::analysis::claim_decision_programs::ContractSource;
use antecedent::analysis::inverse_query::{DistributionArtifact, MeanSource};
use antecedent::analysis::native_claims::NativeDecisionSource;
use antecedent::analysis::preference_decision::{
    ActionInput, ActionKind, Attribute, BeliefRows, CertifiedPreferenceResult, CertifiedVerdict,
    HardConstraint, LinearRelation, MeasureOrigin, PreferenceAction, PreferenceArtifactError,
    PreferenceContract, PreferenceContractError, PreferenceDecisionArtifact,
    PreferenceDecisionResult, PreferenceEvaluation, PreferenceEvaluationOptions, PreferenceExpr,
    PreferenceMeasure, PreferenceParameter, PreferencePolicy, PreferenceRoute, PreferenceSet,
    PreferenceVerdict, RegionStatus, RelationOrigin, RelationSense, StructuralCertifiedResult,
    StructuralPolicy, StructuralPreferenceEvaluation, StructuralPreferenceResult,
    StructuralPreferenceVerdict, ValueModel, ValueRelation, experiment_arm_quantity,
    preference_route, source_requirement,
};
use antecedent::analysis::preference_decision::{
    ClassSampling, ClassSize, CompiledPreferenceDecision, CompiledPreferenceEvaluation,
    CompiledStructure, CrossStudyCovariance, DecisionContract, DecisionOutcome, MassEstimate,
    OutcomeDependence, PreferenceDecisionExecution, PreferenceJointLaw, PreferenceRouteError,
    SampledStructuralEvaluation, SampledStructuralVerdict, StructureIdentification,
    compile_contract_decision_across_prepared_studies,
    compile_preference_decision_across_prepared_studies,
};
use antecedent::analysis::preference_decision::{
    chain_joint_law, experiment_mean_source, joint_law_of_in,
};
use antecedent::analysis::propagation_chain::{PropagationChain, PropagationChainRecordWire};
use antecedent::analysis::tradeoff_decision_programs::{
    CompiledTradeoffDecision, CompiledTradeoffStructures, TerminalError, compile_tradeoff_decision,
    compile_tradeoff_structural_decision,
};
use antecedent::contract::ExternalRefusal;
use antecedent::design::decision_artifact::{
    contract_from_json_refusal_within, contract_to_json, mean_result_to_json, result_to_json,
    source_digest,
};
use antecedent::design::decision_contract::SourceRepresentation;
use antecedent::design::decision_eval::{DecisionResult, MeanEstimate};
use antecedent::design::decision_wire::{
    ConstraintWire, CriterionWire, kind_named, structural_name, structural_named,
};
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::planner::PlanView;
use antecedent::planner::lowered::CarrierDemand;
use antecedent::scientific::ScientificQuantity;
use antecedent::scientific::SemanticDigest;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::bridge::{check_declared_size, external_refusal_json};
use crate::decision_claims::supplied_claims;
use crate::distribution_api::PyJointDistributionArtifact;
use crate::program_claims_api::PyNativeResponseClaim;

/// The `kind` of the Python `ExportedArtifact` that a trade-off `Decision.export` creates.
const PREFERENCE_DECISION_KIND: &str = "preference_decision_v1";

/// `(result JSON, refusal JSON)`: exactly one is set.
type Reply = (Option<String>, Option<String>);

fn parse<T: DeserializeOwned>(text: &str, what: &str) -> PyResult<T> {
    check_declared_size(text, what)?;
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
        .map_err(|e| crate::value_err(format!("invalid {what}: {e}")))
}

fn refusal(value: &ExternalRefusal) -> String {
    external_refusal_json(value)
}

fn refusal_value(value: &ExternalRefusal) -> Value {
    serde_json::from_str(&external_refusal_json(value)).unwrap_or(Value::Null)
}

fn reply(outcome: Result<Value, String>) -> Reply {
    match outcome {
        Ok(value) => (Some(value.to_string()), None),
        Err(refused) => (None, Some(refused)),
    }
}

/// `CamelCase` variant name of a `Debug` rendering, as `snake_case`.
fn debug_kind(debug: &str) -> String {
    let name: String = debug.chars().take_while(char::is_ascii_alphanumeric).collect();
    let mut out = String::with_capacity(name.len() + 4);
    for (index, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if index > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Declaration wires.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ExprWire {
    Const(f64),
    Attribute(usize),
    Parameter(usize),
    Neg(Box<ExprWire>),
    Add(Box<ExprWire>, Box<ExprWire>),
    Sub(Box<ExprWire>, Box<ExprWire>),
    Mul(Box<ExprWire>, Box<ExprWire>),
    Min(Box<ExprWire>, Box<ExprWire>),
    Max(Box<ExprWire>, Box<ExprWire>),
    Exp(Box<ExprWire>),
    Ln(Box<ExprWire>),
}

impl From<ExprWire> for PreferenceExpr {
    fn from(wire: ExprWire) -> Self {
        let b = |e: Box<ExprWire>| Box::new(Self::from(*e));
        match wire {
            ExprWire::Const(v) => Self::Const(v),
            ExprWire::Attribute(k) => Self::Attribute(k),
            ExprWire::Parameter(j) => Self::Parameter(j),
            ExprWire::Neg(a) => Self::Neg(b(a)),
            ExprWire::Add(x, y) => Self::Add(b(x), b(y)),
            ExprWire::Sub(x, y) => Self::Sub(b(x), b(y)),
            ExprWire::Mul(x, y) => Self::Mul(b(x), b(y)),
            ExprWire::Min(x, y) => Self::Min(b(x), b(y)),
            ExprWire::Max(x, y) => Self::Max(b(x), b(y)),
            ExprWire::Exp(a) => Self::Exp(b(a)),
            ExprWire::Ln(a) => Self::Ln(b(a)),
        }
    }
}

impl From<&PreferenceExpr> for ExprWire {
    fn from(expr: &PreferenceExpr) -> Self {
        let b = |e: &PreferenceExpr| Box::new(Self::from(e));
        match expr {
            PreferenceExpr::Const(v) => Self::Const(*v),
            PreferenceExpr::Attribute(k) => Self::Attribute(*k),
            PreferenceExpr::Parameter(j) => Self::Parameter(*j),
            PreferenceExpr::Neg(a) => Self::Neg(b(a)),
            PreferenceExpr::Add(x, y) => Self::Add(b(x), b(y)),
            PreferenceExpr::Sub(x, y) => Self::Sub(b(x), b(y)),
            PreferenceExpr::Mul(x, y) => Self::Mul(b(x), b(y)),
            PreferenceExpr::Min(x, y) => Self::Min(b(x), b(y)),
            PreferenceExpr::Max(x, y) => Self::Max(b(x), b(y)),
            PreferenceExpr::Exp(a) => Self::Exp(b(a)),
            PreferenceExpr::Ln(a) => Self::Ln(b(a)),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AttributeWire {
    id: String,
    units: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ParameterWire {
    id: String,
    units: String,
    lower: f64,
    upper: f64,
    assumption: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SenseWire {
    AtLeast,
    AtMost,
    Equal,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RelationOriginWire {
    Declared,
    ShapeRule,
    Choice { record_id: String, rejected_option: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelationWire {
    id: String,
    terms: Vec<(usize, f64)>,
    sense: SenseWire,
    bound: f64,
    origin: RelationOriginWire,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelWire {
    attributes: Vec<AttributeWire>,
    parameters: Vec<ParameterWire>,
    relations: Vec<RelationWire>,
    /// Recorded choices under a value with shape parameters: a learned set holds them, and a
    /// decision on it must read them rather than the declared box.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    value_relations: Vec<ValueRelationWire>,
    value: ExprWire,
    utility_units: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BeliefRowsWire {
    rows: Vec<f64>,
    weights: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ValueRelationWire {
    id: String,
    origin: RelationOriginWire,
    chosen: BeliefRowsWire,
    rejected: BeliefRowsWire,
    tolerance: f64,
}

fn origin_from(w: RelationOriginWire) -> RelationOrigin {
    match w {
        RelationOriginWire::Declared => RelationOrigin::Declared,
        RelationOriginWire::ShapeRule => RelationOrigin::ShapeRule,
        RelationOriginWire::Choice { record_id, rejected_option } => {
            RelationOrigin::Choice { record_id, rejected_option }
        }
    }
}

fn origin_to(o: &RelationOrigin) -> RelationOriginWire {
    match o {
        RelationOrigin::Declared => RelationOriginWire::Declared,
        RelationOrigin::ShapeRule => RelationOriginWire::ShapeRule,
        RelationOrigin::Choice { record_id, rejected_option } => RelationOriginWire::Choice {
            record_id: record_id.clone(),
            rejected_option: rejected_option.clone(),
        },
    }
}

fn value_relation_from(w: ValueRelationWire) -> ValueRelation {
    ValueRelation {
        id: w.id,
        origin: origin_from(w.origin),
        chosen: BeliefRows { rows: w.chosen.rows, weights: w.chosen.weights },
        rejected: BeliefRows { rows: w.rejected.rows, weights: w.rejected.weights },
        tolerance: w.tolerance,
    }
}

fn value_relation_to(r: &ValueRelation) -> ValueRelationWire {
    ValueRelationWire {
        id: r.id.clone(),
        origin: origin_to(&r.origin),
        chosen: BeliefRowsWire { rows: r.chosen.rows.clone(), weights: r.chosen.weights.clone() },
        rejected: BeliefRowsWire {
            rows: r.rejected.rows.clone(),
            weights: r.rejected.weights.clone(),
        },
        tolerance: r.tolerance,
    }
}

fn attribute_from(w: AttributeWire) -> Attribute {
    Attribute { id: w.id, units: w.units }
}

fn attribute_to(a: &Attribute) -> AttributeWire {
    AttributeWire { id: a.id.clone(), units: a.units.clone() }
}

fn parameter_to(p: &PreferenceParameter) -> ParameterWire {
    ParameterWire {
        id: p.id.clone(),
        units: p.units.clone(),
        lower: p.lower,
        upper: p.upper,
        assumption: p.assumption_id.clone(),
    }
}

fn relation_from(w: RelationWire) -> LinearRelation {
    LinearRelation {
        id: w.id,
        terms: w.terms,
        sense: match w.sense {
            SenseWire::AtLeast => RelationSense::AtLeast,
            SenseWire::AtMost => RelationSense::AtMost,
            SenseWire::Equal => RelationSense::Equal,
        },
        bound: w.bound,
        origin: origin_from(w.origin),
    }
}

fn relation_to(r: &LinearRelation) -> RelationWire {
    RelationWire {
        id: r.id.clone(),
        terms: r.terms.clone(),
        sense: match r.sense {
            RelationSense::AtLeast => SenseWire::AtLeast,
            RelationSense::AtMost => SenseWire::AtMost,
            RelationSense::Equal => SenseWire::Equal,
        },
        bound: r.bound,
        origin: origin_to(&r.origin),
    }
}

fn model_from(w: ModelWire) -> ValueModel {
    ValueModel {
        attributes: w.attributes.into_iter().map(attribute_from).collect(),
        preferences: PreferenceSet {
            parameters: w
                .parameters
                .into_iter()
                .map(|p| PreferenceParameter {
                    id: p.id,
                    units: p.units,
                    lower: p.lower,
                    upper: p.upper,
                    assumption_id: p.assumption,
                })
                .collect(),
            relations: w.relations.into_iter().map(relation_from).collect(),
            value_relations: w.value_relations.into_iter().map(value_relation_from).collect(),
        },
        value: w.value.into(),
        utility_units: w.utility_units,
    }
}

fn model_to(m: &ValueModel) -> ModelWire {
    ModelWire {
        attributes: m.attributes.iter().map(attribute_to).collect(),
        parameters: m.preferences.parameters.iter().map(parameter_to).collect(),
        relations: m.preferences.relations.iter().map(relation_to).collect(),
        value_relations: m.preferences.value_relations.iter().map(value_relation_to).collect(),
        value: ExprWire::from(&m.value),
        utility_units: m.utility_units.clone(),
    }
}

fn model_value(m: &ValueModel) -> Value {
    serde_json::to_value(model_to(m)).unwrap_or(Value::Null)
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum InputWire {
    Quantity(ScientificQuantityWire),
    Fixed { value: f64, units: String },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionWire {
    id: String,
    kind: String,
    inputs: Vec<InputWire>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractWire {
    model: ModelWire,
    actions: Vec<ActionWire>,
    criterion: CriterionWire,
    constraints: Vec<ConstraintWire>,
    target_population: String,
    horizon: u32,
    structural_policy: String,
    preference_policy: String,
}

fn quantity_from(wire: ScientificQuantityWire) -> PyResult<ScientificQuantity> {
    ScientificQuantity::try_from(wire).map_err(|e| crate::value_err(String::from(e)))
}

fn kind_from(name: &str) -> PyResult<ActionKind> {
    kind_named(name).ok_or_else(|| crate::value_err(format!("unknown action kind {name:?}")))
}

fn structural_from(name: &str) -> PyResult<StructuralPolicy> {
    structural_named(name)
        .ok_or_else(|| crate::value_err(format!("unknown structural policy {name:?}")))
}

fn policy_from(name: &str) -> PyResult<PreferencePolicy> {
    Ok(match name {
        "require_invariant_best_action" => PreferencePolicy::RequireInvariantBestAction,
        "maximin" => PreferencePolicy::Maximin,
        "minimax_regret" => PreferencePolicy::MinimaxRegret,
        "weighted" => PreferencePolicy::Weighted,
        "report_only" => PreferencePolicy::ReportOnly,
        other => return Err(crate::value_err(format!("unknown preference policy {other:?}"))),
    })
}

fn policy_name(policy: PreferencePolicy) -> &'static str {
    match policy {
        PreferencePolicy::RequireInvariantBestAction => "require_invariant_best_action",
        PreferencePolicy::Maximin => "maximin",
        PreferencePolicy::MinimaxRegret => "minimax_regret",
        PreferencePolicy::Weighted => "weighted",
        PreferencePolicy::ReportOnly => "report_only",
    }
}

fn contract_from(json: &str) -> PyResult<PreferenceContract> {
    let wire: ContractWire = parse(json, "preference contract")?;
    let actions = wire
        .actions
        .into_iter()
        .map(|action| {
            let inputs = action
                .inputs
                .into_iter()
                .map(|input| {
                    Ok(match input {
                        InputWire::Quantity(q) => ActionInput::Quantity(quantity_from(q)?),
                        InputWire::Fixed { value, units } => ActionInput::Fixed { value, units },
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PreferenceAction { id: action.id, kind: kind_from(&action.kind)?, inputs })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let constraints = wire.constraints.into_iter().map(HardConstraint::from).collect();
    Ok(PreferenceContract {
        model: model_from(wire.model),
        actions,
        criterion: wire.criterion.into(),
        constraints,
        target_population: wire.target_population,
        horizon: wire.horizon,
        structural_policy: structural_from(&wire.structural_policy)?,
        preference_policy: policy_from(&wire.preference_policy)?,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum MeasureOriginWire {
    Declared { assumption: String },
    ChoiceEstimate { estimate: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasureWire {
    points: Vec<Vec<f64>>,
    #[serde(default)]
    weights: Option<Vec<f64>>,
    #[serde(default)]
    labels: Option<Vec<String>>,
    origin: MeasureOriginWire,
    #[serde(default)]
    unresolved: Vec<usize>,
}

fn measure_from(w: MeasureWire) -> PreferenceMeasure {
    PreferenceMeasure {
        points: w.points,
        weights: w.weights,
        labels: w.labels,
        origin: match w.origin {
            MeasureOriginWire::Declared { assumption } => {
                MeasureOrigin::Declared { assumption_id: assumption }
            }
            MeasureOriginWire::ChoiceEstimate { estimate } => {
                MeasureOrigin::ChoiceEstimate { estimate_identity: estimate }
            }
        },
        unresolved: w.unresolved,
    }
}

fn measure_value(m: &PreferenceMeasure) -> Value {
    let origin = match &m.origin {
        MeasureOrigin::Declared { assumption_id } => {
            MeasureOriginWire::Declared { assumption: assumption_id.clone() }
        }
        MeasureOrigin::ChoiceEstimate { estimate_identity } => {
            MeasureOriginWire::ChoiceEstimate { estimate: estimate_identity.clone() }
        }
    };
    serde_json::to_value(MeasureWire {
        points: m.points.clone(),
        weights: m.weights.clone(),
        labels: m.labels.clone(),
        origin,
        unresolved: m.unresolved.clone(),
    })
    .unwrap_or(Value::Null)
}

fn measure_opt(json: Option<&str>) -> PyResult<Option<PreferenceMeasure>> {
    json.map(|text| parse::<MeasureWire>(text, "measure").map(measure_from)).transpose()
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct OptionsWire {
    /// Both routes' tie tolerance.
    tie_tolerance: Option<f64>,
    /// The certified route's tie tolerance, when it differs from the exact route's.
    certified_tie_tolerance: Option<f64>,
    vertex_cap: Option<usize>,
    max_boxes: Option<usize>,
    min_width_fraction: Option<f64>,
    lp_feasibility_tolerance: Option<f64>,
    lp_optimality_tolerance: Option<f64>,
    lp_max_pivots: Option<usize>,
}

fn options_from(json: &str) -> PyResult<PreferenceEvaluationOptions> {
    let wire: OptionsWire = parse(json, "decision options")?;
    let mut options = PreferenceEvaluationOptions::default();
    if let Some(tolerance) = wire.tie_tolerance {
        options.exact.tie_tolerance = tolerance;
        options.certified.tie_tolerance = tolerance;
    }
    if let Some(tolerance) = wire.certified_tie_tolerance {
        options.certified.tie_tolerance = tolerance;
    }
    if let Some(tolerance) = wire.lp_feasibility_tolerance {
        options.exact.lp.feasibility_tolerance = tolerance;
    }
    if let Some(tolerance) = wire.lp_optimality_tolerance {
        options.exact.lp.optimality_tolerance = tolerance;
    }
    if let Some(pivots) = wire.lp_max_pivots {
        options.exact.lp.max_pivots = pivots;
    }
    if let Some(cap) = wire.vertex_cap {
        options.exact.vertex_cap = Some(cap);
    }
    if let Some(boxes) = wire.max_boxes {
        options.certified.max_boxes = Some(boxes);
    }
    if let Some(fraction) = wire.min_width_fraction {
        options.certified.min_width_fraction = fraction;
    }
    Ok(options)
}

/// The options in the wire [`options_from`] reads, every field set: reading it back gives the
/// same options, the certified tie tolerance and the linear-program tolerances included.
fn options_value(options: PreferenceEvaluationOptions) -> Value {
    json!({
        "tie_tolerance": options.exact.tie_tolerance,
        "certified_tie_tolerance": options.certified.tie_tolerance,
        "vertex_cap": options.exact.vertex_cap,
        "max_boxes": options.certified.max_boxes,
        "min_width_fraction": options.certified.min_width_fraction,
        "lp_feasibility_tolerance": options.exact.lp.feasibility_tolerance,
        "lp_optimality_tolerance": options.exact.lp.optimality_tolerance,
        "lp_max_pivots": options.exact.lp.max_pivots,
    })
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeanSourceWire {
    coordinates: Vec<ScientificQuantityWire>,
    means: Vec<f64>,
    provider_id: String,
    snapshot_id: String,
    causal_contract_id: String,
    rng_id: String,
}

fn mean_source_from(json: &str) -> PyResult<MeanSource> {
    let wire: MeanSourceWire = parse(json, "mean source")?;
    Ok(MeanSource {
        coordinates: wire.coordinates.into_iter().map(quantity_from).collect::<PyResult<_>>()?,
        means: wire.means,
        estimate: MeanEstimate::Frequentist,
        provider_id: wire.provider_id,
        snapshot_id: wire.snapshot_id,
        causal_contract_id: wire.causal_contract_id,
        rng_id: wire.rng_id,
    })
}

// ---------------------------------------------------------------------------
// Result JSON.
// ---------------------------------------------------------------------------

macro_rules! exclusions_json {
    ($list:expr) => {
        $list
            .iter()
            .map(|e| {
                json!({
                    "constraint_id": e.constraint_id,
                    "probability": e.probability,
                    "required": e.required,
                })
            })
            .collect::<Vec<Value>>()
    };
}

macro_rules! receipt_json {
    ($receipt:expr) => {
        json!({
            "provider_id": $receipt.provider_id,
            "snapshot_id": $receipt.snapshot_id,
            "rng_id": $receipt.rng_id,
            "causal_contract_id": $receipt.causal_contract_id,
        })
    };
}

fn exact_verdict_json(verdict: &PreferenceVerdict) -> Value {
    match verdict {
        PreferenceVerdict::NecessarilyBest(a) => json!({"kind": "necessarily_best", "action": a}),
        PreferenceVerdict::NeverBeaten { action, ties_with } => {
            json!({"kind": "never_beaten", "action": action, "ties_with": ties_with})
        }
        PreferenceVerdict::PreferenceDependent { possibly_best } => {
            json!({"kind": "preference_dependent", "actions": possibly_best})
        }
        PreferenceVerdict::WorstCaseChoice(a) => json!({"kind": "worst_case_choice", "action": a}),
        PreferenceVerdict::MinimaxRegretChoice(a) => {
            json!({"kind": "minimax_regret_choice", "action": a})
        }
        PreferenceVerdict::MeasureChoice { action, share } => {
            json!({"kind": "measure_choice", "action": action, "share": share})
        }
        PreferenceVerdict::Tied(actions) => json!({"kind": "tied", "actions": actions}),
        PreferenceVerdict::ReportOnly => json!({"kind": "report_only"}),
        PreferenceVerdict::NoAdmissibleAction => json!({"kind": "no_admissible_action"}),
    }
}

fn certified_verdict_json(verdict: &CertifiedVerdict) -> Value {
    match verdict {
        CertifiedVerdict::NecessarilyBest(a) => json!({"kind": "necessarily_best", "action": a}),
        CertifiedVerdict::PreferenceDependent { certified_somewhere } => {
            json!({"kind": "preference_dependent", "actions": certified_somewhere})
        }
        CertifiedVerdict::WorstCaseChoice(a) => json!({"kind": "worst_case_choice", "action": a}),
        CertifiedVerdict::MinimaxRegretChoice(a) => {
            json!({"kind": "minimax_regret_choice", "action": a})
        }
        CertifiedVerdict::MeasureChoice { action, share } => {
            json!({"kind": "measure_choice", "action": action, "share": share})
        }
        CertifiedVerdict::Undetermined { candidates, undecided_fraction } => json!({
            "kind": "undetermined",
            "actions": candidates,
            "undecided_fraction": undecided_fraction,
        }),
        CertifiedVerdict::ReportOnly => json!({"kind": "report_only"}),
        CertifiedVerdict::NoAdmissibleAction => json!({"kind": "no_admissible_action"}),
    }
}

fn exact_json(r: &PreferenceDecisionResult) -> Value {
    let actions: Vec<Value> = r
        .actions
        .iter()
        .map(|a| {
            json!({
                "id": a.id,
                "admissible": a.admissible,
                "exclusions": exclusions_json!(a.exclusions),
                "coefficients": a.coefficients,
                "value_range": a.value_range,
                "necessarily_best": a.necessarily_best,
                "uniquely_best": a.uniquely_best,
                "dominated_by": a.dominated_by,
                "possibly_best": a.possibly_best,
                "worst_case_regret": a.worst_case_regret,
                "measure_share": a.measure_share,
                "measure_value": a.measure_value,
            })
        })
        .collect();
    let switches: Vec<Value> = r
        .switches
        .iter()
        .map(|s| {
            json!({
                "first": s.first,
                "second": s.second,
                "margin_coefficients": s.margin_coefficients,
                "margin_range": s.margin_range,
                "favours_first_at": s.favours_first_at,
                "favours_second_at": s.favours_second_at,
                "threshold": s.threshold.as_ref().map(|t| json!({
                    "parameter_id": t.parameter_id,
                    "value": t.value,
                    "first_leads_above": t.first_leads_above,
                })),
            })
        })
        .collect();
    json!({
        "route": "exact",
        "contract_identity": r.contract_identity,
        "policy": policy_name(r.policy),
        "parameter_ids": r.parameter_ids,
        "parameter_ranges": r.parameter_ranges,
        "statement": r.statement(),
        "actions": actions,
        "switches": switches,
        "verdict": exact_verdict_json(&r.verdict),
        "draw_share_best_everywhere": r.draw_share_best_everywhere,
        "unresolved_measure_share": r.unresolved_measure_share,
        "assumptions": r.assumptions,
        "source": receipt_json!(r.source),
        "n_draws": r.n_draws,
        "effective_tie_tolerance": r.effective_tie_tolerance,
        "undecided_fraction": Value::Null,
        "regions": Vec::<Value>::new(),
    })
}

fn certified_json(r: &CertifiedPreferenceResult) -> Value {
    let actions: Vec<Value> = r
        .actions
        .iter()
        .map(|a| {
            json!({
                "id": a.id,
                "admissible": a.admissible,
                "exclusions": exclusions_json!(a.exclusions),
                "best_fraction": a.best_fraction,
                "value_bounds": a.value_bounds,
                "worst_case_bounds": a.worst_case_bounds,
                "worst_case_regret_bounds": a.worst_case_regret_bounds,
                "measure_value": a.measure_value,
                "measure_share": a.measure_share,
            })
        })
        .collect();
    let regions: Vec<Value> = r
        .regions
        .iter()
        .map(|region| {
            let status = match &region.status {
                RegionStatus::Best(action) => json!({"kind": "best", "action": action}),
                RegionStatus::Undecided { candidates } => {
                    json!({"kind": "undecided", "candidates": candidates})
                }
            };
            json!({
                "lower": region.lower,
                "upper": region.upper,
                "status": status,
                "touches_relation_boundary": region.touches_relation_boundary,
            })
        })
        .collect();
    json!({
        "route": "certified",
        "contract_identity": r.contract_identity,
        "policy": policy_name(r.policy),
        "parameter_ids": r.parameter_ids,
        "actions": actions,
        "switches": Vec::<Value>::new(),
        "regions": regions,
        "undecided_fraction": r.undecided_fraction,
        "boxes_examined": r.boxes_examined,
        "verdict": certified_verdict_json(&r.verdict),
        "assumptions": r.assumptions,
        "source": receipt_json!(r.source),
        "n_draws": r.n_draws,
        "effective_tie_tolerance": r.effective_tie_tolerance,
    })
}

/// The route label of `contract` when it names the route that answered.
fn route_reason(contract: &PreferenceContract, route: PreferenceRoute) -> Value {
    match preference_route(contract) {
        Ok(choice) if choice.route == route => json!(choice.reason),
        _ => Value::Null,
    }
}

fn evaluation_json(evaluation: &PreferenceEvaluation, contract: &PreferenceContract) -> Value {
    let mut value = match evaluation {
        PreferenceEvaluation::Exact(result) => exact_json(result),
        PreferenceEvaluation::Certified(result) => certified_json(result),
    };
    value["route_reason"] = route_reason(contract, evaluation.route());
    value["statement"] = json!(evaluation.statement());
    value["standing"] = json!(evaluation.standing().as_str());
    value
}

fn atom_json(
    id: &str,
    probability: Option<f64>,
    status: &str,
    reason: Option<&str>,
    result: Option<Value>,
) -> Value {
    json!({
        "id": id,
        "probability": probability,
        "status": status,
        "reason": reason,
        "result": result,
    })
}

fn structural_exact_json(r: &StructuralPreferenceResult) -> Value {
    use antecedent::analysis::preference_decision::PreferenceAtomStatus as S;
    let atoms: Vec<Value> = r
        .atoms
        .iter()
        .map(|atom| match &atom.status {
            S::Evaluated(inner) => {
                atom_json(&atom.id, atom.probability, "evaluated", None, Some(exact_json(inner)))
            }
            S::Unidentified => atom_json(&atom.id, atom.probability, "unidentified", None, None),
            S::Unevaluated(why) => {
                atom_json(&atom.id, atom.probability, "unevaluated", Some(why.as_str()), None)
            }
        })
        .collect();
    let verdict = match &r.verdict {
        StructuralPreferenceVerdict::Combined(v) => {
            json!({"kind": "combined", "verdict": exact_verdict_json(v)})
        }
        StructuralPreferenceVerdict::StructuresDisagree(choices) => {
            let structures: Vec<Value> = choices
                .iter()
                .map(|c| json!({"structure": c.atom, "verdict": exact_verdict_json(&c.verdict)}))
                .collect();
            json!({"kind": "structures_disagree", "structures": structures})
        }
        StructuralPreferenceVerdict::InsufficientScience(why) => {
            json!({"kind": "insufficient_science", "reason": why})
        }
        StructuralPreferenceVerdict::ReportOnly => json!({"kind": "report_only"}),
    };
    json!({
        "route": "exact",
        "contract_identity": r.contract_identity,
        "structural_policy": structural_name(r.structural_policy),
        "policy": policy_name(r.preference_policy),
        "structures": atoms,
        "combined": r.combined.as_ref().map(exact_json),
        "unidentified_mass": r.unidentified_mass,
        "unevaluated_mass": r.unevaluated_mass,
        "evaluated_mass": r.evaluated_mass,
        "structural_verdict": verdict,
        "statement": r.statement(),
    })
}

fn structural_certified_json(r: &StructuralCertifiedResult) -> Value {
    use antecedent::analysis::preference_decision::CertifiedAtomStatus as S;
    use antecedent::analysis::preference_decision::StructuralCertifiedVerdict as V;
    let atoms: Vec<Value> = r
        .atoms
        .iter()
        .map(|atom| match &atom.status {
            S::Evaluated(inner) => atom_json(
                &atom.id,
                atom.probability,
                "evaluated",
                None,
                Some(certified_json(inner)),
            ),
            S::Unidentified => atom_json(&atom.id, atom.probability, "unidentified", None, None),
            S::Unevaluated(why) => {
                atom_json(&atom.id, atom.probability, "unevaluated", Some(why.as_str()), None)
            }
        })
        .collect();
    let verdict = match &r.verdict {
        V::Combined(v) => json!({"kind": "combined", "verdict": certified_verdict_json(v)}),
        V::StructuresDisagree(choices) => {
            let structures: Vec<Value> = choices
                .iter()
                .map(
                    |c| json!({"structure": c.atom, "verdict": certified_verdict_json(&c.verdict)}),
                )
                .collect();
            json!({"kind": "structures_disagree", "structures": structures})
        }
        V::InsufficientScience(why) => json!({"kind": "insufficient_science", "reason": why}),
        V::ReportOnly => json!({"kind": "report_only"}),
    };
    json!({
        "route": "certified",
        "contract_identity": r.contract_identity,
        "structural_policy": structural_name(r.structural_policy),
        "policy": policy_name(r.preference_policy),
        "structures": atoms,
        "combined": r.combined.as_ref().map(certified_json),
        "unidentified_mass": r.unidentified_mass,
        "unevaluated_mass": r.unevaluated_mass,
        "evaluated_mass": r.evaluated_mass,
        "structural_verdict": verdict,
    })
}

fn structural_json(
    evaluation: &StructuralPreferenceEvaluation,
    contract: &PreferenceContract,
) -> Value {
    let mut value = match evaluation {
        StructuralPreferenceEvaluation::Exact(r) => structural_exact_json(r),
        StructuralPreferenceEvaluation::Certified(r) => structural_certified_json(r),
    };
    value["route_reason"] = route_reason(contract, evaluation.route());
    value["statement"] = json!(DecisionOutcome::statement(evaluation));
    value["standing"] = json!(evaluation.standing().as_str());
    value
}

// ---------------------------------------------------------------------------
// Declarations and decisions.
// ---------------------------------------------------------------------------

/// Validate a value model; returns `{identity, shape_parameters, affine}` or a refusal.
/// The content identity of a whole table, as a study of that table carries it: the identity
/// a column projection names as the table its rows came from, so studies of different columns
/// of one table are judged as sharing its rows.
#[pyfunction]
fn table_content_identity(names: Vec<String>, columns: Vec<Bound<'_, PyAny>>) -> PyResult<String> {
    crate::catch_ffi(|| {
        let data = crate::tabular_from_py_columns(names, columns)?;
        Ok(antecedent::analysis::preference_decision::RowProvenance::of_table(&data)
            .map_err(crate::py_err)?
            .table()
            .to_owned())
    })
}

/// The shape-rule relations of a piecewise-linear curve over the given slope parameter
/// indices, as `(id, [(parameter index, coefficient)], sense, bound)`. `rule` is one of
/// `increasing`, `decreasing`, `diminishing` or `accelerating`; the semantics (which slopes
/// each relation restricts, and that a pair sharing one parameter gives none) are the
/// curve's own.
/// One shape relation on the wire: id, weighted terms, relation and bound.
type ShapeRelationWire = (String, Vec<(usize, f64)>, String, f64);

#[pyfunction]
fn preference_curve_shape_relations(
    slopes: Vec<usize>,
    rule: &str,
    id_prefix: &str,
) -> PyResult<Vec<ShapeRelationWire>> {
    let breakpoints = (0..=slopes.len()).map(|i| i as f64).collect::<Vec<_>>();
    let curve =
        antecedent::analysis::preference_decision::Curve { attribute: 0, breakpoints, slopes };
    let relations = match rule {
        "increasing" => curve.increasing(id_prefix),
        "decreasing" => curve.decreasing(id_prefix),
        "diminishing" => curve.diminishing(id_prefix),
        "accelerating" => curve.accelerating(id_prefix),
        other => {
            return Err(crate::value_err(format!(
                "unknown curve shape rule {other:?}; expected increasing, decreasing, \
                 diminishing or accelerating"
            )));
        }
    };
    Ok(relations
        .into_iter()
        .map(|relation| {
            let sense = match relation.sense {
                RelationSense::AtLeast => "at_least",
                RelationSense::AtMost => "at_most",
                RelationSense::Equal => "equal",
            };
            (relation.id, relation.terms, sense.to_owned(), relation.bound)
        })
        .collect())
}

/// An expression affine in the trade-off parameters, as `(coefficient by parameter in first-seen
/// order, constant)`.
fn affine_in_parameters(expr: &PreferenceExpr) -> Result<(Vec<(usize, f64)>, f64), String> {
    fn scale(terms: Vec<(usize, f64)>, factor: f64) -> Vec<(usize, f64)> {
        terms.into_iter().map(|(index, value)| (index, factor * value)).collect()
    }
    match expr {
        PreferenceExpr::Const(value) => Ok((Vec::new(), *value)),
        PreferenceExpr::Parameter(index) => Ok((vec![(*index, 1.0)], 0.0)),
        PreferenceExpr::Attribute(_) => {
            Err("a relation reads only trade-off parameters, not an attribute".to_owned())
        }
        PreferenceExpr::Neg(inner) => {
            let (terms, constant) = affine_in_parameters(inner)?;
            Ok((scale(terms, -1.0), -constant))
        }
        PreferenceExpr::Add(left, right) | PreferenceExpr::Sub(left, right) => {
            let sign = if matches!(expr, PreferenceExpr::Add(..)) { 1.0 } else { -1.0 };
            let (mut merged, left_constant) = affine_in_parameters(left)?;
            let (right_terms, right_constant) = affine_in_parameters(right)?;
            for (index, value) in right_terms {
                match merged.iter_mut().find(|(known, _)| *known == index) {
                    Some((_, total)) => *total += sign * value,
                    None => merged.push((index, sign * value)),
                }
            }
            Ok((merged, left_constant + sign * right_constant))
        }
        PreferenceExpr::Mul(left, right) => {
            let (left_terms, left_constant) = affine_in_parameters(left)?;
            let (right_terms, right_constant) = affine_in_parameters(right)?;
            if !left_terms.is_empty() && !right_terms.is_empty() {
                return Err("a relation is linear: a parameter never multiplies another".to_owned());
            }
            if left_terms.is_empty() {
                Ok((scale(right_terms, left_constant), left_constant * right_constant))
            } else {
                Ok((scale(left_terms, right_constant), left_constant * right_constant))
            }
        }
        PreferenceExpr::Min(..) | PreferenceExpr::Max(..) => {
            Err("a relation is linear in the parameters; min and max are not".to_owned())
        }
        PreferenceExpr::Exp(_) | PreferenceExpr::Ln(_) => {
            Err("a relation is linear in the parameters; exp and ln are not".to_owned())
        }
    }
}

/// Rewrite a named expression tree: `rewrite(op, argument)` answers a replacement for a node
/// (`Some`), an error, or `None` to keep the node and rewrite its operands.
fn resolve_names(
    node: &Value,
    rewrite: &dyn Fn(&str, &Value) -> PyResult<Option<Value>>,
) -> PyResult<Value> {
    let Some((op, arg)) =
        node.as_object().filter(|object| object.len() == 1).and_then(|object| object.iter().next())
    else {
        return Err(crate::value_err("malformed expression node"));
    };
    if let Some(replacement) = rewrite(op, arg)? {
        return Ok(replacement);
    }
    match arg {
        Value::Array(items) => {
            let items = items
                .iter()
                .map(|item| resolve_names(item, rewrite))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(json!({ (op.as_str()): items }))
        }
        Value::Object(_) => Ok(json!({ (op.as_str()): resolve_names(arg, rewrite)? })),
        _ => Ok(node.clone()),
    }
}

/// The linear form of a relation's left-minus-right expression over the trade-off parameters:
/// `(non-zero (index into `parameter_names`, coefficient) pairs, bound)` for
/// `sum(c * p) sense bound`. `expression_json` names each parameter; an attribute is refused.
#[pyfunction]
fn preference_relation_terms(
    expression_json: &str,
    parameter_names: Vec<String>,
) -> PyResult<(Vec<(usize, f64)>, f64)> {
    let node: Value = crate::bridge::from_str_bounded(crate::bridge::admit_text(expression_json)?)
        .map_err(|error| crate::value_err(format!("malformed relation expression: {error}")))?;
    let resolved = resolve_names(&node, &|op: &str, name: &Value| match op {
        "parameter" => {
            let position = name
                .as_str()
                .and_then(|name| parameter_names.iter().position(|known| known == name))
                .ok_or_else(|| crate::value_err("a relation reads an undeclared parameter"))?;
            Ok(Some(json!({ "parameter": position })))
        }
        // An attribute resolves to a position the linear form then refuses.
        "attribute" => Ok(Some(json!({ "attribute": 0 }))),
        _ => Ok(None),
    })?;
    let wire: ExprWire = serde_json::from_value(resolved)
        .map_err(|error| crate::value_err(format!("malformed relation expression: {error}")))?;
    let expr = PreferenceExpr::from(wire);
    let (terms, constant) = affine_in_parameters(&expr).map_err(crate::value_err)?;
    let terms = terms.into_iter().filter(|(_, value)| *value != 0.0).collect::<Vec<_>>();
    if terms.is_empty() {
        return Err(crate::value_err("a relation reads at least one trade-off parameter"));
    }
    Ok((terms, 0.0 - constant))
}

/// A hard constraint's expression as the wire the decision contract reads: each attribute
/// becomes the input at its position in `attribute_ids`. A constraint reads attributes and
/// arithmetic only: a trade-off parameter, `exp` and `ln` are refused.
#[pyfunction]
fn constraint_expression_wire(
    expression_json: &str,
    attribute_ids: Vec<String>,
) -> PyResult<String> {
    let node: Value = crate::bridge::from_str_bounded(crate::bridge::admit_text(expression_json)?)
        .map_err(|error| crate::value_err(format!("malformed constraint expression: {error}")))?;
    let resolved = resolve_names(&node, &|op: &str, name: &Value| match op {
        "attribute" => {
            let position = name
                .as_str()
                .and_then(|name| attribute_ids.iter().position(|known| known == name))
                .ok_or_else(|| {
                    crate::value_err(format!(
                        "a constraint reads attribute {name}, which the value lacks"
                    ))
                })?;
            Ok(Some(json!({ "input": position })))
        }
        "parameter" | "exp" | "ln" => {
            Err(crate::value_err(format!("a hard constraint cannot read {op}")))
        }
        _ => Ok(None),
    })?;
    Ok(resolved.to_string())
}

#[pyfunction]
fn preference_model_describe(model_json: &str) -> PyResult<Reply> {
    crate::catch_ffi(|| {
        let model = model_from(parse(model_json, "value model")?);
        Ok(reply(match model.identity() {
            Ok(identity) => {
                let shape: Vec<String> = model
                    .shape_parameters()
                    .into_iter()
                    .filter_map(|j| model.preferences.parameters.get(j).map(|p| p.id.clone()))
                    .collect();
                Ok(json!({
                    "identity": identity,
                    "affine": model.linear_form().is_some(),
                    "shape_parameters": shape,
                }))
            }
            Err(error) => Err(refusal(&error.to_refusal())),
        }))
    })
}

/// The ordinary contract that states `contract`, in the declaration JSON of an ordinary
/// contract, or `null` with the refusal that says why none does; and whether the decision
/// across the preference set answers it instead: when the value names a trade-off, or when the
/// ordinary utility language cannot state the value.
fn ordinary_form(contract: &PreferenceContract) -> (Value, Value, bool) {
    match contract.ordinary_contract() {
        Ok(ordinary) => match contract_to_json(&ordinary) {
            Ok(text) => {
                (crate::bridge::from_str_bounded(&text).unwrap_or(Value::Null), Value::Null, false)
            }
            Err(error) => (
                Value::Null,
                serde_json::from_str(&crate::decision_api::io_refusal(&error, "describe"))
                    .unwrap_or(Value::Null),
                false,
            ),
        },
        Err(error) => {
            let across = matches!(
                error,
                PreferenceContractError::NoOrdinaryForm { .. }
                    | PreferenceContractError::NotLowerable { .. }
            );
            (Value::Null, refusal_value(&error.to_refusal()), across)
        }
    }
}

/// Validate a preference contract; returns `{identity, route, route_reason, needs, ordinary,
/// ordinary_refusal, decided_across_preferences}` (`needs` is `means` or `joint_draws`; `ordinary` is the ordinary
/// contract that states the decision when its value names no trade-off, else `null` with
/// `ordinary_refusal` saying why) or a refusal.
#[pyfunction]
fn preference_contract_describe(contract_json: &str) -> PyResult<Reply> {
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        let run = || -> Result<Value, String> {
            let identity = contract.identity().map_err(|e| refusal(&e.to_refusal()))?;
            let choice = preference_route(&contract).map_err(|e| refusal(&e.to_refusal()))?;
            let requirement = source_requirement(&contract).map_err(|e| refusal(&e))?;
            let means = requirement.any_of.contains(&SourceRepresentation::Mean);
            let (ordinary, ordinary_refusal, across) = ordinary_form(&contract);
            Ok(json!({
                "ordinary": ordinary,
                "ordinary_refusal": ordinary_refusal,
                "decided_across_preferences": across,
                "identity": identity,
                "route": match choice.route {
                    PreferenceRoute::Exact => "exact",
                    PreferenceRoute::Certified => "certified",
                },
                "route_reason": choice.reason,
                "needs": if means { "means" } else { "joint_draws" },
            }))
        };
        Ok(reply(run()))
    })
}

/// The description of the decision source a native claim supplies for a preference contract:
/// the representation [`source_requirement`] names, or the refusal.
#[pyfunction]
fn preference_claim_source(
    contract_json: &str,
    claim: PyRef<'_, PyNativeResponseClaim>,
) -> PyResult<Reply> {
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        match source_requirement(&contract) {
            Ok(requirement) => claim.decision_source_for(&requirement),
            Err(error) => Ok((None, Some(refusal(&error)))),
        }
    })
}

/// The aligned joint law a native claim supplies for a preference contract; neither part when
/// it supplies means; the refusal when it supplies neither.
#[pyfunction]
fn preference_claim_joint_artifact(
    contract_json: &str,
    claim: PyRef<'_, PyNativeResponseClaim>,
) -> PyResult<(Option<PyJointDistributionArtifact>, Option<String>)> {
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        match source_requirement(&contract) {
            Ok(requirement) => claim.joint_artifact_for(&requirement),
            Err(error) => Ok((None, Some(refusal(&error)))),
        }
    })
}

enum TradeoffProgram {
    Single(Box<CompiledTradeoffDecision>),
    Structural(Box<CompiledTradeoffStructures>),
}

type StructureInputs<'a> = (&'a str, &'a str, Vec<Option<PyRef<'a, PyJointDistributionArtifact>>>);

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedTradeoff {
    program: TradeoffProgram,
    declarations: Vec<(&'static str, usize)>,
}

#[pymethods]
impl PreparedTradeoff {
    fn run(&self, cancel: Option<crate::PyCancellationToken>) -> PyResult<Reply> {
        crate::catch_ffi(|| {
            for &(label, size) in &self.declarations {
                crate::bridge::check_declared_len(size, &format!("{label} declaration"))?;
            }
            let ctx = crate::transport_common::execution_context(0, None, cancel);
            let result = match &self.program {
                TradeoffProgram::Single(program) => match program.execute(&ctx) {
                    Ok(value) => Ok(evaluation_json(&value, program.contract())),
                    Err(TerminalError::Kernel(error)) => Err(refusal(&error.to_refusal())),
                    Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
                },
                TradeoffProgram::Structural(program) => match program.execute(&ctx) {
                    Ok(value) => Ok(structural_json(&value, program.contract())),
                    Err(TerminalError::Kernel(error)) => Err(refusal(&error.to_refusal())),
                    Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
                },
            };
            Ok(reply(result))
        })
    }
}

/// Compile the exact or certified route without evaluating any action.
#[pyfunction]
#[pyo3(signature = (contract_json, measure_json, options_json, *, accepted=None, law=None, means=None, structures=None))]
fn prepare_preferences(
    contract_json: &str,
    measure_json: Option<&str>,
    options_json: &str,
    accepted: Option<&learning::PyAcceptedPreferences>,
    law: Option<&PyJointDistributionArtifact>,
    means: Option<&str>,
    structures: Option<StructureInputs<'_>>,
) -> PyResult<(Option<PreparedTradeoff>, Option<String>)> {
    crate::bridge::admit_text(contract_json)?;
    if let Some(value) = measure_json {
        crate::bridge::admit_text(value)?;
    }
    crate::bridge::admit_text(options_json)?;
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        let measure = measure_opt(measure_json)?;
        let options = options_from(options_json)?;
        if let Some(handle) = accepted
            && (handle.inner.model() != &contract.model
                || (handle.inner.measure().is_some() && handle.inner.measure() != measure.as_ref()))
        {
            return Err(crate::value_err(
                "decision declaration differs from the accepted preferences",
            ));
        }
        let mut declarations = vec![("preference contract", contract_json.len())];
        if let Some(text) = measure_json {
            declarations.push(("measure", text.len()));
        }
        declarations.push(("decision options", options_json.len()));
        let ctx = crate::transport_common::execution_context(0, None, None);
        let program = match (law, means, structures) {
            (None, None, Some((kind, text, sources))) => {
                check_declared_size(text, "structures")?;
                declarations.push(("structures", text.len()));
                let claims = match supplied_claims(kind, text, &sources, "structures") {
                    Ok(claims) => claims,
                    Err(error) => return Ok((None, Some(error))),
                };
                match compile_tradeoff_structural_decision(contract, measure, options, claims, &ctx)
                {
                    Ok(plan) => TradeoffProgram::Structural(Box::new(plan)),
                    Err(TerminalError::Kernel(error)) => {
                        return Ok((None, Some(refusal(&error.to_refusal()))));
                    }
                    Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
                }
            }
            (law, means, None) => {
                let source = match (law, means) {
                    (Some(source), None) => ContractSource::Law(source.inner().clone()),
                    (None, Some(text)) => {
                        declarations.push(("mean source", text.len()));
                        ContractSource::Means(mean_source_from(text)?)
                    }
                    _ => return Err(crate::value_err("expected one trade-off source")),
                };
                let compiled = match accepted {
                    Some(handle) if handle.inner.measure().is_some() || measure.is_none() => {
                        let parts =
                            antecedent::analysis::preference_decision::PreferenceContractParts {
                                actions: contract.actions,
                                criterion: contract.criterion,
                                constraints: contract.constraints,
                                target_population: contract.target_population,
                                horizon: contract.horizon,
                                structural_policy: contract.structural_policy,
                                preference_policy: contract.preference_policy,
                            };
                        antecedent::analysis::tradeoff_decision_programs::compile_tradeoff_decision_with_accepted(
                            &handle.inner, parts, options, source, &ctx)
                    }
                    // An additional declared measure is outside the accepted model.
                    _ => compile_tradeoff_decision(contract, measure, options, source, &ctx),
                };
                match compiled {
                    Ok(plan) => TradeoffProgram::Single(Box::new(plan)),
                    Err(TerminalError::Kernel(error)) => {
                        return Ok((None, Some(refusal(&error.to_refusal()))));
                    }
                    Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
                }
            }
            _ => return Err(crate::value_err("expected one trade-off source")),
        };
        Ok((Some(PreparedTradeoff { program, declarations }), None))
    })
}

/// Decide a preference contract on aligned joint draws, by the route rule. The decision reads
/// `cancel` at its work boundaries.
#[pyfunction]
#[pyo3(signature = (contract_json, measure_json, options_json, source, cancel=None))]
fn decide_preferences_joint(
    contract_json: &str,
    measure_json: Option<&str>,
    options_json: &str,
    source: &PyJointDistributionArtifact,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Reply> {
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        let measure = measure_opt(measure_json)?;
        let options = options_from(options_json)?;
        let ctx = crate::transport_common::execution_context(0, None, cancel);
        let source = ContractSource::Law(source.inner().clone());
        decide_tradeoff(contract, measure, options, source, &ctx).map(reply)
    })
}

/// Compile the decision of `contract` on `source` into the family of the route that answers it
/// and execute it. A refusal of the kernel is its refusal JSON; a refusal of the compiler (a
/// release build's support gate) is raised.
fn decide_tradeoff(
    contract: PreferenceContract,
    measure: Option<PreferenceMeasure>,
    options: PreferenceEvaluationOptions,
    source: ContractSource,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<Result<Value, String>> {
    let outcome = compile_tradeoff_decision(contract, measure, options, source, ctx)
        .and_then(|program| Ok((program.execute(ctx)?, program)));
    match outcome {
        Ok((evaluation, program)) => Ok(Ok(evaluation_json(&evaluation, program.contract()))),
        Err(TerminalError::Kernel(error)) => Ok(Err(refusal(&error.to_refusal()))),
        Err(TerminalError::Refused(error)) => Err(crate::py_err(error)),
    }
}

/// Decide a preference contract on a mean-only source (exact route only). The decision reads
/// `cancel` at its work boundaries.
#[pyfunction]
#[pyo3(signature = (contract_json, measure_json, options_json, mean_source_json, cancel=None))]
fn decide_preferences_means(
    contract_json: &str,
    measure_json: Option<&str>,
    options_json: &str,
    mean_source_json: &str,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Reply> {
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        let measure = measure_opt(measure_json)?;
        let options = options_from(options_json)?;
        let source = mean_source_from(mean_source_json)?;
        let ctx = crate::transport_common::execution_context(0, None, cancel);
        decide_tradeoff(contract, measure, options, ContractSource::Means(source), &ctx).map(reply)
    })
}

/// Decide a preference contract across structures (`kind` as the robust decision's claims:
/// `point`, `graph_dependent`, `weighted_graph_posterior`, `finite_scenarios`) and its
/// preference set together; `sources` aligns with the claims. The decision reads `cancel` at
/// its work boundaries.
#[pyfunction]
#[pyo3(signature = (contract_json, measure_json, options_json, kind, claims_json, sources, cancel=None))]
fn decide_preferences_structures(
    contract_json: &str,
    measure_json: Option<&str>,
    options_json: &str,
    kind: &str,
    claims_json: &str,
    sources: Vec<Option<PyRef<'_, PyJointDistributionArtifact>>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Reply> {
    crate::bridge::admit_text(contract_json)?;
    if let Some(value) = measure_json {
        crate::bridge::admit_text(value)?;
    }
    crate::bridge::admit_text(options_json)?;
    crate::bridge::admit_text(claims_json)?;
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        let measure = measure_opt(measure_json)?;
        let options = options_from(options_json)?;
        check_declared_size(claims_json, "structures")?;
        let ctx = crate::transport_common::execution_context(0, None, cancel);
        let claims = match supplied_claims(kind, claims_json, &sources, "structures") {
            Ok(claims) => claims,
            Err(refused) => return Ok(reply(Err(refused))),
        };
        let outcome =
            compile_tradeoff_structural_decision(contract, measure, options, claims, &ctx)
                .and_then(|program| Ok((program.execute(&ctx)?, program)));
        Ok(reply(match outcome {
            Ok((evaluation, program)) => Ok(structural_json(&evaluation, program.contract())),
            Err(TerminalError::Kernel(error)) => Err(refusal(&error.to_refusal())),
            Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
        }))
    })
}

/// Decide on aligned joint draws and export the bound decision record; returns the bytes or
/// a refusal. The decision reads `cancel` at its work boundaries.
#[pyfunction]
#[pyo3(signature = (contract_json, measure_json, options_json, source, artifact_id, cancel=None))]
fn export_preference_decision<'py>(
    py: Python<'py>,
    contract_json: &str,
    measure_json: Option<&str>,
    options_json: &str,
    source: &PyJointDistributionArtifact,
    artifact_id: &str,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<(Option<Bound<'py, PyBytes>>, Option<String>)> {
    crate::catch_ffi(|| {
        let contract = contract_from(contract_json)?;
        let measure = measure_opt(measure_json)?;
        let options = options_from(options_json)?;
        let ctx = crate::transport_common::execution_context(0, None, cancel);
        let source = ContractSource::Law(source.inner().clone());
        // A contract the compiler refuses before the decision runs is the record's evaluation
        // refusal, as on the record's own evaluation.
        let program = match compile_tradeoff_decision(contract, measure, options, source, &ctx) {
            Ok(program) => program,
            Err(TerminalError::Kernel(error)) => {
                let error = PreferenceArtifactError::Evaluation(Box::new(error));
                return Ok((None, Some(refusal(&error.to_refusal()))));
            }
            Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
        };
        Ok(match program.record(&ctx) {
            Ok(artifact) => match artifact.to_bytes(artifact_id) {
                Ok(bytes) => {
                    let identity = serde_json::json!(artifact.contract_identity());
                    let container =
                        crate::bridge::family_output(PREFERENCE_DECISION_KIND, &identity, &bytes)?;
                    (Some(PyBytes::new(py, &container)), None)
                }
                Err(error) => (None, Some(refusal(&error.to_refusal()))),
            },
            Err(TerminalError::Kernel(error)) => (None, Some(refusal(&error.to_refusal()))),
            Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
        })
    })
}

/// Replay a stored decision under the consumer's contract and draws: load it under the
/// contract's identity and the draws' digest, recompute, and require the stored result.
/// Returns the result JSON (with `measure` and `options` as stored) or a refusal. The
/// recomputation reads `cancel` at its work boundaries. With `retained_identity`, the bytes
/// bind to it before they are read (`PreferenceDecisionArtifact::from_bytes_expecting_within`, under the call's execution context);
/// without one, the Python wrapper has already admitted them.
#[pyfunction]
#[pyo3(signature = (data, contract_json, source, cancel=None, retained_identity=None))]
fn replay_preference_decision(
    data: &[u8],
    contract_json: &str,
    source: &PyJointDistributionArtifact,
    cancel: Option<crate::PyCancellationToken>,
    retained_identity: Option<&str>,
) -> PyResult<Reply> {
    crate::catch_ffi(|| {
        let retained = crate::retained_artifact_api::retained(retained_identity)?;
        let contract = contract_from(contract_json)?;
        let ctx = crate::transport_common::execution_context(0, None, cancel);
        let run = || -> Result<Value, String> {
            let identity = contract.identity().map_err(|e| refusal(&e.to_refusal()))?;
            let digest = source_digest(source.inner());
            // The retained identity is of the container the caller holds: bind it there, then
            // read the decision artifact the container wraps.
            if let Some(retained) = &retained {
                antecedent::io::bind_retained_artifact(data, retained)
                    .map_err(|error| crate::decision_api::io_refusal(&error, "replay"))?;
            }
            let data = crate::bridge::family_input_io(data, PREFERENCE_DECISION_KIND)
                .map_err(|error| crate::decision_api::io_refusal(&error, "replay"))?;
            let artifact = PreferenceDecisionArtifact::from_bytes(&data, &identity, &digest)
                .map_err(|e| refusal(&e.to_refusal()))?;
            artifact
                .replay_with_context(source.inner(), &ctx)
                .map_err(|e| refusal(&e.to_refusal()))?;
            let mut value = evaluation_json(artifact.evaluation(), artifact.contract());
            value["measure"] = artifact.measure().map_or(Value::Null, measure_value);
            value["options"] = options_value(artifact.options());
            Ok(value)
        };
        Ok(reply(run()))
    })
}

// ---------------------------------------------------------------------------
// Several estimated outcomes as one joint law.
// ---------------------------------------------------------------------------

/// A joint law or the refusal JSON.
type LawReply = (Option<PyJointDistributionArtifact>, Option<String>);

fn law(outcome: Result<DistributionArtifact, String>) -> LawReply {
    match outcome {
        Ok(artifact) => (Some(PyJointDistributionArtifact { artifact, source_claim: None }), None),
        Err(refused) => (None, Some(refused)),
    }
}

/// The aligned joint output law of a sealed propagation chain: its record is resealed (every
/// stage recomputed under the declared dependence) and its joint outputs read as one law.
#[pyfunction]
#[pyo3(signature = (record_json, cancel))]
fn preference_chain_joint_law(
    record_json: &str,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<LawReply> {
    crate::catch_ffi(|| {
        let record: PropagationChainRecordWire = parse(record_json, "propagation chain record")?;
        let ctx = crate::transport_common::execution_context(0, None, cancel);
        let outcome = PropagationChain::seal(record, &ctx)
            .map_err(|e| crate::chain_decision_api::chain_refusal_json(&e, "propagation_chain"))
            .and_then(|chain| chain_joint_law(&chain).map_err(|e| refusal(&e)));
        Ok(law(outcome))
    })
}

/// One joint law from laws whose rows already pair (the same source, provider, generator,
/// snapshot, contract and number of draws), or the refusal naming why they do not.
#[pyfunction]
fn preference_joint_law_of(
    sources: Vec<PyRef<'_, PyJointDistributionArtifact>>,
) -> PyResult<LawReply> {
    crate::catch_ffi(|| {
        let laws: Vec<_> = sources.iter().map(|source| source.inner()).collect();
        Ok(law(joint_law_of_in(&laws, &crate::execution_api::context(0)).map_err(|e| refusal(&e))))
    })
}

/// The experiment the `decision_evidence` wire declares, rebuilt and checked against its
/// compiled source exactly as the decision-evidence bridge does, or that bridge's refusal JSON.
fn experiment(
    evidence_json: &str,
    seed: u64,
    threads: u32,
    max_bytes: Option<u64>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Result<crate::decision_evidence_api::ParsedEvidence, String>> {
    let wire: Value = parse(evidence_json, "experiment evidence")?;
    let ctx = crate::joint_panel_api::context(seed, threads, max_bytes, cancel)?;
    Ok(crate::decision_evidence_api::evidence_with_context(&wire, &ctx)?.map_err(|refused| {
        crate::bridge::compact_refusal_json(
            refused.registered_code(),
            "decision_evidence",
            refused.reason_code(),
            &refused.to_string(),
            Some(refused.next_attempt()),
        )
    }))
}

/// The arm means of one experiment's outcomes as a mean source (`{coordinates, means,
/// provider_id, snapshot_id, causal_contract_id, rng_id}`), or a refusal. Needs exposure
/// declared free of between-unit interference.
#[pyfunction]
#[pyo3(signature = (evidence_json, *, seed=0, threads=1, max_bytes=None, cancel=None))]
fn preference_experiment_source(
    evidence_json: &str,
    seed: u64,
    threads: u32,
    max_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Reply> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    crate::catch_ffi(|| {
        let evidence = match experiment(evidence_json, seed, threads, max_bytes, cancel)? {
            Ok(evidence) => evidence,
            Err(refused) => return Ok((None, Some(refused))),
        };
        Ok(reply(experiment_mean_source(&evidence).map_err(|e| refusal(&e)).map(|source| {
            json!({
                "coordinates": source
                    .coordinates
                    .iter()
                    .map(ScientificQuantityWire::from)
                    .collect::<Vec<_>>(),
                "means": source.means,
                "provider_id": source.provider_id,
                "snapshot_id": source.snapshot_id,
                "causal_contract_id": source.causal_contract_id,
                "rng_id": source.rng_id,
            })
        })))
    })
}

/// The coordinate of one outcome of an experiment in one arm (functional `mean`), as the
/// quantity wire, or a refusal.
#[pyfunction]
#[pyo3(signature = (evidence_json, outcome, treated, *, seed=0, threads=1, max_bytes=None, cancel=None))]
fn preference_experiment_quantity(
    evidence_json: &str,
    outcome: &str,
    treated: bool,
    seed: u64,
    threads: u32,
    max_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Reply> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    crate::catch_ffi(|| {
        let evidence = match experiment(evidence_json, seed, threads, max_bytes, cancel)? {
            Ok(evidence) => evidence,
            Err(refused) => return Ok((None, Some(refused))),
        };
        Ok(reply(
            experiment_arm_quantity(&evidence, outcome, treated)
                .map(|q| json!(ScientificQuantityWire::from(&q)))
                .map_err(|e| refusal(&e)),
        ))
    })
}

// ---------------------------------------------------------------------------
// The compiled route: bind, inspect the plan, execute.
// ---------------------------------------------------------------------------

/// A decision across preferences compiled with the analyses that estimate its quantities:
/// the plan shows the decision before anything is fitted, and executing it runs every
/// compiled plan once.
#[pyclass(name = "_CompiledPreferenceDecision", frozen)]
pub(crate) struct PyCompiledPreferenceDecision {
    inner: Arc<CompiledPreferenceDecision>,
}

/// `(compiled handle, refusal JSON)`: exactly one is set.
pub(crate) type CompiledReply = (Option<PyCompiledPreferenceDecision>, Option<String>);

/// `(result JSON, refusal JSON, aligned law the decision read)`.
type ExecutedReply = (Option<String>, Option<String>, Option<PyJointDistributionArtifact>);

/// The contract a compile reads: a decision across preferences, or an ordinary decision
/// contract sent as `{"ordinary": <ordinary contract declaration>}`.
pub(crate) enum CompileContract {
    /// An ordinary decision contract.
    Ordinary(DecisionContract),
    /// A decision across a range of preferences.
    Tradeoff(PreferenceContract),
}

/// The contract of a compile from its JSON; the refusal JSON of an invalid ordinary contract.
///
/// # Errors
/// A malformed declaration.
pub(crate) fn compile_contract_from(json: &str) -> PyResult<Result<CompileContract, String>> {
    let value: Value = parse(json, "decision contract")?;
    let ordinary = value
        .as_object()
        .filter(|object| object.len() == 1)
        .and_then(|object| object.get("ordinary"));
    let Some(ordinary) = ordinary else {
        return contract_from(json).map(|contract| Ok(CompileContract::Tradeoff(contract)));
    };
    Ok(contract_from_json_refusal_within(
        &ordinary.to_string(),
        &crate::transport_common::execution_context(0, None, None),
    )
    .map(CompileContract::Ordinary)
    .map_err(|refused| refusal(&refused)))
}

/// A compile outcome as the handle or the refusal JSON (see [`route_error`]).
///
/// # Errors
/// A compiler or design error that is not a refusal, raised as its Python exception.
pub(crate) fn compiled_reply(
    outcome: Result<CompiledPreferenceDecision, PreferenceRouteError>,
) -> PyResult<CompiledReply> {
    match outcome {
        Ok(compiled) => {
            Ok((Some(PyCompiledPreferenceDecision { inner: Arc::new(compiled) }), None))
        }
        Err(error) => route_error(error, "compile").map(|refused| (None, Some(refused))),
    }
}

/// Stage of a compiled decision's cancellation refusal.
type RouteStage = &'static str;

/// The refusal JSON of a route error: a binding, source or decision refusal as it is, and a
/// cancellation of the compile or the execution as `preference_compile.cancelled`.
///
/// # Errors
/// Any other error of the analysis behind the decision raises its own Python exception, as
/// every other route does, carrying the error's registered reason code when it has one.
fn route_error(error: PreferenceRouteError, stage: RouteStage) -> PyResult<String> {
    let code = error.code().map(str::to_owned);
    match error {
        PreferenceRouteError::Refused(refused) => Ok(refusal(&refused)),
        PreferenceRouteError::Compiler(error) => compiler_refusal(*error, stage),
        PreferenceRouteError::Design(error) => design_refusal(*error, code, stage),
    }
}

fn cancelled_refusal(stage: RouteStage, message: &str) -> String {
    crate::bridge::RefusalJson::new(
        antecedent::reason::reason_code!("cancelled_no_claim"),
        stage,
        antecedent::reason::reason_details::preference_compile::CANCELLED,
        message,
    )
    .remedy(Some("rerun without cancellation; the stop is not a verdict on the analysis"))
    .json()
}

fn compiler_refusal(error: antecedent::CausalError, stage: RouteStage) -> PyResult<String> {
    if matches!(error.peeled(), antecedent::CausalError::Cancelled { .. }) {
        return Ok(cancelled_refusal(stage, &error.to_string()));
    }
    Err(crate::py_err(error))
}

/// A compiled design's error: the compiler's own error as the compiler route reads it, a
/// cancellation as `preference_compile.cancelled`, and every other error as the design route
/// raises it, carrying the registered reason code the compiled route reports for it (`code`).
fn design_refusal(
    error: antecedent::analysis::joint_panel::JointPanelError,
    code: Option<String>,
    stage: RouteStage,
) -> PyResult<String> {
    use antecedent::analysis::joint_panel::JointPanelError;
    use antecedent::estimate::joint_panel::PanelError;
    match error {
        JointPanelError::Compiler(error) => compiler_refusal(error, stage),
        JointPanelError::Engine(PanelError::Cancelled) => {
            Ok(cancelled_refusal(stage, &error.to_string()))
        }
        other => {
            let raised = crate::joint_panel_api::joint_panel_error(other);
            Err(match code {
                Some(code) => crate::errors::with_reason_code(raised, &code),
                None => raised,
            })
        }
    }
}

const fn representation_name(representation: SourceRepresentation) -> &'static str {
    match representation {
        SourceRepresentation::Mean => "mean",
        SourceRepresentation::MeanAndCovariance => "mean_and_covariance",
        SourceRepresentation::Cdf => "cdf",
        SourceRepresentation::QuantileFunction => "quantile_function",
        SourceRepresentation::MarginalDraws => "marginal_draws",
        SourceRepresentation::JointDraws => "joint_draws",
    }
}

fn dependence_json(dependence: OutcomeDependence) -> Value {
    match dependence {
        OutcomeDependence::Undeclared => json!({"kind": "undeclared"}),
        OutcomeDependence::DistinctEvidence { draws, seed } => {
            json!({"kind": "distinct_evidence", "draws": draws, "seed": seed})
        }
        OutcomeDependence::SharedEvidence { draws, seed } => {
            json!({"kind": "shared_evidence", "draws": draws, "seed": seed})
        }
    }
}

fn joint_law_json(joint: &PreferenceJointLaw) -> Value {
    let fact = joint.fact();
    json!({
        "dependence": fact.dependence(),
        "draws": fact.draws(),
        "seed": fact.seed(),
        "reading": fact.reading(),
        "label": fact.label(),
        "declaration": fact.declaration(),
        "cross_blocks": fact.cross_blocks(),
        "pairs": fact
            .pairs()
            .iter()
            .map(|(first, second, basis)| {
                json!({"first": first, "second": second, "basis": &**basis})
            })
            .collect::<Vec<_>>(),
        "inputs": fact
            .inputs()
            .iter()
            .map(|input| json!({
                "source": input.source(),
                "stage": input.stage(),
                "study": input.study(),
                "quantity": input.quantity(),
                "factor": input.factor(),
            }))
            .collect::<Vec<_>>(),
        "stages": joint
            .plan()
            .stages
            .iter()
            .map(|stage| json!({
                "id": stage.id,
                "kind": stage.kind.as_str(),
                "representation": stage.representation.as_str(),
                "sources": stage.sources,
            }))
            .collect::<Vec<_>>(),
    })
}

fn structure_json(structure: &CompiledStructure) -> Value {
    let identification = match structure.identification() {
        StructureIdentification::Identified(status) => {
            json!({"kind": "identified", "status": status.as_str()})
        }
        StructureIdentification::IdentifiedAtPreparation => {
            json!({"kind": "identified_at_preparation"})
        }
        StructureIdentification::NotIdentified(reason) => {
            json!({"kind": "not_identified", "reason": reason})
        }
    };
    let member = structure.member();
    json!({
        "key": structure.key(),
        "class_key": structure.class_key(),
        "fingerprint": structure.fingerprint(),
        "multiplicity": member.map(|m| m.multiplicity),
        "sampled": member.is_some_and(|m| m.sampling.is_some()),
        "weight": structure.weight(),
        "source": structure.source(),
        "identification": identification,
        "plan_identity": structure.plan_view().map(|view| view.identity().to_hex()),
    })
}

/// A class size as JSON: exact counts can exceed a JSON number, so they are decimal text.
fn class_size_json(size: ClassSize) -> Value {
    match size {
        ClassSize::Exact(count) => json!({"kind": "exact", "count": count.to_string()}),
        ClassSize::AtLeast(count) => json!({"kind": "at_least", "count": count.to_string()}),
    }
}

fn class_sampling_json(sampling: &ClassSampling) -> Value {
    json!({
        "class_key": sampling.class_key,
        "scheme": sampling.scheme.as_str(),
        "class_size": class_size_json(sampling.class_size),
        "drawn": sampling.drawn,
        "distinct": sampling.distinct,
        "seed": sampling.seed,
        "attempts": sampling.attempts,
        "assumption": sampling.assumption,
    })
}

fn mass_estimate_json(estimate: MassEstimate) -> Value {
    json!({"estimate": estimate.estimate, "lower": estimate.lower, "upper": estimate.upper})
}

fn sampled_verdict_json(verdict: &SampledStructuralVerdict) -> Value {
    match verdict {
        SampledStructuralVerdict::OnSampledMeasure {
            best_on_sampled_measure: Some(action),
            ..
        } => json!({"kind": "best_on_sampled_measure", "action": action}),
        SampledStructuralVerdict::OnSampledMeasure { candidates, .. } => {
            json!({"kind": "undetermined_on_sampled_measure", "actions": candidates})
        }
        SampledStructuralVerdict::PerSampledMember { best_on_every_sampled_member, other_best } => {
            let kind = if best_on_every_sampled_member.is_some() {
                "best_on_every_sampled_member"
            } else {
                "per_sampled_member"
            };
            let bounds: Vec<Value> = other_best
                .iter()
                .map(|bound| {
                    json!({
                        "class_key": bound.class_key,
                        "disagreeing": bound.disagreeing,
                        "drawn": bound.drawn,
                        "upper": bound.upper,
                    })
                })
                .collect();
            json!({"kind": kind, "action": best_on_every_sampled_member, "other_best": bounds})
        }
        SampledStructuralVerdict::ReportOnly => json!({"kind": "report_only"}),
    }
}

/// A decision on sampled class members: the structural body with the verdict relabelled.
/// The joint table on the sampled measure keeps its ranges, but no action in it is flagged
/// best everywhere and its verdict is the sampled one.
fn sampled_json(evaluation: &SampledStructuralEvaluation, contract: &PreferenceContract) -> Value {
    let mut body = structural_json(&evaluation.evaluation, contract);
    let verdict = sampled_verdict_json(&evaluation.verdict);
    if let Some(combined) = body.get_mut("combined").and_then(Value::as_object_mut) {
        if let Some(actions) = combined.get_mut("actions").and_then(Value::as_array_mut) {
            for action in actions.iter_mut().filter_map(Value::as_object_mut) {
                action.insert("necessarily_best".into(), Value::Null);
                action.insert("uniquely_best".into(), Value::Null);
            }
        }
        combined.insert("draw_share_best_everywhere".into(), Value::Null);
        combined.insert("verdict".into(), verdict.clone());
        combined.insert("statement".into(), json!(evaluation.statement()));
    }
    body["structural_verdict"] = verdict;
    body["statement"] = json!(evaluation.statement());
    body["standing"] = json!(evaluation.standing().as_str());
    body["sampled"] = json!({
        "level": evaluation.level,
        "sampling": evaluation.sampling.iter().map(class_sampling_json).collect::<Vec<_>>(),
        "masses": evaluation
            .masses
            .iter()
            .map(|mass| json!({
                "class_key": mass.class_key,
                "class_mass": mass.class_mass,
                "drawn": mass.drawn,
                "identified": mass_estimate_json(mass.identified),
                "unidentified": mass_estimate_json(mass.unidentified),
                "unevaluated": mass_estimate_json(mass.unevaluated),
            }))
            .collect::<Vec<_>>(),
        "margins": evaluation
            .margins
            .iter()
            .map(|margin| json!({
                "first": margin.first,
                "second": margin.second,
                "vertex": margin.vertex,
                "margin": margin.margin,
                "standard_error": margin.standard_error,
            }))
            .collect::<Vec<_>>(),
    });
    body
}

/// What the compile states, before anything is fitted.
fn describe_json(compiled: &CompiledPreferenceDecision) -> Value {
    let demand = compiled.demand();
    let route = demand.route.as_ref().map(|choice| match choice.route {
        PreferenceRoute::Exact => "exact",
        PreferenceRoute::Certified => "certified",
    });
    json!({
        "bound_identity": compiled.bound_identity(),
        "contract_identity": compiled.contract_identity(),
        "causal": compiled.causal_bindings(),
        "dependence": dependence_json(compiled.dependence()),
        "cross_study_covariance": compiled
            .cross_study_covariance()
            .iter()
            .map(|block| json!({
                "first": block.first,
                "second": block.second,
                "covariance": block.covariance,
            }))
            .collect::<Vec<_>>(),
        "demand": {
            "route": route,
            "route_reason": demand.route.as_ref().map(|choice| choice.reason),
            "representation": representation_name(demand.representation),
            "accepted": demand
                .requirement
                .any_of
                .iter()
                .map(|r| representation_name(*r))
                .collect::<Vec<_>>(),
            "carrier": demand.carrier.map(CarrierDemand::as_str),
            "quantities": demand
                .quantities
                .iter()
                .map(|q| json!({
                    "identity": q.quantity.canonical_identity(),
                    "quantity": ScientificQuantityWire::from(&q.quantity),
                    "source": q.source,
                    "read_by": q.read_by,
                }))
                .collect::<Vec<_>>(),
        },
        "structures": compiled.structures().iter().map(structure_json).collect::<Vec<_>>(),
        "class_sampling": compiled
            .class_sampling()
            .iter()
            .map(|sampling| class_sampling_json(sampling))
            .collect::<Vec<_>>(),
        "unidentified_mass": compiled.unidentified_mass(),
        "joint_law": compiled.joint_law().map(joint_law_json),
        "plans": compiled.plan_views().iter().map(PlanView::to_json).collect::<Vec<_>>(),
        // The decision's own program over the plans above, with its own unit's support.
        "decision_plan": compiled.plan_view().to_json(),
    })
}

/// An ordinary contract's result in the reply of an ordinary decision, bound to the source
/// the compiled execution read, with `"form": "ordinary"`.
fn ordinary_json(
    result: &DecisionResult,
    source: Option<&NativeDecisionSource>,
) -> PyResult<Value> {
    let text = match source {
        Some(NativeDecisionSource::JointLaw(law)) => result_to_json(result, law),
        Some(NativeDecisionSource::Mean(means)) => mean_result_to_json(result, means),
        None => {
            return Err(crate::value_err("an executed ordinary decision carries its source"));
        }
    }
    .map_err(crate::bridge::serialization)?;
    let mut body: Value = crate::bridge::from_str_bounded(crate::bridge::admit_text(&text)?)
        .map_err(crate::bridge::serialization)?;
    body["standing"] = json!(result.standing().as_str());
    body["statement"] = json!(result.statement());
    body["form"] = json!("ordinary");
    Ok(body)
}

fn executed_json(
    compiled: &CompiledPreferenceDecision,
    executed: &PreferenceDecisionExecution,
) -> PyResult<Value> {
    let tradeoff = || {
        compiled
            .contract()
            .ok_or_else(|| crate::value_err("a decision across preferences carries its contract"))
    };
    let mut body = match &executed.evaluation {
        CompiledPreferenceEvaluation::Single(evaluation) => {
            evaluation_json(evaluation, tradeoff()?)
        }
        CompiledPreferenceEvaluation::Structures(evaluation) => {
            structural_json(evaluation, tradeoff()?)
        }
        CompiledPreferenceEvaluation::Sampled(evaluation) => sampled_json(evaluation, tradeoff()?),
        CompiledPreferenceEvaluation::Ordinary(result) => {
            ordinary_json(result, executed.source.as_ref())?
        }
    };
    body["method_provenance"] = json!(executed.method_provenance);
    // An ordinary decision records the unit the compiler ran it under; the preference
    // evaluations carry no unit of their own.
    if let CompiledPreferenceEvaluation::Ordinary(result) = &executed.evaluation {
        body["measurement"] = crate::measurement_api::measurement_value(&result.measurement());
    }
    let receipt = &executed.receipt;
    body["compiled"] = json!({
        "bound_identity": receipt.bound_identity,
        "contract_identity": receipt.contract_identity,
        "causal": receipt.causal,
        "programs": receipt.programs.iter().map(SemanticDigest::to_hex).collect::<Vec<_>>(),
        // Aligned with `programs`; `null` where no executed result reports an identity.
        "executed": receipt
            .executed
            .iter()
            .map(|digest| digest.as_ref().map(SemanticDigest::to_hex))
            .collect::<Vec<_>>(),
        "measure": receipt.measure,
        "options": receipt.options,
        "decision_program": receipt.decision_program.to_hex(),
        // What a development build ran that a release build refuses; empty in a release build.
        "would_refuse": executed.would_refuse.iter().map(ToString::to_string).collect::<Vec<_>>(),
        "mixture": executed.mixture.as_ref().map(|m| json!({
            "weight_basis": m.weight_basis.as_str(),
            "identified_mass": m.identified_mass,
            "unidentified_mass": m.unidentified_mass,
            "unevaluable_mass": m.unevaluable_mass,
        })),
    });
    Ok(body)
}

#[pymethods]
impl PyCompiledPreferenceDecision {
    /// What the compile states (the bound identity, the demand, every structure with its
    /// identification and plan identity, the masses, the declared joint law and every plan
    /// view), as JSON. Nothing is fitted.
    fn describe(&self) -> String {
        describe_json(&self.inner).to_string()
    }

    /// Identity of the preference contract bound to the analyses' causal contracts.
    fn bound_identity(&self) -> String {
        self.inner.bound_identity().to_owned()
    }

    /// Run every compiled plan once and decide across the preference set; the decision reads
    /// `cancel` at its work boundaries.
    #[pyo3(signature = (measure_json, options_json, *, seed=0, memory_bytes=None, cancel=None))]
    fn execute(
        &self,
        py: Python<'_>,
        measure_json: Option<&str>,
        options_json: &str,
        seed: u64,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<ExecutedReply> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let measure = measure_opt(measure_json)?;
        let options = options_from(options_json)?;
        let ctx = crate::transport_common::execution_context(seed, memory_bytes, cancel);
        let compiled = Arc::clone(&self.inner);
        crate::detach_catch(py, move || match compiled.execute(measure.as_ref(), options, &ctx) {
            Ok(executed) => {
                let law = match &executed.source {
                    Some(NativeDecisionSource::JointLaw(law)) => {
                        Some(PyJointDistributionArtifact {
                            artifact: law.as_ref().clone(),
                            source_claim: None,
                        })
                    }
                    _ => None,
                };
                Ok((Some(executed_json(&compiled, &executed)?.to_string()), None, law))
            }
            Err(error) => route_error(error, "execute").map(|refused| (None, Some(refused), None)),
        })
    }

    /// Decide from supplied response results. A result is consumed when its program, snapshot
    /// and execution identities match the compiled child; a mismatch is
    /// `preference_compile.executed_program_mismatch` and the number is not adopted.
    #[pyo3(signature = (results, measure_json, options_json, seed=None, memory_bytes=None, cancel=None))]
    fn execute_supplied(
        &self,
        py: Python<'_>,
        results: Vec<Bound<'_, PyAny>>,
        measure_json: Option<&str>,
        options_json: &str,
        seed: Option<u64>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<ExecutedReply> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let measure = measure_opt(measure_json)?;
        let options = options_from(options_json)?;
        let mut held = Vec::with_capacity(results.len());
        let mut first_context = None;
        for result in &results {
            let Some((child, context)) = supplied_response(result)? else {
                return route_error(supplied_child_missing(), "execute")
                    .map(|refused| (None, Some(refused), None));
            };
            first_context.get_or_insert(context);
            held.push(child);
        }
        let admission = match seed {
            Some(seed) => crate::transport_common::execution_context(seed, memory_bytes, cancel),
            None => first_context.unwrap_or_else(|| {
                crate::transport_common::execution_context(0, memory_bytes, cancel)
            }),
        };
        let compiled = std::sync::Arc::clone(&self.inner);
        crate::detach_catch(py, move || {
            match compiled.execute_supplied(
                &held,
                &admission,
                measure.as_ref(),
                options,
                &admission,
            ) {
                Ok(executed) => {
                    let law = match &executed.source {
                        Some(NativeDecisionSource::JointLaw(law)) => {
                            Some(PyJointDistributionArtifact {
                                artifact: law.as_ref().clone(),
                                source_claim: None,
                            })
                        }
                        _ => None,
                    };
                    Ok((Some(executed_json(&compiled, &executed)?.to_string()), None, law))
                }
                Err(error) => {
                    route_error(error, "execute").map(|refused| (None, Some(refused), None))
                }
            }
        })
    }
}

fn supplied_response(
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<(antecedent::StudyResult, antecedent::prelude::ExecutionContext)>> {
    let direct = value.cast::<crate::response_api::ResponseAnalysisResult>();
    let borrowed = match direct {
        Ok(result) => return Ok(child_of(&result.borrow())),
        Err(_) => value.getattr("_raw").map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "execute_supplied needs the response results of the compiled children",
            )
        })?,
    };
    let result = borrowed.cast::<crate::response_api::ResponseAnalysisResult>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "execute_supplied needs the response results of the compiled children",
        )
    })?;
    Ok(child_of(&result.borrow()))
}

fn child_of(
    result: &crate::response_api::ResponseAnalysisResult,
) -> Option<(antecedent::StudyResult, antecedent::prelude::ExecutionContext)> {
    let authority = result.authority.as_ref()?;
    Some(((*authority.result).clone(), authority.context.clone()))
}

fn supplied_child_missing() -> PreferenceRouteError {
    antecedent::contract::ExternalRefusal::new(
        antecedent::reason::reason_code!("route_not_lowered"),
        "evaluate",
        antecedent::reason::reason_details::preference_compile::EXECUTED_PROGRAM_MISMATCH,
    )
    .with_expected("a compiled child result")
    .with_supplied("a result with no execution identity")
    .with_remedy("compile the decision again from the study, and execute what it compiled")
    .into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CrossWire {
    first: usize,
    second: usize,
    covariance: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DependenceWire {
    kind: String,
    #[serde(default)]
    draws: usize,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    cross: Vec<CrossWire>,
}

fn dependence_from(json: &str) -> PyResult<(OutcomeDependence, Vec<CrossStudyCovariance>)> {
    let wire: DependenceWire = parse(json, "dependence")?;
    let dependence = match wire.kind.as_str() {
        "undeclared" => OutcomeDependence::Undeclared,
        "distinct_evidence" => {
            OutcomeDependence::DistinctEvidence { draws: wire.draws, seed: wire.seed }
        }
        "shared_evidence" => {
            OutcomeDependence::SharedEvidence { draws: wire.draws, seed: wire.seed }
        }
        other => {
            return Err(crate::value_err(format!(
                "dependence is undeclared, distinct_evidence or shared_evidence, not {other}"
            )));
        }
    };
    let cross = wire
        .cross
        .into_iter()
        .map(|block| CrossStudyCovariance {
            first: block.first,
            second: block.second,
            covariance: block.covariance,
        })
        .collect();
    Ok((dependence, cross))
}

/// Compile a decision across preferences, or an ordinary decision contract sent as
/// `{"ordinary": ...}`, with one prepared study: bind the contract to the study's query, lower
/// the decision into the study's plan and check identification under every structure it
/// carries. Nothing is fitted.
#[pyfunction]
#[pyo3(signature = (study, contract_json, *, seed=0, memory_bytes=None, cancel=None))]
fn preference_compile_for_study(
    py: Python<'_>,
    study: PyRef<'_, crate::prepared_api::PyPreparedAnalysis>,
    contract_json: &str,
    seed: u64,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<CompiledReply> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let contract = match compile_contract_from(contract_json)? {
        Ok(contract) => contract,
        Err(refused) => return Ok((None, Some(refused))),
    };
    let ctx = crate::transport_common::execution_context(seed, memory_bytes, cancel);
    let prepared = Arc::clone(&study.inner);
    drop(study);
    let outcome = crate::detach_catch(py, move || {
        Ok(match &contract {
            CompileContract::Tradeoff(contract) => {
                prepared.compile_for_preference_decision(contract, &ctx)
            }
            CompileContract::Ordinary(contract) => {
                prepared.compile_for_contract_decision(contract, &ctx)
            }
        })
    })?;
    compiled_reply(outcome)
}

/// Compile a decision across preferences, or an ordinary decision contract sent as
/// `{"ordinary": ...}`, whose quantities are the outcomes of several prepared studies, one
/// outcome per study, under the declared dependence (`{kind, draws, seed, cross}`).
#[pyfunction]
#[pyo3(signature = (studies, contract_json, dependence_json, *, seed=0, memory_bytes=None, cancel=None))]
fn preference_compile_across_studies(
    py: Python<'_>,
    studies: Vec<PyRef<'_, crate::prepared_api::PyPreparedAnalysis>>,
    contract_json: &str,
    dependence_json: &str,
    seed: u64,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<CompiledReply> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let contract = match compile_contract_from(contract_json)? {
        Ok(contract) => contract,
        Err(refused) => return Ok((None, Some(refused))),
    };
    let (dependence, cross) = dependence_from(dependence_json)?;
    let ctx = crate::transport_common::execution_context(seed, memory_bytes, cancel);
    let prepared: Vec<_> = studies.iter().map(|study| Arc::clone(&study.inner)).collect();
    drop(studies);
    let outcome = crate::detach_catch(py, move || {
        let handles: Vec<&antecedent::PreparedStudy> = prepared.iter().map(AsRef::as_ref).collect();
        Ok(match &contract {
            CompileContract::Tradeoff(contract) => {
                compile_preference_decision_across_prepared_studies(
                    &handles,
                    contract,
                    (dependence, &cross),
                    &ctx,
                )
            }
            CompileContract::Ordinary(contract) => {
                compile_contract_decision_across_prepared_studies(
                    &handles,
                    contract,
                    (dependence, &cross),
                    &ctx,
                )
            }
        })
    })?;
    compiled_reply(outcome)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    learning::register(m)?;
    m.add_class::<PyCompiledPreferenceDecision>()?;
    m.add_function(wrap_pyfunction!(preference_compile_for_study, m)?)?;
    m.add_function(wrap_pyfunction!(preference_curve_shape_relations, m)?)?;
    m.add_function(wrap_pyfunction!(preference_relation_terms, m)?)?;
    m.add_function(wrap_pyfunction!(constraint_expression_wire, m)?)?;
    m.add_function(wrap_pyfunction!(preference_compile_across_studies, m)?)?;
    m.add_function(wrap_pyfunction!(preference_experiment_source, m)?)?;
    m.add_function(wrap_pyfunction!(preference_experiment_quantity, m)?)?;
    m.add_function(wrap_pyfunction!(preference_chain_joint_law, m)?)?;
    m.add_function(wrap_pyfunction!(preference_joint_law_of, m)?)?;
    m.add_function(wrap_pyfunction!(preference_model_describe, m)?)?;
    m.add_function(wrap_pyfunction!(preference_contract_describe, m)?)?;
    m.add_function(wrap_pyfunction!(preference_claim_source, m)?)?;
    m.add_function(wrap_pyfunction!(preference_claim_joint_artifact, m)?)?;
    m.add_class::<PreparedTradeoff>()?;
    m.add_function(wrap_pyfunction!(prepare_preferences, m)?)?;
    m.add_function(wrap_pyfunction!(decide_preferences_joint, m)?)?;
    m.add_function(wrap_pyfunction!(decide_preferences_means, m)?)?;
    m.add_function(wrap_pyfunction!(decide_preferences_structures, m)?)?;
    m.add_function(wrap_pyfunction!(export_preference_decision, m)?)?;
    m.add_function(wrap_pyfunction!(replay_preference_decision, m)?)?;
    m.add_function(wrap_pyfunction!(table_content_identity, m)?)
}

#[cfg(test)]
mod supplied_execution_tests {
    use antecedent::analysis::preference_decision::OutcomeDependence;
    use antecedent::graph::{Dag, DenseNodeId};
    use antecedent::prelude::{CausalQuery, ExecutionContext, TabularData, VariableId};
    use antecedent::query::{ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery};
    use antecedent::scientific::QuantityRole;
    use antecedent::{RefuteSuite, Study};
    use pyo3::types::PyList;

    use super::*;
    use crate::response_api::{NativeResponseAuthority, response_result};

    fn curve(name: &str, slope: f64) -> Study {
        let t: Vec<_> = (0..80).map(|i| f64::from(i) / 40.0).collect();
        let y: Vec<_> = t.iter().map(|dose| dose * slope).collect();
        let data =
            TabularData::from_f64_columns([("t", t.as_slice()), (name, y.as_slice())]).unwrap();
        let mut graph = Dag::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        Study::tabular(data)
            .graph(graph)
            .query(CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: VariableId::from_raw(1),
                treatment: ContinuousDomain::new(
                    VariableId::from_raw(0),
                    GridSpec::Values(Arc::from([0.5, 1.5])),
                ),
            })))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
    }

    #[test]
    fn python_list_checks_the_execution_of_its_second_child() {
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                let ctx = ExecutionContext::for_tests(11);
                let other = ExecutionContext::for_tests(99);
                let [first, second] = [curve("first", 1.0), curve("second", 2.0)];
                let action = |name: &str| {
                    let quantity = ScientificQuantityWire::from(&ScientificQuantity {
                        variable_id: name.into(),
                        variable_name: name.into(),
                        role: QuantityRole::Outcome,
                        units: "units".into(),
                        population_id: "target".into(),
                        regime_id: "do(t=0.5)".into(),
                        horizon: 0,
                        functional_id: "mean".into(),
                        conditioning: vec![],
                        transform_id: "identity".into(),
                    });
                    json!({
                        "id": name,
                        "kind": "intervention",
                        "inputs": [quantity],
                        "utility": {"input": 0},
                    })
                };
                let declaration = json!({
                    "version": 1,
                    "actions": [action("first"), action("second")],
                    "utility_units": "units",
                    "criterion": "posterior_expected_utility",
                    "constraints": [],
                    "target_population": "target",
                    "horizon": 0,
                    "structural_policy": "report_only",
                });
                let contract = contract_from_json_refusal_within(&declaration.to_string(), &crate::transport_common::execution_context(0, None, None)).unwrap();
                let prepared = [first.prepare(&ctx).unwrap(), second.prepare(&ctx).unwrap()];
                let compiled = compile_contract_decision_across_prepared_studies(
                    &[&prepared[0], &prepared[1]],
                    &contract,
                    (OutcomeDependence::Undeclared, &[]),
                    &ctx,
                )
                .unwrap();
                let compiled = Arc::new(compiled);

                Python::initialize();
                Python::attach(|py| {
                    let make_child = |index: usize, context: &ExecutionContext| {
                        let prepared = Arc::new(
                            compiled.structures()[index].prepared().unwrap().clone(),
                        );
                        let result = prepared.estimate_retained(context).unwrap();
                        let response = result.response().unwrap().clone();
                        let name = contract.actions[index].id.clone();
                        let names = [String::from("t"), name.clone()];
                        let schema = prepared.schema().clone();
                        let mut child = response_result(
                            response.clone(),
                            None,
                            vec![names[0].clone()],
                            vec![name],
                            vec![],
                            &names,
                            None,
                        )
                        .unwrap();
                        child.authority = Some(Arc::new(NativeResponseAuthority {
                            response,
                            prepared,
                            schema,
                            result: Arc::new(result),
                            context: context.clone(),
                        }));
                        Py::new(py, child).unwrap()
                    };
                    let route = Py::new(
                        py,
                        PyCompiledPreferenceDecision { inner: Arc::clone(&compiled) },
                    )
                    .unwrap();
                    let first = make_child(0, &ctx);
                    let run = |second| {
                        let supplied = PyList::new(py, [first.clone_ref(py), second]).unwrap();
                        route
                            .bind(py)
                            .call_method1("execute_supplied", (supplied, py.None(), "{}"))
                            .unwrap()
                            .get_item(1)
                            .unwrap()
                    };

                    assert!(run(make_child(1, &ctx)).is_none());
                    let refusal: String = run(make_child(1, &other)).extract().unwrap();
                    let refusal: serde_json::Value = serde_json::from_str(&refusal).unwrap();
                    assert_eq!(
                        refusal["detail"],
                        antecedent::reason::reason_details::preference_compile::EXECUTED_PROGRAM_MISMATCH,
                    );
                });
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
