//! Exact finite posterior from row-identified, partially observed joint data.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::observation_posterior::{FiniteBayesInput, finite_posterior};
use super::supplied_identity::{Declaration, Wire};
use super::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_contract::InferenceBasis;
use antecedent_contract::evidence_ledger::ObservationId;
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::observation_query_artifact::ObservationResultWire;
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_stats::result_law::LawEvidence;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// One named categorical variable and its ordered levels.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variable {
    /// Stable variable identity.
    pub id: String,
    /// Stable scientific role of the observed variable.
    pub role: String,
    /// Distinct categorical levels in declared order.
    pub levels: Vec<String>,
}
/// One actual participant, represented once; absent fields are marginalized.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    /// Population this observation represents.
    pub population: String,
    /// Stable observation-key namespace.
    pub namespace: String,
    /// Stable participant key.
    pub key: String,
    /// Per-variable level indices; absent values are marginalized.
    pub values: Vec<Option<u16>>,
}
/// One output probability: the probability that a variable equals one named level.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    /// Index of the projected variable.
    pub variable: usize,
    /// Index of the event level.
    pub level: usize,
    /// Scientific coordinate for the projected event probability.
    pub quantity: ScientificQuantityWire,
}
/// Complete finite-model source. The model and sampling premises are declared, not verified.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Population order used by each hypothesis's tables.
    pub populations: Vec<String>,
    /// Population whose projected quantities are delivered.
    pub target_population: String,
    /// Explicit participant sampling assumption.
    pub iid_assumption: String,
    /// Explicit assumption justifying marginalization of missing fields.
    pub missingness_assumption: String,
    /// Declared relationship across populations when more than one is present.
    pub transport_assumption: Option<String>,
    /// Categorical variables in table order.
    pub variables: Vec<Variable>,
    /// Original observed participants, each retained once.
    pub rows: Vec<Row>,
    /// Each hypothesis carries one joint table per population, in the declared order.
    pub hypotheses: Vec<Vec<Vec<f64>>>,
    /// Prior probability per hypothesis.
    pub prior: Vec<f64>,
    /// Decision-facing target quantities.
    pub projections: Vec<Projection>,
    /// Optional independently retained measurement producer and coordinate mapping.
    #[serde(default)]
    pub measurement: Option<MeasurementBinding>,
}

/// Bind the measurement's original survey and paired validation rows to model variables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementBinding {
    /// Original measurement artifact bytes.
    pub artifact: Vec<u8>,
    /// Independently retained measurement artifact byte identity.
    pub retained_identity: String,
    /// Independently retained measurement model identity.
    pub model_identity: String,
    /// Reference construct variable index.
    pub reference_variable: usize,
    /// Recorded indicator variable index.
    pub recorded_variable: usize,
    /// Level indices corresponding to binary zero and one.
    pub reference_levels: [u16; 2],
    /// Level indices for binary recorded zero and one.
    pub recorded_levels: [u16; 2],
    /// Population of the original calibration participants.
    pub validation_population: String,
}

/// A typed refusal: a registered reason code, a namespaced `finite_joint_observation.*` detail and the message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Refusal {
    /// Registered runtime reason code.
    pub code: &'static str,
    /// Namespaced detail, `finite_joint_observation.<rule>`.
    pub detail: &'static str,
    /// What was refused.
    pub message: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.detail, self.message)
    }
}

impl std::error::Error for Refusal {}

fn refuse(detail: &'static str, message: impl Into<String>) -> Refusal {
    use antecedent_core::reason_details::finite_joint_observation as details;
    let code = if detail == details::CANCELLED {
        antecedent_core::reason_code!("cancelled_no_claim")
    } else if detail == details::BOUNDS_EXCEEDED {
        antecedent_core::reason_code!("route_not_supported")
    } else if detail == details::PROJECTION_MISMATCH {
        antecedent_core::reason_code!("quantity_semantics_mismatch")
    } else {
        antecedent_core::reason_code!("invalid_argument")
    };
    Refusal { code, detail, message: message.into() }
}

impl From<&str> for Refusal {
    fn from(message: &str) -> Self {
        refuse(
            antecedent_core::reason_details::finite_joint_observation::INVALID_DECLARATION,
            message,
        )
    }
}

impl From<String> for Refusal {
    fn from(message: String) -> Self {
        refuse(
            antecedent_core::reason_details::finite_joint_observation::INVALID_DECLARATION,
            message,
        )
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Used as a map_err function item, which receives the refusal by value."
)]
fn family_refusal(refusal: antecedent_core::NotSupported) -> Refusal {
    Refusal { code: refusal.code(), detail: refusal.detail, message: refusal.message().to_string() }
}

/// Exact finite posterior and its aligned, weighted law, conditional on the declared model.
pub struct ResultLaw {
    /// Aligned weighted posterior law.
    pub law: DistributionArtifact,
    /// Identity of the complete original input.
    pub source_identity: String,
}

/// The question the finite joint posterior answers: every declared field of the request. The
/// measurement artifact's bytes are identified by their retained and model identities.
fn evaluate_question(request: &Request) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.finite_joint_observation.evaluate.v2");
    d.field("populations", &request.populations)
        .field("target_population", &request.target_population)
        .field("iid_assumption", &request.iid_assumption)
        .field("missingness_assumption", &request.missingness_assumption)
        .field("transport_assumption", &request.transport_assumption)
        .field("variables", &Wire(&request.variables))
        .field("rows", &Wire(&request.rows))
        .field("hypotheses", &request.hypotheses)
        .field("prior", &request.prior)
        .field("projections", &Wire(&request.projections));
    match &request.measurement {
        None => {
            d.field("measurement", &None::<String>);
        }
        Some(binding) => {
            d.field("measurement", &Some(&binding.retained_identity))
                .field("measurement_model", &binding.model_identity)
                .field("reference_variable", &binding.reference_variable)
                .field("recorded_variable", &binding.recorded_variable)
                .field("reference_levels", &binding.reference_levels.map(u64::from).to_vec())
                .field("recorded_levels", &binding.recorded_levels.map(u64::from).to_vec())
                .field("validation_population", &binding.validation_population);
        }
    }
    d.finish()
}

/// Evaluate using the existing finite-posterior owner. Participant keys are not inferred.
/// # Errors
/// Invalid model, duplicate participant, incompatible coordinates, impossible data or cancellation.
pub fn evaluate(request: &Request, ctx: &ExecutionContext) -> Result<ResultLaw, Refusal> {
    // The program question encodes the whole declaration, so charge its size first.
    let table_values = request
        .hypotheses
        .iter()
        .flatten()
        .fold(0_usize, |total, table| total.saturating_add(table.len()));
    let rendered_values = (table_values as u128).saturating_add(
        (request.rows.len() as u128).saturating_mul(request.variables.len().max(1) as u128),
    );
    if rendered_values > u128::from(ctx.composition_work_limit())
        || ctx
            .memory_limit_bytes()
            .is_some_and(|limit| rendered_values.saturating_mul(16) > u128::from(limit))
    {
        return Err(refuse(
            antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
            "finite joint source declaration exceeds the execution resource limits",
        ));
    }
    let (_scoped, publication) = enter_family(
        ctx,
        ProgramCell::FiniteJointObservationDecision,
        "antecedent.analysis.finite_joint_observation.evaluate",
        evaluate_question(request),
    )
    .map_err(family_refusal)?;
    // The finite posterior seals its own observation query, a public builder: it runs under the
    // caller's context, as a program scope would refuse it as a re-entry.
    publication.finish(evaluate_declared(request, ctx))
}

#[allow(
    clippy::too_many_lines,
    reason = "One sequential declaration check, enumeration and law construction that shares its locals."
)]
fn evaluate_declared(request: &Request, ctx: &ExecutionContext) -> Result<ResultLaw, Refusal> {
    if request.populations.is_empty()
        || request.populations.iter().any(|name| name.trim().is_empty())
        || request.populations.iter().collect::<BTreeSet<_>>().len() != request.populations.len()
        || !request.populations.contains(&request.target_population)
        || request.target_population.trim().is_empty()
        || request.iid_assumption.trim().is_empty()
        || request.missingness_assumption.trim().is_empty()
        || (request.populations.len() > 1
            && request.transport_assumption.as_ref().is_none_or(|s| s.trim().is_empty()))
        || request.variables.is_empty()
        || request.rows.is_empty()
        || request.hypotheses.len() < 2
        || request.prior.len() != request.hypotheses.len()
        || request.projections.is_empty()
    {
        return Err(refuse(
            antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
            "finite joint source declaration is incomplete",
        ));
    }
    let mut names = BTreeSet::new();
    let mut cells = 1_usize;
    let mut patterns = 1_usize;
    for var in &request.variables {
        if var.id.trim().is_empty()
            || !names.insert(&var.id)
            || !matches!(
                var.role.as_str(),
                "outcome" | "covariate" | "treatment" | "mediator" | "selection"
            )
            || var.levels.len() < 2
            || var.levels.iter().any(|v| v.trim().is_empty())
            || var.levels.iter().collect::<BTreeSet<_>>().len() != var.levels.len()
        {
            return Err("finite joint variables or levels are invalid".into());
        }
        cells = cells.saturating_mul(var.levels.len());
        patterns = patterns.saturating_mul(var.levels.len() + 1);
    }
    // Hypothesis tables, observation alphabet and per-row likelihood terms, charged as work
    // before any table is allocated or enumerated.
    let alphabet = (patterns as u128).saturating_mul(request.populations.len() as u128);
    let hypotheses = request.hypotheses.len() as u128;
    let table_work = (cells as u128)
        .saturating_mul(request.populations.len() as u128)
        .saturating_mul(hypotheses)
        .saturating_add(alphabet.saturating_mul(hypotheses))
        .saturating_add((request.rows.len() as u128).saturating_mul(hypotheses));
    if table_work > u128::from(ctx.composition_work_limit()) {
        return Err(refuse(
            antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
            "finite joint table exceeds the composition work limit",
        ));
    }
    let alphabet = alphabet as usize;
    for hypothesis in &request.hypotheses {
        if hypothesis.len() != request.populations.len()
            || hypothesis.iter().any(|table| {
                table.len() != cells
                    || table.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0)
                    || (table.iter().sum::<f64>() - 1.0).abs() > 1e-10
            })
        {
            return Err(
                "each hypothesis must supply a normalized joint law for every population".into()
            );
        }
    }
    let quote = (alphabet as u64)
        .saturating_mul(request.hypotheses.len() as u64)
        .saturating_mul(16)
        .saturating_add((request.rows.len() as u64).saturating_mul(512))
        .saturating_add(
            (cells as u64)
                .saturating_mul(request.populations.len() as u64)
                .saturating_mul(request.hypotheses.len() as u64)
                .saturating_mul(24),
        )
        .saturating_add(
            request
                .measurement
                .as_ref()
                .map_or(0, |binding| (binding.artifact.len() as u64).saturating_mul(4)),
        )
        .saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(refuse(
            antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
            "finite joint source exceeds memory limit",
        ));
    }
    let _admission = ctx.acquire_admission(0, quote).map_err(|error| {
        refuse(
            antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
            error.to_string(),
        )
    })?;
    if ctx.cancellation.is_cancelled() {
        return Err(refuse(
            antecedent_core::reason_details::finite_joint_observation::CANCELLED,
            "finite joint source cancelled",
        ));
    }
    let mut keys = BTreeSet::new();
    let mut observations = Vec::with_capacity(request.rows.len());
    for row in &request.rows {
        let observation_id = ObservationId::from_key(&row.namespace, row.key.as_bytes());
        if row.namespace.trim().is_empty()
            || row.key.trim().is_empty()
            || !keys.insert(observation_id)
            || row.values.len() != request.variables.len()
            || row.values.iter().all(Option::is_none)
        {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::DUPLICATE_PARTICIPANT,
                "participant identity, uniqueness or observation shape invalid",
            ));
        }
        let mut code = 0_usize;
        for (value, var) in row.values.iter().zip(&request.variables) {
            let digit = match value {
                None => 0,
                Some(value) if usize::from(*value) < var.levels.len() => usize::from(*value) + 1,
                _ => return Err("observed level outside declared variable".into()),
            };
            code = code * (var.levels.len() + 1) + digit;
        }
        let population = request
            .populations
            .iter()
            .position(|name| name == &row.population)
            .ok_or("row population is not declared")?;
        observations.push(format!("o{}", population * patterns + code));
    }
    if let Some(binding) = &request.measurement {
        if binding.reference_variable >= request.variables.len()
            || binding.recorded_variable >= request.variables.len()
            || binding.reference_variable == binding.recorded_variable
            || request.variables[binding.reference_variable].levels.len() != 2
            || request.variables[binding.recorded_variable].levels.len() != 2
            || binding.reference_levels[0] == binding.reference_levels[1]
            || binding.recorded_levels[0] == binding.recorded_levels[1]
            || binding.reference_levels.iter().any(|v| {
                usize::from(*v) >= request.variables[binding.reference_variable].levels.len()
            })
            || binding.recorded_levels.iter().any(|v| {
                usize::from(*v) >= request.variables[binding.recorded_variable].levels.len()
            })
        {
            return Err("measurement binding is invalid".into());
        }
        let retained =
            antecedent_io::RetainedArtifactIdentity::from_hex(&binding.retained_identity)
                .map_err(|e| e.to_string())?;
        antecedent_io::bind_retained_artifact(&binding.artifact, &retained)
            .map_err(|e| e.to_string())?;
        let measurement = super::measurement_model::consume_measurement_model_artifact(
            &binding.artifact,
            &binding.model_identity,
        )
        .map_err(|e| e.to_string())?;
        let source = measurement
            .binary_observation_rows()
            .ok_or("measurement has no retained participant rows")?;
        let validation =
            source.validation.as_ref().ok_or("measurement has no retained validation rows")?;
        if measurement.model().construct.id != request.variables[binding.reference_variable].id
            || measurement.model().indicator.id != request.variables[binding.recorded_variable].id
            || measurement.model().binding.population_id != request.target_population
            || !request.populations.contains(&binding.validation_population)
        {
            return Err("measurement construct or population differs from the joint model".into());
        }
        // A transported calibration receipt states that sensitivity and specificity
        // carry between the validation and target populations. Enforce that same
        // invariance in every finite joint hypothesis, rather than relabelling a
        // target table whose conditional measurement law differs.
        let source_population = request
            .populations
            .iter()
            .position(|name| name == &binding.validation_population)
            .ok_or("validation population missing from model")?;
        let target_population = request
            .populations
            .iter()
            .position(|name| name == &request.target_population)
            .ok_or("target population missing from model")?;
        if source_population != target_population {
            for hypothesis in &request.hypotheses {
                let mut margins = [[[0.0_f64; 2]; 2]; 2];
                for (side, population) in
                    [source_population, target_population].into_iter().enumerate()
                {
                    for (cell, probability) in hypothesis[population].iter().copied().enumerate() {
                        let mut digits = vec![0_usize; request.variables.len()];
                        let mut remaining = cell;
                        for i in (0..digits.len()).rev() {
                            digits[i] = remaining % request.variables[i].levels.len();
                            remaining /= request.variables[i].levels.len();
                        }
                        let reference = binding
                            .reference_levels
                            .iter()
                            .position(|value| {
                                usize::from(*value) == digits[binding.reference_variable]
                            })
                            .ok_or("reference variable has an unbound level")?;
                        let recorded = binding
                            .recorded_levels
                            .iter()
                            .position(|value| {
                                usize::from(*value) == digits[binding.recorded_variable]
                            })
                            .ok_or("recorded variable has an unbound level")?;
                        margins[side][reference][recorded] += probability;
                    }
                }
                for reference in 0..2 {
                    let source = margins[0][reference].iter().sum::<f64>();
                    let target = margins[1][reference].iter().sum::<f64>();
                    if source <= 0.0
                        || target <= 0.0
                        || (margins[0][reference][1] / source - margins[1][reference][1] / target)
                            .abs()
                            > 1e-10
                    {
                        return Err(refuse(antecedent_core::reason_details::finite_joint_observation::TRANSPORT_INVARIANCE, "joint hypothesis violates the retained measurement transport invariance"));
                    }
                }
            }
        }
        let lookup = |namespace: &str, key: &str| {
            request.rows.iter().find(|row| row.namespace == namespace && row.key == key)
        };
        for (key, recorded) in &source.rows {
            let row = lookup(&source.namespace, key)
                .ok_or("measurement survey row missing from joint source")?;
            if row.population != request.target_population
                || row.values[binding.recorded_variable]
                    != Some(binding.recorded_levels[usize::from(*recorded)])
            {
                return Err(refuse(
                    antecedent_core::reason_details::finite_joint_observation::MEASUREMENT_MISMATCH,
                    "measurement survey value differs from joint source",
                ));
            }
        }
        for (key, reference, recorded) in &validation.rows {
            let row = lookup(&validation.namespace, key)
                .ok_or("measurement validation row missing from joint source")?;
            if row.population != binding.validation_population
                || row.values[binding.reference_variable]
                    != Some(binding.reference_levels[usize::from(*reference)])
                || row.values[binding.recorded_variable]
                    != Some(binding.recorded_levels[usize::from(*recorded)])
            {
                return Err(refuse(
                    antecedent_core::reason_details::finite_joint_observation::MEASUREMENT_MISMATCH,
                    "measurement validation values differ from joint source",
                ));
            }
        }
    }
    let mut coordinates = Vec::with_capacity(request.projections.len());
    for projection in &request.projections {
        let variable =
            request.variables.get(projection.variable).ok_or("projection variable missing")?;
        if projection.level >= variable.levels.len() {
            return Err("projection level missing".into());
        }
        let quantity: antecedent_contract::ScientificQuantity =
            projection.quantity.clone().try_into().map_err(str::to_owned)?;
        let expected = format!("probability={}", variable.levels[projection.level]);
        let role_matches = matches!(
            (variable.role.as_str(), quantity.role),
            ("outcome", antecedent_contract::QuantityRole::Outcome)
                | ("covariate", antecedent_contract::QuantityRole::Covariate)
                | ("treatment", antecedent_contract::QuantityRole::Treatment)
                | ("mediator", antecedent_contract::QuantityRole::Mediator)
                | ("selection", antecedent_contract::QuantityRole::Selection)
        );
        if !role_matches
            || quantity.variable_id != variable.id
            || quantity.population_id != request.target_population
            || quantity.regime_id != "observational"
            || quantity.units != "probability"
            || quantity.functional_id != expected
            || quantity.horizon != 0
            || !quantity.conditioning.is_empty()
            || quantity.transform_id != "identity"
        {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::PROJECTION_MISMATCH,
                "projection quantity does not bind the declared event and target",
            ));
        }
        coordinates.push(quantity);
    }
    // Every full joint cell contributes once to every missingness mask. Dividing by 2^d
    // creates a normalized observation alphabet without changing posterior odds, because
    // the observed mask is conditioned on and its probability is hypothesis-invariant.
    let mask_weight =
        1.0 / ((1_usize << request.variables.len()) * request.populations.len()) as f64;
    let mut likelihood = Vec::with_capacity(alphabet * request.hypotheses.len());
    let target_index = request
        .populations
        .iter()
        .position(|name| name == &request.target_population)
        .ok_or("target population missing")?;
    let mut draws = Vec::with_capacity(request.hypotheses.len() * request.projections.len());
    for hypothesis in &request.hypotheses {
        if ctx.cancellation.is_cancelled() {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::CANCELLED,
                "finite joint source cancelled",
            ));
        }
        let mut projected = vec![0.0; request.projections.len()];
        for (population, table) in hypothesis.iter().enumerate() {
            let mut mass = vec![0.0; patterns];
            for (cell, probability) in table.iter().copied().enumerate() {
                let mut digits = vec![0_usize; request.variables.len()];
                let mut remaining = cell;
                for i in (0..digits.len()).rev() {
                    digits[i] = remaining % request.variables[i].levels.len();
                    remaining /= request.variables[i].levels.len();
                }
                if population == target_index {
                    for (j, projection) in request.projections.iter().enumerate() {
                        if digits[projection.variable] == projection.level {
                            projected[j] += probability;
                        }
                    }
                }
                for mask in 0..(1_usize << digits.len()) {
                    let mut code = 0_usize;
                    for (i, digit) in digits.iter().enumerate() {
                        code = code * (request.variables[i].levels.len() + 1)
                            + if mask & (1 << i) == 0 { 0 } else { digit + 1 };
                    }
                    mass[code] += probability * mask_weight;
                }
            }
            likelihood.extend(mass);
        }
        draws.extend(projected);
    }
    let input = FiniteBayesInput {
        hypotheses: (0..request.hypotheses.len()).map(|i| format!("h{i}")).collect(),
        prior: request.prior.clone(),
        observation_levels: (0..alphabet).map(|i| format!("o{i}")).collect(),
        likelihood,
    };
    let claim = finite_posterior(&input, &observations, InferenceBasis::DeclaredModel, ctx)
        .map_err(|e| e.to_string())?;
    let ObservationResultWire::FinitePosterior { posterior, .. } = claim.result() else {
        return Err("finite posterior result changed kind".into());
    };
    if posterior.len() != request.hypotheses.len()
        || posterior.iter().enumerate().any(|(i, (name, _))| name != &format!("h{i}"))
    {
        return Err("finite posterior order changed".into());
    }
    let weights = posterior.iter().map(|(_, bits)| f64::from_bits(*bits)).collect();
    let source_bytes = antecedent_io::to_cbor(request).map_err(|e| e.to_string())?;
    let source_identity = CanonicalWriter::new("antecedent.finite_joint_observation.v1")
        .bytes(&source_bytes)
        .finish_hex();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::ParameterPosterior,
        &coordinates,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: source_identity.clone(),
            provider_id: "antecedent.finite_joint_observation".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: source_identity.clone(),
            causal_contract_id: source_identity.clone(),
        },
    )
    .map_err(|e| e.to_string())?;
    // The posterior is conditioned on the recorded rows. Each row's observation
    // identity is the one the ledger already uses for that row.
    let evidence = LawEvidence::declared(keys.iter().map(ObservationId::digest).collect());
    let law = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [request.hypotheses.len(), request.projections.len()],
            weights: Some(weights),
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .map(|artifact| artifact.with_evidence(evidence))
    .map_err(|e| e.to_string())?;
    Ok(ResultLaw { law, source_identity })
}

/// Portable receipt binding the exact row/model input and original decision.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionReceipt {
    version: u8,
    request: Request,
    contract: Vec<u8>,
    contract_identity: String,
    source_identity: String,
    program_identity: String,
    result_identity: String,
    digest: String,
}

impl DecisionReceipt {
    /// Original retained finite model, participants and evidence link.
    #[must_use]
    pub const fn request(&self) -> &Request {
        &self.request
    }

    /// Original decision contract re-read from its bound artifact.
    /// # Errors
    /// The stored original decision cannot be decoded or its identity changed.
    pub fn contract(
        &self,
    ) -> Result<antecedent_design::decision_contract::DecisionContract, String> {
        Ok(antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
            &self.contract,
            &self.contract_identity,
        )
        .map_err(|error| error.to_string())?
        .contract()
        .clone())
    }

    fn identity(&self) -> Result<String, String> {
        let mut copy = self.clone();
        copy.digest.clear();
        let bytes = antecedent_io::to_cbor(&copy).map_err(|error| error.to_string())?;
        Ok(CanonicalWriter::new("antecedent.finite_joint_decision_receipt.v1")
            .bytes(&bytes)
            .finish_hex())
    }

    /// Run the existing finite-posterior and ordinary compiled decision owners.
    ///
    /// # Errors
    /// A declaration, source-demand, resource, compilation or execution refusal.
    pub fn produce(
        request: Request,
        contract: antecedent_design::decision_contract::DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<
        (Self, antecedent_design::decision_eval::DecisionResult, DistributionArtifact),
        Refusal,
    > {
        use super::claim_decision_programs::{ContractSource, compile_contract_decision};
        use super::program_handle::CompiledProgramHandle;
        use antecedent_design::decision_artifact::{
            DecisionContractArtifact, decision_result_fingerprint, source_digest,
        };
        let model_cells = request
            .hypotheses
            .iter()
            .flat_map(|hypothesis| hypothesis.iter())
            .fold(0_u64, |sum, table| sum.saturating_add(table.len() as u64));
        let quote = model_cells
            .saturating_mul(32)
            .saturating_add((request.rows.len() as u64).saturating_mul(2048))
            .saturating_add(
                request
                    .measurement
                    .as_ref()
                    .map_or(0, |binding| (binding.artifact.len() as u64).saturating_mul(4)),
            )
            .saturating_add(64 * 1024);
        if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
                "finite joint receipt exceeds memory limit",
            ));
        }
        let _receipt_admission = ctx.acquire_admission(0, quote).map_err(|error| {
            refuse(
                antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
                format!("finite joint receipt admission: {error}"),
            )
        })?;
        let artifact =
            DecisionContractArtifact::new(contract.clone()).map_err(|error| error.to_string())?;
        let contract_identity = artifact.identity().to_owned();
        let contract_bytes = artifact
            .to_bytes("finite-joint-original-decision")
            .map_err(|error| error.to_string())?;
        let source = evaluate(&request, ctx)?;
        let program =
            compile_contract_decision(contract, ContractSource::Law(source.law.clone()), ctx)
                .map_err(|error| error.to_string())?;
        let program_identity = program.program().identity().to_hex();
        let result = program.execute(ctx).map_err(|error| error.to_string())?;
        let result_identity = decision_result_fingerprint(&result, &source_digest(&source.law))
            .map_err(|error| error.to_string())?;
        let mut receipt = Self {
            version: 1,
            request,
            contract: contract_bytes,
            contract_identity,
            source_identity: source.source_identity,
            program_identity,
            result_identity,
            digest: String::new(),
        };
        receipt.digest = receipt.identity()?;
        Ok((receipt, result, source.law))
    }

    /// Encode a bounded receipt; retain the identity of its bytes independently.
    /// # Errors
    /// Encoding or size refusal.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Refusal> {
        antecedent_io::to_cbor(self).map_err(|error| Refusal::from(error.to_string()))
    }

    /// Bind independently retained receipt bytes and replay all model, row and decision inputs.
    /// A caller must independently verify a supplied measurement binding against its
    /// retained transport receipt before passing it. Bare Rust declarations do not
    /// authenticate that transport provenance.
    /// # Errors
    /// Identity, decoding, source, decision, resource or replay mismatch.
    pub fn consume_expecting(
        bytes: &[u8],
        retained: &antecedent_io::RetainedArtifactIdentity,
        expected_measurement: Option<&MeasurementBinding>,
        ctx: &ExecutionContext,
    ) -> Result<
        (Self, antecedent_design::decision_eval::DecisionResult, DistributionArtifact),
        Refusal,
    > {
        use antecedent_design::decision_artifact::DecisionContractArtifact;
        antecedent_io::bind_retained_artifact(bytes, retained).map_err(|error| {
            refuse(
                antecedent_core::reason_details::finite_joint_observation::RECEIPT_MISMATCH,
                error.to_string(),
            )
        })?;
        let quote = antecedent_io_core::artifact_admission::admission_bytes(bytes)
            .saturating_add(64 * 1024);
        if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
                "finite joint receipt exceeds memory limit",
            ));
        }
        let _decode_admission = ctx.acquire_admission(0, quote).map_err(|error| {
            refuse(
                antecedent_core::reason_details::finite_joint_observation::BOUNDS_EXCEEDED,
                format!("finite joint receipt admission: {error}"),
            )
        })?;
        let receipt: Self = antecedent_io::from_cbor(bytes).map_err(|error| {
            refuse(
                antecedent_core::reason_details::finite_joint_observation::RECEIPT_MISMATCH,
                error.to_string(),
            )
        })?;
        if receipt.version != 1 || receipt.digest != receipt.identity()? {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::RECEIPT_MISMATCH,
                "finite joint receipt identity differs",
            ));
        }
        if receipt.request.measurement.as_ref() != expected_measurement {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::RECEIPT_MISMATCH,
                "measurement bridge binding changed",
            ));
        }
        let contract =
            DecisionContractArtifact::from_bytes(&receipt.contract, &receipt.contract_identity)
                .map_err(|error| {
                    refuse(
                        antecedent_core::reason_details::finite_joint_observation::RECEIPT_MISMATCH,
                        error.to_string(),
                    )
                })?
                .contract()
                .clone();
        let (again, result, law) = Self::produce(receipt.request.clone(), contract, ctx)?;
        if again.digest != receipt.digest
            || again.source_identity != receipt.source_identity
            || again.program_identity != receipt.program_identity
            || again.result_identity != receipt.result_identity
        {
            return Err(refuse(
                antecedent_core::reason_details::finite_joint_observation::RECEIPT_MISMATCH,
                "finite joint decision replay differs",
            ));
        }
        Ok((receipt, result, law))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_contract::{QuantityRole, ScientificQuantity};

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one fixture, its enumeration and its replay read in order"
    )]
    fn joint_partial_observations_match_independent_enumeration() {
        use antecedent_design::decision_contract::{
            ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
            UtilityExpr,
        };
        let quantity = ScientificQuantity {
            variable_id: "behavior".into(),
            variable_name: "Behavior".into(),
            role: QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "target".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "probability=1".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        };
        let mut request = Request {
            populations: vec!["target".into()],
            target_population: "target".into(),
            iid_assumption: "iid participants".into(),
            missingness_assumption: "the observed masks are ignorable".into(),
            transport_assumption: None,
            variables: vec![
                Variable {
                    id: "reference".into(),
                    role: "outcome".into(),
                    levels: vec!["0".into(), "1".into()],
                },
                Variable {
                    id: "behavior".into(),
                    role: "outcome".into(),
                    levels: vec!["0".into(), "1".into()],
                },
            ],
            rows: vec![
                Row {
                    population: "target".into(),
                    namespace: "people".into(),
                    key: "a".into(),
                    values: vec![Some(1), Some(1)],
                },
                Row {
                    population: "target".into(),
                    namespace: "people".into(),
                    key: "b".into(),
                    values: vec![None, Some(1)],
                },
            ],
            hypotheses: vec![vec![vec![0.4, 0.1, 0.1, 0.4]], vec![vec![0.1, 0.2, 0.2, 0.5]]],
            prior: vec![0.5, 0.5],
            measurement: None,
            projections: vec![Projection {
                variable: 1,
                level: 1,
                quantity: ScientificQuantityWire::from(&quantity),
            }],
        };
        let got = evaluate(&request, &ExecutionContext::for_tests(0)).unwrap();
        assert_eq!(
            got.law.evidence(),
            &LawEvidence::declared(vec![
                ObservationId::from_key("people", b"a").digest(),
                ObservationId::from_key("people", b"b").digest(),
            ])
        );
        let weights = got.law.metadata().weights.as_ref().unwrap();
        assert!((weights[0] - 4.0 / 11.0).abs() < 1e-12);
        assert!((weights[1] - 7.0 / 11.0).abs() < 1e-12);
        assert!((got.law.draws()[0] - 0.5).abs() < 1e-12);
        assert!((got.law.draws()[1] - 0.7).abs() < 1e-12);
        let contract = DecisionContract {
            actions: vec![
                DecisionAction {
                    id: "hold".into(),
                    kind: ActionKind::External,
                    inputs: vec![quantity.clone()],
                    utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.5)),
                },
                DecisionAction {
                    id: "act".into(),
                    kind: ActionKind::External,
                    inputs: vec![quantity.clone()],
                    utility: UtilityExpr::Input(0),
                },
            ],
            utility_units: "probability".into(),
            criterion: DecisionCriterion::ThresholdProbability { threshold: 0.6 },
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::Maximin,
        };
        let ctx = ExecutionContext::for_tests(0);
        let (receipt, result, _) =
            DecisionReceipt::produce(request.clone(), contract, &ctx).unwrap();
        assert!((result.actions[1].value - 7.0 / 11.0).abs() < 1e-12);
        let bytes = receipt.to_bytes().unwrap();
        let retained = antecedent_io::RetainedArtifactIdentity::of_bytes(&bytes);
        let (_, replay, _) =
            DecisionReceipt::consume_expecting(&bytes, &retained, None, &ctx).unwrap();
        assert_eq!(replay.verdict, result.verdict);
        let mut changed = bytes.clone();
        changed.push(0);
        assert!(DecisionReceipt::consume_expecting(&changed, &retained, None, &ctx).is_err());
        request.rows[1].key = "a".into();
        assert!(evaluate(&request, &ExecutionContext::for_tests(0)).is_err());
        // A work ceiling below what the declared tables imply refuses with the bounds detail.
        request.rows[1].key = "b".into();
        let limited = ctx.with_composition_work_limit(1);
        assert!(evaluate(&request, &limited).err().unwrap().to_string().contains("exceeds"));
    }

    fn question_request() -> Request {
        Request {
            populations: vec!["target".into()],
            target_population: "target".into(),
            iid_assumption: "iid".into(),
            missingness_assumption: "mar".into(),
            transport_assumption: None,
            variables: vec![Variable {
                id: "x".into(),
                role: "outcome".into(),
                levels: vec!["0".into(), "1".into()],
            }],
            rows: vec![Row {
                population: "target".into(),
                namespace: "ns".into(),
                key: "a".into(),
                values: vec![Some(1)],
            }],
            hypotheses: vec![vec![vec![0.5, 0.5]], vec![vec![0.25, 0.75]]],
            prior: vec![0.5, 0.5],
            projections: vec![],
            measurement: None,
        }
    }

    #[test]
    fn the_evaluation_question_is_deterministic_and_binds_every_declared_field() {
        let base = evaluate_question(&question_request());
        assert_eq!(base, evaluate_question(&question_request()));
        let mut changed = question_request();
        changed.hypotheses[1][0][1] = 0.8;
        assert_ne!(base, evaluate_question(&changed));
        let mut changed = question_request();
        changed.prior = vec![0.4, 0.6];
        assert_ne!(base, evaluate_question(&changed));
        let mut changed = question_request();
        changed.rows[0].values = vec![Some(0)];
        assert_ne!(base, evaluate_question(&changed));
        let mut changed = question_request();
        changed.iid_assumption = "other".into();
        assert_ne!(base, evaluate_question(&changed));
        let mut bound = question_request();
        bound.measurement = Some(MeasurementBinding {
            artifact: vec![1],
            retained_identity: "retained".into(),
            model_identity: "model".into(),
            reference_variable: 0,
            recorded_variable: 0,
            reference_levels: [0, 1],
            recorded_levels: [0, 1],
            validation_population: "target".into(),
        });
        let with_binding = evaluate_question(&bound);
        assert_ne!(base, with_binding);
        if let Some(binding) = bound.measurement.as_mut() {
            binding.model_identity = "other".into();
        }
        assert_ne!(with_binding, evaluate_question(&bound));
    }
}
