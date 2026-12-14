//! Exact joint posterior for continuous, hierarchical and mixed-outcome supports, with
//! participant-identified evidence from several sources composed by stable identity.
//!
//! A support point carries named continuous parameters, one joint law over the categorical
//! fields and, for each Gaussian field, a conditional mean and standard deviation in every
//! categorical cell. The support is a retained set of prior draws or a deterministic grid with
//! exact prior weights. Every participant contributes one joint likelihood term at each
//! support point: the sum over compatible categorical cells of the cell probability times the
//! Gaussian densities of the observed continuous fields. A hierarchy gives each declared group
//! its own support point drawn from a hyperparameter-indexed population law and integrates the
//! unobserved group parameters exactly. Posterior rows stay aligned with the projected decision
//! coordinates, so the compiled decision evaluates nonlinear utility on each aligned row.
//!
//! Sources (measurement survey, behavioural log, trial arm, choice responses, validation
//! sample) declare the participants behind them. The evidence ledger decides their overlap by
//! stable participant identity before any number is formed. Overlapping participants are
//! merged into one row so each contributes a single likelihood term; declaring the sources
//! independent while they share participants is refused.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::supplied_identity::{Declaration, Wire};
use super::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, Overlap, SourceDeclaration, SourceKind,
};
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_stats::result_law::LawEvidence;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One named variable: categorical with ordered levels, or Gaussian with units.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    /// Stable variable identity.
    pub id: String,
    /// Stable scientific role of the observed variable.
    pub role: String,
    /// `categorical` or `gaussian`.
    pub kind: String,
    /// Distinct categorical levels in declared order.
    #[serde(default)]
    pub levels: Vec<String>,
    /// Units of a Gaussian field.
    #[serde(default)]
    pub units: Option<String>,
}

/// One observed value: a level index of a categorical field or a continuous measurement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Observed {
    /// Level index of a categorical field (also accepted for a whole-number measurement).
    Level(u16),
    /// Continuous measurement.
    Measure(f64),
}

/// One participant's fields as one source recorded them.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRow {
    /// Stable participant key within the source's identity namespace.
    pub key: String,
    /// Declared group of the participant when the model is hierarchical.
    #[serde(default)]
    pub group: Option<String>,
    /// One value per field listed by the source; absent values are marginalized.
    pub values: Vec<Option<Observed>>,
}

/// One evidence source: the participants it observed and the fields it recorded.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Stable source identity.
    pub id: String,
    /// `measurement_survey`, `behavioural_log`, `trial_arm`, `choice_responses` or
    /// `validation_sample`.
    pub family: String,
    /// Participant identity namespace.
    pub namespace: String,
    /// Indices of the model fields this source records, in row order.
    pub fields: Vec<usize>,
    /// Participants observed by this source.
    pub rows: Vec<SourceRow>,
}

/// A named continuous parameter that decisions may read.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterDecl {
    /// Stable parameter identity.
    pub id: String,
    /// Units of the parameter.
    pub units: String,
}

/// One support point: a retained prior draw or an exactly weighted grid node.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterPoint {
    /// Values of the declared continuous parameters at this point.
    pub parameters: Vec<f64>,
    /// Joint probabilities of the categorical cells, lexicographic in field order.
    pub cells: Vec<f64>,
    /// For each Gaussian field, a (mean, standard deviation) pair in every categorical cell.
    pub gaussians: Vec<Vec<[f64; 2]>>,
}

/// Group-level layer: groups share a population law over support points.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hierarchy {
    /// Declared reason the groups are exchangeable draws from one population law.
    pub exchangeability_assumption: String,
    /// Declared group identities.
    pub groups: Vec<String>,
    /// Group whose parameter is delivered; absent delivers a new group from the population.
    #[serde(default)]
    pub target_group: Option<String>,
    /// For each hyperparameter point, the probability of each support point for a group.
    pub population: Vec<Vec<f64>>,
}

/// One decision-facing coordinate computed from the support point of an aligned row.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
pub enum Projection {
    /// Probability that a categorical field equals one level.
    Level {
        /// Field index.
        field: usize,
        /// Level index.
        level: usize,
        /// Scientific coordinate.
        quantity: ScientificQuantityWire,
    },
    /// Mean of a Gaussian field.
    Mean {
        /// Field index.
        field: usize,
        /// Scientific coordinate.
        quantity: ScientificQuantityWire,
    },
    /// A declared continuous parameter.
    Parameter {
        /// Parameter index.
        index: usize,
        /// Scientific coordinate.
        quantity: ScientificQuantityWire,
    },
}

/// Complete source declaration. The model and sampling premises are declared, not verified.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Population whose projected quantities are delivered.
    pub target_population: String,
    /// Explicit participant sampling assumption.
    pub iid_assumption: String,
    /// Explicit assumption justifying marginalization of missing fields.
    pub missingness_assumption: String,
    /// `joint_participants` merges sources by participant identity; `independent_sources`
    /// is refused whenever sources share a participant.
    pub composition: String,
    /// Required when sources use different identity namespaces: why they cannot share people.
    #[serde(default)]
    pub disjoint_assumption: Option<String>,
    /// Declared continuous parameters.
    #[serde(default)]
    pub parameters: Vec<ParameterDecl>,
    /// Model fields.
    pub fields: Vec<Field>,
    /// Evidence sources.
    pub sources: Vec<Source>,
    /// Retained prior draws or grid nodes.
    pub support: Vec<ParameterPoint>,
    /// Prior probability per support point, or per hyperparameter point under a hierarchy.
    pub prior: Vec<f64>,
    /// Optional group-level layer.
    #[serde(default)]
    pub hierarchy: Option<Hierarchy>,
    /// Decision-facing coordinates.
    pub projections: Vec<Projection>,
}

/// Shared participants between two sources, decided by the evidence ledger.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceOverlap {
    /// First source identity.
    pub first: String,
    /// Second source identity.
    pub second: String,
    /// Participants present in both.
    pub shared: u64,
}

/// How the sources were composed into participant rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Composition {
    /// Distinct participants, each contributing one likelihood term.
    pub participants: usize,
    /// Source rows before merging.
    pub contributions: usize,
    /// Every source pair that shares participants.
    pub overlaps: Vec<SourceOverlap>,
}

/// Exact posterior and its aligned, weighted law, conditional on the declared model.
#[derive(Debug)]
pub struct ResultLaw {
    /// Aligned weighted posterior law.
    pub law: DistributionArtifact,
    /// Identity of the complete original input.
    pub source_identity: String,
    /// Participant composition.
    pub composition: Composition,
}

/// A typed refusal: a registered reason code, a namespaced `joint_participant.*` detail and the message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Refusal {
    /// Registered runtime reason code.
    pub code: &'static str,
    /// Namespaced detail, `joint_participant.<rule>`.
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
    use antecedent_core::reason_details::joint_participant as details;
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
        refuse(antecedent_core::reason_details::joint_participant::INVALID_DECLARATION, message)
    }
}

impl From<String> for Refusal {
    fn from(message: String) -> Self {
        refuse(antecedent_core::reason_details::joint_participant::INVALID_DECLARATION, message)
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Used as a map_err function item, which receives the refusal by value."
)]
fn family_refusal(refusal: antecedent_core::NotSupported) -> Refusal {
    Refusal { code: refusal.code(), detail: refusal.detail, message: refusal.message().to_string() }
}

struct Participant {
    group: Option<usize>,
    values: Vec<Option<Observed>>,
}

fn text_ok(text: &str) -> bool {
    !text.trim().is_empty()
}

fn same(a: Observed, b: Observed) -> bool {
    match (a, b) {
        (Observed::Level(x), Observed::Level(y)) => x == y,
        (Observed::Measure(x), Observed::Measure(y)) => (x - y).abs() <= 1e-12 * x.abs().max(1.0),
        (Observed::Level(x), Observed::Measure(y)) | (Observed::Measure(y), Observed::Level(x)) => {
            (f64::from(x) - y).abs() <= 1e-12 * y.abs().max(1.0)
        }
    }
}

fn log_sum_exp(terms: &[f64]) -> f64 {
    let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    top + terms.iter().map(|t| (t - top).exp()).sum::<f64>().ln()
}

fn ln_or_neg_inf(value: f64) -> f64 {
    if value > 0.0 { value.ln() } else { f64::NEG_INFINITY }
}

fn normalized(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
        && (values.iter().sum::<f64>() - 1.0).abs() <= 1e-10
}

struct Layout {
    categorical: Vec<usize>,
    gaussian: Vec<usize>,
    cells: usize,
    digits: Vec<Vec<usize>>,
}

fn layout(request: &Request, ctx: &ExecutionContext) -> Result<Layout, Refusal> {
    let mut ids = BTreeSet::new();
    let mut categorical = Vec::new();
    let mut gaussian = Vec::new();
    let mut cells = 1_usize;
    let work_limit = ctx.composition_work_limit();
    for (index, field) in request.fields.iter().enumerate() {
        if !text_ok(&field.id)
            || !ids.insert(&field.id)
            || !matches!(
                field.role.as_str(),
                "outcome" | "covariate" | "treatment" | "mediator" | "selection"
            )
        {
            return Err("joint variables are invalid".into());
        }
        match field.kind.as_str() {
            "categorical" => {
                if field.levels.len() < 2
                    || field.units.is_some()
                    || field.levels.iter().any(|v| !text_ok(v))
                    || field.levels.iter().collect::<BTreeSet<_>>().len() != field.levels.len()
                {
                    return Err("joint variables or levels are invalid".into());
                }
                cells = cells
                    .checked_mul(field.levels.len())
                    .filter(|c| (*c as u64) <= work_limit)
                    .ok_or_else(|| {
                        refuse(
                            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
                            "joint cells exceed the composition work limit",
                        )
                    })?;
                categorical.push(index);
            }
            "gaussian" => {
                if !field.levels.is_empty()
                    || !field.units.as_deref().is_some_and(text_ok)
                    || field.role == "treatment"
                    || field.role == "selection"
                {
                    return Err("gaussian variable declaration is invalid".into());
                }
                gaussian.push(index);
            }
            _ => {
                return Err(refuse(
                    antecedent_core::reason_details::joint_participant::UNSUPPORTED_FIELD_KIND,
                    "unsupported outcome kind: fields are categorical or gaussian",
                ));
            }
        }
    }
    // The cell digit table is allocated next; charge its bytes before building it.
    let digit_bytes = (cells as u128).saturating_mul(categorical.len().max(1) as u128 * 8);
    if ctx.memory_limit_bytes().is_some_and(|limit| digit_bytes > u128::from(limit)) {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "joint cells exceed memory limit",
        ));
    }
    let digits = (0..cells)
        .map(|cell| {
            let mut out = vec![0_usize; categorical.len()];
            let mut remaining = cell;
            for (slot, &field) in categorical.iter().enumerate().rev() {
                let n = request.fields[field].levels.len();
                out[slot] = remaining % n;
                remaining /= n;
            }
            out
        })
        .collect();
    Ok(Layout { categorical, gaussian, cells, digits })
}

fn check_support(request: &Request, shape: &Layout) -> Result<(), Refusal> {
    if request.parameters.iter().any(|p| !text_ok(&p.id) || !text_ok(&p.units))
        || request.parameters.iter().map(|p| &p.id).collect::<BTreeSet<_>>().len()
            != request.parameters.len()
    {
        return Err("continuous parameter declarations are invalid".into());
    }
    if request.support.len() < 2 {
        return Err("support must hold at least 2 points".into());
    }
    for point in &request.support {
        if point.parameters.len() != request.parameters.len()
            || point.parameters.iter().any(|v| !v.is_finite())
            || point.cells.len() != shape.cells
            || !normalized(&point.cells)
            || point.gaussians.len() != shape.gaussian.len()
            || point.gaussians.iter().any(|per_cell| {
                per_cell.len() != shape.cells
                    || per_cell
                        .iter()
                        .any(|[m, s]| !m.is_finite() || !s.is_finite() || *s <= 0.0 || *s > 1e9)
            })
        {
            return Err("each support point must supply a normalized joint law".into());
        }
    }
    Ok(())
}

fn check_coordinates(
    request: &Request,
    shape: &Layout,
) -> Result<Vec<antecedent_contract::ScientificQuantity>, Refusal> {
    use antecedent_contract::QuantityRole;
    if request.projections.is_empty() {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "joint source declaration is incomplete",
        ));
    }
    let mut out = Vec::new();
    for projection in &request.projections {
        let (wire, variable, role, units, functional) = match projection {
            Projection::Level { field, level, quantity } => {
                let f = request.fields.get(*field).ok_or("projection variable missing")?;
                if f.kind != "categorical" {
                    return Err("level projection needs a categorical field".into());
                }
                let name = f.levels.get(*level).ok_or("projection level missing")?;
                (
                    quantity,
                    f.id.clone(),
                    Some(f.role.as_str()),
                    "probability".to_owned(),
                    format!("probability={name}"),
                )
            }
            Projection::Mean { field, quantity } => {
                let f = request.fields.get(*field).ok_or("projection variable missing")?;
                if f.kind != "gaussian" || !shape.gaussian.contains(field) {
                    return Err("mean projection needs a gaussian field".into());
                }
                (
                    quantity,
                    f.id.clone(),
                    Some(f.role.as_str()),
                    f.units.clone().unwrap_or_default(),
                    "mean".to_owned(),
                )
            }
            Projection::Parameter { index, quantity } => {
                let p = request.parameters.get(*index).ok_or("projection parameter missing")?;
                (quantity, p.id.clone(), None, p.units.clone(), "parameter".to_owned())
            }
        };
        let quantity: antecedent_contract::ScientificQuantity =
            wire.clone().try_into().map_err(str::to_owned)?;
        let role_matches = match role {
            Some(role) => matches!(
                (role, quantity.role),
                ("outcome", QuantityRole::Outcome)
                    | ("covariate", QuantityRole::Covariate)
                    | ("treatment", QuantityRole::Treatment)
                    | ("mediator", QuantityRole::Mediator)
                    | ("selection", QuantityRole::Selection)
            ),
            None => quantity.role == QuantityRole::Outcome,
        };
        if !role_matches
            || quantity.variable_id != variable
            || quantity.population_id != request.target_population
            || quantity.regime_id != "observational"
            || quantity.units != units
            || quantity.functional_id != functional
            || quantity.horizon != 0
            || !quantity.conditioning.is_empty()
            || quantity.transform_id != "identity"
        {
            return Err(refuse(
                antecedent_core::reason_details::joint_participant::PROJECTION_MISMATCH,
                "projection quantity does not bind the declared event and target",
            ));
        }
        out.push(quantity);
    }
    Ok(out)
}

/// Decide source overlap in the evidence ledger and merge sources into participant rows.
#[allow(
    clippy::too_many_lines,
    reason = "One sequential overlap decision and row merge across sources that shares its locals."
)]
fn compose(request: &Request) -> Result<(Vec<Participant>, Composition), Refusal> {
    if request.sources.is_empty() {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "at least one source is required",
        ));
    }
    if !matches!(request.composition.as_str(), "joint_participants" | "independent_sources") {
        return Err("composition must be joint_participants or independent_sources".into());
    }
    let namespaces: BTreeSet<&str> = request.sources.iter().map(|s| s.namespace.as_str()).collect();
    if namespaces.len() > 1 && !request.disjoint_assumption.as_deref().is_some_and(text_ok) {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::NAMESPACE_UNDECIDABLE,
            "sources use different identity namespaces, so overlap cannot be decided without a shared stable participant identity or a declared disjoint assumption",
        ));
    }
    let groups: Option<Vec<&String>> =
        request.hierarchy.as_ref().map(|h| h.groups.iter().collect());
    let mut source_ids = BTreeSet::new();
    let mut ledger = EvidenceLedger::new();
    let mut handles = Vec::new();
    let mut total = 0_usize;
    for source in &request.sources {
        if !text_ok(&source.id)
            || !source_ids.insert(&source.id)
            || !text_ok(&source.namespace)
            || !matches!(
                source.family.as_str(),
                "measurement_survey"
                    | "behavioural_log"
                    | "trial_arm"
                    | "choice_responses"
                    | "validation_sample"
            )
            || source.fields.is_empty()
            || source.fields.len() > request.fields.len()
            || source.fields.iter().collect::<BTreeSet<_>>().len() != source.fields.len()
            || source.fields.iter().any(|f| *f >= request.fields.len())
            || source.rows.is_empty()
        {
            return Err("source declaration is invalid".into());
        }
        total += source.rows.len();
        let mut keys = BTreeSet::new();
        for row in &source.rows {
            if !text_ok(&row.key)
                || row.values.len() != source.fields.len()
                || row.values.iter().all(Option::is_none)
            {
                return Err("participant key or observation shape is invalid".into());
            }
            if !keys.insert(ObservationId::from_key(&source.namespace, row.key.as_bytes())) {
                return Err(refuse(
                    antecedent_core::reason_details::joint_participant::DUPLICATE_PARTICIPANT,
                    "participant key repeats within a source",
                ));
            }
            match (&groups, &row.group) {
                (None, None) => {}
                (Some(declared), Some(name)) if declared.contains(&name) => {}
                _ => {
                    return Err(refuse(
                        antecedent_core::reason_details::joint_participant::GROUP_UNDECLARED,
                        "participant group is missing, undeclared or unexpected",
                    ));
                }
            }
            for (value, &index) in row.values.iter().zip(&source.fields) {
                let field = &request.fields[index];
                match (value, field.kind.as_str()) {
                    (None, _) | (Some(Observed::Level(_)), "gaussian") => {}
                    (Some(Observed::Level(l)), "categorical")
                        if usize::from(*l) < field.levels.len() => {}
                    (Some(Observed::Level(_) | Observed::Measure(_)), "categorical") => {
                        return Err("observed level outside declared variable".into());
                    }
                    (Some(Observed::Measure(x)), "gaussian") if x.is_finite() => {}
                    _ => return Err("observed measurement is not finite".into()),
                }
            }
        }
        let kind = if source.family == "trial_arm" {
            SourceKind::Experiment
        } else {
            SourceKind::ObservationSet
        };
        let declaration = SourceDeclaration::new(source.id.clone(), kind).with_observations(keys);
        handles.push(ledger.add_source(declaration).map_err(|e| e.to_string())?);
    }
    let mut overlaps = Vec::new();
    for (i, &first) in handles.iter().enumerate() {
        for (j, &second) in handles.iter().enumerate().skip(i + 1) {
            match ledger.overlap(first, second).map_err(|e| e.to_string())? {
                Overlap::Independent => {}
                Overlap::SharedObservations { shared } => overlaps.push(SourceOverlap {
                    first: request.sources[i].id.clone(),
                    second: request.sources[j].id.clone(),
                    shared,
                }),
                _ => return Err("source overlap is unknown, never independence".into()),
            }
        }
    }
    if request.composition == "independent_sources" && !overlaps.is_empty() {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::INDEPENDENT_POOLING,
            "independent pooling refused: sources share participants and would count them more than once; compose them as joint_participants",
        ));
    }
    let mut index: BTreeMap<ObservationId, usize> = BTreeMap::new();
    let mut merged: Vec<Participant> = Vec::new();
    for source in &request.sources {
        for row in &source.rows {
            let id = ObservationId::from_key(&source.namespace, row.key.as_bytes());
            let group = match (&row.group, &request.hierarchy) {
                (Some(name), Some(h)) => h.groups.iter().position(|g| g == name),
                _ => None,
            };
            let slot = *index.entry(id).or_insert_with(|| {
                merged.push(Participant { group, values: vec![None; request.fields.len()] });
                merged.len() - 1
            });
            let person = &mut merged[slot];
            if person.group != group {
                return Err(refuse(
                    antecedent_core::reason_details::joint_participant::INCONSISTENT_PARTICIPANT,
                    "participant group differs across sources",
                ));
            }
            for (value, &field) in row.values.iter().zip(&source.fields) {
                match (&person.values[field], value) {
                    (_, None) => {}
                    (None, Some(v)) => person.values[field] = Some(*v),
                    (Some(old), Some(new)) if same(*old, *new) => {}
                    _ => return Err(refuse(antecedent_core::reason_details::joint_participant::INCONSISTENT_PARTICIPANT, "participant row differs across sources")),
                }
            }
        }
    }
    let composition = Composition { participants: merged.len(), contributions: total, overlaps };
    Ok((merged, composition))
}

/// Log likelihood of every participant at every support point, one joint term per participant.
fn participant_terms(
    request: &Request,
    shape: &Layout,
    people: &[Participant],
    ctx: &ExecutionContext,
) -> Result<Vec<Vec<f64>>, Refusal> {
    let ln_norm = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let mut out = Vec::with_capacity(people.len());
    let mut buffer = Vec::with_capacity(shape.cells);
    for person in people {
        if ctx.cancellation.is_cancelled() {
            return Err(refuse(
                antecedent_core::reason_details::joint_participant::CANCELLED,
                "joint source cancelled",
            ));
        }
        let consistent: Vec<usize> = (0..shape.cells)
            .filter(|&cell| {
                shape.categorical.iter().enumerate().all(|(slot, &field)| {
                    person.values[field].is_none_or(|v| match v {
                        Observed::Level(l) => usize::from(l) == shape.digits[cell][slot],
                        Observed::Measure(_) => false,
                    })
                })
            })
            .collect();
        let measured: Vec<(usize, f64)> = shape
            .gaussian
            .iter()
            .enumerate()
            .filter_map(|(g, &field)| {
                person.values[field].map(|v| match v {
                    Observed::Level(l) => (g, f64::from(l)),
                    Observed::Measure(x) => (g, x),
                })
            })
            .collect();
        let mut row = Vec::with_capacity(request.support.len());
        for point in &request.support {
            buffer.clear();
            for &cell in &consistent {
                let mut term = ln_or_neg_inf(point.cells[cell]);
                if term == f64::NEG_INFINITY {
                    continue;
                }
                for &(g, x) in &measured {
                    let [mean, sd] = point.gaussians[g][cell];
                    let z = (x - mean) / sd;
                    term += -0.5 * z * z - sd.ln() - ln_norm;
                }
                buffer.push(term);
            }
            row.push(log_sum_exp(&buffer));
        }
        out.push(row);
    }
    Ok(out)
}

fn projected(request: &Request, shape: &Layout) -> Vec<Vec<f64>> {
    request
        .support
        .iter()
        .map(|point| {
            request
                .projections
                .iter()
                .map(|projection| match projection {
                    Projection::Level { field, level, .. } => {
                        let slot = shape.categorical.iter().position(|f| f == field).unwrap_or(0);
                        (0..shape.cells)
                            .filter(|&cell| shape.digits[cell][slot] == *level)
                            .map(|cell| point.cells[cell])
                            .sum()
                    }
                    Projection::Mean { field, .. } => {
                        let g = shape.gaussian.iter().position(|f| f == field).unwrap_or(0);
                        (0..shape.cells)
                            .map(|cell| point.cells[cell] * point.gaussians[g][cell][0])
                            .sum()
                    }
                    Projection::Parameter { index, .. } => point.parameters[*index],
                })
                .collect()
        })
        .collect()
}

fn normalize_log(log_weights: &[f64]) -> Result<Vec<f64>, Refusal> {
    let top = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::IMPOSSIBLE_DATA,
            "the observed data are impossible under every support point",
        ));
    }
    let raw: Vec<f64> = log_weights.iter().map(|w| (w - top).exp()).collect();
    let sum: f64 = raw.iter().sum();
    Ok(raw.into_iter().map(|w| w / sum).collect())
}

/// Evaluate the joint posterior and its aligned weighted law. Participant keys are not inferred.
/// # Errors
/// Invalid model, overlap without stable identity, inconsistent participants, impossible data,
/// resource bound or cancellation.
pub fn evaluate(request: &Request, ctx: &ExecutionContext) -> Result<ResultLaw, Refusal> {
    // The program question renders the whole declaration, so charge its size first.
    let values = request.support.iter().fold(0_usize, |total, point| {
        total
            .saturating_add(point.parameters.len())
            .saturating_add(point.cells.len())
            .saturating_add(point.gaussians.iter().map(Vec::len).sum::<usize>())
    });
    let values = values
        .saturating_add(request.hierarchy.as_ref().map_or(0, |h| {
            h.population.iter().fold(0_usize, |total, law| total.saturating_add(law.len()))
        }))
        .saturating_add(request.sources.iter().fold(0_usize, |total, source| {
            total.saturating_add(source.rows.len().saturating_mul(source.fields.len().max(1)))
        }));
    if values as u128 > u128::from(ctx.composition_work_limit())
        || ctx
            .memory_limit_bytes()
            .is_some_and(|limit| (values as u128).saturating_mul(16) > u128::from(limit))
    {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "support declaration exceeds the execution resource limits",
        ));
    }
    let (ctx, publication) = enter_family(
        ctx,
        ProgramCell::JointParticipantInferenceDecision,
        "antecedent.analysis.joint_participant_inference.evaluate",
        evaluate_question(request),
    )
    .map_err(family_refusal)?;
    publication.finish(evaluate_declared(request, &ctx))
}

/// The question of one evaluation: the whole declared request, by its wire encoding.
fn evaluate_question(request: &Request) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.joint_participant_inference.evaluate.v2");
    declaration.field("request", &Wire(request));
    declaration.finish()
}

#[allow(
    clippy::too_many_lines,
    reason = "One sequential declaration check, enumeration and law construction that shares its locals."
)]
fn evaluate_declared(request: &Request, ctx: &ExecutionContext) -> Result<ResultLaw, Refusal> {
    if !text_ok(&request.target_population)
        || !text_ok(&request.iid_assumption)
        || !text_ok(&request.missingness_assumption)
    {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "joint source declaration is incomplete",
        ));
    }
    let shape = layout(request, ctx)?;
    check_support(request, &shape)?;
    let mut draws_count = request.support.len();
    if let Some(h) = &request.hierarchy {
        if !text_ok(&h.exchangeability_assumption) {
            return Err(refuse(
                antecedent_core::reason_details::joint_participant::EXCHANGEABILITY_MISSING,
                "hierarchical groups require a declared exchangeability assumption",
            ));
        }
        if h.groups.len() < 2
            || h.groups.iter().any(|g| !text_ok(g))
            || h.groups.iter().collect::<BTreeSet<_>>().len() != h.groups.len()
            || h.target_group.as_ref().is_some_and(|t| !h.groups.contains(t))
            || h.population.is_empty()
            || request.prior.len() != h.population.len()
            || h.population.iter().any(|law| law.len() != request.support.len() || !normalized(law))
        {
            return Err("hierarchy declaration is invalid".into());
        }
        draws_count = h.population.len().checked_mul(request.support.len()).ok_or_else(|| {
            refuse(
                antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
                "joint posterior draws overflow",
            )
        })?;
    } else if request.prior.len() != request.support.len() {
        return Err("prior must give one weight per support point".into());
    }
    if !normalized(&request.prior) {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "joint prior is not normalized",
        ));
    }
    let coordinates = check_coordinates(request, &shape)?;
    let rows: usize = request.sources.iter().map(|s| s.rows.len()).sum();
    // Likelihood evaluations per row, support point and cell, plus the per-draw projections.
    let support_cells = (request.support.len() as u128).saturating_mul(shape.cells as u128);
    let work = (rows as u128)
        .saturating_mul(support_cells)
        .saturating_add(support_cells.saturating_mul(1 + shape.gaussian.len() as u128))
        .saturating_add(
            (draws_count as u128).saturating_mul(request.projections.len() as u128 + 2),
        );
    if work > u128::from(ctx.composition_work_limit()) {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "joint likelihood work exceeds the composition work limit",
        ));
    }
    let quote = (draws_count as u64)
        .saturating_mul((request.projections.len() as u64).saturating_add(2))
        .saturating_mul(16)
        .saturating_add(
            (rows as u64).saturating_mul(request.support.len() as u64).saturating_mul(8),
        )
        .saturating_add(
            (request.support.len() as u64)
                .saturating_mul(shape.cells as u64)
                .saturating_mul(24 + 16 * shape.gaussian.len() as u64),
        )
        .saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            "joint source exceeds memory limit",
        ));
    }
    if ctx.cancellation.is_cancelled() {
        return Err(refuse(
            antecedent_core::reason_details::joint_participant::CANCELLED,
            "joint source cancelled",
        ));
    }
    let _admission = ctx.acquire_admission(0, quote).map_err(|error| {
        refuse(
            antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
            error.to_string(),
        )
    })?;
    let (people, composition) = compose(request)?;
    let terms = participant_terms(request, &shape, &people, ctx)?;
    let values = projected(request, &shape);
    let support = request.support.len();
    let width = request.projections.len();
    let mut draws = Vec::with_capacity(draws_count * width);
    let weights = if let Some(h) = &request.hierarchy {
        let mut by_group = vec![vec![0.0_f64; support]; h.groups.len()];
        for (person, term) in people.iter().zip(&terms) {
            let g = person.group.ok_or("participant group missing")?;
            for (acc, t) in by_group[g].iter_mut().zip(term) {
                *acc += t;
            }
        }
        let target =
            h.target_group.as_ref().and_then(|name| h.groups.iter().position(|g| g == name));
        let mut hyper = Vec::with_capacity(h.population.len());
        let mut marginal = Vec::with_capacity(h.population.len());
        for (m, law) in h.population.iter().enumerate() {
            let mut total = ln_or_neg_inf(request.prior[m]);
            let mut per_group = Vec::with_capacity(h.groups.len());
            for sums in &by_group {
                let joint: Vec<f64> =
                    law.iter().zip(sums).map(|(pi, s)| ln_or_neg_inf(*pi) + s).collect();
                let a = log_sum_exp(&joint);
                total += a;
                per_group.push((a, joint));
            }
            hyper.push(total);
            marginal.push(per_group);
        }
        let post = normalize_log(&hyper)?;
        let mut weights = Vec::with_capacity(draws_count);
        for (m, law) in h.population.iter().enumerate() {
            for j in 0..support {
                let conditional = match target {
                    None => law[j],
                    Some(g) if marginal[m][g].0 == f64::NEG_INFINITY => 0.0,
                    Some(g) => (marginal[m][g].1[j] - marginal[m][g].0).exp(),
                };
                weights.push(if post[m] > 0.0 { post[m] * conditional } else { 0.0 });
                draws.extend_from_slice(&values[j]);
            }
        }
        weights
    } else {
        let mut log_weights: Vec<f64> = request.prior.iter().map(|p| ln_or_neg_inf(*p)).collect();
        for term in &terms {
            for (w, t) in log_weights.iter_mut().zip(term) {
                *w += t;
            }
        }
        for row in &values {
            draws.extend_from_slice(row);
        }
        normalize_log(&log_weights)?
    };
    let source_bytes = antecedent_io::to_cbor(request).map_err(|e| e.to_string())?;
    let source_identity = CanonicalWriter::new("antecedent.joint_participant_inference.v1")
        .bytes(&source_bytes)
        .finish_hex();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::ParameterPosterior,
        &coordinates,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: source_identity.clone(),
            provider_id: "antecedent.joint_participant_inference".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: source_identity.clone(),
            causal_contract_id: source_identity.clone(),
        },
    )
    .map_err(|e| e.to_string())?;
    // Each participant likelihood is one observation identity, the same identity
    // `compose` registered. A participant recorded by two sources is one observation;
    // a declared set drops the repeat.
    let evidence = LawEvidence::declared(
        request
            .sources
            .iter()
            .flat_map(|source| {
                source.rows.iter().map(|row| {
                    ObservationId::from_key(&source.namespace, row.key.as_bytes()).digest()
                })
            })
            .collect(),
    );
    let law = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [draws_count, width],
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
    Ok(ResultLaw { law, source_identity, composition })
}

/// Portable receipt binding the exact source declaration and original decision.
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
    /// Original retained model, sources and support.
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
        Ok(CanonicalWriter::new("antecedent.joint_participant_decision_receipt.v1")
            .bytes(&bytes)
            .finish_hex())
    }

    fn quote(request: &Request) -> u64 {
        let cells: u64 = request.support.iter().map(|p| p.cells.len() as u64).sum();
        let rows: u64 = request.sources.iter().map(|s| s.rows.len() as u64).sum();
        cells
            .saturating_mul(64)
            .saturating_add((request.support.len() as u64).saturating_mul(256))
            .saturating_add(rows.saturating_mul(2048))
            .saturating_add(64 * 1024)
    }

    /// Run the joint posterior and the ordinary compiled decision owner.
    ///
    /// # Errors
    /// A declaration, overlap, resource, compilation or execution refusal.
    pub fn produce(
        request: Request,
        contract: antecedent_design::decision_contract::DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<
        (Self, antecedent_design::decision_eval::DecisionResult, DistributionArtifact, Composition),
        Refusal,
    > {
        use super::claim_decision_programs::{ContractSource, compile_contract_decision};
        use super::program_handle::CompiledProgramHandle;
        use antecedent_design::decision_artifact::{
            DecisionContractArtifact, decision_result_fingerprint, source_digest,
        };
        let quote = Self::quote(&request);
        if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
            return Err(refuse(
                antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
                "joint participant receipt exceeds memory limit",
            ));
        }
        let _receipt_admission = ctx.acquire_admission(0, quote).map_err(|error| {
            refuse(
                antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
                format!("joint participant receipt admission: {error}"),
            )
        })?;
        let artifact =
            DecisionContractArtifact::new(contract.clone()).map_err(|error| error.to_string())?;
        let contract_identity = artifact.identity().to_owned();
        let contract_bytes = artifact
            .to_bytes("joint-participant-original-decision")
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
        Ok((receipt, result, source.law, source.composition))
    }

    /// Encode a bounded receipt; retain the identity of its bytes independently.
    /// # Errors
    /// Encoding or size refusal.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Refusal> {
        antecedent_io::to_cbor(self).map_err(|error| Refusal::from(error.to_string()))
    }

    /// Bind independently retained receipt bytes and replay the sources, composition, joint
    /// posterior and compiled decision.
    /// # Errors
    /// Identity, decoding, source, decision, resource or replay mismatch.
    pub fn consume_expecting(
        bytes: &[u8],
        retained: &antecedent_io::RetainedArtifactIdentity,
        ctx: &ExecutionContext,
    ) -> Result<
        (Self, antecedent_design::decision_eval::DecisionResult, DistributionArtifact, Composition),
        Refusal,
    > {
        use antecedent_design::decision_artifact::DecisionContractArtifact;
        antecedent_io::bind_retained_artifact(bytes, retained).map_err(|error| {
            refuse(
                antecedent_core::reason_details::joint_participant::RECEIPT_MISMATCH,
                error.to_string(),
            )
        })?;
        let quote = (bytes.len() as u64).saturating_mul(4).saturating_add(64 * 1024);
        if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
            return Err(refuse(
                antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
                "joint participant receipt exceeds memory limit",
            ));
        }
        let _decode_admission = ctx.acquire_admission(0, quote).map_err(|error| {
            refuse(
                antecedent_core::reason_details::joint_participant::BOUNDS_EXCEEDED,
                format!("joint participant receipt admission: {error}"),
            )
        })?;
        let receipt: Self = antecedent_io::from_cbor(bytes).map_err(|error| {
            refuse(
                antecedent_core::reason_details::joint_participant::RECEIPT_MISMATCH,
                error.to_string(),
            )
        })?;
        if receipt.version != 1 || receipt.digest != receipt.identity()? {
            return Err(refuse(
                antecedent_core::reason_details::joint_participant::RECEIPT_MISMATCH,
                "joint participant receipt identity differs",
            ));
        }
        let contract =
            DecisionContractArtifact::from_bytes(&receipt.contract, &receipt.contract_identity)
                .map_err(|error| {
                    refuse(
                        antecedent_core::reason_details::joint_participant::RECEIPT_MISMATCH,
                        error.to_string(),
                    )
                })?
                .contract()
                .clone();
        let (again, result, law, composition) =
            Self::produce(receipt.request.clone(), contract, ctx)?;
        if again.digest != receipt.digest
            || again.source_identity != receipt.source_identity
            || again.program_identity != receipt.program_identity
            || again.result_identity != receipt.result_identity
        {
            return Err(refuse(
                antecedent_core::reason_details::joint_participant::RECEIPT_MISMATCH,
                "joint participant decision replay differs",
            ));
        }
        Ok((receipt, result, law, composition))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_contract::{QuantityRole, ScientificQuantity};

    fn quantity(id: &str, functional: &str, units: &str) -> ScientificQuantityWire {
        ScientificQuantityWire::from(&ScientificQuantity {
            variable_id: id.into(),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: units.into(),
            population_id: "target".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: functional.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
    }

    /// A latent binary state `state` with a Gaussian score whose mean depends on it, and a
    /// binary behaviour that depends on it. Support varies the prevalence on a grid.
    fn point(prevalence: f64) -> ParameterPoint {
        let behave = [0.2, 0.7];
        let mut cells = Vec::new();
        for state in 0..2 {
            for act in 0..2 {
                let ps = if state == 1 { prevalence } else { 1.0 - prevalence };
                let pa = if act == 1 { behave[state] } else { 1.0 - behave[state] };
                cells.push(ps * pa);
            }
        }
        ParameterPoint {
            parameters: vec![prevalence],
            cells,
            gaussians: vec![vec![[0.0, 1.0], [0.0, 1.0], [1.5, 1.0], [1.5, 1.0]]],
        }
    }

    fn request(sources: Vec<Source>, composition: &str) -> Request {
        let grid = [0.2, 0.4, 0.6, 0.8];
        Request {
            target_population: "target".into(),
            iid_assumption: "iid".into(),
            missingness_assumption: "ignorable".into(),
            composition: composition.into(),
            disjoint_assumption: None,
            parameters: vec![ParameterDecl {
                id: "prevalence".into(),
                units: "probability".into(),
            }],
            fields: vec![
                Field {
                    id: "state".into(),
                    role: "outcome".into(),
                    kind: "categorical".into(),
                    levels: vec!["0".into(), "1".into()],
                    units: None,
                },
                Field {
                    id: "act".into(),
                    role: "outcome".into(),
                    kind: "categorical".into(),
                    levels: vec!["0".into(), "1".into()],
                    units: None,
                },
                Field {
                    id: "score".into(),
                    role: "outcome".into(),
                    kind: "gaussian".into(),
                    levels: vec![],
                    units: Some("points".into()),
                },
            ],
            sources,
            support: grid.iter().map(|p| point(*p)).collect(),
            prior: vec![0.25; 4],
            hierarchy: None,
            projections: vec![
                Projection::Parameter {
                    index: 0,
                    quantity: quantity("prevalence", "parameter", "probability"),
                },
                Projection::Level {
                    field: 1,
                    level: 1,
                    quantity: quantity("act", "probability=1", "probability"),
                },
                Projection::Mean { field: 2, quantity: quantity("score", "mean", "points") },
            ],
        }
    }

    fn row(key: &str, values: Vec<Option<Observed>>) -> SourceRow {
        SourceRow { key: key.into(), group: None, values }
    }

    fn survey() -> Source {
        Source {
            id: "survey".into(),
            family: "measurement_survey".into(),
            namespace: "people".into(),
            fields: vec![2],
            rows: vec![
                row("a", vec![Some(Observed::Measure(1.2))]),
                row("b", vec![Some(Observed::Measure(-0.3))]),
            ],
        }
    }

    fn log() -> Source {
        Source {
            id: "log".into(),
            family: "behavioural_log".into(),
            namespace: "people".into(),
            fields: vec![1],
            rows: vec![
                row("a", vec![Some(Observed::Level(1))]),
                row("c", vec![Some(Observed::Level(0))]),
            ],
        }
    }

    fn density(x: f64, mean: f64) -> f64 {
        (-0.5 * (x - mean) * (x - mean)).exp() / (2.0 * std::f64::consts::PI).sqrt()
    }

    /// Independent numerical integration over the latent state for one participant.
    fn likelihood(prevalence: f64, act: Option<usize>, score: Option<f64>) -> f64 {
        let behave = [0.2, 0.7];
        (0..2)
            .map(|state| {
                let ps = if state == 1 { prevalence } else { 1.0 - prevalence };
                let pa =
                    act.map_or(1.0, |a| if a == 1 { behave[state] } else { 1.0 - behave[state] });
                let pd = score.map_or(1.0, |x| density(x, 1.5 * state as f64));
                ps * pa * pd
            })
            .sum()
    }

    fn posterior(totals: &[f64]) -> Vec<f64> {
        let sum: f64 = totals.iter().sum();
        totals.iter().map(|t| t / sum).collect()
    }

    #[test]
    fn overlapping_sources_contribute_one_term_per_participant() {
        let ctx = ExecutionContext::for_tests(0);
        let composed =
            evaluate(&request(vec![survey(), log()], "joint_participants"), &ctx).unwrap();
        assert_eq!(composed.composition.participants, 3);
        assert_eq!(composed.composition.contributions, 4);
        assert_eq!(composed.composition.overlaps[0].shared, 1);
        assert_eq!(
            composed.law.evidence(),
            &LawEvidence::declared(vec![
                ObservationId::from_key("people", b"a").digest(),
                ObservationId::from_key("people", b"b").digest(),
                ObservationId::from_key("people", b"c").digest(),
            ])
        );
        let grid = [0.2, 0.4, 0.6, 0.8];
        // Participant a carries both fields in one joint term; b and c one field each.
        let joint: Vec<f64> = grid
            .iter()
            .map(|p| {
                0.25 * likelihood(*p, Some(1), Some(1.2))
                    * likelihood(*p, None, Some(-0.3))
                    * likelihood(*p, Some(0), None)
            })
            .collect();
        let weights = composed.law.metadata().weights.as_ref().unwrap();
        for (w, e) in weights.iter().zip(posterior(&joint)) {
            assert!((w - e).abs() < 1e-12);
        }
        // Treating each source row as a separate participant counts a twice.
        let naive: Vec<f64> = grid
            .iter()
            .map(|p| {
                0.25 * likelihood(*p, None, Some(1.2))
                    * likelihood(*p, None, Some(-0.3))
                    * likelihood(*p, Some(1), None)
                    * likelihood(*p, Some(0), None)
            })
            .collect();
        let naive = posterior(&naive);
        assert!(weights.iter().zip(&naive).any(|(w, n)| (w - n).abs() > 1e-3));
        let refused = evaluate(&request(vec![survey(), log()], "independent_sources"), &ctx);
        assert!(refused.err().unwrap().to_string().contains("independent pooling refused"));
        // Draw rows keep the parameter, behaviour probability and score mean aligned.
        let draws = composed.law.draws();
        assert!((draws[0] - 0.2).abs() < 1e-12);
        assert!((draws[1] - (0.8 * 0.2 + 0.2 * 0.7)).abs() < 1e-12);
        assert!((draws[2] - 0.3).abs() < 1e-12);
    }

    #[test]
    fn hierarchy_integrates_group_parameters_exactly() {
        let ctx = ExecutionContext::for_tests(0);
        let mut base = request(vec![], "joint_participants");
        let grouped = |key: &str, group: &str, value: f64| SourceRow {
            key: key.into(),
            group: Some(group.into()),
            values: vec![Some(Observed::Measure(value))],
        };
        base.sources = vec![Source {
            id: "survey".into(),
            family: "measurement_survey".into(),
            namespace: "people".into(),
            fields: vec![2],
            rows: vec![
                grouped("a", "east", 1.4),
                grouped("b", "east", 0.9),
                grouped("c", "west", -0.2),
            ],
        }];
        // Two hyperparameter points: groups tend to low or high prevalence.
        let low = vec![0.5, 0.3, 0.1, 0.1];
        let high = vec![0.1, 0.1, 0.3, 0.5];
        base.hierarchy = Some(Hierarchy {
            exchangeability_assumption: "regions are exchangeable draws".into(),
            groups: vec!["east".into(), "west".into()],
            target_group: Some("east".into()),
            population: vec![low.clone(), high.clone()],
        });
        base.prior = vec![0.5, 0.5];
        base.projections.truncate(1);
        let got = evaluate(&base, &ctx).unwrap();
        let grid = [0.2, 0.4, 0.6, 0.8];
        let group_like = |scores: &[f64], p: f64| -> f64 {
            scores.iter().map(|x| likelihood(p, None, Some(*x))).product()
        };
        let east = |m: &[f64]| -> f64 {
            grid.iter().zip(m).map(|(p, w)| w * group_like(&[1.4, 0.9], *p)).sum()
        };
        let west = |m: &[f64]| -> f64 {
            grid.iter().zip(m).map(|(p, w)| w * group_like(&[-0.2], *p)).sum()
        };
        let hyper = posterior(&[0.5 * east(&low) * west(&low), 0.5 * east(&high) * west(&high)]);
        let weights = got.law.metadata().weights.as_ref().unwrap();
        assert_eq!(weights.len(), 8);
        for (m, law) in [&low, &high].into_iter().enumerate() {
            for j in 0..4 {
                let expected = hyper[m] * law[j] * group_like(&[1.4, 0.9], grid[j]) / east(law);
                assert!((weights[m * 4 + j] - expected).abs() < 1e-12);
            }
        }
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        base.hierarchy.as_mut().unwrap().exchangeability_assumption = " ".into();
        assert!(evaluate(&base, &ctx).err().unwrap().to_string().contains("exchangeability"));
    }

    #[test]
    fn refusals_name_identity_consistency_and_kind() {
        let ctx = ExecutionContext::for_tests(0);
        let mut other = log();
        other.namespace = "panel".into();
        let err = evaluate(&request(vec![survey(), other.clone()], "joint_participants"), &ctx);
        assert!(err.err().unwrap().to_string().contains("different identity namespaces"));
        let mut declared = request(vec![survey(), other], "joint_participants");
        declared.disjoint_assumption = Some("separate recruitment frames".into());
        assert!(evaluate(&declared, &ctx).is_ok());
        // A work ceiling below what the declaration implies refuses with the bounds detail.
        let limited = ctx.with_composition_work_limit(1);
        let refused = evaluate(&declared, &limited).expect_err("work limit refusal");
        assert!(refused.to_string().contains("exceed"));
        let mut clash = log();
        clash.fields = vec![2];
        clash.rows[0].values = vec![Some(Observed::Measure(2.0))];
        let err = evaluate(&request(vec![survey(), clash], "joint_participants"), &ctx);
        assert!(err.err().unwrap().to_string().contains("differs across sources"));
        let mut odd = request(vec![survey()], "joint_participants");
        odd.fields[2].kind = "ordinal".into();
        assert!(
            evaluate(&odd, &ctx).err().unwrap().to_string().contains("unsupported outcome kind")
        );
    }

    #[test]
    fn the_evaluation_question_binds_the_declared_request() {
        let base = request(Vec::new(), "joint_participants");
        assert_eq!(evaluate_question(&base), evaluate_question(&base.clone()));
        let mut changed = base.clone();
        changed.prior[0] = 0.5;
        assert_ne!(evaluate_question(&base), evaluate_question(&changed));
        assert_ne!(
            evaluate_question(&base),
            evaluate_question(&request(Vec::new(), "independent_sources"))
        );
    }
}
