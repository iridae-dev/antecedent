//! Python bindings for structural transport and randomized interference.
//!
//! Transport identification is a stage (`identify_transport`). Estimation of
//! both supported cells runs on the prepared study (`PreparedAnalysis.
//! prepare_transport` / `prepare_interference`); this module owns the query
//! builders those entry points share and the result sections they report.

use std::sync::Arc;

use antecedent::estimate::{
    Assignment, CausalExprArena, DistributionProvider, EvalContext, EvalError, FactorSpec,
    FunctionalProgram, NetworkData, NetworkEdge, ProgramError, ProgramLimits, ProgramSchema,
    ProgramVariable,
};
use antecedent::graph::SelectionDiagram;
use antecedent::identify::{
    TransportFormula, TransportIdentification, TransportIdentifier, lower_transport_formula,
};
use antecedent::io::{
    ExprArenaWire, FunctionalProgramWire, expr_arena_from_wire, expr_arena_to_wire,
    functional_program_from_wire, functional_program_to_wire,
};
use antecedent::prelude::{CausalSchema, VariableId};
use antecedent::query::{
    AssignmentDesign, DerivativeScale, DerivativeWeighting, ExposureLevel, ExposureMapping,
    InterferenceFunctional, InterferenceQuery, ResponseQuery, TransportQuery,
};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::graphs::Admg;
use crate::response_api::build_functional;
use crate::transport_common::{error, serialization_error};
use crate::{detach_catch, numeric_columns_to_batch, py_err};

#[pyclass(skip_from_py_object)]
pub(crate) struct TransportIdentificationResult {
    #[pyo3(get)]
    transportable: bool,
    #[pyo3(get)]
    outcome: String,
    #[pyo3(get)]
    formula_kind: Option<String>,
    #[pyo3(get)]
    rule: Option<String>,
    #[pyo3(get)]
    reason: Option<String>,
    #[pyo3(get)]
    message: Option<String>,
    #[pyo3(get)]
    selection_targets: Vec<String>,
    #[pyo3(get)]
    marginalize: Vec<String>,
    #[pyo3(get)]
    factor_populations: Vec<String>,
    #[pyo3(get)]
    factor_variables: Vec<Vec<String>>,
    #[pyo3(get)]
    factor_conditioned_on: Vec<Vec<String>>,
    #[pyo3(get)]
    factor_interventions: Vec<Vec<String>>,
    #[pyo3(get)]
    factor_regimes: Vec<Option<u32>>,
    #[pyo3(get)]
    expr_pretty: Option<String>,
    #[pyo3(get)]
    expr_latex: Option<String>,
    #[pyo3(get)]
    leaf_populations: Vec<String>,
    #[pyo3(get)]
    leaf_regimes: Vec<Option<u32>>,
    #[pyo3(get)]
    expr_root: Option<u32>,
    #[pyo3(get)]
    expr_wire_json: Option<String>,
    graph_names: Vec<String>,
    graph: Admg,
    original_catalog: Option<antecedent::query::EvidenceCatalog>,
    identification_arena: Option<ExprArenaWire>,
    // Deliberately NOT exposed via `#[pyo3(get)]`. `estimate_trial_transport` gates on this
    // field, so it must hold the certificate this class was actually constructed with rather
    // than a value a caller could set from Python (this pyclass has no `#[new]` and no
    // setters, so a Python caller cannot forge or mutate one either).
    identification: TransportIdentification,
    original_populations: (String, String),
}

#[pyclass(skip_from_py_object)]
struct CheckedTransportProgram {
    program: FunctionalProgram,
    graph: Admg,
    original_catalog: Option<antecedent::query::EvidenceCatalog>,
    identification: TransportIdentification,
}

struct FuelProvider<'a> {
    data: &'a antecedent::estimate::ExactTransportData,
    remaining: std::cell::Cell<usize>,
}

impl FuelProvider<'_> {
    fn charge(&self, amount: usize) -> Result<(), EvalError> {
        let remaining = self.remaining.get();
        if amount > remaining {
            return Err(EvalError::ProviderKind("functional evaluation operation budget exceeded"));
        }
        self.remaining.set(remaining - amount);
        Ok(())
    }
}

impl DistributionProvider for FuelProvider<'_> {
    fn probability(
        &self,
        spec: &FactorSpec<'_>,
        assignment: &Assignment,
        ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        self.charge(1)?;
        self.data.probability(spec, assignment, ctx)
    }

    fn support(
        &self,
        variables: &[VariableId],
        ctx: &EvalContext,
    ) -> Result<std::sync::Arc<[std::sync::Arc<[antecedent::prelude::Value]>]>, EvalError> {
        let rows = self.data.support(variables, ctx)?;
        self.charge(rows.len())?;
        Ok(rows)
    }

    fn outcome(
        &self,
        variable: VariableId,
        assignment: &Assignment,
        ctx: &EvalContext,
    ) -> Result<f64, EvalError> {
        self.charge(1)?;
        self.data.outcome(variable, assignment, ctx)
    }

    fn n_draws(&self) -> Option<usize> {
        None
    }
}

#[pymethods]
impl CheckedTransportProgram {
    #[getter]
    fn source_root(&self) -> u32 {
        self.program.mapping().source.raw()
    }

    #[getter]
    fn executable_root(&self) -> u32 {
        self.program.mapping().executable.raw()
    }

    fn to_wire_json(&self) -> PyResult<String> {
        let wire = functional_program_to_wire(&self.program).map_err(py_err)?;
        serde_json::to_string(&wire).map_err(error)
    }

    #[pyo3(signature=(catalog=None, laws=None, at=None, *, max_support_rows=100_000, max_operations=1_000_000))]
    fn evaluate_exact(
        &self,
        py: Python<'_>,
        catalog: Option<&Bound<'_, PyAny>>,
        laws: Option<&Bound<'_, PyAny>>,
        at: Option<std::collections::BTreeMap<String, f64>>,
        max_support_rows: usize,
        max_operations: usize,
    ) -> PyResult<f64> {
        verify_program_matches_identification(
            &self.program,
            &self.identification,
            &self.graph.names,
        )?;
        if max_operations == 0 {
            return Err(crate::value_err(
                "functional evaluation operation budget must be positive",
            ));
        }
        let catalog = catalog.ok_or_else(|| {
            crate::value_err("checked functional execution requires a provider catalog")
        })?;
        let laws = laws.ok_or_else(|| {
            crate::value_err("checked functional execution requires provider laws")
        })?;
        let catalog = crate::transport_interference_api::parse_catalog(catalog, &self.graph)?;
        let original_catalog = self.original_catalog.as_ref().ok_or_else(|| {
            crate::value_err(
                "checked functional execution has no catalog bound during identification",
            )
        })?;
        if &catalog != original_catalog {
            return Err(crate::value_err(
                "provider catalog differs from the catalog bound during identification",
            ));
        }
        let data = crate::transport_exact_api::parse_exact_data(
            laws,
            &catalog,
            &self.graph,
            max_support_rows,
        )?;
        let request = Assignment::from_pairs(
            at.unwrap_or_default()
                .into_iter()
                .map(|(name, value)| {
                    let variable = crate::transport_common::resolve(&self.graph.names, &name)?;
                    Ok((variable, antecedent::prelude::Value::f64(value)))
                })
                .collect::<PyResult<Vec<_>>>()?,
        );
        crate::detach_catch(py, || {
            let provider =
                FuelProvider { data: &data, remaining: std::cell::Cell::new(max_operations) };
            // An evaluation failure is a coded transport refusal; an exhausted
            // operation or support budget surfaces as a resource error.
            let evaluator = self
                .program
                .compile()
                .map_err(|e| error(antecedent::refusal::evaluation_failure(&e)))?;
            evaluator
                .evaluate_with(&provider, &EvalContext::default(), &request)
                .map_err(|e| error(antecedent::refusal::evaluation_failure(&e)))
        })
    }
}

/// A reload of an identification that carries no positive transport proof.
fn not_certified(message: &str) -> PyErr {
    crate::refusal(antecedent::reason::reason_code!("transport_not_certified"), message)
}

fn checked_program_from_identification(
    identification: &TransportIdentificationResult,
) -> PyResult<FunctionalProgram> {
    let retained_arena = identification
        .identification_arena
        .as_ref()
        .ok_or_else(|| not_certified("identification has no lowered expression to reload"))?;
    let retained_root = identification
        .expr_root
        .ok_or_else(|| not_certified("identification has no lowered expression root"))?;
    let (proof_arena, proof_root) = lower_identified_formula(&identification.identification)?;
    if &proof_arena != retained_arena || proof_root != retained_root {
        return Err(serialization_error(
            "lowered expression does not match its retained transport identification proof",
        ));
    }
    checked_program_from_proof(&identification.identification, &identification.graph_names)
}

fn checked_program_from_wire(
    identification: &TransportIdentificationResult,
    wire_json: &str,
) -> PyResult<FunctionalProgram> {
    let wire: FunctionalProgramWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(wire_json)?).map_err(error)?;
    let expected = checked_program_from_identification(identification)?;
    let expected_wire = functional_program_to_wire(&expected).map_err(py_err)?;
    if wire != expected_wire {
        return Err(serialization_error(
            "checked functional program does not match its retained transport identification proof",
        ));
    }
    // A program limit is a resource refusal on this path too, as it is when the
    // program is rebuilt from the proof.
    functional_program_from_wire(&wire, ProgramLimits::default()).map_err(|e| match e {
        antecedent::io::IoError::Convert(message) if message.ends_with("limit exceeded") => {
            crate::CausalResourceError::new_err(message)
        }
        other => error(other),
    })
}

fn lower_identified_formula(
    identification: &TransportIdentification,
) -> PyResult<(ExprArenaWire, u32)> {
    let TransportIdentification::Transportable { formula, certificate } = identification else {
        return Err(not_certified(
            "checked functional program requires a positive transport identification proof",
        ));
    };
    let mut arena = CausalExprArena::new();
    let root = lower_transport_formula(&mut arena, formula);
    antecedent::identify::bind_transport_derivation(
        &mut arena,
        root,
        certificate,
        "catalog-bound transport formula",
    );
    Ok((expr_arena_to_wire(&arena).map_err(py_err)?, root.raw()))
}

fn checked_program_from_proof(
    identification: &TransportIdentification,
    names: &[String],
) -> PyResult<FunctionalProgram> {
    let (arena_wire, root) = lower_identified_formula(identification)?;
    let arena = expr_arena_from_wire(&arena_wire).map_err(py_err)?;
    let schema = ProgramSchema::new(
        names
            .iter()
            .map(|name| {
                Ok((
                    crate::transport_common::resolve(names, name)?,
                    ProgramVariable { name: Arc::from(name.as_str()) },
                ))
            })
            .collect::<PyResult<Vec<_>>>()?,
    );
    FunctionalProgram::new(
        arena,
        schema,
        antecedent::estimate::ExprId::from_raw(root),
        antecedent::estimate::ExprId::from_raw(root),
        ProgramLimits::default(),
    )
    .map_err(|e| match e {
        ProgramError::Limit(_) => crate::CausalResourceError::new_err(e.to_string()),
        _ => serialization_error(e),
    })
}

fn verify_program_matches_identification(
    program: &FunctionalProgram,
    identification: &TransportIdentification,
    names: &[String],
) -> PyResult<()> {
    let expected = checked_program_from_proof(identification, names)?;
    if functional_program_to_wire(program).map_err(py_err)?
        != functional_program_to_wire(&expected).map_err(py_err)?
    {
        return Err(serialization_error(
            "checked functional program no longer matches its transport identification proof",
        ));
    }
    Ok(())
}

impl TransportIdentificationResult {
    pub(crate) fn original_joint_inputs(
        &self,
    ) -> (&TransportIdentification, &Admg, &(String, String)) {
        (&self.identification, &self.graph, &self.original_populations)
    }
}

#[pymethods]
impl TransportIdentificationResult {
    fn reload_checked_program(&self) -> PyResult<CheckedTransportProgram> {
        Ok(CheckedTransportProgram {
            program: checked_program_from_identification(self)?,
            graph: self.graph.clone(),
            original_catalog: self.original_catalog.clone(),
            identification: self.identification.clone(),
        })
    }

    fn load_checked_program(&self, wire_json: &str) -> PyResult<CheckedTransportProgram> {
        Ok(CheckedTransportProgram {
            program: checked_program_from_wire(self, wire_json)?,
            graph: self.graph.clone(),
            original_catalog: self.original_catalog.clone(),
            identification: self.identification.clone(),
        })
    }
}

#[pyclass(skip_from_py_object)]
struct TrialTransportResult {
    /// Rule id of the transport certificate that authorized this estimate, so the result
    /// carries its own identification provenance instead of relying on the caller to
    /// remember which `TransportIdentificationResult` it passed in.
    #[pyo3(get)]
    rule: String,
    #[pyo3(get)]
    ipw: f64,
    #[pyo3(get)]
    aipw: Option<f64>,
    #[pyo3(get)]
    selection_probability_min: f64,
    #[pyo3(get)]
    selection_probability_max: f64,
    #[pyo3(get)]
    selection_effective_sample_size: f64,
    #[pyo3(get)]
    selection_extreme_weight_count: usize,
    #[pyo3(get)]
    treatment_probability_min: f64,
    #[pyo3(get)]
    treatment_probability_max: f64,
    #[pyo3(get)]
    treatment_effective_sample_size: f64,
    #[pyo3(get)]
    treatment_extreme_weight_count: usize,
}

#[pyclass(skip_from_py_object)]
struct InterferenceAnalysisResult {
    #[pyo3(get)]
    horvitz_thompson: f64,
    #[pyo3(get)]
    hajek: f64,
    #[pyo3(get)]
    conservative_variance: f64,
    #[pyo3(get)]
    from_probability_method: String,
    #[pyo3(get)]
    to_probability_method: String,
    #[pyo3(get)]
    minimum_exposure_probability: f64,
    #[pyo3(get)]
    from_rows: usize,
    #[pyo3(get)]
    to_rows: usize,
    #[pyo3(get)]
    from_clusters: Option<usize>,
    #[pyo3(get)]
    to_clusters: Option<usize>,
}

/// Trial-to-target transport estimate of one execution, with its two overlap diagnostics.
#[pyclass(skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct TransportSection {
    #[pyo3(get)]
    ipw: f64,
    #[pyo3(get)]
    selection_probability_min: f64,
    #[pyo3(get)]
    selection_probability_max: f64,
    #[pyo3(get)]
    selection_effective_sample_size: f64,
    #[pyo3(get)]
    selection_extreme_weight_count: usize,
    #[pyo3(get)]
    treatment_probability_min: f64,
    #[pyo3(get)]
    treatment_probability_max: f64,
    #[pyo3(get)]
    treatment_effective_sample_size: f64,
    #[pyo3(get)]
    treatment_extreme_weight_count: usize,
}

impl TransportSection {
    pub(crate) fn from_estimate(estimate: &antecedent::estimate::TransportEffectEstimate) -> Self {
        let overlap = &estimate.overlap;
        Self {
            ipw: estimate.ipw,
            selection_probability_min: overlap.selection.probability_min,
            selection_probability_max: overlap.selection.probability_max,
            selection_effective_sample_size: overlap.selection.effective_sample_size,
            selection_extreme_weight_count: overlap.selection.extreme_weight_count,
            treatment_probability_min: overlap.treatment.probability_min,
            treatment_probability_max: overlap.treatment.probability_max,
            treatment_effective_sample_size: overlap.treatment.effective_sample_size,
            treatment_extreme_weight_count: overlap.treatment.extreme_weight_count,
        }
    }
}

/// Randomized exposure contrast of one execution.
#[pyclass(skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct InterferenceSection {
    #[pyo3(get)]
    horvitz_thompson: f64,
    #[pyo3(get)]
    hajek: f64,
    #[pyo3(get)]
    conservative_variance: f64,
    #[pyo3(get)]
    from_probability_method: String,
    #[pyo3(get)]
    to_probability_method: String,
    #[pyo3(get)]
    minimum_exposure_probability: f64,
    #[pyo3(get)]
    from_exposed_units: Option<usize>,
    #[pyo3(get)]
    to_exposed_units: Option<usize>,
    #[pyo3(get)]
    from_exposed_clusters: Option<usize>,
    #[pyo3(get)]
    to_exposed_clusters: Option<usize>,
    #[pyo3(get)]
    clusters: Option<usize>,
    #[pyo3(get)]
    maximum_exposure_probability: Option<f64>,
    #[pyo3(get)]
    pointwise_interval: Option<(f64, f64, f64, f64, usize, usize, String)>,
    #[pyo3(get)]
    interval_unavailable_reason: Option<String>,
    #[pyo3(get)]
    graphless_support_status: Option<String>,
}

impl InterferenceSection {
    pub(crate) fn from_estimate(
        estimate: &antecedent::estimate::InterferenceEstimate,
        diagnostics: &[antecedent::schema::Diagnostic],
        inference: Option<&antecedent::result::InterferenceInference>,
    ) -> Self {
        let fields = diagnostics
            .iter()
            .find(|diagnostic| {
                matches!(
                    diagnostic.code.as_ref(),
                    "estimate.interference.observational_ipw" | "estimate.interference.young_bound"
                )
            })
            .map(|diagnostic| diagnostic.fields.as_ref());
        let field = |key: &str| {
            fields.and_then(|values| {
                values
                    .iter()
                    .find(|(name, _)| name.as_ref() == key)
                    .map(|(_, value)| value.as_ref())
            })
        };
        Self {
            horvitz_thompson: estimate.contrast.horvitz_thompson,
            hajek: estimate.contrast.hajek,
            conservative_variance: estimate.contrast.conservative_variance,
            from_probability_method: probability_method(estimate.from_probability_method),
            to_probability_method: probability_method(estimate.to_probability_method),
            minimum_exposure_probability: estimate.minimum_exposure_probability,
            from_exposed_units: inference
                .map(|v| v.from_exposed_units)
                .or_else(|| field("from_exposed_units").and_then(|v| v.parse().ok())),
            to_exposed_units: inference
                .map(|v| v.to_exposed_units)
                .or_else(|| field("to_exposed_units").and_then(|v| v.parse().ok())),
            from_exposed_clusters: inference
                .map(|v| v.from_exposed_clusters)
                .or_else(|| field("from_exposed_clusters").and_then(|v| v.parse().ok())),
            to_exposed_clusters: inference
                .map(|v| v.to_exposed_clusters)
                .or_else(|| field("to_exposed_clusters").and_then(|v| v.parse().ok())),
            clusters: inference
                .and_then(|v| {
                    v.interval
                        .as_ref()
                        .map(|interval| interval.first_stage_arm_clusters.iter().sum())
                })
                .or_else(|| field("clusters").and_then(|v| v.parse().ok())),
            maximum_exposure_probability: field("maximum_exposure_probability")
                .and_then(|v| v.parse().ok()),
            pointwise_interval: inference.and_then(|v| {
                v.interval.as_ref().map(|interval| {
                    (
                        interval.lower,
                        interval.upper,
                        interval.standard_error,
                        interval.degrees_of_freedom,
                        interval.first_stage_arm_clusters[0],
                        interval.first_stage_arm_clusters[1],
                        v.method.to_string(),
                    )
                })
            }),
            interval_unavailable_reason: inference
                .and_then(|v| v.interval_unavailable_reason.map(str::to_string)),
            graphless_support_status: inference
                .and_then(|v| v.graphless_support_status.map(|status| status.as_str().to_string())),
        }
    }
}

/// Response functional arguments of a transport query, as `transport._response_args` sends them.
pub(crate) struct ResponseArgs {
    pub(crate) kind: String,
    pub(crate) treatments: Vec<String>,
    pub(crate) outcomes: Vec<String>,
    pub(crate) grid: Option<Vec<f64>>,
    pub(crate) at: Option<Vec<f64>>,
    pub(crate) direction: Option<Vec<f64>>,
    pub(crate) order: u8,
    pub(crate) scale: String,
    pub(crate) weighting: String,
}

/// Single-source transport query over names resolved by `resolve`.
pub(crate) fn transport_query(
    response: ResponseArgs,
    source_population: String,
    target_population: String,
    source_experiments: &[String],
    resolve: impl Fn(&[String]) -> PyResult<Arc<[VariableId]>>,
) -> PyResult<TransportQuery> {
    let functional = build_functional(
        &response.kind,
        &resolve(&response.treatments)?,
        &resolve(&response.outcomes)?,
        response.grid,
        response.at,
        response.direction,
        None,
        None,
        response.order,
        parse_scale(&response.scale)?,
        parse_weighting(&response.weighting)?,
    )?;
    Ok(TransportQuery::new(
        ResponseQuery::new(functional),
        source_population,
        target_population,
        resolve(source_experiments)?,
    ))
}

/// Resolve variable names against a data schema.
pub(crate) fn schema_ids(schema: &CausalSchema, names: &[String]) -> PyResult<Arc<[VariableId]>> {
    names
        .iter()
        .map(|name| crate::graph_build::schema_var_id(schema, name))
        .collect::<PyResult<Vec<_>>>()
        .map(Into::into)
}

/// Assignment design, exposure mapping and contrast of an interference query.
pub(crate) struct InterferenceArgs {
    pub(crate) assignment_kind: String,
    pub(crate) assignment_probabilities: Vec<f64>,
    pub(crate) treated: usize,
    pub(crate) clusters: Vec<u32>,
    pub(crate) treated_clusters: usize,
    pub(crate) low_probability: f64,
    pub(crate) high_probability: f64,
    pub(crate) realized_saturation: Vec<f64>,
    pub(crate) propensity_from: Vec<f64>,
    pub(crate) propensity_to: Vec<f64>,
    pub(crate) propensity_provenance: String,
    pub(crate) assume_network_exchangeability: bool,
    pub(crate) exposure: String,
    pub(crate) from_level: (f64, f64),
    pub(crate) to_level: (f64, f64),
    pub(crate) probability_draws: u32,
}

/// Interference query on `outcome`.
pub(crate) fn interference_query(
    args: InterferenceArgs,
    outcome: VariableId,
) -> PyResult<InterferenceQuery> {
    let assignment = match args.assignment_kind.as_str() {
        "bernoulli" => {
            AssignmentDesign::Bernoulli { probabilities: args.assignment_probabilities.into() }
        }
        "complete" => AssignmentDesign::CompleteRandomization { treated: args.treated },
        "cluster" => AssignmentDesign::ClusterRandomization {
            clusters: args.clusters.into(),
            treated_clusters: args.treated_clusters,
        },
        "saturation" => AssignmentDesign::TwoStageSaturation {
            clusters: args.clusters.into(),
            low_probability: args.low_probability,
            high_probability: args.high_probability,
            high_clusters: args.treated_clusters,
            realized_saturation: args.realized_saturation.into(),
        },
        "observed_exposure" => AssignmentDesign::ObservedExposure {
            clusters: args.clusters.into(),
            propensity_from: args.propensity_from.into(),
            propensity_to: args.propensity_to.into(),
            provenance: match args.propensity_provenance.as_str() {
                "known" => antecedent::query::ExposurePropensityProvenance::Known,
                "externally_estimated" => {
                    antecedent::query::ExposurePropensityProvenance::ExternallyEstimated
                }
                _ => {
                    return Err(crate::value_err(
                        "propensity_provenance must be known or externally_estimated",
                    ));
                }
            },
            assume_network_exchangeability: args.assume_network_exchangeability,
        },
        _ => return Err(crate::value_err("unknown assignment design")),
    };
    let exposure = match args.exposure.as_str() {
        "own_treatment" => ExposureMapping::OwnTreatment,
        "neighbor_count" => ExposureMapping::NeighborCount,
        "neighbor_fraction" => ExposureMapping::NeighborFraction,
        "weighted_neighbor_exposure" => ExposureMapping::WeightedNeighborExposure,
        _ => return Err(crate::value_err("unknown exposure mapping")),
    };
    Ok(InterferenceQuery {
        assignment,
        exposure,
        functional: InterferenceFunctional::ExposureContrast {
            outcome,
            from: ExposureLevel { own: args.from_level.0, neighbors: args.from_level.1 },
            to: ExposureLevel { own: args.to_level.0, neighbors: args.to_level.1 },
        },
        probability_draws: args.probability_draws,
    })
}

#[pyfunction]
#[pyo3(signature = (
    graph, selections, source_population, target_population, source_experiments,
    kind, treatments, outcomes, *, grid=None, at=None, direction=None, order=1,
    scale="identity", weighting="observed", catalog=None
))]
#[allow(clippy::too_many_arguments)]
fn identify_transport(
    graph: PyRef<'_, Admg>,
    selections: Vec<String>,
    source_population: String,
    target_population: String,
    source_experiments: Vec<String>,
    kind: String,
    treatments: Vec<String>,
    outcomes: Vec<String>,
    grid: Option<Vec<f64>>,
    at: Option<Vec<f64>>,
    direction: Option<Vec<f64>>,
    order: u8,
    scale: &str,
    weighting: &str,
    catalog: Option<&Bound<'_, PyAny>>,
) -> PyResult<TransportIdentificationResult> {
    let resolve = |names: &[String]| resolve_names(&graph, names);
    let mut query = transport_query(
        ResponseArgs {
            kind,
            treatments,
            outcomes,
            grid,
            at,
            direction,
            order,
            scale: scale.to_owned(),
            weighting: weighting.to_owned(),
        },
        source_population,
        target_population,
        &source_experiments,
        resolve,
    )?;
    let original_catalog = if let Some(catalog) = catalog {
        let parsed = parse_catalog(catalog, &graph)?;
        query = query.with_catalog(parsed.clone()).map_err(error)?;
        Some(parsed)
    } else {
        None
    };
    let selection_ids = resolve_names(&graph, &selections)?;
    let diagram = SelectionDiagram::try_new(graph.aligned_to_names(&graph.names)?, selection_ids)
        .map_err(py_err)?;
    let result = TransportIdentifier::new()
        .identify(&diagram, &query)
        .map_err(crate::transport_common::error)?;
    transport_result(
        result,
        &graph,
        original_catalog,
        (query.source_population.to_string(), query.target_population.to_string()),
    )
}

fn parse_catalog_environments(
    catalog: &Bound<'_, PyAny>,
    graph: &Admg,
) -> PyResult<Vec<antecedent::query::Environment>> {
    use antecedent::query::{Environment, VariableCoordinate, VariableDomain};
    let names = |object: &Bound<'_, PyAny>, field: &str| -> PyResult<Arc<[VariableId]>> {
        resolve_names(graph, &object.getattr(field)?.extract::<Vec<String>>()?)
    };
    let mut environments = Vec::new();
    for env in catalog.getattr("environments")?.try_iter()? {
        let env = env?;
        let mut coordinates = Vec::new();
        for coordinate in env.getattr("variables")?.try_iter()? {
            let coordinate = coordinate?;
            let name: String = coordinate.getattr("name")?.extract()?;
            let variable = resolve_names(graph, &[name])?[0];
            let domain = match coordinate.getattr("domain")?.extract::<String>()?.as_str() {
                "unspecified" => VariableDomain::Unspecified,
                "continuous" => VariableDomain::Continuous,
                "binary" => VariableDomain::Binary,
                "count" => VariableDomain::Count,
                "categorical" => VariableDomain::Categorical {
                    cardinality: coordinate.getattr("cardinality")?.extract()?,
                },
                _ => return Err(crate::value_err("unknown variable domain")),
            };
            let unit: Option<String> = coordinate.getattr("unit")?.extract()?;
            coordinates.push(VariableCoordinate { variable, domain, unit: unit.map(Arc::from) });
        }
        environments.push(
            Environment::try_new(
                env.getattr("identity")?.extract::<String>()?,
                coordinates,
                names(&env, "selection_targets")?,
            )
            .map_err(error)?,
        );
    }
    Ok(environments)
}

fn parse_catalog_bindings(
    catalog: &Bound<'_, PyAny>,
    ids: &std::collections::HashMap<String, antecedent::schema::RegimeId>,
) -> PyResult<Vec<antecedent::query::RegimeBinding>> {
    use antecedent::query::{DependenceGroup, RegimeBinding, SamplingDesign};
    let mut bindings = Vec::new();
    for binding in catalog.getattr("bindings")?.try_iter()? {
        let binding = binding?;
        let name: String = binding.getattr("regime")?.extract()?;
        let regime = *ids.get(&name).ok_or_else(|| crate::value_err("unknown bound regime"))?;
        let sampling = match binding.getattr("sampling")?.extract::<String>()?.as_str() {
            "independent" => SamplingDesign::Independent,
            "clustered" => SamplingDesign::Clustered,
            "unknown" => SamplingDesign::Unknown,
            _ => return Err(crate::value_err("unknown sampling design")),
        };
        let dependence = match binding.getattr("dependence")?.extract::<String>()?.as_str() {
            "independent_studies" => DependenceGroup::IndependentStudies,
            "linked_units" => DependenceGroup::LinkedUnits,
            "unknown_dependence" => DependenceGroup::UnknownDependence,
            _ => return Err(crate::value_err("unknown dependence group")),
        };
        bindings.push(RegimeBinding {
            dataset_identity: binding
                .getattr("dataset_identity")?
                .extract::<Option<String>>()?
                .map(Arc::from),
            regime,
            snapshot_identity: Arc::from(
                binding.getattr("snapshot_identity")?.extract::<String>()?,
            ),
            schema_names: binding
                .getattr("schema_names")?
                .extract::<Vec<String>>()?
                .into_iter()
                .map(Arc::from)
                .collect::<Vec<_>>()
                .into(),
            sampling,
            dependence,
            weights: binding
                .getattr("weights_snapshot")?
                .extract::<Option<String>>()?
                .map(|s| antecedent::query::SupportedWeights { snapshot_identity: Arc::from(s) }),
        });
    }
    Ok(bindings)
}

pub(crate) fn parse_catalog(
    catalog: &Bound<'_, PyAny>,
    graph: &Admg,
) -> PyResult<antecedent::query::EvidenceCatalog> {
    use antecedent::query::{
        DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, RegimeKind,
        TargetSampling,
    };
    use antecedent::schema::RegimeId;
    let names = |object: &Bound<'_, PyAny>, field: &str| -> PyResult<Arc<[VariableId]>> {
        resolve_names(graph, &object.getattr(field)?.extract::<Vec<String>>()?)
    };
    let environments = parse_catalog_environments(catalog, graph)?;
    let mut regimes = Vec::new();
    let mut ids = std::collections::HashMap::new();
    let mut entries = catalog
        .getattr("regimes")?
        .try_iter()?
        .map(|regime| {
            let regime = regime?;
            let label = regime.getattr("id")?.extract::<String>()?;
            Ok((label, regime))
        })
        .collect::<PyResult<Vec<_>>>()?;
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (index, (name, regime)) in entries.into_iter().enumerate() {
        let id = RegimeId::from_raw(u32::try_from(index).map_err(error)?);
        if ids.insert(name.clone(), id).is_some() {
            return Err(crate::value_err("duplicate regime id"));
        }
        let kind = match regime.getattr("kind")?.extract::<String>()?.as_str() {
            "observational" => RegimeKind::Observational,
            "experimental" => RegimeKind::Experimental,
            _ => return Err(crate::value_err("unknown regime kind")),
        };
        let evidence_kind = match regime.getattr("evidence_kind")?.extract::<String>()?.as_str() {
            "available" => EvidenceKind::Available,
            "manipulable" => EvidenceKind::Manipulable,
            "proposed" => EvidenceKind::Proposed,
            _ => return Err(crate::value_err("unknown evidence kind")),
        };
        let measured = names(&regime, "measured")?;
        let distribution = match regime.getattr("distribution")?.extract::<String>()?.as_str() {
            "joint" => DistributionAvailability::Joint,
            "separate_marginals" => {
                DistributionAvailability::SeparateMarginals { variables: Arc::clone(&measured) }
            }
            _ => return Err(crate::value_err("unknown distribution availability")),
        };
        let values: std::collections::BTreeMap<String, f64> =
            regime.getattr("intervention_values")?.extract()?;
        let assignments = values
            .into_iter()
            .map(|(name, value)| {
                Ok(antecedent::query::InterventionAssignment {
                    variable: resolve_names(graph, &[name])?[0],
                    value: antecedent::prelude::Value::f64(value),
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let conditioned_on = names(&regime, "conditioned_on")?;
        // Descriptor fields are optional so regime-like objects without them
        // keep today's semantics: a measured law of the whole population.
        let optional = |field: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
            match regime.getattr(field) {
                Ok(value) => Ok(Some(value).filter(|value| !value.is_none())),
                // Only a missing attribute is an absent descriptor; a property that raises
                // is the caller's failure and must surface.
                Err(error)
                    if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(regime.py()) =>
                {
                    Ok(None)
                }
                Err(error) => Err(error),
            }
        };
        let study = optional("study")?.map(|v| v.extract::<String>()).transpose()?.map(Arc::from);
        let selected = match optional("selected_on")? {
            Some(value) => resolve_names(graph, &value.extract::<Vec<String>>()?)?,
            None => Vec::new().into(),
        };
        let selection = if selected.is_empty() {
            antecedent::query::SamplingSelection::Population
        } else {
            antecedent::query::SamplingSelection::SelectedOn { variables: selected }
        };
        let origin = match optional("model_artifact")? {
            Some(value) => antecedent::query::LawOrigin::ModelArtifact {
                artifact: Arc::from(value.extract::<String>()?),
            },
            None => antecedent::query::LawOrigin::Measured,
        };
        regimes.push(
            EvidenceRegime::try_new(
                id,
                kind,
                evidence_kind,
                names(&regime, "interventions")?,
                assignments,
                measured,
                regime.getattr("population")?.extract::<String>()?,
                distribution,
            )
            .and_then(|mut r| {
                r.label = Some(Arc::from(name.as_str()));
                r.study = study;
                r.selection = selection;
                r.origin = origin;
                r.project(antecedent::query::EvidenceProjection::Condition { on: conditioned_on })
            })
            .map_err(error)?,
        );
    }
    let bindings = parse_catalog_bindings(catalog, &ids)?;
    let target_sampling =
        match catalog.getattr("target_sampling")?.extract::<Option<String>>()?.as_deref() {
            None => None,
            Some("supplied_population_law") => Some(TargetSampling::SuppliedPopulationLaw),
            Some("representative_sample") => Some(TargetSampling::RepresentativeSample),
            Some("supported_weighted_design") => Some(TargetSampling::SupportedWeightedDesign),
            Some("convenience_sample") => Some(TargetSampling::ConvenienceSample),
            _ => return Err(crate::value_err("unknown target sampling")),
        };
    EvidenceCatalog::try_new(environments, regimes, bindings, target_sampling)
        .and_then(|catalog| catalog.canonicalized())
        .map_err(error)
}

fn resolve_names(graph: &Admg, names: &[String]) -> PyResult<Arc<[VariableId]>> {
    names
        .iter()
        .map(|name| graph.name_index(name).map(|id| VariableId::from_raw(id.raw())))
        .collect::<PyResult<Vec<_>>>()
        .map(Into::into)
}

fn parse_scale(value: &str) -> PyResult<DerivativeScale> {
    match value {
        "identity" => Ok(DerivativeScale::Identity),
        "log_treatment" => Ok(DerivativeScale::LogTreatment),
        "log_outcome" => Ok(DerivativeScale::LogOutcome),
        "log_log" => Ok(DerivativeScale::LogLog),
        _ => Err(crate::value_err("unknown derivative scale")),
    }
}

fn parse_weighting(value: &str) -> PyResult<DerivativeWeighting> {
    match value {
        "observed" => Ok(DerivativeWeighting::Observed),
        _ => Err(crate::value_err(
            "transport identification currently supports weighting='observed'",
        )),
    }
}

fn variable_names(ids: &[VariableId], names: &[String]) -> PyResult<Vec<String>> {
    ids.iter()
        .map(|id| {
            names
                .get(id.as_usize())
                .cloned()
                .ok_or_else(|| serialization_error("transport formula contains unknown variable"))
        })
        .collect()
}

fn transport_result(
    result: TransportIdentification,
    graph: &Admg,
    original_catalog: Option<antecedent::query::EvidenceCatalog>,
    original_populations: (String, String),
) -> PyResult<TransportIdentificationResult> {
    let names = &graph.names;
    let mut out = TransportIdentificationResult {
        transportable: false,
        outcome: result.outcome().kind.as_str().to_owned(),
        formula_kind: None,
        rule: None,
        reason: None,
        message: None,
        selection_targets: Vec::new(),
        marginalize: Vec::new(),
        factor_populations: Vec::new(),
        factor_variables: Vec::new(),
        factor_conditioned_on: Vec::new(),
        factor_interventions: Vec::new(),
        factor_regimes: Vec::new(),
        expr_pretty: None,
        expr_latex: None,
        leaf_populations: Vec::new(),
        leaf_regimes: Vec::new(),
        expr_root: None,
        expr_wire_json: None,
        graph_names: names.clone(),
        graph: Admg { admg: graph.admg.clone(), names: names.clone() },
        original_catalog,
        identification_arena: None,
        identification: result.clone(),
        original_populations,
    };
    match result {
        TransportIdentification::NotCertified(certificate) => {
            out.reason = Some(certificate.reason.to_string());
            out.message = Some(certificate.message.to_string());
            out.selection_targets = variable_names(&certificate.witness, names)?;
        }
        TransportIdentification::MissingEvidence(certificate) => {
            out.reason = Some(certificate.reason.to_string());
            out.message = Some(certificate.message.to_string());
            out.selection_targets = variable_names(&certificate.missing, names)?;
        }
        TransportIdentification::Transportable { formula, certificate } => {
            out.transportable = true;
            out.rule = Some(certificate.rule.to_string());
            out.selection_targets = variable_names(&certificate.selection_targets, names)?;
            let factors = match &formula {
                TransportFormula::Direct(factor) => {
                    out.formula_kind = Some("direct".into());
                    vec![factor.clone()]
                }
                TransportFormula::Standardize { over, source_response, target_law } => {
                    out.formula_kind = Some("standardize".into());
                    out.marginalize = variable_names(over, names)?;
                    vec![source_response.clone(), target_law.clone()]
                }
                TransportFormula::RecursiveFactorization { sum_out, factors } => {
                    out.formula_kind = Some("recursive_factorization".into());
                    out.marginalize = variable_names(sum_out, names)?;
                    factors.to_vec()
                }
            };
            for factor in &factors {
                out.factor_regimes.push(factor.regime.map(antecedent::schema::RegimeId::raw));
                out.factor_populations.push(factor.population.to_string());
                out.factor_variables.push(variable_names(&factor.variables, names)?);
                out.factor_conditioned_on.push(variable_names(&factor.conditioned_on, names)?);
                out.factor_interventions.push(variable_names(&factor.interventions, names)?);
            }
            let mut arena = CausalExprArena::new();
            let root = lower_transport_formula(&mut arena, &formula);
            antecedent::identify::bind_transport_derivation(
                &mut arena,
                root,
                &certificate,
                "catalog-bound transport formula",
            );
            out.expr_pretty = Some(arena.pretty(root));
            out.expr_latex = Some(arena.latex(root));
            for binding in arena.leaf_bindings(root) {
                out.leaf_populations.push(binding.population.to_string());
                out.leaf_regimes.push(binding.regime.map(antecedent::schema::RegimeId::raw));
            }
            out.expr_root = Some(root.raw());
            let wire = expr_arena_to_wire(&arena).map_err(py_err)?;
            out.identification_arena = Some(wire.clone());
            out.expr_wire_json = Some(serde_json::to_string(&wire).map_err(error)?);
        }
    }
    Ok(out)
}

type ReloadedExpression = (String, String, Vec<String>, Vec<Option<u32>>, Vec<u32>);

#[pyfunction]
fn roundtrip_expr_arena(wire_json: &str, root: u32) -> PyResult<ReloadedExpression> {
    let wire: antecedent::io::ExprArenaWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(wire_json)?).map_err(error)?;
    let arena = expr_arena_from_wire(&wire).map_err(py_err)?;
    if root as usize >= arena.len() {
        return Err(serialization_error("expression root is out of range"));
    }
    let root = antecedent::estimate::ExprId::from_raw(root);
    let pretty = arena.pretty(root);
    let latex = arena.latex(root);
    let mut populations = Vec::new();
    let mut regimes = Vec::new();
    for binding in arena.leaf_bindings(root) {
        populations.push(binding.population.to_string());
        regimes.push(binding.regime.map(antecedent::schema::RegimeId::raw));
    }
    let free = arena.free_variables(root).into_iter().map(VariableId::raw).collect();
    Ok((pretty, latex, populations, regimes, free))
}

#[pyfunction]
#[pyo3(signature = (identification, *, outcome, trial, selection_probability, grid, observed_regression, target_regression, response_weight, seed=0, cancel=None))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn estimate_transport_response_grid(
    py: Python<'_>,
    identification: PyRef<'_, TransportIdentificationResult>,
    outcome: Vec<f64>,
    trial: Vec<bool>,
    selection_probability: Vec<f64>,
    grid: Vec<f64>,
    observed_regression: Vec<f64>,
    target_regression: Vec<f64>,
    response_weight: Vec<f64>,
    seed: u64,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let certificate = identification.identification.clone();
    let mut ctx = crate::py_execution_context(seed, 1);
    if cancel.is_some() {
        crate::apply_cancel(&mut ctx, cancel);
    }
    let estimate = detach_catch(py, move || {
        antecedent::estimate::transport_augmented_response_grid_with_context(
            &certificate,
            &outcome,
            &trial,
            &selection_probability,
            &antecedent::estimate::ResponseGridInputs {
                grid: &grid,
                observed_regression: &observed_regression,
                target_regression: &target_regression,
                response_weight: &response_weight,
            },
            &ctx,
        )
        .map_err(py_err)
    })?;
    Ok(serde_json::json!({
        "grid": estimate.grid.as_ref(), "mean": estimate.mean.as_ref(),
        "source_effective_sample_size": estimate.source_effective_sample_size.as_ref(),
        "selection_overlap": {
            "probability_min": estimate.selection_overlap.probability_min,
            "probability_max": estimate.selection_overlap.probability_max,
            "effective_sample_size": estimate.selection_overlap.effective_sample_size,
            "extreme_weight_count": estimate.selection_overlap.extreme_weight_count,
        },
    })
    .to_string())
}

#[pyfunction]
#[pyo3(signature = (
    identification, outcome, treatment, trial, selection_probability, treatment_probability, *,
    mu0=None, mu1=None, seed=0, cancel=None
))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn estimate_trial_transport(
    py: Python<'_>,
    identification: PyRef<'_, TransportIdentificationResult>,
    outcome: PyReadonlyArray1<'_, f64>,
    treatment: Vec<bool>,
    trial: Vec<bool>,
    selection_probability: PyReadonlyArray1<'_, f64>,
    treatment_probability: PyReadonlyArray1<'_, f64>,
    mu0: Option<PyReadonlyArray1<'_, f64>>,
    mu1: Option<PyReadonlyArray1<'_, f64>>,
    seed: u64,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<TrialTransportResult> {
    if mu0.is_some() != mu1.is_some() {
        return Err(crate::value_err("mu0 and mu1 must be supplied together"));
    }
    // Gate on the certificate the `TransportIdentificationResult` was actually built from, not
    // on its `transportable` getter: estimating a transported contrast without a positive
    // identification certificate would silently report a number for a quantity that was never
    // shown to be identified.
    let rule = match &identification.identification {
        TransportIdentification::NotCertified(certificate) => {
            return Err(py_err(antecedent::estimate::EstimationError::not_certified(
                "trial-to-target effect",
                &certificate.reason,
                &certificate.message,
            )));
        }
        TransportIdentification::MissingEvidence(certificate) => {
            return Err(py_err(antecedent::estimate::EstimationError::not_certified(
                "trial-to-target effect",
                &certificate.reason,
                &certificate.message,
            )));
        }
        TransportIdentification::Transportable { certificate, .. } => certificate.rule.to_string(),
    };
    let y = crate::float_buffers::logical(&outcome).into_owned();
    let selection = crate::float_buffers::logical(&selection_probability).into_owned();
    let propensity = crate::float_buffers::logical(&treatment_probability).into_owned();
    let mu0 = mu0.map(|values| crate::float_buffers::logical(&values).into_owned());
    let mu1 = mu1.map(|values| crate::float_buffers::logical(&values).into_owned());
    let identification = identification.identification.clone();
    let mut ctx = crate::py_execution_context(seed, 1);
    if cancel.is_some() {
        crate::apply_cancel(&mut ctx, cancel);
    }
    // Buffers are owned copies now; run the estimator off the GIL like the
    // interference path below.
    let estimate = detach_catch(py, move || {
        let regressions = mu0.as_deref().zip(mu1.as_deref());
        antecedent::estimate::trial_to_target_effect_with_context(
            &identification,
            &y,
            &treatment,
            &trial,
            &selection,
            &propensity,
            regressions,
            &ctx,
        )
        .map_err(py_err)
    })?;
    Ok(TrialTransportResult {
        rule,
        ipw: estimate.ipw,
        aipw: estimate.aipw,
        selection_probability_min: estimate.overlap.selection.probability_min,
        selection_probability_max: estimate.overlap.selection.probability_max,
        selection_effective_sample_size: estimate.overlap.selection.effective_sample_size,
        selection_extreme_weight_count: estimate.overlap.selection.extreme_weight_count,
        treatment_probability_min: estimate.overlap.treatment.probability_min,
        treatment_probability_max: estimate.overlap.treatment.probability_max,
        treatment_effective_sample_size: estimate.overlap.treatment.effective_sample_size,
        treatment_extreme_weight_count: estimate.overlap.treatment.extreme_weight_count,
    })
}

/// Transport a trial contrast to a weighted target population: the target is the
/// non-participant rows reweighted by the declared kernel or row weights over the covariate
/// columns, behind the facade's overlap gate. The semantics are the facade's.
#[pyfunction]
#[pyo3(signature = (
    identification, outcome, treatment, trial, selection_probability, treatment_probability,
    covariate_names, covariates, target, *, mu0=None, mu1=None
))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn estimate_trial_weighted_target<'py>(
    py: Python<'py>,
    identification: PyRef<'_, TransportIdentificationResult>,
    outcome: PyReadonlyArray1<'_, f64>,
    treatment: Vec<bool>,
    trial: Vec<bool>,
    selection_probability: PyReadonlyArray1<'_, f64>,
    treatment_probability: PyReadonlyArray1<'_, f64>,
    covariate_names: Vec<String>,
    covariates: Vec<PyReadonlyArray1<'_, f64>>,
    target: &Bound<'py, pyo3::types::PyDict>,
    mu0: Option<PyReadonlyArray1<'_, f64>>,
    mu1: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use pyo3::types::PyDict;
    if mu0.is_some() != mu1.is_some() {
        return Err(crate::value_err("mu0 and mu1 must be supplied together"));
    }
    if covariate_names.len() != covariates.len() {
        return Err(crate::value_err("covariate_names and covariates differ in length"));
    }
    let declaration = crate::weighted_target_api::parse(target)?;
    let to_vec =
        |values: &PyReadonlyArray1<'_, f64>| crate::float_buffers::logical(values).into_owned();
    let y: Vec<f64> = to_vec(&outcome);
    let selection: Vec<f64> = to_vec(&selection_probability);
    let propensity: Vec<f64> = to_vec(&treatment_probability);
    let mu0: Option<Vec<f64>> = mu0.as_ref().map(to_vec);
    let mu1: Option<Vec<f64>> = mu1.as_ref().map(to_vec);
    let columns: Vec<Vec<f64>> = covariates.iter().map(to_vec).collect();
    let certificate = identification.identification.clone();
    let rule = match &certificate {
        TransportIdentification::Transportable { certificate, .. } => certificate.rule.to_string(),
        _ => String::new(),
    };
    let result = detach_catch(py, move || {
        let pairs: Vec<(&str, &[f64])> = covariate_names
            .iter()
            .map(String::as_str)
            .zip(columns.iter().map(Vec::as_slice))
            .collect();
        let table = antecedent::prelude::TabularData::from_f64_columns(pairs)
            .map_err(crate::value_err_display)?;
        let regressions = mu0.as_deref().zip(mu1.as_deref());
        antecedent::transport_trial_to_weighted_target(
            &declaration,
            &table,
            &certificate,
            &y,
            &treatment,
            &trial,
            &selection,
            &propensity,
            regressions,
        )
        .map_err(py_err)
    })?;
    let estimate = result.estimate;
    let out = PyDict::new(py);
    out.set_item("rule", rule)?;
    out.set_item("ipw", estimate.effect.ipw)?;
    out.set_item("aipw", estimate.effect.aipw)?;
    out.set_item("ipw_se", estimate.ipw_se)?;
    out.set_item("aipw_se", estimate.aipw_se)?;
    let overlap = &estimate.effect.overlap;
    for (prefix, diagnostic) in
        [("selection", &overlap.selection), ("treatment", &overlap.treatment)]
    {
        out.set_item(format!("{prefix}_probability_min"), diagnostic.probability_min)?;
        out.set_item(format!("{prefix}_probability_max"), diagnostic.probability_max)?;
        out.set_item(format!("{prefix}_effective_sample_size"), diagnostic.effective_sample_size)?;
        out.set_item(format!("{prefix}_extreme_weight_count"), diagnostic.extreme_weight_count)?;
    }
    let report = crate::weighted_target_api::report_to_dict(py, &result.report)?;
    let trial_overlap = PyDict::new(py);
    let t = &estimate.trial_overlap;
    trial_overlap.set_item("n_rows", t.n_rows)?;
    trial_overlap.set_item("n_support", t.n_support)?;
    trial_overlap.set_item("support_fraction", t.support_fraction)?;
    trial_overlap.set_item("kish_ess", t.kish_ess)?;
    trial_overlap.set_item("ess_fraction", t.ess_fraction)?;
    trial_overlap.set_item("max_weight_share", t.max_weight_share)?;
    report.set_item("trial_overlap", trial_overlap)?;
    out.set_item("report", report)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    outcome, assignment, edges, assignment_kind, assignment_probabilities, treated,
    clusters, treated_clusters, exposure, from_level, to_level, *, probability_draws=10_000,
    seed=1, work_limit=None, cancel=None, support_clusters=None
))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn estimate_network_interference(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    assignment: Vec<bool>,
    edges: Vec<(u64, u64, f64)>,
    assignment_kind: String,
    assignment_probabilities: Vec<f64>,
    treated: usize,
    clusters: Vec<u32>,
    treated_clusters: usize,
    exposure: String,
    from_level: (f64, f64),
    to_level: (f64, f64),
    probability_draws: u32,
    seed: u64,
    work_limit: Option<u64>,
    cancel: Option<crate::PyCancellationToken>,
    support_clusters: Option<Vec<i64>>,
) -> PyResult<InterferenceAnalysisResult> {
    // PyO3 has already extracted the supplied vectors; admit the new native
    // batch and declaration storage before converting a possibly strided array.
    let mut ctx = crate::py_execution_context(seed, 1);
    if cancel.is_some() {
        crate::apply_cancel(&mut ctx, cancel);
    }
    if let Some(limit) = work_limit {
        ctx = ctx.with_exposure_probability_work_limit(limit);
    }
    let input_bytes = u64::try_from(outcome.as_array().len())
        .ok()
        .and_then(|n| n.checked_mul(16))
        .and_then(|n| u64::try_from(clusters.len()).ok()?.checked_mul(8)?.checked_add(n))
        .and_then(|n| {
            u64::try_from(assignment_probabilities.len()).ok()?.checked_mul(16)?.checked_add(n)
        })
        .ok_or_else(|| crate::CausalResourceError::new_err("interference input size overflow"))?;
    let input_lease =
        antecedent::execution::retain(&ctx, input_bytes).map_err(|error| match error {
            antecedent::execution::AdmissionRefusal::Cancelled => {
                crate::CausalCancelledError::new_err("cancelled")
            }
            other @ antecedent::execution::AdmissionRefusal::Refused(_) => {
                crate::CausalResourceError::new_err(other.to_string())
            }
        })?;
    let names = vec!["outcome".to_owned()];
    let batch = numeric_columns_to_batch(&names, &[crate::NumericColumn::F64(outcome)])?;
    if matches!(assignment_kind.as_str(), "saturation" | "observed_exposure") {
        return Err(crate::value_err(format!(
            "assignment_kind {assignment_kind:?} needs saturation levels or exposure propensities \
             that this entry point does not take; use bernoulli, complete or cluster"
        )));
    }
    let query = interference_query(
        InterferenceArgs {
            assignment_kind,
            assignment_probabilities,
            treated,
            clusters,
            treated_clusters,
            low_probability: 0.0,
            high_probability: 0.0,
            realized_saturation: Vec::new(),
            propensity_from: Vec::new(),
            propensity_to: Vec::new(),
            propensity_provenance: "known".into(),
            assume_network_exchangeability: false,
            exposure,
            from_level,
            to_level,
            probability_draws,
        },
        VariableId::from_raw(0),
    )?;
    let returned = detach_catch(py, move || {
        let edge_count = u64::try_from(edges.len()).unwrap_or(u64::MAX);
        let units = u64::try_from(assignment.len()).unwrap_or(u64::MAX);
        let network_bytes = edge_count
            .checked_mul(96)
            .and_then(|e| units.checked_add(1)?.checked_mul(8)?.checked_add(e))
            .ok_or_else(|| {
                crate::CausalResourceError::new_err("network workspace size overflow")
            })?;
        let _network_lease =
            antecedent::execution::retain(&ctx, network_bytes).map_err(|error| match error {
                antecedent::execution::AdmissionRefusal::Cancelled => {
                    crate::CausalCancelledError::new_err("cancelled")
                }
                other @ antecedent::execution::AdmissionRefusal::Refused(_) => {
                    crate::CausalResourceError::new_err(other.to_string())
                }
            })?;
        // The estimate admits its exposure probability work as the computation that runs on
        // this network, exact or Monte Carlo, before it computes any probability.
        let loaded = batch.loaded()?;
        let network_edges = edges
            .into_iter()
            .map(|(from, to, weight)| NetworkEdge::new(from, to, weight))
            .collect::<Vec<_>>();
        let network = NetworkData::try_new(loaded.data, network_edges).map_err(py_err)?;
        let result = antecedent::support::raw_native::estimate_network_interference(
            &query,
            &network,
            &assignment,
            seed,
            &ctx,
        )
        .map_err(crate::direct_publication::map_error(|error| match error {
            antecedent::estimate::EstimationError::Stats(
                antecedent::inference::StatsError::Cancelled,
            ) => crate::CausalCancelledError::new_err("cancelled"),
            antecedent::estimate::EstimationError::Stats(
                error @ (antecedent::inference::StatsError::ResourceLimit { .. }
                | antecedent::inference::StatsError::WorkLimit { .. }),
            ) => crate::CausalResourceError::new_err(error.to_string()),
            other => py_err(other),
        }))?;
        let support = antecedent::estimate::observed_exposure_support(
            &query,
            &network,
            &assignment,
            support_clusters.as_deref(),
        )
        .map_err(py_err)?;
        // The lease covers the whole computation above.
        drop(input_lease);
        Ok((result, support))
    })?;
    let (returned, support) = returned;
    let result = crate::direct_publication::capture(returned);
    Ok(InterferenceAnalysisResult {
        horvitz_thompson: result.contrast.horvitz_thompson,
        hajek: result.contrast.hajek,
        conservative_variance: result.contrast.conservative_variance,
        from_probability_method: probability_method(result.from_probability_method),
        to_probability_method: probability_method(result.to_probability_method),
        minimum_exposure_probability: result.minimum_exposure_probability,
        from_rows: support.from_rows,
        to_rows: support.to_rows,
        from_clusters: support.from_clusters,
        to_clusters: support.to_clusters,
    })
}

fn probability_method(method: antecedent::inference::ExposureProbabilityMethod) -> String {
    match method {
        antecedent::inference::ExposureProbabilityMethod::Exact => "exact".into(),
        antecedent::inference::ExposureProbabilityMethod::MonteCarlo { draws, seed } => {
            format!("monte_carlo(draws={draws},seed={seed})")
        }
        antecedent::inference::ExposureProbabilityMethod::SuppliedKnown => "supplied_known".into(),
        antecedent::inference::ExposureProbabilityMethod::SuppliedExternallyEstimated => {
            "supplied_externally_estimated".into()
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TransportIdentificationResult>()?;
    m.add_class::<CheckedTransportProgram>()?;
    m.add_class::<TrialTransportResult>()?;
    m.add_class::<InterferenceAnalysisResult>()?;
    m.add_class::<TransportSection>()?;
    m.add_class::<InterferenceSection>()?;
    m.add_function(wrap_pyfunction!(identify_transport, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip_expr_arena, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_trial_transport, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_trial_weighted_target, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_transport_response_grid, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_network_interference, m)?)?;
    Ok(())
}
