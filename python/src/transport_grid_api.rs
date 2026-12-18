//! Native authority for retained exact and empirical response grids.
use crate::transport_common::{error, resolve};
use crate::{
    graphs::Admg, transport_exact_api::ClassicalTransportStage,
    transport_interference_api::parse_catalog,
};
use antecedent::analysis::{
    TransportGridData, TransportGridPoint, TransportGridQuery, TransportGridResult,
    TransportGridState,
};
use antecedent::estimate::{Assignment, EmpiricalTableOptions, ExactEvaluationLimits};
use antecedent::prelude::{ExecutionContext, Value};
use pyo3::prelude::*;
use std::collections::BTreeMap;

/// Frame marker, and study-container node kind, of an exported response grid.
const GRID_PREFIX: &[u8] = b"ANTECEDENT-TRANSPORT-GRID\x01";

#[derive(Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "private enum held once per prepared study; boxing would only add an indirection"
)]
enum GridPreparation {
    Deferred(antecedent::analysis::DeferredTransportGrid),
    Ready(antecedent::PreparedStudy<TransportGridState>),
}
impl GridPreparation {
    fn query(&self) -> &TransportGridQuery {
        match self {
            Self::Deferred(value) => value.query(),
            Self::Ready(value) => value.query(),
        }
    }
    fn materialize(
        &self,
        ctx: &ExecutionContext,
    ) -> PyResult<antecedent::PreparedStudy<TransportGridState>> {
        match self {
            Self::Deferred(value) => value.materialize(ctx).map_err(error),
            Self::Ready(value) => Ok(value.clone()),
        }
    }
    fn inspect(&self) -> antecedent::contract::ReasoningView {
        match self {
            Self::Deferred(value) => value.inspect(),
            Self::Ready(value) => value.inspect(),
        }
    }
    fn can_reestimate(&self) -> bool {
        match self {
            Self::Deferred(_) => true,
            Self::Ready(value) => value.can_reestimate(),
        }
    }
}
#[pyclass(skip_from_py_object)]
#[derive(Clone)]
struct PreparedTransportGridStage {
    inner: GridPreparation,
    names: Vec<String>,
    last: Option<TransportGridResult>,
    options: Option<EmpiricalTableOptions>,
    memory: Option<u64>,
    max_support_rows: usize,
    /// Stream seed of later estimates: the caller's `seed` at preparation, 0 for a consumed artifact
    /// (its result was computed before this stage existed).
    seed: u64,
}
impl PreparedTransportGridStage {
    fn ctx(&self, cancel: Option<crate::PyCancellationToken>) -> ExecutionContext {
        crate::transport_common::execution_context(self.seed, self.memory, cancel)
    }
    fn data(&self, data: &Bound<'_, PyAny>) -> PyResult<TransportGridData> {
        let graph = Admg {
            admg: self.inner.query().diagram.causal_graph().clone(),
            names: self.names.clone(),
        };
        let catalog = self.inner.query().functional.catalog();
        if let Some(options) = self.options {
            Ok(TransportGridData::Statistical(
                crate::transport_statistical_api::parse_statistical_input(
                    data,
                    catalog,
                    &graph,
                    self.max_support_rows,
                )?,
                options,
            ))
        } else {
            Ok(TransportGridData::Exact(crate::transport_exact_api::parse_exact_data(
                &data.getattr("laws")?,
                catalog,
                &graph,
                self.max_support_rows,
            )?))
        }
    }
    #[allow(clippy::single_match_else)] // The remaining two variants share a complete distribution.
    fn payload(&self, result: &TransportGridResult) -> PyResult<String> {
        let points=result.points().iter().zip(&self.inner.query().at).map(|(point,at)| -> PyResult<_> {
            let coordinates:BTreeMap<_,_>=at.entries().iter().map(|(v,x)|(self.names[v.as_usize()].as_str(),x.as_f64())).collect();
            match point {
                TransportGridPoint::Unavailable(failure)=>Ok(serde_json::json!({"at":coordinates,"status":failure.kind,"support_status":point.support_status().as_str(),"detail":failure.detail,"factor_diagnostic":antecedent::io::transport_grid_wire::TransportGridFailureWire::from_failure(failure)})),
                _=>{
                    let distribution=point.distribution().ok_or_else(|| error("transport.executable_point_missing_distribution"))?;
                    let query=self.inner.query().functional.derivation().query();
                    let means:BTreeMap<_,_>=query.outcomes.iter().map(|v|(self.names[v.as_usize()].as_str(),distribution.mean(*v).ok())).collect();
                    let uncertainty=match point {TransportGridPoint::Statistical(_,r)=>{
                        let est=r.estimate();serde_json::json!({"available":est.uncertainty.is_some()&&est.uncertainty_reason.is_none(),"reason":est.uncertainty_reason.as_deref(),"scope":"pointwise","calibration_status":"not_bound_to_this_execution","replicate_ids":est.replicate_ids.as_deref(),"atom_intervals":est.atom_intervals.as_deref(),"mean_intervals":est.mean_intervals.as_ref().map(|rows|rows.iter().map(|(v,l,u)|(self.names[v.as_usize()].as_str(),l,u)).collect::<Vec<_>>()),"replicates_failed":est.uncertainty.as_ref().map(|row|row.replicates_failed)})
                    },_=>serde_json::json!({"available":false,"reason":"exact_supplied_law_no_sampling_uncertainty"})};
                    let support:Vec<_>=distribution.support.iter().map(|s|serde_json::json!({"expression":s.expression.raw(),"status":s.status,"denominator":s.denominator,"assignment":s.assignment.iter().map(|(v,x)|(self.names[v.as_usize()].as_str(),x.as_f64())).collect::<BTreeMap<_,_>>()})).collect();
                    Ok(serde_json::json!({"at":coordinates,"status":"available","support_status":point.support_status().as_str(),"outcomes":query.outcomes.iter().map(|v|self.names[v.as_usize()].as_str()).collect::<Vec<_>>(),"atoms":distribution.atoms.iter().map(|r|r.iter().map(Value::as_f64).collect::<Vec<_>>()).collect::<Vec<_>>(),"probabilities":distribution.probabilities.as_ref(),"means":means,"uncertainty":uncertainty,"factor_support":support}))
                }
            }
        }).collect::<PyResult<Vec<_>>>()?;
        Ok(serde_json::json!({"execution_id":result.identity(),"points":points,"interval_scope":"pointwise","simultaneous_bands":false}).to_string())
    }
    /// Native four-slot reasoning: the executed grid's, or the prepared stage's
    /// pre-execution inspection.
    fn reasoning(&self) -> antecedent::contract::ReasoningView {
        self.last.as_ref().map_or_else(|| self.inner.inspect(), TransportGridResult::reasoning)
    }
}
#[pymethods]
impl PreparedTransportGridStage {
    fn freeze(&self) -> Self {
        self.clone()
    }
    #[pyo3(signature=(seed=None))]
    fn fork(&self, seed: Option<u64>) -> PyResult<Self> {
        let mut branch = self.clone();
        let ctx = self.ctx(None);
        branch.inner = GridPreparation::Deferred(
            match &self.inner {
                GridPreparation::Deferred(value) => {
                    value.with_seed(seed.unwrap_or(self.seed), &ctx)
                }
                GridPreparation::Ready(value) => {
                    value.defer_execution(seed.unwrap_or(self.seed), &ctx)
                }
            }
            .map_err(error)?,
        );
        branch.seed = seed.unwrap_or(self.seed);
        branch.last = None;
        Ok(branch)
    }
    #[pyo3(signature=(cancel=None))]
    fn estimate(
        &mut self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let inner = self.inner.clone();
        let ctx = self.ctx(cancel);
        let result = crate::detach_catch(py, move || {
            inner.materialize(&ctx)?.estimate(&ctx).map_err(error)
        })?
        .with_variable_names(&self.names)
        .map_err(error)?;
        let payload = self.payload(&result)?;
        self.last = Some(result);
        Ok(payload)
    }
    #[pyo3(signature=(data,cancel=None))]
    fn bind_snapshot(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Self> {
        let input = self.data(data)?;
        let inner = self.inner.clone();
        let ctx = self.ctx(cancel);
        let inner = crate::detach_catch(py, move || {
            match inner {
                GridPreparation::Deferred(value) => value.bind_snapshot(input, &ctx),
                GridPreparation::Ready(value) => value.deferred_snapshot(input, &ctx),
            }
            .map(GridPreparation::Deferred)
            .map_err(error)
        })?;
        Ok(Self { inner, last: None, ..self.clone() })
    }
    #[pyo3(signature=(at,cancel=None))]
    fn rebind(
        &self,
        py: Python<'_>,
        at: Vec<BTreeMap<String, f64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Self> {
        let at = at
            .into_iter()
            .map(|point| {
                point
                    .into_iter()
                    .map(|(name, value)| Ok((resolve(&self.names, &name)?, Value::f64(value))))
                    .collect::<PyResult<Vec<_>>>()
                    .map(Assignment::from_pairs)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let inner = self.inner.clone();
        let ctx = self.ctx(cancel);
        let inner = crate::detach_catch(py, move || match inner {
            GridPreparation::Deferred(value) => {
                value.rebind(at, &ctx).map(GridPreparation::Deferred).map_err(error)
            }
            GridPreparation::Ready(value) => {
                value.rebind_assignments(at, &ctx).map(GridPreparation::Ready).map_err(error)
            }
        })?;
        Ok(Self { inner, last: None, ..self.clone() })
    }
    fn last_result(&self) -> PyResult<String> {
        self.payload(self.last.as_ref().ok_or_else(|| error("transport.no_execution_claim"))?)
    }
    fn export(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyBytes>> {
        let bytes = self
            .last
            .as_ref()
            .ok_or_else(|| error("transport.no_execution_claim"))?
            .export_named(&self.names)
            .map_err(error)?;
        let mut framed = GRID_PREFIX.to_vec();
        framed.extend(antecedent::io::to_cbor(&(self.names.clone(), bytes)).map_err(error)?);
        let container =
            crate::transport_common::export_framed(GRID_PREFIX, &serde_json::Value::Null, &framed)?;
        Ok(pyo3::types::PyBytes::new(py, &container).unbind())
    }
    fn contrast(&self, left: usize, right: usize, outcome: &str) -> PyResult<String> {
        let grid = self.last.as_ref().ok_or_else(|| error("transport.no_execution_claim"))?;
        let contrast = grid.contrast(left, right, resolve(&self.names, outcome)?).map_err(error)?;
        Ok(serde_json::json!({"estimate":contrast.estimate,"interval":contrast.interval,"coverage_target":contrast.coverage_target,"replicates_ok":contrast.replicates_ok,"replicates_failed":contrast.replicates_failed,"reason":contrast.reason,"parent_grid":grid.identity(),"left":left,"right":right,"interval_scope":"pointwise","calibration_status":"not_bound_to_this_execution"}).to_string())
    }
    fn scalar_projection(&self, point: usize, outcome: &str) -> PyResult<String> {
        let result = self.last.as_ref().ok_or_else(|| error("transport.no_execution_claim"))?;
        let (value, receipt) =
            result.scalar_projection(point, resolve(&self.names, outcome)?).map_err(error)?;
        Ok(serde_json::json!({"value":value,"parent_grid":receipt.input.to_hex(),"equivalent_claim":false,"rule":receipt.rule.as_ref(),"omitted":receipt.omitted.iter().map(AsRef::as_ref).collect::<Vec<_>>(),"unavailable_operations":receipt.unavailable_operations.iter().map(AsRef::as_ref).collect::<Vec<_>>()}).to_string())
    }
    fn inspection_json(&self) -> PyResult<String> {
        let query = self.inner.query();
        let proof = query.functional.derivation();
        let points = match self.last.as_ref() {
            Some(result) => Some(
                serde_json::from_str::<serde_json::Value>(&self.payload(result)?)
                    .map_err(|cause| crate::serialization_err(cause.to_string()))?,
            ),
            None => None,
        };
        let arena = query.functional.arena();
        let factors = arena.distribution_leaves(query.functional.root()).into_iter().map(|id| {
            let antecedent::estimate::ExprNode::Distribution { variables, conditioned_on, intervention, population, regime, .. } = arena.node(id) else {
                return Err(error("transport factor is not a distribution"));
            };
            Ok(serde_json::json!({"expression": id.raw(), "population": arena.population(*population), "regime": regime.map(antecedent::schema::RegimeId::raw), "variables": arena.var_set(*variables).iter().map(|v|self.names[v.as_usize()].as_str()).collect::<Vec<_>>(), "conditioned_on": arena.var_set(*conditioned_on).iter().map(|v|self.names[v.as_usize()].as_str()).collect::<Vec<_>>(), "interventions": arena.intervention_assignments(*intervention).iter().map(|a|self.names[a.variable.as_usize()].as_str()).collect::<Vec<_>>()}))
        }).collect::<PyResult<Vec<_>>>()?;
        let reasoning = self.reasoning();
        let identification_status =
            reasoning.identification.as_ref().map_or("unavailable", |slot| slot.status.as_str());
        let uncertainty_available = reasoning.uncertainty.is_available();
        Ok(serde_json::json!({
            "identification":{"available":reasoning.identification.is_available(),"summary":identification_status,"payload":{"formula":query.functional.arena().pretty(query.functional.root()).replace(":=NaN", ""),"theorem_scope":proof.evidence_setting(),"sources":proof.sources(),"rules":proof.rules(),"required_factors":factors,"required_bindings":query.functional.arena().leaf_bindings(query.functional.root()).iter().map(|b|serde_json::json!({"population":b.population.as_ref(),"regime":b.regime.map(antecedent::schema::RegimeId::raw)})).collect::<Vec<_>>()}},
            "support":{"available":reasoning.support.is_available(),"summary":"grid_local_support","payload":{"points":points,"population_positivity":"assumed_not_empirically_proven","slot":crate::transport_common::support_slot_json(&reasoning.support)}},
            "uncertainty":{"available":uncertainty_available,"summary":if uncertainty_available{"pointwise_bootstrap"}else{"unavailable"},"payload":{"calibration_status":"not_bound_to_this_execution","simultaneous_bands":false}},
            "assumptions":{"available":reasoning.assumptions.is_available(),"summary":"declared_population_selections_and_provider_contract","payload":{"empirically_verified":false,"target":proof.query().target.as_ref(),"sources":proof.sources(),"obligations":crate::transport_common::obligation_ids(&reasoning.assumptions)}},
            "execution_id":self.last.as_ref().map(TransportGridResult::identity),"capabilities":{"storage":true,"proof_verification":true,"numerical_verification":true,"estimator_replay":self.inner.can_reestimate()},"evidence_contract":antecedent::io::transport_catalog_wire::EvidenceCatalogWire::from_catalog(query.functional.catalog()),"supported_operations":["estimate","bind_snapshot","rebind","export","mean","contrast","scalar_projection"],"formula":query.functional.arena().pretty(query.functional.root()).replace(":=NaN", "")
        }).to_string())
    }
    fn plan_summary(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("kernels".into(), format!("finite_transport_grid:{}", self.inner.query().at.len())),
            ("deterministic_reductions".into(), "true".into()),
        ])
    }
    fn preview_transform(&self, intent: &str) -> PyResult<BTreeMap<String, String>> {
        let intent = crate::prepared_api::parse_transform_intent(intent)?;
        // A deferred grid previews through its retained provider, shared with later estimates.
        let value = self.inner.materialize(&self.ctx(None))?;
        Ok(crate::prepared_api::transform_report_map(
            &value.preview_transform(intent).map_err(error)?,
        )
        .into_iter()
        .collect())
    }
}
#[pyfunction]
#[pyo3(signature=(stage,catalog,data,at,*,statistical=false,estimator=None,bootstrap=crate::transport_defaults::BOOTSTRAP,coverage_level=crate::transport_defaults::COVERAGE_LEVEL,seed=1,max_operations=None,max_depth=None,max_support_rows=None,max_steps=None,posterior_draws=199,memory_bytes=None,cancel=None))]
#[allow(clippy::too_many_arguments)]
fn prepare_transport_grid(
    py: Python<'_>,
    stage: PyRef<'_, ClassicalTransportStage>,
    catalog: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    at: Vec<BTreeMap<String, f64>>,
    statistical: bool,
    estimator: Option<&Bound<'_, PyAny>>,
    bootstrap: u32,
    coverage_level: f64,
    seed: u64,
    max_operations: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    max_support_rows: Option<crate::bridge::Limit<usize>>,
    max_steps: Option<crate::bridge::Limit<usize>>,
    posterior_draws: u32,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PreparedTransportGridStage> {
    let max_operations = crate::bridge::default_operations(max_operations);
    let max_depth = crate::bridge::default_depth(max_depth);
    let max_steps = crate::bridge::default_steps(max_steps);
    let max_support_rows = crate::bridge::default_support_rows(max_support_rows);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let proof = stage.identified()?;
    let catalog = parse_catalog(catalog, stage.graph())?;
    if !statistical {
        // Bootstrap, coverage and posterior draws arrive at their defaults from every caller,
        // so only a named estimator can be told apart from an unused control.
        let named_estimator = match estimator {
            None => false,
            Some(value) => value.extract::<String>().map_or(true, |name| name != "plugin"),
        };
        if named_estimator {
            return Err(error(
                "an estimator configures a statistical grid; exact laws have no sampling \
                 uncertainty to estimate",
            ));
        }
    }
    let options = statistical.then_some(EmpiricalTableOptions {
        estimator: crate::transport_statistical_api::parse_provider(estimator)?,
        bootstrap_replicates: bootstrap,
        posterior_draws,
        coverage_level,
        max_joint_cells: max_support_rows,
    });
    let input = if let Some(options) = options {
        TransportGridData::Statistical(
            crate::transport_statistical_api::parse_statistical_input(
                data,
                &catalog,
                stage.graph(),
                max_support_rows,
            )?,
            options,
        )
    } else {
        TransportGridData::Exact(crate::transport_exact_api::parse_exact_data(
            &data.getattr("laws")?,
            &catalog,
            stage.graph(),
            max_support_rows,
        )?)
    };
    let requests = at
        .into_iter()
        .map(|at| {
            at.into_iter()
                .map(|(name, value)| Ok((resolve(&stage.graph().names, &name)?, Value::f64(value))))
                .collect::<PyResult<Vec<_>>>()
                .map(Assignment::from_pairs)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let diagram = stage.diagram();
    let names = stage.graph().names.clone();
    crate::detach_catch(py, move || {
        let ctx = crate::transport_common::execution_context(seed, memory_bytes, cancel);
        let functional = crate::transport_exact_api::bind_catalog_compiled(
            &proof,
            &diagram,
            &catalog,
            antecedent::identify::SidLimits { steps: max_steps, depth: max_depth },
            &names,
            &ctx,
        )?;
        let inner = antecedent::analysis::DeferredTransportGrid::compile(
            TransportGridQuery {
                diagram,
                functional,
                at: requests,
                limits: ExactEvaluationLimits { operations: max_operations, depth: max_depth },
            },
            input,
            &ctx,
        )
        .map_err(error)?;
        Ok(PreparedTransportGridStage {
            inner: GridPreparation::Deferred(inner),
            names,
            last: None,
            options,
            memory: memory_bytes,
            max_support_rows,
            seed,
        })
    })
}
#[pyfunction]
#[pyo3(signature=(artifact,*,max_operations=None,max_depth=None,max_support_rows=None,memory_bytes=None,cancel=None))]
fn consume_transport_grid(
    py: Python<'_>,
    artifact: &[u8],
    max_operations: Option<crate::bridge::Limit<usize>>,
    max_depth: Option<crate::bridge::Limit<usize>>,
    max_support_rows: Option<crate::bridge::Limit<usize>>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PreparedTransportGridStage> {
    let max_operations = crate::bridge::default_operations(max_operations);
    let max_depth = crate::bridge::default_depth(max_depth);
    let max_support_rows = crate::bridge::default_support_rows(max_support_rows);
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let bytes =
        crate::transport_common::frame_payload(GRID_PREFIX, artifact, memory_bytes, || {
            error("invalid grid framing")
        })?;
    if bytes.len() > crate::transport_common::active_artifact_ceiling(memory_bytes) {
        return Err(error("grid artifact memory budget"));
    }
    let (names, bytes): (Vec<String>, Vec<u8>) =
        antecedent::io::from_cbor(&bytes).map_err(error)?;
    crate::detach_catch(py, move || {
        let ctx = crate::transport_common::execution_context(0, memory_bytes, cancel);
        let (inner, result) = antecedent::PreparedStudy::<TransportGridState>::consume(
            &bytes,
            ExactEvaluationLimits { operations: max_operations, depth: max_depth },
            &ctx,
        )
        .map_err(error)?;
        if result.variable_names() != names {
            return Err(error("variable names do not match the artifact's name mapping"));
        }
        if names.len() != inner.query().diagram.causal_graph().node_count()
            || names.iter().collect::<std::collections::BTreeSet<_>>().len() != names.len()
        {
            return Err(error("invalid grid coordinate names"));
        }
        crate::transport_exact_api::validate_artifact_names(
            &names,
            inner.query().diagram.causal_graph(),
        )?;
        let options = inner.statistical_options();
        Ok(PreparedTransportGridStage {
            inner: GridPreparation::Ready(inner),
            names,
            last: Some(result),
            options,
            memory: memory_bytes,
            max_support_rows,
            seed: 0,
        })
    })
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedTransportGridStage>()?;
    m.add_function(wrap_pyfunction!(prepare_transport_grid, m)?)?;
    m.add_function(wrap_pyfunction!(consume_transport_grid, m)?)?;
    Ok(())
}
