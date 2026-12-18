//! Measured Gaussian/learned transport lifecycle and unchanged feature-only candidates.
mod enabled {
    use crate::transport_interference_api::TransportIdentificationResult;
    use antecedent::estimate::joint_bayesian_transport::{
        DataIdentity, GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions,
        PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData,
        TransportGraphClass, VaryingBlock,
    };
    use antecedent::estimate::learned_joint_transport::LearnedJointModel;
    use antecedent::identify::{TransportFormula, TransportIdentification};
    use antecedent::io::joint_bayesian_transport_artifact::JointBayesianExpectation;
    use antecedent::io::joint_bayesian_transport_artifact::{
        DataIdentityWire, GaussianPriorWire, JointBayesianArtifactWire, JointBayesianConsumeLimits,
        PriorProvenanceWire,
    };
    use antecedent::io::learned_joint_transport_artifact::LearnedJointArtifactWire;
    use antecedent::io::learned_joint_transport_artifact::LearnedJointExpectation;
    use antecedent::reason::reason_code;
    use pyo3::prelude::*;
    use serde::Deserialize;

    use crate::bridge::check_declared_len;
    use crate::bridge::check_declared_size;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SourceWire {
        id: String,
        population: String,
        identity: DataIdentityWire,
        treatment: Vec<bool>,
        outcome: Vec<f64>,
        covariates: Vec<Vec<f64>>,
        noise_variance: f64,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct TargetWire {
        population: String,
        identity: DataIdentityWire,
        rows: usize,
        covariates: Vec<Vec<f64>>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        features: Vec<String>,
        treatment: String,
        outcome: String,
        varying: String,
        sharing: String,
        dependence: String,
        invariant: GaussianPriorWire,
        varying_prior: GaussianPriorWire,
        sources: Vec<SourceWire>,
        target: TargetWire,
        draws: usize,
        seed: u64,
        basis_degree: usize,
        max_unsupported_mass: f64,
        conflict_z_threshold: f64,
    }
    #[derive(Default, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Expectation {
        premises_digest: Option<String>,
        data_digest: Option<String>,
    }
    fn identity(wire: DataIdentityWire) -> DataIdentity {
        DataIdentity { snapshot_digest: wire.snapshot_digest, datum_ids: wire.datum_ids }
    }
    fn prior(wire: GaussianPriorWire) -> GaussianPrior {
        GaussianPrior {
            mean: wire.mean,
            covariance: wire.covariance,
            provenance: match wire.provenance {
                PriorProvenanceWire::Declared => PriorProvenance::Declared,
                PriorProvenanceWire::Bank { bank_id, consumed } => PriorProvenance::Bank {
                    bank_id,
                    consumed: consumed.into_iter().map(identity).collect(),
                },
            },
        }
    }
    fn invalid(detail: &str) -> PyErr {
        crate::value_err_code(reason_code!("invalid_argument"), detail)
    }
    fn io(error: antecedent::io::IoError) -> PyErr {
        crate::transport_common::error(error)
    }

    fn check_identity(identity: &DataIdentityWire, rows: usize) -> PyResult<()> {
        if crate::bridge::invalid_joint_data_identity(identity, rows) {
            return Err(invalid("joint_transport.observation_identity_mismatch"));
        }
        Ok(())
    }
    fn check_bank(prior: &GaussianPriorWire) -> PyResult<()> {
        if let PriorProvenanceWire::Bank { bank_id, consumed } = &prior.provenance {
            if bank_id.trim().is_empty() || consumed.is_empty() {
                return Err(invalid("joint_transport.prior_bank_lineage_missing"));
            }
            for identity in consumed {
                check_identity(identity, identity.datum_ids.len())?;
            }
        }
        Ok(())
    }
    struct Prepared {
        id: TransportIdentification,
        model: JointTransportModel,
        sources: Vec<SourceData>,
        target: TargetData,
        options: JointTransportOptions,
        basis_degree: usize,
        draw_cells: usize,
    }
    fn prepare(
        proof: &TransportIdentificationResult,
        request_json: &str,
        learned: bool,
    ) -> PyResult<Prepared> {
        check_declared_size(request_json, "joint transport request")?;
        let request: Request =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
                .map_err(|e| invalid(&format!("joint_transport.invalid_request: {e}")))?;
        for source in &request.sources {
            check_identity(&source.identity, source.outcome.len())?;
        }
        check_identity(&request.target.identity, request.target.rows)?;
        check_bank(&request.invariant)?;
        check_bank(&request.varying_prior)?;
        let (id, graph, populations) = proof.original_joint_inputs();
        // A display-level graph_class cannot relabel the original certified graph.
        if (0..graph.admg.node_count()).any(|i| {
            antecedent::graph::DenseNodeId::try_from_usize(i)
                .is_ok_and(|node| !graph.admg.bidirected_neighbors(node).is_empty())
        }) {
            return Err(crate::refusal(
                reason_code!("route_not_supported"),
                "joint_transport.unsupported_graph",
            ));
        }
        let (response, target_factor) = match id {
            TransportIdentification::Transportable {
                formula: TransportFormula::Direct(response),
                ..
            } => (response, None),
            TransportIdentification::Transportable {
                formula: TransportFormula::Standardize { source_response, target_law, .. },
                ..
            } => (source_response, Some(target_law)),
            _ => {
                return Err(crate::refusal(
                    reason_code!("transport_not_certified"),
                    "joint_transport.identification_required",
                ));
            }
        };
        let resolve = |name: &str| -> PyResult<antecedent::prelude::VariableId> {
            let Some(i) = graph.names.iter().position(|n| n == name) else {
                return Err(invalid("joint_transport.schema_mismatch"));
            };
            Ok(antecedent::prelude::VariableId::from_raw(crate::fit_u32(i)?))
        };
        let treatment = resolve(&request.treatment)?;
        let outcome = resolve(&request.outcome)?;
        if response.variables.as_ref() != [outcome]
            || response.interventions.as_ref() != [treatment]
        {
            return Err(invalid("joint_transport.query_mismatch"));
        }
        if request.sources.iter().any(|s| s.population != response.population.as_ref())
            || target_factor.is_some_and(|f| request.target.population != f.population.as_ref())
        {
            return Err(invalid("joint_transport.population_mismatch"));
        }
        if request.target.population != populations.1
            || request.sources.iter().any(|s| s.population != populations.0)
        {
            return Err(invalid("joint_transport.population_mismatch"));
        }
        let features: Vec<u32> = request
            .features
            .iter()
            .map(|name| resolve(name).map(antecedent::prelude::VariableId::raw))
            .collect::<PyResult<_>>()?;
        let varying = match request.varying.as_str() {
            "intercept" => VaryingBlock::Intercept,
            "intercept_and_covariates" => VaryingBlock::InterceptAndCovariates,
            _ => return Err(invalid("joint_transport.varying_invalid")),
        };
        let sharing = match request.sharing.as_str() {
            "independent_varying_blocks" => SourceSharing::IndependentVaryingBlocks,
            "shared_varying_block" => SourceSharing::SharedVaryingBlock,
            _ => return Err(invalid("joint_transport.sharing_invalid")),
        };
        let dependence = match request.dependence.as_str() {
            "independent_samples" => SourceDependence::IndependentSamples,
            "overlapping_units" => SourceDependence::OverlappingUnits,
            "unknown" => SourceDependence::Unknown,
            _ => return Err(invalid("joint_transport.dependence_invalid")),
        };
        // The draw buffer's cell count, for the memory admission before the work starts.
        let basis = features.len().saturating_mul(if learned { request.basis_degree } else { 1 });
        let varying_dim =
            if varying == VaryingBlock::Intercept { 1 } else { 1usize.saturating_add(basis) };
        let invariant_dim = if varying == VaryingBlock::Intercept {
            1usize.saturating_add(2usize.saturating_mul(basis))
        } else {
            1usize.saturating_add(basis)
        };
        let varying_blocks =
            if sharing == SourceSharing::SharedVaryingBlock { 1 } else { request.sources.len() };
        let dimension = invariant_dim.saturating_add(varying_dim.saturating_mul(varying_blocks));
        let draw_width = dimension.saturating_add(request.sources.len()).saturating_add(1);
        let sources: Vec<_> = request
            .sources
            .into_iter()
            .map(|s| SourceData {
                id: s.id,
                identity: identity(s.identity),
                treatment: s.treatment,
                outcome: s.outcome,
                covariates: s.covariates,
                noise_variance: s.noise_variance,
            })
            .collect();
        let target = TargetData {
            identity: identity(request.target.identity),
            rows: request.target.rows,
            covariates: request.target.covariates,
        };
        let model = JointTransportModel {
            graph: TransportGraphClass::FixedDag,
            features,
            varying,
            sharing,
            dependence,
            priors: JointPriors {
                invariant: prior(request.invariant),
                varying: prior(request.varying_prior),
            },
            max_unsupported_mass: request.max_unsupported_mass,
            conflict_z_threshold: request.conflict_z_threshold,
        };
        let id = id.clone();
        let options = JointTransportOptions { draws: request.draws, seed: request.seed };
        Ok(Prepared {
            id,
            model,
            sources,
            target,
            options,
            basis_degree: request.basis_degree,
            draw_cells: request.draws.saturating_mul(draw_width),
        })
    }

    #[pyfunction]
    fn joint_transport_candidate(
        py: Python<'_>,
        proof: PyRef<'_, TransportIdentificationResult>,
        request_json: &str,
        learned: bool,
    ) -> PyResult<(String, Vec<u8>)> {
        let Prepared { id, model, sources, target, options, basis_degree, .. } =
            prepare(&proof, request_json, learned)?;
        let ctx = crate::execution_api::context(options.seed);
        crate::detach_catch(py, move || {
            if learned {
                let model = LearnedJointModel {
                    graph: model.graph,
                    features: model.features,
                    basis_degree,
                    varying: model.varying,
                    sharing: model.sharing,
                    dependence: model.dependence,
                    priors: model.priors,
                    max_unsupported_mass: model.max_unsupported_mass,
                    conflict_z_threshold: model.conflict_z_threshold,
                };
                let compiled = antecedent::Study::compile_learned_joint_transport(
                    id, model, sources, target, options, &ctx,
                )
                .map_err(crate::py_err)?;
                let (wire, _) = compiled.fit(&ctx).map_err(io)?;
                let data = wire.export().map_err(io)?;
                Ok((serde_json::to_string(&wire).map_err(|e| invalid(&e.to_string()))?, data))
            } else {
                let compiled = antecedent::Study::compile_joint_bayesian_transport(
                    id, model, sources, target, options, &ctx,
                )
                .map_err(crate::py_err)?;
                let (wire, _) = compiled.fit(&ctx).map_err(io)?;
                let data = wire.export().map_err(io)?;
                Ok((serde_json::to_string(&wire).map_err(|e| invalid(&e.to_string()))?, data))
            }
        })
    }
    #[pyfunction]
    #[pyo3(signature=(identification,request_json,learned,*,level=0.95,memory_limit_bytes=None,cancel=None))]
    fn joint_transport_measured(
        py: Python<'_>,
        identification: PyRef<'_, TransportIdentificationResult>,
        request_json: &str,
        learned: bool,
        level: f64,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<crate::measured_inference_api::NativeMeasuredInference> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        check_declared_size(request_json, "joint transport request")?;
        crate::measured_inference_api::before_work(
            request_json.len(),
            0,
            memory_limit_bytes,
            cancel.as_ref(),
        )?;
        let Prepared { id, model, sources, target, options, basis_degree, draw_cells } =
            prepare(&identification, request_json, learned)?;
        crate::measured_inference_api::before_work(
            request_json.len(),
            draw_cells.saturating_mul(8),
            memory_limit_bytes,
            cancel.as_ref(),
        )?;
        let ctx = crate::measured_inference_api::context(options.seed, memory_limit_bytes, cancel);
        crate::detach_catch(py, move || {
            let measured = if learned {
                let model = LearnedJointModel {
                    graph: model.graph,
                    features: model.features,
                    basis_degree,
                    varying: model.varying,
                    sharing: model.sharing,
                    dependence: model.dependence,
                    priors: model.priors,
                    max_unsupported_mass: model.max_unsupported_mass,
                    conflict_z_threshold: model.conflict_z_threshold,
                };
                antecedent::Study::compile_learned_joint_transport(
                    id, model, sources, target, options, &ctx,
                )
                .map_err(crate::py_err)?
                .measure(level, &ctx)
                .map_err(io)?
                .2
            } else {
                antecedent::Study::compile_joint_bayesian_transport(
                    id, model, sources, target, options, &ctx,
                )
                .map_err(crate::py_err)?
                .measure(level, &ctx)
                .map_err(io)?
                .2
            };
            crate::measured_inference_api::check_cancelled(&ctx)?;
            crate::measured_inference_api::NativeMeasuredInference::from_io(measured)
        })
    }
    #[pyfunction]
    #[pyo3(signature=(data,expectation_json,learned,*,max_sources=None,max_source_rows=None,max_target_rows=None,max_features=None,max_draws=None,max_draw_cells=None,max_datum_ids=None))]
    #[allow(clippy::too_many_arguments)]
    fn consume_joint_transport_candidate(
        py: Python<'_>,
        data: &[u8],
        expectation_json: &str,
        learned: bool,
        max_sources: Option<crate::bridge::Limit<usize>>,
        max_source_rows: Option<crate::bridge::Limit<usize>>,
        max_target_rows: Option<crate::bridge::Limit<usize>>,
        max_features: Option<crate::bridge::Limit<usize>>,
        max_draws: Option<crate::bridge::Limit<usize>>,
        max_draw_cells: Option<crate::bridge::Limit<usize>>,
        max_datum_ids: Option<crate::bridge::Limit<usize>>,
    ) -> PyResult<String> {
        let max_sources = max_sources.map(crate::bridge::Limit::get);
        let max_source_rows = max_source_rows.map(crate::bridge::Limit::get);
        let max_target_rows = max_target_rows.map(crate::bridge::Limit::get);
        let max_features = max_features.map(crate::bridge::Limit::get);
        let max_draws = max_draws.map(crate::bridge::Limit::get);
        let max_draw_cells = max_draw_cells.map(crate::bridge::Limit::get);
        let max_datum_ids = max_datum_ids.map(crate::bridge::Limit::get);
        // A limit the caller leaves unset is governed by the execution context.
        let limits = JointBayesianConsumeLimits {
            max_sources,
            max_source_rows,
            max_target_rows,
            max_features,
            max_draws,
            max_draw_cells,
            max_datum_ids,
        };
        check_declared_len(data.len(), "joint transport artifact")?;
        check_declared_size(expectation_json, "joint transport expectation")?;
        let expected: Expectation =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(expectation_json)?)
                .map_err(|e| invalid(&e.to_string()))?;
        let ctx = crate::execution_api::context(0);
        py.detach(|| {
            if learned {
                let (wire, _) = LearnedJointArtifactWire::consume_expecting(
                    data,
                    &LearnedJointExpectation {
                        premises_digest: expected.premises_digest,
                        data_digest: expected.data_digest,
                    },
                    limits,
                    &ctx,
                )
                .map_err(io)?;
                for source in &wire.sources {
                    check_identity(&source.identity, source.outcome.len())?;
                }
                check_identity(&wire.target.identity, wire.target.rows)?;
                check_bank(&wire.model.invariant_prior)?;
                check_bank(&wire.model.varying_prior)?;
                serde_json::to_string(&wire).map_err(|e| invalid(&e.to_string()))
            } else {
                let (wire, _) = JointBayesianArtifactWire::consume_expecting(
                    data,
                    &JointBayesianExpectation {
                        premises_digest: expected.premises_digest,
                        data_digest: expected.data_digest,
                    },
                    limits,
                    &ctx,
                )
                .map_err(io)?;
                for source in &wire.sources {
                    check_identity(&source.identity, source.outcome.len())?;
                }
                check_identity(&wire.target.identity, wire.target.rows)?;
                check_bank(&wire.model.invariant_prior)?;
                check_bank(&wire.model.varying_prior)?;
                serde_json::to_string(&wire).map_err(|e| invalid(&e.to_string()))
            }
        })
    }
    pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(joint_transport_measured, m)?)?;
        {
            m.add_function(wrap_pyfunction!(joint_transport_candidate, m)?)?;
            m.add_function(wrap_pyfunction!(consume_joint_transport_candidate, m)?)?;
        }
        Ok(())
    }
}
pub(crate) fn register(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    enabled::register(m)
}
