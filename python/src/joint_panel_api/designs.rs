//! Python access to actual design-native joint identification and posterior laws.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{context, panel_error};
use antecedent::analysis::joint_panel::designs::{
    JointDesignProof, JointDesignResult, NativeJointIdentification, PreparedJointDesign,
    replay_joint_design_artifact,
};
use antecedent::estimate::joint_design::compiled::JointDesignInference;
use pyo3::{prelude::*, types::PyBytes};

/// The `kind` of every Python `ExportedArtifact` the design exports create (a design execution, a
/// native design, a reference decomposition, a population reference): the encodings are version-only
/// CBOR with no format name, which the container reader inspects as `unregistered_cbor`.
const FAMILY_KIND: &str = "unregistered_cbor";

/// An exported design encoding as the study container holding it. The encodings state no identity
/// of their own for the container to carry.
fn sealed<'py>(py: Python<'py>, bytes: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let container = crate::bridge::family_output(FAMILY_KIND, &serde_json::Value::Null, bytes)?;
    Ok(PyBytes::new(py, &container))
}

fn bounded_json(text: &str, description: &str) -> PyResult<()> {
    crate::bridge::check_declared_size(text, description)
}
/// Native prepared design retains exact original data and complete program definitions.
#[pyclass(name = "_PreparedJointDesign", frozen)]
pub(super) struct PyPreparedJointDesign {
    pub(super) inner: PreparedJointDesign,
}
#[pymethods]
impl PyPreparedJointDesign {
    /// The compiled program's layers as JSON, read without fitting or simulating.
    fn plan_view(&self) -> String {
        self.inner.plan_view().to_json().to_string()
    }
    /// The support decision of the unit the compiled program runs under, as JSON; `None` while
    /// no unit is bound to its route.
    fn unit_support(&self) -> Option<String> {
        crate::errors::unit_support_json(&self.inner.plan_view())
    }
    /// The lowered program's identity as 64 hex characters.
    fn program_identity(&self) -> String {
        self.inner.program_identity().to_hex()
    }
    #[pyo3(signature=(inference_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn execute(
        &self,
        py: Python<'_>,
        inference_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PyJointDesignResult> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        bounded_json(inference_json, "joint-design statistical procedure")?;
        let inference: JointDesignInference =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(inference_json)?)
                .map_err(|e| crate::value_err(e.to_string()))?;
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let inner =
            crate::detach_catch(py, || self.inner.execute(inference, &ctx).map_err(panel_error))?;
        Ok(PyJointDesignResult { inner })
    }
    fn proof(&self) -> PyResult<String> {
        serde_json::to_string(&serde_json::json!({"version":self.inner.proof().version,"recipe":self.inner.proof().recipe,"worlds":self.inner.proof().worlds,"functional":self.inner.proof().recipe.functional(),"dependency":self.inner.dependency().to_hex(),"identified":self.inner.identification().is_identified_claim()})).map_err(|e|crate::value_err(e.to_string()))
    }
    #[pyo3(signature=(artifact,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn consume_current(
        &self,
        py: Python<'_>,
        artifact: &[u8],
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PyJointDesignResult> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
        let inner = crate::detach_catch(py, || {
            self.inner.consume_current(&artifact, &ctx).map_err(panel_error)
        })?;
        Ok(PyJointDesignResult { inner })
    }
}
/// Native inference result retains the same scientific proof across statistical modes.
#[pyclass(name = "_JointDesignResult", frozen)]
pub(super) struct PyJointDesignResult {
    pub(super) inner: JointDesignResult,
}
#[pymethods]
impl PyJointDesignResult {
    /// The lowered program's identity as 64 hex characters.
    fn program_identity(&self) -> String {
        self.inner.program_identity().to_hex()
    }
    #[pyo3(signature=(declaration_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn export_reference_decomposition<'py>(
        &self,
        py: Python<'py>,
        declaration_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let bytes = crate::detach_catch(py, || {
            population::export_components(&self.inner, declaration_json, &ctx)
        })?;
        sealed(py, &bytes)
    }
    #[pyo3(signature=(artifact,declaration_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn consume_reference_decomposition_current(
        &self,
        py: Python<'_>,
        artifact: &[u8],
        declaration_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
        crate::detach_catch(py, || {
            population::consume_components(&self.inner, &artifact, declaration_json, &ctx)
        })
    }
    #[pyo3(signature=(declaration_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn decompose_population_reference(
        &self,
        py: Python<'_>,
        declaration_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        let ctx = context(seed, threads, max_bytes, cancel)?;
        crate::detach_catch(py, || population::execute(&self.inner, declaration_json, &ctx))
    }
    #[pyo3(signature=(declaration_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn export_population_reference<'py>(
        &self,
        py: Python<'py>,
        declaration_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let bytes =
            crate::detach_catch(py, || population::export(&self.inner, declaration_json, &ctx))?;
        sealed(py, &bytes)
    }
    #[pyo3(signature=(artifact,declaration_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn consume_population_reference_current(
        &self,
        py: Python<'_>,
        artifact: &[u8],
        declaration_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
        crate::detach_catch(py, || {
            population::consume(&self.inner, &artifact, declaration_json, &ctx)
        })
    }
    #[pyo3(signature=(declaration_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn decompose_reference_components(
        &self,
        py: Python<'_>,
        declaration_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Bindings {
            exposure: Vec<u32>,
            saturation: Vec<u32>,
            mechanism: Vec<u32>,
            hybrids: [u32; 16],
            order: [antecedent::analysis::joint_panel::ChangeComponent; 4],
            #[serde(default = "identified_default")]
            require_identified: bool,
        }
        fn identified_default() -> bool {
            true
        }
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        bounded_json(declaration_json, "joint-design component decomposition")?;
        let declaration: Bindings =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(declaration_json)?)
                .map_err(|e| crate::value_err(e.to_string()))?;
        let bindings = antecedent::analysis::joint_panel::ReferenceComponentBindings {
            exposure: declaration
                .exposure
                .into_iter()
                .map(antecedent::prelude::VariableId::from_raw)
                .collect(),
            saturation: declaration
                .saturation
                .into_iter()
                .map(antecedent::prelude::VariableId::from_raw)
                .collect(),
            mechanism: declaration
                .mechanism
                .into_iter()
                .map(antecedent::prelude::VariableId::from_raw)
                .collect(),
            hybrids: declaration.hybrids.map(antecedent::scientific::ScientificWorldId::from_raw),
            order: declaration.order,
        };
        let scope = if declaration.require_identified {
            antecedent::design::scientific_source::ScientificConsumptionScope::IdentifiedCausal
        } else {
            antecedent::design::scientific_source::ScientificConsumptionScope::ModelConditional
        };
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let result = crate::detach_catch(py, || {
            self.inner.decompose_reference_components(&bindings, scope, &ctx).map_err(panel_error)
        })?;
        serde_json::to_string(&serde_json::json!({"decomposition":{"point":result.decomposition.point,"draws":result.decomposition.draws,"weights":result.decomposition.weights},"full_procedure_bootstrap":!result.procedure_failures.is_empty(),"procedure_failures":result.procedure_failures,"covariance":result.covariance,"joint_uncertainty":result.decomposition.joint_uncertainty(),"question_identity":result.question_identity.to_hex(),"scope":if declaration.require_identified{"identified"}else{"model_conditional"},"dependency":result.source.dependency_identity().to_hex(),"identification":result.source.identification().identity().to_hex()})).map_err(|e|crate::value_err(e.to_string()))
    }
    fn report(&self, py: Python<'_>) -> PyResult<String> {
        crate::detach_catch(py, || {
            serde_json::to_string(&serde_json::json!({"law":self.inner.law(),"dependency":self.inner.dependency_identity().to_hex(),"source_dependency":self.inner.prepared().dependency().to_hex(),"identified":self.inner.prepared().identification().is_identified_claim(),"functional":self.inner.prepared().proof().recipe.functional()})).map_err(|e|crate::value_err(e.to_string()))
        })
    }
    fn export<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| self.inner.export_artifact()).map_err(panel_error)?;
        sealed(py, &bytes)
    }
    fn posterior_quantities(&self) -> PyResult<String> {
        let source = self.inner.posterior_source().map_err(panel_error)?;
        let antecedent::design::scientific_source::ScientificSourcePayload::Law(law) =
            source.as_numerical_source()
        else {
            return Err(crate::value_err("joint-design posterior source has no law"));
        };
        serde_json::to_string(law.quantities()).map_err(|e| crate::value_err(e.to_string()))
    }
}
#[pyfunction]
#[pyo3(signature=(target_json,proof_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
fn prepare_joint_design(
    py: Python<'_>,
    target_json: &str,
    proof_json: &str,
    seed: u64,
    threads: u32,
    max_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PyPreparedJointDesign> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    bounded_json(target_json, "joint-design scientific target")?;
    bounded_json(proof_json, "joint-design proof")?;
    let target: antecedent::io::scientific_target_wire::ScientificTargetWire =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(target_json)?)
            .map_err(|e| crate::value_err(e.to_string()))?;
    let target = target.to_domain().map_err(|e| crate::value_err(e.to_string()))?;
    let proof: JointDesignProof =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(proof_json)?)
            .map_err(|e| crate::value_err(e.to_string()))?;
    let ctx = context(seed, threads, max_bytes, cancel)?;
    let inner = crate::detach_catch(py, || {
        PreparedJointDesign::compile(target, proof, &ctx).map_err(panel_error)
    })?;
    Ok(PyPreparedJointDesign { inner })
}
#[pyfunction]
#[pyo3(signature=(panel_result,proof_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
fn prepare_joint_design_for_panel(
    py: Python<'_>,
    panel_result: &super::PyJointPanelResult,
    proof_json: &str,
    seed: u64,
    threads: u32,
    max_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PyPreparedJointDesign> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    bounded_json(proof_json, "joint-design proof")?;
    let proof: JointDesignProof =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(proof_json)?)
            .map_err(|e| crate::value_err(e.to_string()))?;
    let target = panel_result.inner.request().target.clone();
    let ctx = context(seed, threads, max_bytes, cancel)?;
    let inner = crate::detach_catch(py, || {
        PreparedJointDesign::compile(target, proof, &ctx).map_err(panel_error)
    })?;
    Ok(PyPreparedJointDesign { inner })
}
#[pyfunction]
#[pyo3(signature=(artifact,*,seed=0,threads=1,max_bytes=None,cancel=None))]
fn replay_joint_design(
    py: Python<'_>,
    artifact: &[u8],
    seed: u64,
    threads: u32,
    max_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    let ctx = context(seed, threads, max_bytes, cancel)?;
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    let law = crate::detach_catch(py, || {
        replay_joint_design_artifact(&artifact, &ctx).map_err(panel_error)
    })?;
    serde_json::to_string(&law).map_err(|e| crate::value_err(e.to_string()))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    population::register(m)?;
    m.add_class::<PyPreparedNativeJointDesign>()?;
    m.add_class::<PyNativeJointDesignResult>()?;
    m.add_function(wrap_pyfunction!(prepare_native_joint_design, m)?)?;
    m.add_function(wrap_pyfunction!(replay_native_joint_design, m)?)?;
    m.add_class::<PyPreparedJointDesign>()?;
    m.add_class::<PyJointDesignResult>()?;
    m.add_function(wrap_pyfunction!(prepare_joint_design, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_joint_design_for_panel, m)?)?;
    m.add_function(wrap_pyfunction!(replay_joint_design, m)?)?;
    Ok(())
}

#[pyclass(name = "_PreparedNativeJointDesign", frozen)]
struct PyPreparedNativeJointDesign {
    inner: antecedent::analysis::joint_panel::designs::PreparedNativeJointDesign,
}
#[pymethods]
impl PyPreparedNativeJointDesign {
    /// The compiled program's layers as JSON, read without fitting or simulating.
    fn plan_view(&self) -> String {
        self.inner.plan_view().to_json().to_string()
    }
    /// The support decision of the unit the compiled program runs under, as JSON; `None` while
    /// no unit is bound to its route.
    fn unit_support(&self) -> Option<String> {
        crate::errors::unit_support_json(&self.inner.plan_view())
    }
    /// The lowered program's identity as 64 hex characters.
    fn program_identity(&self) -> String {
        self.inner.program_identity().to_hex()
    }
    fn identification(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.identification())
            .map_err(|e| crate::value_err(e.to_string()))
    }
    #[pyo3(signature=(inference_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn execute(
        &self,
        py: Python<'_>,
        inference_json: &str,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PyNativeJointDesignResult> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        bounded_json(inference_json, "native joint-design inference")?;
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let _input =
            antecedent::execution::retain(&ctx, (inference_json.len() as u64).saturating_mul(128))
                .map_err(|e| crate::CausalResourceError::new_err(e.to_string()))?;
        let inference: JointDesignInference =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(inference_json)?)
                .map_err(|e| crate::value_err(e.to_string()))?;
        let inner =
            crate::detach_catch(py, || self.inner.execute(inference, &ctx).map_err(panel_error))?;
        Ok(PyNativeJointDesignResult { inner })
    }
    /// Compile a decision across preferences (or an ordinary decision contract sent as
    /// `{"ordinary": ...}`) whose quantities are this design's arm means,
    /// with the decision attached to layer four of the design's program. `bootstrap_json`
    /// (`{replicates, seed, sampling}`) declares the refits a design draws when the decision
    /// needs a joint law: a static-regime design's whole-subject refits, or, with `sampling`
    /// naming the premise that the independent units were sampled independently from a
    /// larger population, a randomized design's independent-unit bootstrap. Nothing is
    /// executed.
    #[pyo3(signature=(contract_json,bootstrap_json=None,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments, reason = "the declaration and the execution controls")]
    fn compile_for_preference_decision(
        &self,
        py: Python<'_>,
        contract_json: &str,
        bootstrap_json: Option<&str>,
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<crate::preferences_api::CompiledReply> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        bounded_json(contract_json, "preference contract")?;
        let contract = match crate::preferences_api::compile_contract_from(contract_json)? {
            Ok(contract) => contract,
            Err(refused) => return Ok((None, Some(refused))),
        };
        let bootstrap = match bootstrap_json {
            Some(json) => {
                bounded_json(json, "design bootstrap")?;
                let wire: BootstrapWire =
                    crate::bridge::from_str_bounded(crate::bridge::admit_text(json)?)
                        .map_err(|e| crate::value_err(e.to_string()))?;
                Some(antecedent::analysis::preference_decision::DesignBootstrap {
                    replicates: wire.replicates,
                    seed: wire.seed,
                    sampling: wire.sampling,
                })
            }
            None => None,
        };
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let outcome = crate::detach_catch(py, || {
            use crate::preferences_api::CompileContract;
            Ok(match &contract {
                CompileContract::Tradeoff(contract) => {
                    self.inner.compile_for_preference_decision(contract, bootstrap, &ctx)
                }
                CompileContract::Ordinary(contract) => {
                    self.inner.compile_for_contract_decision(contract, bootstrap, &ctx)
                }
            })
        })?;
        crate::preferences_api::compiled_reply(outcome)
    }
    #[pyo3(signature=(artifact,*,seed=0,threads=1,max_bytes=None,cancel=None))]
    fn consume_current(
        &self,
        py: Python<'_>,
        artifact: &[u8],
        seed: u64,
        threads: u32,
        max_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<PyNativeJointDesignResult> {
        let max_bytes = max_bytes.map(crate::bridge::Limit::get);
        let ctx = context(seed, threads, max_bytes, cancel)?;
        let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
        let inner = crate::detach_catch(py, || {
            self.inner.consume_current(&artifact, &ctx).map_err(panel_error)
        })?;
        Ok(PyNativeJointDesignResult { inner })
    }
}
#[pyclass(name = "_NativeJointDesignResult", frozen)]
pub(super) struct PyNativeJointDesignResult {
    pub(super) inner: antecedent::analysis::joint_panel::designs::NativeJointDesignResult,
}
#[pymethods]
impl PyNativeJointDesignResult {
    /// The lowered program's identity as 64 hex characters.
    fn program_identity(&self) -> String {
        self.inner.program_identity().to_hex()
    }
    fn report(&self, py: Python<'_>) -> PyResult<String> {
        #[derive(serde::Serialize)]
        struct Report<'a, Law> {
            calibration: &'static str,
            dependency: String,
            identification: &'a NativeJointIdentification,
            law: &'a Law,
            measurement: serde_json::Value,
            source_dependency: String,
            support: &'static str,
        }

        crate::detach_catch(py, || {
            // The deprecated `support` and `calibration` keys stay until 4.0. Support is the
            // prepared design's (`unit_support` on its plan view); `measurement` replaces
            // `calibration`.
            #[allow(deprecated)]
            let (support, calibration) = (self.inner.support(), self.inner.calibration());
            serde_json::to_string(&Report {
                calibration,
                dependency: self.inner.dependency_identity().to_hex(),
                identification: self.inner.prepared().identification(),
                law: self.inner.law(),
                measurement: crate::measurement_api::measurement_value(&self.inner.measurement()),
                source_dependency: self.inner.prepared().dependency().to_hex(),
                support,
            })
            .map_err(|e| crate::value_err(e.to_string()))
        })
    }
    fn export<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| self.inner.export_artifact()).map_err(panel_error)?;
        sealed(py, &bytes)
    }
}
#[pyfunction]
#[pyo3(signature=(recipe_json,*,seed=0,threads=1,max_bytes=None,cancel=None))]
fn prepare_native_joint_design(
    py: Python<'_>,
    recipe_json: &str,
    seed: u64,
    threads: u32,
    max_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PyPreparedNativeJointDesign> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    bounded_json(recipe_json, "native joint-design source recipe")?;
    let ctx = context(seed, threads, max_bytes, cancel)?;
    let _input =
        antecedent::execution::retain(&ctx, (recipe_json.len() as u64).saturating_mul(128))
            .map_err(|e| crate::CausalResourceError::new_err(e.to_string()))?;
    let recipe: antecedent::estimate::joint_design::compiled::JointDesignRecipe =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(recipe_json)?)
            .map_err(|e| crate::value_err(e.to_string()))?;
    let inner = crate::detach_catch(py, || {
        antecedent::analysis::joint_panel::designs::PreparedNativeJointDesign::compile(recipe, &ctx)
            .map_err(panel_error)
    })?;
    Ok(PyPreparedNativeJointDesign { inner })
}
#[pyfunction]
#[pyo3(signature=(artifact,*,seed=0,threads=1,max_bytes=None,cancel=None))]
fn replay_native_joint_design(
    py: Python<'_>,
    artifact: &[u8],
    seed: u64,
    threads: u32,
    max_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    let ctx = context(seed, threads, max_bytes, cancel)?;
    let artifact = crate::bridge::family_input(artifact, FAMILY_KIND)?;
    let law = crate::detach_catch(py, || {
        antecedent::analysis::joint_panel::designs::replay_native_joint_design(&artifact, &ctx)
            .map_err(panel_error)
    })?;
    serde_json::to_string(&law).map_err(|e| crate::value_err(e.to_string()))
}

mod population;

/// The refits a design draws for a decision's joint law: a static-regime design's
/// whole-subject refits, or a randomized design's independent-unit bootstrap under the
/// declared premise that its units were sampled independently from a larger population.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BootstrapWire {
    replicates: usize,
    seed: u64,
    #[serde(default)]
    sampling: Option<String>,
}
