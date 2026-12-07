//! Checked incremental update of retained hierarchical normal and reweighted GLM state.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::recalc_api::{RunPayload, bounded_context, invalid, parse_json};
use crate::recalc_family_api::{caps, payload, resume, run_error};
use antecedent::analysis::recalc_bayesian::PosteriorSummarySpec;
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent::analysis::recalc_update::{
    UpdateGlmFamily, UpdateLaw, UpdateModel, UpdateObservations, UpdateRequest, UpdateSession,
    UpdateStep, execute_update_with_receipt,
};
use antecedent::io::recalc_receipt_artifact::{CapabilitiesWire, identities_to_wire};
use pyo3::prelude::*;
use serde::Deserialize;

const MAX_OBSERVATIONS: usize = 1_000_000;
const MAX_WIDTH: usize = 64;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestWire {
    family: String,
    lineage: String,
    step: String,
    ids: Vec<u64>,
    lower_probability: f64,
    upper_probability: f64,
    threshold: f64,
    benefit_per_unit: f64,
    cost: f64,
    // Hierarchical normal.
    within_variance: Option<f64>,
    grand_mean_prior: Option<(f64, f64)>,
    tau_support: Option<Vec<f64>>,
    tau_probabilities: Option<Vec<f64>>,
    group_target: Option<String>,
    groups: Option<Vec<String>>,
    values: Option<Vec<f64>>,
    // Reweighted GLM.
    glm_family: Option<String>,
    prior_mean: Option<Vec<f64>>,
    prior_variance: Option<Vec<f64>>,
    n_draws: Option<usize>,
    min_ess_fraction: Option<f64>,
    coefficient_target: Option<usize>,
    design: Option<Vec<Vec<f64>>>,
    outcomes: Option<Vec<f64>>,
}

fn missing(field: &str) -> PyErr {
    invalid(
        antecedent::reason::reason_details::recalc::UPDATE_INVALID_MODEL,
        format!("the {field} field is required by this model family"),
    )
}

fn request(specification: &str) -> PyResult<UpdateRequest> {
    let wire: RequestWire = parse_json(specification, "incremental update request")?;
    if wire.ids.len() > MAX_OBSERVATIONS {
        return Err(invalid(
            antecedent::reason::reason_details::recalc::LIMITS_EXCEEDED,
            "observation count exceeds the bound",
        ));
    }
    let step = match wire.step.as_str() {
        "start" => UpdateStep::Start,
        "append" => UpdateStep::Append,
        _ => {
            return Err(invalid(
                antecedent::reason::reason_details::recalc::UPDATE_INVALID_MODEL,
                "step must be 'start' or 'append'",
            ));
        }
    };
    let (model, observations) = match wire.family.as_str() {
        "hierarchical_normal" => (
            UpdateModel::HierarchicalNormal {
                within_variance: wire.within_variance.ok_or_else(|| missing("within_variance"))?,
                grand_mean_prior: wire.grand_mean_prior,
                tau_support: wire.tau_support.ok_or_else(|| missing("tau_support"))?,
                tau_probabilities: wire
                    .tau_probabilities
                    .ok_or_else(|| missing("tau_probabilities"))?,
                target: wire.group_target,
            },
            UpdateObservations::Grouped {
                ids: wire.ids,
                groups: wire.groups.ok_or_else(|| missing("groups"))?,
                values: wire.values.ok_or_else(|| missing("values"))?,
            },
        ),
        "reweighted_glm" => {
            let design = wire.design.ok_or_else(|| missing("design"))?;
            if design.iter().any(|row| row.len() > MAX_WIDTH) {
                return Err(invalid(
                    antecedent::reason::reason_details::recalc::LIMITS_EXCEEDED,
                    "design width exceeds the bound",
                ));
            }
            let family = match wire.glm_family.as_deref() {
                Some("logistic") => UpdateGlmFamily::Logistic,
                Some("poisson") => UpdateGlmFamily::Poisson,
                _ => {
                    return Err(invalid(
                        antecedent::reason::reason_details::recalc::UPDATE_INVALID_MODEL,
                        "glm_family must be 'logistic' or 'poisson'",
                    ));
                }
            };
            (
                UpdateModel::ReweightedGlm {
                    family,
                    prior_mean: wire.prior_mean.ok_or_else(|| missing("prior_mean"))?,
                    prior_variance: wire.prior_variance.ok_or_else(|| missing("prior_variance"))?,
                    n_draws: wire.n_draws.ok_or_else(|| missing("n_draws"))?,
                    min_ess_fraction: wire
                        .min_ess_fraction
                        .ok_or_else(|| missing("min_ess_fraction"))?,
                    target: wire.coefficient_target.ok_or_else(|| missing("coefficient_target"))?,
                },
                UpdateObservations::Glm {
                    ids: wire.ids,
                    design,
                    outcomes: wire.outcomes.ok_or_else(|| missing("outcomes"))?,
                },
            )
        }
        _ => {
            return Err(invalid(
                antecedent::reason::reason_details::recalc::UPDATE_INVALID_MODEL,
                "family must be 'hierarchical_normal' or 'reweighted_glm'",
            ));
        }
    };
    Ok(UpdateRequest {
        model,
        lineage: wire.lineage,
        step,
        observations,
        summary: PosteriorSummarySpec {
            lower_probability: wire.lower_probability,
            upper_probability: wire.upper_probability,
            threshold: wire.threshold,
        },
        utility: UtilitySpec { benefit_per_unit: wire.benefit_per_unit, cost: wire.cost },
    })
}

fn law_json(law: &UpdateLaw) -> serde_json::Value {
    match law {
        UpdateLaw::ExactMixture { mean, standard_deviation, support_points } => serde_json::json!({
            "kind": "exact_mixture",
            "mean": mean,
            "standard_deviation": standard_deviation,
            "support_points": support_points,
        }),
        UpdateLaw::WeightedDraws {
            mean,
            standard_deviation,
            lower_quantile,
            upper_quantile,
            probability_below,
            draws,
            effective_sample_size,
        } => serde_json::json!({
            "kind": "weighted_draws",
            "mean": mean,
            "standard_deviation": standard_deviation,
            "lower_quantile": lower_quantile,
            "upper_quantile": upper_quantile,
            "probability_below": probability_below,
            "draws": draws,
            "effective_sample_size": effective_sample_size,
        }),
    }
}

#[pyclass(name = "UpdateSessionHandle")]
struct PyUpdateSession {
    inner: UpdateSession,
}

#[pymethods]
impl PyUpdateSession {
    #[new]
    fn new() -> Self {
        Self { inner: UpdateSession::new() }
    }
    #[staticmethod]
    fn resume(previous_json: &str, resume_json: &str) -> PyResult<Self> {
        let (ids, ctx) = resume(previous_json, resume_json)?;
        Ok(Self { inner: UpdateSession::resume(ids, ctx) })
    }
    fn is_live(&self) -> bool {
        self.inner.is_live()
    }
    fn identities_json(&self) -> PyResult<String> {
        serde_json::to_string(&identities_to_wire(self.inner.identities())).map_err(crate::py_msg)
    }
    fn capabilities_json(&self) -> PyResult<String> {
        serde_json::to_string(&CapabilitiesWire::from_capabilities(&caps(self.inner.boundary())))
            .map_err(crate::py_msg)
    }
    fn observation_ids(&self) -> Option<Vec<u64>> {
        self.inner.observation_ids()
    }
    /// `None` when the retained state equals batch recomputation, else the refusal.
    fn check_against_batch(&self) -> Option<String> {
        self.inner.check_against_batch().err().map(|error| {
            run_error(&error, antecedent::reason::reason_details::recalc::UPDATE_INVALID_MODEL)
        })
    }
    #[pyo3(signature=(specification,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    fn execute(
        &mut self,
        py: Python<'_>,
        specification: &str,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<u64>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<RunPayload> {
        let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
        let request = request(specification)?;
        let previous = self.inner.identities().clone();
        let capabilities = caps(self.inner.boundary());
        let session = &mut self.inner;
        let ran = crate::detach_catch(py, move || {
            let ran = execute_update_with_receipt(session, &request, &ctx);
            Ok(ran)
        })?;
        match ran {
            Ok(out) => payload(
                &previous,
                self.inner.identities(),
                &capabilities,
                &out.plan,
                &out.receipt,
                serde_json::json!({
                    "law": law_json(&out.law),
                    "decision": {
                        "net_benefit": out.decision.net_benefit,
                        "treat": out.decision.treat,
                    },
                    "work": {
                        "observations_absorbed": out.work.observations_absorbed,
                        "observations_total": out.work.observations_total,
                        "refit": out.work.refit,
                    },
                    "observation_ids": out.observation_ids,
                }),
            ),
            Err(error) => Ok((
                None,
                None,
                Some(run_error(
                    &error,
                    antecedent::reason::reason_details::recalc::BAYESIAN_FIT_REFUSED,
                )),
            )),
        }
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyUpdateSession>()?;
    Ok(())
}
