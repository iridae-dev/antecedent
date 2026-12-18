//! A composed linear-Gaussian model discretized into an executable finite model,
//! with a computed error bound: prepare, evaluate, refresh, export and consume.
//!
//! A [`PreparedMechanismComposition`] in the linear-Gaussian family has closed-form
//! interventional means. The finite counterfactual routes work on variables with
//! finitely many levels. [`PreparedMechanismComposition::discretize`] is the
//! bounded bridge between them: every variable is replaced by a declared number of
//! equal-probability cells (open outer cells, never truncated) and every mechanism
//! by the conditional table its discretized parents induce. The result carries,
//! beside the discretized value of a contrast, the closed-form Gaussian value at
//! the same intervention values and a *computed* bound on the error of the mean
//! (a guarantee for the mean of every variable and linear contrasts of means,
//! nothing else).
//!
//! # What a value means
//!
//! A discretized value is `point_only`. It carries no interval, posterior or
//! calibration ([`PreparedDiscretizedComposition::uncertainty`] refuses with
//! `not_supported`); parameter uncertainty declared on the source mechanisms is
//! not propagated through the discretization and the result says so. Exact
//! finite-law arithmetic supplies no calibration support. Levels are declared per
//! variable, never defaulted.
//!
//! # Lifecycle
//!
//! * **Prepare** ([`PreparedMechanismComposition::discretize`]) refuses a finite
//!   composition, a mechanism with a bounded support, a shared latent cause, an
//!   undeclared or out-of-range level count and a joint space above the
//!   enumeration bound, each with its registered code and detail.
//! * **Refresh.** [`PreparedDiscretizedComposition::refresh`] takes the refit
//!   composition (the result of
//!   [`PreparedMechanismComposition::refresh_mechanisms`]) and discretizes it
//!   again under the **same declared plan**: the declared level counts and method
//!   are **kept**; the cell edges, cell values, conditional tables, the error
//!   bound and the identity are **recomputed**; a refit whose variables no longer
//!   match the plan is **refused**, never patched. Level edges are never reused
//!   across a refit and refreshing the composition does not rebuild a bridge
//!   silently. The call takes `&self` and returns a new value, so a refused
//!   refresh leaves the prepared bridge unchanged.
//! * **Export / consume.** [`PreparedDiscretizedComposition::export`] writes the
//!   source premises, the plan and the claimed numbers;
//!   [`consume_discretized_composition`] rebuilds the discretization from the
//!   carried premises and requires every claimed number to equal the re-derived
//!   one bit for bit; a consumer that retained the identity independently refuses
//!   a self-consistent artifact of another composition.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use super::mechanism_exports::model_crate::discretized_scm::{
    ArmDiagnostic, BRIDGE_CALIBRATION, BRIDGE_ERROR_SCOPE, BRIDGE_INFERENCE, BridgeRefusal,
    DISCRETIZED_SCM_VERSION, DiscreteArm, DiscreteContrast, DiscretizationMethod,
    DiscretizationPlan, DiscretizedContrast, DiscretizedLinearGaussian, InferenceParadigm,
    MAX_BRIDGE_LEVELS, MIN_BRIDGE_LEVELS, PARITY_TABLE, ParadigmCell, ParityRoute, ParityRow,
    parity_row, require_paradigm,
};
pub use super::mechanism_exports::model_crate::discretized_scm_artifact::{
    ArtifactRefusal as DiscretizedCompositionArtifactRefusal, DISCRETIZED_SCM_ARTIFACT_VERSION,
};
use crate::analysis::supplied_identity::Declaration;
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::ExecutionContext;

use antecedent_model::discretized_scm_artifact::{consume_discretized_scm, export_discretized_scm};

use super::mechanism_composition::{MechanismCompositionRefusal, PreparedMechanismComposition};

/// Why a composition was not discretized, refreshed or exported.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum DiscretizationRefusal {
    /// The composition has no closed-form Gaussian executable (a finite-table
    /// composition) or was cancelled.
    Composition(MechanismCompositionRefusal),
    /// The bridge refused the composition or the plan.
    Bridge(BridgeRefusal),
    /// Export or consumption refused.
    Artifact(DiscretizedCompositionArtifactRefusal),
}

impl DiscretizationRefusal {
    /// Registered reason code.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Composition(e) => e.code(),
            Self::Bridge(e) => e.reason_code,
            Self::Artifact(e) => e.reason_code,
        }
    }

    /// Namespaced detail.
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::Composition(e) => e.details().first().copied().unwrap_or_default().to_owned(),
            Self::Bridge(e) => e.detail.to_owned(),
            Self::Artifact(e) => e.detail.to_owned(),
        }
    }

    /// What would support the request, when the refusal names it.
    #[must_use]
    pub fn remedy(&self) -> Option<&'static str> {
        match self {
            Self::Composition(_) => None,
            Self::Bridge(e) => Some(e.remedy),
            Self::Artifact(e) => Some(e.remedy),
        }
    }
}

impl std::fmt::Display for DiscretizationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}: {}", antecedent_core::reason_code::PREFIX, self.code(), self.detail())
    }
}

impl std::error::Error for DiscretizationRefusal {}

impl From<BridgeRefusal> for DiscretizationRefusal {
    fn from(value: BridgeRefusal) -> Self {
        Self::Bridge(value)
    }
}

/// What an inspection of a discretized composition shows.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscretizedCompositionInspection {
    /// Always `point_only`.
    pub inference: &'static str,
    /// Always `no_interval_or_calibration_claim`.
    pub calibration: &'static str,
    /// What the error bound covers.
    pub error_scope: &'static str,
    /// The declared method.
    pub method: &'static str,
    /// `(variable, levels, largest mechanism mean error)` in canonical order.
    pub variables: Vec<(String, usize, f64)>,
    /// Identity of the discretization (hex).
    pub identity: String,
    /// Identity of the source composition's plan (hex) at discretization.
    pub source_plan_identity: String,
    /// Version of the source plan's semantic identity encoding.
    pub source_plan_identity_version: u64,
}

/// The question of one refresh: the bridge's identity, the discretization plan (its method and
/// every variable's level count in name order), the identity of the plan the bridge was built
/// from and the identity of the composition refitted.
fn refresh_question(
    bridge_identity: &str,
    plan: &DiscretizationPlan,
    source_plan_identity: &str,
    refit_identity: &str,
) -> [u8; 32] {
    let levels: Vec<(&str, usize)> =
        plan.levels.iter().map(|(variable, levels)| (variable.as_str(), *levels)).collect();
    let mut declaration = Declaration::new("antecedent.model.discretized_linear_gaussian_scm.v2");
    declaration
        .field("bridge", bridge_identity)
        .field("method", plan.method.as_str())
        .field("levels", &levels)
        .field("source_plan", source_plan_identity)
        .field("refit", refit_identity);
    declaration.finish()
}

/// A composition discretized into an executable finite model.
#[derive(Clone, Debug)]
pub struct PreparedDiscretizedComposition {
    plan: DiscretizationPlan,
    bridge: DiscretizedLinearGaussian,
    source_plan_identity: String,
    source_plan_identity_version: u64,
}

impl PreparedMechanismComposition {
    /// Discretize a linear-Gaussian composition under a declared plan.
    ///
    /// # Errors
    /// [`DiscretizationRefusal::Composition`] for a finite-table composition, and
    /// [`DiscretizationRefusal::Bridge`] for a level count missing, out of range or
    /// naming an unknown variable, a joint space above the enumeration bound, a
    /// declared support other than the real line, a mechanism loading on a shared
    /// latent cause, a degenerate marginal, or cancellation.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_discretized_scm(&composition, plan, ctx)?.execute(ctx) for the DiscretizedLinearGaussianScm route, which calls DiscretizedLinearGaussian::new_kernel with the same inputs and returns this value; Python: antecedent.discretized_composition.discretize"
    )]
    pub fn discretize(
        &self,
        plan: &DiscretizationPlan,
        ctx: &ExecutionContext,
    ) -> Result<PreparedDiscretizedComposition, DiscretizationRefusal> {
        let model = self.gaussian().map_err(DiscretizationRefusal::Composition)?;
        let bridge = DiscretizedLinearGaussian::new_kernel(model, plan, ctx)?;
        Ok(PreparedDiscretizedComposition {
            plan: plan.clone(),
            bridge,
            source_plan_identity: self.plan_identity_hex(),
            source_plan_identity_version: self.plan_identity_version(),
        })
    }
}

/// What the measurement records say about the products of the discretized linear-Gaussian SCM
/// unit: the one a discretization is prepared under, refreshed under and replayed by.
#[doc(hidden)]
#[must_use = "the measurement is assembled on each call"]
pub fn discretized_scm_measurement() -> crate::support::Measurement {
    crate::support::capability_measurement(
        crate::support::units_generated::STRUCTURAL_DISCRETIZED_LINEAR_GAUSSIAN_SCM,
    )
}

impl PreparedDiscretizedComposition {
    /// The facade value [`PreparedMechanismComposition::discretize`] returns, assembled from a
    /// bridge `DiscretizedLinearGaussian::new` produced and the source plan identity that
    /// discretize records.
    #[must_use]
    pub fn from_compiled_bridge(
        plan: DiscretizationPlan,
        bridge: DiscretizedLinearGaussian,
        source_plan_identity: String,
        source_plan_identity_version: u64,
    ) -> Self {
        Self { plan, bridge, source_plan_identity, source_plan_identity_version }
    }

    /// What the measurement records say about the products of the discretized linear-Gaussian
    /// SCM unit this composition is prepared and refreshed under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        discretized_scm_measurement()
    }

    /// The declared plan.
    #[must_use]
    pub const fn plan(&self) -> &DiscretizationPlan {
        &self.plan
    }

    /// The discretized model, for the finite routes and per-variable grids.
    #[must_use]
    pub const fn bridge(&self) -> &DiscretizedLinearGaussian {
        &self.bridge
    }

    /// Identity of the discretization: source mechanisms, method and every level
    /// count (hex).
    #[must_use]
    pub fn identity_hex(&self) -> String {
        self.bridge.identity_hex()
    }

    /// Identity of the source composition's plan (hex) the bridge was built from.
    #[must_use]
    pub fn source_plan_identity(&self) -> &str {
        &self.source_plan_identity
    }

    /// Version of the source plan identity encoding.
    #[must_use]
    pub const fn source_plan_identity_version(&self) -> u64 {
        self.source_plan_identity_version
    }

    /// Evaluate a contrast on the discretized model beside the closed-form
    /// Gaussian value at the same intervention values and the computed bound.
    ///
    /// # Errors
    /// An unknown outcome, variable or level, a repeated intervention or
    /// cancellation.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_discretized_mean_contrast which calls DiscretizedLinearGaussian::mean_contrast_kernel with the same inputs"
    )]
    pub fn mean_contrast(
        &self,
        contrast: &DiscreteContrast,
        ctx: &ExecutionContext,
    ) -> Result<DiscretizedContrast, DiscretizationRefusal> {
        Ok(self.bridge.mean_contrast_kernel(contrast, ctx)?)
    }

    /// An interval, band, posterior or law-valued reading of a discretized value.
    ///
    /// # Errors
    /// Always `uncertainty_representation_insufficient` (`discretized_scm.point_only`): a discretized
    /// value is a point with a computed mean-error bound.
    pub fn uncertainty(
        &self,
        paradigm: InferenceParadigm,
    ) -> Result<std::convert::Infallible, DiscretizationRefusal> {
        Err(DiscretizationRefusal::Bridge(self.bridge.uncertainty_refusal(paradigm)))
    }

    /// Discretize the refit composition again under the declared plan; see the
    /// module documentation for what is kept, recomputed and refused.
    ///
    /// `Study::compile_discretized_scm(refit, self.plan(), ctx)` compiles the same
    /// discretization as a program whose `execute` returns this value.
    ///
    /// # Errors
    /// As [`PreparedMechanismComposition::discretize`].
    #[allow(
        deprecated,
        reason = "refresh repeats discretize's direct kernel call under the same plan"
    )]
    pub fn refresh(
        &self,
        refit: &PreparedMechanismComposition,
        ctx: &ExecutionContext,
    ) -> Result<Self, DiscretizationRefusal> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::DiscretizedLinearGaussianScm,
            "PreparedDiscretizedComposition::refresh",
            refresh_question(
                &self.bridge.identity_hex(),
                &self.plan,
                &self.source_plan_identity,
                &refit.bound_identity_hex(),
            ),
        )
        .map_err(|refusal| super::kernel_programs::discretized_bridge::bridge_support(&refusal))?;
        publication.finish(refit.discretize(&self.plan, &scoped))
    }

    /// Serialize the premises, the plan and the claimed numbers.
    ///
    /// # Errors
    /// A source mechanism the format cannot carry.
    pub fn export(&self) -> Result<Vec<u8>, DiscretizationRefusal> {
        export_discretized_bridge(&self.bridge)
    }

    /// Plain-data summary for inspection.
    #[must_use]
    pub fn inspect(&self) -> DiscretizedCompositionInspection {
        let variables = self
            .bridge
            .variables()
            .into_iter()
            .map(|name| {
                let levels = self.bridge.level_names(name).map_or(0, <[String]>::len);
                let error = self.bridge.mechanism_mean_error(name).unwrap_or(f64::NAN);
                (name.to_owned(), levels, error)
            })
            .collect();
        DiscretizedCompositionInspection {
            inference: BRIDGE_INFERENCE,
            calibration: BRIDGE_CALIBRATION,
            error_scope: BRIDGE_ERROR_SCOPE,
            method: self.bridge.method().as_str(),
            variables,
            identity: self.bridge.identity_hex(),
            source_plan_identity: self.source_plan_identity.clone(),
            source_plan_identity_version: self.source_plan_identity_version,
        }
    }
}

/// Consume an exported discretization: the model is rebuilt from the carried
/// premises with the current code and every claimed number must equal the
/// re-derived one.
///
/// `expected_identity` is the identity the consumer holds for the composition it
/// expects.
///
/// # Errors
/// Malformed bytes, another version, premises that no longer discretize, an
/// identity that differs from the claimed or expected one, or a claimed number
/// that differs from the re-derived one.
pub fn consume_discretized_composition(
    bytes: &[u8],
    expected_identity: Option<[u8; 32]>,
    ctx: &ExecutionContext,
) -> Result<DiscretizedLinearGaussian, DiscretizationRefusal> {
    let Ok(family) =
        antecedent_io::compiled_study::open_family_artifact(bytes, DISCRETIZED_SCM_FAMILY_KIND)
    else {
        return Err(container_refusal());
    };
    consume_discretized_scm(&family.bytes, expected_identity, ctx)
        .map_err(DiscretizationRefusal::Artifact)
}

/// Serialize a discretization as the study container: its premises, plan and claimed numbers.
///
/// # Errors
/// A source mechanism the format cannot carry.
pub fn export_discretized_bridge(
    bridge: &DiscretizedLinearGaussian,
) -> Result<Vec<u8>, DiscretizationRefusal> {
    let bytes = export_discretized_scm(bridge).map_err(DiscretizationRefusal::Artifact)?;
    antecedent_io::compiled_study::export_family_artifact(
        DISCRETIZED_SCM_FAMILY_KIND,
        &[&bridge.identity_hex()],
        &bytes,
    )
    .map_err(|_| container_refusal())
}

/// Kind of the study-container node that holds the encoding.
const DISCRETIZED_SCM_FAMILY_KIND: &str = "discretized_scm";

/// The model crate's own refusal for bytes it cannot read, used for bytes that are no container.
fn container_refusal() -> DiscretizationRefusal {
    let ctx = ExecutionContext::production_default(0);
    match consume_discretized_scm(&[], None, &ctx) {
        Err(refusal) => DiscretizationRefusal::Artifact(refusal),
        Ok(_) => unreachable!("empty bytes are not an artifact"),
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn plan(levels: usize) -> DiscretizationPlan {
        DiscretizationPlan::uniform(
            DiscretizationMethod::EqualProbabilityQuantile,
            &["x".to_owned(), "y".to_owned()],
            levels,
        )
    }

    #[test]
    fn the_refresh_question_reads_every_input() {
        let base = refresh_question("bridge", &plan(4), "source", "refit");
        assert_eq!(base, refresh_question("bridge", &plan(4), "source", "refit"));
        assert_ne!(base, refresh_question("other", &plan(4), "source", "refit"));
        assert_ne!(base, refresh_question("bridge", &plan(5), "source", "refit"));
        assert_ne!(base, refresh_question("bridge", &plan(4), "other", "refit"));
        assert_ne!(base, refresh_question("bridge", &plan(4), "source", "other"));
    }
}
