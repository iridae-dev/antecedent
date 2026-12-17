//! Fitted nonlinear and non-Gaussian mechanisms carried into a target population's
//! composed model under a declared selection diagram, with target-specific refits.
//!
//! [`super::transported_mechanism`] carries fitted additive-noise linear-Gaussian
//! mechanisms. This module is the same selection-diagram route for typed families: a
//! polynomial or expression conditional mean under Gaussian, heteroscedastic Gaussian,
//! log-normal, Bernoulli, Poisson or gamma noise.
//!
//! 1. [`fit_typed_mechanism`] fits one mechanism from one population's retained data and
//!    returns its parameter covariance; [`refit_typed_mechanism_in_target`] refits a source
//!    mechanism's specification on target data on the source's design, so the two fits'
//!    parameters are comparable.
//! 2. [`transport_typed_mechanisms`] reads the selection diagram per variable. A mechanism
//!    no selection node points into is declared invariant and carried from the source; a
//!    mechanism a selection node points into is shifted and used only from a target fit.
//!    **A shifted mechanism with no target fit is refused**
//!    (`typed_mechanism_transport.shifted_without_target_evidence`,
//!    `transport_missing_evidence`): missing evidence never makes a mechanism invariant.
//! 3. A target fit supplied for a mechanism declared invariant tests that declaration with a
//!    Wald comparison of the full parameter vectors; a rejection refuses the transport
//!    (`typed_mechanism_transport.invariance_contradicted`). A declaration with no target
//!    fit is an untested premise and its disposition says so.
//! 4. The result is a [`TypedTransportedComposition`] with a [`TypedTransportReceipt`]:
//!    route, identity, populations, selection nodes, every component's disposition and
//!    consistency test, and the uncertainty scope.
//!
//! # What is and is not claimed
//!
//! The selection diagram is a premise, never tested; a consistency test that does not
//! reject is not evidence of invariance. Parameter uncertainty is first order, the
//! source-fit covariance for a carried mechanism and the target-fit covariance for a refit
//! one; the transport assumption adds no variance ([`UNCERTAINTY_SCOPE`]). Monte Carlo
//! error is numerical-approximation uncertainty and is reported apart. The receipt's
//! inference label is `point_only` and its support label is `extrapolative`. The point,
//! parameter uncertainty and interval routes have their own support admission.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::mechanism_composition::MechanismCompositionRefusal;
pub use super::mechanism_exports::model_crate::typed_mechanism_transport::{
    ContrastEstimate, CrossBlock, DEFAULT_INVARIANCE_LEVEL, DETAIL_CYCLE,
    DETAIL_DEPENDENCE_INCOMPLETE, DETAIL_DEPENDENCE_INVALID, DETAIL_DEPENDENCE_UNKNOWN,
    DETAIL_DESIGN_NOT_SHARED, DETAIL_INVARIANCE_CONTRADICTED, DETAIL_INVARIANCE_LEVEL,
    DETAIL_PARENT_WITHOUT_MECHANISM, DETAIL_PARENTS_CHANGED, DETAIL_REGIME_NOT_DECLARED,
    DETAIL_SELECTION_TARGET_UNKNOWN, DETAIL_SHIFTED_WITHOUT_TARGET_EVIDENCE,
    DETAIL_TARGET_SPEC_DIFFERS, DETAIL_UNKNOWN_VARIABLE, FittedMechanism, InvarianceCheck,
    MAX_EXPRESSION_PARAMETERS, MeanSpec, MechanismRole, MechanismSpec, ParameterDependence,
    ResponseFamily, TYPED_TRANSPORT_VERSION, TypedDisposition, TypedFitError,
    TypedFunctionalUncertainty, TypedTransportRequest, UNCERTAINTY_SCOPE, selection_targets,
    typed_refusal_code,
};
// The ceilings are deprecated where they are defined and the deprecation reaches this path;
// they stay reachable here until their removal.
#[allow(deprecated, reason = "re-exported until its 4.0 removal")]
pub use super::mechanism_exports::model_crate::typed_mechanism_transport::{
    MAX_POLYNOMIAL_DEGREE, MAX_TYPED_DRAWS, MAX_TYPED_PARENTS,
};
use super::mechanism_exports::model_crate::typed_mechanism_transport::{
    TransportedTypedModel, fit_mechanism_polled, invariance_check, refit_in_target_polled,
    transport_typed,
};
use crate::support::unit::{SupportKey, UnitId, decide};
use antecedent_contract::ExternalRefusal;
use antecedent_core::{ExecutionContext, NotSupported};
use antecedent_model::compose::{
    CompositionError, MeanContrast, MechanismContext, MechanismProvenance,
};
use std::collections::BTreeMap;

/// Route label of this transport in a [`TypedTransportReceipt`].
pub const TYPED_TRANSPORT_ROUTE: &str = "typed_mechanism";
/// Support label of a transported typed composition: never `supported`.
pub const TYPED_TRANSPORT_SUPPORT: &str = "extrapolative";
/// Inference label of a transported typed composition's point.
pub const TYPED_TRANSPORT_INFERENCE: &str = "point_only";
/// The retained transport identity is not the recomputed one.
pub const DETAIL_TYPED_IDENTITY_MISMATCH: &str =
    antecedent_core::reason_details::typed_mechanism_transport::TRANSPORT_IDENTITY_MISMATCH;

/// The typed receipt of one transported typed-mechanism composition.
#[derive(Clone, Debug, PartialEq)]
pub struct TypedTransportReceipt {
    /// Always [`TYPED_TRANSPORT_ROUTE`].
    pub route: &'static str,
    /// Identity of the transported composition (lowercase hex).
    pub identity: String,
    /// Population the carried mechanisms were fitted in.
    pub source_population: String,
    /// Population the composition is about.
    pub target_population: String,
    /// Regime the composition is about.
    pub target_regime: String,
    /// The declared selection nodes: name and the variables each points into.
    pub selection_nodes: Vec<(String, Vec<String>)>,
    /// Variables with a selection arrow into them (sorted, distinct): the shifted ones.
    pub selection_targets: Vec<String>,
    /// Every component, sorted by variable: carried or refitted, family, covariance
    /// source and the consistency test of a carried mechanism against target data.
    pub dispositions: Vec<TypedDisposition>,
    /// Level the declared invariances were tested at.
    pub invariance_level: f64,
    /// Always [`UNCERTAINTY_SCOPE`].
    pub uncertainty_scope: &'static str,
    /// Always [`TYPED_TRANSPORT_SUPPORT`].
    pub support: &'static str,
    /// Always [`TYPED_TRANSPORT_INFERENCE`].
    pub inference: &'static str,
    /// Statements that travel with every value.
    pub assumptions: Vec<String>,
}

/// An executable target-population composition of typed mechanisms with its receipt.
#[derive(Clone, Debug)]
pub struct TypedTransportedComposition {
    inner: TransportedTypedModel,
    receipt: TypedTransportReceipt,
    live_publication: bool,
}

fn refusal(
    code: &'static str,
    stage: &'static str,
    detail: &str,
    subject: String,
    remedy: &'static str,
) -> MechanismCompositionRefusal {
    MechanismCompositionRefusal {
        refusals: vec![
            ExternalRefusal::new(code, stage, detail).with_offending(subject).with_remedy(remedy),
        ],
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
fn publication_refusal(error: NotSupported) -> MechanismCompositionRefusal {
    refusal(
        error.code(),
        "compose",
        antecedent_core::reason_details::mechanism_composition::PUBLICATION_NOT_SUPPORTED,
        error.to_string(),
        "use a typed-mechanism product that has route evidence",
    )
}

fn model_error(error: CompositionError) -> MechanismCompositionRefusal {
    match error {
        CompositionError::Incoherent { findings } => MechanismCompositionRefusal {
            refusals: findings
                .iter()
                .map(|f| {
                    let code = typed_refusal_code(f.detail).unwrap_or(
                        antecedent_core::reason_code!("mechanism_composition_incoherent"),
                    );
                    let mut r = ExternalRefusal::new(code, "compose", f.detail)
                        .with_offending(f.subject.clone())
                        .with_remedy(f.remedy);
                    if let (Some(expected), Some(supplied)) = (&f.expected, &f.supplied) {
                        r = r.with_expected(expected.clone()).with_supplied(supplied.clone());
                    }
                    r
                })
                .collect(),
        },
        CompositionError::Cancelled => refusal(
            antecedent_core::reason_code!("cancelled_no_claim"),
            "compose",
            antecedent_core::reason_details::mechanism_composition::CANCELLED,
            "transport".to_owned(),
            "retry; cancellation is not a verdict on the mechanisms",
        ),
        CompositionError::Numerical { message } => refusal(
            antecedent_core::reason_code!("invalid_argument"),
            "compose",
            antecedent_core::reason_details::mechanism_composition::NUMERICAL_FAILURE,
            message,
            "check the mechanisms' numbers",
        ),
        other => refusal(
            antecedent_core::reason_code!("route_not_supported"),
            "compose",
            antecedent_core::reason_details::mechanism_composition::REQUEST_UNSUPPORTED,
            other.to_string(),
            "use a composition of fitted typed mechanisms and a bounded draw count",
        ),
    }
}

fn fit_error(error: &TypedFitError) -> MechanismCompositionRefusal {
    if matches!(error, TypedFitError::Cancelled) {
        return refusal(
            antecedent_core::reason_code!("cancelled_no_claim"),
            "compose",
            antecedent_core::reason_details::mechanism_composition::CANCELLED,
            "fit".to_owned(),
            "retry; cancellation is not a verdict on the mechanism",
        );
    }
    let (code, detail) = match error {
        TypedFitError::NotConverged(_) | TypedFitError::Singular(_) => (
            antecedent_core::reason_code!("mechanism_fit_not_converged"),
            antecedent_core::reason_details::typed_mechanism_transport::FIT_NOT_CONVERGED,
        ),
        _ => (
            antecedent_core::reason_code!("mechanism_composition_incoherent"),
            antecedent_core::reason_details::typed_mechanism_transport::FIT_REFUSED,
        ),
    };
    refusal(
        code,
        "compose",
        detail,
        error.to_string(),
        "check the specification, the data's support and the design; coarsen or drop parents that separate the response",
    )
}

/// Fit one typed mechanism from one population's retained data.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// A refusal naming the malformed specification or data, the support violation, the
/// singular design or the non-convergence (including complete separation).
#[deprecated(
    since = "3.1.0",
    note = "use the compiled TypedMechanismFit route (compile_typed_mechanism_fit), which runs the same computation with the same inputs"
)]
pub fn fit_typed_mechanism(
    spec: &MechanismSpec,
    columns: &BTreeMap<String, Vec<f64>>,
    context: MechanismContext,
    provenance: MechanismProvenance,
    design_from: Option<&FittedMechanism>,
    ctx: &ExecutionContext,
) -> Result<FittedMechanism, MechanismCompositionRefusal> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::TypedMechanismFit,
        "transport.typed_mechanism_fit",
        fit_question(
            "antecedent.typed_transported_mechanism.typed_mechanism_fit.v2",
            spec,
            columns,
            &context,
            &provenance,
            design_from,
        ),
    )
    .map_err(publication_refusal)?;
    publication.finish(
        fit_mechanism_polled(spec, columns, context, provenance, design_from, &|| {
            scoped.cancellation.is_cancelled()
        })
        .map_err(|e| fit_error(&e)),
    )
}

/// Refit a source mechanism's specification on target data, on the source's design.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// As [`fit_typed_mechanism`].
#[deprecated(
    since = "3.1.0",
    note = "use the compiled TypedMechanismRefit route (compile_typed_mechanism_refit), which runs the same computation with the same inputs"
)]
pub fn refit_typed_mechanism_in_target(
    source: &FittedMechanism,
    columns: &BTreeMap<String, Vec<f64>>,
    context: MechanismContext,
    provenance: MechanismProvenance,
    ctx: &ExecutionContext,
) -> Result<FittedMechanism, MechanismCompositionRefusal> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::TypedMechanismRefit,
        "transport.typed_mechanism_refit",
        refit_question(
            "antecedent.typed_transported_mechanism.typed_mechanism_refit.v2",
            source,
            columns,
            &context,
            &provenance,
        ),
    )
    .map_err(publication_refusal)?;
    publication.finish(
        refit_in_target_polled(source, columns, context, provenance, &|| {
            scoped.cancellation.is_cancelled()
        })
        .map_err(|e| fit_error(&e)),
    )
}

/// Wald comparison of a source and a target fit of one mechanism.
///
/// # Errors
/// A refusal when the fits do not share a specification or design.
pub fn check_typed_invariance(
    source: &FittedMechanism,
    target: &FittedMechanism,
    level: f64,
) -> Result<InvarianceCheck, MechanismCompositionRefusal> {
    invariance_check(source, target, level).map_err(model_error)
}

fn assumptions_of(request: &TypedTransportRequest, inner: &TransportedTypedModel) -> Vec<String> {
    let mut out = vec![
        "selection_diagram_declared_not_tested".to_owned(),
        format!(
            "selection arrows into {{{}}} only; every other fitted mechanism is declared \
             invariant between {} and {}",
            selection_targets(&request.diagram).join(","),
            request.diagram.source_population,
            request.diagram.target_population
        ),
        "a shifted mechanism is used only from a target fit; missing target evidence refuses \
         and never makes a mechanism invariant"
            .to_owned(),
        format!("parameter uncertainty scope: {UNCERTAINTY_SCOPE}"),
        "monte carlo error of a response is numerical approximation, reported apart from \
         parameter uncertainty"
            .to_owned(),
    ];
    let carried = inner.transported_variables();
    if carried.is_empty() {
        out.push("no mechanism was carried: every component was refitted in the target".to_owned());
    } else {
        out.push(format!("carried from the source fit: {}", carried.join(",")));
    }
    let untested: Vec<&str> = inner
        .dispositions()
        .iter()
        .filter(|d| d.role == MechanismRole::Transported && d.consistency.is_none())
        .map(|d| d.variable.as_str())
        .collect();
    if !untested.is_empty() {
        out.push(format!(
            "invariance of {} is an untested premise: no target data were supplied for it",
            untested.join(",")
        ));
    }
    out
}

/// Carry invariant typed mechanisms from the source and use target refits for shifted ones.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
/// A [`MechanismCompositionRefusal`] naming every unmet premise; no model is issued.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled TypedMechanismTransport route (compile_typed_mechanism_transport), which runs the same computation with the same inputs"
)]
pub fn transport_typed_mechanisms(
    request: &TypedTransportRequest,
    ctx: &ExecutionContext,
) -> Result<TypedTransportedComposition, MechanismCompositionRefusal> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::TypedMechanismTransport,
        "transport.typed_mechanism_composition",
        transport_question(
            "antecedent.typed_transported_mechanism.typed_mechanism_composition.v2",
            request,
        ),
    )
    .map_err(publication_refusal)?;
    publication.finish(rebuild_typed_transport(request, &scoped, true))
}

fn rebuild_typed_transport(
    request: &TypedTransportRequest,
    ctx: &ExecutionContext,
    live_publication: bool,
) -> Result<TypedTransportedComposition, MechanismCompositionRefusal> {
    if ctx.cancellation.is_cancelled() {
        return Err(model_error(CompositionError::Cancelled));
    }
    let inner = transport_typed(request).map_err(model_error)?;
    let receipt = TypedTransportReceipt {
        route: TYPED_TRANSPORT_ROUTE,
        identity: inner.identity_hex(),
        source_population: request.diagram.source_population.clone(),
        target_population: request.target.population.clone(),
        target_regime: request.target.regime.clone(),
        selection_nodes: request
            .diagram
            .selection_nodes
            .iter()
            .map(|n| (n.name.clone(), n.points_into.clone()))
            .collect(),
        selection_targets: selection_targets(&request.diagram),
        dispositions: inner.dispositions().to_vec(),
        invariance_level: request.invariance_level,
        uncertainty_scope: UNCERTAINTY_SCOPE,
        support: TYPED_TRANSPORT_SUPPORT,
        inference: TYPED_TRANSPORT_INFERENCE,
        assumptions: assumptions_of(request, &inner),
    };
    Ok(TypedTransportedComposition { inner, receipt, live_publication })
}

impl TypedTransportedComposition {
    /// The library's transported model.
    #[must_use]
    pub const fn model(&self) -> &TransportedTypedModel {
        &self.inner
    }

    /// The typed receipt.
    #[must_use]
    pub const fn receipt(&self) -> &TypedTransportReceipt {
        &self.receipt
    }

    /// Identity of the transported composition as lowercase hex.
    #[must_use]
    pub fn identity_hex(&self) -> String {
        self.inner.identity_hex()
    }

    /// The standing this composition states in a graph. The claim is point-only and
    /// extrapolative. A verified replay does not carry current publication authority.
    #[must_use]
    pub fn claim_standing(&self) -> super::composition_verification::ClaimStanding {
        typed_transport_standing(self.live_publication)
    }

    /// The composition-graph node of this transported composition under `key`.
    #[must_use]
    pub fn composition_node(&self, key: &str) -> super::composition_verification::CompositionNode {
        super::composition_verification::library_transported_node(
            key,
            TYPED_TRANSPORT_ROUTE,
            &self.identity_hex(),
            &self.receipt.target_population,
            TYPED_TRANSPORT_SUPPORT,
            Vec::new(),
        )
        .with_standing(self.claim_standing())
    }

    /// Every component, sorted by variable.
    #[must_use]
    pub fn dispositions(&self) -> &[TypedDisposition] {
        self.inner.dispositions()
    }

    /// Variables whose mechanism was carried from the source, sorted.
    #[must_use]
    pub fn transported_variables(&self) -> Vec<&str> {
        self.inner.transported_variables()
    }

    /// `sum_k weight_k * E[outcome | do(arm_k)]` by Monte Carlo over `draws` paired units.
    ///
    /// # Errors
    /// An unknown variable, a malformed contrast, a draw count outside the bound, a
    /// non-finite draw, or cancellation.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TypedTransportContrast route (TypedTransportedComposition::compile_contrast), which runs the same computation with the same inputs"
    )]
    pub fn mean_contrast(
        &self,
        contrast: &MeanContrast,
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<ContrastEstimate, MechanismCompositionRefusal> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::TypedTransportContrast,
            "transport.typed_mechanism_point",
            contrast_question(
                "antecedent.typed_transported_mechanism.typed_mechanism_point.v2",
                &self.identity_hex(),
                contrast,
                draws,
                None,
                None,
            ),
        )
        .map_err(publication_refusal)?;
        publication.finish(self.inner.mean_contrast(contrast, draws, &scoped).map_err(model_error))
    }

    /// First-order parameter uncertainty of a contrast, scoped by [`UNCERTAINTY_SCOPE`].
    ///
    /// # Errors
    /// As [`Self::mean_contrast`]; unknown or incomplete parameter dependence between the
    /// involved mechanisms is a refusal, never an independence default.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TypedTransportUncertainty route (TypedTransportedComposition::compile_contrast_uncertainty), which runs the same computation with the same inputs"
    )]
    pub fn mean_contrast_uncertainty(
        &self,
        contrast: &MeanContrast,
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<TypedFunctionalUncertainty, MechanismCompositionRefusal> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::TypedTransportUncertainty,
            "transport.typed_mechanism_uncertainty",
            contrast_question(
                "antecedent.typed_transported_mechanism.typed_mechanism_uncertainty.v2",
                &self.identity_hex(),
                contrast,
                draws,
                None,
                None,
            ),
        )
        .map_err(publication_refusal)?;
        publication.finish(
            self.inner.mean_contrast_uncertainty(contrast, draws, &scoped).map_err(model_error),
        )
    }

    /// The first-order interval of a transported contrast at `level`, with its calibration
    /// slot. The interval is conditional on the declared transport premises, which the
    /// variance does not contain.
    ///
    /// # Errors
    /// As [`Self::mean_contrast_uncertainty`], and a level outside `(0, 1)`.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TypedTransportInterval route (TypedTransportedComposition::compile_interval), which runs the same computation with the same inputs"
    )]
    pub fn interval(
        &self,
        contrast: &MeanContrast,
        draws: usize,
        ctx: &ExecutionContext,
        level: f64,
    ) -> Result<super::mechanism_composition::FirstOrderInterval, MechanismCompositionRefusal> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::TypedTransportInterval,
            "transport.typed_mechanism_interval",
            contrast_question(
                "antecedent.typed_transported_mechanism.typed_mechanism_interval.v2",
                &self.identity_hex(),
                contrast,
                draws,
                Some(level),
                None,
            ),
        )
        .map_err(publication_refusal)?;
        let uncertainty =
            self.inner.mean_contrast_uncertainty(contrast, draws, &scoped).map_err(model_error)?;
        let interval = super::mechanism_composition::FirstOrderInterval::wald(
            uncertainty.estimate.value,
            uncertainty.variance,
            level,
        )?;
        publication.returned_interval("delta_method_wald");
        Ok(interval)
    }
}

/// Recompute the transport and every consistency check under the current identity format.
/// A legacy identity cannot verify a receipt because it omitted comparator fits and checks.
///
/// # Errors
/// A cancelled or incoherent transport, or
/// `typed_mechanism_transport.transport_identity_mismatch` when the recomputed identity is
/// not `expected_identity_hex`.
pub fn verify_typed_transport(
    request: &TypedTransportRequest,
    expected_identity_hex: &str,
    ctx: &ExecutionContext,
) -> Result<TypedTransportedComposition, MechanismCompositionRefusal> {
    let transported = rebuild_typed_transport(request, ctx, false)?;
    if transported.identity_hex() != expected_identity_hex {
        return Err(refusal(
            antecedent_core::reason_code!("quantity_semantics_mismatch"),
            "compose",
            DETAIL_TYPED_IDENTITY_MISMATCH,
            format!("recomputed={} retained={expected_identity_hex}", transported.identity_hex()),
            "re-derive the transport from the retained fits and declaration",
        ));
    }
    Ok(transported)
}

fn typed_transport_standing(
    live_publication: bool,
) -> super::composition_verification::ClaimStanding {
    let route = crate::planner::lowered::ProgramCell::TypedMechanismTransport.plan_route();
    let unit = UnitId::new(route.unit().unwrap_or(route.as_str()));
    let standing =
        super::composition_verification::library_transported_standing(TYPED_TRANSPORT_SUPPORT, &[]);
    if live_publication
        && decide(&SupportKey::Unit(unit)).status == crate::support::CellStatus::Supported
    {
        standing
    } else {
        standing.with_unsupported(vec![unit.as_str().to_owned()])
    }
}

#[cfg(test)]
mod standing_tests {
    use std::collections::BTreeMap;

    use super::super::composition_verification::{
        CalibrationDeclaration, CalibrationState, CompositionGraph, CompositionVerification,
        NodeKind, Revalidation, SupportStanding, TrustStanding,
    };
    use super::*;
    use crate::support::CellStatus;
    use crate::support::unit::{SupportKey, decide};
    use antecedent_core::{CausalRng, ExecutionContext, SemanticDigest};
    use antecedent_model::compose::{
        MechanismContext, MechanismOrigin, MechanismProvenance, SelectionDiagramDeclaration,
        SelectionNodeDeclaration,
    };

    const UNIT: &str = "structural.typed_mechanism_transport";

    fn publication_admits_the_unit() -> bool {
        decide(&SupportKey::Unit(crate::support::UnitId::new(UNIT))).status == CellStatus::Supported
    }

    /// Standing written from the receipt's labels and the support cell, not from
    /// [`typed_transport_standing`].
    fn expected_standing(
        live_publication: bool,
    ) -> super::super::composition_verification::ClaimStanding {
        let mut standing = super::super::composition_verification::ClaimStanding::native_point();
        let extrapolative_inside_support =
            TYPED_TRANSPORT_SUPPORT == "extrapolative" && TYPED_TRANSPORT_INFERENCE == "point_only";
        assert!(extrapolative_inside_support, "the receipt's labels are the premise");
        if !(live_publication && publication_admits_the_unit()) {
            standing = standing.with_unsupported(vec![UNIT.to_owned()]);
        }
        standing
    }

    fn columns(seed: u64, shift: f64) -> BTreeMap<String, Vec<f64>> {
        let mut rng = CausalRng::from_seed(seed);
        let values = (0..48)
            .map(|_| {
                let u1 = (1.0 - rng.next_f64()).max(1e-300);
                let u2 = rng.next_f64();
                shift + (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            })
            .collect();
        BTreeMap::from([("x".to_owned(), values)])
    }

    fn context(population: &str) -> MechanismContext {
        MechanismContext { population: population.into(), regime: "observational".into() }
    }

    fn provenance(population: &str) -> MechanismProvenance {
        MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{population}:x"),
            evidence_id: format!("evidence:{population}"),
        }
    }

    fn spec() -> MechanismSpec {
        MechanismSpec {
            variable: "x".into(),
            parents: vec![],
            mean: MeanSpec::Polynomial { degree: 1, interactions: false },
            family: ResponseFamily::Gaussian,
        }
    }

    fn request(source: FittedMechanism, target: Vec<FittedMechanism>) -> TypedTransportRequest {
        TypedTransportRequest {
            target: context("target"),
            diagram: SelectionDiagramDeclaration {
                source_population: "source".into(),
                target_population: "target".into(),
                selection_nodes: vec![SelectionNodeDeclaration {
                    name: "S".into(),
                    points_into: vec!["x".into()],
                }],
            },
            source_mechanisms: vec![source],
            target_mechanisms: target,
            invariances: vec![],
            dependence: ParameterDependence::IndependentByDesign {
                justification: "one mechanism, fitted apart from the target".into(),
            },
            invariance_level: 0.01,
        }
    }

    #[allow(
        deprecated,
        reason = "the standing check uses the direct transport the compiled route calls"
    )]
    fn transported(shift: f64) -> TypedTransportedComposition {
        let ctx = ExecutionContext::for_tests(1);
        let source = fit_typed_mechanism(
            &spec(),
            &columns(11, 0.0),
            context("source"),
            provenance("source"),
            None,
            &ctx,
        )
        .unwrap();
        let target = refit_typed_mechanism_in_target(
            &source,
            &columns(12, shift),
            context("target"),
            provenance("target"),
            &ctx,
        )
        .unwrap();
        transport_typed_mechanisms(&request(source, vec![target]), &ctx).unwrap_or_else(|refusal| {
            assert_ne!(refusal.code(), "not_supported", "{refusal:?}");
            panic!("{refusal:?}");
        })
    }

    fn assert_no_acquired_trust_or_record(
        composition: &TypedTransportedComposition,
        standing: &super::super::composition_verification::ClaimStanding,
    ) {
        assert_eq!(standing.trust, TrustStanding::NotApplicable);
        assert_ne!(standing.trust, TrustStanding::Held);
        assert_eq!(standing.calibration, CalibrationDeclaration::PointOnly);
        assert_ne!(standing.calibration, CalibrationDeclaration::Required);
        assert_eq!(composition.receipt().support, "extrapolative");
        assert_eq!(composition.receipt().inference, "point_only");
        let node = composition.composition_node("typed");
        assert_eq!(node.standing(), standing.clone());
        assert!(node.assumptions.iter().any(|premise| premise == "support_label:extrapolative"));
        let record = SemanticDigest::from_bytes([9; 32]);
        let sibling = super::super::composition_verification::CompositionNode::new(
            "sibling",
            NodeKind::CohortSource,
            SemanticDigest::from_bytes([8; 32]),
        )
        .with_coordinate(record)
        .with_calibration(CalibrationDeclaration::Held { record, coordinate: record })
        .with_trust(TrustStanding::Held);
        let mut graph = CompositionGraph::new();
        graph.add_node(node).unwrap();
        graph.add_node(sibling).unwrap();
        let verified =
            CompositionVerification::verify(None, &graph, &BTreeMap::new(), None).unwrap();
        let claim = verified.classify("typed").unwrap();
        assert_eq!(claim.calibration.state, CalibrationState::NotApplicable);
        assert_ne!(claim.calibration.state, CalibrationState::Held);
        assert_ne!(claim.calibration.state, CalibrationState::Inherited);
        let neighbor = verified.classify("sibling").unwrap();
        assert_eq!(neighbor.calibration.state, CalibrationState::Held);
        assert_eq!(neighbor.class, Revalidation::StillValid);
        if matches!(standing.support, SupportStanding::Supported) {
            assert_eq!(claim.class, Revalidation::StillValid);
        } else {
            assert_eq!(claim.class, Revalidation::Withdrawn);
        }
    }

    #[test]
    #[allow(deprecated, reason = "restoration re-derives through the direct transport")]
    fn site_a_typed_transport_states_no_trust_no_record_and_its_own_label() {
        let live_standing = typed_transport_standing(true);
        let restored_standing = typed_transport_standing(false);
        assert_eq!(live_standing, expected_standing(true));
        assert_eq!(restored_standing, expected_standing(false));
        if publication_admits_the_unit() {
            assert_ne!(restored_standing.support, SupportStanding::Supported);
            assert_ne!(restored_standing.support, live_standing.support);
        } else {
            assert_eq!(restored_standing, live_standing);
            assert_ne!(live_standing.support, SupportStanding::Supported);
        }
        let ctx = ExecutionContext::for_tests(1);
        let source = fit_typed_mechanism(
            &spec(),
            &columns(11, 0.0),
            context("source"),
            provenance("source"),
            None,
            &ctx,
        )
        .unwrap();
        let missing = transport_typed_mechanisms(&request(source.clone(), vec![]), &ctx);
        match missing {
            Err(refusal) if refusal.code() == "not_supported" && !cfg!(feature = "development") => {
                return;
            }
            Err(refusal) => {
                assert_eq!(refusal.details(), vec![DETAIL_SHIFTED_WITHOUT_TARGET_EVIDENCE]);
            }
            Ok(_) => panic!("a shifted mechanism with no target fit issued a standing"),
        }

        let live = transported(0.0);
        let standing = live.claim_standing();
        assert_eq!(standing, expected_standing(true));
        assert_no_acquired_trust_or_record(&live, &standing);

        let target = refit_typed_mechanism_in_target(
            &source,
            &columns(12, 0.0),
            context("target"),
            provenance("target"),
            &ctx,
        )
        .unwrap();
        let replayed =
            verify_typed_transport(&request(source, vec![target]), &live.identity_hex(), &ctx)
                .unwrap();
        let restored = replayed.claim_standing();
        assert_eq!(restored, expected_standing(false));
        assert!(matches!(
            &restored.support,
            SupportStanding::Unsupported { coordinates } if coordinates == &[UNIT.to_owned()]
        ));
        assert_no_acquired_trust_or_record(&replayed, &restored);
        if matches!(standing.support, SupportStanding::Supported) {
            assert_ne!(restored.support, SupportStanding::Supported);
        }

        let moved = transported(0.4);
        let moved_standing = moved.claim_standing();
        assert_eq!(moved_standing, expected_standing(true));
        assert_ne!(moved.identity_hex(), live.identity_hex());
        assert_eq!(moved_standing.calibration, standing.calibration);
        assert_eq!(moved_standing.trust, standing.trust);
    }
}

// --- canonical identity of the declared inputs ----------------------------------------------

use crate::analysis::supplied_identity::{Canonical, Declaration, Wire, variant};
use antecedent_core::CanonicalWriter;
use antecedent_model::compose::{ContextCoordinate, MechanismOrigin};

/// A mechanism specification: its variable, parents in the order the mean reads them, the mean
/// form (an expression by its serde wire) and the response family by its stable name.
struct SpecIdentity<'a>(&'a MechanismSpec);

impl Canonical for SpecIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let spec = self.0;
        out.text(&spec.variable).texts(&spec.parents);
        match &spec.mean {
            MeanSpec::Polynomial { degree, interactions } => {
                variant(out, "polynomial").word(u64::from(*degree)).word(u64::from(*interactions));
            }
            MeanSpec::Expression { expression, start } => {
                variant(out, "expression");
                Wire(expression).encode(out);
                out.reals(start);
            }
        }
        out.text(spec.family.as_str());
    }
}

/// A population and regime.
struct ContextIdentity<'a>(&'a MechanismContext);

impl Canonical for ContextIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.0.population).text(&self.0.regime);
    }
}

/// Where a mechanism came from and the evidence it was estimated from.
struct ProvenanceIdentity<'a>(&'a MechanismProvenance);

impl Canonical for ProvenanceIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let origin = match self.0.origin {
            MechanismOrigin::Fitted => "fitted",
            MechanismOrigin::ExternalBinding => "external_binding",
            MechanismOrigin::Declared => "declared",
        };
        out.text(origin).text(&self.0.artifact_id).text(&self.0.evidence_id);
    }
}

/// A fitted mechanism: its specification, context, provenance, row count, parameters, standardizing
/// scales and parameter covariance.
struct FittedIdentity<'a>(&'a FittedMechanism);

impl Canonical for FittedIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let fit = self.0;
        SpecIdentity(fit.spec()).encode(out);
        ContextIdentity(fit.context()).encode(out);
        ProvenanceIdentity(fit.provenance()).encode(out);
        out.word(fit.n_obs() as u64)
            .reals(fit.parameters())
            .word(fit.mean_dimension() as u64)
            .reals(fit.covariance());
        fit.scaling().encode(out);
    }
}

/// Named columns in name order, each by its values' bits.
struct ColumnsIdentity<'a>(&'a BTreeMap<String, Vec<f64>>);

impl Canonical for ColumnsIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.len() as u64);
        for (name, values) in self.0 {
            out.text(name).reals(values);
        }
    }
}

/// A transport request: the target context, the selection diagram, the source and target fits
/// in order, the invariance declarations, the parameter dependence and the test level.
struct RequestIdentity<'a>(&'a TypedTransportRequest);

impl Canonical for RequestIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let request = self.0;
        ContextIdentity(&request.target).encode(out);
        let diagram = &request.diagram;
        out.text(&diagram.source_population)
            .text(&diagram.target_population)
            .word(diagram.selection_nodes.len() as u64);
        for node in &diagram.selection_nodes {
            out.text(&node.name).texts(&node.points_into);
        }
        let source: Vec<FittedIdentity<'_>> =
            request.source_mechanisms.iter().map(FittedIdentity).collect();
        let target: Vec<FittedIdentity<'_>> =
            request.target_mechanisms.iter().map(FittedIdentity).collect();
        source.encode(out);
        target.encode(out);
        out.word(request.invariances.len() as u64);
        for invariance in &request.invariances {
            let coordinate = match invariance.coordinate {
                ContextCoordinate::Population => "population",
                ContextCoordinate::Regime => "regime",
            };
            out.text(&invariance.variable)
                .text(coordinate)
                .text(&invariance.source)
                .text(&invariance.target)
                .text(&invariance.assumption_id);
        }
        match &request.dependence {
            ParameterDependence::Unknown => {
                variant(out, "unknown");
            }
            ParameterDependence::IndependentByDesign { justification } => {
                variant(out, "independent_by_design").text(justification);
            }
            ParameterDependence::Joint { variables, covariance } => {
                variant(out, "joint").texts(variables).reals(covariance);
            }
            ParameterDependence::CrossCovariance { blocks } => {
                variant(out, "cross_covariance").word(blocks.len() as u64);
                for block in blocks {
                    out.text(&block.first).text(&block.second).reals(&block.values);
                }
            }
        }
        out.real(request.invariance_level);
    }
}

/// A mean contrast: the outcome and every arm's weight and interventions in order.
struct ContrastIdentity<'a>(&'a MeanContrast);

impl Canonical for ContrastIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.0.outcome).word(self.0.arms.len() as u64);
        for arm in &self.0.arms {
            out.real(arm.weight).word(arm.interventions.len() as u64);
            for (variable, value) in &arm.interventions {
                out.text(variable).real(*value);
            }
        }
    }
}

/// The question of a fit: the specification, the columns, the context and provenance and the
/// fit whose design it reuses.
fn fit_question(
    tag: &str,
    spec: &MechanismSpec,
    columns: &BTreeMap<String, Vec<f64>>,
    context: &MechanismContext,
    provenance: &MechanismProvenance,
    design_from: Option<&FittedMechanism>,
) -> [u8; 32] {
    let design_from = design_from.map(FittedIdentity);
    let mut declaration = Declaration::new(tag);
    declaration
        .field("spec", &SpecIdentity(spec))
        .field("columns", &ColumnsIdentity(columns))
        .field("context", &ContextIdentity(context))
        .field("provenance", &ProvenanceIdentity(provenance))
        .field("design_from", &design_from);
    declaration.finish()
}

/// The question of a refit: the source fit, the target columns, the context and provenance.
fn refit_question(
    tag: &str,
    source: &FittedMechanism,
    columns: &BTreeMap<String, Vec<f64>>,
    context: &MechanismContext,
    provenance: &MechanismProvenance,
) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration
        .field("source", &FittedIdentity(source))
        .field("columns", &ColumnsIdentity(columns))
        .field("context", &ContextIdentity(context))
        .field("provenance", &ProvenanceIdentity(provenance));
    declaration.finish()
}

/// The question of a transport: the whole request.
fn transport_question(tag: &str, request: &TypedTransportRequest) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration.field("request", &RequestIdentity(request));
    declaration.finish()
}

/// The question of a contrast read: the composition's identity, the contrast, the draw count,
/// the interval level when one is read and the compiled entry's name when it has one.
fn contrast_question(
    tag: &str,
    composition: &str,
    contrast: &MeanContrast,
    draws: usize,
    level: Option<f64>,
    entry: Option<&str>,
) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration
        .field("composition", composition)
        .field("contrast", &ContrastIdentity(contrast))
        .field("draws", &draws)
        .field("level", &level)
        .field("entry", &entry);
    declaration.finish()
}

// --- compiled routes ------------------------------------------------------------------------

use crate::analysis::supplied_terminal::{
    Reading, TerminalError, TerminalSpec, admit_compile, compiled_terminal, lower,
};
use crate::error::CausalError;
use crate::planner::lowered::{Composition, EvidenceRole, FunctionalKind, ProgramCell};

compiled_terminal! {
    /// A compiled fit of one typed mechanism from one population's retained data.
    #[derive(Clone, Debug)]
    CompiledTypedMechanismFit {
        spec: MechanismSpec,
        columns: BTreeMap<String, Vec<f64>>,
        context: MechanismContext,
        provenance: MechanismProvenance,
        design_from: Option<FittedMechanism>,
    }
}

/// Compile the fit of the typed mechanism `spec` on `columns`, on the design of `design_from`
/// when one is given.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch.
pub fn compile_typed_mechanism_fit(
    spec: MechanismSpec,
    columns: BTreeMap<String, Vec<f64>>,
    context: MechanismContext,
    provenance: MechanismProvenance,
    design_from: Option<FittedMechanism>,
    ctx: &ExecutionContext,
) -> Result<CompiledTypedMechanismFit, CausalError> {
    admit_compile(ctx)?;
    let question = fit_question(
        "antecedent.typed_mechanism.fit.v2",
        &spec,
        &columns,
        &context,
        &provenance,
        design_from.as_ref(),
    );
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::TypedMechanismFit,
        plan_id: "transport.typed_mechanism_fit.v1",
        functional: FunctionalKind::InterventionalDistribution,
        graph_class: "declared_mechanism",
        question,
        evaluator: "typed_mechanism_transport::fit_mechanism_polled",
        reading: Reading::Sampling,
        role: EvidenceRole::ChainSource,
        composition: Composition::Single,
        decision: None,
        claim: None,
    })?;
    Ok(CompiledTypedMechanismFit { lowered, spec, columns, context, provenance, design_from })
}

impl CompiledTypedMechanismFit {
    /// Fit the mechanism.
    ///
    /// # Errors
    /// The fit's own refusals, or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<FittedMechanism, TerminalError<MechanismCompositionRefusal>> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(
            fit_mechanism_polled(
                &self.spec,
                &self.columns,
                self.context.clone(),
                self.provenance.clone(),
                self.design_from.as_ref(),
                &|| scoped.cancellation.is_cancelled(),
            )
            .map_err(|e| TerminalError::Kernel(fit_error(&e))),
        )
    }
}

compiled_terminal! {
    /// A compiled refit of a source mechanism's specification on target data, on the source's
    /// design.
    #[derive(Clone, Debug)]
    CompiledTypedMechanismRefit {
        source: FittedMechanism,
        columns: BTreeMap<String, Vec<f64>>,
        context: MechanismContext,
        provenance: MechanismProvenance,
    }
}

/// Compile the refit of `source`'s specification on the target `columns`.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch.
pub fn compile_typed_mechanism_refit(
    source: FittedMechanism,
    columns: BTreeMap<String, Vec<f64>>,
    context: MechanismContext,
    provenance: MechanismProvenance,
    ctx: &ExecutionContext,
) -> Result<CompiledTypedMechanismRefit, CausalError> {
    admit_compile(ctx)?;
    let question = refit_question(
        "antecedent.typed_mechanism.refit.v2",
        &source,
        &columns,
        &context,
        &provenance,
    );
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::TypedMechanismRefit,
        plan_id: "transport.typed_mechanism_refit.v1",
        functional: FunctionalKind::InterventionalDistribution,
        graph_class: "declared_mechanism",
        question,
        evaluator: "typed_mechanism_transport::refit_in_target_polled",
        reading: Reading::Sampling,
        role: EvidenceRole::ChainSource,
        composition: Composition::Single,
        decision: None,
        claim: None,
    })?;
    Ok(CompiledTypedMechanismRefit { lowered, source, columns, context, provenance })
}

impl CompiledTypedMechanismRefit {
    /// Refit the mechanism in the target.
    ///
    /// # Errors
    /// The fit's own refusals, or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<FittedMechanism, TerminalError<MechanismCompositionRefusal>> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(
            refit_in_target_polled(
                &self.source,
                &self.columns,
                self.context.clone(),
                self.provenance.clone(),
                &|| scoped.cancellation.is_cancelled(),
            )
            .map_err(|e| TerminalError::Kernel(fit_error(&e))),
        )
    }
}

compiled_terminal! {
    /// A compiled transport of typed mechanisms under a selection diagram.
    #[derive(Clone, Debug)]
    CompiledTypedMechanismTransport {
        request: TypedTransportRequest,
    }
}

/// Compile the transport `request`: invariant mechanisms carried from the source, target refits
/// for shifted ones.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch.
pub fn compile_typed_mechanism_transport(
    request: TypedTransportRequest,
    ctx: &ExecutionContext,
) -> Result<CompiledTypedMechanismTransport, CausalError> {
    admit_compile(ctx)?;
    let question = transport_question("antecedent.typed_mechanism.transport.v2", &request);
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::TypedMechanismTransport,
        plan_id: "transport.typed_mechanism_composition.v1",
        functional: FunctionalKind::InterventionalDistribution,
        graph_class: "selection_diagram",
        question,
        evaluator: "typed_mechanism_transport::transport_typed",
        reading: Reading::Exact,
        role: EvidenceRole::ChainSource,
        composition: Composition::Single,
        decision: None,
        claim: None,
    })?;
    Ok(CompiledTypedMechanismTransport { lowered, request })
}

impl CompiledTypedMechanismTransport {
    /// Transport the mechanisms.
    ///
    /// # Errors
    /// Every unmet premise of the transport, or the compiler's refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<TypedTransportedComposition, TerminalError<MechanismCompositionRefusal>> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(
            rebuild_typed_transport(&self.request, &scoped, true).map_err(TerminalError::Kernel),
        )
    }
}

compiled_terminal! {
    /// A compiled transported mean contrast of a typed-mechanism composition: its point, its
    /// first-order parameter uncertainty or its first-order interval, each its own family.
    #[derive(Clone, Debug)]
    CompiledTypedContrast {
        composition: TypedTransportedComposition,
        contrast: MeanContrast,
        draws: usize,
        level: Option<f64>,
    }
}

impl TypedTransportedComposition {
    /// Compile `sum_k weight_k * E[outcome | do(arm_k)]` by Monte Carlo over `draws` paired
    /// units.
    ///
    /// # Errors
    /// `public_builder_reentry` inside a lowered dispatch.
    pub fn compile_contrast(
        &self,
        contrast: MeanContrast,
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<CompiledTypedContrast, CausalError> {
        admit_compile(ctx)?;
        let question = contrast_question(
            "antecedent.typed_mechanism.contrast.v2",
            &self.identity_hex(),
            &contrast,
            draws,
            None,
            Some("TypedTransportContrast"),
        );
        let lowered = lower(TerminalSpec {
            cell: ProgramCell::TypedTransportContrast,
            plan_id: "transport.typed_mechanism_point.v1",
            functional: FunctionalKind::InterventionalDistribution,
            graph_class: "selection_diagram",
            question,
            evaluator: "TransportedTypedModel::mean_contrast",
            reading: Reading::MonteCarlo,
            role: EvidenceRole::ChainSource,
            composition: Composition::Single,
            decision: None,
            claim: None,
        })?;
        Ok(CompiledTypedContrast {
            lowered,
            composition: self.clone(),
            contrast,
            draws,
            level: None,
        })
    }

    /// Compile the first-order parameter uncertainty of a contrast.
    ///
    /// # Errors
    /// `public_builder_reentry` inside a lowered dispatch.
    pub fn compile_contrast_uncertainty(
        &self,
        contrast: MeanContrast,
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<CompiledTypedContrast, CausalError> {
        admit_compile(ctx)?;
        let question = contrast_question(
            "antecedent.typed_mechanism.contrast.v2",
            &self.identity_hex(),
            &contrast,
            draws,
            None,
            Some("TypedTransportUncertainty"),
        );
        let lowered = lower(TerminalSpec {
            cell: ProgramCell::TypedTransportUncertainty,
            plan_id: "transport.typed_mechanism_uncertainty.v1",
            functional: FunctionalKind::InterventionalDistribution,
            graph_class: "selection_diagram",
            question,
            evaluator: "TransportedTypedModel::mean_contrast_uncertainty",
            reading: Reading::Sampling,
            role: EvidenceRole::ChainSource,
            composition: Composition::Single,
            decision: None,
            claim: None,
        })?;
        Ok(CompiledTypedContrast {
            lowered,
            composition: self.clone(),
            contrast,
            draws,
            level: None,
        })
    }

    /// Compile the first-order interval of a contrast at `level`.
    ///
    /// # Errors
    /// `public_builder_reentry` inside a lowered dispatch.
    pub fn compile_interval(
        &self,
        contrast: MeanContrast,
        draws: usize,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<CompiledTypedContrast, CausalError> {
        admit_compile(ctx)?;
        let question = contrast_question(
            "antecedent.typed_mechanism.contrast.v2",
            &self.identity_hex(),
            &contrast,
            draws,
            Some(level),
            Some("TypedTransportInterval"),
        );
        let lowered = lower(TerminalSpec {
            cell: ProgramCell::TypedTransportInterval,
            plan_id: "transport.typed_mechanism_interval.v1",
            functional: FunctionalKind::InterventionalDistribution,
            graph_class: "selection_diagram",
            question,
            evaluator: "FirstOrderInterval::wald",
            reading: Reading::Sampling,
            role: EvidenceRole::ChainSource,
            composition: Composition::Single,
            decision: None,
            claim: None,
        })?;
        Ok(CompiledTypedContrast {
            lowered,
            composition: self.clone(),
            contrast,
            draws,
            level: Some(level),
        })
    }
}

/// Refuse a reading the program was not compiled for.
fn wrong_reading(asked: &'static str) -> CausalError {
    CausalError::Compile {
        message: format!(
            "{}invalid_argument: typed_mechanism_transport: the program was compiled for another \
             reading than {asked}",
            crate::error::REASON_PREFIX
        ),
    }
}

impl CompiledTypedContrast {
    /// The point of the contrast, for a program compiled by
    /// [`TypedTransportedComposition::compile_contrast`].
    ///
    /// # Errors
    /// The contrast's own refusals, a program compiled for another reading, or the compiler's
    /// refusal.
    pub fn point(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<ContrastEstimate, TerminalError<MechanismCompositionRefusal>> {
        if self.lowered.route() != ProgramCell::TypedTransportContrast.as_str() {
            return Err(TerminalError::Refused(wrong_reading("a point")));
        }
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(
            self.composition
                .inner
                .mean_contrast(&self.contrast, self.draws, &scoped)
                .map_err(|e| TerminalError::Kernel(model_error(e))),
        )
    }

    /// The first-order parameter uncertainty of the contrast, for a program compiled by
    /// [`TypedTransportedComposition::compile_contrast_uncertainty`].
    ///
    /// # Errors
    /// As [`Self::point`].
    pub fn uncertainty(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<TypedFunctionalUncertainty, TerminalError<MechanismCompositionRefusal>> {
        if self.lowered.route() != ProgramCell::TypedTransportUncertainty.as_str() {
            return Err(TerminalError::Refused(wrong_reading("an uncertainty")));
        }
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(
            self.composition
                .inner
                .mean_contrast_uncertainty(&self.contrast, self.draws, &scoped)
                .map_err(|e| TerminalError::Kernel(model_error(e))),
        )
    }

    /// The first-order interval of the contrast, for a program compiled by
    /// [`TypedTransportedComposition::compile_interval`].
    ///
    /// # Errors
    /// As [`Self::point`], and a level outside `(0, 1)`.
    pub fn interval(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<
        super::mechanism_composition::FirstOrderInterval,
        TerminalError<MechanismCompositionRefusal>,
    > {
        let (true, Some(level)) =
            (self.lowered.route() == ProgramCell::TypedTransportInterval.as_str(), self.level)
        else {
            return Err(TerminalError::Refused(wrong_reading("an interval")));
        };
        let (scoped, publication) = self.enter(ctx)?;
        let uncertainty = self
            .composition
            .inner
            .mean_contrast_uncertainty(&self.contrast, self.draws, &scoped)
            .map_err(|e| TerminalError::Kernel(model_error(e)))?;
        let interval = super::mechanism_composition::FirstOrderInterval::wald(
            uncertainty.estimate.value,
            uncertainty.variance,
            level,
        )
        .map_err(TerminalError::Kernel)?;
        publication.finish(Ok(interval))
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn context(regime: &str) -> MechanismContext {
        MechanismContext { population: "pop".to_owned(), regime: regime.to_owned() }
    }

    fn provenance(evidence: &str) -> MechanismProvenance {
        MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: "artifact".to_owned(),
            evidence_id: evidence.to_owned(),
        }
    }

    fn spec(degree: u8) -> MechanismSpec {
        MechanismSpec {
            variable: "y".to_owned(),
            parents: vec!["x".to_owned()],
            mean: MeanSpec::Polynomial { degree, interactions: false },
            family: ResponseFamily::Gaussian,
        }
    }

    fn columns(value: f64) -> BTreeMap<String, Vec<f64>> {
        BTreeMap::from([("x".to_owned(), vec![0.0, 1.0]), ("y".to_owned(), vec![value, 2.0])])
    }

    fn contrast(weight: f64) -> MeanContrast {
        MeanContrast {
            outcome: "y".to_owned(),
            arms: vec![antecedent_model::compose::ContrastArm {
                weight,
                interventions: vec![("x".to_owned(), 1.0)],
            }],
        }
    }

    #[test]
    fn compiled_typed_fit_runs_family_and_support_controls() {
        let ctx = ExecutionContext::for_tests(1);
        let compile = |family, degree, observations: Vec<f64>| {
            let declaration = MechanismSpec {
                variable: "y".into(),
                parents: vec![],
                mean: MeanSpec::Polynomial { degree, interactions: false },
                family,
            };
            compile_typed_mechanism_fit(
                declaration,
                BTreeMap::from([("y".into(), observations)]),
                context("r"),
                provenance("e"),
                None,
                &ctx,
            )
            .unwrap()
        };
        let mut keys = Vec::new();
        for successes in [5_usize, 15] {
            let mut rows = vec![0.0; 20];
            rows[..successes].fill(1.0);
            let compiled = compile(ResponseFamily::Bernoulli, 1, rows.clone());
            let fitted = compiled.execute(&ctx).unwrap();
            let count = f64::from(u32::try_from(successes).unwrap());
            let expected = (count / (20.0 - count)).ln();
            assert!((fitted.parameters()[0] - expected).abs() < 1e-6);
            keys.push((successes, compiled.identity()));
            let gaussian = compile(ResponseFamily::Gaussian, 1, rows);
            let fitted = gaussian.execute(&ctx).unwrap();
            assert!((fitted.parameters()[0] - count / 20.0).abs() < 1e-10);
            assert_ne!(compiled.identity(), gaussian.identity());
        }
        assert_ne!(keys[0].1, keys[1].1);
        for (degree, rows, expected_message) in [
            (1, vec![0.0, 1.0, 0.5, 1.0], "values must be 0 or 1"),
            (0, vec![0.0, 1.0, 0.0, 1.0], "a polynomial mean has degree at least 1"),
        ] {
            let compiled = compile(ResponseFamily::Bernoulli, degree, rows);
            let Err(TerminalError::Kernel(refusal)) = compiled.execute(&ctx) else {
                panic!("expected a typed fitting refusal");
            };
            assert_eq!(refusal.code(), "mechanism_composition_incoherent");
            assert!(refusal.to_string().contains(expected_message));
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn compiled_fit_preserves_parent_order_and_column_associations() {
        let ctx = ExecutionContext::for_tests(1);
        // x and w are centered orthogonal ±1 columns; z=x+w. The residual is ±0.1,
        // orthogonal to both, so y=2+3x-4z+residual and RSS=0.08 exactly in real arithmetic.
        let x = [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0];
        let w = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0];
        let z: Vec<f64> = x.iter().zip(w).map(|(&a, b)| a + b).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&z)
            .enumerate()
            .map(|(i, (&a, &b))| 2.0 + 3.0 * a - 4.0 * b + if i < 4 { 0.1 } else { -0.1 })
            .collect();
        let root_two = 2.0_f64.sqrt();
        let sigma2: f64 = 0.08 / 5.0;
        let mut identities = Vec::new();
        let mut fitted_identities = Vec::new();
        for reverse in [false, true] {
            for reassigned in [false, true] {
                let mut declaration = spec(1);
                declaration.parents = if reverse {
                    vec!["z".into(), "x".into()]
                } else {
                    vec!["x".into(), "z".into()]
                };
                let (x_data, z_data) =
                    if reassigned { (z.clone(), x.to_vec()) } else { (x.to_vec(), z.clone()) };
                let data = BTreeMap::from([
                    ("x".into(), x_data),
                    ("z".into(), z_data),
                    ("y".into(), y.clone()),
                ]);
                let compiled = compile_typed_mechanism_fit(
                    declaration.clone(),
                    data,
                    context("r"),
                    provenance("e"),
                    None,
                    &ctx,
                )
                .unwrap();
                let fitted = compiled.execute(&ctx).unwrap();
                assert_eq!(fitted.spec().parents, declaration.parents, "typed_fit_parent_roles");
                assert_eq!(fitted.mean_dimension(), 3);
                assert_eq!(fitted.parameters().len(), 4);
                let (x_slope, z_slope, x_scale, z_scale) = if reassigned {
                    (-4.0 * root_two, 3.0, root_two, 1.0)
                } else {
                    (3.0, -4.0 * root_two, 1.0, root_two)
                };
                let (first_slope, second_slope, first_scale, second_scale) = if reverse {
                    (z_slope, x_slope, z_scale, x_scale)
                } else {
                    (x_slope, z_slope, x_scale, z_scale)
                };
                for (actual, expected) in fitted.parameters().iter().zip([
                    2.0,
                    first_slope,
                    second_slope,
                    0.5 * sigma2.ln(),
                ]) {
                    assert!(
                        (actual - expected).abs() < 1e-6,
                        "typed_fit_parent_coefficient: {actual} vs {expected}"
                    );
                }
                assert_eq!(fitted.scaling().len(), 2);
                for ((center, scale), expected) in
                    fitted.scaling().iter().zip([first_scale, second_scale])
                {
                    assert!(
                        center.abs() < 1e-12 && (scale - expected).abs() < 1e-12,
                        "typed_fit_parent_scaling"
                    );
                }
                // The standardized parent correlation is 1/sqrt(2). The inverse information
                // has slope diagonal 1/4 and slope off-diagonal -1/(4 sqrt(2)).
                let expected = [
                    sigma2 / 8.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    sigma2 / 4.0,
                    -sigma2 / (4.0 * root_two),
                    0.0,
                    0.0,
                    -sigma2 / (4.0 * root_two),
                    sigma2 / 4.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.1,
                ];
                assert_eq!(fitted.covariance().len(), expected.len());
                for (actual, expected) in fitted.covariance().iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() < 1e-8,
                        "typed_fit_parent_covariance: {actual} vs {expected}"
                    );
                }
                // The same physical point x=1, z=2 has mean 2+3-8=-3 even if
                // the parent order or named source-column association changes.
                let (named_x, named_z) = if reassigned { (2.0, 1.0) } else { (1.0, 2.0) };
                let parents = if reverse { [named_z, named_x] } else { [named_x, named_z] };
                assert!(
                    (fitted.conditional_mean(&parents).unwrap() + 3.0).abs() < 1e-6,
                    "typed_fit_prediction_parent_roles"
                );
                let mut writer = CanonicalWriter::new("fitted_identity_review");
                FittedIdentity(&fitted).encode(&mut writer);
                fitted_identities.push(writer.finish());
                identities.push(compiled.identity());
            }
        }
        for i in 0..identities.len() {
            for j in i + 1..identities.len() {
                assert_ne!(identities[i], identities[j], "typed_fit_parent_question_identity");
                assert_ne!(
                    fitted_identities[i], fitted_identities[j],
                    "typed_fitted_parent_identity"
                );
            }
        }
    }

    #[test]
    fn compiled_spec_preserves_parent_positions_and_family() {
        use antecedent_model::mechanism_expr::MechanismExpression;
        let mut cases = Vec::new();
        for reverse in [false, true] {
            for degree in [1, 2] {
                for family in [ResponseFamily::Gaussian, ResponseFamily::Bernoulli] {
                    let mut s = spec(degree);
                    s.parents.push("z".into());
                    if reverse {
                        s.parents.reverse();
                    }
                    s.family = family;
                    let mut data = columns(0.5);
                    data.insert("z".into(), vec![2.0, 3.0]);
                    let compiled = compile_typed_mechanism_fit(
                        s,
                        data,
                        context("r"),
                        provenance("e"),
                        None,
                        &ExecutionContext::for_tests(1),
                    )
                    .unwrap();
                    cases.push(((reverse, degree, family), compiled.identity()));
                }
            }
        }
        for (left, a) in &cases {
            for (right, b) in &cases {
                assert_eq!(left == right, a == b, "typed_spec_parent_degree_family");
            }
        }
        let mut expressions = Vec::new();
        for variable in 0..2 {
            for reverse in [false, true] {
                let mut s = spec(1);
                s.parents.push("z".into());
                s.mean = MeanSpec::Expression {
                    expression: MechanismExpression::Variable { variable },
                    start: if reverse { vec![1.0, 0.0] } else { vec![0.0, 1.0] },
                };
                let mut data = columns(0.5);
                data.insert("z".into(), vec![2.0, 3.0]);
                let compiled = compile_typed_mechanism_fit(
                    s,
                    data,
                    context("r"),
                    provenance("e"),
                    None,
                    &ExecutionContext::for_tests(1),
                )
                .unwrap();
                expressions.push(((variable, reverse), compiled.identity()));
            }
        }
        for (left, a) in &expressions {
            for (right, b) in &expressions {
                assert_eq!(left == right, a == b, "typed_spec_expression_coordinate_start");
            }
        }
    }

    #[test]
    fn fa7_typed_transport_axes() {
        use antecedent_model::compose::{SelectionDiagramDeclaration, SelectionNodeDeclaration};
        let cases: Vec<_> = (0_u8..16).collect();
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&mask| {
                let mut rows = columns(0.5);
                if mask & 1 != 0 {
                    rows.get_mut("x").unwrap().reverse();
                }
                if mask & 2 != 0 {
                    rows.get_mut("y").unwrap().reverse();
                }
                if mask & 4 != 0 {
                    let a = rows.remove("x").unwrap();
                    let b = rows.insert("y".into(), a).unwrap();
                    rows.insert("x".into(), b);
                }
                if mask & 8 != 0 {
                    let a = rows.remove("x").unwrap();
                    rows.insert("z".into(), a);
                }
                Some(fit_question("test", &spec(1), &rows, &context("r"), &provenance("e"), None))
            },
        );
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&mask| {
                let mut c = contrast(1.0);
                c.arms[0].interventions.push(("z".into(), 2.0));
                c.arms.extend(contrast(-1.0).arms);
                if mask & 1 != 0 {
                    c.arms[0].interventions.reverse();
                }
                if mask & 2 != 0 {
                    c.arms[0].interventions[0].1 += 1.0;
                }
                if mask & 4 != 0 {
                    c.arms.reverse();
                }
                if mask & 8 != 0 {
                    c.arms[0].weight *= 2.0;
                }
                Some(contrast_question("test", "id", &c, 100, None, None))
            },
        );
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&mask| {
                let mut nodes = vec![
                    SelectionNodeDeclaration {
                        name: "A".into(),
                        points_into: vec!["x".into(), "y".into()],
                    },
                    SelectionNodeDeclaration { name: "B".into(), points_into: vec!["z".into()] },
                ];
                if mask & 1 != 0 {
                    nodes[0].points_into.reverse();
                }
                if mask & 2 != 0 {
                    nodes.reverse();
                }
                let mut vars = vec!["x".to_owned(), "y".to_owned()];
                if mask & 4 != 0 {
                    vars.reverse();
                }
                let mut covariance = vec![1.0, 0.0, 0.0, 2.0];
                if mask & 8 != 0 {
                    covariance.reverse();
                }
                let request = TypedTransportRequest {
                    target: context("r"),
                    diagram: SelectionDiagramDeclaration {
                        source_population: "s".into(),
                        target_population: "pop".into(),
                        selection_nodes: nodes,
                    },
                    source_mechanisms: vec![],
                    target_mechanisms: vec![],
                    invariances: vec![],
                    dependence: ParameterDependence::Joint { variables: vars, covariance },
                    invariance_level: 0.05,
                };
                Some(transport_question("test", &request))
            },
        );
    }

    #[test]
    fn the_fit_question_reads_every_input() {
        let tag = "antecedent.typed_mechanism.fit.v2";
        let base =
            fit_question(tag, &spec(1), &columns(0.5), &context("r"), &provenance("e"), None);
        assert_eq!(
            base,
            fit_question(tag, &spec(1), &columns(0.5), &context("r"), &provenance("e"), None)
        );
        assert_ne!(
            base,
            fit_question(tag, &spec(2), &columns(0.5), &context("r"), &provenance("e"), None)
        );
        assert_ne!(
            base,
            fit_question(tag, &spec(1), &columns(0.75), &context("r"), &provenance("e"), None)
        );
        assert_ne!(
            base,
            fit_question(tag, &spec(1), &columns(0.5), &context("s"), &provenance("e"), None)
        );
        assert_ne!(
            base,
            fit_question(tag, &spec(1), &columns(0.5), &context("r"), &provenance("f"), None)
        );
    }

    #[test]
    fn the_contrast_question_reads_every_input() {
        let tag = "antecedent.typed_mechanism.contrast.v2";
        let base = contrast_question(tag, "id", &contrast(1.0), 100, None, Some("point"));
        assert_eq!(base, contrast_question(tag, "id", &contrast(1.0), 100, None, Some("point")));
        assert_ne!(base, contrast_question(tag, "other", &contrast(1.0), 100, None, Some("point")));
        assert_ne!(base, contrast_question(tag, "id", &contrast(-1.0), 100, None, Some("point")));
        assert_ne!(base, contrast_question(tag, "id", &contrast(1.0), 101, None, Some("point")));
        assert_ne!(
            base,
            contrast_question(tag, "id", &contrast(1.0), 100, Some(0.9), Some("point"))
        );
        assert_ne!(base, contrast_question(tag, "id", &contrast(1.0), 100, None, Some("interval")));
    }
    #[test]
    fn fitted_identity_keeps_parent_parameters_scaling_and_covariance_axes() {
        let ctx = ExecutionContext::for_tests(1);
        let x: Vec<f64> = (0..80).map(|i| f64::from(i) / 20.0 - 2.0).collect();
        let z: Vec<f64> = (0..80).map(|i| f64::from((i * 7) % 17) / 8.0 - 1.0).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&z)
            .enumerate()
            .map(|(i, (x, z))| 1.0 + 2.0 * x - 0.75 * z + 0.1 * (i as f64).sin())
            .collect();
        let data = BTreeMap::from([("x".to_owned(), x), ("z".to_owned(), z), ("y".to_owned(), y)]);
        let fit = |parents: Vec<String>| {
            let spec = MechanismSpec {
                variable: "y".into(),
                parents,
                mean: MeanSpec::Polynomial { degree: 1, interactions: false },
                family: ResponseFamily::Gaussian,
            };
            compile_typed_mechanism_fit(
                spec,
                data.clone(),
                context("r"),
                provenance("e"),
                None,
                &ctx,
            )
            .unwrap()
            .execute(&ctx)
            .unwrap()
        };
        let left = fit(vec!["x".into(), "z".into()]);
        let right = fit(vec!["z".into(), "x".into()]);
        assert_eq!(left.mean_dimension(), 3);
        assert_eq!(right.mean_dimension(), 3);
        assert!(
            (left.parameters()[1] - right.parameters()[2]).abs() < 1e-6,
            "fit_x_parameter_role"
        );
        assert!(
            (left.parameters()[2] - right.parameters()[1]).abs() < 1e-6,
            "fit_z_parameter_role"
        );
        assert!((left.scaling()[0].0 - right.scaling()[1].0).abs() < 1e-12, "fit_x_center_role");
        assert!((left.scaling()[1].1 - right.scaling()[0].1).abs() < 1e-12, "fit_z_scale_role");
        let dimension = left.parameters().len();
        assert_eq!(right.parameters().len(), dimension);
        assert!(left.covariance()[dimension + 2].abs() > 1e-12, "fit_nonzero_cross_covariance");
        let permutation = [0, 2, 1, 3];
        assert_eq!(dimension, permutation.len());
        for i in 0..dimension {
            for j in 0..dimension {
                let a = left.covariance()[i * dimension + j];
                let b = right.covariance()[permutation[i] * dimension + permutation[j]];
                assert!((a - b).abs() < 1e-6, "fit_covariance_parameter_axes: {i},{j}");
            }
        }
        let digest = |fit: &FittedMechanism| {
            let mut writer = CanonicalWriter::new("fitted_identity_review");
            FittedIdentity(fit).encode(&mut writer);
            writer.finish()
        };
        assert_ne!(digest(&left), digest(&right), "fit_parent_order_identity");
        assert_eq!(
            digest(&left),
            digest(&fit(vec!["x".into(), "z".into()])),
            "fit_repeated_identity"
        );
    }
}
