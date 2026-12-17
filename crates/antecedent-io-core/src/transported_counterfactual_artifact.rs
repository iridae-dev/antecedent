//! Transported static path-specific counterfactual artifact
//! (`transported_counterfactual_v1`).
//!
//! A bounded, checksummed container with one CBOR section, `transported_counterfactual_meta`:
//! the version, feature marker and the point-only claim; the **request** (the additive-noise
//! structural equations with their covariate-dependent coefficients, the source covariate law,
//! the target covariate law, the selection diagram, the edge assignment of the contrast, the
//! declared premises and the supplied regime evidence); the **result** (the target contrast,
//! the source contrast, the per-unit contrast at every target support point and the derivation
//! with its checked and declared assumptions); and the identity digests (one per component and
//! one over the whole request, plus one over the result).
//!
//! A consumer trusts none of the stored numbers. It rebuilds the request, runs
//! [`evaluate_transported_path_specific`] again and refuses unless the target contrast, the
//! source contrast, every per-unit contrast and the derivation are bit-identical. The
//! recomputation also re-checks the declared premises, so an artifact whose premises were
//! relabelled false (or one whose selection diagram now points at a mediator or outcome
//! mechanism) is refused with the core's own `transported_counterfactual.*` refusal. The
//! identity digests are recomputed from the same inputs: a changed premise, law, coefficient,
//! selection or assignment is refused even when the artifact was resealed consistently,
//! provided the consumer passes the identity it retained.
//!
//! Artifacts hold successful results only. A refusal (including the two-model
//! non-recoverability witness of a selection on a mediator or outcome mechanism) is returned
//! by [`TransportedCounterfactualArtifact::seal`] and never stored.
//!
//! What this does **not** say: the claim is a point under the narrow class (covariate
//! selection, additive noise, shared noise laws, unit-level cross-world coupling); the
//! additive-noise, shared-noise-law, cross-world and source-fit premises are declared by the
//! caller, not checked; no interval is published; calibration is `not_measured`. Unknown major
//! versions refuse.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_core::canonical_order::TotalReal;
use antecedent_core::{CanonicalWriter, canonical_order};
use antecedent_counterfactual::transported_gate::{PopulationRole, RegimeFactorKey};
use antecedent_counterfactual::transported_path_specific::{
    AdditiveLinearScm, Affine, CovariateLaw, DeclaredAssumptions, EdgeAssignment, LinearMechanism,
    NonRecoverableWitness, PathSpecificQuery, PathSpecificSelectionDiagram, SelectionNode,
    TransportedPathSpecificInput, TransportedPathSpecificRefusal, TransportedPathSpecificResult,
    evaluate_transported_path_specific,
};
use serde::{Deserialize, Serialize};

/// The artifact major version this reader writes and accepts.
pub const TRANSPORTED_COUNTERFACTUAL_ARTIFACT_VERSION: u16 = 1;
/// The feature marker of the accepted format.
pub const TRANSPORTED_COUNTERFACTUAL_ARTIFACT_FEATURE: &str = "transported_counterfactual_v1";
/// The only claim of this route.
pub const TRANSPORTED_COUNTERFACTUAL_INFERENCE_CLAIM: &str = "point_only";
/// The default most bytes an artifact may occupy when it is consumed without an execution
/// context; a caller with a context consumes through
/// [`TransportedCounterfactualArtifact::from_bytes_in`], which takes the ceiling from the
/// context. Export applies no fixed ceiling.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const MAX_TRANSPORTED_COUNTERFACTUAL_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
/// Most mechanism nodes a model may declare.
pub const MAX_MECHANISMS: usize = 256;
/// Most support points either covariate law may declare.
pub const MAX_SUPPORT_POINTS: usize = 65_536;
/// Most selection nodes, evidence factors or assignment children a request may declare.
pub const MAX_DECLARATIONS: usize = 256;

/// Intake bounds for a transported counterfactual artifact. The defaults are
/// the ambient memory limit, [`MAX_MECHANISMS`],
/// [`MAX_SUPPORT_POINTS`] and [`MAX_DECLARATIONS`]; there is no covariate-count cap, as the
/// number of covariates is bounded by the byte bound and the support points. A consumer with
/// a larger budget passes its own to [`TransportedCounterfactualArtifact::seal_within`] and
/// [`TransportedCounterfactualArtifact::from_bytes_with_limits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportedCounterfactualLimits {
    /// Most container bytes.
    pub max_bytes: usize,
    /// Most mechanism nodes a model may declare.
    pub max_mechanisms: usize,
    /// Most support points either covariate law may declare.
    pub max_support_points: usize,
    /// Most selection nodes, evidence factors or assignment children a request may declare.
    pub max_declarations: usize,
}

impl Default for TransportedCounterfactualLimits {
    fn default() -> Self {
        Self {
            max_bytes: crate::artifact_admission::artifact_byte_ceiling_ambient(),
            max_mechanisms: MAX_MECHANISMS,
            max_support_points: MAX_SUPPORT_POINTS,
            max_declarations: MAX_DECLARATIONS,
        }
    }
}

const ARTIFACT_KIND: &str = crate::artifact_kinds::TRANSPORTED_COUNTERFACTUAL;
const META_SECTION: &str = "transported_counterfactual_meta";

/// The two-model non-recoverability witness of a selection on a sensitive mechanism.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NonRecoverableWitnessWire {
    /// The selected mechanism node.
    pub selected_node: String,
    /// The parent whose coefficient differs between the two target models.
    pub perturbed_parent: String,
    /// `None` when the constant part differs, else the covariate whose slope differs.
    pub perturbed_slope_covariate: Option<String>,
    /// The added amount.
    pub perturbation: f64,
    /// The source model, shared by both candidate worlds.
    pub source_model: ModelWire,
    /// The first target model (equal to the source model).
    pub target_model_a: ModelWire,
    /// The second target model.
    pub target_model_b: ModelWire,
    /// The source contrast, identical under both.
    pub source_contrast: f64,
    /// The target contrast under the first model.
    pub target_contrast_a: f64,
    /// The target contrast under the second model.
    pub target_contrast_b: f64,
}

/// The refusal a consumer or producer returns, in the shared structured shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportedCounterfactualRefusalWire {
    /// Registered reason code.
    pub code: String,
    /// Refusing stage.
    pub stage: String,
    /// Namespaced detail, `family.slot`.
    pub detail: String,
    /// Offending node, premise, point or factor, when there is one.
    pub offending: Option<String>,
    /// What the caller can change to proceed, when known.
    pub remedy: Option<String>,
    /// The impossibility witness, for a selection on a sensitive mechanism.
    pub witness: Option<NonRecoverableWitnessWire>,
    /// Regime factors (`source:<regime>` / `target:<regime>`) absent from the evidence.
    pub missing_factors: Vec<String>,
}

/// Historical Rust name for [`TransportedCounterfactualRefusalWire`].
///
/// CBOR and JSON field names are unchanged. The alias keeps existing imports compiling.
pub type RefusalWire = TransportedCounterfactualRefusalWire;

crate::sectioned_artifact_enum! {
    /// Why a transported counterfactual artifact was refused or could not be produced.
    #[derive(Clone, Debug, PartialEq)]
    TransportedCounterfactualArtifactError {
        noun: "transported counterfactual",
        identity: antecedent_core::reason_details::transported_counterfactual::ARTIFACT_CHANGED,
        variants {
            /// A stored contrast, per-unit contrast or derivation differs from the recomputed one.
            ResultMismatch(&'static str),
            /// The core evaluator refused.
            Refused(Box<RefusalWire>),
        }
        display(f) {
            Self::ResultMismatch(what) => {
                write!(f, "stored transported counterfactual does not replay: {what}")
            }
            Self::Refused(wire) => {
                write!(f, "transported counterfactual refused: {}", wire.detail)
            }
        }
    }
}

impl TransportedCounterfactualArtifactError {
    /// The structured refusal this error carries, for a core refusal and a changed identity.
    #[must_use]
    pub fn refusal(&self) -> Option<RefusalWire> {
        match self {
            Self::Refused(wire) => Some((**wire).clone()),
            Self::IdentityMismatch { field } => Some(TransportedCounterfactualRefusalWire {
                code: antecedent_core::reason_code!("route_not_supported").to_owned(),
                stage: "consume".to_owned(),
                detail:
                    antecedent_core::reason_details::transported_counterfactual::ARTIFACT_CHANGED
                        .to_owned(),
                offending: Some((*field).to_owned()),
                remedy: Some(
                    "consume the artifact the producer exported, or retain the identity of the \
                     inputs you intend"
                        .to_owned(),
                ),
                witness: None,
                missing_factors: Vec::new(),
            }),
            _ => None,
        }
    }
}

type Failure = TransportedCounterfactualArtifactError;

fn invalid(detail: &str, offending: &str) -> Failure {
    Failure::Refused(Box::new(TransportedCounterfactualRefusalWire {
        code: antecedent_core::reason_code!("invalid_argument").to_owned(),
        stage: "identify".to_owned(),
        detail: detail.to_owned(),
        offending: Some(offending.to_owned()),
        remedy: None,
        witness: None,
        missing_factors: Vec::new(),
    }))
}

/// An affine function of the covariates on the wire.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AffineWire {
    /// Value at `z = 0`.
    pub constant: f64,
    /// Per-covariate slopes.
    pub covariate_slopes: Vec<(String, f64)>,
}

/// One mediator or outcome mechanism on the wire: `V = intercept(z) + sum coef_p(z) V_p + U`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportedCounterfactualMechanismWire {
    /// The node it generates.
    pub node: String,
    /// The covariate-dependent intercept.
    pub intercept: AffineWire,
    /// Parents with their covariate-dependent coefficients.
    pub parents: Vec<(String, AffineWire)>,
}

/// Historical Rust name for [`TransportedCounterfactualMechanismWire`].
///
/// CBOR and JSON field names are unchanged. The alias keeps existing imports compiling.
pub type MechanismWire = TransportedCounterfactualMechanismWire;

/// The additive-noise structural model on the wire.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelWire {
    /// The treatment `A`.
    pub treatment: String,
    /// Covariate names.
    pub covariates: Vec<String>,
    /// Mediator and outcome mechanisms.
    pub mechanisms: Vec<MechanismWire>,
}

/// One finite-support point of a covariate law.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SupportPointWire {
    /// Covariate values by name.
    pub values: Vec<(String, f64)>,
    /// Positive probability weight.
    pub weight: f64,
}

/// A finite-support covariate law on the wire.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LawWire {
    /// Support points with weights summing to one.
    pub points: Vec<SupportPointWire>,
}

/// A selection node on the wire.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionWire {
    /// The selection node's label.
    pub label: String,
    /// The variable it points to.
    pub target: String,
}

/// The edge assignment of the contrast on the wire: the added world feeds the treated value
/// along the `plus` children, the subtracted world along the `minus` children.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssignmentWire {
    /// The outcome node.
    pub outcome: String,
    /// The treated value `a1`.
    pub treated_value: f64,
    /// The control value `a0`.
    pub control_value: f64,
    /// Children of the treatment fed the treated value in the added world.
    pub plus: Vec<String>,
    /// Children of the treatment fed the treated value in the subtracted world.
    pub minus: Vec<String>,
}

/// The declared premises on the wire; each is a declaration, never a check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PremisesWire {
    /// Additive noise in the mediator and outcome mechanisms.
    pub additive_noise: bool,
    /// Same noise laws in both populations, independent of covariates.
    pub noise_laws_shared: bool,
    /// One exogenous draw per unit is fed to both worlds of the contrast.
    pub cross_world_independence: bool,
}

/// One supplied regime factor of the evidence.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceWire {
    /// `source` or `target`.
    pub role: String,
    /// Regime name.
    pub regime: String,
    /// Evidence label.
    pub label: String,
}

/// A complete transported path-specific counterfactual request.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportedCounterfactualRequestWire {
    /// The source structural fit.
    pub model: ModelWire,
    /// The source covariate law.
    pub source_law: LawWire,
    /// The target covariate law.
    pub target_law: LawWire,
    /// The selection diagram's selection nodes.
    pub selections: Vec<SelectionWire>,
    /// The contrast's edge assignment.
    pub assignment: AssignmentWire,
    /// The declared premises.
    pub premises: PremisesWire,
    /// The supplied source and target regime evidence.
    pub evidence: Vec<EvidenceWire>,
}

/// The target-law contribution of one support point on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitContrastWire {
    /// Covariate values by name.
    pub point: Vec<(String, f64)>,
    /// Its target weight.
    pub target_weight: f64,
    /// The unit-level contrast `G(z)`.
    pub contrast: f64,
}

/// What was checked and what was only declared.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DerivationWire {
    /// The theorem used.
    pub theorem: String,
    /// Premises checked from the supplied structure.
    pub checked: Vec<String>,
    /// Premises declared by the caller and not checkable here.
    pub declared: Vec<String>,
    /// `point_only`.
    pub claim: String,
}

/// The stored answer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportedCounterfactualResultWire {
    /// `sum_z P_T(z) G(z)`.
    pub target_contrast: f64,
    /// `sum_z P_S(z) G(z)`, the answer if the source law were mistaken for the target's.
    pub source_contrast: f64,
    /// `G` at every target support point, in canonical point order.
    pub unit_contrasts: Vec<UnitContrastWire>,
    /// What was checked and declared.
    pub derivation: DerivationWire,
}

/// Identity digests of one transported counterfactual: one per component of the request, one
/// over the whole request and one over the result (BLAKE3, length-prefixed canonical bytes).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportedCounterfactualIdentity {
    /// Structural equations: treatment, covariates and every coefficient.
    pub model_digest: String,
    /// Source covariate law.
    pub source_law_digest: String,
    /// Target covariate law.
    pub target_law_digest: String,
    /// Selection diagram.
    pub selection_digest: String,
    /// Edge assignment, outcome and treatment values.
    pub assignment_digest: String,
    /// Declared premises.
    pub premises_digest: String,
    /// Supplied regime evidence.
    pub evidence_digest: String,
    /// The whole canonical request.
    pub spec_id: String,
    /// The stored result.
    pub result_digest: String,
}

/// The CBOR metadata section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportedCounterfactualMeta {
    /// Major version.
    pub version: u16,
    /// Feature marker.
    pub feature: String,
    /// Always `point_only`.
    pub inference_claim: String,
    /// The canonical request.
    pub request: TransportedCounterfactualRequestWire,
    /// The stored answer.
    pub result: TransportedCounterfactualResultWire,
    /// Identity digests.
    pub identity: TransportedCounterfactualIdentity,
}

/// The full, self-describing report handed to host languages.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportedCounterfactualReportWire {
    /// Major version.
    pub version: u16,
    /// Feature marker.
    pub feature: String,
    /// Always `point_only`.
    pub inference_claim: String,
    /// The canonical request.
    pub request: TransportedCounterfactualRequestWire,
    /// The answer.
    pub result: TransportedCounterfactualResultWire,
    /// Identity digests.
    pub identity: TransportedCounterfactualIdentity,
}

// ---------------------------------------------------------------------------------------------
// Canonical form
// ---------------------------------------------------------------------------------------------

/// Named reals as a multiset in the order of name, then the IEEE total order of the value, so
/// every bit pattern is its own value and a repeat is kept.
fn named_reals(pairs: Vec<(String, f64)>) -> Vec<(String, f64)> {
    canonical_order::multiset(
        pairs.into_iter().map(|(name, value)| (name, TotalReal(value))).collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|(name, value)| (name, value.0))
    .collect()
}

/// An affine form as an ordered key: its constant, then its named slopes as a multiset.
type AffineKey = (TotalReal, Vec<(String, TotalReal)>);

fn affine_key(affine: &AffineWire) -> AffineKey {
    (
        TotalReal(affine.constant),
        canonical_order::multiset(
            affine.covariate_slopes.iter().map(|(n, v)| (n.clone(), TotalReal(*v))).collect(),
        ),
    )
}

fn affine_of((constant, slopes): AffineKey) -> AffineWire {
    AffineWire {
        constant: constant.0,
        covariate_slopes: slopes.into_iter().map(|(name, value)| (name, value.0)).collect(),
    }
}

fn canonical_affine(affine: &mut AffineWire) {
    affine.covariate_slopes = named_reals(std::mem::take(&mut affine.covariate_slopes));
}

/// Parents as a multiset in the order of the whole written pair (name first), so a parent listed
/// twice is ordered by what is written and never by its position.
fn canonical_parents(parents: Vec<(String, AffineWire)>) -> Vec<(String, AffineWire)> {
    canonical_order::multiset(
        parents.iter().map(|(name, affine)| (name.clone(), affine_key(affine))).collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|(name, key)| (name, affine_of(key)))
    .collect()
}

/// Mechanisms as a multiset in the order of the whole written mechanism (node first).
fn canonical_mechanisms(mechanisms: Vec<MechanismWire>) -> Vec<MechanismWire> {
    canonical_order::multiset(
        mechanisms
            .iter()
            .map(|m| {
                let parents = m.parents.iter().map(|(n, a)| (n.clone(), affine_key(a))).collect();
                (m.node.clone(), affine_key(&m.intercept), canonical_order::multiset(parents))
            })
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|(node, intercept, parents)| MechanismWire {
        node,
        intercept: affine_of(intercept),
        parents: parents.into_iter().map(|(name, key)| (name, affine_of(key))).collect(),
    })
    .collect()
}

/// Support points as a multiset in the order of their whole content: named values, then weight.
/// A repeated point is repeated mass, so the multiset keeps it.
fn canonical_law(law: &mut LawWire) {
    law.points = canonical_order::multiset(
        std::mem::take(&mut law.points)
            .into_iter()
            .map(|point| {
                let values = canonical_order::multiset(
                    point.values.into_iter().map(|(n, v)| (n, TotalReal(v))).collect(),
                );
                (values, TotalReal(point.weight))
            })
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|(values, weight)| SupportPointWire {
        values: values.into_iter().map(|(n, v)| (n, v.0)).collect(),
        weight: weight.0,
    })
    .collect();
}

/// The request in canonical order (canonical form v2): covariates, mechanisms, parents,
/// slopes, support points, selections, assignment children and evidence all sorted, so the
/// identity and the evaluated result do not depend on the order anything was supplied in.
/// Selection nodes are a set: the evaluator reads the diagram's selected variables as a set,
/// so a repeated selection node is the same diagram and is written once. The v1 form of
/// earlier releases ([`canonical_v1`]) kept the repeat; a stored v1 identity still verifies.
fn canonical(
    request: &TransportedCounterfactualRequestWire,
) -> TransportedCounterfactualRequestWire {
    let mut out = canonical_v1(request);
    out.selections = canonical_order::set(std::mem::take(&mut out.selections));
    out
}

/// The canonical form of earlier releases, kept to verify artifacts sealed under it.
fn canonical_v1(
    request: &TransportedCounterfactualRequestWire,
) -> TransportedCounterfactualRequestWire {
    let mut out = request.clone();
    out.model.covariates = canonical_order::multiset(std::mem::take(&mut out.model.covariates));
    for mechanism in &mut out.model.mechanisms {
        canonical_affine(&mut mechanism.intercept);
        for (_, coefficient) in &mut mechanism.parents {
            canonical_affine(coefficient);
        }
        mechanism.parents = canonical_parents(std::mem::take(&mut mechanism.parents));
    }
    out.model.mechanisms = canonical_mechanisms(std::mem::take(&mut out.model.mechanisms));
    canonical_law(&mut out.source_law);
    canonical_law(&mut out.target_law);
    out.selections = canonical_order::multiset(std::mem::take(&mut out.selections));
    out.assignment.plus = canonical_order::set(std::mem::take(&mut out.assignment.plus));
    out.assignment.minus = canonical_order::set(std::mem::take(&mut out.assignment.minus));
    out.evidence = canonical_order::multiset(std::mem::take(&mut out.evidence));
    out
}

fn check_bounds(
    request: &TransportedCounterfactualRequestWire,
    limits: &TransportedCounterfactualLimits,
) -> Result<(), Failure> {
    if request.model.mechanisms.len() > limits.max_mechanisms {
        return Err(Failure::LimitsExceeded("mechanisms"));
    }
    if request.source_law.points.len() > limits.max_support_points
        || request.target_law.points.len() > limits.max_support_points
    {
        return Err(Failure::LimitsExceeded("support points"));
    }
    if request.selections.len() > limits.max_declarations
        || request.evidence.len() > limits.max_declarations
        || request.assignment.plus.len() > limits.max_declarations
        || request.assignment.minus.len() > limits.max_declarations
    {
        return Err(Failure::LimitsExceeded("declarations"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Wire <-> core
// ---------------------------------------------------------------------------------------------

fn affine_of(wire: &AffineWire) -> Affine {
    Affine { constant: wire.constant, covariate_slopes: wire.covariate_slopes.clone() }
}

fn affine_wire(affine: &Affine) -> AffineWire {
    AffineWire { constant: affine.constant, covariate_slopes: affine.covariate_slopes.clone() }
}

fn model_of(wire: &ModelWire) -> AdditiveLinearScm {
    AdditiveLinearScm {
        treatment: wire.treatment.clone(),
        covariates: wire.covariates.clone(),
        mechanisms: wire
            .mechanisms
            .iter()
            .map(|m| {
                (
                    m.node.clone(),
                    LinearMechanism {
                        intercept: affine_of(&m.intercept),
                        parents: m.parents.iter().map(|(p, a)| (p.clone(), affine_of(a))).collect(),
                    },
                )
            })
            .collect(),
    }
}

fn model_wire(model: &AdditiveLinearScm) -> ModelWire {
    ModelWire {
        treatment: model.treatment.clone(),
        covariates: model.covariates.clone(),
        mechanisms: model
            .mechanisms
            .iter()
            .map(|(node, m)| TransportedCounterfactualMechanismWire {
                node: node.clone(),
                intercept: affine_wire(&m.intercept),
                parents: m.parents.iter().map(|(p, a)| (p.clone(), affine_wire(a))).collect(),
            })
            .collect(),
    }
}

fn law_of(wire: &LawWire, label: &str) -> Result<CovariateLaw, Failure> {
    let mut points = Vec::with_capacity(wire.points.len());
    for point in &wire.points {
        let mut values = BTreeMap::new();
        for (name, value) in &point.values {
            if values.insert(name.clone(), *value).is_some() {
                return Err(invalid(
                    antecedent_core::reason_details::transported_counterfactual::INVALID_LAW,
                    &format!("{label}: repeated covariate {name}"),
                ));
            }
        }
        points.push((values, point.weight));
    }
    Ok(CovariateLaw { points })
}

fn witness_wire(witness: &NonRecoverableWitness) -> NonRecoverableWitnessWire {
    NonRecoverableWitnessWire {
        selected_node: witness.selected_node.clone(),
        perturbed_parent: witness.perturbed_parent.clone(),
        perturbed_slope_covariate: witness.perturbed_slope_covariate.clone(),
        perturbation: witness.perturbation,
        source_model: model_wire(&witness.source_model),
        target_model_a: model_wire(&witness.target_model_a),
        target_model_b: model_wire(&witness.target_model_b),
        source_contrast: witness.source_contrast,
        target_contrast_a: witness.target_contrast_a,
        target_contrast_b: witness.target_contrast_b,
    }
}

fn from_core(refusal: &TransportedPathSpecificRefusal) -> Failure {
    Failure::Refused(Box::new(TransportedCounterfactualRefusalWire {
        code: refusal.refusal.code.to_owned(),
        stage: refusal.refusal.stage.to_owned(),
        detail: refusal.refusal.detail.clone(),
        offending: refusal.refusal.offending.clone(),
        remedy: refusal.refusal.remedy.map(str::to_owned),
        witness: refusal.witness.as_ref().map(witness_wire),
        missing_factors: refusal.missing_factors.iter().map(RegimeFactorKey::label).collect(),
    }))
}

fn role_of(tag: &str) -> Result<PopulationRole, Failure> {
    match tag {
        "source" => Ok(PopulationRole::Source),
        "target" => Ok(PopulationRole::Target),
        other => Err(invalid(
            antecedent_core::reason_details::transported_counterfactual::INVALID_FACTOR,
            other,
        )),
    }
}

fn result_wire(result: &TransportedPathSpecificResult) -> TransportedCounterfactualResultWire {
    let owned =
        |items: &[&'static str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
    TransportedCounterfactualResultWire {
        target_contrast: result.target_contrast,
        source_contrast: result.source_contrast,
        unit_contrasts: result
            .unit_contrasts
            .iter()
            .map(|u| UnitContrastWire {
                point: u.point.iter().map(|(k, v)| (k.clone(), *v)).collect(),
                target_weight: u.target_weight,
                contrast: u.contrast,
            })
            .collect(),
        derivation: DerivationWire {
            theorem: result.derivation.theorem.to_owned(),
            checked: owned(&result.derivation.checked),
            declared: owned(&result.derivation.declared),
            claim: result.derivation.claim.to_owned(),
        },
    }
}

/// Run the core evaluator on the (already canonical) request.
fn evaluate(
    request: &TransportedCounterfactualRequestWire,
    limits: &TransportedCounterfactualLimits,
) -> Result<TransportedCounterfactualResultWire, Failure> {
    check_bounds(request, limits)?;
    let model = model_of(&request.model);
    let source = law_of(&request.source_law, "source")?;
    let target = law_of(&request.target_law, "target")?;
    let diagram = PathSpecificSelectionDiagram {
        selections: request
            .selections
            .iter()
            .map(|s| SelectionNode { label: s.label.clone(), target: s.target.clone() })
            .collect(),
    };
    let query = PathSpecificQuery {
        outcome: request.assignment.outcome.clone(),
        treated_value: request.assignment.treated_value,
        control_value: request.assignment.control_value,
        plus: EdgeAssignment { treated: request.assignment.plus.iter().cloned().collect() },
        minus: EdgeAssignment { treated: request.assignment.minus.iter().cloned().collect() },
    };
    let mut factors: BTreeMap<RegimeFactorKey, String> = BTreeMap::new();
    for item in &request.evidence {
        let key = RegimeFactorKey { role: role_of(&item.role)?, regime: item.regime.clone() };
        if factors.insert(key.clone(), item.label.clone()).is_some() {
            return Err(invalid(
                antecedent_core::reason_details::transported_counterfactual::INVALID_FACTOR,
                &format!("repeated factor {}", key.label()),
            ));
        }
    }
    let input = TransportedPathSpecificInput {
        model: &model,
        diagram: &diagram,
        source_law: &source,
        target_law: &target,
        query: &query,
        assumptions: DeclaredAssumptions {
            additive_noise: request.premises.additive_noise,
            noise_laws_shared: request.premises.noise_laws_shared,
            cross_world_independence: request.premises.cross_world_independence,
        },
        supplied_factors: &factors,
    };
    evaluate_transported_path_specific(&input)
        .map(|result| result_wire(&result))
        .map_err(|refusal| from_core(&refusal))
}

// ---------------------------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------------------------

/// Domain encodings layered over the shared [`CanonicalWriter`] primitives.
trait CanonEncode {
    fn flag(&mut self, value: bool);
    fn affine(&mut self, affine: &AffineWire);
    fn model(&mut self, model: &ModelWire);
    fn law(&mut self, law: &LawWire);
    fn selections(&mut self, selections: &[SelectionWire]);
    fn assignment(&mut self, assignment: &AssignmentWire);
    fn premises(&mut self, premises: PremisesWire);
    fn evidence(&mut self, evidence: &[EvidenceWire]);
}

impl CanonEncode for CanonicalWriter {
    fn flag(&mut self, value: bool) {
        self.word(u64::from(value));
    }

    fn affine(&mut self, affine: &AffineWire) {
        self.real(affine.constant);
        self.word(affine.covariate_slopes.len() as u64);
        for (name, slope) in &affine.covariate_slopes {
            self.text(name);
            self.real(*slope);
        }
    }

    fn model(&mut self, model: &ModelWire) {
        self.text(&model.treatment);
        self.word(model.covariates.len() as u64);
        for covariate in &model.covariates {
            self.text(covariate);
        }
        self.word(model.mechanisms.len() as u64);
        for mechanism in &model.mechanisms {
            self.text(&mechanism.node);
            self.affine(&mechanism.intercept);
            self.word(mechanism.parents.len() as u64);
            for (parent, coefficient) in &mechanism.parents {
                self.text(parent);
                self.affine(coefficient);
            }
        }
    }

    fn law(&mut self, law: &LawWire) {
        self.word(law.points.len() as u64);
        for point in &law.points {
            self.word(point.values.len() as u64);
            for (name, value) in &point.values {
                self.text(name);
                self.real(*value);
            }
            self.real(point.weight);
        }
    }

    fn selections(&mut self, selections: &[SelectionWire]) {
        self.word(selections.len() as u64);
        for selection in selections {
            self.text(&selection.label);
            self.text(&selection.target);
        }
    }

    fn assignment(&mut self, assignment: &AssignmentWire) {
        self.text(&assignment.outcome);
        self.real(assignment.treated_value);
        self.real(assignment.control_value);
        for children in [&assignment.plus, &assignment.minus] {
            self.word(children.len() as u64);
            for child in children {
                self.text(child);
            }
        }
    }

    fn premises(&mut self, premises: PremisesWire) {
        self.flag(premises.additive_noise);
        self.flag(premises.noise_laws_shared);
        self.flag(premises.cross_world_independence);
    }

    fn evidence(&mut self, evidence: &[EvidenceWire]) {
        self.word(evidence.len() as u64);
        for item in evidence {
            self.text(&item.role);
            self.text(&item.regime);
            self.text(&item.label);
        }
    }
}

fn strings(canon: &mut CanonicalWriter, items: &[String]) {
    canon.word(items.len() as u64);
    for item in items {
        canon.text(item);
    }
}

fn result_digest(result: &TransportedCounterfactualResultWire) -> String {
    let mut c = CanonicalWriter::new("transported_counterfactual_v1.result");
    c.real(result.target_contrast);
    c.real(result.source_contrast);
    c.word(result.unit_contrasts.len() as u64);
    for unit in &result.unit_contrasts {
        c.word(unit.point.len() as u64);
        for (name, value) in &unit.point {
            c.text(name);
            c.real(*value);
        }
        c.real(unit.target_weight);
        c.real(unit.contrast);
    }
    c.text(&result.derivation.theorem);
    strings(&mut c, &result.derivation.checked);
    strings(&mut c, &result.derivation.declared);
    c.text(&result.derivation.claim);
    c.finish_hex()
}

/// Digests of the canonical inputs to a transported counterfactual program.
#[doc(hidden)]
pub struct TransportedCounterfactualInputIdentity {
    /// Structural equations: treatment, covariates and every coefficient.
    pub model_digest: String,
    /// Source covariate law.
    pub source_law_digest: String,
    /// Target covariate law.
    pub target_law_digest: String,
    /// Selection diagram.
    pub selection_digest: String,
    /// Edge assignment, outcome and treatment values.
    pub assignment_digest: String,
    /// Declared premises.
    pub premises_digest: String,
    /// Supplied regime evidence.
    pub evidence_digest: String,
    /// The whole canonical request.
    pub spec_id: String,
}

fn input_identity(
    request: &TransportedCounterfactualRequestWire,
) -> TransportedCounterfactualInputIdentity {
    let mut model = CanonicalWriter::new("transported_counterfactual_v1.model");
    model.model(&request.model);
    let mut source = CanonicalWriter::new("transported_counterfactual_v1.source_law");
    source.law(&request.source_law);
    let mut target = CanonicalWriter::new("transported_counterfactual_v1.target_law");
    target.law(&request.target_law);
    let mut selection = CanonicalWriter::new("transported_counterfactual_v1.selection");
    selection.selections(&request.selections);
    let mut assignment = CanonicalWriter::new("transported_counterfactual_v1.assignment");
    assignment.assignment(&request.assignment);
    let mut premises = CanonicalWriter::new("transported_counterfactual_v1.premises");
    premises.premises(request.premises);
    let mut evidence = CanonicalWriter::new("transported_counterfactual_v1.evidence");
    evidence.evidence(&request.evidence);
    let mut spec = CanonicalWriter::new("transported_counterfactual_v1.spec");
    spec.model(&request.model);
    spec.law(&request.source_law);
    spec.law(&request.target_law);
    spec.selections(&request.selections);
    spec.assignment(&request.assignment);
    spec.premises(request.premises);
    spec.evidence(&request.evidence);
    TransportedCounterfactualInputIdentity {
        model_digest: model.finish_hex(),
        source_law_digest: source.finish_hex(),
        target_law_digest: target.finish_hex(),
        selection_digest: selection.finish_hex(),
        assignment_digest: assignment.finish_hex(),
        premises_digest: premises.finish_hex(),
        evidence_digest: evidence.finish_hex(),
        spec_id: spec.finish_hex(),
    }
}

impl TransportedCounterfactualInputIdentity {
    fn seal(
        self,
        result: &TransportedCounterfactualResultWire,
    ) -> TransportedCounterfactualIdentity {
        TransportedCounterfactualIdentity {
            model_digest: self.model_digest,
            source_law_digest: self.source_law_digest,
            target_law_digest: self.target_law_digest,
            selection_digest: self.selection_digest,
            assignment_digest: self.assignment_digest,
            premises_digest: self.premises_digest,
            evidence_digest: self.evidence_digest,
            spec_id: self.spec_id,
            result_digest: result_digest(result),
        }
    }
}

fn identity_of(
    request: &TransportedCounterfactualRequestWire,
    result: &TransportedCounterfactualResultWire,
) -> TransportedCounterfactualIdentity {
    input_identity(request).seal(result)
}

/// The first identity field that differs, in the order the contract names them.
fn identity_diff(
    stored: &TransportedCounterfactualIdentity,
    other: &TransportedCounterfactualIdentity,
) -> Option<&'static str> {
    crate::first_identity_difference!(stored, other, {
        premises_digest => "premises",
        model_digest => "model",
        source_law_digest => "source_law",
        target_law_digest => "target_law",
        selection_digest => "selection",
        assignment_digest => "assignment",
        evidence_digest => "evidence",
        spec_id => "request",
        result_digest => "result",
    })
}

fn same_real(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// The first stored result field that does not replay bit for bit.
fn result_diff(
    stored: &TransportedCounterfactualResultWire,
    replayed: &TransportedCounterfactualResultWire,
) -> Option<&'static str> {
    if !same_real(stored.target_contrast, replayed.target_contrast) {
        return Some("target contrast");
    }
    if !same_real(stored.source_contrast, replayed.source_contrast) {
        return Some("source contrast");
    }
    let units_replay = stored.unit_contrasts.len() == replayed.unit_contrasts.len()
        && stored.unit_contrasts.iter().zip(&replayed.unit_contrasts).all(|(a, b)| {
            a.point.len() == b.point.len()
                && a.point.iter().zip(&b.point).all(|(x, y)| x.0 == y.0 && same_real(x.1, y.1))
                && same_real(a.target_weight, b.target_weight)
                && same_real(a.contrast, b.contrast)
        });
    if !units_replay {
        return Some("per-unit contrasts");
    }
    if stored.derivation != replayed.derivation {
        return Some("derivation");
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Container
// ---------------------------------------------------------------------------------------------

/// Encode a metadata section as a checksummed container.
///
/// Hidden: the producer path is [`TransportedCounterfactualArtifact::to_bytes`]; tests use this
/// to build deliberately inconsistent or resealed artifacts.
///
/// # Errors
/// An empty id, an encoding failure or an oversized payload.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn encode_parts(
    meta: &TransportedCounterfactualMeta,
    artifact_id: &str,
) -> Result<Vec<u8>, TransportedCounterfactualArtifactError> {
    encode_parts_impl(meta, artifact_id, None)
}

fn encode_parts_impl(
    meta: &TransportedCounterfactualMeta,
    artifact_id: &str,
    max_bytes: Option<usize>,
) -> Result<Vec<u8>, TransportedCounterfactualArtifactError> {
    crate::artifact_codec::encode_sectioned(
        &crate::ArtifactContainer {
            kind: ARTIFACT_KIND,
            note: "transported_counterfactual_covariate_selected_point_only",
            max_bytes,
            artifact_id,
            library_version: env!("CARGO_PKG_VERSION"),
        },
        META_SECTION,
        meta,
        &[],
    )
}

/// Decode the metadata section of a container, refusing another version before the metadata
/// is interpreted.
///
/// Hidden: see [`encode_parts`].
///
/// # Errors
/// Oversized, truncated, corrupt, differently laid out or other-version artifacts.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn decode_parts(
    bytes: &[u8],
) -> Result<TransportedCounterfactualMeta, TransportedCounterfactualArtifactError> {
    decode_parts_impl(bytes, crate::artifact_admission::artifact_byte_ceiling_ambient())
}

fn decode_parts_impl(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<TransportedCounterfactualMeta, TransportedCounterfactualArtifactError> {
    crate::artifact_codec::decode_sectioned(
        ARTIFACT_KIND,
        max_bytes,
        META_SECTION,
        &[],
        TRANSPORTED_COUNTERFACTUAL_ARTIFACT_VERSION,
        bytes,
    )
    .map(|(meta, _)| meta)
}

/// Canonical inputs retained by the compiler before evaluating a transported counterfactual.
#[doc(hidden)]
pub struct PreparedTransportedCounterfactual {
    request: TransportedCounterfactualRequestWire,
    identity: TransportedCounterfactualInputIdentity,
}

impl PreparedTransportedCounterfactual {
    /// Canonicalize and bind the request under the artifact limits.
    ///
    /// # Errors
    /// The request exceeds its size bounds.
    pub fn prepare(
        request: &TransportedCounterfactualRequestWire,
        limits: &TransportedCounterfactualLimits,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        let request = canonical(request);
        check_bounds(&request, limits)?;
        let identity = input_identity(&request);
        Ok(Self { request, identity })
    }

    /// The retained request.
    #[must_use]
    pub const fn request(&self) -> &TransportedCounterfactualRequestWire {
        &self.request
    }

    /// The identities known before the evaluator runs.
    #[must_use]
    pub const fn identity(&self) -> &TransportedCounterfactualInputIdentity {
        &self.identity
    }

    /// Execute the retained request and seal the original artifact format.
    ///
    /// # Errors
    /// A typed scientific refusal or an artifact limit.
    pub fn execute(
        self,
        limits: &TransportedCounterfactualLimits,
    ) -> Result<TransportedCounterfactualArtifact, TransportedCounterfactualArtifactError> {
        let result = evaluate(&self.request, limits)?;
        let identity = self.identity.seal(&result);
        Ok(TransportedCounterfactualArtifact {
            meta: TransportedCounterfactualMeta {
                version: TRANSPORTED_COUNTERFACTUAL_ARTIFACT_VERSION,
                feature: TRANSPORTED_COUNTERFACTUAL_ARTIFACT_FEATURE.to_owned(),
                inference_claim: TRANSPORTED_COUNTERFACTUAL_INFERENCE_CLAIM.to_owned(),
                request: self.request,
                result,
                identity,
            },
        })
    }
}

/// A produced or consumed transported counterfactual artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct TransportedCounterfactualArtifact {
    meta: TransportedCounterfactualMeta,
}

impl TransportedCounterfactualArtifact {
    /// Evaluate `request` with the core evaluator and seal the answer with its identity.
    ///
    /// The request is canonicalized (every list sorted) before it is evaluated and digested.
    ///
    /// # Errors
    /// The core evaluator's refusals, with the two-model witness retained on a selection on a
    /// sensitive mechanism (`transported_counterfactual.selection_on_mechanism`), the
    /// undeclared-premise refusals (`.nonadditive_mechanism`, `.noise_law_not_shared`,
    /// `.cross_world_independence_missing`), `.factor_missing`, `.overlap_failure` and the
    /// `invalid_argument` family (`.invalid_model`, `.invalid_query`, `.invalid_law`,
    /// `.invalid_diagram`, `.invalid_factor`); or the format's bounds.
    pub fn seal(
        request: &TransportedCounterfactualRequestWire,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        Self::seal_within(request, &TransportedCounterfactualLimits::default())
    }

    /// [`Self::seal`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::seal`]; a bound of `limits` exceeded is `LimitsExceeded`.
    pub fn seal_within(
        request: &TransportedCounterfactualRequestWire,
        limits: &TransportedCounterfactualLimits,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        PreparedTransportedCounterfactual::prepare(request, limits)?.execute(limits)
    }

    /// The metadata section.
    #[must_use]
    pub const fn meta(&self) -> &TransportedCounterfactualMeta {
        &self.meta
    }

    /// The canonical request.
    #[must_use]
    pub const fn request(&self) -> &TransportedCounterfactualRequestWire {
        &self.meta.request
    }

    /// The stored (and replayed) answer.
    #[must_use]
    pub const fn result(&self) -> &TransportedCounterfactualResultWire {
        &self.meta.result
    }

    /// The identity digests.
    #[must_use]
    pub const fn identity(&self) -> &TransportedCounterfactualIdentity {
        &self.meta.identity
    }

    /// The self-describing report for host languages.
    #[must_use]
    pub fn report(&self) -> TransportedCounterfactualReportWire {
        TransportedCounterfactualReportWire {
            version: self.meta.version,
            feature: self.meta.feature.clone(),
            inference_claim: self.meta.inference_claim.clone(),
            request: self.meta.request.clone(),
            result: self.meta.result.clone(),
            identity: self.meta.identity.clone(),
        }
    }

    /// Serialize through the checksummed container.
    ///
    /// Writing applies no fixed ceiling; the reader's context bounds what it admits.
    ///
    /// # Errors
    /// An empty id or an encoding failure.
    pub fn to_bytes(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, TransportedCounterfactualArtifactError> {
        encode_parts_impl(&self.meta, artifact_id, None)
    }

    /// [`Self::to_bytes`] under an explicit byte bound.
    ///
    /// # Errors
    /// As [`Self::to_bytes`]; a payload over `max_bytes` is refused.
    pub fn to_bytes_within(
        &self,
        artifact_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, TransportedCounterfactualArtifactError> {
        encode_parts_impl(&self.meta, artifact_id, Some(max_bytes))
    }

    /// Consume an artifact by recomputing the transported contrast.
    ///
    /// `expected` is an identity the consumer retained independently; when given, every field
    /// must match it, so a resealed change of any premise, law, coefficient, selection or
    /// assignment is refused.
    ///
    /// # Errors
    /// Corruption, another major version, unsupported semantics, a core refusal (including an
    /// artifact whose declared premises are false-labelled), a changed identity, or a stored
    /// contrast, per-unit contrast or derivation that does not replay.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one) for bytes read without an execution context;
    /// a caller with a context reads through [`Self::from_bytes_in`], which raises it to the
    /// context's memory limit.
    pub fn from_bytes(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        Self::from_bytes_within(
            bytes,
            expected,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::from_bytes`] under the execution context: the byte ceiling is the context's
    /// memory limit, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a decode refusal when the context cannot admit the bytes.
    pub fn from_bytes_in(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::from_bytes_within(
            bytes,
            expected,
            crate::artifact_admission::artifact_byte_ceiling(ctx),
        )
    }

    /// [`Self::from_bytes_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_in(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_in(bytes, expected, ctx)
        })
    }

    /// As [`Self::from_bytes`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected)
        })
    }

    /// [`Self::from_bytes`] under the caller's byte bound instead of the ambient memory limit.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a file over `max_bytes` is `LimitsExceeded`.
    pub fn from_bytes_within(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
        max_bytes: usize,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        Self::from_bytes_with_limits(
            bytes,
            expected,
            &TransportedCounterfactualLimits {
                max_bytes,
                ..TransportedCounterfactualLimits::default()
            },
        )
    }

    /// As [`Self::from_bytes_within`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_within_expecting(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
        max_bytes: usize,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected, max_bytes)
        })
    }

    /// [`Self::from_bytes`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a bound of `limits` exceeded is `LimitsExceeded`.
    pub fn from_bytes_with_limits(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
        limits: &TransportedCounterfactualLimits,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        let meta = decode_parts_impl(bytes, limits.max_bytes)?;
        crate::artifact_codec::require_semantics::<Failure>(
            meta.feature == TRANSPORTED_COUNTERFACTUAL_ARTIFACT_FEATURE,
            "feature marker",
        )?;
        if meta.inference_claim != TRANSPORTED_COUNTERFACTUAL_INFERENCE_CLAIM {
            return Err(Failure::UnsupportedSemantics("inference claim"));
        }
        let mut request = canonical(&meta.request);
        let replayed = evaluate(&request, limits)?;
        let mut recomputed = identity_of(&request, &replayed);
        if identity_diff(&meta.identity, &recomputed).is_some() {
            // An artifact sealed under the v1 canonical form: the same request and answer,
            // kept in its v1 form so the verified artifact still carries its own identity.
            let legacy_request = canonical_v1(&meta.request);
            let legacy = identity_of(&legacy_request, &replayed);
            if identity_diff(&meta.identity, &legacy).is_none() {
                recomputed = legacy;
                request = legacy_request;
            }
        }
        if let Some(field) = identity_diff(&meta.identity, &recomputed) {
            // Only the result digest differing means the request is as stored and the stored
            // answer is not the replayed one.
            if field == "result" {
                return Err(Failure::ResultMismatch(
                    result_diff(&meta.result, &replayed).unwrap_or("result digest"),
                ));
            }
            return Err(Failure::IdentityMismatch { field });
        }
        if let Some(what) = result_diff(&meta.result, &replayed) {
            return Err(Failure::ResultMismatch(what));
        }
        if let Some(expected) = expected
            && let Some(field) = identity_diff(expected, &recomputed)
        {
            return Err(Failure::IdentityMismatch { field });
        }
        let verified = TransportedCounterfactualMeta { request, result: replayed, ..meta };
        Ok(Self { meta: verified })
    }

    /// As [`Self::from_bytes_with_limits`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_with_limits`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_with_limits_expecting(
        bytes: &[u8],
        expected: Option<&TransportedCounterfactualIdentity>,
        limits: &TransportedCounterfactualLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, TransportedCounterfactualArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_with_limits(bytes, expected, limits)
        })
    }
}

#[cfg(test)]
mod error_text_tests {
    use super::TransportedCounterfactualArtifactError as Error;

    /// The texts the hand-written enum produced before it shared the generator.
    #[test]
    fn the_variants_keep_their_historical_texts() {
        assert_eq!(
            Error::IdentityMismatch { field: "f" }.to_string(),
            "transported_counterfactual.artifact_changed: f changed"
        );
        assert_eq!(
            Error::ResultMismatch("contrast").to_string(),
            "stored transported counterfactual does not replay: contrast"
        );
        assert_eq!(
            Error::LimitsExceeded("units").to_string(),
            "transported counterfactual consumer limit exceeded: units"
        );
    }
}

#[cfg(test)]
mod identity_site_tests {
    use super::*;
    use crate::identity_site_laws::{multiset_laws, set_laws};

    fn result() -> TransportedCounterfactualResultWire {
        TransportedCounterfactualResultWire {
            target_contrast: 0.5,
            source_contrast: 0.25,
            unit_contrasts: Vec::new(),
            derivation: DerivationWire {
                theorem: "t".into(),
                checked: Vec::new(),
                declared: Vec::new(),
                claim: "c".into(),
            },
        }
    }

    #[test]
    fn fa7_transported_result_digest_preserves_values_points_and_premise_roles() {
        let mut variants = vec![result()];
        let mut changed = result();
        std::mem::swap(&mut changed.source_contrast, &mut changed.target_contrast);
        variants.push(changed);
        for (x, y, weight, contrast) in [
            (1.0, 2.0, 0.25, 0.5),
            (2.0, 1.0, 0.25, 0.5),
            (1.0, 2.0, 0.75, 0.5),
            (1.0, 2.0, 0.25, 0.75),
        ] {
            let mut changed = result();
            changed.unit_contrasts = vec![UnitContrastWire {
                point: vec![("x".into(), x), ("y".into(), y)],
                target_weight: weight,
                contrast,
            }];
            variants.push(changed);
        }
        for (checked, declared) in [
            (vec!["a".to_owned()], vec![]),
            (vec![], vec!["a".to_owned()]),
            (vec!["a".to_owned(), "a".to_owned()], vec![]),
        ] {
            let mut changed = result();
            changed.derivation.checked = checked;
            changed.derivation.declared = declared;
            variants.push(changed);
        }
        for a in &variants {
            for b in &variants {
                // Direct wire objects are the independent ordered, role-labelled representation.
                assert_eq!(result_digest(a) == result_digest(b), a == b);
            }
        }
    }

    /// The identity of `request` after canonicalization, as the seal computes it.
    fn identity(
        request: &TransportedCounterfactualRequestWire,
    ) -> TransportedCounterfactualIdentity {
        identity_of(&canonical(request), &result())
    }

    fn selection(label: &str, target: &str) -> SelectionWire {
        SelectionWire { label: label.into(), target: target.into() }
    }

    fn evidence(role: &str, regime: &str, label: &str) -> EvidenceWire {
        EvidenceWire { role: role.into(), regime: regime.into(), label: label.into() }
    }

    /// Site `io_core.transported_counterfactual_artifact.canonical`: covariates and evidence
    /// are sets whose repeats the evaluator refuses (the canonical form keeps them, so the
    /// law here is the multiset law on the canonicalizer); selections are a set read as a set,
    /// written once (canonical form v2); assignment children are a set.
    #[test]
    fn site_transported_canonical_collections() {
        let covariates = ["age".to_owned(), "sex".to_owned(), "site".to_owned()];
        multiset_laws(&covariates, |items| {
            let mut request = TransportedCounterfactualRequestWire::default();
            request.model.covariates = items.to_vec();
            Some(identity(&request).model_digest)
        });
        let selections = [selection("s1", "m"), selection("s2", "y"), selection("s3", "z")];
        set_laws(&selections, |items| {
            let request = TransportedCounterfactualRequestWire {
                selections: items.to_vec(),
                ..TransportedCounterfactualRequestWire::default()
            };
            Some(identity(&request).selection_digest)
        });
        let evidence_items = [
            evidence("source", "r1", "a"),
            evidence("target", "r1", "b"),
            evidence("target", "r2", "c"),
        ];
        multiset_laws(&evidence_items, |items| {
            let request = TransportedCounterfactualRequestWire {
                evidence: items.to_vec(),
                ..TransportedCounterfactualRequestWire::default()
            };
            Some(identity(&request).evidence_digest)
        });
        let children = ["m".to_owned(), "y".to_owned(), "z".to_owned()];
        set_laws(&children, |items| {
            let mut request = TransportedCounterfactualRequestWire::default();
            request.assignment.plus = items.to_vec();
            Some(identity(&request).assignment_digest)
        });
    }

    /// A stored identity sealed under the v1 canonical form (a repeated selection kept) is the
    /// v1 identity of the same request, which the reader accepts.
    #[test]
    fn v1_canonical_keeps_a_repeated_selection_v2_writes_it_once() {
        let mut request = TransportedCounterfactualRequestWire {
            selections: vec![selection("s1", "m"), selection("s1", "m")],
            ..TransportedCounterfactualRequestWire::default()
        };
        let v1 = identity_of(&canonical_v1(&request), &result());
        let v2 = identity_of(&canonical(&request), &result());
        assert_ne!(v1.selection_digest, v2.selection_digest);
        request.selections.pop();
        assert_eq!(
            identity_of(&canonical(&request), &result()).selection_digest,
            v2.selection_digest
        );
    }

    /// Site `io_core.transported_counterfactual_artifact.canonical_affine`: covariate slopes
    /// are a set of (covariate, slope) pairs (a repeated covariate is refused by the
    /// evaluator); slopes enter by bit pattern.
    #[test]
    fn site_transported_canonical_affine_slopes() {
        let slopes = [("age".to_owned(), 0.5), ("sex".to_owned(), -1.0), ("site".to_owned(), 2.0)];
        multiset_laws(&slopes, |items| {
            let mut request = TransportedCounterfactualRequestWire::default();
            request.model.mechanisms =
                vec![MechanismWire { node: "y".into(), ..MechanismWire::default() }];
            request.model.mechanisms[0].intercept.covariate_slopes = items.to_vec();
            Some(identity(&request).model_digest)
        });
        let digest = |slope: f64| {
            let mut request = TransportedCounterfactualRequestWire::default();
            request.model.mechanisms = vec![MechanismWire::default()];
            request.model.mechanisms[0].intercept.covariate_slopes = vec![("age".into(), slope)];
            identity(&request).model_digest
        };
        assert_ne!(digest(0.0), digest(-0.0));
    }

    /// Reassociation must not disappear when the independently sorted slopes
    /// happen to contain the same covariate names and values.
    #[test]
    fn site_transported_affine_covariate_slope_pairing() {
        let names = ["age", "sex", "site"];
        let mut cases = Vec::new();
        for values in antecedent_core::identity_collection_laws::permutations(&[1_i32, 2, 3]) {
            let pairs: Vec<_> = names.into_iter().zip(values).collect();
            cases.push(pairs.clone());
            cases.push(pairs.into_iter().rev().collect());
        }
        let results: Vec<_> = cases
            .iter()
            .map(|pairs| {
                let mut request = TransportedCounterfactualRequestWire::default();
                request.model.mechanisms =
                    vec![MechanismWire { node: "y".into(), ..MechanismWire::default() }];
                request.model.mechanisms[0].intercept.covariate_slopes = pairs
                    .iter()
                    .map(|(name, slope)| ((*name).to_owned(), f64::from(*slope)))
                    .collect();
                identity(&request).model_digest
            })
            .collect();
        for (i, left) in cases.iter().enumerate() {
            for (j, right) in cases.iter().enumerate().skip(i + 1) {
                let mut left = left.clone();
                let mut right = right.clone();
                left.sort_unstable();
                right.sort_unstable();
                assert_eq!(left == right, results[i] == results[j]);
            }
        }
    }

    /// Site `io_core.transported_counterfactual_artifact.canonical_law`: a support point's
    /// values are a set of (covariate, value) pairs and the points are a weighted multiset.
    #[test]
    fn site_transported_canonical_law_points() {
        let point = |a: f64, weight: f64| SupportPointWire {
            values: vec![("age".into(), a), ("sex".into(), 1.0)],
            weight,
        };
        let points = [point(1.0, 0.25), point(2.0, 0.5), point(3.0, 0.25)];
        multiset_laws(&points, |items| {
            let mut request = TransportedCounterfactualRequestWire::default();
            request.source_law.points = items.to_vec();
            Some(identity(&request).source_law_digest)
        });
        let values = [("age".to_owned(), 1.0), ("sex".to_owned(), 0.0), ("site".to_owned(), 3.0)];
        multiset_laws(&values, |items| {
            let mut request = TransportedCounterfactualRequestWire::default();
            request.target_law.points =
                vec![SupportPointWire { values: items.to_vec(), weight: 1.0 }];
            Some(identity(&request).target_law_digest)
        });
    }

    /// Mechanisms, parents and support points that share a node, name or values are ordered by
    /// everything written, so no listing order of the tied items reaches the canonical form.
    #[test]
    fn tied_mechanisms_parents_and_points_have_one_canonical_form() {
        use crate::identity_site_laws::permutations;
        let affine = |constant: f64| AffineWire { constant, covariate_slopes: Vec::new() };
        let mechanisms: Vec<MechanismWire> = [(1.0, 2.0), (3.0, 2.0), (3.0, 4.0)]
            .iter()
            .map(|&(intercept, coefficient)| MechanismWire {
                node: "m".into(),
                intercept: affine(intercept),
                parents: vec![("p".into(), affine(coefficient)), ("p".into(), affine(0.5))],
            })
            .collect();
        let reference = canonical_mechanisms(mechanisms.clone());
        for permuted in permutations(&mechanisms) {
            assert_eq!(canonical_mechanisms(permuted), reference);
        }
        let parents = vec![
            ("p".to_owned(), affine(2.0)),
            ("p".to_owned(), affine(1.0)),
            ("p".to_owned(), affine(3.0)),
        ];
        let reference = canonical_parents(parents.clone());
        for permuted in permutations(&parents) {
            assert_eq!(canonical_parents(permuted), reference);
        }
        let points: Vec<SupportPointWire> = [0.5, 0.25, 0.75]
            .iter()
            .map(|&weight| SupportPointWire { values: vec![("x".into(), 1.0)], weight })
            .collect();
        let law = |points: Vec<SupportPointWire>| {
            let mut law = LawWire { points };
            canonical_law(&mut law);
            law
        };
        let reference = law(points.clone());
        for permuted in permutations(&points) {
            assert_eq!(law(permuted), reference);
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn transported_counterfactual_artifact_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // TransportedCounterfactualArtifact::from_bytes_expecting
        assert_eq!(
            format!(
                "{:?}",
                TransportedCounterfactualArtifact::from_bytes_expecting(bytes, None, &retained)
                    .err()
            ),
            format!("{:?}", TransportedCounterfactualArtifact::from_bytes(bytes, None).err()),
        );
        let refused = format!(
            "{:?}",
            TransportedCounterfactualArtifact::from_bytes_expecting(bytes, None, &other).err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // TransportedCounterfactualArtifact::from_bytes_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                TransportedCounterfactualArtifact::from_bytes_within_expecting(
                    bytes,
                    None,
                    1 << 20,
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                TransportedCounterfactualArtifact::from_bytes_within(bytes, None, 1 << 20).err()
            ),
        );
        let refused = format!(
            "{:?}",
            TransportedCounterfactualArtifact::from_bytes_within_expecting(
                bytes,
                None,
                1 << 20,
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // TransportedCounterfactualArtifact::from_bytes_with_limits_expecting
        assert_eq!(
            format!(
                "{:?}",
                TransportedCounterfactualArtifact::from_bytes_with_limits_expecting(
                    bytes,
                    None,
                    &TransportedCounterfactualLimits::default(),
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                TransportedCounterfactualArtifact::from_bytes_with_limits(
                    bytes,
                    None,
                    &TransportedCounterfactualLimits::default()
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            TransportedCounterfactualArtifact::from_bytes_with_limits_expecting(
                bytes,
                None,
                &TransportedCounterfactualLimits::default(),
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn transported_counterfactual_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes: &[u8] = b"not an artifact";
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let refused =
            TransportedCounterfactualArtifact::from_bytes_expecting_in(bytes, None, &other, &ctx)
                .err()
                .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_an_oversized_artifact() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(
            TransportedCounterfactualArtifact::from_bytes_in(&[0_u8; 4096], None, &ctx).is_err()
        );
    }
}
