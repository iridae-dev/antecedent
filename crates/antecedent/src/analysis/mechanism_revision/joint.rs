//! Joint partial pooling: the route of [`MechanismRevisionSession::pool`] when the request
//! carries a [`JointPoolingSpec`].
//!
//! The contexts of a parent and its specializations are pooled together over an ordered
//! coordinate vector (every intercept and coefficient of every pooled mechanism), with a
//! declared between-context covariance and a within-context covariance that is supplied or
//! derived from the mechanisms' own reported parameter covariances. The pooled result keeps the
//! covariance among the coefficients of a mechanism, between mechanisms of one context and between
//! contexts, and reaches composition ([`PooledMechanismSet::member_mechanisms`],
//! [`PooledMechanismSet::dependence_for`]) and the decision and design-ranking contracts
//! ([`PooledMechanismSet::joint_law`]) without the caller reassembling dependence.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_contract::ScientificQuantity;
use antecedent_contract::evidence_ledger::SourceId;
use antecedent_contract::mechanism_revision::{
    Exchangeability as DeclaredExchangeability, JointBetweenKind, JointEvidenceDependence,
    JointPoolingAdmission, JointPoolingCoordinate, JointPoolingDeclaration, JointPoolingMember,
    MechanismVersionId, check_joint_pooling_admission,
};
use antecedent_core::ExecutionContext;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_io_core::mechanism_revision_artifact::JointPoolingPremisesWire;
use antecedent_model::compose::joint_pooling::{
    DiagonalEstimator, JointBetween, JointPooled, JointPoolingError, JointUnit,
    joint_posterior_rows, pool_joint,
};
use antecedent_model::compose::pooling::{JointScalarView, PooledMechanisms, PoolingTarget};
use antecedent_model::compose::{
    CrossCovarianceBlock, MechanismForm, MechanismUncertainty, ParameterId, ParameterTerm,
    UncertaintyMeaning,
};
use antecedent_stats::result_law::LawEvidence;

use super::{
    JOINT_CELL, MechanismPoolingRequest, MechanismRevisionSession, PooledMechanismSet, Refusal,
    check_cancelled, from_contract, publish_revision, refusal_of, search_refusal, unbound,
};
use crate::analysis::evidence_ledger::EvidenceLedgerSession;
use crate::analysis::mechanism_composition::{DependenceInput, MechanismInput, MechanismSource};

/// How the between-context covariance of a joint pooling is obtained.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum JointBetweenSpec {
    /// A declared row-major covariance over the coordinates; the posterior is exact given it.
    Fixed(Vec<f64>),
    /// A diagonal plug-in: each coordinate's variance is its scalar REML estimate. No coverage is
    /// claimed for it.
    EstimatedReml,
    /// A diagonal plug-in by the `DerSimonian`-Laird moment estimate. No coverage is claimed.
    EstimatedDersimonianLaird,
}

/// How the within-context covariance of one context is declared.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum JointWithinSpec {
    /// The full covariance over the coordinates, from a joint fit. It must reproduce each
    /// version's own reported marginal.
    Supplied(Vec<f64>),
    /// Assembled from the versions' own reported parameter covariances. Blocks of different
    /// variables are the `cross` blocks, and are zero only under a justified independence.
    Derived {
        /// Cross-mechanism covariance between the variables of the context.
        cross: Vec<CrossCovarianceBlock>,
        /// Why the variables' estimates are independent, when no cross block says otherwise.
        independent_by_design: Option<String>,
    },
}

/// One context of a joint pooling beyond the first version named by its [`PoolingMemberSpec`].
///
/// [`PoolingMemberSpec`]: super::PoolingMemberSpec
#[derive(Clone, Debug, PartialEq)]
pub struct JointMemberSpec {
    /// The versions of the context's other pooled variables.
    pub more_versions: Vec<MechanismVersionId>,
    /// How its within-context covariance is declared.
    pub within: JointWithinSpec,
    /// A declared dependence of this context's evidence on the others'. The pooling likelihood
    /// does not represent one, so a declaration is refused; `None` declares independence.
    pub evidence_dependence: Option<String>,
}

/// The joint declaration of a pooling request.
#[derive(Clone, Debug, PartialEq)]
pub struct JointPoolingSpec {
    /// The ordered coordinates. `None` takes every parameter of every pooled variable, variables
    /// in name order, each intercept then its coefficients by parent name; the order used is
    /// recorded in the artifact either way.
    pub coordinates: Option<Vec<ParameterId>>,
    /// How the between-context covariance is obtained.
    pub between: JointBetweenSpec,
    /// Identity of the declared between-context covariance (named for a fixed covariance).
    pub covariance_id: String,
    /// One entry per context, parent first.
    pub members: Vec<JointMemberSpec>,
}

/// The joint posterior of a pooling and what composition needs to consume it.
#[derive(Clone, Debug)]
pub(super) struct JointState {
    pub(super) admission: JointPoolingAdmission,
    pub(super) pooled: JointPooled,
    pub(super) coordinates: Vec<ParameterId>,
    pub(super) premises: JointPoolingPremisesWire,
    pub(super) exchangeability: super::ModelExchangeability,
    pub(super) member_inputs: Vec<Vec<MechanismInput>>,
    pub(super) member_outputs: Vec<Vec<ScientificQuantity>>,
    pub(super) parent: JointUnit,
}

fn term_label(term: &ParameterTerm) -> String {
    match term {
        ParameterTerm::Intercept => "intercept".to_owned(),
        ParameterTerm::Coefficient(parent) => format!("coefficient:{parent}"),
    }
}

fn contract_coordinate(id: &ParameterId) -> JointPoolingCoordinate {
    JointPoolingCoordinate { variable: id.mechanism.clone(), term: term_label(&id.term) }
}

fn invalid(subject: impl Into<String>) -> Refusal {
    refusal_of(
        antecedent_core::reason_code!("invalid_argument"),
        "pool",
        antecedent_core::reason_details::mechanism_revision::POOLING_INPUTS_INVALID,
        subject,
    )
}

fn joint_refusal(error: &JointPoolingError) -> Refusal {
    use antecedent_core::reason_details::mechanism_revision as detail;
    let code = antecedent_core::reason_code!("invalid_argument");
    let text = error.to_string();
    match error {
        JointPoolingError::Shape(_) => {
            refusal_of(code, "pool", detail::JOINT_POOLING_COVARIANCE_SHAPE, text)
        }
        JointPoolingError::NonFinite(_) => {
            refusal_of(code, "pool", detail::JOINT_POOLING_COVARIANCE_NOT_FINITE, text)
        }
        JointPoolingError::NotSymmetric { .. } => {
            refusal_of(code, "pool", detail::JOINT_POOLING_COVARIANCE_NOT_SYMMETRIC, text)
        }
        JointPoolingError::NotPositiveSemidefinite { .. } => {
            refusal_of(code, "pool", detail::JOINT_POOLING_COVARIANCE_NOT_PSD, text)
        }
        JointPoolingError::Singular(_) => {
            refusal_of(code, "pool", detail::JOINT_POOLING_COVARIANCE_SINGULAR, text)
        }
        JointPoolingError::TooFewUnits { .. } | JointPoolingError::Estimation(_) => {
            refusal_of(code, "pool", detail::POOLING_INPUTS_INVALID, text)
        }
        JointPoolingError::Draws(_) => {
            refusal_of(code, "pool", detail::JOINT_POOLING_DRAWS_INVALID, text)
        }
        JointPoolingError::Numerical(_) => {
            refusal_of(code, "pool", detail::NUMERICAL_FAILURE, text)
        }
        JointPoolingError::Cancelled => super::cancelled(),
        _ => refusal_of(code, "pool", detail::POOLING_INPUTS_INVALID, text),
    }
}

/// Admit `operations` steps and `bytes` of memory from the execution before allocating.
fn admit(
    ctx: &ExecutionContext,
    operations: Option<u64>,
    bytes: Option<u64>,
    what: &'static str,
) -> Result<antecedent_core::execution::AdmissionLease, Refusal> {
    let (Some(operations), Some(bytes)) = (operations, bytes) else {
        let receipt = antecedent_stats::execution_quote::unrepresentable_quote(what);
        return Err(search_refusal(receipt.stop.code(), "pool", receipt.summary()));
    };
    antecedent_stats::execution_quote::admit_execution_quote(
        ctx,
        operations.max(1),
        operations,
        bytes,
        what,
    )
    .map_err(|receipt| search_refusal(receipt.stop.code(), "pool", receipt.summary()))
}

fn square(n: usize) -> Option<u64> {
    u64::try_from(n).ok()?.checked_mul(u64::try_from(n).ok()?)
}

/// Terms of a linear-Gaussian mechanism in the canonical parameter order, with its numbers.
/// Intercept, noise scale and coefficients by parent name.
type LinearTerms = (f64, f64, Vec<(String, f64)>);

fn linear_terms(input: &MechanismInput) -> Option<LinearTerms> {
    match input.source.form() {
        MechanismForm::LinearGaussian { intercept, sigma, coefficients } => {
            let mut sorted = coefficients;
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            Some((intercept, sigma, sorted))
        }
        MechanismForm::Tabular { .. } => None,
    }
}

fn variable_of(input: &MechanismInput) -> &str {
    &input.declaration.output.variable_id
}

fn terms_of(input: &MechanismInput) -> Vec<ParameterTerm> {
    let Some((_, _, coefficients)) = linear_terms(input) else { return Vec::new() };
    let mut terms = vec![ParameterTerm::Intercept];
    terms.extend(coefficients.into_iter().map(|(name, _)| ParameterTerm::Coefficient(name)));
    terms
}

impl MechanismRevisionSession {
    #[allow(clippy::too_many_lines, reason = "one admission and assembly sequence")]
    pub(super) fn pool_joint(
        &self,
        request: &MechanismPoolingRequest,
        joint: &JointPoolingSpec,
        ledger: &EvidenceLedgerSession,
        ctx: &ExecutionContext,
    ) -> Result<PooledMechanismSet, Refusal> {
        use antecedent_core::reason_details::mechanism_composition as composition_detail;
        use antecedent_core::reason_details::mechanism_revision as detail;

        let specs: Vec<&super::PoolingMemberSpec> =
            std::iter::once(&request.parent).chain(&request.children).collect();
        publish_revision(
            Some(ctx),
            JOINT_CELL,
            "antecedent.mechanism_revision.MechanismRevisionSession.pool",
            super::identity::question(
                "antecedent.mechanism_revision.MechanismRevisionSession.pool",
                |d| {
                    d.field("request", request);
                },
            ),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                if joint.members.len() != specs.len() {
                    return Err(invalid("one joint member declaration per context, parent first"));
                }
                if specs
                    .iter()
                    .any(|s| !s.row_counts.is_empty() || s.log_sigma_standard_error.is_some())
                {
                    return Err(invalid(
                        "a joint pooling reads neither row counts nor a residual-scale error",
                    ));
                }
                // The versions, numbers and outputs of every context.
                let mut member_versions: Vec<Vec<MechanismVersionId>> = Vec::new();
                let mut member_inputs: Vec<Vec<MechanismInput>> = Vec::new();
                let mut member_outputs: Vec<Vec<ScientificQuantity>> = Vec::new();
                let mut member_evidence: Vec<Vec<SourceId>> = Vec::new();
                for (spec, extra) in specs.iter().zip(&joint.members) {
                    if spec.version != request.parent.version {
                        self.require_comparable(request.parent.version, spec.version)?;
                    }
                    let versions: Vec<MechanismVersionId> = std::iter::once(spec.version)
                        .chain(extra.more_versions.iter().copied())
                        .collect();
                    member_evidence.push(self.bound_evidence(&versions, &spec.evidence, ledger)?);
                    let mut inputs = Vec::new();
                    let mut outputs = Vec::new();
                    for version in &versions {
                        let declared = self
                            .lineage
                            .version(*version)
                            .ok_or_else(|| unbound(version.to_hex()))?;
                        let input =
                            self.inputs.get(version).ok_or_else(|| unbound(version.to_hex()))?;
                        if linear_terms(input).is_none() {
                            return Err(refusal_of(
                                antecedent_core::reason_code!("route_not_supported"),
                                "pool",
                                detail::JOINT_POOLING_FAMILY_UNSUPPORTED,
                                version.to_hex(),
                            ));
                        }
                        outputs.push(declared.declaration.output.clone());
                        inputs.push(input.clone());
                    }
                    member_versions.push(versions);
                    member_inputs.push(inputs);
                    member_outputs.push(outputs);
                }
                // The declared coordinates.
                let coordinates: Vec<ParameterId> = if let Some(list) = &joint.coordinates {
                    list.clone()
                } else {
                    let mut by_variable: BTreeMap<&str, &MechanismInput> = BTreeMap::new();
                    for input in &member_inputs[0] {
                        by_variable.insert(variable_of(input), input);
                    }
                    by_variable
                        .into_iter()
                        .flat_map(|(variable, input)| {
                            terms_of(input)
                                .into_iter()
                                .map(|term| ParameterId { mechanism: variable.to_owned(), term })
                                .collect::<Vec<_>>()
                        })
                        .collect()
                };
                let declaration = JointPoolingDeclaration {
                    coordinates: coordinates.iter().map(contract_coordinate).collect(),
                    between: match joint.between {
                        JointBetweenSpec::Fixed(_) => JointBetweenKind::Fixed,
                        JointBetweenSpec::EstimatedReml
                        | JointBetweenSpec::EstimatedDersimonianLaird => {
                            JointBetweenKind::EstimatedDiagonal
                        }
                    },
                    covariance_id: joint.covariance_id.clone(),
                };
                let mut gate_members: Vec<JointPoolingMember> = Vec::new();
                for index in 0..specs.len() {
                    let extra = &joint.members[index];
                    let mut supplied: Vec<JointPoolingCoordinate> = Vec::new();
                    for input in &member_inputs[index] {
                        for term in terms_of(input) {
                            supplied.push(contract_coordinate(&ParameterId {
                                mechanism: variable_of(input).to_owned(),
                                term,
                            }));
                        }
                    }
                    let variables: Vec<&str> =
                        member_inputs[index].iter().map(variable_of).collect();
                    let within_declared = match &extra.within {
                        JointWithinSpec::Supplied(_) => true,
                        JointWithinSpec::Derived { cross, independent_by_design } => {
                            variables.len() <= 1
                                || independent_by_design
                                    .as_ref()
                                    .is_some_and(|why| !why.trim().is_empty())
                                || variables.iter().enumerate().all(|(a, va)| {
                                    variables.iter().skip(a + 1).all(|vb| {
                                        cross.iter().any(|b| {
                                            (b.first == *va && b.second == *vb)
                                                || (b.first == *vb && b.second == *va)
                                        })
                                    })
                                })
                        }
                    };
                    gate_members.push(JointPoolingMember {
                        versions: member_versions[index].clone(),
                        outputs: member_outputs[index].clone(),
                        evidence: member_evidence[index].clone(),
                        coordinates: supplied,
                        within_declared,
                        dependence: extra.evidence_dependence.as_ref().map_or(
                            JointEvidenceDependence::Independent,
                            |description| JointEvidenceDependence::Declared {
                                description: description.clone(),
                            },
                        ),
                    });
                }
                let declared = match &request.assumption_id {
                    Some(assumption_id) => {
                        DeclaredExchangeability::Declared { assumption_id: assumption_id.clone() }
                    }
                    None => DeclaredExchangeability::Undeclared,
                };
                let admission = check_joint_pooling_admission(
                    ledger.ledger(),
                    &gate_members[0],
                    &gate_members[1..],
                    &declared,
                    &declaration,
                )
                .map_err(|r| from_contract(&r))?;

                // Every coordinate of every context is now known to be one of the declared ones.
                let index: BTreeMap<&ParameterId, usize> =
                    coordinates.iter().enumerate().map(|(i, c)| (c, i)).collect();
                let d = coordinates.len();
                let mut units: Vec<JointUnit> = Vec::new();
                let mut within_declaration: Vec<String> = Vec::new();
                let mut meanings: BTreeSet<&'static str> = BTreeSet::new();
                let mut meaning = UncertaintyMeaning::SamplingDistribution;
                for (m, inputs) in member_inputs.iter().enumerate() {
                    let mut estimate = vec![0.0; d];
                    for input in inputs {
                        let (intercept, _, coefficients) = linear_terms(input)
                            .ok_or_else(|| invalid("a linear-Gaussian mechanism"))?;
                        let variable = variable_of(input).to_owned();
                        estimate[index[&ParameterId {
                            mechanism: variable.clone(),
                            term: ParameterTerm::Intercept,
                        }]] = intercept;
                        for (name, value) in coefficients {
                            estimate[index[&ParameterId {
                                mechanism: variable.clone(),
                                term: ParameterTerm::Coefficient(name),
                            }]] = value;
                        }
                        if let Some(u) = &input.uncertainty {
                            meaning = u.meaning;
                            meanings.insert(match u.meaning {
                                UncertaintyMeaning::Posterior => "posterior",
                                UncertaintyMeaning::SamplingDistribution => "sampling_distribution",
                            });
                        }
                    }
                    if meanings.len() > 1 {
                        return Err(refusal_of(
                            antecedent_core::reason_code!("mechanism_composition_incoherent"),
                            "pool",
                            composition_detail::UNCERTAINTY_MEANING_MISMATCH,
                            "a posterior and a sampling covariance are not one law",
                        ));
                    }
                    let mut within = vec![0.0; d * d];
                    let local = |input: &MechanismInput,
                                 u: &MechanismUncertainty|
                     -> Result<Vec<(usize, usize, f64)>, Refusal> {
                        let k = u.parameters.len();
                        if k * k != u.covariance.len() || k != terms_of(input).len() {
                            return Err(invalid(
                                "a reported covariance must cover every parameter of its mechanism",
                            ));
                        }
                        let mut entries = Vec::with_capacity(k * k);
                        for (a, ta) in u.parameters.iter().enumerate() {
                            for (b, tb) in u.parameters.iter().enumerate() {
                                let ia = index.get(&ParameterId {
                                    mechanism: variable_of(input).to_owned(),
                                    term: ta.clone(),
                                });
                                let ib = index.get(&ParameterId {
                                    mechanism: variable_of(input).to_owned(),
                                    term: tb.clone(),
                                });
                                let (Some(ia), Some(ib)) = (ia, ib) else {
                                    return Err(invalid(
                                        "a reported covariance names an unknown parameter",
                                    ));
                                };
                                entries.push((*ia, *ib, u.covariance[a * k + b]));
                            }
                        }
                        Ok(entries)
                    };
                    match &joint.members[m].within {
                        JointWithinSpec::Supplied(matrix) => {
                            within.clone_from(matrix);
                            if matrix.len() == d * d {
                                for input in inputs {
                                    let Some(u) = &input.uncertainty else { continue };
                                    for (ia, ib, own) in local(input, u)? {
                                        let supplied = matrix[ia * d + ib];
                                        if (supplied - own).abs() > 1e-9 * (1.0 + own.abs()) {
                                            return Err(refusal_of(
                                                antecedent_core::reason_code!(
                                                    "mechanism_composition_incoherent"
                                                ),
                                                "pool",
                                                composition_detail::UNCERTAINTY_MARGINAL_INCONSISTENT_WITH_JOINT,
                                                variable_of(input).to_owned(),
                                            ));
                                        }
                                    }
                                }
                            }
                            within_declaration.push("supplied".to_owned());
                        }
                        JointWithinSpec::Derived { cross, independent_by_design } => {
                            for input in inputs {
                                let u = input.uncertainty.as_ref().ok_or_else(|| {
                                    invalid("a derived within-context covariance needs each mechanism's reported covariance")
                                })?;
                                for (ia, ib, value) in local(input, u)? {
                                    within[ia * d + ib] = value;
                                }
                            }
                            for block in cross {
                                let cols = block.second_parameters.len();
                                if block.values.len() != block.first_parameters.len() * cols {
                                    return Err(invalid("a cross block is rows by columns"));
                                }
                                for (r, ta) in block.first_parameters.iter().enumerate() {
                                    for (c, tb) in block.second_parameters.iter().enumerate() {
                                        let ia = index.get(&ParameterId {
                                            mechanism: block.first.clone(),
                                            term: ta.clone(),
                                        });
                                        let ib = index.get(&ParameterId {
                                            mechanism: block.second.clone(),
                                            term: tb.clone(),
                                        });
                                        let (Some(ia), Some(ib)) = (ia, ib) else {
                                            return Err(invalid(
                                                "a cross block names an unknown parameter",
                                            ));
                                        };
                                        within[ia * d + ib] = block.values[r * cols + c];
                                        within[ib * d + ia] = block.values[r * cols + c];
                                    }
                                }
                            }
                            within_declaration.push(format!(
                                "derived;cross_blocks={};independent_by_design={}",
                                cross.len(),
                                independent_by_design.as_deref().unwrap_or("")
                            ));
                        }
                    }
                    units.push(JointUnit { estimate, within });
                }
                let between = match &joint.between {
                    JointBetweenSpec::Fixed(matrix) => JointBetween::Fixed(matrix.clone()),
                    JointBetweenSpec::EstimatedReml => {
                        JointBetween::EstimatedDiagonal(DiagonalEstimator::Reml)
                    }
                    JointBetweenSpec::EstimatedDersimonianLaird => {
                        JointBetween::EstimatedDiagonal(DiagonalEstimator::DerSimonianLaird)
                    }
                };
                let total = units.len().checked_mul(d);
                let ops = total
                    .and_then(square)
                    .and_then(|t| t.checked_mul(u64::try_from(d).ok()?))
                    .and_then(|t| {
                        t.checked_add(
                            u64::try_from(units.len())
                                .ok()?
                                .checked_mul(square(d)?.checked_mul(u64::try_from(d).ok()?)?)?,
                        )
                    });
                let bytes = total.and_then(square).and_then(|t| t.checked_mul(24));
                let _lease = admit(ctx, ops, bytes, "joint partial pooling")?;
                let pooled =
                    pool_joint(&units[0], &units[1..], request.exchangeability, &between, ctx)
                        .map_err(|e| joint_refusal(&e))?;
                let premises = JointPoolingPremisesWire::new(
                    &admission,
                    &member_evidence,
                    request.exchangeability,
                    &between,
                    meaning,
                    within_declaration,
                    &units,
                )
                .map_err(|e| super::artifact_refusal(&e))?;
                let state = JointState {
                    admission: admission.clone(),
                    pooled,
                    coordinates,
                    premises,
                    exchangeability: request.exchangeability,
                    member_inputs: member_inputs.clone(),
                    member_outputs,
                    parent: units[0].clone(),
                };
                let pooled = scalar_view(&state)?;
                Ok(PooledMechanismSet {
                    admission: admission.admission.clone(),
                    pooled,
                    parent: member_inputs[0][0].clone(),
                    children: member_inputs[1..].iter().map(|m| m[0].clone()).collect(),
                    premises: None,
                    lineage: self.lineage.clone(),
                    parent_version: request.parent.version,
                    child_versions: request.children.iter().map(|c| c.version).collect(),
                    evidence: {
                        let mut all: Vec<SourceId> =
                            member_evidence.iter().flatten().copied().collect();
                        all.sort_unstable();
                        all.dedup();
                        all
                    },
                    joint: Some(Box::new(state)),
                })
            },
        )
    }
}

/// The pooled mechanism `k` of context `member`: the pooled means and the full marginal posterior
/// covariance over its own parameters (off-diagonal included).
fn marginal_input(state: &JointState, member: usize, k: usize) -> Result<MechanismInput, Refusal> {
    let (mean, cov) =
        state.posterior(member).ok_or_else(|| invalid(format!("no context {member}")))?;
    let d = state.coordinates.len();
    let template = state.member_inputs[member]
        .get(k)
        .ok_or_else(|| invalid(format!("no mechanism {k} in context {member}")))?;
    let variable = variable_of(template).to_owned();
    let (_, sigma, coefficients) =
        linear_terms(template).ok_or_else(|| invalid("a linear-Gaussian mechanism"))?;
    let idx = |term: &ParameterTerm| {
        state
            .index_of(&variable, term)
            .ok_or_else(|| invalid("a pooled parameter is not a coordinate"))
    };
    let intercept = mean[idx(&ParameterTerm::Intercept)?];
    let mut pooled_coefficients = Vec::new();
    for (name, _) in &coefficients {
        pooled_coefficients
            .push((name.clone(), mean[idx(&ParameterTerm::Coefficient(name.clone()))?]));
    }
    let terms = terms_of(template);
    let width = terms.len();
    let mut covariance = vec![0.0; width * width];
    for (a, ta) in terms.iter().enumerate() {
        for (b, tb) in terms.iter().enumerate() {
            covariance[a * width + b] = cov[idx(ta)? * d + idx(tb)?];
        }
    }
    let mut input = template.clone();
    input.source =
        MechanismSource::FittedLinear { intercept, sigma, coefficients: pooled_coefficients };
    input.uncertainty = Some(MechanismUncertainty {
        meaning: UncertaintyMeaning::Posterior,
        parameters: terms,
        covariance,
    });
    input.declaration.artifact_id =
        format!("mechanism_joint_partial_pooling:{}", state.admission.identity().to_hex());
    Ok(input)
}

/// The scalar summary of a joint pooling: the first pooled variable's marginal mechanisms and the
/// per-coordinate between-context variance, common mean, own weights and standard errors.
fn scalar_view(state: &JointState) -> Result<PooledMechanisms, Refusal> {
    let contexts = state.member_inputs.len();
    let mut forms = Vec::with_capacity(contexts);
    let mut posteriors = Vec::with_capacity(contexts);
    for member in 0..contexts {
        let input = marginal_input(state, member, 0)?;
        let uncertainty = input.uncertainty.clone().ok_or_else(|| invalid("a posterior law"))?;
        forms.push((input.source.form(), uncertainty));
        posteriors.push(state.posterior(member).ok_or_else(|| invalid("a context posterior"))?);
    }
    let template = &state.member_inputs[0][0];
    let variable = variable_of(template).to_owned();
    let d = state.coordinates.len();
    let (common, common_covariance) =
        (&state.pooled.common_mean, &state.pooled.common_mean_covariance);
    let mut terms = Vec::new();
    for term in terms_of(template) {
        let idx = state
            .index_of(&variable, &term)
            .ok_or_else(|| invalid("a pooled parameter is not a coordinate"))?;
        terms.push(JointScalarView {
            target: match &term {
                ParameterTerm::Intercept => PoolingTarget::Intercept,
                ParameterTerm::Coefficient(parent) => PoolingTarget::Coefficient(parent.clone()),
            },
            tau_squared: state.pooled.between[idx * d + idx],
            common_mean: common[idx],
            common_mean_standard_error: common_covariance[idx * d + idx].sqrt(),
            own_weights: (0..contexts)
                .map(|member| {
                    state
                        .unit_of(member)
                        .and_then(|u| state.pooled.own_weights.get(u))
                        .map_or(1.0, |b| b[idx * d + idx])
                })
                .collect(),
            posterior_standard_errors: posteriors
                .iter()
                .map(|(_, c)| c[idx * d + idx].sqrt())
                .collect(),
        });
    }
    Ok(PooledMechanisms::from_joint_marginals(state.exchangeability, forms, terms))
}

impl JointState {
    /// The posterior mean and covariance of context `member` (parent first). Under
    /// children-around-parent the parent is returned as it came in.
    fn posterior(&self, member: usize) -> Option<(Vec<f64>, Vec<f64>)> {
        match self.exchangeability {
            super::ModelExchangeability::ParentAndChildren => self.pooled.marginal(&[member]).ok(),
            super::ModelExchangeability::ChildrenAroundParent => {
                if member == 0 {
                    Some((self.parent.estimate.clone(), self.parent.within.clone()))
                } else {
                    self.pooled.marginal(&[member - 1]).ok()
                }
            }
        }
    }

    /// The unit index of a context in the joint posterior, `None` for an unpooled parent.
    fn unit_of(&self, member: usize) -> Option<usize> {
        match self.exchangeability {
            super::ModelExchangeability::ParentAndChildren => Some(member),
            super::ModelExchangeability::ChildrenAroundParent => member.checked_sub(1),
        }
    }

    fn index_of(&self, variable: &str, term: &ParameterTerm) -> Option<usize> {
        self.coordinates.iter().position(|c| c.mechanism == variable && &c.term == term)
    }
}

/// The aligned joint posterior of a joint pooling: the ordered coordinates, and for every context
/// the posterior mean and the covariance over all of them, with the covariance between contexts.
#[derive(Clone, Copy, Debug)]
pub struct JointPosterior<'a> {
    state: &'a JointState,
}

impl<'a> JointPosterior<'a> {
    /// What the joint admission granted.
    #[must_use]
    pub fn admission(self) -> &'a JointPoolingAdmission {
        &self.state.admission
    }

    /// The exchangeability the pooling declared.
    #[must_use]
    pub fn exchangeability(self) -> super::ModelExchangeability {
        self.state.exchangeability
    }

    /// The ordered coordinates.
    #[must_use]
    pub fn coordinates(self) -> &'a [ParameterId] {
        &self.state.coordinates
    }

    /// The posterior mean and covariance (row-major over the coordinates) of context `member`,
    /// parent first.
    #[must_use]
    pub fn posterior(self, member: usize) -> Option<(Vec<f64>, Vec<f64>)> {
        self.state.posterior(member)
    }

    /// The posterior covariance between the parameters of contexts `a` and `b` (rows: `a`),
    /// created by their common mean. `None` for a context that is not an exchangeable unit.
    #[must_use]
    pub fn cross_covariance(self, a: usize, b: usize) -> Option<Vec<f64>> {
        let state = self.state;
        let (ua, ub) = (state.unit_of(a)?, state.unit_of(b)?);
        let d = state.coordinates.len();
        let total = state.pooled.total_dimension();
        let mut out = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                out[i * d + j] = state.pooled.joint_covariance[(ua * d + i) * total + ub * d + j];
            }
        }
        Some(out)
    }

    /// The between-context covariance used.
    #[must_use]
    pub fn between_covariance(self) -> &'a [f64] {
        &self.state.pooled.between
    }

    /// The posterior mean and covariance of the common mean.
    #[must_use]
    pub fn common_mean(self) -> (&'a [f64], &'a [f64]) {
        (&self.state.pooled.common_mean, &self.state.pooled.common_mean_covariance)
    }

    /// The own-weight matrix `B` of context `member`.
    #[must_use]
    pub fn own_weights(self, member: usize) -> Option<&'a [f64]> {
        self.state.pooled.own_weights.get(self.state.unit_of(member)?).map(Vec::as_slice)
    }
}

impl PooledMechanismSet {
    /// The joint posterior of a joint pooling; `None` for a scalar pooling.
    #[must_use]
    pub fn joint(&self) -> Option<JointPosterior<'_>> {
        self.joint.as_deref().map(|state| JointPosterior { state })
    }

    /// The number of contexts (parent first) of the pooling.
    #[must_use]
    pub fn member_count(&self) -> usize {
        self.children.len() + 1
    }

    /// The pooled mechanisms of context `member` (parent first), one per pooled variable, with the
    /// pooled means and the *full* posterior covariance block of each (off-diagonal included).
    ///
    /// # Errors
    /// A pooling that is not joint or a context that does not exist.
    pub fn member_mechanisms(&self, member: usize) -> Result<Vec<MechanismInput>, Refusal> {
        let state = self.joint.as_ref().ok_or_else(|| invalid("the pooling is not joint"))?;
        let count = state.member_inputs.get(member).map_or(0, Vec::len);
        if count == 0 {
            return Err(invalid(format!("no context {member}")));
        }
        (0..count).map(|k| marginal_input(state, member, k)).collect()
    }

    /// The dependence a composition of `variables` in context `member` needs, from the pooled
    /// joint posterior: one cross-covariance block per pair of variables.
    ///
    /// A pair that includes a variable the pooling does not cover is a zero block only when the
    /// caller names that variable in `independent_of` with its parameter terms, an explicit and
    /// recorded declaration; a variable that is neither pooled nor declared independent is
    /// refused, and the cross terms are never dropped.
    ///
    /// # Errors
    /// A pooling that is not joint, a context that does not exist, or a variable the pooling
    /// cannot represent.
    pub fn dependence_for(
        &self,
        member: usize,
        variables: &[String],
        independent_of: &[(String, Vec<ParameterTerm>)],
    ) -> Result<DependenceInput, Refusal> {
        let state = self.joint.as_ref().ok_or_else(|| invalid("the pooling is not joint"))?;
        let (_, cov) =
            state.posterior(member).ok_or_else(|| invalid(format!("no context {member}")))?;
        let d = state.coordinates.len();
        let pooled: BTreeMap<String, Vec<ParameterTerm>> = state.member_inputs[member]
            .iter()
            .map(|input| (variable_of(input).to_owned(), terms_of(input)))
            .collect();
        let unsupported = |variable: &str| {
            refusal_of(
                antecedent_core::reason_code!("joint_law_required"),
                "pool",
                antecedent_core::reason_details::mechanism_revision::JOINT_POOLING_REPRESENTATION_UNSUPPORTED,
                variable.to_owned(),
            )
        };
        let mut terms: Vec<&[ParameterTerm]> = Vec::new();
        for variable in variables {
            if let Some(t) = pooled.get(variable) {
                terms.push(t);
            } else if let Some((_, t)) = independent_of.iter().find(|(n, _)| n == variable) {
                terms.push(t);
            } else {
                return Err(unsupported(variable));
            }
        }
        let mut blocks = Vec::new();
        for a in 0..variables.len() {
            for b in (a + 1)..variables.len() {
                let (rows, cols) = (terms[a].len(), terms[b].len());
                let mut values = vec![0.0; rows * cols];
                if pooled.contains_key(&variables[a]) && pooled.contains_key(&variables[b]) {
                    for (r, ta) in terms[a].iter().enumerate() {
                        for (c, tb) in terms[b].iter().enumerate() {
                            let ia = state.index_of(&variables[a], ta);
                            let ib = state.index_of(&variables[b], tb);
                            let (Some(ia), Some(ib)) = (ia, ib) else {
                                return Err(unsupported(&variables[a]));
                            };
                            values[r * cols + c] = cov[ia * d + ib];
                        }
                    }
                }
                blocks.push(CrossCovarianceBlock {
                    first: variables[a].clone(),
                    second: variables[b].clone(),
                    first_parameters: terms[a].to_vec(),
                    second_parameters: terms[b].to_vec(),
                    values,
                });
            }
        }
        Ok(DependenceInput::CrossCovariance { blocks })
    }

    /// The joint posterior of the contexts `members` (parent first; the parent is not a unit under
    /// children-around-parent) as aligned joint rows: a [`DistributionArtifact`] with one column
    /// per context and coordinate, moment matched so that the rows' mean and `1/n` covariance are
    /// the pooled ones. The rows are what the decision and design-ranking contracts read as a
    /// belief; nothing here values a decision.
    ///
    /// # Errors
    /// A pooling that is not joint, a context that is not an exchangeable unit, `draws` not above
    /// the number of columns, a quote the execution cannot admit, or cancellation.
    pub fn joint_law(
        &self,
        members: &[usize],
        draws: usize,
        ctx: &ExecutionContext,
    ) -> Result<DistributionArtifact, Refusal> {
        check_cancelled(ctx)?;
        let state = self.joint.as_ref().ok_or_else(|| invalid("the pooling is not joint"))?;
        publish_revision(
            Some(ctx),
            JOINT_CELL,
            "antecedent.mechanism_revision.PooledMechanismSet.joint_law",
            super::identity::question(
                "antecedent.mechanism_revision.PooledMechanismSet.joint_law",
                |d| {
                    d.field("pooling", self);
                    d.field("members", members);
                    d.field("draws", &draws);
                },
            ),
            |scoped| {
                let ctx = scoped.unwrap_or(ctx);
                let draws_invalid = |why: &str| {
                    refusal_of(
                        antecedent_core::reason_code!("invalid_argument"),
                        "pool",
                        antecedent_core::reason_details::mechanism_revision::JOINT_POOLING_DRAWS_INVALID,
                        why.to_owned(),
                    )
                };
                let units: Vec<usize> = members
                    .iter()
                    .map(|m| {
                        state.unit_of(*m).ok_or_else(|| {
                            draws_invalid("a context that is not an exchangeable unit")
                        })
                    })
                    .collect::<Result<_, _>>()?;
                let (mean, cov) = state.pooled.marginal(&units).map_err(|e| joint_refusal(&e))?;
                let d = state.coordinates.len();
                let width = units.len() * d;
                let cells = draws.checked_mul(width).and_then(|c| u64::try_from(c).ok());
                let ops = cells.and_then(|c| c.checked_mul(u64::try_from(width).ok()?));
                let bytes = cells.and_then(|c| c.checked_mul(24));
                let _lease = admit(ctx, ops, bytes, "joint partial pooling rows")?;
                let identity = state.admission.identity().to_hex();
                let mut quantities = Vec::with_capacity(width);
                let mut keys = Vec::with_capacity(width);
                for &member in members {
                    for coordinate in &state.coordinates {
                        let position = state.member_inputs[member]
                            .iter()
                            .position(|i| variable_of(i) == coordinate.mechanism)
                            .ok_or_else(|| draws_invalid("a coordinate of an unpooled variable"))?;
                        let mut quantity = state.member_outputs[member][position].clone();
                        quantity.functional_id =
                            format!("mechanism_parameter:{}", term_label(&coordinate.term));
                        keys.push(format!(
                            "{identity}|{member}|{}|{}",
                            coordinate.mechanism,
                            term_label(&coordinate.term)
                        ));
                        quantities.push(quantity);
                    }
                }
                let rows = joint_posterior_rows(&mean, &cov, &keys, draws, ctx)
                    .map_err(|e| joint_refusal(&e))?;
                let provenance = DistributionProvenance {
                    source_id: identity.clone(),
                    provider_id: "antecedent.mechanism_revision.joint_partial_pooling".to_owned(),
                    rng_id: "moment_matched_gaussian".to_owned(),
                    snapshot_id: identity,
                    causal_contract_id: "none_declared".to_owned(),
                };
                let law_identity = DistributionIdentity::new(
                    DistributionMeaningWire::ParameterPosterior,
                    &quantities,
                    DrawAlignment::Joint,
                    provenance,
                )
                .map_err(|e| draws_invalid(&e.to_string()))?;
                // The posterior rests on the fit sources the admission bound for
                // every member. That set is declared, and empty when no member
                // named a source.
                let evidence =
                    LawEvidence::declared(self.evidence.iter().map(SourceId::digest).collect());
                DistributionArtifact::new(
                    DistributionMetadata {
                        version: 1,
                        identity: law_identity,
                        axes: ["draw".to_owned(), "quantity".to_owned()],
                        shape: [draws, width],
                        weights: None,
                        supported: None,
                        calibration: DistributionCalibration::NotMeasured,
                        trust: DistributionTrust::Unverified,
                        legacy_posterior: None,
                        legacy_bindings: None,
                    },
                    rows,
                )
                .map(|artifact| artifact.with_evidence(evidence))
                .map_err(|e| draws_invalid(&e.to_string()))
            },
        )
    }
}
