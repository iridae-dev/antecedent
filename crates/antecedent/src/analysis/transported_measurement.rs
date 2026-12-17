//! A measurement model carried to another population under a declared invariance
//! premise, applied through the existing corrected-functional entry points.
//!
//! A [`MeasurementModel`] is established for one population: its sensitivity and
//! specificity, confusion matrix or error variance were learned on a validation sample
//! there, and the prepare checks of [`StudyBuilder::measurement_model`] refuse data from
//! any other population. Carrying the parameters is a transport claim. This module makes
//! it only when the caller declares the premise, and returns the corrected functional
//! together with the typed receipt that says how the model reached the target:
//!
//! 1. [`transport_measurement`] runs the library's transport decision
//!    ([`transport_measurement_model`]) for the population, regime and arm of the analysis
//!    binding. A model established for the target is used as is; otherwise a
//!    [`PopulationErrorStructure::Invariant`] declaration that names every error
//!    parameter the route uses re-binds the source model; a differential declaration
//!    never borrows another population's rates; no declaration refuses naming the premise.
//! 2. [`transport_measurement_estimate`] then prepares and estimates the corrected
//!    functional on the re-bound model through the existing facade entry
//!    ([`StudyBuilder::measurement_model`] and `PreparedMeasurementModel::estimate`), so
//!    every prepare check (construct, regime, arm, representation, assumed structure,
//!    route) still runs against the re-bound model.
//! 3. The result is a [`TransportedMeasurementEstimate`]: the estimate, the
//!    [`TransportReceipt`] and its identity. The corrected value is never presented as
//!    native to the target when a parameter was carried ([`TransportReceipt::carried`]).
//!
//! # What is and is not claimed
//!
//! The invariance premise is declared, never tested. Only the parameter estimation
//! uncertainty the correction already propagates is reported; the uncertainty of the
//! premise itself is not propagated, the standard error is conditional on the premise
//! and uncalibrated, and the interval route is not supported
//! ([`TransportedMeasurementEstimate::interval`]).
//!
//! # Export and consumption
//!
//! [`TransportedMeasurementEstimate::export`] writes the existing measurement-model
//! artifact of the re-bound model (the same bytes [`MeasurementEstimate::export`] writes,
//! consumed by `consume_measurement_model_artifact`). That artifact does not contain the
//! transport receipt. A consumer that holds the source models and the declaration
//! re-derives the receipt with [`verify_measurement_transport`], which recomputes the
//! transport and refuses when the identity it retained is not the recomputed one
//! (`measurement_model.transport_receipt_mismatch`); a receipt is never trusted from a
//! stored copy.
//!
//! # Refresh with outcome-only data
//!
//! A transported model is derived, never stored back. New validation data in the source
//! population is a new [`MeasurementModel`] with a new identity: call
//! [`transport_measurement_estimate`] again and the receipt and estimate are recomputed.
//! Outcome-only data from the target population carries no validation information; pass it
//! as a new [`MeasurementInput`] and it is corrected under the same receipt.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::measurement::LatentPosteriorTrust;
use antecedent_contract::{ExternalScientificObject, ExternalTrustState};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    CorrectedFunctionalRecord, MeasurementInference, MeasurementModel, MeasurementRoute,
    ParameterUncertainty,
};
use antecedent_estimate::measurement::{DataBinding, MeasurementError};
pub use antecedent_estimate::measurement_transport::{
    ErrorParameter, InvarianceDeclaration, MEASUREMENT_INVARIANCE_ASSUMPTION,
    PopulationErrorStructure, TransportBasis, TransportReceipt, TransportedCorrection,
    TransportedMeasurementModel,
};

// Differential error pooled across validated populations and carried to the target with the
// between-population heterogeneity propagated (the invariance premise's uncertainty).
pub use antecedent_estimate::measurement_transport_pooled::{
    PooledDifferentialCorrection, PooledDifferentialRequest, PooledRate, PopulationValidation,
};

use super::StudyBuilder;
use super::composition_verification::{
    ClaimStanding, CompositionNode, NodeKind, TrustStanding, library_transported_node,
    library_transported_standing,
};
use super::measurement_model::{
    MeasurementAnalysisBinding, MeasurementEstimate, MeasurementInput, MeasurementModelRefusal,
};

/// Correct the target's recorded prevalence with sensitivity and specificity pooled across
/// differentially validated populations.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_estimate::measurement_transport_pooled::transport_pooled_differential_prevalence`].
///
/// # Errors
/// Fewer than two sources, a source labelled as the target, a repeated source, an empty
/// validation margin, a target sample with no rows or more positives than rows, fewer than
/// 1000 draws, more than five percent of draws with a non-positive Youden index (the pooled
/// rates leave the target unidentified), admission or cancellation.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled PooledDifferentialTransport route, which calls this kernel function with the same inputs"
)]
pub fn transport_pooled_differential_prevalence(
    request: antecedent_estimate::measurement_transport_pooled::PooledDifferentialRequest<'_>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<
    antecedent_estimate::measurement_transport_pooled::PooledDifferentialCorrection,
    antecedent_estimate::EstimationError,
> {
    antecedent_estimate::measurement_transport_pooled::transport_pooled_differential_prevalence(
        request, ctx,
    )
}

/// Order of refusal: well-formed models, target model, declaration present, declaration
/// names the source and target, regime unchanged, route has something to carry, error
/// structure poolable across populations, every required parameter declared invariant.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_estimate::measurement_transport::transport_measurement_model`].
///
/// # Errors
/// A coded `MeasurementError` naming the unmet premise; no model is issued.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled MeasurementModelTransport route, which calls this kernel function with the same inputs"
)]
pub fn transport_measurement_model(
    models: &[antecedent_core::measurement_model::MeasurementModel],
    structure: Option<&antecedent_estimate::measurement_transport::PopulationErrorStructure>,
    data: &antecedent_estimate::measurement::DataBinding,
) -> Result<
    antecedent_estimate::measurement_transport::TransportedMeasurementModel,
    antecedent_estimate::measurement::MeasurementError,
> {
    antecedent_estimate::measurement_transport::transport_measurement_model(models, structure, data)
}

/// Detail of a retained receipt identity that is not the recomputed one.
pub const DETAIL_TRANSPORT_RECEIPT_MISMATCH: &str =
    antecedent_core::reason_details::measurement_model::TRANSPORT_RECEIPT_MISMATCH;

fn remedy_of(detail: &str) -> Option<&'static str> {
    Some(match detail {
        antecedent_core::reason_details::measurement_model::INVARIANCE_PREMISE_REQUIRED => {
            "declare that the error parameters are invariant from a named source population, \
             declare the error differential by population, or establish a validation sample in \
             the target population"
        }
        antecedent_core::reason_details::measurement_model::INVARIANCE_NOT_DECLARED => {
            "name every error parameter the correction uses as invariant; a premise about one \
             parameter does not support a correction that uses another"
        }
        antecedent_core::reason_details::measurement_model::INVARIANCE_TARGET_MISMATCH => {
            "declare the invariance between the source population and the analysis population"
        }
        antecedent_core::reason_details::measurement_model::INVARIANCE_SOURCE_UNKNOWN => {
            "name a source population that has an established measurement model"
        }
        antecedent_core::reason_details::measurement_model::DIFFERENTIAL_POPULATION_UNESTABLISHED => {
            "establish a validation sample in the target population; another population's \
             rates are not borrowed under a differential structure"
        }
        antecedent_core::reason_details::measurement_model::DIFFERENTIAL_AXIS_UNSUPPORTED => {
            "an error declared to depend on population or time is not carried by an \
             invariance premise; establish a model for the target"
        }
        antecedent_core::reason_details::measurement_model::REGIME_MISMATCH => {
            "the premise covers the population only; supply a model established for the \
             analysis regime"
        }
        antecedent_core::reason_details::measurement_model::ARM_MISMATCH => {
            "the premise covers the population only; supply a model established for the \
             analysis arm"
        }
        antecedent_core::reason_details::measurement_model::NOTHING_TO_TRANSPORT => {
            "correct the target data with its own replicates instead of carrying parameters"
        }
        antecedent_core::reason_details::measurement_model::POSTERIOR_BOUND_TO_SNAPSHOT => {
            "an external posterior is bound to its source snapshot; request a posterior for \
             the target population from the provider"
        }
        antecedent_core::reason_details::measurement_model::NO_MODEL => {
            "supply the measurement model established for a source population"
        }
        _ => return None,
    })
}

fn lift(error: &MeasurementError) -> MeasurementModelRefusal {
    MeasurementModelRefusal {
        code: error.code,
        detail: error.detail.to_owned(),
        message: error.message.clone(),
        remedy: remedy_of(error.detail).map(str::to_owned),
    }
}

fn data_binding(binding: &MeasurementAnalysisBinding) -> DataBinding {
    DataBinding {
        population_id: binding.population_id.clone(),
        regime_id: binding.regime_id.clone(),
        arm_id: binding.arm_id.clone(),
        representation: binding.representation.clone(),
    }
}

/// The established models, each by its model identity, in the order given.
struct ModelsIdentity<'a>(&'a [MeasurementModel]);

impl crate::analysis::supplied_identity::Canonical for ModelsIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.word(self.0.len() as u64);
        for model in self.0 {
            out.text(&model.model_id).bytes(model.identities().model.as_bytes());
        }
    }
}

/// The error structure a transport declares, every field.
struct StructureIdentity<'a>(Option<&'a PopulationErrorStructure>);

impl crate::analysis::supplied_identity::Canonical for StructureIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match self.0 {
            None => {
                out.text("absent");
            }
            Some(PopulationErrorStructure::Invariant(declaration)) => {
                out.text("invariant").text(&declaration.source_population);
                out.text(&declaration.target_population).text(&declaration.declarer);
                // A set ordered by the parameter's own order, which its name identifies.
                out.sorted_set(
                    declaration.invariant.iter().copied().collect(),
                    |out, parameter| {
                        out.text(parameter.as_str());
                    },
                );
            }
            Some(PopulationErrorStructure::Differential { declarer }) => {
                out.text("differential").text(declarer);
            }
        }
    }
}

fn encode_representation(
    out: &mut antecedent_core::CanonicalWriter,
    representation: &antecedent_core::measurement_model::RepresentationVersion,
) {
    out.text(&representation.coordinate_system_id).word(u64::from(representation.version));
}

/// The analysis binding: the construct, population, regime, arm, representation, its mapping
/// and the assumed error structure.
struct BindingIdentity<'a>(&'a MeasurementAnalysisBinding);

impl crate::analysis::supplied_identity::Canonical for BindingIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        use crate::analysis::supplied_identity::unencodable;
        use antecedent_core::measurement_model::{ErrorStructure, MappingSemantics};
        let binding = self.0;
        out.text(&binding.construct_id).text(&binding.population_id).text(&binding.regime_id);
        out.opt_text(binding.arm_id.as_deref());
        encode_representation(out, &binding.representation);
        match &binding.representation_mapping {
            Some(mapping) => {
                out.presence(true);
                encode_representation(out, &mapping.from);
                encode_representation(out, &mapping.to);
                out.text(&mapping.mapping_id);
                match &mapping.semantics {
                    MappingSemantics::CoordinateRelabeling => {
                        out.text("coordinate_relabeling");
                    }
                    MappingSemantics::InterventionPreserving { evidence_id } => {
                        out.text("intervention_preserving").text(evidence_id);
                    }
                    _ => unencodable(out, "representation mapping semantics"),
                }
            }
            None => {
                out.presence(false);
            }
        }
        match binding.assumed_structure {
            ErrorStructure::NonDifferential => {
                out.text("non_differential");
            }
            ErrorStructure::Differential(axis) => {
                out.text("differential").text(axis.as_str());
            }
            _ => unencodable(out, "error structure"),
        }
    }
}

/// The question of one model transport: the established models, the declared structure and the
/// analysis binding.
fn model_question(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
) -> [u8; 32] {
    let mut declaration = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.transported_measurement.model.v2",
    );
    declaration.field("models", &ModelsIdentity(models));
    declaration.field("structure", &StructureIdentity(structure));
    declaration.field("binding", &BindingIdentity(binding));
    declaration.finish()
}

/// The question of one transported estimate: [`model_question`]'s inputs and the route's data.
fn estimate_question(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
    input: &MeasurementInput,
) -> [u8; 32] {
    let mut declaration = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.transported_measurement.estimate.v2",
    );
    declaration.field("models", &ModelsIdentity(models));
    declaration.field("structure", &StructureIdentity(structure));
    declaration.field("binding", &BindingIdentity(binding));
    declaration.field("input", &super::measurement_model::InputIdentity(input));
    declaration.finish()
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::measurement_model::{ErrorStructure, RepresentationVersion};

    fn binding(population: &str) -> MeasurementAnalysisBinding {
        MeasurementAnalysisBinding {
            construct_id: "c".into(),
            population_id: population.into(),
            regime_id: "r".into(),
            arm_id: None,
            representation: RepresentationVersion { coordinate_system_id: "s".into(), version: 1 },
            representation_mapping: None,
            assumed_structure: ErrorStructure::NonDifferential,
        }
    }

    #[test]
    fn invariant_parameter_membership_and_provenance_are_bound() {
        use antecedent_estimate::measurement_transport::{ErrorParameter, InvarianceDeclaration};
        let mut cases = Vec::new();
        let parameters = [ErrorParameter::Sensitivity, ErrorParameter::Specificity];
        for mask in 0u8..4 {
            for reverse in [false, true] {
                let mut values: Vec<_> = parameters
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, value)| (mask & (1 << i) != 0).then_some(value))
                    .collect();
                if reverse {
                    values.reverse();
                }
                if let Some(first) = values.first().copied() {
                    values.push(first);
                }
                for declarer in ["analyst", "reviewer"] {
                    let structure = PopulationErrorStructure::Invariant(
                        InvarianceDeclaration::new("a", "b", declarer, &values),
                    );
                    cases.push((
                        (mask, declarer),
                        model_question(&[], Some(&structure), &binding("b")),
                    ));
                }
            }
        }
        for (left, a) in &cases {
            for (right, b) in &cases {
                assert_eq!(left == right, a == b, "measurement_invariant_set_and_declarer");
            }
        }
        let source = super::measurement_fixture::model("a", 0.8, 0.7);
        let target = MeasurementAnalysisBinding {
            construct_id: "construct:disease".into(),
            population_id: "b".into(),
            regime_id: "observational".into(),
            arm_id: None,
            representation: super::measurement_fixture::scalar(),
            representation_mapping: None,
            assumed_structure: ErrorStructure::NonDifferential,
        };
        let both = PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
            "a",
            "b",
            "analyst",
            &parameters,
        ));
        let carried = transport_measurement_in(
            std::slice::from_ref(&source),
            Some(&both),
            &target,
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
        let expected = carried.receipt().identity.to_hex();
        assert!(
            verify_measurement_transport(
                std::slice::from_ref(&source),
                Some(&both),
                &target,
                &expected
            )
            .is_ok(),
            "measurement_replay"
        );
        let missing = PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
            "a",
            "b",
            "analyst",
            &[ErrorParameter::Sensitivity],
        ));
        let error = transport_measurement_in(
            &[source],
            Some(&missing),
            &target,
            &ExecutionContext::for_tests(1),
        )
        .unwrap_err();
        assert_eq!(
            error.detail,
            antecedent_core::reason_details::measurement_model::INVARIANCE_NOT_DECLARED,
            "measurement_missing_premise"
        );
    }

    #[test]
    fn the_transport_questions_bind_the_binding_structure_and_data() {
        let model = |population: &str| model_question(&[], None, &binding(population));
        assert_eq!(model("a"), model("a"));
        assert_ne!(model("a"), model("b"));
        let differential = PopulationErrorStructure::Differential { declarer: "d".into() };
        assert_ne!(model("a"), model_question(&[], Some(&differential), &binding("a")));
        let estimate = |events: u64| {
            estimate_question(
                &[],
                None,
                &binding("a"),
                &MeasurementInput::BinaryPrevalence { events, total: 10 },
            )
        };
        assert_eq!(estimate(3), estimate(3));
        assert_ne!(estimate(3), estimate(4));
    }
}

/// Make a measurement model usable on the population of `binding`.
///
/// `models` are the models established so far, each for its own population. See
/// [`transport_measurement_model`] for the order of refusal.
///
/// # Errors
/// A refusal naming the unmet premise (`measurement_model.invariance_premise_required`,
/// `.invariance_not_declared`, `.invariance_target_mismatch`, `.invariance_source_unknown`,
/// `.differential_population_unestablished`, `.regime_mismatch`, `.nothing_to_transport`,
/// ...); no model is issued.
#[deprecated(since = "3.1.0", note = "use transport_measurement_in; removed in 4.0")]
pub fn transport_measurement(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
) -> Result<TransportedMeasurementModel, MeasurementModelRefusal> {
    transport_measurement_in(
        models,
        structure,
        binding,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`transport_measurement`] under the execution context `ctx`.
///
/// # Errors
/// As [`transport_measurement`].
pub fn transport_measurement_in(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
    ctx: &ExecutionContext,
) -> Result<TransportedMeasurementModel, MeasurementModelRefusal> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::MeasurementModelTransport,
        "transport_measurement",
        model_question(models, structure, binding),
    )
    .map_err(MeasurementModelRefusal::from_support)?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        transport_measurement_within(models, structure, binding)
    }))
}

/// [`transport_measurement`] inside a program that already entered its family.
pub(crate) fn transport_measurement_within(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
) -> Result<TransportedMeasurementModel, MeasurementModelRefusal> {
    antecedent_estimate::measurement_transport::transport_measurement_model(
        models,
        structure,
        &data_binding(binding),
    )
    .map_err(|error| lift(&error))
}

/// Recompute the transport and require its identity to be the retained one.
///
/// The fresh-consumer path: the receipt is re-derived from the source models, the
/// declaration and the analysis binding, never read from a stored copy.
///
/// # Errors
/// Whatever [`transport_measurement`] refuses, and
/// `measurement_model.transport_receipt_mismatch` (`measurement_binding_mismatch`) when the
/// recomputed identity is not `expected_identity_hex`.
pub fn verify_measurement_transport(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
    expected_identity_hex: &str,
) -> Result<TransportReceipt, MeasurementModelRefusal> {
    let transported = transport_measurement_within(models, structure, binding)?;
    let receipt = transported.receipt().clone();
    if receipt.identity.to_hex() != expected_identity_hex {
        return Err(MeasurementModelRefusal {
            code: antecedent_core::reason_code!("measurement_binding_mismatch"),
            detail: DETAIL_TRANSPORT_RECEIPT_MISMATCH.to_owned(),
            message: format!(
                "the recomputed transport identity is {}, the retained one is {expected_identity_hex}",
                receipt.identity.to_hex()
            ),
            remedy: Some(
                "re-derive the transport from the source models and the declaration the \
                 consumer retained"
                    .to_owned(),
            ),
        });
    }
    Ok(receipt)
}

/// A corrected functional of a transported measurement model, with its receipt.
#[derive(Clone, Debug)]
pub struct TransportedMeasurementEstimate {
    estimate: MeasurementEstimate,
    receipt: TransportReceipt,
}

impl TransportedMeasurementEstimate {
    /// The corrected functional on the re-bound model.
    #[must_use]
    pub const fn estimate(&self) -> &MeasurementEstimate {
        &self.estimate
    }

    /// The transport receipt.
    #[must_use]
    pub const fn receipt(&self) -> &TransportReceipt {
        &self.receipt
    }

    /// Identity of the transport as lowercase hex: source model, re-bound model, basis.
    #[must_use]
    pub fn identity_hex(&self) -> String {
        self.receipt.identity.to_hex()
    }

    /// Whether any parameter was carried from another population.
    #[must_use]
    pub fn carried(&self) -> bool {
        self.receipt.carried()
    }

    /// Assumptions that travel with the corrected functional: the receipt's, then the
    /// route's.
    #[must_use]
    pub fn assumptions(&self) -> Vec<String> {
        self.receipt.assumptions()
    }

    /// The standing this corrected functional states as a claim in a composition
    /// graph.
    ///
    /// A corrected value is a point with an uncalibrated standard error at most:
    /// the interval route is not supported ([`Self::interval`]), so no calibration
    /// record is claimed. Trust follows the provenance of the route: a
    /// model-based route rests on no provider (not applicable); an external
    /// latent posterior rests on its provider at the trust it was admitted at
    /// (an exact-request verification, or the supplier's attestation), and one
    /// with no stated trust is undeclared. Support is `extrapolative` when a
    /// parameter was carried from another population ([`Self::carried`]) and
    /// supported otherwise.
    #[must_use]
    pub fn claim_standing(&self) -> ClaimStanding {
        let mut standing = if self.carried() {
            library_transported_standing("extrapolative", &[])
        } else {
            ClaimStanding::native_point()
        };
        standing.trust = match (self.route(), self.provider_trust()) {
            (MeasurementRoute::ExternalLatentPosterior, Some(_)) => TrustStanding::Held,
            (MeasurementRoute::ExternalLatentPosterior, None) => TrustStanding::Undeclared,
            _ => TrustStanding::NotApplicable,
        };
        standing
    }

    /// The composition-graph node of this corrected functional under `key`,
    /// carrying [`Self::claim_standing`]. Its identity binds the transport
    /// receipt, the route and the corrected point, so a changed source model,
    /// declaration, binding or value recomputes it.
    #[must_use]
    pub fn composition_node(&self, key: &str) -> CompositionNode {
        let route = self.route().as_str();
        let identity = format!("{}:{}", self.identity_hex(), self.point().to_bits());
        let node = library_transported_node(
            key,
            route,
            &identity,
            &self.receipt.target_population,
            if self.carried() { "extrapolative" } else { "supported" },
            self.assumptions(),
        );
        let kind =
            if self.carried() { NodeKind::TransportedResult } else { NodeKind::MeasurementModel };
        CompositionNode { kind, ..node }.with_standing(self.claim_standing())
    }

    /// The corrected functional record.
    #[must_use]
    pub const fn record(&self) -> &CorrectedFunctionalRecord {
        self.estimate.record()
    }

    /// The corrected point value.
    #[must_use]
    pub const fn point(&self) -> f64 {
        self.estimate.point()
    }

    /// The delta-method standard error, conditional on the premise and uncalibrated.
    #[must_use]
    pub const fn standard_error(&self) -> Option<f64> {
        self.estimate.standard_error()
    }

    /// Always point-only or an uncalibrated standard error; never an interval.
    #[must_use]
    pub const fn inference(&self) -> MeasurementInference {
        self.estimate.inference()
    }

    /// Whether the measurement parameters' estimation uncertainty is in the variance. The
    /// invariance premise is never in it.
    #[must_use]
    pub const fn parameter_uncertainty(&self) -> ParameterUncertainty {
        self.estimate.parameter_uncertainty()
    }

    /// The route that produced the result.
    #[must_use]
    pub const fn route(&self) -> MeasurementRoute {
        self.estimate.route()
    }

    /// How far a provider posterior was trusted, for the posterior route.
    #[must_use]
    pub const fn provider_trust(&self) -> Option<LatentPosteriorTrust> {
        self.estimate.provider_trust()
    }

    /// The interval of the corrected functional at `level`, as the estimate reports it.
    /// The transport receipt is bound to the result; the interval is the estimate's.
    ///
    /// # Errors
    /// As [`MeasurementEstimate::interval`].
    pub fn interval(&self, level: f64) -> Result<(f64, f64), MeasurementModelRefusal> {
        self.estimate.interval(level)
    }

    /// Write the re-bound model and the result as the measurement-model artifact. The
    /// receipt is re-derived by the consumer ([`verify_measurement_transport`]).
    ///
    /// # Errors
    /// As [`MeasurementEstimate::export`].
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, MeasurementModelRefusal> {
        self.estimate.export(artifact_id)
    }
}

/// Transport a measurement model to the analysis population and form the corrected
/// functional on the re-bound model.
///
/// Order of refusal: cancellation, the transport decision ([`transport_measurement`]),
/// then every prepare check and estimator refusal of
/// [`StudyBuilder::measurement_model`] and `PreparedMeasurementModel::estimate` on the
/// re-bound model. Nothing is returned partially.
///
/// # Errors
/// A [`MeasurementModelRefusal`] naming the first unmet premise.
pub fn transport_measurement_estimate(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: MeasurementAnalysisBinding,
    input: MeasurementInput,
    provider: Option<(&ExternalScientificObject, &ExternalTrustState)>,
    ctx: &ExecutionContext,
) -> Result<TransportedMeasurementEstimate, MeasurementModelRefusal> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::MeasurementModelTransportEstimate,
        "transport_measurement_estimate",
        estimate_question(models, structure, &binding, &input),
    )
    .map_err(MeasurementModelRefusal::from_support)?;
    publication.finish(evaluate_transported_measurement(
        models, structure, binding, input, provider, &scoped,
    ))
}

pub(super) fn evaluate_transported_measurement(
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: MeasurementAnalysisBinding,
    input: MeasurementInput,
    provider: Option<(&ExternalScientificObject, &ExternalTrustState)>,
    ctx: &ExecutionContext,
) -> Result<TransportedMeasurementEstimate, MeasurementModelRefusal> {
    if ctx.cancellation.is_cancelled() {
        return Err(MeasurementModelRefusal {
            code: antecedent_core::reason_code!("cancelled_no_claim"),
            detail: antecedent_core::reason_details::measurement_model::CANCELLED.to_owned(),
            message: "cancelled before a corrected functional was formed; this is not a \
                      verdict on the data"
                .to_owned(),
            remedy: None,
        });
    }
    let transported = transport_measurement_within(models, structure, &binding)?;
    let receipt = transported.receipt().clone();
    let prepared = StudyBuilder::measurement_model(
        transported.model().clone(),
        binding,
        input,
        provider,
        ctx,
    )?;
    let estimate = prepared.evaluate_retained(ctx)?;
    Ok(TransportedMeasurementEstimate { estimate, receipt })
}

#[cfg(test)]
#[path = "../../tests/common/measurement_transport_fixture.rs"]
mod measurement_fixture;
#[cfg(test)]
mod model_identity_tests {
    use super::*;
    use crate::analysis::supplied_identity::Canonical;
    #[test]
    fn fa7_measurement_id_parameter_alignment() {
        let mut cases = Vec::new();
        for bits in 0..16 {
            let models = [0, 2].map(|i| {
                let mut m = measurement_fixture::model(
                    "a",
                    if bits & (1 << i) == 0 { 0.8 } else { 0.9 },
                    0.7,
                );
                if bits & (2 << i) != 0 {
                    m.model_id = "alternate".into();
                }
                m
            });
            let mut w = antecedent_core::CanonicalWriter::new("test");
            ModelsIdentity(&models).encode(&mut w);
            cases.push(w.finish());
        }
        crate::identity_laws::all_distinct(&cases);
    }

    #[test]
    fn model_question_preserves_ordered_model_assignments() {
        use antecedent_core::measurement_model::ErrorStructure;
        let binding = MeasurementAnalysisBinding {
            construct_id: "construct:disease".into(),
            population_id: "a".into(),
            regime_id: "observational".into(),
            arm_id: None,
            representation: measurement_fixture::scalar(),
            representation_mapping: None,
            assumed_structure: ErrorStructure::NonDifferential,
        };
        let mut cases = Vec::new();
        // A declared model list is ordered. Enumerate every sequence through
        // length three, including repeated models, before transport admission.
        for length in 0..=3 {
            for mut digits in 0..4usize.pow(length) {
                let mut key = Vec::new();
                let mut models = Vec::new();
                for _ in 0..length {
                    let population = if digits & 1 == 0 { "a" } else { "b" };
                    let sensitivity = if digits & 2 == 0 { 0.8_f64 } else { 0.9_f64 };
                    digits >>= 2;
                    key.push((population, sensitivity.to_bits()));
                    models.push(measurement_fixture::model(population, sensitivity, 0.7));
                }
                cases.push((key, model_question(&models, None, &binding)));
            }
        }
        for (left_key, left_digest) in &cases {
            for (right_key, right_digest) in &cases {
                assert_eq!(
                    left_digest == right_digest,
                    left_key == right_key,
                    "measurement sequence: {left_key:?} {right_key:?}"
                );
            }
        }
        // The same declared singleton is admitted through the public entry path.
        let model = measurement_fixture::model("a", 0.8, 0.7);
        assert!(
            transport_measurement_in(&[model], None, &binding, &ExecutionContext::for_tests(11))
                .is_ok()
        );
        let empty = transport_measurement_in(&[], None, &binding, &ExecutionContext::for_tests(11))
            .unwrap_err();
        assert_eq!(empty.detail, antecedent_core::reason_details::measurement_model::NO_MODEL);
        let foreign = measurement_fixture::model("b", 0.8, 0.7);
        let missing =
            transport_measurement_in(&[foreign], None, &binding, &ExecutionContext::for_tests(11))
                .unwrap_err();
        assert_eq!(
            missing.detail,
            antecedent_core::reason_details::measurement_model::INVARIANCE_PREMISE_REQUIRED
        );
    }
}
