//! Structured refusals for external-object negotiation, verification and binding.
//!
//! Each typed error maps to one registered reason code and a namespaced detail
//! (`family.slot`). The structured fields name the stage, the offending
//! coordinate or probe, expected versus supplied semantics, the missing
//! capability and a remedy when one is known. Nothing here is parsed out of a
//! message; the existing codes are unchanged.

use crate::{
    CheckedCausalContract, ExternalBindingError, ExternalCapability, ExternalContractError,
    ExternalResult, ExternalVerificationError, QuantityMismatch, ScientificQuantity,
    VerificationProbeKind,
};

/// The shared structured refusal shape for external, decision, inverse and
/// design refusals.
pub type StructuredRefusal = ExternalRefusal;

/// A coded, structured refusal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternalRefusal {
    /// Registered runtime-refusal reason code.
    pub code: &'static str,
    /// Stage that refused: `declare`, `negotiate`, `verify` or `bind`.
    pub stage: &'static str,
    /// Namespaced detail, `family.slot`.
    pub detail: String,
    /// Offending coordinate (`coordinate[i]`) or probe, when there is one.
    pub offending: Option<String>,
    /// Expected semantics, when a comparison failed.
    pub expected: Option<String>,
    /// Supplied semantics, when a comparison failed.
    pub supplied: Option<String>,
    /// Missing operation, for a capability refusal.
    pub capability: Option<ExternalCapability>,
    /// Remedy, when one is known.
    pub remedy: Option<&'static str>,
}

fn refusal(code: &'static str, stage: &'static str, detail: &str) -> ExternalRefusal {
    ExternalRefusal::new(code, stage, detail)
}

fn snake_case(part: &str) -> bool {
    !part.is_empty()
        && part.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

impl ExternalRefusal {
    /// A refusal with no optional fields.
    ///
    /// `detail` is stored as owned text. Optional coordinates are set with
    /// [`Self::with_offending`] and the other `with_*` methods.
    #[must_use]
    pub fn new(code: &'static str, stage: &'static str, detail: impl Into<String>) -> Self {
        Self {
            code,
            stage,
            detail: detail.into(),
            offending: None,
            expected: None,
            supplied: None,
            capability: None,
            remedy: None,
        }
    }

    /// Name the offending coordinate or probe.
    #[must_use]
    pub fn with_offending(mut self, value: impl Into<String>) -> Self {
        self.offending = Some(value.into());
        self
    }

    /// Record the expected semantics.
    #[must_use]
    pub fn with_expected(mut self, value: impl Into<String>) -> Self {
        self.expected = Some(value.into());
        self
    }

    /// Record the supplied semantics.
    #[must_use]
    pub fn with_supplied(mut self, value: impl Into<String>) -> Self {
        self.supplied = Some(value.into());
        self
    }

    /// Record the missing operation.
    #[must_use]
    pub fn with_capability(mut self, value: ExternalCapability) -> Self {
        self.capability = Some(value);
        self
    }

    /// Record a remedy.
    #[must_use]
    pub fn with_remedy(mut self, value: &'static str) -> Self {
        self.remedy = Some(value);
        self
    }

    /// Check the refusal envelope itself, independent of which family built it.
    ///
    /// A well-formed refusal has a registered runtime reason code, a non-blank
    /// stage, and a detail of the shape `<namespace>.<snake_case>`. A refusal that
    /// is itself malformed is refused with its own detail, so a consumer never
    /// receives an unregistered reason or an unparseable detail.
    ///
    /// # Errors
    /// An unregistered code, a malformed detail, or a missing stage.
    // The refusal is the cold path of a once-per-refusal check; boxing would not pay.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    pub fn validate(&self) -> Result<(), ExternalRefusal> {
        let invalid = antecedent_core::reason_code!("invalid_argument");
        if !antecedent_core::reason_code::is_runtime_refusal(self.code) {
            return Err(ExternalRefusal {
                offending: Some(self.code.to_owned()),
                remedy: Some("use a reason code registered in contract/reason_codes.toml"),
                ..refusal(
                    invalid,
                    "refuse",
                    antecedent_core::reason_details::structured_refusals::UNREGISTERED_CODE,
                )
            });
        }
        let mut parts = self.detail.split('.');
        let shaped = matches!(
            (parts.next(), parts.next(), parts.next()),
            (Some(namespace), Some(slot), None) if snake_case(namespace) && snake_case(slot)
        );
        if !shaped {
            return Err(ExternalRefusal {
                offending: Some(self.detail.clone()),
                remedy: Some("name the detail <namespace>.<snake_case>"),
                ..refusal(
                    invalid,
                    "refuse",
                    antecedent_core::reason_details::structured_refusals::MALFORMED_DETAIL,
                )
            });
        }
        if self.stage.trim().is_empty() {
            return Err(ExternalRefusal {
                offending: Some(self.detail.clone()),
                remedy: Some("name the stage that refused"),
                ..refusal(
                    invalid,
                    "refuse",
                    antecedent_core::reason_details::structured_refusals::MISSING_STAGE,
                )
            });
        }
        Ok(())
    }
}

/// Stable `snake_case` name of an operation.
#[must_use]
pub const fn capability_name(capability: ExternalCapability) -> &'static str {
    match capability {
        ExternalCapability::Sample => "sample",
        ExternalCapability::Cdf => "cdf",
        ExternalCapability::Quantile => "quantile",
        ExternalCapability::LogProbability => "log_probability",
        ExternalCapability::Mean => "mean",
        ExternalCapability::Covariance => "covariance",
        ExternalCapability::Conditional => "conditional",
        ExternalCapability::Intervention => "intervention",
        ExternalCapability::PosteriorPredictive => "posterior_predictive",
        ExternalCapability::Update => "update",
        ExternalCapability::Factor => "factor",
        ExternalCapability::EvaluateUtility => "evaluate_utility",
    }
}

/// Parse the name written by [`capability_name`].
#[must_use]
pub fn capability_from_name(name: &str) -> Option<ExternalCapability> {
    use ExternalCapability as C;
    [
        C::Sample,
        C::Cdf,
        C::Quantile,
        C::LogProbability,
        C::Mean,
        C::Covariance,
        C::Conditional,
        C::Intervention,
        C::PosteriorPredictive,
        C::Update,
        C::Factor,
        C::EvaluateUtility,
    ]
    .into_iter()
    .find(|capability| capability_name(*capability) == name)
}

/// Parse the name written by [`probe_name`].
#[must_use]
pub fn probe_from_name(name: &str) -> Option<VerificationProbeKind> {
    use VerificationProbeKind as P;
    [
        P::Shape,
        P::Normalization,
        P::Moments,
        P::KnownTruth,
        P::SeededBehavior,
        P::Support,
        P::UpdateCoherence,
        P::Monotonicity,
        P::Uncertainty,
    ]
    .into_iter()
    .find(|kind| probe_name(*kind) == name)
}

/// Stable `snake_case` name of a verification property.
#[must_use]
pub const fn probe_name(kind: VerificationProbeKind) -> &'static str {
    match kind {
        VerificationProbeKind::Shape => "shape",
        VerificationProbeKind::Normalization => "normalization",
        VerificationProbeKind::Moments => "moments",
        VerificationProbeKind::KnownTruth => "known_truth",
        VerificationProbeKind::SeededBehavior => "seeded_behavior",
        VerificationProbeKind::Support => "support",
        VerificationProbeKind::UpdateCoherence => "update_coherence",
        VerificationProbeKind::Monotonicity => "monotonicity",
        VerificationProbeKind::Uncertainty => "uncertainty",
    }
}

/// Namespaced detail for a coordinate mismatch; each is a literal so the
/// capability gate can match it against the record's declared refusals.
const fn coordinate_detail(mismatch: QuantityMismatch) -> &'static str {
    match mismatch {
        QuantityMismatch::InvalidCoordinate => {
            antecedent_core::reason_details::external_response_binding::COORDINATE_INVALID_COORDINATE
        }
        QuantityMismatch::Variable => antecedent_core::reason_details::external_response_binding::COORDINATE_VARIABLE,
        QuantityMismatch::Units => antecedent_core::reason_details::external_response_binding::COORDINATE_UNITS,
        QuantityMismatch::Population => antecedent_core::reason_details::external_response_binding::COORDINATE_POPULATION,
        QuantityMismatch::Regime => antecedent_core::reason_details::external_response_binding::COORDINATE_REGIME,
        QuantityMismatch::Horizon => antecedent_core::reason_details::external_response_binding::COORDINATE_HORIZON,
        QuantityMismatch::Functional => antecedent_core::reason_details::external_response_binding::COORDINATE_FUNCTIONAL,
        QuantityMismatch::Conditioning => antecedent_core::reason_details::external_response_binding::COORDINATE_CONDITIONING,
        QuantityMismatch::Transform => antecedent_core::reason_details::external_response_binding::COORDINATE_TRANSFORM,
    }
}

fn dimension_value(quantity: &ScientificQuantity, mismatch: QuantityMismatch) -> String {
    match mismatch {
        QuantityMismatch::InvalidCoordinate => quantity.variable_id.clone(),
        QuantityMismatch::Variable => format!("{}:{:?}", quantity.variable_id, quantity.role),
        QuantityMismatch::Units => quantity.units.clone(),
        QuantityMismatch::Population => quantity.population_id.clone(),
        QuantityMismatch::Regime => quantity.regime_id.clone(),
        QuantityMismatch::Horizon => quantity.horizon.to_string(),
        QuantityMismatch::Functional => quantity.functional_id.clone(),
        QuantityMismatch::Conditioning => quantity
            .conditioning
            .iter()
            .map(|c| format!("{}={}", c.variable_id, c.value_id))
            .collect::<Vec<_>>()
            .join(","),
        QuantityMismatch::Transform => quantity.transform_id.clone(),
    }
}

impl ExternalContractError {
    /// Structured refusal for a declaration or negotiation failure.
    #[must_use]
    pub fn to_refusal(&self) -> ExternalRefusal {
        match self {
            Self::InvalidIdentity => refusal(
                antecedent_core::reason_code!("invalid_argument"),
                "declare",
                antecedent_core::reason_details::external_scientific_providers::INVALID_IDENTITY,
            ),
            Self::InvalidDeclaration => refusal(
                antecedent_core::reason_code!("invalid_argument"),
                "declare",
                antecedent_core::reason_details::external_scientific_providers::INVALID_DECLARATION,
            ),
            Self::DuplicateDeclaration => refusal(
                antecedent_core::reason_code!("invalid_argument"),
                "declare",
                antecedent_core::reason_details::external_scientific_providers::DUPLICATE_DECLARATION,
            ),
            Self::MissingCapability(capability) => ExternalRefusal {
                capability: Some(*capability),
                offending: Some(capability_name(*capability).to_owned()),
                remedy: Some(
                    "declare the exact operation, or support a sampling approximation with a numerical-error and replicate receipt",
                ),
                ..refusal(
                    antecedent_core::reason_code!("external_capability_missing"),
                    "negotiate",
                    antecedent_core::reason_details::provider_capability_negotiation::CAPABILITY_MISSING,
                )
            },
            Self::RequestMismatch => refusal(
                antecedent_core::reason_code!("external_binding_mismatch"),
                "negotiate",
                antecedent_core::reason_details::provider_capability_negotiation::REQUEST_MISMATCH,
            ),
        }
    }
}

impl ExternalVerificationError {
    /// Structured refusal for a verification failure.
    #[must_use]
    pub fn to_refusal(&self) -> ExternalRefusal {
        let code = antecedent_core::reason_code!("external_verification_failed");
        match self {
            Self::Contract(error) => {
                let mut value = error.to_refusal();
                value.stage = "verify";
                value
            }
            Self::InvalidProbe(kind) => ExternalRefusal {
                offending: Some(probe_name(*kind).to_owned()),
                ..refusal(
                    antecedent_core::reason_code!("invalid_argument"),
                    "verify",
                    antecedent_core::reason_details::external_object_verification::INVALID_PROBE,
                )
            },
            Self::DuplicateProbe(kind) => ExternalRefusal {
                offending: Some(probe_name(*kind).to_owned()),
                ..refusal(
                    antecedent_core::reason_code!("invalid_argument"),
                    "verify",
                    antecedent_core::reason_details::external_object_verification::DUPLICATE_PROBE,
                )
            },
            Self::MissingProbe(kind) => ExternalRefusal {
                offending: Some(probe_name(*kind).to_owned()),
                remedy: Some("supply an independently computed probe for this property"),
                ..refusal(
                    code,
                    "verify",
                    antecedent_core::reason_details::external_object_verification::MISSING_PROBE,
                )
            },
            Self::FailedProbe(kind) => ExternalRefusal {
                offending: Some(probe_name(*kind).to_owned()),
                ..refusal(
                    code,
                    "verify",
                    antecedent_core::reason_details::external_object_verification::FAILED_PROBE,
                )
            },
            Self::Request { index, cause } => {
                let mut value = cause.to_refusal();
                value.offending = Some(match value.offending {
                    Some(inner) => format!("request[{index}].{inner}"),
                    None => format!("request[{index}]"),
                });
                value
            }
        }
    }
}

impl ExternalBindingError {
    /// Structured refusal for a binding failure, with expected and supplied
    /// semantics read from the contract and result that were presented.
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per refusal code, each mapping that code detail fields"
    )]
    pub fn to_refusal(
        &self,
        contract: &CheckedCausalContract,
        result: &ExternalResult,
    ) -> ExternalRefusal {
        let binding = antecedent_core::reason_code!("external_binding_mismatch");
        let header = match result {
            ExternalResult::Response(r) => &r.header,
            ExternalResult::Column(c) => &c.header,
            ExternalResult::Distribution(d) => &d.header,
            ExternalResult::Posterior(p) => &p.header,
        };
        let at = |code, detail: &str| refusal(code, "bind", detail);
        match self {
            Self::ContractNotIdentified(status) => ExternalRefusal {
                supplied: Some(status.as_str().to_owned()),
                expected: Some("an identified estimand".to_owned()),
                ..at(
                    antecedent_core::reason_code!("effect_not_identified"),
                    antecedent_core::reason_details::external_response_binding::CONTRACT_NOT_IDENTIFIED,
                )
            },
            Self::InvalidContract => at(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::external_response_binding::INVALID_CONTRACT,
            ),
            Self::Object(error) => {
                let mut value = error.to_refusal();
                value.stage = "bind";
                value
            }
            Self::ObjectKindMismatch => at(binding, antecedent_core::reason_details::external_response_binding::OBJECT_KIND),
            Self::ObjectQuantityMismatch => ExternalRefusal {
                remedy: Some(
                    "label the result with the exact coordinates declared by its provider object",
                ),
                ..at(binding, antecedent_core::reason_details::external_response_binding::OBJECT_QUANTITIES)
            },
            Self::GraphMismatch => ExternalRefusal {
                expected: Some(contract.graph_id.clone()),
                supplied: Some(header.graph_id.clone()),
                ..at(binding, antecedent_core::reason_details::external_response_binding::GRAPH)
            },
            Self::DimensionMismatch => ExternalRefusal {
                expected: Some(contract.estimand.len().to_string()),
                supplied: Some(header.quantities.len().to_string()),
                ..at(binding, antecedent_core::reason_details::external_response_binding::DIMENSION)
            },
            Self::CoordinateMismatch(index, mismatch) => {
                let expected = contract.estimand.get(*index);
                let supplied = header.quantities.get(*index);
                ExternalRefusal {
                    offending: Some(format!("coordinate[{index}]")),
                    expected: expected.map(|q| dimension_value(q, *mismatch)),
                    supplied: supplied.map(|q| dimension_value(q, *mismatch)),
                    remedy: (*mismatch == QuantityMismatch::Conditioning
                        && supplied.is_some_and(|q| {
                            q.regime_id == crate::external_binding::OBSERVATIONAL_REGIME
                        }))
                    .then_some(
                        "if this observational law is meant to answer the interventional request, provide a checked equivalence for the treatment conditioning",
                    ),
                    ..at(
                        antecedent_core::reason_code!("quantity_semantics_mismatch"),
                        coordinate_detail(*mismatch),
                    )
                }
            }
            Self::UncheckedObservationalLaw(index) => ExternalRefusal {
                offending: Some(format!("coordinate[{index}]")),
                expected: contract.estimand.get(*index).map(|q| q.regime_id.clone()),
                supplied: Some(crate::external_binding::OBSERVATIONAL_REGIME.to_owned()),
                remedy: Some(
                    "provide a checked observational-to-interventional equivalence for this graph and regime",
                ),
                ..at(binding, antecedent_core::reason_details::external_response_binding::UNCHECKED_OBSERVATIONAL_LAW)
            },
            Self::NonFiniteValue(index) => ExternalRefusal {
                offending: Some(format!("coordinate[{index}]")),
                ..at(
                    antecedent_core::reason_code!("invalid_argument"),
                    antecedent_core::reason_details::external_response_binding::NON_FINITE_VALUE,
                )
            },
            Self::ColumnQuantities(supplied) => ExternalRefusal {
                offending: Some("quantities".to_owned()),
                expected: Some("1".to_owned()),
                supplied: Some(supplied.to_string()),
                remedy: Some(
                    "a column is one quantity per row: bind a response grid for several coordinates",
                ),
                ..at(binding, antecedent_core::reason_details::external_response_binding::COLUMN_QUANTITY)
            },
            Self::EmptyColumn => ExternalRefusal {
                offending: Some("values".to_owned()),
                remedy: Some("supply one value per row; an empty column answers nothing"),
                ..at(
                    antecedent_core::reason_code!("invalid_argument"),
                    antecedent_core::reason_details::external_response_binding::EMPTY_COLUMN,
                )
            },
            Self::ColumnSupportLength { rows, supplied } => ExternalRefusal {
                offending: Some("support".to_owned()),
                expected: Some(rows.to_string()),
                supplied: Some(supplied.to_string()),
                remedy: Some("give one support label, or one per row"),
                ..at(
                    antecedent_core::reason_code!("invalid_argument"),
                    antecedent_core::reason_details::external_response_binding::COLUMN_SUPPORT_LENGTH,
                )
            },
            Self::MeaningNotAccepted => ExternalRefusal {
                expected: Some(
                    contract
                        .accepted_meanings
                        .iter()
                        .map(|m| format!("{m:?}"))
                        .collect::<Vec<_>>()
                        .join(","),
                ),
                supplied: match (result, &header.object) {
                    (ExternalResult::Distribution(d), _) => Some(format!("{:?}", d.meaning)),
                    (_, crate::ExternalScientificObject::Law(law)) => {
                        Some(format!("{:?}", law.meaning))
                    }
                    _ => None,
                },
                ..at(
                    antecedent_core::reason_code!("distribution_meaning_mismatch"),
                    antecedent_core::reason_details::external_response_binding::DISTRIBUTION_MEANING,
                )
            },
            Self::PosteriorKindMismatch => at(binding, antecedent_core::reason_details::external_response_binding::POSTERIOR_KIND),
            Self::MissingEvidence(id) => ExternalRefusal {
                offending: Some(id.clone()),
                remedy: Some("declare the evidence factor the proof requires"),
                ..at(binding, antecedent_core::reason_details::external_response_binding::MISSING_EVIDENCE)
            },
            Self::MissingAssumption(id) => ExternalRefusal {
                offending: Some(id.clone()),
                remedy: Some("declare the assumption the identification relies on"),
                ..at(binding, antecedent_core::reason_details::external_response_binding::MISSING_ASSUMPTION)
            },
            Self::TrustMismatch => at(
                antecedent_core::reason_code!("external_verification_failed"),
                antecedent_core::reason_details::external_trust_receipt::RECEIPT_MISMATCH,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DistributionMeaning, ExternalResponse, ExternalResultHeader, ExternalScientificObject,
        ExternalTrustState, ExternalUncertaintyMeaning, LawProviderContract,
        ProviderObjectIdentity, QuantityRole, bind_external_result,
    };
    use antecedent_core::IdentificationStatus;

    fn quantity(horizon: u32, units: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "schema:y".into(),
            variable_name: "Y".into(),
            role: QuantityRole::Outcome,
            units: units.into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    fn fixtures() -> (CheckedCausalContract, ExternalResponse) {
        let quantities = vec![quantity(0, "mmHg"), quantity(1, "mmHg")];
        let object = ExternalScientificObject::Law(LawProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "lab".into(),
                object_id: "curve".into(),
                version_id: "v1".into(),
                snapshot_id: "s".into(),
                request_id: "r".into(),
            },
            quantities: quantities.clone(),
            meaning: DistributionMeaning::InterventionalPredictive,
            capabilities: vec![ExternalCapability::Mean],
        });
        let contract = CheckedCausalContract {
            graph_id: "g1".into(),
            identification: IdentificationStatus::NonparametricallyIdentified,
            estimand: quantities.clone(),
            accepted_meanings: vec![DistributionMeaning::InterventionalPredictive],
            required_evidence_ids: vec![],
            required_assumption_ids: vec![],
            equivalences: vec![],
        };
        let response = ExternalResponse {
            header: ExternalResultHeader {
                object,
                graph_id: "g1".into(),
                quantities,
                evidence_ids: vec![],
                assumption_ids: vec![],
                trust: ExternalTrustState::ExternallyAttested { attestor: "lab".into() },
            },
            values: vec![1.0, 2.0],
            uncertainty: ExternalUncertaintyMeaning::None,
            point_support: None,
        };
        (contract, response)
    }

    fn refused(contract: &CheckedCausalContract, response: ExternalResponse) -> ExternalRefusal {
        let result = ExternalResult::Response(response);
        bind_external_result(contract, &result).unwrap_err().to_refusal(contract, &result)
    }

    #[test]
    fn constructor_fills_optional_fields_and_validates() {
        let value = ExternalRefusal::new(
            antecedent_core::reason_code!("invalid_argument"),
            "declare",
            antecedent_core::reason_details::signal_provider::INVALID_REQUEST,
        )
        .with_offending("n")
        .with_expected("a positive sample size")
        .with_supplied("0")
        .with_remedy("declare a positive sample size");
        assert_eq!(value.offending.as_deref(), Some("n"));
        assert_eq!(value.expected.as_deref(), Some("a positive sample size"));
        assert_eq!(value.supplied.as_deref(), Some("0"));
        assert_eq!(value.remedy, Some("declare a positive sample size"));
        assert!(value.validate().is_ok());
    }

    #[test]
    fn wire_names_round_trip() {
        use ExternalCapability as C;
        for capability in [C::Sample, C::Cdf, C::Quantile, C::Update, C::EvaluateUtility] {
            assert_eq!(capability_from_name(capability_name(capability)), Some(capability));
        }
        assert_eq!(capability_from_name("nope"), None);
        for status in [IdentificationStatus::GraphDependent, IdentificationStatus::NotIdentified] {
            assert_eq!(IdentificationStatus::from_name(status.as_str()), Some(status));
        }
        assert_eq!(
            antecedent_core::SupportStatus::from_name("missing_evidence")
                .map(antecedent_core::SupportStatus::as_str),
            Some("missing_evidence")
        );
        assert_eq!(antecedent_core::SupportStatus::from_name("bad"), None);
    }

    #[test]
    fn coordinate_mismatch_names_the_coordinate_and_expected_versus_supplied() {
        let (contract, mut response) = fixtures();
        response.header.quantities[1] = quantity(1, "kPa");
        let value = refused(&contract, response);
        assert_eq!(value.code, "quantity_semantics_mismatch");
        assert_eq!(value.stage, "bind");
        assert_eq!(
            value.detail,
            antecedent_core::reason_details::external_response_binding::COORDINATE_UNITS
        );
        assert_eq!(value.offending.as_deref(), Some("coordinate[1]"));
        assert_eq!(value.expected.as_deref(), Some("mmHg"));
        assert_eq!(value.supplied.as_deref(), Some("kPa"));

        let (contract, mut response) = fixtures();
        response.header.quantities[0].horizon = 7;
        let value = refused(&contract, response);
        assert_eq!(
            value.detail,
            antecedent_core::reason_details::external_response_binding::COORDINATE_HORIZON
        );
        assert_eq!(value.expected.as_deref(), Some("0"));
        assert_eq!(value.supplied.as_deref(), Some("7"));
    }

    #[test]
    fn binding_refusals_use_registered_runtime_codes_and_distinct_details() {
        let (contract, base) = fixtures();
        let mut seen = std::collections::BTreeSet::new();
        let mut cases: Vec<(ExternalResponse, &str, &str)> = Vec::new();
        let mut graph = base.clone();
        graph.header.graph_id = "g2".into();
        cases.push((
            graph,
            "external_binding_mismatch",
            antecedent_core::reason_details::external_response_binding::GRAPH,
        ));
        let mut short = base.clone();
        short.values.pop();
        cases.push((
            short,
            "external_binding_mismatch",
            antecedent_core::reason_details::external_response_binding::DIMENSION,
        ));
        let mut nan = base.clone();
        nan.values[0] = f64::NAN;
        cases.push((
            nan,
            "invalid_argument",
            antecedent_core::reason_details::external_response_binding::NON_FINITE_VALUE,
        ));
        let mut native = base.clone();
        native.header.trust = ExternalTrustState::NativeSupported;
        cases.push((
            native,
            "external_verification_failed",
            antecedent_core::reason_details::external_trust_receipt::RECEIPT_MISMATCH,
        ));
        let mut observational = base.clone();
        for q in &mut observational.header.quantities {
            q.regime_id = "observational".into();
        }
        cases.push((
            observational,
            "external_binding_mismatch",
            antecedent_core::reason_details::external_response_binding::UNCHECKED_OBSERVATIONAL_LAW,
        ));
        for (response, code, detail) in cases {
            let value = refused(&contract, response);
            assert_eq!((value.code, value.detail.as_str()), (code, detail));
            assert!(antecedent_core::reason_code::is_runtime_refusal(value.code), "{code}");
            assert!(seen.insert(value.detail));
        }
        let mut unidentified = contract.clone();
        unidentified.identification = IdentificationStatus::NotIdentified;
        let value = refused(&unidentified, base.clone());
        assert_eq!(value.code, "effect_not_identified");
        assert_eq!(value.supplied.as_deref(), Some("not_identified"));
        let mut needs = contract;
        needs.required_evidence_ids = vec!["factor:z".into()];
        let value = refused(&needs, base);
        assert_eq!(value.offending.as_deref(), Some("factor:z"));
        assert!(value.remedy.is_some());
    }

    #[test]
    fn capability_and_verification_refusals_name_the_missing_operation_or_probe() {
        let value = ExternalContractError::MissingCapability(ExternalCapability::Cdf).to_refusal();
        assert_eq!(value.code, "external_capability_missing");
        assert_eq!(value.stage, "negotiate");
        assert_eq!(value.capability, Some(ExternalCapability::Cdf));
        assert_eq!(value.offending.as_deref(), Some("cdf"));
        assert!(value.remedy.is_some());
        assert_eq!(
            ExternalContractError::RequestMismatch.to_refusal().detail,
            antecedent_core::reason_details::provider_capability_negotiation::REQUEST_MISMATCH
        );

        let missing = ExternalVerificationError::MissingProbe(VerificationProbeKind::Normalization)
            .to_refusal();
        assert_eq!(missing.code, "external_verification_failed");
        assert_eq!(missing.offending.as_deref(), Some("normalization"));
        assert_eq!(
            missing.detail,
            antecedent_core::reason_details::external_object_verification::MISSING_PROBE
        );
        let failed =
            ExternalVerificationError::FailedProbe(VerificationProbeKind::Moments).to_refusal();
        assert_eq!(
            failed.detail,
            antecedent_core::reason_details::external_object_verification::FAILED_PROBE
        );
        let contract = ExternalVerificationError::Contract(ExternalContractError::RequestMismatch)
            .to_refusal();
        assert_eq!((contract.stage, contract.code), ("verify", "external_binding_mismatch"));
        for r in [value, missing, failed, contract] {
            assert!(antecedent_core::reason_code::is_runtime_refusal(r.code), "{}", r.code);
        }
    }
}
