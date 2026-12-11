//! The declaration of a conditional law a provider supplies to a composed model.
//!
//! The provider contract ([`LawProviderContract`]) is the declaration of the law's identity,
//! the quantity it supplies, what one draw means and the operations it offers. The capability
//! set is the operation set, so an operation the contract does not list is absent from the law
//! and never synthesised from another one.
//!
//! The contract has no slot for the facts a composed model needs beside it, and
//! [`ProviderLawDeclaration`] carries them: the declared parents, the domain of each parent
//! over which the law is valid, the support of the output, the atoms of a law that mixes
//! atoms with a continuous part, how the law's disturbance couples across worlds
//! ([`DisturbanceCoupling`]), the reference point of an additive residual, and an optional
//! declared closed form carried as a digest.
//!
//! Verification covers the whole declaration, at the exact request, as a verification subject
//! of its own (`VerificationSubject::ConditionalLaw`). A receipt for the typed contract alone
//! does not cover it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_core::identity::CanonicalWriter;

use crate::interface_contract::SupportDomain;
use crate::provider_transport::write_support;
use crate::{
    AdmissionBasis, AdmissionCoordinate, ExternalCapability, ExternalContractError,
    ExternalScientificObject, LawProviderContract, TransportAdmission, VerifiedContractKind,
    capability_name,
};

const DECLARATION_TAG: &str = "antecedent.provider_law.declaration.v1";

/// How the disturbance of a provider law is shared between the factual world and a
/// counterfactual one.
///
/// A coupling is declared, never inferred from the operations a law happens to supply: the
/// same operations are consistent with different couplings and each gives a different
/// counterfactual.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DisturbanceCoupling {
    /// No coupling is declared. A counterfactual through the law is refused.
    None,
    /// The disturbance is the residual about the conditional mean. The law must supply a mean
    /// and a sample, and its output must be the whole real line.
    AdditiveResidual,
    /// The disturbance is the rank of the observed value within its conditional law. The law
    /// must supply a cumulative distribution function and a quantile function.
    RankPreserving,
}

impl DisturbanceCoupling {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::AdditiveResidual => "additive_residual",
            Self::RankPreserving => "rank_preserving",
        }
    }

    /// Parse a stable name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "additive_residual" => Some(Self::AdditiveResidual),
            "rank_preserving" => Some(Self::RankPreserving),
            _ => None,
        }
    }

    /// The operations a law must declare for a counterfactual under this coupling.
    #[must_use]
    pub const fn required_operations(self) -> &'static [ExternalCapability] {
        match self {
            Self::None => &[],
            Self::AdditiveResidual => &[ExternalCapability::Mean, ExternalCapability::Sample],
            Self::RankPreserving => &[ExternalCapability::Cdf, ExternalCapability::Quantile],
        }
    }
}

/// Why a declaration is not structurally valid.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProviderLawFault {
    /// The provider contract itself is invalid.
    Contract(ExternalContractError),
    /// A declared parent is blank.
    BlankParent,
    /// A parent is declared twice.
    DuplicateParent,
    /// The parent domains are not one per parent.
    ParentDomainCount,
    /// A domain or the output support is malformed.
    MalformedDomain,
    /// Atoms that are not finite, ascending and distinct, not inside the output support, or
    /// declared on a support or coupling that admits none.
    InvalidAtoms,
    /// The declared coupling (or the atoms under a rank coupling) needs an operation the
    /// contract does not list.
    CouplingOperationMissing(ExternalCapability),
    /// The output support does not admit the declared coupling: an additive residual needs the
    /// whole real line.
    CouplingSupportInadmissible,
    /// The residual reference is absent under an additive coupling, present under another, or
    /// not a point of the parent domains.
    ResidualReference,
    /// The closed-form digest is not a 64-character hex digest.
    ClosedFormDigest,
    /// A descriptive invariance names no variable.
    BlankInvariance,
}

impl From<ProviderLawFault> for ExternalContractError {
    fn from(fault: ProviderLawFault) -> Self {
        match fault {
            ProviderLawFault::Contract(error) => error,
            ProviderLawFault::BlankParent | ProviderLawFault::BlankInvariance => {
                Self::InvalidIdentity
            }
            ProviderLawFault::DuplicateParent => Self::DuplicateDeclaration,
            ProviderLawFault::CouplingOperationMissing(operation) => {
                Self::MissingCapability(operation)
            }
            ProviderLawFault::ParentDomainCount
            | ProviderLawFault::MalformedDomain
            | ProviderLawFault::InvalidAtoms
            | ProviderLawFault::CouplingSupportInadmissible
            | ProviderLawFault::ResidualReference
            | ProviderLawFault::ClosedFormDigest => Self::InvalidDeclaration,
        }
    }
}

/// Whether `value` is a point of `domain`. Categorical levels are coded by their sorted index.
fn domain_contains(domain: &SupportDomain, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    match domain {
        SupportDomain::Real => true,
        SupportDomain::NonNegative => value >= 0.0,
        SupportDomain::Binary => matches!(value, 0.0 | 1.0),
        SupportDomain::Interval { lower_bits, upper_bits } => {
            value >= f64::from_bits(*lower_bits) && value <= f64::from_bits(*upper_bits)
        }
        #[allow(clippy::cast_precision_loss, reason = "a level count is far below 2^53")]
        SupportDomain::Categorical { levels } => {
            value.fract() == 0.0 && value >= 0.0 && value < levels.len() as f64
        }
    }
}

/// A conditional law supplied by a provider to a composed model.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderLawDeclaration {
    /// Provider object identity, the produced quantity, the meaning of one draw and the
    /// operations the law supplies.
    pub contract: LawProviderContract,
    /// Variables the law is conditional on, in the order the provider reads them.
    pub parents: Vec<String>,
    /// For each parent, in order, the domain over which the law is valid. A parent value
    /// outside it is refused, never extrapolated.
    pub parent_domains: Vec<SupportDomain>,
    /// Where the produced value lies, declared by the provider and never read from rows the
    /// law was fitted on. Categorical levels are coded by their sorted index.
    pub output_support: SupportDomain,
    /// Whether the produced value is an integer within `output_support`: a count law, whose
    /// support is discrete without being a finite set of levels. The law then has positive
    /// mass at each integer, so the rank of an observed value is an interval. Not admitted
    /// on a binary or categorical support, which are already discrete.
    pub integer_valued: bool,
    /// Atoms of a law that mixes atoms with a continuous part: finite, ascending, distinct and
    /// inside the output support. Empty for every other law.
    pub atoms: Vec<f64>,
    /// How the disturbance couples across worlds.
    pub coupling: DisturbanceCoupling,
    /// The parent values, in parent order, at which the residual of an additive coupling is
    /// drawn. Present exactly for [`DisturbanceCoupling::AdditiveResidual`].
    pub residual_reference: Option<Vec<f64>>,
    /// BLAKE3 digest of a declared closed form of the law, when the provider declares one. The
    /// form itself is not carried here; verification checks the provider's operations against
    /// it.
    pub closed_form_digest: Option<String>,
    /// Mechanisms the provider describes as invariant across regimes or populations. This is
    /// description only: nothing reads it as an admission.
    pub invariance: Vec<TransportAdmission>,
}

impl ProviderLawDeclaration {
    /// The provider contract as a typed scientific object.
    #[must_use]
    pub fn object(&self) -> ExternalScientificObject {
        ExternalScientificObject::Law(self.contract.clone())
    }

    /// Check the structure of the declaration.
    ///
    /// # Errors
    /// The first structural fault.
    pub fn check(&self) -> Result<(), ProviderLawFault> {
        self.object().validate().map_err(ProviderLawFault::Contract)?;
        let mut seen = BTreeSet::new();
        for parent in &self.parents {
            if parent.trim().is_empty() {
                return Err(ProviderLawFault::BlankParent);
            }
            if !seen.insert(parent.as_str()) {
                return Err(ProviderLawFault::DuplicateParent);
            }
        }
        if self.parent_domains.len() != self.parents.len() {
            return Err(ProviderLawFault::ParentDomainCount);
        }
        if self.parent_domains.iter().chain([&self.output_support]).any(|d| !d.is_well_formed()) {
            return Err(ProviderLawFault::MalformedDomain);
        }
        if let Some(missing) = self.missing_coupling_operation() {
            return Err(ProviderLawFault::CouplingOperationMissing(missing));
        }
        if self.integer_valued
            && matches!(
                self.output_support,
                SupportDomain::Binary | SupportDomain::Categorical { .. }
            )
        {
            return Err(ProviderLawFault::MalformedDomain);
        }
        if self.coupling == DisturbanceCoupling::AdditiveResidual
            && (self.output_support != SupportDomain::Real || self.integer_valued)
        {
            return Err(ProviderLawFault::CouplingSupportInadmissible);
        }
        self.check_residual_reference()?;
        self.check_atoms()?;
        if self
            .closed_form_digest
            .as_deref()
            .is_some_and(|digest| antecedent_core::digest_from_hex(digest).is_none())
        {
            return Err(ProviderLawFault::ClosedFormDigest);
        }
        if self.invariance.iter().any(|admission| admission.variable_id.trim().is_empty()) {
            return Err(ProviderLawFault::BlankInvariance);
        }
        Ok(())
    }

    fn check_residual_reference(&self) -> Result<(), ProviderLawFault> {
        let additive = self.coupling == DisturbanceCoupling::AdditiveResidual;
        match (&self.residual_reference, additive) {
            (None, false) => Ok(()),
            (Some(reference), true)
                if reference.len() == self.parents.len()
                    && reference
                        .iter()
                        .zip(&self.parent_domains)
                        .all(|(value, domain)| domain_contains(domain, *value)) =>
            {
                Ok(())
            }
            _ => Err(ProviderLawFault::ResidualReference),
        }
    }

    fn check_atoms(&self) -> Result<(), ProviderLawFault> {
        if self.atoms.is_empty() {
            return Ok(());
        }
        let finite_support = matches!(
            self.output_support,
            SupportDomain::Binary | SupportDomain::Categorical { .. }
        );
        if finite_support
            || self.integer_valued
            || self.coupling == DisturbanceCoupling::AdditiveResidual
            || self.atoms.iter().any(|atom| !domain_contains(&self.output_support, *atom))
            || self.atoms.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(ProviderLawFault::InvalidAtoms);
        }
        // The mass of an atom is the probability the law reports there.
        if self.coupling == DisturbanceCoupling::RankPreserving
            && !self.declares(ExternalCapability::LogProbability)
        {
            return Err(ProviderLawFault::CouplingOperationMissing(
                ExternalCapability::LogProbability,
            ));
        }
        Ok(())
    }

    /// Check the contract and the facts beside it.
    ///
    /// # Errors
    /// The first structural fault, as the contract error it corresponds to. [`Self::check`]
    /// names the fault itself.
    pub fn validate(&self) -> Result<(), ExternalContractError> {
        self.check().map_err(ExternalContractError::from)
    }

    /// Whether the law declares `operation`.
    #[must_use]
    pub fn declares(&self, operation: ExternalCapability) -> bool {
        self.contract.capabilities.contains(&operation)
    }

    /// The first operation the declared coupling needs and the law does not declare, if any.
    /// Always `None` for [`DisturbanceCoupling::None`], which needs none (and supports no
    /// counterfactual).
    #[must_use]
    pub fn missing_coupling_operation(&self) -> Option<ExternalCapability> {
        self.coupling.required_operations().iter().copied().find(|op| !self.declares(*op))
    }

    /// Canonical digest of every field: the provider contract (identity, quantities, meaning
    /// and operations), the parents and their domains, the output support, the atoms, the
    /// coupling, the residual reference, the closed-form digest and the descriptive
    /// invariance.
    #[must_use]
    pub fn digest(&self) -> String {
        let mut stream = CanonicalWriter::new(DECLARATION_TAG);
        stream.text(VerifiedContractKind::ConditionalLaw.as_str());
        stream.text(&self.object().contract_digest());
        stream.texts(&self.parents);
        stream.word(self.parent_domains.len() as u64);
        for domain in &self.parent_domains {
            write_support(&mut stream, domain);
        }
        write_support(&mut stream, &self.output_support);
        stream.word(u64::from(self.integer_valued));
        stream.reals(&self.atoms);
        stream.text(self.coupling.as_str());
        match &self.residual_reference {
            Some(reference) => stream.presence(true).reals(reference),
            None => stream.presence(false),
        };
        stream.opt_text(self.closed_form_digest.as_deref());
        stream.word(self.invariance.len() as u64);
        for admission in &self.invariance {
            stream.text(&admission.variable_id).word(match admission.coordinate {
                AdmissionCoordinate::Population => 1,
                AdmissionCoordinate::Regime => 2,
            });
            stream.text(&admission.source_id).text(&admission.target_id);
            match &admission.basis {
                AdmissionBasis::SelectionDiagram { targets } => {
                    stream.word(1).texts(targets);
                }
                AdmissionBasis::DeclaredInvariance { assumption_id } => {
                    stream.word(2).text(assumption_id);
                }
            }
        }
        stream.finish_hex()
    }

    /// The declared operations by their stable names, in declared order.
    #[must_use]
    pub fn operation_names(&self) -> Vec<&'static str> {
        self.contract.capabilities.iter().map(|c| capability_name(*c)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DistributionMeaning, ExternalTrustState, ExternalVerificationError, ObservationOrigin,
        ProviderObjectIdentity, QuantityRole, ScientificQuantity, VerificationProbe,
        VerificationProbeKind, verify_conditional_law, verify_conditional_law_run,
        verify_external_object,
    };
    use ExternalCapability as C;

    type Edit = (&'static str, Box<dyn Fn(&mut ProviderLawDeclaration)>);

    fn declaration(capabilities: &[C], coupling: DisturbanceCoupling) -> ProviderLawDeclaration {
        ProviderLawDeclaration {
            contract: LawProviderContract {
                identity: ProviderObjectIdentity {
                    provider_id: "provider".into(),
                    object_id: "law".into(),
                    version_id: "v1".into(),
                    snapshot_id: "snapshot".into(),
                    request_id: "request".into(),
                },
                quantities: vec![ScientificQuantity {
                    variable_id: "Y".into(),
                    variable_name: "Y".into(),
                    role: QuantityRole::Outcome,
                    units: "u".into(),
                    population_id: "pop".into(),
                    regime_id: "observational".into(),
                    horizon: 0,
                    functional_id: "realization".into(),
                    conditioning: Vec::new(),
                    transform_id: "identity".into(),
                }],
                meaning: DistributionMeaning::InterventionalPredictive,
                capabilities: capabilities.to_vec(),
            },
            parents: vec!["X".into()],
            parent_domains: vec![SupportDomain::Real],
            output_support: SupportDomain::Real,
            integer_valued: false,
            atoms: Vec::new(),
            coupling,
            residual_reference: (coupling == DisturbanceCoupling::AdditiveResidual)
                .then(|| vec![0.0]),
            closed_form_digest: None,
            invariance: Vec::new(),
        }
    }

    fn ranked() -> ProviderLawDeclaration {
        declaration(
            &[C::Sample, C::Cdf, C::Quantile, C::LogProbability, C::Mean],
            DisturbanceCoupling::RankPreserving,
        )
    }

    fn additive() -> ProviderLawDeclaration {
        declaration(&[C::Sample, C::Mean], DisturbanceCoupling::AdditiveResidual)
    }

    fn fault(law: &ProviderLawDeclaration) -> ProviderLawFault {
        law.check().expect_err("the declaration must be refused")
    }

    #[test]
    fn well_formed_declarations_validate() {
        assert_eq!(ranked().check(), Ok(()));
        assert_eq!(additive().validate(), Ok(()));
        assert_eq!(declaration(&[C::Sample], DisturbanceCoupling::None).validate(), Ok(()));
        let mut mixed = ranked();
        mixed.output_support = SupportDomain::NonNegative;
        mixed.atoms = vec![0.0, 2.5];
        assert_eq!(mixed.check(), Ok(()));
        let mut finite = ranked();
        finite.output_support = SupportDomain::Binary;
        assert_eq!(finite.check(), Ok(()));
    }

    #[test]
    fn a_coupling_names_the_operations_it_needs_and_none_is_inferred() {
        let no_mean = declaration(&[C::Sample], DisturbanceCoupling::AdditiveResidual);
        assert_eq!(no_mean.missing_coupling_operation(), Some(C::Mean));
        assert_eq!(fault(&no_mean), ProviderLawFault::CouplingOperationMissing(C::Mean));
        let rank_missing = declaration(&[C::Cdf], DisturbanceCoupling::RankPreserving);
        assert_eq!(rank_missing.missing_coupling_operation(), Some(C::Quantile));
        assert_eq!(
            ExternalContractError::from(fault(&rank_missing)),
            ExternalContractError::MissingCapability(C::Quantile)
        );
        // A law that happens to supply a cdf and a quantile has declared no coupling.
        let uncoupled = declaration(&[C::Cdf, C::Quantile], DisturbanceCoupling::None);
        assert_eq!(uncoupled.missing_coupling_operation(), None);
        assert_eq!(uncoupled.coupling, DisturbanceCoupling::None);
        assert_eq!(
            DisturbanceCoupling::from_name("rank_preserving"),
            Some(DisturbanceCoupling::RankPreserving)
        );
        assert_eq!(DisturbanceCoupling::from_name("inferred"), None);
    }

    #[test]
    fn each_structural_rule_refuses_its_own_fault() {
        let with = |edit: &dyn Fn(&mut ProviderLawDeclaration)| {
            let mut law = ranked();
            edit(&mut law);
            law
        };
        assert_eq!(fault(&with(&|l| l.parents = vec![" ".into()])), ProviderLawFault::BlankParent);
        let repeated = with(&|l| {
            l.parents = vec!["X".into(), "X".into()];
            l.parent_domains = vec![SupportDomain::Real; 2];
        });
        assert_eq!(fault(&repeated), ProviderLawFault::DuplicateParent);
        assert_eq!(repeated.validate(), Err(ExternalContractError::DuplicateDeclaration));
        assert_eq!(
            fault(&with(&|l| l.parent_domains.clear())),
            ProviderLawFault::ParentDomainCount
        );
        assert_eq!(
            fault(&with(&|l| l.parent_domains = vec![SupportDomain::interval(2.0, 1.0)])),
            ProviderLawFault::MalformedDomain
        );
        assert_eq!(
            fault(&with(&|l| l.output_support =
                SupportDomain::Categorical { levels: vec!["b".into(), "a".into()] })),
            ProviderLawFault::MalformedDomain
        );
        assert_eq!(
            fault(&with(&|l| l.closed_form_digest = Some("not hex".into()))),
            ProviderLawFault::ClosedFormDigest
        );
        let mut blank = ranked();
        blank.invariance.push(TransportAdmission {
            variable_id: " ".into(),
            coordinate: AdmissionCoordinate::Regime,
            source_id: "a".into(),
            target_id: "b".into(),
            basis: AdmissionBasis::DeclaredInvariance { assumption_id: "m".into() },
        });
        assert_eq!(fault(&blank), ProviderLawFault::BlankInvariance);
        let mut bad_contract = ranked();
        bad_contract.contract.capabilities.clear();
        assert!(matches!(fault(&bad_contract), ProviderLawFault::Contract(_)));
    }

    #[test]
    fn an_additive_coupling_needs_an_unbounded_real_output_and_its_reference() {
        for support in [
            SupportDomain::NonNegative,
            SupportDomain::Binary,
            SupportDomain::interval(0.0, 1.0),
            SupportDomain::Categorical { levels: vec!["a".into(), "b".into()] },
        ] {
            let mut law = additive();
            law.output_support = support;
            assert_eq!(fault(&law), ProviderLawFault::CouplingSupportInadmissible);
        }
        let mut missing = additive();
        missing.residual_reference = None;
        assert_eq!(fault(&missing), ProviderLawFault::ResidualReference);
        let mut short = additive();
        short.residual_reference = Some(vec![0.0, 0.0]);
        assert_eq!(fault(&short), ProviderLawFault::ResidualReference);
        let mut outside = additive();
        outside.parent_domains = vec![SupportDomain::NonNegative];
        outside.residual_reference = Some(vec![-1.0]);
        assert_eq!(fault(&outside), ProviderLawFault::ResidualReference);
        let mut stray = ranked();
        stray.residual_reference = Some(vec![0.0]);
        assert_eq!(fault(&stray), ProviderLawFault::ResidualReference);
    }

    #[test]
    fn an_integer_valued_support_is_declared_and_refused_where_it_means_nothing() {
        let mut count = ranked();
        count.output_support = SupportDomain::NonNegative;
        count.integer_valued = true;
        assert_eq!(count.check(), Ok(()));
        assert_ne!(count.digest(), {
            let mut continuous = count.clone();
            continuous.integer_valued = false;
            continuous.digest()
        });
        for support in
            [SupportDomain::Binary, SupportDomain::Categorical { levels: vec!["a".into()] }]
        {
            let mut law = count.clone();
            law.output_support = support;
            assert_eq!(fault(&law), ProviderLawFault::MalformedDomain);
        }
        let mut additive_count = additive();
        additive_count.integer_valued = true;
        assert_eq!(fault(&additive_count), ProviderLawFault::CouplingSupportInadmissible);
        let mut with_atoms = count.clone();
        with_atoms.atoms = vec![0.0];
        assert_eq!(fault(&with_atoms), ProviderLawFault::InvalidAtoms);
    }

    #[test]
    fn atoms_are_admitted_only_on_a_continuous_support_with_a_log_probability() {
        let mixed = |atoms: Vec<f64>| {
            let mut law = ranked();
            law.output_support = SupportDomain::NonNegative;
            law.atoms = atoms;
            law
        };
        assert_eq!(fault(&mixed(vec![-1.0])), ProviderLawFault::InvalidAtoms);
        assert_eq!(fault(&mixed(vec![1.0, 0.5])), ProviderLawFault::InvalidAtoms);
        assert_eq!(fault(&mixed(vec![1.0, 1.0])), ProviderLawFault::InvalidAtoms);
        assert_eq!(fault(&mixed(vec![f64::NAN])), ProviderLawFault::InvalidAtoms);
        let mut finite = mixed(vec![0.0]);
        finite.output_support = SupportDomain::Binary;
        assert_eq!(fault(&finite), ProviderLawFault::InvalidAtoms);
        let mut additive_atoms = additive();
        additive_atoms.atoms = vec![0.0];
        assert_eq!(fault(&additive_atoms), ProviderLawFault::InvalidAtoms);
        let mut no_density = mixed(vec![0.0]);
        no_density.contract.capabilities.retain(|c| *c != C::LogProbability);
        assert_eq!(
            fault(&no_density),
            ProviderLawFault::CouplingOperationMissing(C::LogProbability)
        );
    }

    #[test]
    fn the_digest_moves_with_every_single_field() {
        let mut base = ranked();
        base.atoms = vec![0.0];
        base.output_support = SupportDomain::NonNegative;
        base.closed_form_digest = Some("a".repeat(64));
        base.invariance.push(TransportAdmission {
            variable_id: "X".into(),
            coordinate: AdmissionCoordinate::Regime,
            source_id: "a".into(),
            target_id: "b".into(),
            basis: AdmissionBasis::DeclaredInvariance { assumption_id: "m".into() },
        });
        let edits: Vec<Edit> = vec![
            ("provider", Box::new(|l| l.contract.identity.provider_id = "other".into())),
            ("object", Box::new(|l| l.contract.identity.object_id = "other".into())),
            ("version", Box::new(|l| l.contract.identity.version_id = "other".into())),
            ("snapshot", Box::new(|l| l.contract.identity.snapshot_id = "other".into())),
            ("request", Box::new(|l| l.contract.identity.request_id = "other".into())),
            ("quantity", Box::new(|l| l.contract.quantities[0].units = "other".into())),
            (
                "meaning",
                Box::new(|l| l.contract.meaning = DistributionMeaning::PosteriorPredictive),
            ),
            ("operations", Box::new(|l| l.contract.capabilities.push(C::Covariance))),
            ("parents", Box::new(|l| l.parents = vec!["Z".into()])),
            ("parent domain", Box::new(|l| l.parent_domains = vec![SupportDomain::NonNegative])),
            ("output support", Box::new(|l| l.output_support = SupportDomain::Real)),
            ("integer valued", Box::new(|l| l.integer_valued = true)),
            ("atoms", Box::new(|l| l.atoms = vec![1.0])),
            ("coupling", Box::new(|l| l.coupling = DisturbanceCoupling::None)),
            ("reference", Box::new(|l| l.residual_reference = Some(vec![0.0]))),
            ("closed form", Box::new(|l| l.closed_form_digest = Some("b".repeat(64)))),
            ("closed form absent", Box::new(|l| l.closed_form_digest = None)),
            ("invariance", Box::new(|l| l.invariance[0].target_id = "c".into())),
            ("invariance absent", Box::new(|l| l.invariance.clear())),
        ];
        let reference = base.digest();
        assert_eq!(base.clone().digest(), reference);
        let mut seen = BTreeSet::from([reference.clone()]);
        for (field, edit) in &edits {
            let mut changed = base.clone();
            edit(&mut changed);
            let digest = changed.digest();
            assert_ne!(digest, reference, "the digest ignores {field}");
            assert!(seen.insert(digest), "the edit of {field} collides with another edit");
        }
    }

    fn passing(kinds: &[VerificationProbeKind]) -> Vec<VerificationProbe> {
        kinds
            .iter()
            .map(|kind| VerificationProbe {
                kind: *kind,
                observed: 0.0,
                expected: 0.0,
                tolerance: 1e-9,
            })
            .collect()
    }

    fn typed_probes() -> Vec<VerificationProbe> {
        use VerificationProbeKind as P;
        passing(&[
            P::KnownTruth,
            P::Shape,
            P::Support,
            P::Normalization,
            P::Moments,
            P::SeededBehavior,
        ])
    }

    #[test]
    fn typed_contract_coverage_does_not_verify_the_conditional_law() {
        let law = ranked();
        let typed = verify_external_object(&law.object(), &typed_probes()).unwrap();
        let typed_state = ExternalTrustState::ExactRequestVerified(Box::new(typed));
        assert!(typed_state.verifies(&law.object()));
        assert!(!typed_state.verifies_conditional_law(&law));

        let probes = passing(&law.required_probes());
        let receipt = verify_conditional_law_run(&law, &probes).unwrap();
        assert!(receipt.covers_conditional_law(&law));
        assert_eq!(receipt.observation_origin_of(&law), Some(ObservationOrigin::LibraryRun));
        // The conditional receipt does not stand in for the typed contract either.
        assert!(!receipt.covers(&law.object()));
        let state = ExternalTrustState::ExactRequestVerified(Box::new(receipt.clone()));
        assert!(state.verifies_conditional_law(&law));
        assert!(!state.verifies(&law.object()));
        assert_eq!(receipt.coupling_round_trip_tolerance(&law), Some(1e-9));

        // The same probes reported by the caller cover the declaration and verify nothing.
        let reported = verify_conditional_law(&law, &probes).unwrap();
        assert!(reported.covers_conditional_law(&law));
        assert_eq!(reported.observation_origin_of(&law), Some(ObservationOrigin::CallerReported));
        assert!(!reported.covers_library_run_conditional_law(&law));
        assert!(
            !ExternalTrustState::ExactRequestVerified(Box::new(reported.clone()))
                .verifies_conditional_law(&law)
        );
        assert_ne!(reported.digest(), receipt.digest());

        // Attestation and native support verify nothing.
        let attested = ExternalTrustState::attest(&law.object(), "supplier").unwrap();
        assert!(!attested.verifies_conditional_law(&law));
        assert!(!ExternalTrustState::NativeSupported.verifies_conditional_law(&law));

        // Any change to the declaration is a different request.
        let mut other = law.clone();
        other.output_support = SupportDomain::NonNegative;
        assert!(!state.verifies_conditional_law(&other));
        let mut closed = law.clone();
        closed.closed_form_digest = Some("c".repeat(64));
        assert!(!state.verifies_conditional_law(&closed));
    }

    #[test]
    fn the_conditional_law_needs_the_probes_its_declaration_implies() {
        use VerificationProbeKind as P;
        let mut law = ranked();
        law.closed_form_digest = Some("d".repeat(64));
        let required = law.required_probes();
        assert!(required.contains(&P::CouplingRoundTrip));
        assert!(required.contains(&P::ClosedFormAgreement));
        assert!(
            !declaration(&[C::Sample], DisturbanceCoupling::None)
                .required_probes()
                .contains(&P::CouplingRoundTrip)
        );
        for missing in [P::CouplingRoundTrip, P::ClosedFormAgreement] {
            let probes: Vec<_> =
                passing(&required).into_iter().filter(|p| p.kind != missing).collect();
            assert_eq!(
                verify_conditional_law(&law, &probes).unwrap_err(),
                ExternalVerificationError::MissingProbe(missing)
            );
        }
        let mut failing = passing(&required);
        failing.iter_mut().find(|p| p.kind == P::CouplingRoundTrip).unwrap().observed = 1.0;
        assert_eq!(
            verify_conditional_law(&law, &failing).unwrap_err(),
            ExternalVerificationError::FailedProbe(P::CouplingRoundTrip)
        );
        // An invalid declaration is refused before any probe is read.
        let mut invalid = law.clone();
        invalid.parents.clear();
        assert!(matches!(
            verify_conditional_law(&invalid, &passing(&required)),
            Err(ExternalVerificationError::Contract(_))
        ));
    }
}
