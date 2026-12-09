//! Canonical identities of the inputs of mechanism composition and revision operations.
//!
//! The program an operation publishes under is identified by the operation, the composition or
//! stack it runs over and every input of the call, each written by the repository's canonical
//! encoding ([`Canonical`]) and never rendered through `Debug`. A wire type is written by its
//! CBOR wire; a type with no wire writes its fields.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::SourceId;
use antecedent_core::CanonicalWriter;
use antecedent_model::compose::pooling::{
    ContinuityHandling, Exchangeability as ModelExchangeability, TauTreatment,
};
use antecedent_model::compose::stacked::{CandidateDependence, FiniteValidationRows};
use antecedent_model::compose::{
    CrossCovarianceBlock, MeanContrast, MechanismForm, MechanismUncertainty, ParameterId,
    ParameterTerm, SampleTable, TabularRow, UncertaintyMeaning,
};

use super::{
    DecisionArm, DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    EvidenceMembership, JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec,
    MechanismPoolingRequest, MechanismVersionId, PoolingMemberSpec, StackCandidate,
    StackValidation, StackedDecisionState, StackedMechanismComposition, StackedPriorConfig,
    StackedWeightBasis, StackingConfig, StateUncertainty,
};
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire, unencodable, variant};
use antecedent_design::decision_structural::StructuralAtom;

/// The identity of an operation: its `entry` and the inputs `build` declares.
pub(crate) fn question(entry: &str, build: impl FnOnce(&mut Declaration)) -> [u8; 32] {
    let mut declaration = Declaration::new(&format!("{entry}.v1"));
    build(&mut declaration);
    declaration.finish()
}

fn strings(out: &mut CanonicalWriter, values: &[String]) {
    out.word(values.len() as u64);
    for value in values {
        out.text(value);
    }
}

fn reals(out: &mut CanonicalWriter, values: &[f64]) {
    out.reals(values);
}

impl Canonical for MeanContrast {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.outcome).word(self.arms.len() as u64);
        for arm in &self.arms {
            out.real(arm.weight);
            arm.interventions.encode(out);
        }
    }
}

impl Canonical for CandidateDependence {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::AssumptionFreeBound => variant(out, "assumption_free_bound"),
            Self::DeclaredIndependent => variant(out, "declared_independent"),
        };
    }
}

impl Canonical for DecisionArm {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.regime_id);
        self.interventions.encode(out);
    }
}

impl Canonical for StructuralAtom {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.id);
        self.probability.encode(out);
        self.evidence.encode(out);
    }
}

impl Canonical for StateUncertainty {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::PointOnly => variant(out, "point_only"),
            Self::DeclaredParameterLaw => variant(out, "declared_parameter_law"),
        };
    }
}

impl Canonical for StackedDecisionState {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::MeanContrast { contrast, uncertainty } => {
                variant(out, "mean_contrast");
                contrast.encode(out);
                uncertainty.encode(out);
            }
            Self::EventProbability { interventions, event } => {
                variant(out, "event_probability");
                interventions.encode(out);
                event.encode(out);
            }
        }
    }
}

impl Canonical for StackedWeightBasis {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Point => variant(out, "point"),
            Self::ReplicateMean => variant(out, "replicate_mean"),
            Self::Replicate(index) => variant(out, "replicate").word(*index as u64),
        };
    }
}

impl Canonical for StackedPriorConfig {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.weights.encode(out);
        out.word(self.draws_per_structure as u64);
    }
}

impl Canonical for crate::class_prior::ClassPrior {
    fn encode(&self, out: &mut CanonicalWriter) {
        Wire(&self.identity_wire()).encode(out);
    }
}

impl Canonical for DiscoveredMark {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Tail => variant(out, "tail"),
            Self::Arrow => variant(out, "arrow"),
            Self::Circle => variant(out, "circle"),
            Self::Conflict => variant(out, "conflict"),
            // A mark the encoding has no arm for cannot be written under a shared tag.
            _ => {
                unencodable(out, "discovered mark");
                out
            }
        };
    }
}

impl Canonical for DiscoveredEndpoint {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.variable_id).word(u64::from(self.lag));
        self.mark.encode(out);
    }
}

impl Canonical for DiscoveredEdge {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.a.encode(out);
        self.b.encode(out);
        self.settled.encode(out);
    }
}

impl Canonical for DiscoveredStructureView {
    fn encode(&self, out: &mut CanonicalWriter) {
        strings(out, &self.variables);
        out.word(self.edges.len() as u64);
        for edge in &self.edges {
            edge.encode(out);
        }
        self.search_incomplete.encode(out);
        self.orientation_conflict.encode(out);
        self.population_id.encode(out);
    }
}

impl Canonical for SampleTable {
    fn encode(&self, out: &mut CanonicalWriter) {
        strings(out, &self.variables);
        out.word(self.columns.len() as u64);
        for column in &self.columns {
            reals(out, column);
        }
    }
}

impl Canonical for FiniteValidationRows {
    fn encode(&self, out: &mut CanonicalWriter) {
        strings(out, self.variables());
        out.word(self.rows().len() as u64);
        for row in self.rows() {
            strings(out, row);
        }
    }
}

impl Canonical for StackValidation {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Gaussian(table) => {
                variant(out, "gaussian");
                table.encode(out);
            }
            Self::Finite(rows) => {
                variant(out, "finite");
                rows.encode(out);
            }
            Self::GaussianInterventional { table, regimes } => {
                variant(out, "gaussian_interventional");
                table.encode(out);
                regimes.encode(out);
            }
            Self::FiniteInterventional { rows, regimes } => {
                variant(out, "finite_interventional");
                rows.encode(out);
                regimes.encode(out);
            }
        }
    }
}

impl Canonical for EvidenceMembership {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(self.role.as_str()).word(self.sources.len() as u64);
        for source in &self.sources {
            source.digest().encode(out);
        }
        self.declared_reuse.encode(out);
    }
}

impl Canonical for StackingConfig {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.replicates as u64)
            .word(self.seed)
            .real(self.stacking.tolerance())
            .word(self.stacking.max_iterations() as u64);
    }
}

impl Canonical for ParameterTerm {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Intercept => variant(out, "intercept"),
            Self::Coefficient(parent) => variant(out, "coefficient").text(parent),
        };
    }
}

impl Canonical for ParameterId {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.mechanism);
        self.term.encode(out);
    }
}

impl Canonical for CrossCovarianceBlock {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.first).text(&self.second);
        self.first_parameters.encode(out);
        self.second_parameters.encode(out);
        reals(out, &self.values);
    }
}

impl Canonical for ModelExchangeability {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::ParentAndChildren => variant(out, "parent_and_children"),
            Self::ChildrenAroundParent => variant(out, "children_around_parent"),
        };
    }
}

impl Canonical for TauTreatment {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Reml => variant(out, "reml"),
            Self::DerSimonianLaird => variant(out, "dersimonian_laird"),
            Self::Fixed(tau_squared) => variant(out, "fixed").real(*tau_squared),
            Self::Prior(prior) => {
                variant(out, "prior");
                reals(out, &prior.support);
                reals(out, &prior.probabilities);
                out
            }
        };
    }
}

impl Canonical for ContinuityHandling {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Refuse => variant(out, "refuse"),
            Self::HalfCount => variant(out, "half_count"),
        };
    }
}

impl Canonical for PoolingMemberSpec {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.bytes(self.version.as_bytes()).word(self.evidence.len() as u64);
        for source in &self.evidence {
            source.digest().encode(out);
        }
        reals(out, &self.row_counts);
        self.log_sigma_standard_error.encode(out);
    }
}

impl Canonical for JointBetweenSpec {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Fixed(covariance) => {
                variant(out, "fixed");
                reals(out, covariance);
                out
            }
            Self::EstimatedReml => variant(out, "estimated_reml"),
            Self::EstimatedDersimonianLaird => variant(out, "estimated_dersimonian_laird"),
        };
    }
}

impl Canonical for JointWithinSpec {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Supplied(covariance) => {
                variant(out, "supplied");
                reals(out, covariance);
            }
            Self::Derived { cross, independent_by_design } => {
                variant(out, "derived");
                cross.encode(out);
                independent_by_design.encode(out);
            }
        }
    }
}

impl Canonical for JointMemberSpec {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.more_versions.len() as u64);
        for version in &self.more_versions {
            out.bytes(version.as_bytes());
        }
        self.within.encode(out);
        self.evidence_dependence.encode(out);
    }
}

impl Canonical for JointPoolingSpec {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.coordinates.encode(out);
        self.between.encode(out);
        out.text(&self.covariance_id);
        out.word(self.members.len() as u64);
        for member in &self.members {
            member.encode(out);
        }
    }
}

impl Canonical for MechanismPoolingRequest {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.parent.encode(out);
        out.word(self.children.len() as u64);
        for child in &self.children {
            child.encode(out);
        }
        self.exchangeability.encode(out);
        self.assumption_id.encode(out);
        self.tau.encode(out);
        self.continuity.encode(out);
        self.joint.encode(out);
    }
}

impl Canonical for UncertaintyMeaning {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Posterior => variant(out, "posterior"),
            Self::SamplingDistribution => variant(out, "sampling_distribution"),
        };
    }
}

impl Canonical for MechanismUncertainty {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.meaning.encode(out);
        self.parameters.encode(out);
        reals(out, &self.covariance);
    }
}

impl Canonical for TabularRow {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.parent_levels.encode(out);
        self.probabilities.encode(out);
    }
}

impl Canonical for MechanismForm {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::LinearGaussian { intercept, sigma, coefficients } => {
                variant(out, "linear_gaussian").real(*intercept).real(*sigma);
                coefficients.encode(out);
            }
            Self::Tabular { levels, rows } => {
                variant(out, "tabular");
                levels.encode(out);
                rows.encode(out);
            }
        }
    }
}

impl StackCandidate {
    /// The candidate as a declared input of a program: its label, its composition with every
    /// number of its model, and its version.
    pub(super) fn declared(&self, out: &mut CanonicalWriter) {
        out.text(&self.label);
        self.composition.encode(out);
        match self.version {
            Some(version) => out.word(1).bytes(version.as_bytes()),
            None => out.word(0),
        };
    }
}

impl Canonical for StackCandidate {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.declared(out);
    }
}

impl Canonical for StackedMechanismComposition {
    /// The stack: each candidate with its composition's numbers, the weights fitted over them
    /// and the stacking configuration.
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.candidates.len() as u64);
        for candidate in &self.candidates {
            candidate.encode(out);
        }
        reals(out, self.weights_of().weights());
        self.config.encode(out);
    }
}

impl Canonical for super::PooledMechanismSet {
    /// The pooling: its admission and the premises it pooled.
    fn encode(&self, out: &mut CanonicalWriter) {
        out.bytes(self.admission.identity().as_bytes());
        match &self.joint {
            Some(joint) => {
                variant(out, "joint").bytes(joint.admission.identity().as_bytes());
                Wire(&joint.premises).encode(out);
            }
            None => {
                variant(out, "scalar");
                match &self.premises {
                    Some(premises) => Wire(premises).encode(out),
                    None => {
                        self.pooled.parent().form().encode(out);
                        self.pooled.parent().uncertainty().encode(out);
                        for child in self.pooled.children() {
                            child.form().encode(out);
                            child.uncertainty().encode(out);
                        }
                    }
                }
            }
        }
    }
}

impl Canonical for SourceId {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.digest().encode(out);
    }
}

impl Canonical for MechanismVersionId {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.bytes(self.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_model::compose::ContrastArm;

    fn contrast(weight: f64) -> MeanContrast {
        MeanContrast {
            outcome: "y".to_owned(),
            arms: vec![ContrastArm { weight, interventions: vec![("x".to_owned(), 1.0)] }],
        }
    }

    fn identity(contrast: &MeanContrast, level: f64, dependence: CandidateDependence) -> [u8; 32] {
        question("antecedent.test.operation", |d| {
            d.field("contrast", contrast);
            d.field("level", &level);
            d.field("dependence", &dependence);
        })
    }

    #[test]
    fn an_operation_identity_is_deterministic() {
        let a = identity(&contrast(1.0), 0.95, CandidateDependence::DeclaredIndependent);
        let b = identity(&contrast(1.0), 0.95, CandidateDependence::DeclaredIndependent);
        assert_eq!(a, b);
    }

    #[test]
    fn an_operation_identity_follows_every_number() {
        let base = identity(&contrast(1.0), 0.95, CandidateDependence::DeclaredIndependent);
        assert_ne!(base, identity(&contrast(1.5), 0.95, CandidateDependence::DeclaredIndependent));
        assert_ne!(base, identity(&contrast(1.0), 0.90, CandidateDependence::DeclaredIndependent));
        assert_ne!(base, identity(&contrast(1.0), 0.95, CandidateDependence::AssumptionFreeBound));
    }

    #[test]
    fn a_stacking_configuration_identity_follows_its_numbers() {
        let digest = |config: StackingConfig| {
            question("antecedent.test.config", |d| {
                d.field("config", &config);
            })
        };
        assert_eq!(digest(StackingConfig::new(10, 3)), digest(StackingConfig::new(10, 3)));
        assert_ne!(digest(StackingConfig::new(10, 3)), digest(StackingConfig::new(11, 3)));
        assert_ne!(digest(StackingConfig::new(10, 3)), digest(StackingConfig::new(10, 4)));
    }
}
