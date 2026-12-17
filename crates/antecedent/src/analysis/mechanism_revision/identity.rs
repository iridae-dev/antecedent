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

impl Canonical for MeanContrast {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.text(&self.outcome);
        out.ordered_items(&self.arms, |out, arm| {
            out.real(arm.weight);
            arm.interventions.encode(out);
        });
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
        out.texts(&self.variables);
        out.ordered_items(&self.edges, |out, edge| edge.encode(out));
        self.search_incomplete.encode(out);
        self.orientation_conflict.encode(out);
        self.population_id.encode(out);
    }
}

impl Canonical for SampleTable {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.texts(&self.variables);
        out.ordered_items(&self.columns, |out, column| {
            out.reals(column);
        });
    }
}

impl Canonical for FiniteValidationRows {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.texts(self.variables());
        out.ordered_items(self.rows(), |out, row| {
            out.texts(row);
        });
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
        out.text(self.role.as_str());
        out.ordered_items(&self.sources, |out, source| source.digest().encode(out));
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
        out.reals(&self.values);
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
                out.reals(&prior.support);
                out.reals(&prior.probabilities);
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
        out.bytes(self.version.as_bytes());
        out.ordered_items(&self.evidence, |out, source| source.digest().encode(out));
        out.reals(&self.row_counts);
        self.log_sigma_standard_error.encode(out);
    }
}

impl Canonical for JointBetweenSpec {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self {
            Self::Fixed(covariance) => {
                variant(out, "fixed");
                out.reals(covariance);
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
                out.reals(covariance);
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
        out.ordered_items(&self.more_versions, |out, version| {
            out.bytes(version.as_bytes());
        });
        self.within.encode(out);
        self.evidence_dependence.encode(out);
    }
}

impl Canonical for JointPoolingSpec {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.coordinates.encode(out);
        self.between.encode(out);
        out.text(&self.covariance_id);
        out.ordered_items(&self.members, |out, member| member.encode(out));
    }
}

impl Canonical for MechanismPoolingRequest {
    fn encode(&self, out: &mut CanonicalWriter) {
        self.parent.encode(out);
        out.ordered_items(&self.children, |out, child| child.encode(out));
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
        out.reals(&self.covariance);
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
        out.ordered_items(&self.candidates, |out, candidate| candidate.encode(out));
        out.reals(self.weights_of().weights());
        self.config.encode(out);
    }
}

impl Canonical for super::PooledMechanismSet {
    /// The pooling: its admission and the premises it pooled.
    fn encode(&self, out: &mut CanonicalWriter) {
        out.bytes(self.admission.identity().as_bytes());
        if let Some(joint) = &self.joint {
            variant(out, "joint").bytes(joint.admission.identity().as_bytes());
            Wire(&joint.premises).encode(out);
        } else {
            variant(out, "scalar");
            if let Some(premises) = &self.premises {
                Wire(premises).encode(out);
            } else {
                let members = std::iter::once(self.pooled.parent()).chain(self.pooled.children());
                encode_pooled_members(
                    out,
                    &members.map(|m| (m.form(), m.uncertainty())).collect::<Vec<_>>(),
                );
            }
        }
    }
}

/// The scalar pooling's mechanisms: the parent, then the children in pooling order, under one
/// count so a child cannot be read as the start of whatever follows.
fn encode_pooled_members(
    out: &mut CanonicalWriter,
    members: &[(&MechanismForm, Option<&MechanismUncertainty>)],
) {
    out.ordered_items(members, |out, (form, uncertainty)| {
        form.encode(out);
        uncertainty.encode(out);
    });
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
    fn the_children_of_a_pooled_set_are_counted() {
        let form = |intercept: f64| MechanismForm::LinearGaussian {
            intercept,
            sigma: 1.0,
            coefficients: Vec::new(),
        };
        let (parent, child, other) = (form(0.0), form(1.0), form(2.0));
        // The members, then whatever the enclosing declaration writes next.
        let bytes = |members: &[(&MechanismForm, Option<&MechanismUncertainty>)],
                     next: &[&MechanismForm]| {
            let mut out = CanonicalWriter::new("antecedent.test.pooled");
            encode_pooled_members(&mut out, members);
            for form in next {
                form.encode(&mut out);
                Option::<MechanismUncertainty>::None.encode(&mut out);
            }
            out.finish()
        };
        // A child, then a following field shaped like a second child, used to be the same
        // stream as two children.
        let one_child_then_a_field = bytes(&[(&parent, None), (&child, None)], &[&other]);
        let two_children = bytes(&[(&parent, None), (&child, None), (&other, None)], &[]);
        assert_ne!(one_child_then_a_field, two_children);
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

    #[test]
    fn fa7_validation_and_sample_axes() {
        for finite in [true, false] {
            crate::identity_laws::injective(
                &(0..16).collect::<Vec<_>>(),
                |m| *m,
                |&m| {
                    let mut vars = vec!["x".to_owned(), "y".to_owned()];
                    if m & 1 != 0 {
                        vars.reverse();
                    }
                    let mut rows = vec![vec![1, 2], vec![3, 4]];
                    if m & 2 != 0 {
                        rows.reverse();
                    }
                    if m & 4 != 0 {
                        for r in &mut rows {
                            r.reverse();
                        }
                    }
                    if m & 8 != 0 {
                        rows.push(rows[0].clone());
                    }
                    Some(question("test", |d| {
                        if finite {
                            let table = FiniteValidationRows::new(
                                vars,
                                rows.iter()
                                    .map(|r| r.iter().map(ToString::to_string).collect())
                                    .collect(),
                            )
                            .unwrap();
                            d.field("table", &table);
                        } else {
                            let table = SampleTable {
                                variables: vars,
                                columns: (0..2)
                                    .map(|i| rows.iter().map(|r| f64::from(r[i])).collect())
                                    .collect(),
                            };
                            d.field("table", &table);
                        }
                    }))
                },
            );
        }
    }

    #[test]
    fn fa7_edge_and_contrast_roles() {
        crate::identity_laws::injective(
            &(0..16).collect::<Vec<_>>(),
            |m| *m,
            |&m| {
                let end =
                    |id: &str, mark| DiscoveredEndpoint { variable_id: id.into(), lag: 0, mark };
                let edge = |to| DiscoveredEdge {
                    a: end("x", DiscoveredMark::Tail),
                    b: end(to, DiscoveredMark::Arrow),
                    settled: true,
                };
                let mut v = DiscoveredStructureView {
                    variables: vec!["x".into(), "y".into(), "z".into()],
                    edges: vec![edge("y"), edge("z")],
                    ..Default::default()
                };
                if m & 1 != 0 {
                    v.variables.reverse();
                }
                if m & 2 != 0 {
                    v.edges.reverse();
                }
                if m & 4 != 0 {
                    v.edges[0].a.lag = 1;
                }
                if m & 8 != 0 {
                    v.edges.push(v.edges[0].clone());
                }
                Some(question("test", |d| {
                    d.field("view", &v);
                }))
            },
        );
        crate::identity_laws::injective(
            &(0..16).collect::<Vec<_>>(),
            |m| *m,
            |&m| {
                let mut c = contrast(1.);
                c.arms[0].interventions.push(("z".into(), 2.));
                c.arms.extend(contrast(-1.).arms);
                if m & 1 != 0 {
                    c.arms[0].interventions.reverse();
                }
                if m & 2 != 0 {
                    c.arms[0].interventions[0].1 += 1.;
                }
                if m & 4 != 0 {
                    c.arms.reverse();
                }
                if m & 8 != 0 {
                    c.arms[0].weight *= 2.;
                }
                Some(question("test", |d| {
                    d.field("contrast", &c);
                }))
            },
        );
    }

    #[test]
    fn fa7_pooling_roles() {
        let version = |n| {
            MechanismVersionId::from_digest(antecedent_core::SemanticDigest::from_bytes([n; 32]))
        };
        let member = |n| JointMemberSpec {
            more_versions: vec![version(n), version(3)],
            within: JointWithinSpec::Supplied(vec![1., 2.]),
            evidence_dependence: None,
        };
        crate::identity_laws::injective(
            &(0..16).collect::<Vec<_>>(),
            |m| *m,
            |&m| {
                let mut v = member(1);
                if m & 1 != 0 {
                    v.more_versions.reverse();
                }
                if m & 2 != 0 {
                    v.more_versions.push(version(3));
                }
                if m & 4 != 0 {
                    v.within = JointWithinSpec::Supplied(vec![2., 1.]);
                }
                if m & 8 != 0 {
                    v.evidence_dependence = Some("d".into());
                }
                Some(question("test", |d| {
                    d.field("member", &v);
                }))
            },
        );
        let joint = |m: i32| {
            let mut coords = vec![
                ParameterId { mechanism: "x".into(), term: ParameterTerm::Intercept },
                ParameterId { mechanism: "y".into(), term: ParameterTerm::Intercept },
            ];
            if m & 1 != 0 {
                coords.reverse();
            }
            let mut members = vec![member(1), member(2)];
            if m & 2 != 0 {
                members.reverse();
            }
            if m & 4 != 0 {
                members[0].more_versions.reverse();
            }
            JointPoolingSpec {
                coordinates: Some(coords),
                between: JointBetweenSpec::EstimatedReml,
                covariance_id: format!("cov{}", m & 8),
                members,
            }
        };
        crate::identity_laws::injective(
            &(0..16).collect::<Vec<_>>(),
            |m| *m,
            |&m| {
                Some(question("test", |d| {
                    d.field("joint", &joint(m));
                }))
            },
        );
        crate::identity_laws::injective(
            &(0..16).collect::<Vec<_>>(),
            |m| *m,
            |&m| {
                let unit = |n| PoolingMemberSpec {
                    version: version(n),
                    evidence: vec![],
                    row_counts: vec![],
                    log_sigma_standard_error: None,
                };
                let mut req = MechanismPoolingRequest {
                    parent: unit(0),
                    children: vec![unit(1), unit(2)],
                    exchangeability: ModelExchangeability::ParentAndChildren,
                    assumption_id: Some("a".into()),
                    tau: TauTreatment::Reml,
                    continuity: ContinuityHandling::Refuse,
                    joint: None,
                };
                if m & 1 != 0 {
                    req.children.reverse();
                }
                if m & 2 != 0 {
                    std::mem::swap(&mut req.parent, &mut req.children[0]);
                }
                if m & 4 != 0 {
                    req.children.push(unit(2));
                }
                if m & 8 != 0 {
                    req.joint = Some(joint(0));
                }
                Some(question("test", |d| {
                    d.field("request", &req);
                }))
            },
        );
    }
}

#[cfg(test)]
use crate as facade;
#[cfg(test)]
#[path = "../../../tests/common/revision_stack.rs"]
mod stack_fixture;

#[cfg(test)]
mod stack_tests {
    use super::*;
    #[test]
    fn fa7_membership_binds_source_to_role() {
        use antecedent_contract::mechanism_revision::EvidenceRole;
        let fx = stack_fixture::fixture();
        let mut ids = std::collections::BTreeSet::new();
        for source in [fx.overlap_fit, fx.overlap_valid] {
            for role in [EvidenceRole::Fit, EvidenceRole::Validation] {
                let membership = EvidenceMembership::new(role, [source]);
                assert!(ids.insert(question("test", |d| {
                    d.field("membership", &membership);
                })));
            }
        }
    }

    #[test]
    fn fa7_stack_candidate_and_weight_roles() {
        let fx = stack_fixture::fixture();
        let mut cases = Vec::new();
        for positive in [false, true] {
            for reverse in [false, true] {
                let ys = vec![1., -1., if positive { 1. } else { -1. }];
                let mut stack = stack_fixture::stack_slopes(&fx, (1., -1.), None, ys);
                let weights = stack.weights().weights();
                assert_eq!(weights[0] > weights[1], positive);
                // Exercise the raw writer with the same fitted weights after exchanging candidates.
                if reverse {
                    stack.candidates.reverse();
                }
                let id = question("test", |d| {
                    d.field("stack", &stack);
                });
                cases.push(((positive, reverse), id));
            }
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }
}
