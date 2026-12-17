//! The set form: an envelope of laws is not a law.
//!
//! A set is an indexed family of declared laws, one per member of a declared class. It declares
//! only the operations that quantify over members: the range of a mean, a bound on a
//! probability, and whether the members agree. It declares no sample, no CDF and no quantile.
//! It becomes one law only when its members agree, or a mixture only under a declared prior;
//! each carries an obligation that says what was assumed.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, SemanticDigest};

use super::ResultLaw;
use super::alignment::AlignmentKey;
use super::declared::{DeclaredLaw, OperationOrigin};
use super::draws::DrawsLaw;
use super::error::{DeclarationError, LawForm, Operation, ResultLawError, shape, undeclared};
use super::mixture::{MixtureBasis, MixtureLaw};
use super::obligation::ObligationRef;
use super::reading::Basis;
use super::support::{LinearFunctional, PROBABILITY_SUM_TOLERANCE};

const SET_TAG: &str = "antecedent.result_law.set.identity.v1";
const CLASS_AGREEMENT_TAG: &str = "antecedent.result_law.set.class_agreement.v2";
const COLLAPSE_TAG: &str = "antecedent.result_law.set.collapse.v2";
const PRIOR_TAG: &str = "antecedent.result_law.set.prior.v2";
const MIXTURE_TAG: &str = "antecedent.result_law.set.mixture.v2";

/// The kind tag of the obligation that the class contains the true member.
pub const CLASS_AGREEMENT_KIND: &str = "class_contains_true_member";
/// The kind tag of the obligation that a prior over the members holds.
pub const DECLARED_PRIOR_KIND: &str = "declared_prior";

/// An operation a set declares: each quantifies over the members.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum SetOperation {
    /// The least and greatest mean over the members.
    RangeOfMean,
    /// The least and greatest probability that a functional is at most a threshold.
    ProbabilityBound,
    /// Whether every member has one content and one set of coordinates.
    MembersAgree,
}

/// An indexed family of declared laws.
#[derive(Clone, Debug, PartialEq)]
pub struct LawSet {
    class: SemanticDigest,
    members: Vec<(SemanticDigest, DeclaredLaw)>,
}

/// Whether two members have one content, one set of coordinates and one reading, subject and
/// basis.
fn agree(a: &DeclaredLaw, b: &DeclaredLaw) -> bool {
    let (x, y) = (a.declaration(), b.declaration());
    a.content_digest() == b.content_digest()
        && x.coordinates() == y.coordinates()
        && x.reading() == y.reading()
        && x.subject() == y.subject()
        && x.basis() == y.basis()
}

impl LawSet {
    /// A set of `members`, each under its key, of the class named by `class`. The members are
    /// kept in key order.
    ///
    /// # Errors
    /// [`DeclarationError::EmptySet`], [`DeclarationError::DuplicateMember`] for a repeated key
    /// and [`DeclarationError::MemberDimension`] for members of different numbers of columns.
    pub fn new(
        class: SemanticDigest,
        mut members: Vec<(SemanticDigest, DeclaredLaw)>,
    ) -> Result<Self, DeclarationError> {
        if members.is_empty() {
            return Err(DeclarationError::EmptySet);
        }
        members.sort_by_key(|a| a.0);
        if members.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(DeclarationError::DuplicateMember);
        }
        let expected = members[0].1.law().dimension();
        for (member, (_, law)) in members.iter().enumerate() {
            let found = law.law().dimension();
            if found != expected {
                return Err(DeclarationError::MemberDimension { member, expected, found });
            }
        }
        Ok(Self { class, members })
    }

    /// The identity of the class the members range over.
    #[must_use]
    pub const fn class(&self) -> &SemanticDigest {
        &self.class
    }

    /// The members in key order, each with its key.
    #[must_use]
    pub fn members(&self) -> &[(SemanticDigest, DeclaredLaw)] {
        &self.members
    }

    /// The identity of the set: the class and every member's key and identity.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(SET_TAG);
        writer.bytes(self.class.as_bytes());
        let members: Vec<(SemanticDigest, SemanticDigest)> =
            self.members.iter().map(|(key, member)| (*key, member.identity())).collect();
        writer.sorted_set(members, |w, (key, identity)| {
            w.bytes(key.as_bytes()).bytes(identity.as_bytes());
        });
        SemanticDigest::from_bytes(writer.finish())
    }

    /// Whether the set declares the member-quantifying operation: every one of them.
    #[must_use]
    pub const fn declares_set_operation(&self, operation: SetOperation) -> bool {
        matches!(
            operation,
            SetOperation::RangeOfMean | SetOperation::ProbabilityBound | SetOperation::MembersAgree
        )
    }

    /// Whether the set declares the law operation `operation`: never. A set of laws has no
    /// sample, CDF or quantile.
    #[must_use]
    pub const fn declares(&self, _operation: Operation) -> bool {
        false
    }

    /// Refuse a law operation asked of the set.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] naming the set form and the operation.
    pub fn require(&self, operation: Operation) -> Result<(), ResultLawError> {
        if self.declares(operation) { Ok(()) } else { Err(undeclared(LawForm::Set, operation)) }
    }

    /// The least and greatest mean of column `column` over the members.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for a member whose form declares no mean (a
    /// draw set), and [`ResultLawError::Shape`] for a column outside the members.
    pub fn range_of_mean(&self, column: usize) -> Result<(f64, f64), ResultLawError> {
        let mut range: Option<(f64, f64)> = None;
        for (_, member) in &self.members {
            let mean = member.law().mean()?;
            let value = *mean.get(column).ok_or_else(|| shape("a column outside the members"))?;
            range =
                Some(range.map_or((value, value), |(low, high)| (low.min(value), high.max(value))));
        }
        range.ok_or_else(|| shape("a set has members"))
    }

    /// The least and greatest probability over the members that `functional` is at most `t`.
    ///
    /// # Errors
    /// The member's refusal when its form declares no CDF.
    pub fn probability_bound(
        &self,
        functional: &LinearFunctional,
        t: f64,
    ) -> Result<(f64, f64), ResultLawError> {
        let mut range: Option<(f64, f64)> = None;
        for (_, member) in &self.members {
            let p = member.law().cdf(functional, t)?;
            range = Some(range.map_or((p, p), |(low, high)| (low.min(p), high.max(p))));
        }
        range.ok_or_else(|| shape("a set has members"))
    }

    /// Whether every member has the content, coordinates, reading, subject and basis of the
    /// first.
    #[must_use]
    pub fn members_agree(&self) -> bool {
        let first = &self.members[0].1;
        self.members.iter().skip(1).all(|(_, member)| agree(first, member))
    }

    fn class_obligation(set: &SemanticDigest) -> ObligationRef {
        let mut writer = CanonicalWriter::new(CLASS_AGREEMENT_TAG);
        writer.bytes(set.as_bytes());
        ObligationRef::new(SemanticDigest::from_bytes(writer.finish()), CLASS_AGREEMENT_KIND)
    }

    fn parents(&self) -> Vec<&DeclaredLaw> {
        self.members.iter().map(|(_, member)| member).collect()
    }

    /// The single law when every member agrees, carrying the obligation that the class contains
    /// the true member; `None` when the members disagree.
    ///
    /// # Errors
    /// As [`DeclaredLaw::derived`].
    pub fn collapse(&self) -> Result<Option<DeclaredLaw>, DeclarationError> {
        if !self.members_agree() {
            return Ok(None);
        }
        let set = self.identity();
        let mut lineage = CanonicalWriter::new(COLLAPSE_TAG);
        lineage.bytes(set.as_bytes());
        let first = &self.members[0].1;
        DeclaredLaw::derived(
            first.law().clone(),
            &self.parents(),
            &SemanticDigest::from_bytes(lineage.finish()),
            &[Self::class_obligation(&set)],
            first.origin().clone(),
        )
        .map(Some)
    }

    /// The mixture of the members under `prior` (one weight per member in key order), labelled
    /// as holding under that prior: the declaration carries the prior as an obligation and the
    /// basis is a weighted belief. Gaussian members give a mixture form; draw sets give one
    /// weighted draw set of unaligned rows.
    ///
    /// # Errors
    /// [`DeclarationError::Prior`] unless the prior is one finite non-negative weight per member
    /// summing to one, [`DeclarationError::MemberCoordinates`] when a member's coordinates
    /// differ from the first's, and [`DeclarationError::MixtureForm`] for members that are not
    /// all Gaussian or all draw sets.
    pub fn mixture(&self, prior: &[f64]) -> Result<DeclaredLaw, DeclarationError> {
        let total: f64 = prior.iter().sum();
        if prior.len() != self.members.len()
            || prior.iter().any(|weight| !weight.is_finite() || *weight < 0.0)
            || (total - 1.0).abs() > PROBABILITY_SUM_TOLERANCE
        {
            return Err(DeclarationError::Prior);
        }
        let first = &self.members[0].1;
        for (member, (_, law)) in self.members.iter().enumerate().skip(1) {
            if law.declaration().coordinates() != first.declaration().coordinates() {
                return Err(DeclarationError::MemberCoordinates { member });
            }
        }
        let law = match first.law() {
            ResultLaw::Gaussian(_) => self.mix_gaussians(prior)?,
            ResultLaw::Draws(_) => self.mix_draws(prior)?,
            other => return Err(DeclarationError::MixtureForm { form: other.form() }),
        };
        // A caller can use one class label for distinct indexed families. Bind the
        // sorted member keys and declarations that give the prior its coordinates.
        let set = self.identity();
        let mut obligation = CanonicalWriter::new(PRIOR_TAG);
        obligation.bytes(set.as_bytes()).reals(prior);
        let prior_obligation = ObligationRef::new(
            SemanticDigest::from_bytes(obligation.finish()),
            DECLARED_PRIOR_KIND,
        );
        let mut lineage = CanonicalWriter::new(MIXTURE_TAG);
        lineage.bytes(set.as_bytes()).reals(prior);
        let parents = self.parents();
        let derived = DeclaredLaw::derived(
            law,
            &parents,
            &SemanticDigest::from_bytes(lineage.finish()),
            &[prior_obligation],
            OperationOrigin::Form,
        )?;
        let (law, declaration) = derived.into_parts();
        DeclaredLaw::new(law, declaration.with_basis(Basis::WeightedBelief), OperationOrigin::Form)
    }

    fn mix_gaussians(&self, prior: &[f64]) -> Result<ResultLaw, DeclarationError> {
        let mut components = Vec::with_capacity(self.members.len());
        for (_, member) in &self.members {
            match member.law() {
                ResultLaw::Gaussian(gaussian) => components.push(gaussian.clone()),
                other => return Err(DeclarationError::MixtureForm { form: other.form() }),
            }
        }
        Ok(ResultLaw::Mixture(MixtureLaw::new(
            prior.to_vec(),
            components,
            MixtureBasis::DeclaredPrior,
        )?))
    }

    fn mix_draws(&self, prior: &[f64]) -> Result<ResultLaw, DeclarationError> {
        let mut values = Vec::new();
        let mut weights = Vec::new();
        let mut dimension = 1;
        for ((_, member), &share) in self.members.iter().zip(prior) {
            let ResultLaw::Draws(draws) = member.law() else {
                return Err(DeclarationError::MixtureForm { form: member.law().form() });
            };
            dimension = draws.dimension();
            values.extend_from_slice(draws.values());
            if let Some(own) = draws.weights() {
                let sum: f64 = own.iter().sum();
                weights.extend(own.iter().map(|weight| share * weight / sum));
            } else {
                let each = share / draws.len() as f64;
                weights.extend(std::iter::repeat_n(each, draws.len()));
            }
        }
        Ok(ResultLaw::Draws(DrawsLaw::new(
            values,
            dimension,
            Some(weights),
            AlignmentKey::Unaligned,
        )?))
    }
}
