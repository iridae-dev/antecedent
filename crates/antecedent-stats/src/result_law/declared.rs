//! The declared law: a result law paired with its declaration and the operations it declares.
//!
//! This is the one object a producer returns and a consumer takes. Admission reads only what
//! it declares, and every check here is a pure function that returns a typed outcome.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, SemanticDigest};

use super::ResultLaw;
use super::coordinates::ColumnCoordinate;
use super::declaration::LawDeclaration;
use super::error::{DeclarationError, Operation};
use super::obligation::ObligationRef;
use super::premise::{Component, Premise, ReadingRequirement, Supply, Unmet};
use super::reading::ReadingKind;

/// The domain tag of the identity of a law whose operation set is not the form's own.
const DECLARED_IDENTITY_TAG: &str = "antecedent.result_law.declared.identity.v1";

/// The operations a declared law declares, as data.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct OperationSet {
    bits: u64,
}

impl OperationSet {
    const fn bit(operation: Operation) -> u64 {
        1_u64 << (operation.tag() - 1)
    }

    /// No operation.
    #[must_use]
    pub const fn empty() -> Self {
        Self { bits: 0 }
    }

    /// The operations the form of `law` declares.
    #[must_use]
    pub fn of_form(law: &ResultLaw) -> Self {
        let mut set = Self::empty();
        for operation in Operation::ALL {
            if law.declares(operation) {
                set = set.with(operation);
            }
        }
        set
    }

    /// Whether the set contains `operation`.
    #[must_use]
    pub const fn contains(self, operation: Operation) -> bool {
        self.bits & Self::bit(operation) != 0
    }

    /// The set with `operation` added.
    #[must_use]
    pub const fn with(self, operation: Operation) -> Self {
        Self { bits: self.bits | Self::bit(operation) }
    }

    /// The operations in the set, in a fixed order.
    pub fn iter(self) -> impl Iterator<Item = Operation> {
        Operation::ALL.into_iter().filter(move |operation| self.contains(*operation))
    }

    pub(super) const fn bits(self) -> u64 {
        self.bits
    }
}

/// Where the operation set of a declared law comes from.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum OperationOrigin {
    /// The operations the form declares and nothing else.
    Form,
    /// A law backed by a model: the form's operations and, because the model declares them,
    /// the conditional law and the intervention law.
    ModelBacked,
    /// A provider's law: exactly the capabilities the provider declared. A capability the form
    /// cannot compute is refused at construction.
    Provider {
        /// The declared capabilities.
        capabilities: Vec<Operation>,
    },
}

/// A result law with its declaration and the operations it declares.
#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredLaw {
    law: ResultLaw,
    declaration: LawDeclaration,
    origin: OperationOrigin,
    operations: OperationSet,
}

impl DeclaredLaw {
    /// Pair `law` with its `declaration`; the operation set follows from `origin`.
    ///
    /// # Errors
    /// [`DeclarationError::ColumnCount`] when distinct per-column coordinates do not match the
    /// number of columns of the law, and [`DeclarationError::CapabilityNotComputable`] when a
    /// provider declares a capability the form cannot compute.
    pub fn new(
        law: ResultLaw,
        declaration: LawDeclaration,
        origin: OperationOrigin,
    ) -> Result<Self, DeclarationError> {
        declaration.coordinates().check_dimension(law.dimension())?;
        let form = OperationSet::of_form(&law);
        let operations = match &origin {
            OperationOrigin::Form => form,
            OperationOrigin::ModelBacked => {
                form.with(Operation::ConditionalLaw).with(Operation::InterventionLaw)
            }
            OperationOrigin::Provider { capabilities } => {
                let mut set = OperationSet::empty();
                for &operation in capabilities {
                    let model_operation =
                        matches!(operation, Operation::ConditionalLaw | Operation::InterventionLaw);
                    if !(form.contains(operation) || model_operation) {
                        return Err(DeclarationError::CapabilityNotComputable {
                            operation,
                            form: law.form(),
                        });
                    }
                    set = set.with(operation);
                }
                set
            }
        };
        Ok(Self { law, declaration, origin, operations })
    }

    /// The declared law of an operation applied to `parents`: `law` with the declaration derived
    /// from the parents' declarations (see [`LawDeclaration::derived`]), carrying the union of
    /// their obligations and `added`.
    ///
    /// # Errors
    /// [`DeclarationError::NoParents`] for no parents; otherwise as [`Self::new`].
    pub fn derived(
        law: ResultLaw,
        parents: &[&Self],
        lineage: &SemanticDigest,
        added: &[ObligationRef],
        origin: OperationOrigin,
    ) -> Result<Self, DeclarationError> {
        let Some((first, rest)) = parents.split_first() else {
            return Err(DeclarationError::NoParents);
        };
        let first_identity = first.identity();
        let rest_identities: Vec<SemanticDigest> =
            rest.iter().map(|parent| parent.identity()).collect();
        let others: Vec<(&LawDeclaration, &SemanticDigest)> = rest
            .iter()
            .zip(&rest_identities)
            .map(|(parent, identity)| (&parent.declaration, identity))
            .collect();
        let declaration =
            LawDeclaration::derived((&first.declaration, &first_identity), &others, lineage, added);
        Self::new(law, declaration, origin)
    }

    /// The law.
    #[must_use]
    pub const fn law(&self) -> &ResultLaw {
        &self.law
    }

    /// The declaration.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        &self.declaration
    }

    /// Where the operation set comes from.
    #[must_use]
    pub const fn origin(&self) -> &OperationOrigin {
        &self.origin
    }

    /// The operations the law declares.
    #[must_use]
    pub const fn operations(&self) -> OperationSet {
        self.operations
    }

    /// Whether the law declares `operation`. This is the question a consumer asks.
    #[must_use]
    pub const fn declares(&self, operation: Operation) -> bool {
        self.operations.contains(operation)
    }

    /// The law and its declaration.
    #[must_use]
    pub fn into_parts(self) -> (ResultLaw, LawDeclaration) {
        (self.law, self.declaration)
    }

    /// The identity of the law: the law identity under its declaration, and, when the operation
    /// set is not the form's own, the operation set. No parameter and no draw enters it.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let base = self.law.law_identity(&self.declaration);
        if self.operations == OperationSet::of_form(&self.law) {
            return base;
        }
        let mut writer = CanonicalWriter::new(DECLARED_IDENTITY_TAG);
        writer.bytes(base.as_bytes()).word(self.operations.bits());
        SemanticDigest::from_bytes(writer.finish())
    }

    /// The content digest of the law: its parameters or draws.
    #[must_use]
    pub fn content_digest(&self) -> SemanticDigest {
        self.law.content_digest()
    }

    /// Check that the law declares `operation`.
    ///
    /// # Errors
    /// The unmet premise and its supply: an exact rule when the operation follows from declared
    /// ones (a quantile from a CDF by certified bracketing, a sample from a quantile of a
    /// scalar law by the quantile transform, a variance from a covariance, a marginal from a
    /// linear map), an assumption for the conditional law and the intervention law (a model
    /// must be declared) and for a distribution a form with no declared distribution lacks (a
    /// distributional basis), and none otherwise.
    pub fn requires(&self, operation: Operation) -> Result<(), Unmet> {
        if self.declares(operation) {
            return Ok(());
        }
        Err(Unmet {
            premise: Premise::OperationDeclared(operation),
            supply: self.supply_of_missing(operation),
        })
    }

    fn supply_of_missing(&self, operation: Operation) -> Supply {
        let has = |other: Operation| self.declares(other);
        match operation {
            Operation::Quantile if has(Operation::Cdf) => Supply::Derive,
            Operation::Sample if has(Operation::Quantile) && self.law.dimension() == 1 => {
                Supply::Derive
            }
            Operation::Variance if has(Operation::Covariance) => Supply::Derive,
            Operation::Marginalise if has(Operation::LinearMap) => Supply::Derive,
            Operation::ConditionalLaw | Operation::InterventionLaw => Supply::Assume,
            Operation::Sample
            | Operation::Cdf
            | Operation::Quantile
            | Operation::Density
            | Operation::Pmf => Supply::Assume,
            _ => Supply::None,
        }
    }

    /// Check that `other` has the same coordinates as this law, column by column.
    ///
    /// # Errors
    /// Every disagreement, each naming the column and the component (variable, role,
    /// population, regime, horizon, functional, units, conditioning, transform) with the supply
    /// that could bridge it; or one disagreement in the number of columns.
    pub fn same_coordinates(&self, other: &Self) -> Result<(), Vec<Unmet>> {
        let (columns, found) = (self.law.dimension(), other.law.dimension());
        if columns != found {
            return Err(vec![Unmet {
                premise: Premise::Columns { required: columns, found },
                supply: Supply::None,
            }]);
        }
        let mut unmet = Vec::new();
        for column in 0..columns {
            let (Some(a), Some(b)) = (
                self.declaration.coordinates().column(column),
                other.declaration.coordinates().column(column),
            ) else {
                continue;
            };
            for component in disagreements(a, b) {
                unmet.push(Unmet {
                    premise: Premise::Coordinate { column, component },
                    supply: component.supply(),
                });
            }
        }
        if unmet.is_empty() { Ok(()) } else { Err(unmet) }
    }

    /// Check the reading, subject and basis of the law against what a consumer requires.
    ///
    /// # Errors
    /// The first unmet premise with its supply: a reading that a declared model could supply is
    /// an assumption, a subject never substitutes, a parameter law offered where a predictive
    /// law is required is an assumption (an observation model), and a law carried to another
    /// population where the requirement does not admit one needs evidence from the target.
    pub fn reading_admits(&self, requirement: &ReadingRequirement) -> Result<(), Unmet> {
        let declaration = &self.declaration;
        let found = declaration.reading().kind();
        let required = requirement.kind();
        if found != required {
            let supply = match (found, required) {
                (
                    ReadingKind::Observational,
                    ReadingKind::Interventional | ReadingKind::Counterfactual,
                )
                | (ReadingKind::Interventional, ReadingKind::Counterfactual) => Supply::Assume,
                _ => Supply::None,
            };
            return Err(Unmet { premise: Premise::Reading { required, found }, supply });
        }
        if let Some(regime) = requirement.regime() {
            let columns = declaration.coordinates().columns();
            let matches = if found == ReadingKind::Counterfactual {
                columns.iter().any(|column| column.regime() == regime)
            } else {
                columns.iter().all(|column| column.regime() == regime)
            };
            if !matches {
                return Err(Unmet { premise: Premise::Regime, supply: Supply::Assume });
            }
        }
        if let (Some(coupling), Some(declared)) =
            (requirement.coupling(), declaration.reading().coupling())
            && coupling != declared
        {
            return Err(Unmet { premise: Premise::Coupling, supply: Supply::Assume });
        }
        if let Some(subject) = requirement.subject()
            && subject != declaration.subject()
        {
            return Err(Unmet {
                premise: Premise::Subject { required: subject, found: declaration.subject() },
                supply: Supply::None,
            });
        }
        let basis = declaration.basis();
        if !requirement.bases().is_empty() && !requirement.bases().contains(&basis) {
            let supply = if basis.is_parameter_law() { Supply::Assume } else { Supply::None };
            return Err(Unmet { premise: Premise::Basis { found: basis }, supply });
        }
        if declaration.transport().is_some() && !requirement.allows_transport() {
            return Err(Unmet { premise: Premise::Transported, supply: Supply::Evidence });
        }
        Ok(())
    }
}

/// The components in which two columns disagree.
fn disagreements(a: &ColumnCoordinate, b: &ColumnCoordinate) -> Vec<Component> {
    let (qa, qb) = (a.quantity(), b.quantity());
    let checks = [
        (Component::Variable, a.variable() != b.variable()),
        (Component::Role, a.role() != b.role()),
        (Component::Population, qa.population != qb.population),
        (Component::Regime, qa.regime != qb.regime),
        (Component::Horizon, qa.horizon != qb.horizon),
        (Component::Functional, qa.functional != qb.functional),
        (Component::Units, qa.units != qb.units),
        (Component::Conditioning, a.conditioning() != b.conditioning()),
        (Component::Transform, a.transform() != b.transform()),
    ];
    checks.into_iter().filter(|(_, differs)| *differs).map(|(component, _)| component).collect()
}
