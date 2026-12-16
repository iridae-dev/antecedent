//! A family of laws indexed by an initial-state value.
//!
//! A forecast made without an initial state is not a law: it is a family `s -> N(c + A s, V)` of
//! laws, one per value `s` of the state. It becomes one law, the marginal, only when a law of
//! the state is supplied. The family has no sample, CDF or quantile of its own.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

use super::declaration::LawDeclaration;
use super::declared::{DeclaredLaw, OperationOrigin};
use super::error::DeclarationError;
use super::gaussian::GaussianLaw;
use super::obligation::ObligationRef;
use super::{Basis, Coordinates, Reading, ResultLaw, Subject};

const FAMILY_TAG: &str = "antecedent.result_law.state_family.identity.v1";
const MARGINAL_TAG: &str = "antecedent.result_law.state_family.marginal.v1";

/// The kind tag of the obligation that the initial-state law holds.
pub const INITIAL_STATE_KIND: &str = "initial_state_law";

/// The family of Gaussian laws `N(c + A s, V)` indexed by a state `s` of `state_dimension`
/// coordinates. `c` and `V` are the mean and covariance of the residual law, `A` the loading.
#[derive(Clone, Debug, PartialEq)]
pub struct StateIndexedLaw {
    declaration: LawDeclaration,
    residual: GaussianLaw,
    loading: Vec<f64>,
    state_dimension: usize,
    initial: Option<Box<InitialState>>,
}

#[derive(Clone, Debug, PartialEq)]
struct InitialState {
    coordinates: Coordinates,
    reading: Reading,
    subject: Subject,
    basis: Basis,
}

impl StateIndexedLaw {
    /// The family with `declaration`, the `residual` law (the law at state zero), the `loading`
    /// (`m x d` row-major, `m` the residual's dimension and `d` the state's).
    ///
    /// # Errors
    /// [`DeclarationError::StateLaw`] for a loading of the wrong length, a state dimension of
    /// zero or a non-finite loading; [`DeclarationError::ColumnCount`] when distinct
    /// coordinates do not match the residual's dimension.
    pub fn new(
        declaration: LawDeclaration,
        residual: GaussianLaw,
        loading: Vec<f64>,
        state_dimension: usize,
    ) -> Result<Self, DeclarationError> {
        declaration.coordinates().check_dimension(residual.dimension())?;
        if state_dimension == 0
            || residual.dimension().checked_mul(state_dimension) != Some(loading.len())
        {
            return Err(DeclarationError::StateLaw {
                reason: "the loading must be one row per column and one entry per state coordinate",
            });
        }
        if loading.iter().any(|value| !value.is_finite()) {
            return Err(DeclarationError::StateLaw { reason: "the loading must be finite" });
        }
        Ok(Self { declaration, residual, loading, state_dimension, initial: None })
    }

    /// Require the origin clock, column order, units and semantics of this state.
    /// The caller can still supply different fitted moments and evidence.
    ///
    /// # Errors
    /// The coordinate count differs from the loading width.
    pub fn with_initial_template(
        mut self,
        template: &LawDeclaration,
    ) -> Result<Self, DeclarationError> {
        template.coordinates().check_dimension(self.state_dimension)?;
        self.initial = Some(Box::new(InitialState {
            coordinates: template.coordinates().clone(),
            reading: *template.reading(),
            basis: template.basis(),
            subject: template.subject(),
        }));
        Ok(self)
    }

    /// The declaration of the family.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        &self.declaration
    }

    /// The number of coordinates of the state.
    #[must_use]
    pub const fn state_dimension(&self) -> usize {
        self.state_dimension
    }

    /// The identity of the family: its declaration, loading and residual law.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(FAMILY_TAG);
        self.declaration.encode(&mut writer);
        writer
            .word(u64::try_from(self.state_dimension).unwrap_or(u64::MAX))
            .reals(&self.loading)
            .bytes(ResultLaw::Gaussian(self.residual.clone()).content_digest().as_bytes());
        if let Some(initial) = &self.initial {
            initial.coordinates.encode(&mut writer);
            initial.reading.encode(&mut writer);
            initial.subject.encode(&mut writer);
            initial.basis.encode(&mut writer);
        }
        SemanticDigest::from_bytes(writer.finish())
    }

    /// The marginal law of the family under `state_law`: with state `S ~ N(m, P)` the law of
    /// `c + A S + e`, `e ~ N(0, V)`, is `N(c + A m, V + A P A')`, exactly.
    ///
    /// The declaration is derived from the family's and the state law's, and carries the
    /// obligation that the state law holds.
    ///
    /// # Errors
    /// [`DeclarationError::StateLaw`] unless the state law is Gaussian with the family's state
    /// dimension, population and any declared initial template.
    pub fn at(&self, state_law: &DeclaredLaw) -> Result<DeclaredLaw, DeclarationError> {
        let ResultLaw::Gaussian(state) = state_law.law() else {
            return Err(DeclarationError::StateLaw { reason: "the state law must be Gaussian" });
        };
        let d = self.state_dimension;
        if state.dimension() != d {
            return Err(DeclarationError::StateLaw {
                reason: "the state law has another dimension than the family's state",
            });
        }
        if let Some(initial) = &self.initial {
            let state = state_law.declaration();
            if state.reading() != &initial.reading
                || state.subject() != initial.subject
                || state.basis() != initial.basis
                || (0..d).any(|i| state.coordinates().column(i) != initial.coordinates.column(i))
            {
                return Err(DeclarationError::StateLaw {
                    reason: "the state law differs from the forecast origin or ordered state coordinates",
                });
            }
        }
        let output = self.declaration.coordinates();
        let population = output.first().quantity().population;
        if output
            .columns()
            .iter()
            .chain(state_law.declaration().coordinates().columns())
            .any(|column| column.quantity().population != population)
        {
            return Err(DeclarationError::StateLaw {
                reason: "the initial state and forecast must share a population",
            });
        }
        let m = self.residual.dimension();
        // Form A P once, then multiply by A' for all output pairs.
        let (mean, mut covariance) = super::support::affine_moments(
            state.mean(),
            state.covariance(),
            d,
            &self.loading,
            m,
            Some(self.residual.mean()),
        );
        for (entry, residual) in covariance.iter_mut().zip(self.residual.covariance()) {
            *entry += residual;
        }
        let marginal = GaussianLaw::new(mean, &covariance, self.residual.basis())?;
        let state_identity = state_law.identity();
        let mut lineage = CanonicalWriter::new(MARGINAL_TAG);
        lineage.bytes(state_identity.as_bytes());
        let obligation = ObligationRef::new(state_identity, INITIAL_STATE_KIND);
        let family_identity = self.identity();
        let declaration = LawDeclaration::derived(
            (&self.declaration, &family_identity),
            &[(state_law.declaration(), &state_identity)],
            &SemanticDigest::from_bytes(lineage.finish()),
            &[obligation],
        );
        DeclaredLaw::new(ResultLaw::Gaussian(marginal), declaration, OperationOrigin::Form)
    }
}
