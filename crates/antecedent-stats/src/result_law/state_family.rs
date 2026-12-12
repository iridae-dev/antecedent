//! A family of laws indexed by an initial-state value.
//!
//! A forecast made without an initial state is not a law: it is a family `s -> N(c + A s, V)` of
//! laws, one per value `s` of the state. It becomes one law, the marginal, only when a law of
//! the state is supplied. The family has no sample, CDF or quantile of its own.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

use super::ResultLaw;
use super::declaration::LawDeclaration;
use super::declared::{DeclaredLaw, OperationOrigin};
use super::error::DeclarationError;
use super::gaussian::GaussianLaw;
use super::obligation::ObligationRef;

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
        if state_dimension == 0 || loading.len() != residual.dimension() * state_dimension {
            return Err(DeclarationError::StateLaw {
                reason: "the loading must be one row per column and one entry per state coordinate",
            });
        }
        if loading.iter().any(|value| !value.is_finite()) {
            return Err(DeclarationError::StateLaw { reason: "the loading must be finite" });
        }
        Ok(Self { declaration, residual, loading, state_dimension })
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
    /// dimension.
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
        let m = self.residual.dimension();
        let (mean_state, cov_state) = (state.mean(), state.covariance());
        let mut mean = self.residual.mean().to_vec();
        for row in 0..m {
            mean[row] += (0..d).map(|j| self.loading[row * d + j] * mean_state[j]).sum::<f64>();
        }
        // (A P A')[r][c] = sum_{i,j} A[r][i] P[i][j] A[c][j]; fill the upper triangle and mirror
        // it so the result is exactly symmetric.
        let mut covariance = self.residual.covariance().to_vec();
        for r in 0..m {
            for c in r..m {
                let mut sum = 0.0;
                for i in 0..d {
                    for j in 0..d {
                        sum += self.loading[r * d + i]
                            * cov_state[i * d + j]
                            * self.loading[c * d + j];
                    }
                }
                covariance[r * m + c] += sum;
                if c != r {
                    covariance[c * m + r] = covariance[r * m + c];
                }
            }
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
        DeclaredLaw::new(ResultLaw::Gaussian(marginal), declaration, OperationOrigin::ModelBacked)
    }
}
