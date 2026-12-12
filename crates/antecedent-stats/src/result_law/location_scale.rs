//! The scalar Student-t form.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext};

use super::draws::DrawsLaw;
use super::error::{
    CANCEL_STRIDE, LawForm, Operation, ResultLawError, admit_cells, check_cancel, invalid, shape,
};
use super::support::{check_map, check_open_probability, check_point};
use crate::special::{ln_beta, student_t_ppf, student_t_sf};

/// A scalar Student-t law `location + scale * T(df)`.
///
/// The CDF, quantile and density are exact functions of the standardised value; the mean exists
/// for `df > 1` and the variance for `df > 2`, and each is refused as undefined otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocationScaleLaw {
    location: f64,
    scale: f64,
    degrees_of_freedom: f64,
}

impl LocationScaleLaw {
    /// A Student-t law with finite `location`, positive finite `scale` and positive finite
    /// degrees of freedom.
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] outside those domains.
    pub fn new(location: f64, scale: f64, degrees_of_freedom: f64) -> Result<Self, ResultLawError> {
        if !location.is_finite() {
            return Err(invalid(LawForm::LocationScale, "the location must be finite"));
        }
        if !(scale.is_finite() && scale > 0.0) {
            return Err(invalid(LawForm::LocationScale, "the scale must be positive and finite"));
        }
        if !(degrees_of_freedom.is_finite() && degrees_of_freedom > 0.0) {
            return Err(invalid(
                LawForm::LocationScale,
                "the degrees of freedom must be positive and finite",
            ));
        }
        Ok(Self { location, scale, degrees_of_freedom })
    }

    /// The location.
    #[must_use]
    pub const fn location(&self) -> f64 {
        self.location
    }

    /// The scale.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// The degrees of freedom.
    #[must_use]
    pub const fn degrees_of_freedom(&self) -> f64 {
        self.degrees_of_freedom
    }

    /// The exact CDF `P(X <= t)`. By symmetry `P(T <= z) = P(T > -z)`, so the left tail is the
    /// survival function and keeps its relative accuracy.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for a `NaN` point.
    pub fn cdf(&self, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Cdf, t)?;
        Ok(student_t_sf(-(t - self.location) / self.scale, self.degrees_of_freedom))
    }

    /// The exact quantile `location + scale * t_p(df)`.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for `p` outside `(0, 1)`.
    pub fn quantile(&self, p: f64) -> Result<f64, ResultLawError> {
        check_open_probability(Operation::Quantile, p)?;
        Ok(self.location + self.scale * student_t_ppf(p, self.degrees_of_freedom))
    }

    /// `n` exact draws by the quantile transform of one uniform stream.
    ///
    /// If `U` is uniform on `(0, 1)` then `Q(U)` has the law, where `Q` is the quantile function
    /// ([`Self::quantile`]): `P(Q(U) <= x) = P(U <= F(x)) = F(x)` because `Q` is the inverse of
    /// the continuous, strictly increasing CDF `F`. The stream is the generator's own: row `i`
    /// uses the `i`-th uniform, and a uniform of exactly zero (which has no quantile) is
    /// skipped, so the draws are a deterministic function of the stream. The draws carry no
    /// alignment to any other draw set.
    ///
    /// # Errors
    /// Admission or cancellation from the context.
    pub fn sample(
        &self,
        n: usize,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, ResultLawError> {
        let _lease = admit_cells(ctx, n, 8, "student draw column")?;
        let mut values = Vec::with_capacity(n);
        for row in 0..n {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let mut u = rng.next_f64();
            while u <= 0.0 {
                u = rng.next_f64();
            }
            values.push(self.quantile(u)?);
        }
        DrawsLaw::from_sample(values, 1)
    }

    /// The exact density.
    ///
    /// With `z = (t - location) / scale` and `nu = df` the density is
    /// `(1 + z^2/nu)^{-(nu+1)/2} / (sqrt(nu) B(1/2, nu/2) scale)`, since
    /// `Gamma((nu+1)/2) / (sqrt(nu pi) Gamma(nu/2)) = 1 / (sqrt(nu) B(1/2, nu/2))`.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for a `NaN` point.
    pub fn density(&self, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Density, t)?;
        let nu = self.degrees_of_freedom;
        let z = (t - self.location) / self.scale;
        let log_density = -ln_beta(0.5, 0.5 * nu)
            - 0.5 * nu.ln()
            - 0.5 * (nu + 1.0) * (z * z / nu).ln_1p()
            - self.scale.ln();
        Ok(log_density.exp())
    }

    /// The mean, defined for `df > 1`.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] for `df <= 1`.
    pub fn mean(&self) -> Result<f64, ResultLawError> {
        if self.degrees_of_freedom > 1.0 {
            Ok(self.location)
        } else {
            Err(ResultLawError::Undefined {
                form: LawForm::LocationScale,
                operation: Operation::Mean,
                reason: "the mean of a Student-t law needs more than one degree of freedom",
            })
        }
    }

    /// The variance `scale^2 df / (df - 2)`, defined for `df > 2`.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] for `df <= 2`.
    pub fn variance(&self) -> Result<f64, ResultLawError> {
        if self.degrees_of_freedom > 2.0 {
            let nu = self.degrees_of_freedom;
            Ok(self.scale * self.scale * nu / (nu - 2.0))
        } else {
            Err(ResultLawError::Undefined {
                form: LawForm::LocationScale,
                operation: Operation::Variance,
                reason: "the variance of a Student-t law needs more than two degrees of freedom",
            })
        }
    }

    /// The exact image under `x -> a x + shift`: location `a location + shift`, scale
    /// `|a| scale`, the same degrees of freedom.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] unless the map is `1 x 1`; [`ResultLawError::Undefined`] for a
    /// zero slope, whose image is a point mass.
    pub fn linear_map(
        &self,
        a: &[f64],
        m: usize,
        shift: Option<&[f64]>,
    ) -> Result<Self, ResultLawError> {
        check_map(1, a, m, shift)?;
        if m != 1 {
            return Err(shape(
                "the image of a Student-t law is one only for a map to one coordinate",
            ));
        }
        let slope = a[0];
        if slope.abs() < f64::MIN_POSITIVE {
            return Err(ResultLawError::Undefined {
                form: LawForm::LocationScale,
                operation: Operation::LinearMap,
                reason: "a zero slope maps the law to a point mass",
            });
        }
        let offset = shift.map_or(0.0, |s| s[0]);
        Self::new(slope * self.location + offset, slope.abs() * self.scale, self.degrees_of_freedom)
    }
}
