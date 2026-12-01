//! Polynomial forms of the value in the parameters, for margins whose shared terms cancel.
//!
//! With the attributes of one draw fixed, a value built from constants, attributes, parameters,
//! negation, sums, differences and products is a polynomial in the parameters. Subtracting two
//! actions' polynomials monomial by monomial cancels every term they share before any interval
//! is formed, so `(x0 - w^2 x1) - (y0 - w^2 y1)` is enclosed as `(x0 - y0) - w^2 (x1 - y1)`
//! rather than as the difference of two separate enclosures. Coefficients are outward-rounded
//! intervals built from the drawn attributes, and a polynomial is evaluated on a box with every
//! power enclosed over its parameter's interval, so the result always contains the exact real
//! range. A value with a parameter inside `Min`, `Max`, `Exp` or `Ln`, or whose expansion
//! exceeds [`MAX_MONOMIALS`], has no polynomial form.

// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use crate::preference_enclosure::{EncloseFailure, Interval, enclose, weighted_sum};
use crate::preference_model::PreferenceExpr;

/// The largest number of monomials a polynomial form may hold.
pub(super) const MAX_MONOMIALS: usize = 64;

/// `sum_m c_m prod_j theta_j^(e_mj)`: exponents per parameter, coefficients enclosed.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Polynomial {
    terms: BTreeMap<Vec<u32>, Interval>,
}

impl Polynomial {
    fn constant(value: Interval, dimension: usize) -> Self {
        Self { terms: BTreeMap::from([(vec![0; dimension], value)]) }
    }

    /// The polynomial form of `expr` with the attributes at `row`, or `None` when the value has
    /// none (or a coefficient cannot be enclosed).
    pub(super) fn of(expr: &PreferenceExpr, row: &[f64], dimension: usize) -> Option<Self> {
        use PreferenceExpr as P;
        if expr.parameters_used().is_empty() {
            return enclose(expr, row, &[]).ok().map(|value| Self::constant(value, dimension));
        }
        let go = |inner: &PreferenceExpr| Self::of(inner, row, dimension);
        match expr {
            P::Parameter(j) if *j < dimension => {
                let mut exponents = vec![0; dimension];
                exponents[*j] = 1;
                Some(Self { terms: BTreeMap::from([(exponents, Interval::point(1.0))]) })
            }
            P::Neg(a) => Some(go(a)?.negated()),
            P::Add(a, b) => go(a)?.plus(&go(b)?),
            P::Sub(a, b) => go(a)?.minus(&go(b)?),
            P::Mul(a, b) => go(a)?.times(&go(b)?),
            _ => None,
        }
    }

    fn negated(self) -> Self {
        Self { terms: self.terms.into_iter().map(|(key, c)| (key, c.negated())).collect() }
    }

    /// Add `coefficient` to the monomial `key`.
    fn accumulate(&mut self, key: Vec<u32>, coefficient: Interval) -> Option<()> {
        if let Some(existing) = self.terms.get_mut(&key) {
            *existing = existing.plus(coefficient).ok()?;
        } else {
            if self.terms.len() >= MAX_MONOMIALS {
                return None;
            }
            self.terms.insert(key, coefficient);
        }
        Some(())
    }

    pub(super) fn plus(&self, other: &Self) -> Option<Self> {
        let mut sum = self.clone();
        for (key, coefficient) in &other.terms {
            sum.accumulate(key.clone(), *coefficient)?;
        }
        Some(sum)
    }

    pub(super) fn minus(&self, other: &Self) -> Option<Self> {
        let mut difference = self.clone();
        for (key, coefficient) in &other.terms {
            difference.accumulate(key.clone(), coefficient.negated())?;
        }
        Some(difference)
    }

    fn times(&self, other: &Self) -> Option<Self> {
        let mut product = Self { terms: BTreeMap::new() };
        for (left_key, left) in &self.terms {
            for (right_key, right) in &other.terms {
                let key: Vec<u32> = left_key
                    .iter()
                    .zip(right_key)
                    .map(|(l, r)| l.checked_add(*r))
                    .collect::<Option<_>>()?;
                product.accumulate(key, left.times(*right).ok()?)?;
            }
        }
        Some(product)
    }

    /// `sum_i w_i p_i` over draws of positive weight, each coefficient enclosed by
    /// [`weighted_sum`].
    pub(super) fn weighted(weights: &[f64], parts: &[Self]) -> Option<Self> {
        let mut keys: Vec<&Vec<u32>> = parts.iter().flat_map(|p| p.terms.keys()).collect();
        keys.sort_unstable();
        keys.dedup();
        if keys.len() > MAX_MONOMIALS {
            return None;
        }
        let zero = Interval::point(0.0);
        let mut terms = BTreeMap::new();
        for key in keys {
            let coefficient = weighted_sum(
                weights
                    .iter()
                    .copied()
                    .zip(parts.iter().map(|p| p.terms.get(key).copied().unwrap_or(zero))),
            )
            .ok()?;
            terms.insert(key.clone(), coefficient);
        }
        Some(Self { terms })
    }

    /// Enclosure of the polynomial with every parameter ranging over its interval.
    pub(super) fn evaluate(&self, params: &[Interval]) -> Result<Interval, EncloseFailure> {
        let mut total = Interval::point(0.0);
        for (key, coefficient) in &self.terms {
            if coefficient.is_zero() {
                continue;
            }
            let mut monomial = *coefficient;
            for (j, exponent) in key.iter().enumerate() {
                if *exponent > 0 {
                    let parameter = params.get(j).copied().ok_or(EncloseFailure::NonFinite)?;
                    monomial = monomial.times(power(parameter, *exponent)?)?;
                }
            }
            total = total.plus(monomial)?;
        }
        Ok(total)
    }
}

/// Enclosure of `x^e` over the interval `x`: an odd power is increasing; an even power
/// decreases on the negative side, increases on the positive side and is least (zero) at zero.
fn power(x: Interval, exponent: u32) -> Result<Interval, EncloseFailure> {
    if exponent == 0 {
        return Ok(Interval::point(1.0));
    }
    if exponent == 1 {
        return Ok(x);
    }
    // Enclosure of `v^e` by repeated outward-rounded multiplication.
    let end =
        |v: f64| (1..exponent).try_fold(Interval::point(v), |acc, _| acc.times(Interval::point(v)));
    let low = end(x.lo)?;
    let high = end(x.hi)?;
    if exponent % 2 == 1 {
        Interval::checked(low.lo, high.hi)
    } else if x.lo >= 0.0 {
        Interval::checked(low.lo.max(0.0), high.hi)
    } else if x.hi <= 0.0 {
        Interval::checked(high.lo.max(0.0), low.hi)
    } else {
        Interval::checked(0.0, low.hi.max(high.hi))
    }
}

/// The narrower of two enclosures of the same real range: their intersection, which contains
/// that range because both do. Should rounding ever leave them disjoint, the first is kept.
pub(super) fn intersect(first: Interval, second: Interval) -> Interval {
    Interval::checked(first.lo.max(second.lo), first.hi.min(second.hi)).unwrap_or(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preference_model::PreferenceExpr as P;

    fn squared() -> P {
        P::difference(
            P::Attribute(0),
            P::product(P::product(P::Parameter(0), P::Parameter(0)), P::Attribute(1)),
        )
    }

    #[test]
    fn shared_terms_cancel_in_a_difference() {
        // (11 - 5 w^2) - (6 - 2 w^2) = 5 - 3 w^2 in [4.25, 5] on w in [0, 1/2].
        let a = Polynomial::of(&squared(), &[11.0, 5.0], 1).unwrap();
        let b = Polynomial::of(&squared(), &[6.0, 2.0], 1).unwrap();
        let margin = a.minus(&b).unwrap().evaluate(&[Interval { lo: 0.0, hi: 0.5 }]).unwrap();
        assert!(margin.lo <= 4.25 && margin.lo > 4.25 - 1e-12, "{margin:?}");
        assert!(margin.hi >= 5.0 && margin.hi < 5.0 + 1e-12, "{margin:?}");
    }

    #[test]
    fn an_even_power_straddling_zero_is_least_at_zero() {
        let square = power(Interval { lo: -2.0, hi: 1.0 }, 2).unwrap();
        assert!((0.0..=0.0).contains(&square.lo) && square.hi >= 4.0 && square.hi < 4.0 + 1e-12);
        let cube = power(Interval { lo: -2.0, hi: 1.0 }, 3).unwrap();
        assert!(cube.lo <= -8.0 && cube.lo > -8.0 - 1e-12 && cube.hi >= 1.0);
    }

    #[test]
    fn a_parameter_inside_a_kink_has_no_polynomial_form() {
        let kink = P::maximum(P::difference(P::Attribute(0), P::Parameter(0)), P::Const(0.0));
        assert!(Polynomial::of(&kink, &[1.0], 1).is_none());
        let fixed_kink = P::sum(
            P::maximum(P::Attribute(0), P::Const(0.0)),
            P::product(P::Parameter(0), P::Attribute(0)),
        );
        assert!(Polynomial::of(&fixed_kink, &[1.0], 1).is_some());
    }
}
