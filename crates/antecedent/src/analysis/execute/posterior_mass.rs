//! Exact additive mass of a graph posterior.
//!
//! Every original atom has a weight and a disposition. Grouping samples that
//! share a structure key adds those weights. A point uses a denominator smaller
//! than the total only under [`Policy::ConditionalOnIdentified`], and the
//! denominator is the reported mass used. Deferred atoms and a bounded search
//! stay in the account and forbid that point.
//!
//! The equalities are on [`Rat`]. [`FLOAT_MASS_LIMIT`] is the separate limit of
//! the executors' `f64` sums. It is not a premise of [`account`].
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

/// `POSTERIOR_MASS_TOLERANCE`. Not consulted by [`account`] or [`replay`].
pub(crate) const FLOAT_MASS_LIMIT: f64 = antecedent_core::POSTERIOR_MASS_TOLERANCE;

/// Which executor replayed a case. The mass rule does not depend on it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Route {
    Tabular,
    Temporal,
    Dbn,
    Class,
    Response,
}

/// What an original atom contributes to the posterior.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Disposition {
    /// Finite identified contribution. A missing value withholds the point.
    Identified,
    /// Scientifically not identified. Its weight stays in the account.
    Unidentified,
    /// Identification or binding has not happened. Its weight stays in the account.
    Deferred,
    /// Identified in theory and not evaluated. Its weight stays in the account.
    Unevaluable,
    /// Search stopped before a determination. Its weight stays in the account.
    BoundedSearch,
}

/// Which denominator a point may use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Policy {
    /// The denominator is the total mass. Other dispositions forbid a point.
    Conserve,
    /// Declared conditional mean. The denominator is the identified mass, which
    /// is reported. Deferred and bounded-search mass still forbid the point.
    ConditionalOnIdentified,
}

/// Exact nonnegative weight or a scalar contribution. Overflow refuses; it does not wrap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Rat {
    num: i128,
    den: i128,
}

impl Rat {
    pub(crate) const ZERO: Self = Self { num: 0, den: 1 };

    pub(crate) fn from_i64(n: i64) -> Self {
        Self { num: i128::from(n), den: 1 }
    }

    /// `num/den` in lowest terms. `None` when the denominator is zero or the sign
    /// of a negative denominator does not fit.
    pub(crate) fn ratio(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) =
            if den < 0 { (num.checked_neg()?, den.checked_neg()?) } else { (num, den) };
        Some(Self::reduce(num, den))
    }

    /// The exact binary value of a finite nonnegative `f64`.
    ///
    /// `None` when `weight` is negative, non-finite, or its power-of-two
    /// denominator does not fit in `i128`. That refusal is the Rust carrier's
    /// limit, not a weakening of the rational equality.
    pub(crate) fn from_f64(weight: f64) -> Option<Self> {
        if !weight.is_finite() || weight < 0.0 {
            return None;
        }
        if weight == 0.0 {
            return Some(Self::ZERO);
        }
        let bits = weight.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as i32;
        let frac = (bits & 0x000f_ffff_ffff_ffff) as i128;
        let (mant, exp2) = if biased == 0 {
            (frac, -1074)
        } else if biased == 0x7ff {
            return None;
        } else {
            ((1_i128 << 52) + frac, biased - 1023 - 52)
        };
        if exp2 >= 0 {
            if exp2 >= 64 {
                return None;
            }
            return Some(Self::reduce(mant << exp2, 1));
        }
        let shift = -exp2;
        if !(1..=126).contains(&shift) {
            return None;
        }
        Some(Self::reduce(mant, 1_i128 << shift))
    }

    fn reduce(num: i128, den: i128) -> Self {
        if num == 0 {
            return Self::ZERO;
        }
        let Ok(divisor) = i128::try_from(gcd_u128(num.unsigned_abs(), den.unsigned_abs())) else {
            return Self { num, den };
        };
        Self { num: num / divisor, den: den / divisor }
    }

    pub(crate) fn is_zero(self) -> bool {
        self.num == 0
    }

    pub(crate) fn is_positive(self) -> bool {
        self.num > 0
    }

    pub(crate) fn add(self, other: Self) -> Option<Self> {
        let num = self.num.checked_mul(other.den)?.checked_add(other.num.checked_mul(self.den)?)?;
        let den = self.den.checked_mul(other.den)?;
        Self::ratio(num, den)
    }

    pub(crate) fn mul(self, other: Self) -> Option<Self> {
        Self::ratio(self.num.checked_mul(other.num)?, self.den.checked_mul(other.den)?)
    }

    pub(crate) fn div(self, other: Self) -> Option<Self> {
        if other.num == 0 {
            return None;
        }
        Self::ratio(self.num.checked_mul(other.den)?, self.den.checked_mul(other.num)?)
    }
}

impl fmt::Display for Rat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// One original posterior atom, before samples that share a key are grouped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Atom {
    pub key: u64,
    pub weight: Rat,
    pub disposition: Disposition,
    pub value: Option<Rat>,
}

/// One structure after duplicate samples have been added.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Group {
    pub key: u64,
    pub weight: Rat,
    pub identified: Rat,
    pub unidentified: Rat,
    pub deferred: Rat,
    pub unevaluable: Rat,
    pub bounded: Rat,
}

/// The point the account permits. `Absent` is not a point claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Point {
    Absent {
        mass_used: Rat,
    },
    /// Denominator is the total mass. Every other disposition is zero.
    Full {
        value: Rat,
        mass_used: Rat,
    },
    /// Denominator is the identified mass. The policy declared this renormalization.
    Conditional {
        value: Rat,
        mass_used: Rat,
    },
}

impl Point {
    pub(crate) fn publishes(&self) -> bool {
        !matches!(self, Self::Absent { .. })
    }

    pub(crate) fn mass_used(self) -> Rat {
        match self {
            Self::Absent { mass_used }
            | Self::Full { mass_used, .. }
            | Self::Conditional { mass_used, .. } => mass_used,
        }
    }
}

/// Every original atom, the grouped structures, and the point the policy permits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Account {
    pub route: Route,
    pub policy: Policy,
    pub grouped: Vec<Group>,
    pub total: Rat,
    pub identified: Rat,
    pub unidentified: Rat,
    pub deferred: Rat,
    pub unevaluable: Rat,
    pub bounded: Rat,
    pub point: Point,
    /// Original atoms included. A dropped atom makes this shorter than the source.
    pub covered: usize,
}

impl Account {
    pub(crate) fn mass_used(&self) -> Rat {
        self.point.mass_used()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MassError {
    NegativeWeight,
    Overflow,
    /// A value is attached to an atom that does not contribute one.
    ValueDisposition,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReplayFault {
    /// An original atom is missing from the published account.
    DroppedAtom,
    /// Grouped weight is not the sum of the original weights.
    MassNotPreserved,
    /// A point was published where the policy forbids one, or withheld where it requires one.
    ForbiddenPoint,
    /// The denominator is a proper subset and the policy is not the declared one.
    UndeclaredRenormalization,
    /// The reported mass used is not the denominator of the published point.
    MassUsedMismatch,
}

/// Deferred weight or a capped search forbids renormalizing the remaining atoms into a point.
#[must_use]
pub(super) fn blocks_renormalization(deferred_weight: f64, truncated_atoms: usize) -> bool {
    truncated_atoms > 0 || !deferred_weight.is_finite() || deferred_weight > 0.0
}

/// Mass the published quotient used, or the total when no quotient was published.
#[must_use]
pub(super) fn reported_mass_used(point_published: bool, denominator: f64, total: f64) -> f64 {
    if point_published { denominator } else { total }
}

/// Group duplicate keys by adding weights. The sum of group weights is the sum of atom weights.
pub(crate) fn group_atoms(atoms: &[Atom]) -> Result<Vec<Group>, MassError> {
    let mut grouped = Vec::new();
    for atom in atoms {
        if atom.weight.num < 0 {
            return Err(MassError::NegativeWeight);
        }
        if atom.value.is_some() && atom.disposition != Disposition::Identified {
            return Err(MassError::ValueDisposition);
        }
        if let Some(group) = grouped.iter_mut().find(|group: &&mut Group| group.key == atom.key) {
            absorb(group, atom)?;
        } else {
            grouped.push(singleton(atom)?);
        }
    }
    Ok(grouped)
}

fn singleton(atom: &Atom) -> Result<Group, MassError> {
    let mut group = Group {
        key: atom.key,
        weight: Rat::ZERO,
        identified: Rat::ZERO,
        unidentified: Rat::ZERO,
        deferred: Rat::ZERO,
        unevaluable: Rat::ZERO,
        bounded: Rat::ZERO,
    };
    absorb(&mut group, atom)?;
    Ok(group)
}

fn absorb(group: &mut Group, atom: &Atom) -> Result<(), MassError> {
    group.weight = group.weight.add(atom.weight).ok_or(MassError::Overflow)?;
    let slot = match atom.disposition {
        Disposition::Identified => &mut group.identified,
        Disposition::Unidentified => &mut group.unidentified,
        Disposition::Deferred => &mut group.deferred,
        Disposition::Unevaluable => &mut group.unevaluable,
        Disposition::BoundedSearch => &mut group.bounded,
    };
    *slot = slot.add(atom.weight).ok_or(MassError::Overflow)?;
    Ok(())
}

fn sum_weight(atoms: &[Atom]) -> Result<Rat, MassError> {
    let mut total = Rat::ZERO;
    for atom in atoms {
        if atom.weight.num < 0 {
            return Err(MassError::NegativeWeight);
        }
        total = total.add(atom.weight).ok_or(MassError::Overflow)?;
    }
    Ok(total)
}

fn bucket(atoms: &[Atom], disposition: Disposition) -> Result<Rat, MassError> {
    let mut total = Rat::ZERO;
    for atom in atoms {
        if atom.disposition == disposition {
            total = total.add(atom.weight).ok_or(MassError::Overflow)?;
        }
    }
    Ok(total)
}

fn mean(atoms: &[Atom]) -> Result<Rat, MassError> {
    let mut weight = Rat::ZERO;
    let mut acc = Rat::ZERO;
    for atom in atoms {
        if atom.disposition != Disposition::Identified {
            continue;
        }
        let Some(value) = atom.value else {
            return Err(MassError::ValueDisposition);
        };
        weight = weight.add(atom.weight).ok_or(MassError::Overflow)?;
        acc = acc
            .add(atom.weight.mul(value).ok_or(MassError::Overflow)?)
            .ok_or(MassError::Overflow)?;
    }
    acc.div(weight).ok_or(MassError::Overflow)
}

/// Account for every atom in `atoms`.
///
/// # Errors
///
/// A negative weight, a value on a non-contributing atom, or an `i128` overflow.
pub(crate) fn account(atoms: &[Atom], policy: Policy, route: Route) -> Result<Account, MassError> {
    let grouped = group_atoms(atoms)?;
    let total = sum_weight(atoms)?;
    let identified = bucket(atoms, Disposition::Identified)?;
    let unidentified = bucket(atoms, Disposition::Unidentified)?;
    let deferred = bucket(atoms, Disposition::Deferred)?;
    let unevaluable = bucket(atoms, Disposition::Unevaluable)?;
    let bounded = bucket(atoms, Disposition::BoundedSearch)?;
    let grouped_total = grouped
        .iter()
        .try_fold(Rat::ZERO, |acc, group| acc.add(group.weight))
        .ok_or(MassError::Overflow)?;
    if grouped_total != total {
        // Grouping is addition. A mismatch here is an overflow that `add` already reports,
        // or a programming error. Treat it as overflow so a point is not published.
        return Err(MassError::Overflow);
    }
    let missing_value = atoms
        .iter()
        .any(|atom| atom.disposition == Disposition::Identified && atom.value.is_none());
    let blocked = !deferred.is_zero() || !bounded.is_zero();
    let other = unidentified
        .add(deferred)
        .and_then(|sum| sum.add(unevaluable))
        .and_then(|sum| sum.add(bounded))
        .ok_or(MassError::Overflow)?;
    let ready = !identified.is_zero() && !missing_value;
    let point = if !ready || blocked {
        Point::Absent { mass_used: total }
    } else if policy == Policy::Conserve && !other.is_zero() {
        Point::Absent { mass_used: total }
    } else if other.is_zero() {
        Point::Full { value: mean(atoms)?, mass_used: total }
    } else if policy == Policy::ConditionalOnIdentified {
        Point::Conditional { value: mean(atoms)?, mass_used: identified }
    } else {
        Point::Absent { mass_used: total }
    };
    Ok(Account {
        route,
        policy,
        grouped,
        total,
        identified,
        unidentified,
        deferred,
        unevaluable,
        bounded,
        point,
        covered: atoms.len(),
    })
}

/// Replay `published` against every original atom.
///
/// # Errors
///
/// The published account dropped an atom, changed a grouped weight, published a
/// forbidden point, renormalized without the declared policy, or reported a
/// denominator other than the mass used.
pub(crate) fn replay(original: &[Atom], published: &Account) -> Result<(), ReplayFault> {
    let expected = account(original, published.policy, published.route).map_err(|_| {
        // An original list the checker refuses cannot be replayed as a point.
        ReplayFault::ForbiddenPoint
    })?;
    if published.covered != original.len() {
        return Err(ReplayFault::DroppedAtom);
    }
    if published.total != expected.total
        || published.grouped != expected.grouped
        || published.identified != expected.identified
        || published.unidentified != expected.unidentified
        || published.deferred != expected.deferred
        || published.unevaluable != expected.unevaluable
        || published.bounded != expected.bounded
    {
        return Err(if published.covered == original.len() && published.total != expected.total {
            ReplayFault::MassNotPreserved
        } else {
            ReplayFault::DroppedAtom
        });
    }
    if published.point != expected.point {
        return Err(ReplayFault::ForbiddenPoint);
    }
    match published.point {
        Point::Absent { mass_used } => {
            if mass_used != published.total {
                return Err(ReplayFault::MassUsedMismatch);
            }
        }
        Point::Full { mass_used, .. } => {
            if mass_used != published.total {
                return Err(ReplayFault::MassUsedMismatch);
            }
            if !published.unidentified.is_zero()
                || !published.deferred.is_zero()
                || !published.unevaluable.is_zero()
                || !published.bounded.is_zero()
            {
                return Err(ReplayFault::ForbiddenPoint);
            }
        }
        Point::Conditional { mass_used, .. } => {
            if published.policy != Policy::ConditionalOnIdentified {
                return Err(ReplayFault::UndeclaredRenormalization);
            }
            if mass_used != published.identified {
                return Err(ReplayFault::MassUsedMismatch);
            }
            if mass_used == published.total {
                return Err(ReplayFault::UndeclaredRenormalization);
            }
        }
    }
    Ok(())
}

pub(crate) fn replay_route(
    route: Route,
    atoms: &[Atom],
    policy: Policy,
) -> Result<Account, ReplayFault> {
    let published = account(atoms, policy, route).map_err(|_| ReplayFault::ForbiddenPoint)?;
    replay(atoms, &published)?;
    Ok(published)
}

pub(crate) fn replay_route_dropping(
    route: Route,
    atoms: &[Atom],
    policy: Policy,
    index: usize,
) -> Result<(), ReplayFault> {
    let reduced: Vec<Atom> =
        atoms.iter().enumerate().filter(|(i, _)| *i != index).map(|(_, atom)| *atom).collect();
    let published = account(&reduced, policy, route).map_err(|_| ReplayFault::ForbiddenPoint)?;
    replay(atoms, &published)
}

fn atom(key: u64, weight: i64, disposition: Disposition, value: Option<i64>) -> Atom {
    Atom { key, weight: Rat::from_i64(weight), disposition, value: value.map(Rat::from_i64) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cases() -> Vec<(Policy, Vec<Atom>, Point)> {
        let duplicate = vec![
            atom(7, 1, Disposition::Identified, Some(2)),
            atom(7, 1, Disposition::Identified, Some(4)),
        ];
        let partial = vec![
            atom(7, 1, Disposition::Identified, Some(2)),
            atom(7, 1, Disposition::Identified, Some(4)),
            atom(8, 1, Disposition::Unidentified, None),
        ];
        let deferred = vec![
            atom(7, 2, Disposition::Identified, Some(5)),
            atom(9, 1, Disposition::Deferred, None),
        ];
        let bounded = vec![
            atom(7, 2, Disposition::Identified, Some(5)),
            atom(9, 1, Disposition::BoundedSearch, None),
        ];
        let unevaluable = vec![
            atom(7, 2, Disposition::Identified, Some(5)),
            atom(9, 1, Disposition::Unevaluable, None),
        ];
        let full = Point::Full { value: Rat::from_i64(3), mass_used: Rat::from_i64(2) };
        vec![
            (Policy::Conserve, duplicate.clone(), full),
            (
                Policy::ConditionalOnIdentified,
                duplicate,
                Point::Full { value: Rat::from_i64(3), mass_used: Rat::from_i64(2) },
            ),
            (Policy::Conserve, partial.clone(), Point::Absent { mass_used: Rat::from_i64(3) }),
            (
                Policy::ConditionalOnIdentified,
                partial,
                Point::Conditional { value: Rat::from_i64(3), mass_used: Rat::from_i64(2) },
            ),
            (Policy::Conserve, deferred.clone(), Point::Absent { mass_used: Rat::from_i64(3) }),
            (
                Policy::ConditionalOnIdentified,
                deferred,
                Point::Absent { mass_used: Rat::from_i64(3) },
            ),
            (
                Policy::ConditionalOnIdentified,
                bounded,
                Point::Absent { mass_used: Rat::from_i64(3) },
            ),
            (Policy::Conserve, unevaluable.clone(), Point::Absent { mass_used: Rat::from_i64(3) }),
            (
                Policy::ConditionalOnIdentified,
                unevaluable,
                Point::Conditional { value: Rat::from_i64(5), mass_used: Rat::from_i64(2) },
            ),
        ]
    }

    fn executors() -> Vec<fn(&[Atom], Policy) -> Result<Account, ReplayFault>> {
        vec![
            super::super::replay_tabular_posterior_mass,
            super::super::temporal_class_posterior::replay_temporal_posterior_mass,
            super::super::dbn_route_posterior::replay_dbn_posterior_mass,
            super::super::class_posterior::replay_class_posterior_mass,
            super::super::response_path::replay_response_posterior_mass,
        ]
    }

    fn dropping() -> Vec<fn(&[Atom], Policy, usize) -> Result<(), ReplayFault>> {
        vec![
            super::super::replay_tabular_posterior_mass_dropping,
            super::super::temporal_class_posterior::replay_temporal_posterior_mass_dropping,
            super::super::dbn_route_posterior::replay_dbn_posterior_mass_dropping,
            super::super::class_posterior::replay_class_posterior_mass_dropping,
            super::super::response_path::replay_response_posterior_mass_dropping,
        ]
    }

    #[test]
    fn every_executor_replays_the_same_mass_cases() {
        let routes = [Route::Tabular, Route::Temporal, Route::Dbn, Route::Class, Route::Response];
        for (policy, atoms, point) in cases() {
            let mut seen = Vec::new();
            for replay in executors() {
                let account = replay(&atoms, policy).expect("the original list replays");
                assert_eq!(account.point, point);
                assert_eq!(account.mass_used(), point.mass_used());
                assert_eq!(account.covered, atoms.len());
                let grouped =
                    account.grouped.iter().try_fold(Rat::ZERO, |acc, group| acc.add(group.weight));
                assert_eq!(grouped.unwrap(), account.total);
                let identified = account
                    .grouped
                    .iter()
                    .try_fold(Rat::ZERO, |acc, group| acc.add(group.identified));
                assert_eq!(identified.unwrap(), account.identified);
                seen.push(account.route);
            }
            assert_eq!(seen, routes);
        }
    }

    #[test]
    fn dropping_a_duplicate_or_deferred_atom_fails_replay() {
        let duplicate = vec![
            atom(7, 1, Disposition::Identified, Some(2)),
            atom(7, 3, Disposition::Identified, Some(4)),
        ];
        let deferred = vec![
            atom(7, 2, Disposition::Identified, Some(5)),
            atom(9, 1, Disposition::Deferred, None),
        ];
        for drop in dropping() {
            let err = drop(&duplicate, Policy::Conserve, 1).expect_err("a duplicate was removed");
            assert!(matches!(
                err,
                ReplayFault::DroppedAtom
                    | ReplayFault::MassNotPreserved
                    | ReplayFault::ForbiddenPoint
            ));
            let err = drop(&deferred, Policy::ConditionalOnIdentified, 1)
                .expect_err("a deferred atom was removed");
            assert!(matches!(
                err,
                ReplayFault::DroppedAtom
                    | ReplayFault::MassNotPreserved
                    | ReplayFault::ForbiddenPoint
            ));
        }
    }

    #[test]
    fn grouping_duplicates_preserves_each_disposition() {
        let atoms = [
            atom(1, 2, Disposition::Identified, Some(1)),
            atom(1, 3, Disposition::Unidentified, None),
            atom(1, 5, Disposition::Deferred, None),
            atom(4, 7, Disposition::Unevaluable, None),
            atom(4, 11, Disposition::BoundedSearch, None),
        ];
        let account = account(&atoms, Policy::ConditionalOnIdentified, Route::Tabular).unwrap();
        assert_eq!(account.grouped.len(), 2);
        assert_eq!(account.grouped[0].weight, Rat::from_i64(10));
        assert_eq!(account.grouped[0].identified, Rat::from_i64(2));
        assert_eq!(account.grouped[0].unidentified, Rat::from_i64(3));
        assert_eq!(account.grouped[0].deferred, Rat::from_i64(5));
        assert_eq!(account.grouped[1].weight, Rat::from_i64(18));
        assert_eq!(account.total, Rat::from_i64(28));
        assert!(!account.point.publishes());
    }

    #[test]
    fn conserve_does_not_renormalize_and_conditional_reports_the_identified_mass() {
        let atoms = [
            atom(1, 1, Disposition::Identified, Some(10)),
            atom(2, 3, Disposition::Unidentified, None),
        ];
        let conserved = account(&atoms, Policy::Conserve, Route::Class).unwrap();
        assert_eq!(conserved.point, Point::Absent { mass_used: Rat::from_i64(4) });
        let declared = account(&atoms, Policy::ConditionalOnIdentified, Route::Class).unwrap();
        assert_eq!(
            declared.point,
            Point::Conditional { value: Rat::from_i64(10), mass_used: Rat::from_i64(1) }
        );
        replay(&atoms, &declared).unwrap();
    }

    #[test]
    fn float_limit_is_separate_from_the_rational_sum() {
        assert_eq!(FLOAT_MASS_LIMIT.to_bits(), antecedent_core::POSTERIOR_MASS_TOLERANCE.to_bits());
        let third = Rat::ratio(1, 10).unwrap().add(Rat::ratio(2, 10).unwrap()).unwrap();
        assert_eq!(third, Rat::ratio(3, 10).unwrap());
        assert_ne!((0.1_f64 + 0.2).to_bits(), 0.3_f64.to_bits());
        let dyadic = Rat::from_f64(0.5).unwrap().add(Rat::from_f64(0.25).unwrap()).unwrap();
        assert_eq!(dyadic, Rat::ratio(3, 4).unwrap());
        assert!(Rat::from_f64(-1.0).is_none());
        assert!(blocks_renormalization(0.0, 1));
        assert!(!blocks_renormalization(0.0, 0));
        assert!(blocks_renormalization(f64::NAN, 0));
    }
}
