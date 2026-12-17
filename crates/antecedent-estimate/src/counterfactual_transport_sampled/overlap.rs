//! Declared overlap of the observations behind count tables.
//!
//! Two count tables may rest on disjoint units (independent), on the same units
//! (shared), or on units whose relation is not declared (unknown). Unknown is
//! never read as independent. The declared snapshot identity, rather than
//! equality of aggregate counts, establishes whether tables refer to the same
//! physical dataset. Shared units are modelled only where the shared
//! observations are recoverable from the counts, i.e. the two tables are the
//! same dataset and the same table registered under two labels: such tables
//! are one multinomial sample, not two.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CanonicalWriter;

use super::counts::{SampledRegimeCounts, SampledTableKey};
use super::{
    DETAIL_OVERLAP_DOUBLE, DETAIL_OVERLAP_INVALID, DETAIL_OVERLAP_UNKNOWN, DETAIL_OVERLAP_UNLINKED,
    SampledWork, refused,
};
use crate::error::EstimationError;

/// Declared relation of two count tables' units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DatasetOverlap {
    /// The units are disjoint: independent samples.
    Independent,
    /// The tables hold the same units (one dataset under two labels).
    SharedUnits,
    /// The relation is not declared; the request is refused.
    Unknown,
}

impl DatasetOverlap {
    /// Stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::SharedUnits => "shared_units",
            Self::Unknown => "unknown",
        }
    }

    /// Parse a stable name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "independent" => Some(Self::Independent),
            "shared_units" => Some(Self::SharedUnits),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }

    const fn word(self) -> u64 {
        match self {
            Self::Independent => 0,
            Self::SharedUnits => 1,
            Self::Unknown => 2,
        }
    }
}

/// The declared relation of one pair of tables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OverlapPair {
    /// First table (the smaller key).
    pub a: SampledTableKey,
    /// Second table.
    pub b: SampledTableKey,
    /// Their relation.
    pub relation: DatasetOverlap,
}

/// The overlap declaration of a request: a relation for every pair of tables,
/// from pair-specific entries and one default for the rest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OverlapDeclaration {
    default: DatasetOverlap,
    pairs: Vec<OverlapPair>,
}

impl OverlapDeclaration {
    /// A declaration whose every undeclared pair has relation `default`.
    #[must_use]
    pub const fn with_default(default: DatasetOverlap) -> Self {
        Self { default, pairs: Vec::new() }
    }

    /// Every pair declared independent.
    #[must_use]
    pub const fn all_independent() -> Self {
        Self::with_default(DatasetOverlap::Independent)
    }

    /// Nothing declared: every pair unknown (a request with two tables is refused).
    #[must_use]
    pub const fn undeclared() -> Self {
        Self::with_default(DatasetOverlap::Unknown)
    }

    /// Declare one pair.
    ///
    /// # Errors
    ///
    /// `invalid_argument` for a pair of one table with itself or a pair already
    /// declared with another relation.
    pub fn with_pair(
        mut self,
        a: SampledTableKey,
        b: SampledTableKey,
        relation: DatasetOverlap,
    ) -> Result<Self, EstimationError> {
        if a == b {
            return Err(refused(
                antecedent_core::reason_code!("invalid_argument"),
                DETAIL_OVERLAP_INVALID,
                "an overlap pair names one table twice",
            ));
        }
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        match self.pairs.binary_search_by(|pair| (&pair.a, &pair.b).cmp(&(&a, &b))) {
            Ok(index) if self.pairs[index].relation != relation => {
                return Err(refused(
                    antecedent_core::reason_code!("invalid_argument"),
                    DETAIL_OVERLAP_INVALID,
                    "a pair of tables is declared with two relations",
                ));
            }
            Ok(_) => return Ok(self),
            Err(index) => self.pairs.insert(index, OverlapPair { a, b, relation }),
        }
        Ok(self)
    }

    /// Relation applied to undeclared pairs.
    #[must_use]
    pub const fn default_relation(&self) -> DatasetOverlap {
        self.default
    }

    /// Declared pairs, ascending.
    #[must_use]
    pub fn pairs(&self) -> &[OverlapPair] {
        &self.pairs
    }

    /// The relation of two tables.
    #[must_use]
    pub fn relation(&self, a: &SampledTableKey, b: &SampledTableKey) -> DatasetOverlap {
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        self.pairs.iter().find(|p| &p.a == a && &p.b == b).map_or(self.default, |p| p.relation)
    }

    /// The pairs as written: endpoints and relation, ascending. Ordering the tuples
    /// compares exactly the content that is framed.
    fn pair_items(&self) -> Vec<(&SampledTableKey, &SampledTableKey, u64)> {
        self.pairs.iter().map(|pair| (&pair.a, &pair.b, pair.relation.word())).collect()
    }

    fn write_pairs(&self, w: &mut CanonicalWriter) {
        w.sorted_set(self.pair_items(), |w, (a, b, relation)| {
            write_key(w, a);
            write_key(w, b);
            w.word(*relation);
        });
    }

    #[cfg(test)]
    pub(crate) fn write_identity(&self, w: &mut CanonicalWriter) {
        w.word(self.default.word());
        self.write_pairs(w);
    }

    pub(crate) fn write_identity_checked(
        &self,
        w: &mut CanonicalWriter,
        work: &mut SampledWork<'_>,
    ) -> Result<(), EstimationError> {
        work.charge(1)?;
        let mut pair_work = 0usize;
        for pair in &self.pairs {
            pair_work = pair_work.saturating_add(1);
            for key in [&pair.a, &pair.b] {
                pair_work = pair_work
                    .saturating_add(key.population.len())
                    .saturating_add(key.interventions.len().saturating_mul(2));
            }
        }
        work.charge(pair_work)?;
        w.word(self.default.word());
        self.write_pairs(w);
        work.charge(1)
    }
}

fn write_key(w: &mut CanonicalWriter, key: &SampledTableKey) {
    w.text(&key.population).word(u64::from(key.regime.raw()));
    w.ordered_items(&key.interventions, |w, (v, bits)| {
        w.word(u64::from(v.raw())).word(*bits);
    });
}

/// Tables grouped into datasets: tables of one group hold the same units and are
/// one multinomial sample; distinct groups are independent samples.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DatasetGroups {
    /// Table indices of each dataset, ascending; groups ordered by first member.
    pub(crate) groups: Vec<Vec<usize>>,
}

/// Union-find root with path halving.
fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Resolve a declaration against the tables (sorted canonically by the caller).
///
/// # Errors
///
/// `sampling_dependence_unknown` for an unknown relation; `evidence_double_counted`
/// for independent tables that hold identical observations; `route_not_supported`
/// for shared units whose observations are not identical tables (the covariance
/// is not recoverable from counts); `invalid_argument` for a pair that names a
/// table the request does not hold.
#[cfg(test)]
pub(crate) fn resolve_overlap(
    tables: &[SampledRegimeCounts],
    declaration: &OverlapDeclaration,
) -> Result<DatasetGroups, EstimationError> {
    let keys: Vec<SampledTableKey> = tables.iter().map(SampledRegimeCounts::key).collect();
    for pair in declaration.pairs() {
        if !keys.contains(&pair.a) || !keys.contains(&pair.b) {
            return Err(refused(
                antecedent_core::reason_code!("invalid_argument"),
                DETAIL_OVERLAP_INVALID,
                "an overlap declaration names a table the request does not supply",
            ));
        }
    }
    let n = tables.len();
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            let relation = declaration.relation(&keys[i], &keys[j]);
            let same_snapshot = tables[i].snapshot_identity() == tables[j].snapshot_identity();
            let identical = tables[i].same_observations(&tables[j]);
            match relation {
                DatasetOverlap::Unknown => {
                    return Err(refused(
                        antecedent_core::reason_code!("sampling_dependence_unknown"),
                        DETAIL_OVERLAP_UNKNOWN,
                        format!(
                            "the overlap of the units behind population {} regime {} and \
                             population {} regime {} is not declared; independence is never \
                             assumed. Declare the pair independent (disjoint units) or shared \
                             units, or derive the declaration from an evidence ledger",
                            tables[i].population(),
                            tables[i].regime().raw(),
                            tables[j].population(),
                            tables[j].regime().raw()
                        ),
                    ));
                }
                DatasetOverlap::Independent => {
                    if same_snapshot {
                        return Err(refused(
                            antecedent_core::reason_code!("evidence_double_counted"),
                            DETAIL_OVERLAP_DOUBLE,
                            format!(
                                "population {} regime {} and population {} regime {} are \
                                 declared independent but name the same physical snapshot; \
                                 their units cannot be disjoint. Declare them shared units where \
                                 the summaries are identical, or supply disjoint snapshots",
                                tables[i].population(),
                                tables[i].regime().raw(),
                                tables[j].population(),
                                tables[j].regime().raw()
                            ),
                        ));
                    }
                }
                DatasetOverlap::SharedUnits => {
                    if !same_snapshot || !identical {
                        return Err(refused(
                            antecedent_core::reason_code!("route_not_supported"),
                            DETAIL_OVERLAP_UNLINKED,
                            "two tables are declared to share units but do not name the same \
                             physical snapshot and identical count table; the covariance of \
                             overlapping but different tables is not recoverable from counts",
                        ));
                    }
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    if ri != rj {
                        parent[rj.max(ri)] = rj.min(ri);
                    }
                }
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut root_group: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        let known = root_group[r];
        if let Some(g) = known {
            groups[g].push(i);
        } else {
            root_group[r] = Some(groups.len());
            groups.push(vec![i]);
        }
    }
    Ok(DatasetGroups { groups })
}

#[allow(
    clippy::too_many_lines,
    reason = "the bounded estimation procedure keeps its related calculations together"
)]
pub(crate) fn resolve_overlap_checked(
    tables: &[SampledRegimeCounts],
    declaration: &OverlapDeclaration,
    work: &mut SampledWork<'_>,
) -> Result<DatasetGroups, EstimationError> {
    let keys: Vec<SampledTableKey> =
        tables.iter().map(|table| table.checked_key(work)).collect::<Result<_, _>>()?;
    for pair in declaration.pairs() {
        let mut has_a = false;
        let mut has_b = false;
        for key in &keys {
            has_a |= super::checked_key_cmp(key, &pair.a, work)? == std::cmp::Ordering::Equal;
            has_b |= super::checked_key_cmp(key, &pair.b, work)? == std::cmp::Ordering::Equal;
        }
        if !has_a || !has_b {
            return Err(refused(
                antecedent_core::reason_code!("invalid_argument"),
                DETAIL_OVERLAP_INVALID,
                "an overlap declaration names a table the request does not supply",
            ));
        }
    }
    let n = tables.len();
    let mut parent = Vec::with_capacity(n);
    for i in 0..n {
        if i % 512 == 0 {
            work.charge(0)?;
        }
        parent.push(i);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let mut relation = declaration.default;
            for pair in &declaration.pairs {
                if super::checked_key_cmp(&pair.a, &keys[i], work)? == std::cmp::Ordering::Equal
                    && super::checked_key_cmp(&pair.b, &keys[j], work)? == std::cmp::Ordering::Equal
                {
                    relation = pair.relation;
                    break;
                }
            }
            let a = tables[i].snapshot_identity().as_bytes();
            let b = tables[j].snapshot_identity().as_bytes();
            let mut same_snapshot = a.len() == b.len();
            if same_snapshot {
                for (left, right) in a.chunks(512).zip(b.chunks(512)) {
                    work.charge(0)?;
                    if left != right {
                        same_snapshot = false;
                        break;
                    }
                }
            }
            work.charge(0)?;
            let identical = tables[i].same_observations_checked(&tables[j], work)?;
            match relation {
                DatasetOverlap::Unknown => {
                    return Err(refused(
                        antecedent_core::reason_code!("sampling_dependence_unknown"),
                        DETAIL_OVERLAP_UNKNOWN,
                        format!(
                            "the overlap of the units behind population {} regime {} and \
                             population {} regime {} is not declared; independence is never \
                             assumed. Declare the pair independent (disjoint units) or shared \
                             units, or derive the declaration from an evidence ledger",
                            super::name_preview(tables[i].population()),
                            tables[i].regime().raw(),
                            super::name_preview(tables[j].population()),
                            tables[j].regime().raw()
                        ),
                    ));
                }
                DatasetOverlap::Independent => {
                    if same_snapshot {
                        return Err(refused(
                            antecedent_core::reason_code!("evidence_double_counted"),
                            DETAIL_OVERLAP_DOUBLE,
                            format!(
                                "population {} regime {} and population {} regime {} are \
                                 declared independent but name the same physical snapshot; \
                                 their units cannot be disjoint. Declare them shared units where \
                                 the summaries are identical, or supply disjoint snapshots",
                                super::name_preview(tables[i].population()),
                                tables[i].regime().raw(),
                                super::name_preview(tables[j].population()),
                                tables[j].regime().raw()
                            ),
                        ));
                    }
                }
                DatasetOverlap::SharedUnits => {
                    if !same_snapshot || !identical {
                        return Err(refused(
                            antecedent_core::reason_code!("route_not_supported"),
                            DETAIL_OVERLAP_UNLINKED,
                            "two tables are declared to share units but do not name the same \
                             physical snapshot and identical count table; the covariance of \
                             overlapping but different tables is not recoverable from counts",
                        ));
                    }
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    if ri != rj {
                        parent[rj.max(ri)] = rj.min(ri);
                    }
                }
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut root_group: Vec<Option<usize>> = Vec::with_capacity(n);
    while root_group.len() < n {
        work.charge(0)?;
        root_group.resize(root_group.len().saturating_add(512).min(n), None);
    }
    for i in 0..n {
        if i % 512 == 0 {
            work.charge(0)?;
        }
        let r = find(&mut parent, i);
        let known = root_group[r];
        if let Some(g) = known {
            groups[g].push(i);
        } else {
            root_group[r] = Some(groups.len());
            groups.push(vec![i]);
        }
    }
    Ok(DatasetGroups { groups })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use antecedent_core::{RegimeId, VariableId};

    use super::*;
    use crate::counterfactual_transport_sampled::counts::{
        SampledAxis, SampledRegimeCountsParts, SamplingDesign,
    };

    fn table(population: &str, regime: u32, counts: Vec<u64>) -> SampledRegimeCounts {
        table_with_snapshot(population, regime, counts, &format!("{population}:{regime}"))
    }

    fn table_with_snapshot(
        population: &str,
        regime: u32,
        counts: Vec<u64>,
        snapshot: &str,
    ) -> SampledRegimeCounts {
        SampledRegimeCounts::try_new(SampledRegimeCountsParts {
            population: Arc::from(population),
            regime: RegimeId::from_raw(regime),
            interventions: Vec::new(),
            axes: vec![SampledAxis {
                variable: VariableId::from_raw(0),
                levels: vec![0.0, 1.0, 2.0],
            }],
            counts,
            snapshot_identity: Arc::from(snapshot),
            design: SamplingDesign::IndependentUnits,
            structural_zeros: Vec::new(),
        })
        .unwrap()
    }

    fn code(error: &EstimationError) -> &'static str {
        match error {
            EstimationError::Refused { code, .. } => code,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn one_snapshot_declared_independent_is_double_counting_even_if_counts_differ() {
        let tables = vec![
            table_with_snapshot("a", 0, vec![5, 6, 7], "snapshot-1"),
            table_with_snapshot("b", 1, vec![4, 7, 7], "snapshot-1"),
        ];
        let error = resolve_overlap(&tables, &OverlapDeclaration::all_independent()).unwrap_err();
        assert_eq!(code(&error), "evidence_double_counted");
    }

    #[test]
    fn overlap_resolution_never_infers_independence_or_shared_units_from_counts() {
        // Expected outcome of resolving one declaration: dataset groups or a refusal code.
        enum Expected {
            Groups(Vec<Vec<usize>>),
            Refused(&'static str),
        }
        let distinct = vec![table("a", 0, vec![5, 6, 7]), table("b", 1, vec![9, 3, 4])];
        let identical_counts = vec![table("a", 0, vec![5, 6, 7]), table("b", 1, vec![5, 6, 7])];
        let one_snapshot = vec![
            table_with_snapshot("a", 0, vec![5, 6, 7], "snapshot-1"),
            table_with_snapshot("b", 1, vec![4, 7, 7], "snapshot-1"),
        ];
        let coincident_shared = OverlapDeclaration::all_independent()
            .with_pair(
                identical_counts[0].key(),
                identical_counts[1].key(),
                DatasetOverlap::SharedUnits,
            )
            .unwrap();
        let cases = [
            (
                "an undeclared overlap is never independence",
                &distinct,
                OverlapDeclaration::undeclared(),
                Expected::Refused("sampling_dependence_unknown"),
            ),
            (
                "a declared independence keeps distinct tables apart",
                &distinct,
                OverlapDeclaration::all_independent(),
                Expected::Groups(vec![vec![0], vec![1]]),
            ),
            (
                "identical counts from distinct snapshots can be independent",
                &identical_counts,
                OverlapDeclaration::all_independent(),
                Expected::Groups(vec![vec![0], vec![1]]),
            ),
            (
                "one snapshot declared independent is double counting even if counts differ",
                &one_snapshot,
                OverlapDeclaration::all_independent(),
                Expected::Refused("evidence_double_counted"),
            ),
            (
                "coincidentally equal margins do not establish shared units",
                &identical_counts,
                coincident_shared,
                Expected::Refused("route_not_supported"),
            ),
        ];
        for (case, tables, declaration, expected) in cases {
            let resolved = resolve_overlap(tables, &declaration);
            match (expected, resolved) {
                (Expected::Groups(groups), Ok(resolved)) => {
                    assert_eq!(resolved.groups, groups, "{case}");
                }
                (Expected::Refused(refusal), Err(error)) => {
                    assert_eq!(code(&error), refusal, "{case}");
                }
                (_, other) => panic!("{case}: unexpected resolution {other:?}"),
            }
        }
    }

    #[test]
    fn shared_units_make_identical_tables_one_dataset_and_refuse_different_ones() {
        let same = vec![
            table_with_snapshot("a", 0, vec![5, 6, 7], "snapshot-1"),
            table_with_snapshot("b", 1, vec![5, 6, 7], "snapshot-1"),
        ];
        let shared = OverlapDeclaration::all_independent()
            .with_pair(same[0].key(), same[1].key(), DatasetOverlap::SharedUnits)
            .unwrap();
        let groups = resolve_overlap(&same, &shared).unwrap();
        assert_eq!(groups.groups, vec![vec![0, 1]]);
        // The relation is symmetric in the order the pair is named.
        let reversed = OverlapDeclaration::all_independent()
            .with_pair(same[1].key(), same[0].key(), DatasetOverlap::SharedUnits)
            .unwrap();
        assert_eq!(reversed, shared);

        let different = vec![table("a", 0, vec![5, 6, 7]), table("b", 1, vec![5, 7, 6])];
        let declared = OverlapDeclaration::all_independent()
            .with_pair(different[0].key(), different[1].key(), DatasetOverlap::SharedUnits)
            .unwrap();
        let error = resolve_overlap(&different, &declared).unwrap_err();
        assert_eq!(code(&error), "route_not_supported");

        let same_snapshot_different_tables = vec![
            table_with_snapshot("a", 0, vec![5, 6, 7], "snapshot-2"),
            table_with_snapshot("b", 1, vec![5, 7, 6], "snapshot-2"),
        ];
        let declared = OverlapDeclaration::all_independent()
            .with_pair(
                same_snapshot_different_tables[0].key(),
                same_snapshot_different_tables[1].key(),
                DatasetOverlap::SharedUnits,
            )
            .unwrap();
        let error = resolve_overlap(&same_snapshot_different_tables, &declared).unwrap_err();
        assert_eq!(code(&error), "route_not_supported");
    }

    #[test]
    fn a_pair_cannot_be_declared_twice_with_different_relations_or_name_absent_tables() {
        let tables = vec![table("a", 0, vec![5, 6, 7]), table("b", 1, vec![9, 3, 4])];
        let (a, b) = (tables[0].key(), tables[1].key());
        let once = OverlapDeclaration::all_independent()
            .with_pair(a.clone(), b.clone(), DatasetOverlap::Independent)
            .unwrap();
        assert!(once.clone().with_pair(a.clone(), b.clone(), DatasetOverlap::SharedUnits).is_err());
        assert!(once.clone().with_pair(a.clone(), a.clone(), DatasetOverlap::Independent).is_err());
        let absent = table("c", 2, vec![1, 1, 1]).key();
        let names_absent = OverlapDeclaration::all_independent()
            .with_pair(a, absent, DatasetOverlap::Unknown)
            .unwrap();
        assert_eq!(code(&resolve_overlap(&tables, &names_absent).unwrap_err()), "invalid_argument");
    }

    #[cfg(test)]
    #[test]
    fn fa7_count_table_budget_equivalence() {
        let ctx = antecedent_core::ExecutionContext::for_tests(1);
        let mut work = SampledWork { remaining: usize::MAX, ctx: &ctx };
        let mut cases = Vec::new();
        for m in 0..64 {
            let v = VariableId::from_raw;
            let mut interventions = vec![(v(2), 0.), (v(3), 1.)];
            if m & 1 != 0 {
                interventions.reverse();
            }
            if m & 2 != 0 {
                interventions[0].1 = 1. - interventions[0].1;
                interventions[1].1 = 1. - interventions[1].1;
            }
            let mut levels = vec![0., 1.];
            if m & 4 != 0 {
                levels.reverse();
            }
            let mut counts = vec![1, 2, 0, 0];
            if m & 8 != 0 {
                counts.swap(0, 1);
            }
            let mut structural_zeros = if m & 16 != 0 { vec![2, 3] } else { vec![2] };
            if m & 32 != 0 {
                structural_zeros.reverse();
                structural_zeros.push(2);
            }
            let t = SampledRegimeCounts::try_new(SampledRegimeCountsParts {
                population: Arc::from("a"),
                regime: RegimeId::from_raw(1),
                interventions,
                axes: vec![
                    SampledAxis { variable: v(0), levels },
                    SampledAxis { variable: v(1), levels: vec![0., 1.] },
                ],
                counts,
                snapshot_identity: Arc::from("s"),
                design: SamplingDesign::IndependentUnits,
                structural_zeros,
            })
            .unwrap();
            let id = t.content_identity();
            assert_eq!(id, t.checked_content_identity(&mut work).unwrap());
            assert!(
                t.checked_content_identity(&mut SampledWork { remaining: 0, ctx: &ctx }).is_err()
            );
            cases.push((m & 0b1_1110, id));
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn fa7_overlap_and_evidence_roles() {
        use super::super::{
            SampledTransportLimits, SampledTransportRequest, UnseenCellRule, checked_sort_tables,
            evidence_identity,
        };
        let ctx = antecedent_core::ExecutionContext::for_tests(1);
        let mut work = SampledWork { remaining: usize::MAX, ctx: &ctx };
        let mut cases = Vec::new();
        for m in 0..64 {
            let mut tables = vec![
                table("a", 0, vec![1, 2, 3]),
                table("b", 1, vec![2, 3, 4]),
                table("c", 2, vec![3, 4, 5]),
            ];
            if m & 1 != 0 {
                tables[0] = table("a", 0, vec![2, 1, 3]);
            }
            let mut pairs = vec![
                (
                    0,
                    1,
                    if m & 2 == 0 {
                        DatasetOverlap::Independent
                    } else {
                        DatasetOverlap::SharedUnits
                    },
                ),
                (0, 2, DatasetOverlap::Unknown),
            ];
            if m & 4 != 0 {
                pairs.reverse();
            }
            let mut overlap = OverlapDeclaration::undeclared();
            for (mut i, mut j, r) in pairs {
                if m & 8 != 0 {
                    std::mem::swap(&mut i, &mut j);
                }
                overlap = overlap.with_pair(tables[i].key(), tables[j].key(), r).unwrap();
            }
            if m & 16 != 0 {
                tables.reverse();
            }
            let mut req = SampledTransportRequest {
                tables,
                overlap,
                unseen_rule: UnseenCellRule::AdditiveSmoothing { pseudo_count: 1. },
                limits: SampledTransportLimits::default(),
            };
            if m & 32 != 0 {
                req.limits.min_table_total += 1;
            }
            let entries =
                req.tables.iter().map(|t| (t.key(), t.content_identity(), t.clone())).collect();
            let sorted = checked_sort_tables(entries, &mut work)
                .unwrap()
                .into_iter()
                .map(|(_, _, t)| t)
                .collect::<Vec<_>>();
            let mut w = CanonicalWriter::new("test");
            req.overlap.write_identity_checked(&mut w, &mut work).unwrap();
            let mut reference = CanonicalWriter::new("test");
            req.overlap.write_identity(&mut reference);
            assert_eq!(w.finish(), reference.finish());
            cases.push((m, w.finish(), evidence_identity(&req, &sorted, &mut work).unwrap()));
        }
        for (a, x, u) in &cases {
            for (b, y, v) in &cases {
                assert_eq!(a & 0b10 == b & 0b10, x == y);
                assert_eq!(a & 0b10_0011 == b & 0b10_0011, u == v);
            }
        }
    }
    #[test]
    fn pair_declarations_are_canonical_in_any_insertion_order() {
        let a = table("a", 0, vec![1, 1, 1]).key();
        let b = table("b", 1, vec![1, 1, 1]).key();
        let c = table("c", 2, vec![1, 1, 1]).key();
        let declaration = OverlapDeclaration::undeclared()
            .with_pair(b.clone(), c.clone(), DatasetOverlap::Independent)
            .unwrap()
            .with_pair(a.clone(), c.clone(), DatasetOverlap::SharedUnits)
            .unwrap()
            .with_pair(a.clone(), b.clone(), DatasetOverlap::Unknown)
            .unwrap();
        assert_eq!(
            declaration.pairs().iter().map(|p| (&p.a, &p.b)).collect::<Vec<_>>(),
            vec![(&a, &b), (&a, &c), (&b, &c)]
        );
        assert_eq!(
            declaration.clone().with_pair(c, a, DatasetOverlap::SharedUnits).unwrap(),
            declaration
        );
    }
}
