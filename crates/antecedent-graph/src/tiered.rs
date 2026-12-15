//! Tier-rule background over existing ADMG / PAG semantics.
//!
//! Not a new graph class. [`TieredBackground`] constructs an [`Admg`] or
//! [`Pag`] from a declared tier order and certifies the tier-closure
//! adjustment set in `O(p)` when same-tier nodes are [`WithinTier::CoDetermined`].
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CanonicalEncode, CanonicalWriter, CausalSchema, VariableId};

use crate::admg::Admg;
use crate::error::GraphError;
use crate::pag::Pag;
use crate::types::{DenseNodeId, Endpoint, MarkedEdge};

/// How edges among nodes that share a tier are interpreted.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum WithinTier {
    /// Same-tier nodes are non-causal to each other (bidirected within the
    /// tier). The tier-closure set is a generalized adjustment set in `O(p)`.
    CoDetermined,
    /// Within-tier orientation is unknown. Canonical sets stay an envelope.
    Unknown,
}

/// Declared tier order over existing ADMG / PAG semantics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TieredBackground {
    /// Tiers in causal order (earlier tiers may cause later ones).
    pub tiers: Arc<[Arc<[VariableId]>]>,
    /// Within-tier interpretation.
    pub within_tier: WithinTier,
    index: TierIndex,
}

/// Variable → tier lookup built once from a tier list, so a tier query is one hash lookup
/// instead of a nested scan.
///
/// It remembers which tier list it indexes: `tiers` is a public field, and a list swapped in
/// after construction is detected by identity and answered by a scan instead of a stale map.
#[derive(Clone, Debug, Eq, PartialEq)]
struct TierIndex {
    source: Arc<[Arc<[VariableId]>]>,
    tier_of: std::collections::HashMap<VariableId, usize>,
}

impl TierIndex {
    fn build(tiers: &Arc<[Arc<[VariableId]>]>) -> Self {
        let mut tier_of = std::collections::HashMap::new();
        for (index, tier) in tiers.iter().enumerate() {
            for &variable in tier.iter() {
                tier_of.entry(variable).or_insert(index);
            }
        }
        Self { source: Arc::clone(tiers), tier_of }
    }
}

/// Tiers keep their causal order; the variables inside one tier are a set and
/// are written in ascending id order.
impl CanonicalEncode for TieredBackground {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let within_tier = match self.within_tier {
            WithinTier::CoDetermined => 1,
            WithinTier::Unknown => 2,
        };
        writer.word(within_tier).word(self.tiers.len() as u64);
        for tier in self.tiers.iter() {
            let mut sorted = tier.to_vec();
            sorted.sort_unstable();
            writer.word(sorted.len() as u64);
            for variable in &sorted {
                variable.encode(writer);
            }
        }
    }
}

impl TieredBackground {
    /// Construct from an ordered list of tiers.
    ///
    /// # Errors
    ///
    /// Empty tiers, empty names, or a variable appearing in two tiers.
    pub fn new(
        tiers: impl IntoIterator<Item = impl Into<Arc<[VariableId]>>>,
        within_tier: WithinTier,
    ) -> Result<Self, GraphError> {
        let tiers: Arc<[Arc<[VariableId]>]> = tiers.into_iter().map(Into::into).collect();
        if tiers.is_empty() || tiers.iter().any(|t| t.is_empty()) {
            return Err(GraphError::InvalidEndpoints {
                message: "TieredBackground requires non-empty tiers",
            });
        }
        let mut seen = std::collections::BTreeSet::new();
        for tier in tiers.iter() {
            for &v in tier.iter() {
                if !seen.insert(v.raw()) {
                    return Err(GraphError::InvalidEndpoints {
                        message: "TieredBackground variables must be unique across tiers",
                    });
                }
            }
        }
        let index = TierIndex::build(&tiers);
        Ok(Self { tiers, within_tier, index })
    }

    /// Named-tier constructor (`schema` resolves names to ids).
    ///
    /// # Errors
    ///
    /// Unknown names or invalid tier geometry.
    pub fn from_named(
        schema: &CausalSchema,
        tiers: &[Vec<&str>],
        within_tier: WithinTier,
    ) -> Result<Self, GraphError> {
        let mut resolved = Vec::with_capacity(tiers.len());
        for tier in tiers {
            let mut ids = Vec::with_capacity(tier.len());
            for name in tier {
                let id = schema.id_of(name).map_err(|_| GraphError::InvalidEndpoints {
                    message: "unknown tier variable",
                })?;
                ids.push(id);
            }
            resolved.push(Arc::from(ids));
        }
        Self::new(resolved, within_tier)
    }

    /// Tier index of `id`, if declared.
    #[must_use]
    pub fn tier_of(&self, id: VariableId) -> Option<usize> {
        if Arc::ptr_eq(&self.index.source, &self.tiers) {
            return self.index.tier_of.get(&id).copied();
        }
        self.tiers.iter().position(|t| t.contains(&id))
    }

    /// Tier-closure adjustment set: all nodes in tiers `≤ k` except `treatment`,
    /// where `k` is the treatment's tier. `O(p)`.
    ///
    /// # Errors
    ///
    /// Treatment or outcome missing, or outcome not strictly after treatment.
    pub fn tier_closure(
        &self,
        treatment: VariableId,
        outcome: VariableId,
    ) -> Result<Arc<[VariableId]>, GraphError> {
        self.tier_closure_set(&[treatment], outcome)
    }

    /// Closure of a treatment *set*: all nodes in tiers `≤ k` except the
    /// treatments, where `k` is the latest treatment tier. `O(p)`.
    ///
    /// # Errors
    ///
    /// Empty set, a treatment or outcome missing from the tiers, a duplicate
    /// treatment, or outcome not strictly after every treatment.
    pub fn tier_closure_set(
        &self,
        treatments: &[VariableId],
        outcome: VariableId,
    ) -> Result<Arc<[VariableId]>, GraphError> {
        if treatments.is_empty() {
            return Err(GraphError::InvalidEndpoints { message: "treatment set is empty" });
        }
        let y = self
            .tier_of(outcome)
            .ok_or(GraphError::InvalidEndpoints { message: "outcome is not in a declared tier" })?;
        let mut k_max = 0usize;
        let mut seen = std::collections::BTreeSet::new();
        for &treatment in treatments {
            let k = self.tier_of(treatment).ok_or(GraphError::InvalidEndpoints {
                message: "treatment is not in a declared tier",
            })?;
            if !seen.insert(treatment) {
                return Err(GraphError::InvalidEndpoints {
                    message: "treatment set must be distinct",
                });
            }
            if y <= k {
                return Err(GraphError::InvalidEndpoints {
                    message: "outcome must sit in a later tier than every treatment",
                });
            }
            k_max = k_max.max(k);
        }
        let mut set = Vec::new();
        for tier in self.tiers.iter().take(k_max + 1) {
            for &v in tier.iter() {
                if !seen.contains(&v) {
                    set.push(v);
                }
            }
        }
        Ok(Arc::from(set))
    }

    /// Canonical envelope sets for [`WithinTier::Unknown`].
    ///
    /// Never collapses to one set: pretreatment-only and tier-closure.
    ///
    /// # Errors
    ///
    /// Same as [`Self::tier_closure`].
    pub fn unknown_canonical_sets(
        &self,
        treatment: VariableId,
        outcome: VariableId,
    ) -> Result<[Arc<[VariableId]>; 2], GraphError> {
        let k = self.tier_of(treatment).ok_or(GraphError::InvalidEndpoints {
            message: "treatment is not in a declared tier",
        })?;
        let _ = self.tier_closure(treatment, outcome)?;
        let mut pre = Vec::new();
        for tier in self.tiers.iter().take(k) {
            pre.extend(tier.iter().copied());
        }
        let closure = self.tier_closure(treatment, outcome)?;
        Ok([Arc::from(pre), closure])
    }

    /// Materialize the `CoDetermined` background as an ADMG.
    ///
    /// Directed edges run from every earlier-tier node to every later-tier
    /// node. `CoDetermined` tiers get a bidirected clique. Unknown tiers
    /// are refused because an ADMG cannot preserve their circles.
    ///
    /// # Errors
    ///
    /// Schema mismatch or insert failure.
    pub fn to_admg(&self, schema: &CausalSchema) -> Result<Admg, GraphError> {
        if self.within_tier == WithinTier::Unknown {
            return Err(GraphError::InvalidEndpoints {
                message: "Unknown tiers cannot be collapsed to an ADMG; use to_pag or explicit orientation scenarios",
            });
        }
        let n = u32::try_from(schema.len()).map_err(|_| GraphError::TooManyNodes)?;
        let mut g = Admg::with_variables(n);
        for (i, earlier) in self.tiers.iter().enumerate() {
            for later in self.tiers.iter().skip(i + 1) {
                for &a in earlier.iter() {
                    for &b in later.iter() {
                        g.insert_directed(
                            DenseNodeId::from_raw(a.raw()),
                            DenseNodeId::from_raw(b.raw()),
                        )?;
                    }
                }
            }
        }
        if self.within_tier == WithinTier::CoDetermined {
            for tier in self.tiers.iter() {
                for (ia, &a) in tier.iter().enumerate() {
                    for &b in tier.iter().skip(ia + 1) {
                        g.insert_bidirected(
                            DenseNodeId::from_raw(a.raw()),
                            DenseNodeId::from_raw(b.raw()),
                        )?;
                    }
                }
            }
        }
        Ok(g)
    }

    /// Materialize as a PAG: directed between tiers; within-tier circles
    /// when [`WithinTier::Unknown`], bidirected when `CoDetermined`.
    ///
    /// # Errors
    ///
    /// Schema mismatch or insert failure.
    pub fn to_pag(&self, schema: &CausalSchema) -> Result<Pag, GraphError> {
        let n = u32::try_from(schema.len()).map_err(|_| GraphError::TooManyNodes)?;
        let mut g = Pag::with_variables(n);
        for (i, earlier) in self.tiers.iter().enumerate() {
            for later in self.tiers.iter().skip(i + 1) {
                for &a in earlier.iter() {
                    for &b in later.iter() {
                        g.insert_marked(MarkedEdge::directed(
                            DenseNodeId::from_raw(a.raw()),
                            DenseNodeId::from_raw(b.raw()),
                        ))?;
                    }
                }
            }
        }
        for tier in self.tiers.iter() {
            for (ia, &a) in tier.iter().enumerate() {
                for &b in tier.iter().skip(ia + 1) {
                    let edge = match self.within_tier {
                        WithinTier::CoDetermined => MarkedEdge::bidirected(
                            DenseNodeId::from_raw(a.raw()),
                            DenseNodeId::from_raw(b.raw()),
                        ),
                        WithinTier::Unknown => MarkedEdge {
                            a: DenseNodeId::from_raw(a.raw()),
                            b: DenseNodeId::from_raw(b.raw()),
                            at_a: Endpoint::Circle,
                            at_b: Endpoint::Circle,
                            middle: crate::types::MiddleMark::Empty,
                        },
                    };
                    g.insert_marked(edge)?;
                }
            }
        }
        Ok(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::CausalSchemaBuilder;

    fn schema() -> CausalSchema {
        CausalSchemaBuilder::new()
            .continuous("era")
            .finish()
            .continuous("scale")
            .finish()
            .continuous("design")
            .finish()
            .continuous("t")
            .finish()
            .continuous("m")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap()
    }

    #[test]
    fn closure_is_o_p_and_excludes_every_treatment() {
        let s = schema();
        let bg = TieredBackground::from_named(
            &s,
            &[vec!["era"], vec!["scale"], vec!["design", "t"], vec!["m"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        let id = |name: &str| s.id_of(name).unwrap();
        let y = id("y");
        // (label, closure, members, non-members)
        let cases = [
            (
                "single treatment",
                bg.tier_closure(id("t"), y).unwrap(),
                vec!["era", "design"],
                vec!["t", "m"],
            ),
            (
                "joint treatment",
                bg.tier_closure_set(&[id("design"), id("t")], y).unwrap(),
                vec!["era", "scale"],
                vec!["design", "t", "m"],
            ),
        ];
        for (label, set, members, non_members) in cases {
            for name in members {
                assert!(set.iter().any(|&v| v == id(name)), "{label}: {name} is in the closure");
            }
            for name in non_members {
                assert!(!set.iter().any(|&v| v == id(name)), "{label}: {name} is excluded");
            }
        }
    }

    #[test]
    fn unknown_envelope_keeps_two_sets() {
        let s = schema();
        let bg = TieredBackground::from_named(
            &s,
            &[vec!["era", "scale"], vec!["design", "t"], vec!["y"]],
            WithinTier::Unknown,
        )
        .unwrap();
        let [pre, closure] =
            bg.unknown_canonical_sets(s.id_of("t").unwrap(), s.id_of("y").unwrap()).unwrap();
        let id = |name: &str| s.id_of(name).unwrap();
        let sorted = |set: &[VariableId]| {
            let mut v = set.to_vec();
            v.sort_by_key(|x| x.raw());
            v
        };
        // Pretreatment: exactly the tiers before `t`'s tier. Closure: those plus the
        // treatment tier minus `t`.
        assert_eq!(sorted(&pre), sorted(&[id("era"), id("scale")]));
        assert_eq!(sorted(&closure), sorted(&[id("era"), id("scale"), id("design")]));
    }
}

#[cfg(test)]
mod fa7_identity_tests {
    use super::*;
    use antecedent_core::CausalSchemaBuilder;
    #[test]
    fn generated_tier_identities_preserve_partition_and_order() {
        let schema = CausalSchemaBuilder::new()
            .continuous("a")
            .finish()
            .continuous("b")
            .finish()
            .continuous("c")
            .finish()
            .build()
            .unwrap();
        let names = ["a", "b", "c"];
        let mut seen = std::collections::BTreeMap::new();
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let assignment = [a, b, c];
                    if !(0..3).all(|t| {
                        t == 0 || !assignment.contains(&t) || assignment.contains(&(t - 1))
                    }) {
                        continue;
                    }
                    let tiers: Vec<Vec<&str>> = (0..=a.max(b).max(c))
                        .map(|t| (0..3).filter(|&n| assignment[n] == t).map(|n| names[n]).collect())
                        .collect();
                    let encode = |groups: &[Vec<&str>]| {
                        let bg =
                            TieredBackground::from_named(&schema, groups, WithinTier::CoDetermined)
                                .unwrap();
                        let mut writer = CanonicalWriter::new("fa7.generated.tier");
                        bg.encode(&mut writer);
                        writer.finish()
                    };
                    let identity = encode(&tiers);
                    let reversed: Vec<Vec<&str>> =
                        tiers.iter().map(|t| t.iter().rev().copied().collect()).collect();
                    assert_eq!(identity, encode(&reversed), "{assignment:?}");
                    assert!(
                        seen.insert(identity, assignment).is_none(),
                        "distinct ordered partitions collided: {assignment:?}"
                    );
                }
            }
        }
        assert_eq!(seen.len(), 13);
    }

    #[test]
    fn fa7_tiers_preserve_order_and_sort_variables_within_each_tier() {
        let schema = CausalSchemaBuilder::new()
            .continuous("a")
            .finish()
            .continuous("b")
            .finish()
            .continuous("c")
            .finish()
            .build()
            .unwrap();
        let variants = [
            vec![vec!["a", "b"], vec!["c"]],
            vec![vec!["b", "a"], vec!["c"]],
            vec![vec!["c"], vec!["a", "b"]],
            vec![vec!["a", "c"], vec!["b"]],
        ];
        let identities: Vec<_> = variants
            .iter()
            .map(|tiers| {
                let bg =
                    TieredBackground::from_named(&schema, tiers, WithinTier::CoDetermined).unwrap();
                let mut writer = CanonicalWriter::new("fa7.tier");
                bg.encode(&mut writer);
                writer.finish()
            })
            .collect();
        for (i, a) in variants.iter().enumerate() {
            for (j, b) in variants.iter().enumerate() {
                let expected = a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| x.len() == y.len() && x.iter().all(|v| y.contains(v)));
                assert_eq!(identities[i] == identities[j], expected);
            }
        }
        assert!(
            TieredBackground::from_named(
                &schema,
                &[vec!["a", "a"], vec!["b"]],
                WithinTier::CoDetermined
            )
            .is_err()
        );
        assert!(
            TieredBackground::from_named(
                &schema,
                &[vec!["a"], vec!["a"]],
                WithinTier::CoDetermined
            )
            .is_err()
        );
        let unknown =
            TieredBackground::from_named(&schema, &variants[0], WithinTier::Unknown).unwrap();
        let mut writer = CanonicalWriter::new("fa7.tier");
        unknown.encode(&mut writer);
        assert_ne!(identities[0], writer.finish());
    }
}
