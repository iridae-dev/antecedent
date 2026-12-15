//! Identification envelopes over graph classes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::result::{IdentificationResult, IdentificationStatus, IdentifiedEstimand};

/// Whether a case with this status contributes to an envelope's identified
/// mass.
///
/// The single owner of that list. [`IdentificationEnvelope::from_cases`] splits
/// `identified_weight` from `unidentified_weight` by exactly this predicate, so
/// any other reading of "which completion mass is identified" — a class
/// mixture, a diagnostic, a published mass — must ask here rather than restate
/// the arms, or it contradicts the envelope it was built from.
///
/// It is deliberately wider than "which cases may be estimated": a completion
/// identified only under prior restrictions carries identified mass and its
/// assumptions, but no frequentist arm estimates it, so its mass lands in the
/// unevaluable bucket rather than the unidentified one.
#[must_use]
pub const fn carries_identified_mass(status: IdentificationStatus) -> bool {
    matches!(
        status,
        IdentificationStatus::NonparametricallyIdentified
            | IdentificationStatus::PartiallyIdentified
            | IdentificationStatus::IdentifiedUnderParametricRestrictions
            | IdentificationStatus::IdentifiedUnderPriorRestrictions
    )
}

/// Probability mass on `[0, 1]` (not necessarily normalized across fields alone).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbabilityMass(pub f64);

impl ProbabilityMass {
    /// Zero mass.
    #[must_use]
    pub const fn zero() -> Self {
        Self(0.0)
    }
}

/// Critical graph feature blocking identification or driving case splits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphFeature {
    /// Feature tag.
    pub kind: Arc<str>,
    /// Detail.
    pub detail: Arc<str>,
}

/// One case in an identification envelope.
#[derive(Clone, Debug)]
pub struct GraphIdentificationCase<G> {
    /// Graph (or completion) for this case.
    pub graph: G,
    /// Identification result on this graph.
    pub result: IdentificationResult,
    /// Weight / probability mass of this case.
    pub weight: ProbabilityMass,
}

/// Ensemble / equivalence-class identification result .
///
/// Unidentified mass is preserved explicitly .
#[derive(Clone, Debug)]
pub struct IdentificationEnvelope<G> {
    /// Estimand shared by identified cases with positive finite weight, if any.
    pub invariant: Option<IdentifiedEstimand>,
    /// Per-graph cases (bounded by caller / sampler).
    pub cases: Vec<GraphIdentificationCase<G>>,
    /// Total identified weight.
    pub identified_weight: ProbabilityMass,
    /// Total unidentified weight (must not be dropped).
    pub unidentified_weight: ProbabilityMass,
    /// Features that drive splits or non-ID.
    pub critical_graph_features: Vec<GraphFeature>,
    /// Aggregate status.
    pub status: IdentificationStatus,
    /// Count of cases whose search was truncated before it could determine identifiability
    /// (e.g. a MAG-completion enumeration cap exceeded, see
    /// [`crate::generalized::CAPPED_COMPLETION_DIAGNOSTIC_CODE`]), as opposed to a case whose
    /// search completed and proved non-identifiability. Truncated cases still contribute to
    /// `unidentified_weight` like any other unidentified case (unidentified mass is never
    /// dropped) — this counter exists so a caller can tell the two apart instead of silently
    /// treating "we could not tell" the same as "we proved it's impossible".
    pub truncated_completions: usize,
}

fn retain_shared_estimands(
    candidates: &mut Option<Vec<(IdentifiedEstimand, Option<String>)>>,
    result: &IdentificationResult,
    invariant_conflict: &mut bool,
    functionals_differ: &mut bool,
) {
    let case_candidates: Vec<_> =
        result.estimands.iter().map(|est| (est, functional_form(result, est))).collect();
    if let Some(common) = candidates {
        let role_match = common
            .iter()
            .any(|(prev, _)| case_candidates.iter().any(|(est, _)| roles_agree(prev, est)));
        common.retain(|(prev, prev_form)| {
            case_candidates.iter().any(|(est, form)| roles_agree(prev, est) && prev_form == form)
        });
        if common.is_empty() {
            *invariant_conflict = true;
            *functionals_differ |= role_match;
        }
    } else {
        *candidates =
            Some(case_candidates.into_iter().map(|(est, form)| (est.clone(), form)).collect());
    }
}

impl<G> IdentificationEnvelope<G> {
    /// Build an envelope from weighted cases, preserving unidentified mass.
    #[must_use]
    pub fn from_cases(cases: Vec<GraphIdentificationCase<G>>) -> Self {
        let mut identified = 0.0;
        let mut unidentified = 0.0;
        let mut all_id = true;
        let mut any_parametric = false;
        let mut any_prior_restricted = false;
        let mut any_partial = false;
        let mut incompatible_mass = false;
        let mut candidates: Option<Vec<(IdentifiedEstimand, Option<String>)>> = None;
        let mut invariant_conflict = false;
        let mut functionals_differ = false;
        for c in &cases {
            let weight = c.weight.0;
            // A negative or non-finite weight is not probability mass. Counting it
            // as identified, or letting it cancel unidentified mass, would raise
            // the aggregate above the cases that have a real weight.
            if !weight.is_finite() || weight < 0.0 {
                incompatible_mass = true;
                all_id = false;
                continue;
            }
            if weight == 0.0 {
                continue;
            }
            // `carries_identified_mass` is the list; this is the split it owns.
            if carries_identified_mass(c.result.status) {
                any_parametric |= matches!(
                    c.result.status,
                    IdentificationStatus::IdentifiedUnderParametricRestrictions
                );
                any_prior_restricted |= matches!(
                    c.result.status,
                    IdentificationStatus::IdentifiedUnderPriorRestrictions
                );
                any_partial |= matches!(c.result.status, IdentificationStatus::PartiallyIdentified);
                identified += weight;
                if !c.result.estimands.is_empty() {
                    retain_shared_estimands(
                        &mut candidates,
                        &c.result,
                        &mut invariant_conflict,
                        &mut functionals_differ,
                    );
                }
            } else {
                all_id = false;
                unidentified += weight;
            }
        }
        let overflow = !(identified + unidentified).is_finite();
        let status = if identified == 0.0 {
            IdentificationStatus::NotIdentified
        } else if incompatible_mass || overflow {
            IdentificationStatus::GraphDependent
        } else if all_id && !invariant_conflict {
            if any_partial {
                IdentificationStatus::PartiallyIdentified
            } else if any_prior_restricted {
                IdentificationStatus::IdentifiedUnderPriorRestrictions
            } else if any_parametric {
                IdentificationStatus::IdentifiedUnderParametricRestrictions
            } else {
                IdentificationStatus::NonparametricallyIdentified
            }
        } else if unidentified > 0.0 {
            IdentificationStatus::GraphDependent
        } else {
            IdentificationStatus::PartiallyIdentified
        };
        let invariant = if invariant_conflict {
            None
        } else {
            candidates.and_then(|common| common.into_iter().next().map(|(est, _)| est))
        };
        let mut critical_graph_features =
            collect_critical_features(&cases, identified, unidentified, incompatible_mass);
        if overflow {
            critical_graph_features.push(GraphFeature {
                kind: Arc::from("weight_overflow"),
                detail: Arc::from("total case weight exceeds the finite range"),
            });
        }
        if functionals_differ {
            critical_graph_features.push(GraphFeature {
                kind: Arc::from("completion_functionals_differ"),
                detail: Arc::from(
                    "identified cases share their estimand roles but yield different functionals; no single estimand holds across the class",
                ),
            });
        }
        let truncated_completions = cases.iter().filter(|c| case_truncated(c)).count();
        Self {
            invariant,
            cases,
            identified_weight: ProbabilityMass(identified),
            unidentified_weight: ProbabilityMass(unidentified),
            critical_graph_features,
            status,
            truncated_completions,
        }
    }

    /// Weight of cases whose search was truncated before it could determine
    /// identifiability. This mass is counted in [`Self::unidentified_weight`]
    /// like any other unidentified case; a caller that must separate "could
    /// not tell" from "proved impossible" subtracts it.
    #[must_use]
    pub fn truncated_weight(&self) -> f64 {
        self.cases
            .iter()
            .filter(|case| case_truncated(case))
            .map(|case| case.weight.0)
            .filter(|w| w.is_finite() && *w > 0.0)
            .sum()
    }

    /// Merge additional critical features (e.g. source-PAG circle marks) without duplicates.
    pub fn push_features(&mut self, extra: impl IntoIterator<Item = GraphFeature>) {
        for f in extra {
            if !self
                .critical_graph_features
                .iter()
                .any(|e| e.kind == f.kind && e.detail == f.detail)
            {
                self.critical_graph_features.push(f);
            }
        }
    }
}

/// Whether this case's search was truncated before it could decide.
fn case_truncated<G>(case: &GraphIdentificationCase<G>) -> bool {
    !carries_identified_mass(case.result.status) && search_truncated(&case.result)
}

/// Whether an identification search stopped at a budget (a completion or
/// history cap) before it could decide, rather than completing.
///
/// A truncated `NotIdentified` is not a proof of non-identification.
#[must_use]
pub fn search_truncated(result: &crate::IdentificationResult) -> bool {
    result.diagnostics.iter().any(|d| {
        d.code.as_ref() == crate::generalized::CAPPED_COMPLETION_DIAGNOSTIC_CODE
            || d.code.as_ref().ends_with(".search_bounded")
            || d.code.as_ref() == crate::temporal_mag::HISTORY_CAPPED
    })
}

/// Canonical text of a case's functional, the only form comparable across cases:
/// `functional` `ExprIds` live in per-case arenas. `None` for an estimand that carries no
/// expression in its arena (role-only estimands).
fn functional_form(result: &IdentificationResult, estimand: &IdentifiedEstimand) -> Option<String> {
    ((estimand.functional.raw() as usize) < result.arena.len())
        .then(|| result.arena.pretty(estimand.functional))
}

/// Class-wide invariant estimands must agree on the functional roles, not just the method
/// tag. Roles do not settle it: a general-ID estimand has none, so [`functional_form`] is
/// compared as well.
fn roles_agree(a: &IdentifiedEstimand, b: &IdentifiedEstimand) -> bool {
    a.method == b.method
        && a.adjustment_set == b.adjustment_set
        && a.instruments == b.instruments
        && a.mediators == b.mediators
        && a.rd_design == b.rd_design
}

fn collect_critical_features<G>(
    cases: &[GraphIdentificationCase<G>],
    identified: f64,
    unidentified: f64,
    incompatible_mass: bool,
) -> Vec<GraphFeature> {
    let mut features = Vec::new();
    let mut seen = std::collections::BTreeSet::<(Arc<str>, Arc<str>)>::new();
    let mut push = |kind: &str, detail: String| {
        let kind: Arc<str> = Arc::from(kind);
        let detail: Arc<str> = Arc::from(detail);
        if seen.insert((Arc::clone(&kind), Arc::clone(&detail))) {
            features.push(GraphFeature { kind, detail });
        }
    };

    if unidentified > 0.0 {
        push("unidentified_mass", format!("unidentified_weight={unidentified}"));
    }
    if incompatible_mass {
        push("invalid_weight", "negative or non-finite case weights were excluded".into());
    }
    if identified > 0.0 && unidentified > 0.0 {
        push(
            "graph_dependent",
            "identified and unidentified completions both have positive mass".into(),
        );
    }

    let mut unidentified_cases = 0u64;
    for c in cases {
        match c.result.status {
            IdentificationStatus::NotIdentified | IdentificationStatus::GraphDependent => {
                unidentified_cases += 1;
                for step in &c.result.derivation.steps {
                    if step.rule.as_ref().contains("not")
                        || step.detail.as_ref().contains("not a MAG")
                        || step.detail.as_ref().contains("no qualifying")
                        || step.detail.as_ref().contains("exceeds")
                    {
                        push("completion_block", step.detail.as_ref().to_string());
                    }
                }
                for d in &c.result.diagnostics {
                    push("diagnostic", format!("{}: {}", d.code, d.message));
                }
            }
            _ => {}
        }
    }
    if unidentified_cases > 0 {
        push(
            "unidentified_completions",
            format!("{unidentified_cases} completion(s) not identified"),
        );
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::result::{DerivationTrace, IdentificationPerformanceRecord};
    use antecedent_core::{AssumptionSet, AverageEffectQuery, CausalQuery, VariableId};
    use antecedent_expr::CausalExprArena;

    fn dummy_result(status: IdentificationStatus) -> IdentificationResult {
        IdentificationResult {
            status,
            query: CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(
                VariableId::from_raw(0),
                VariableId::from_raw(1),
            )),
            estimands: Vec::new(),
            arena: CausalExprArena::new(),
            derivation: DerivationTrace::default(),
            required_assumptions: AssumptionSet::default(),
            diagnostics: Vec::new(),
            performance: IdentificationPerformanceRecord::default(),
            hedge: None,
            estimand_claims: Vec::new(),
            temporal_leases: Vec::new(),
        }
    }

    #[test]
    fn bounded_search_on_identified_case_does_not_consume_unidentified_mass() {
        let mut identified = dummy_result(IdentificationStatus::NonparametricallyIdentified);
        identified.diagnostics.push(antecedent_core::Diagnostic::new(
            crate::generalized::MAG_SEARCH_BOUNDED_DIAGNOSTIC_CODE,
            antecedent_core::DiagnosticKind::Execution,
            antecedent_core::DiagnosticSeverity::Warning,
            "a valid adjustment set was found but not minimized",
        ));
        assert!(search_truncated(&identified));
        let env = IdentificationEnvelope::from_cases(vec![
            GraphIdentificationCase {
                graph: 0u32,
                result: identified,
                weight: ProbabilityMass(0.5),
            },
            GraphIdentificationCase {
                graph: 1u32,
                result: dummy_result(IdentificationStatus::NotIdentified),
                weight: ProbabilityMass(0.5),
            },
        ]);
        assert_eq!(env.truncated_completions, 0);
        assert_eq!(env.truncated_weight().partial_cmp(&0.0), Some(std::cmp::Ordering::Equal));
        assert_eq!(env.unidentified_weight.0.to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn preserves_unidentified_mass() {
        let cases = vec![
            GraphIdentificationCase {
                graph: 0u32,
                result: dummy_result(IdentificationStatus::NonparametricallyIdentified),
                weight: ProbabilityMass(0.4),
            },
            GraphIdentificationCase {
                graph: 1u32,
                result: dummy_result(IdentificationStatus::NotIdentified),
                weight: ProbabilityMass(0.6),
            },
        ];
        let env = IdentificationEnvelope::from_cases(cases);
        assert!((env.identified_weight.0 - 0.4).abs() < 1e-12);
        assert!((env.unidentified_weight.0 - 0.6).abs() < 1e-12);
        assert_eq!(env.status, IdentificationStatus::GraphDependent);
        assert!(
            env.critical_graph_features.iter().any(|f| f.kind.as_ref() == "unidentified_mass"),
            "features={:?}",
            env.critical_graph_features
        );
    }

    // An envelope with no capped case truncates exactly zero weight, not
    // approximately zero: the sum runs over an empty set.
    #[test]
    fn truncated_weight_separates_capped_search_from_proved_non_identification() {
        let mut capped = dummy_result(IdentificationStatus::NotIdentified);
        capped.diagnostics.push(antecedent_core::Diagnostic::new(
            crate::generalized::CAPPED_COMPLETION_DIAGNOSTIC_CODE,
            antecedent_core::DiagnosticKind::Execution,
            antecedent_core::DiagnosticSeverity::Warning,
            "completion enumeration exceeded its budget",
        ));
        let env = IdentificationEnvelope::from_cases(vec![
            GraphIdentificationCase {
                graph: 0u32,
                result: dummy_result(IdentificationStatus::NonparametricallyIdentified),
                weight: ProbabilityMass(0.25),
            },
            GraphIdentificationCase {
                graph: 1u32,
                result: dummy_result(IdentificationStatus::NotIdentified),
                weight: ProbabilityMass(0.5),
            },
            GraphIdentificationCase { graph: 2u32, result: capped, weight: ProbabilityMass(0.25) },
        ]);
        assert_eq!(env.truncated_completions, 1);
        assert!((env.truncated_weight() - 0.25).abs() < 1e-12);
        assert!((env.unidentified_weight.0 - 0.75).abs() < 1e-12, "capped mass is not dropped");
        let complete = IdentificationEnvelope::from_cases(vec![GraphIdentificationCase {
            graph: 0u32,
            result: dummy_result(IdentificationStatus::NotIdentified),
            weight: ProbabilityMass(1.0),
        }]);
        assert_eq!(complete.truncated_weight().partial_cmp(&0.0), Some(std::cmp::Ordering::Equal));
    }

    /// A general-ID estimand has no adjustment set, instruments or mediators: its functional
    /// is all that distinguishes it. Two completions that are both identified by general ID
    /// through different functionals share no class-wide estimand.
    #[test]
    fn invariant_intersects_all_case_estimands_in_original_order() {
        let case = |adjustments: &[u32]| {
            let mut result = dummy_result(IdentificationStatus::NonparametricallyIdentified);
            for &id in adjustments {
                let z = [VariableId::from_raw(id)];
                let functional = result.arena.backdoor_mean(
                    VariableId::from_raw(0),
                    VariableId::from_raw(1),
                    &z,
                    antecedent_core::Value::f64(1.0),
                );
                result.estimands.push(IdentifiedEstimand::backdoor(
                    "backdoor.adjustment",
                    Arc::from(z),
                    functional,
                ));
            }
            result
        };
        let envelope = |left: &[u32], right: &[u32]| {
            IdentificationEnvelope::from_cases(vec![
                GraphIdentificationCase {
                    graph: 0u32,
                    result: case(left),
                    weight: ProbabilityMass(0.5),
                },
                GraphIdentificationCase {
                    graph: 1u32,
                    result: case(right),
                    weight: ProbabilityMass(0.5),
                },
            ])
        };
        let shared = envelope(&[2, 3], &[3]);
        assert_eq!(shared.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(shared.invariant.unwrap().adjustment_set.as_ref(), &[VariableId::from_raw(3)]);
        let ordered = envelope(&[3, 2], &[2, 3]);
        assert_eq!(ordered.invariant.unwrap().adjustment_set.as_ref(), &[VariableId::from_raw(3)]);
        let disjoint = envelope(&[2], &[3]);
        assert!(disjoint.invariant.is_none());
        assert_eq!(disjoint.status, IdentificationStatus::PartiallyIdentified);
        assert!((disjoint.identified_weight.0 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn general_id_cases_with_different_functionals_have_no_invariant() {
        let (t, y, z) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
        let case = |adjust: &[VariableId]| {
            let mut result = dummy_result(IdentificationStatus::NonparametricallyIdentified);
            let functional =
                result.arena.backdoor_mean(t, y, adjust, antecedent_core::Value::f64(1.0));
            result.estimands = vec![IdentifiedEstimand::new(
                Arc::from("general.id"),
                Arc::from([]),
                Arc::from([]),
                Arc::from([]),
                functional,
                None,
            )];
            result
        };
        let envelope = |a: &[VariableId], b: &[VariableId]| {
            IdentificationEnvelope::from_cases(vec![
                GraphIdentificationCase {
                    graph: 0u32,
                    result: case(a),
                    weight: ProbabilityMass(0.5),
                },
                GraphIdentificationCase {
                    graph: 1u32,
                    result: case(b),
                    weight: ProbabilityMass(0.5),
                },
            ])
        };

        let same = envelope(&[z], &[z]);
        assert_eq!(same.status, IdentificationStatus::NonparametricallyIdentified);
        assert!(same.invariant.is_some());

        let different = envelope(&[z], &[]);
        assert!(different.invariant.is_none());
        assert_eq!(different.status, IdentificationStatus::PartiallyIdentified);
        assert!((different.identified_weight.0 - 1.0).abs() < 1e-12, "both cases stay identified");
        assert!(
            different
                .critical_graph_features
                .iter()
                .any(|f| f.kind.as_ref() == "completion_functionals_differ"),
            "{:?}",
            different.critical_graph_features
        );
    }

    #[test]
    fn invariant_intersects_case_estimands_and_vanishes_when_functionals_differ() {
        // Invariant intersects all case estimands in their original order.
        {
            let case = |adjustments: &[u32]| {
                let mut result = dummy_result(IdentificationStatus::NonparametricallyIdentified);
                for &id in adjustments {
                    let z = [VariableId::from_raw(id)];
                    let functional = result.arena.backdoor_mean(
                        VariableId::from_raw(0),
                        VariableId::from_raw(1),
                        &z,
                        antecedent_core::Value::f64(1.0),
                    );
                    result.estimands.push(IdentifiedEstimand::backdoor(
                        "backdoor.adjustment",
                        Arc::from(z),
                        functional,
                    ));
                }
                result
            };
            let envelope = |left: &[u32], right: &[u32]| {
                IdentificationEnvelope::from_cases(vec![
                    GraphIdentificationCase {
                        graph: 0u32,
                        result: case(left),
                        weight: ProbabilityMass(0.5),
                    },
                    GraphIdentificationCase {
                        graph: 1u32,
                        result: case(right),
                        weight: ProbabilityMass(0.5),
                    },
                ])
            };
            let shared = envelope(&[2, 3], &[3]);
            assert_eq!(shared.status, IdentificationStatus::NonparametricallyIdentified);
            assert_eq!(
                shared.invariant.unwrap().adjustment_set.as_ref(),
                &[VariableId::from_raw(3)]
            );
            let ordered = envelope(&[3, 2], &[2, 3]);
            assert_eq!(
                ordered.invariant.unwrap().adjustment_set.as_ref(),
                &[VariableId::from_raw(3)]
            );
            let disjoint = envelope(&[2], &[3]);
            assert!(disjoint.invariant.is_none());
            assert_eq!(disjoint.status, IdentificationStatus::PartiallyIdentified);
            assert!((disjoint.identified_weight.0 - 1.0).abs() < 1e-12);
        }
        // A general-ID estimand has no adjustment set, instruments or mediators: its functional
        // is all that distinguishes it. Two completions identified by general ID through
        // different functionals share no class-wide estimand.
        {
            let (t, y, z) =
                (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
            let case = |adjust: &[VariableId]| {
                let mut result = dummy_result(IdentificationStatus::NonparametricallyIdentified);
                let functional =
                    result.arena.backdoor_mean(t, y, adjust, antecedent_core::Value::f64(1.0));
                result.estimands = vec![IdentifiedEstimand::new(
                    Arc::from("general.id"),
                    Arc::from([]),
                    Arc::from([]),
                    Arc::from([]),
                    functional,
                    None,
                )];
                result
            };
            let envelope = |a: &[VariableId], b: &[VariableId]| {
                IdentificationEnvelope::from_cases(vec![
                    GraphIdentificationCase {
                        graph: 0u32,
                        result: case(a),
                        weight: ProbabilityMass(0.5),
                    },
                    GraphIdentificationCase {
                        graph: 1u32,
                        result: case(b),
                        weight: ProbabilityMass(0.5),
                    },
                ])
            };

            let same = envelope(&[z], &[z]);
            assert_eq!(same.status, IdentificationStatus::NonparametricallyIdentified);
            assert!(same.invariant.is_some());

            let different = envelope(&[z], &[]);
            assert!(different.invariant.is_none());
            assert_eq!(different.status, IdentificationStatus::PartiallyIdentified);
            assert!(
                (different.identified_weight.0 - 1.0).abs() < 1e-12,
                "both cases stay identified"
            );
            assert!(
                different
                    .critical_graph_features
                    .iter()
                    .any(|f| f.kind.as_ref() == "completion_functionals_differ"),
                "{:?}",
                different.critical_graph_features
            );
        }
    }

    #[test]
    fn finite_cases_with_overflowing_total_cannot_certify_identification() {
        let cases = [0, 1].map(|graph| GraphIdentificationCase {
            graph,
            result: dummy_result(IdentificationStatus::NonparametricallyIdentified),
            weight: ProbabilityMass(f64::MAX),
        });
        let env = IdentificationEnvelope::from_cases(cases.into());
        assert_eq!(env.status, IdentificationStatus::GraphDependent);
        assert!(env.critical_graph_features.iter().any(|f| f.kind.as_ref() == "weight_overflow"));
    }

    #[test]
    fn only_positive_finite_weights_contribute_to_standing_and_truncated_mass() {
        use IdentificationStatus::{NonparametricallyIdentified, NotIdentified};
        let case = |status, weight| {
            let mut result = dummy_result(status);
            if status == NotIdentified {
                result.diagnostics.push(antecedent_core::Diagnostic::new(
                    crate::generalized::CAPPED_COMPLETION_DIAGNOSTIC_CODE,
                    antecedent_core::DiagnosticKind::Execution,
                    antecedent_core::DiagnosticSeverity::Warning,
                    "completion limit",
                ));
            }
            GraphIdentificationCase { graph: (), result, weight: ProbabilityMass(weight) }
        };
        for zero in [0.0, -0.0] {
            let empty =
                IdentificationEnvelope::from_cases(vec![case(NonparametricallyIdentified, zero)]);
            assert_eq!(empty.status, NotIdentified);
            let mixed = IdentificationEnvelope::from_cases(vec![
                case(NonparametricallyIdentified, 1.0),
                case(NotIdentified, zero),
            ]);
            assert_eq!(mixed.status, NonparametricallyIdentified);
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let env = IdentificationEnvelope::from_cases(vec![
                case(NonparametricallyIdentified, 1.0),
                case(NotIdentified, bad),
            ]);
            assert_eq!(env.status, IdentificationStatus::GraphDependent);
            let has =
                |kind: &str| env.critical_graph_features.iter().any(|f| f.kind.as_ref() == kind);
            assert!(has("invalid_weight"));
            assert!(!has("graph_dependent"));
            assert_eq!(env.truncated_completions, 1);
            let capped = IdentificationEnvelope::from_cases(vec![
                case(NotIdentified, bad),
                case(NotIdentified, 0.25),
            ]);
            assert_eq!(capped.truncated_weight().to_bits(), 0.25_f64.to_bits());
            assert_eq!(capped.unidentified_weight.0.to_bits(), capped.truncated_weight().to_bits());
        }
    }

    #[test]
    fn aggregate_status_never_upgrades_restricted_identification() {
        let parametric = vec![GraphIdentificationCase {
            graph: 0u32,
            result: dummy_result(IdentificationStatus::IdentifiedUnderParametricRestrictions),
            weight: ProbabilityMass(1.0),
        }];
        assert_eq!(
            IdentificationEnvelope::from_cases(parametric).status,
            IdentificationStatus::IdentifiedUnderParametricRestrictions
        );

        let prior_restricted = vec![GraphIdentificationCase {
            graph: 0u32,
            result: dummy_result(IdentificationStatus::IdentifiedUnderPriorRestrictions),
            weight: ProbabilityMass(1.0),
        }];
        assert_eq!(
            IdentificationEnvelope::from_cases(prior_restricted).status,
            IdentificationStatus::IdentifiedUnderPriorRestrictions
        );

        let partial = vec![GraphIdentificationCase {
            graph: 0u32,
            result: dummy_result(IdentificationStatus::PartiallyIdentified),
            weight: ProbabilityMass(1.0),
        }];
        assert_eq!(
            IdentificationEnvelope::from_cases(partial).status,
            IdentificationStatus::PartiallyIdentified
        );
    }

    #[test]
    fn aggregate_status_follows_the_weakest_positive_mass_and_refuses_bad_weights() {
        let case = |status, weight| GraphIdentificationCase {
            graph: 0u32,
            result: dummy_result(status),
            weight: ProbabilityMass(weight),
        };
        let rank = |status, weight| {
            IdentificationEnvelope::from_cases(vec![case(status, weight)]).status.strength_rank()
        };
        // A single positive-mass case keeps its own rank. It is not promoted.
        for status in [
            IdentificationStatus::NonparametricallyIdentified,
            IdentificationStatus::IdentifiedUnderParametricRestrictions,
            IdentificationStatus::IdentifiedUnderPriorRestrictions,
            IdentificationStatus::PartiallyIdentified,
            IdentificationStatus::NotIdentified,
        ] {
            assert_eq!(rank(status, 0.5), status.strength_rank(), "{status:?}");
        }
        // A nonparametric case beside a parametric one does not restore the nonparametric rank.
        let mixed = IdentificationEnvelope::from_cases(vec![
            case(IdentificationStatus::NonparametricallyIdentified, 0.25),
            case(IdentificationStatus::IdentifiedUnderParametricRestrictions, 0.75),
        ]);
        assert_eq!(mixed.status, IdentificationStatus::IdentifiedUnderParametricRestrictions);
        assert!(
            mixed.status.strength_rank()
                <= IdentificationStatus::IdentifiedUnderParametricRestrictions.strength_rank()
        );
        // Positive scale leaves the decision; crossing from no unidentified mass to some changes it.
        let scale = |factor: f64| {
            IdentificationEnvelope::from_cases(vec![
                case(IdentificationStatus::NonparametricallyIdentified, 0.5 * factor),
                case(IdentificationStatus::NotIdentified, 0.5 * factor),
            ])
            .status
        };
        assert_eq!(scale(1.0), IdentificationStatus::GraphDependent);
        assert_eq!(scale(4.0), scale(1.0));
        let no_unidentified = IdentificationEnvelope::from_cases(vec![case(
            IdentificationStatus::NonparametricallyIdentified,
            1.0,
        )]);
        assert_eq!(no_unidentified.status, IdentificationStatus::NonparametricallyIdentified);
        assert_ne!(scale(1.0), no_unidentified.status);
        // Empty input establishes nothing.
        assert_eq!(
            IdentificationEnvelope::<u32>::from_cases(vec![]).status,
            IdentificationStatus::NotIdentified
        );
        // A negative weight cannot cancel unidentified mass or certify identification.
        let negative = IdentificationEnvelope::from_cases(vec![
            case(IdentificationStatus::NonparametricallyIdentified, 1.0),
            case(IdentificationStatus::NotIdentified, -0.5),
        ]);
        assert_ne!(negative.status, IdentificationStatus::NonparametricallyIdentified);
        assert!(
            negative.status.strength_rank()
                < IdentificationStatus::PartiallyIdentified.strength_rank()
        );
        let only_negative = IdentificationEnvelope::from_cases(vec![case(
            IdentificationStatus::NonparametricallyIdentified,
            -1.0,
        )]);
        assert_eq!(only_negative.status, IdentificationStatus::NotIdentified);
        assert_eq!(only_negative.identified_weight.0.to_bits(), 0.0_f64.to_bits());
    }
}
