//! Tier-closure identification as a fast path over generalized adjustment.
//!
//! Not new identification theory. [`WithinTier::CoDetermined`] certifies the
//! tier-closure set in `O(p)`. [`WithinTier::Unknown`] returns two canonical
//! sets as an envelope and never collapses to one.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
    AssumptionStatus, AverageEffectQuery, CausalQuery, CausalSchema, Diagnostic, DiagnosticKind,
    DiagnosticSeverity, ResponseQuery,
};
use antecedent_expr::CausalExprArena;
use antecedent_graph::{Admg, DenseNodeId, TieredBackground, WithinTier};

use crate::generalized::not_identified;
use crate::joint_response::{joint_adjustment_holds, joint_result, prepare_joint_response};

use crate::error::IdentificationError;
use crate::result::{
    DerivationTrace, IdentificationPerformanceRecord, IdentificationResult, IdentifiedEstimand,
};

/// Named premise: no latent path into the outcome from outside the tier order.
pub const NO_LATENT_TO_OUTCOME: &str = "tiered.no_latent_to_outcome";

/// A specific `CoDetermined` pair has no joint generalized-adjustment set on the
/// known closure ADMG (open back-door, or a drawn treatment↔outcome edge).
pub const TIERED_JOINT_ADJUSTMENT_REFUSE: &str = "no joint generalized back-door set on the CoDetermined closure ADMG; open back-door or a drawn treatment↔outcome edge, or a treatment that causes a closure variable; general ID on the closure ADMG was not attempted, so this refuses the closure route and is not a certificate of non-identification";

/// The single-treatment tier closure fails the generalized back-door check on the
/// supplied ADMG (open back-door, or a drawn treatment↔outcome edge).
pub(crate) const TIERED_ADJUSTMENT_REFUSE: &str = "tier closure is not a generalized back-door set on the CoDetermined ADMG; open back-door or a drawn treatment↔outcome edge; general ID on the supplied ADMG was not attempted, so this refuses the closure route and is not a certificate of non-identification";

/// Unknown-tier joint cells have no single ADMG and no cell-AIPW score table.
pub(crate) const TIERED_JOINT_UNKNOWN_REFUSE: &str = "Unknown-tier joint InterventionResponse has no single ADMG; two canonical scenarios are not a cell-AIPW support";

/// Identify an average effect under a declared tier background.
///
/// `CoDetermined` returns one generalized-adjustment set: the `O(p)` tier
/// closure on the background's own closure ADMG. To certify against a
/// different ADMG (for example one with an extra treatment↔outcome edge), use
/// [`identify_tiered_on`], which runs the generalized back-door check. Unknown
/// returns a two-estimand
/// [`IdentificationResult`] with
/// [`antecedent_core::IdentificationStatus::GraphDependent`]; callers must keep
/// both estimands and never collapse them.
///
/// # Errors
///
/// Missing tier membership, outcome not after treatment, or non-Set levels.
pub fn identify_tiered(
    background: &TieredBackground,
    query: &AverageEffectQuery,
) -> Result<IdentificationResult, IdentificationError> {
    validate_query(query)?;
    match background.within_tier {
        WithinTier::CoDetermined => identify_closure(background, None, query),
        WithinTier::Unknown => identify_tiered_unknown(background, query),
    }
}

/// [`identify_tiered`] checked against an already-materialized ADMG.
///
/// `CoDetermined` certifies the tier closure only when it satisfies the
/// generalized back-door criterion on `admg` (the same check the joint path
/// runs); a drawn treatment↔outcome edge or an open back-door returns
/// [`antecedent_core::IdentificationStatus::NotIdentified`]. Unknown ignores
/// `admg`: two canonical scenarios are not one ADMG.
///
/// # Errors
///
/// Same as [`identify_tiered`], plus unknown variables in `admg`.
pub fn identify_tiered_on(
    background: &TieredBackground,
    admg: &Admg,
    query: &AverageEffectQuery,
) -> Result<IdentificationResult, IdentificationError> {
    validate_query(query)?;
    match background.within_tier {
        WithinTier::CoDetermined => identify_closure(background, Some(admg), query),
        WithinTier::Unknown => identify_tiered_unknown(background, query),
    }
}

/// The query is well formed (distinct treatment and outcome, matching intervention targets,
/// modifiers that are neither).
fn validate_query(query: &AverageEffectQuery) -> Result<(), IdentificationError> {
    query.validate().map_err(|_| IdentificationError::unsupported("invalid average-effect query"))
}

/// Why a declared effect modifier cannot be conditioned on, if one cannot.
///
/// The closure adjusts for tiers up to the treatment's, so a conditional effect given `W`
/// is identified only when `W` is known to be pretreatment: a modifier in a later tier is a
/// descendant of the treatment on every ordering the background allows, and conditioning on
/// it can block a mediated path or open a collider. With unknown within-tier order a modifier
/// in the treatment's own tier may also follow the treatment, so it is refused too.
fn post_treatment_modifier(
    background: &TieredBackground,
    query: &AverageEffectQuery,
    own_tier_counts: bool,
) -> Result<Option<&'static str>, IdentificationError> {
    let Some(treatment_tier) = background.tier_of(query.treatment) else {
        return Ok(None);
    };
    for &modifier in query.effect_modifiers.iter() {
        let tier = background
            .tier_of(modifier)
            .ok_or(IdentificationError::unsupported("effect modifier is not in a declared tier"))?;
        if tier > treatment_tier {
            return Ok(Some(
                "an effect modifier in a later tier than the treatment is post-treatment; the tier closure does not identify an effect conditional on it",
            ));
        }
        if own_tier_counts && tier == treatment_tier {
            return Ok(Some(
                "an effect modifier in the treatment's tier may follow the treatment when within-tier order is unknown; the tier closure does not identify an effect conditional on it",
            ));
        }
    }
    Ok(None)
}

fn modifier_refusal(query: &AverageEffectQuery, reason: &'static str) -> IdentificationResult {
    let mut result = not_identified(CausalQuery::AverageEffect(query.clone()), reason);
    result.required_assumptions = named_no_latent_assumption();
    result.diagnostics.push(no_latent_diagnostic());
    result.diagnostics.push(Diagnostic::new(
        "identify.tiered.modifier",
        DiagnosticKind::Scientific,
        DiagnosticSeverity::Warning,
        reason,
    ));
    result
}

fn identify_tiered_unknown(
    background: &TieredBackground,
    query: &AverageEffectQuery,
) -> Result<IdentificationResult, IdentificationError> {
    let [pre, closure] = background.unknown_canonical_sets(query.treatment, query.outcome)?;
    if let Some(reason) = post_treatment_modifier(background, query, true)? {
        return Ok(modifier_refusal(query, reason));
    }
    let (estimands, arena) = estimands_for_sets(
        query,
        &[
            (pre.as_ref(), "tiered.unknown.pretreatment"),
            (closure.as_ref(), "tiered.unknown.closure"),
        ],
    )?;
    let mut derivation = DerivationTrace::default();
    derivation.push(
        "tiered.unknown.envelope",
        "pretreatment-only and tier-closure estimated as an envelope; never one set",
    );
    let mut result = IdentificationResult::identified(
        CausalQuery::AverageEffect(query.clone()),
        estimands,
        arena,
        derivation,
        named_no_latent_assumption(),
        IdentificationPerformanceRecord { candidates_examined: 2, sets_returned: 2 },
    );
    result.status = antecedent_core::IdentificationStatus::GraphDependent;
    result.diagnostics.push(no_latent_diagnostic());
    result.diagnostics.push(Diagnostic::new("tiered.unknown.canonical_scenarios", DiagnosticKind::Scientific, DiagnosticSeverity::Warning,
        "two declared orientation scenarios only: treatment precedes all same-tier peers, or follows all peers; these are not exhaustive completions or bounds over the unknown graph class"));
    Ok(result)
}

/// Joint `do(T…)` on the [`WithinTier::CoDetermined`] closure ADMG.
///
/// `CoDetermined` is background, not a MAG Markov equivalence class: earlier→later
/// arrows are asserted, same-tier edges are bidirected, and there is no latent
/// path into Y beyond what the tier graph draws. Identification is the `O(p)`
/// treatment-set closure (all non-treatment nodes in tiers `≤` the latest
/// treatment), verified with one generalized-adjustment check per treatment.
/// This is not subset search and does not call the generic candidate enumerator.
/// Unknown tiers refuse: two canonical scenarios are not a single ADMG.
///
/// # Errors
///
/// Unknown within-tier interpretation, invalid query, or graph errors.
pub fn identify_tiered_joint(
    background: &TieredBackground,
    schema: &CausalSchema,
    query: &ResponseQuery,
) -> Result<IdentificationResult, IdentificationError> {
    match background.within_tier {
        WithinTier::Unknown => Err(IdentificationError::unsupported(TIERED_JOINT_UNKNOWN_REFUSE)),
        WithinTier::CoDetermined => {
            let admg = background.to_admg(schema)?;
            identify_joint_closure_on(background, &admg, query)
        }
    }
}

/// Joint ID on an already-materialized `CoDetermined` closure ADMG.
///
/// # Errors
///
/// Unknown within-tier interpretation or invalid query.
pub fn identify_tiered_joint_on(
    background: &TieredBackground,
    admg: &Admg,
    query: &ResponseQuery,
) -> Result<IdentificationResult, IdentificationError> {
    match background.within_tier {
        WithinTier::Unknown => Err(IdentificationError::unsupported(TIERED_JOINT_UNKNOWN_REFUSE)),
        WithinTier::CoDetermined => identify_joint_closure_on(background, admg, query),
    }
}

fn identify_joint_closure_on(
    background: &TieredBackground,
    admg: &Admg,
    query: &ResponseQuery,
) -> Result<IdentificationResult, IdentificationError> {
    let prepared = prepare_joint_response(admg.nodes(), query)?;
    let set = background.tier_closure_set(&prepared.treatments, prepared.outcome)?;
    let z: Vec<DenseNodeId> = set.iter().map(|&v| node_of(admg, v)).collect::<Result<_, _>>()?;
    let holds = joint_adjustment_holds(admg, &prepared.targets, prepared.y, &z, |_, _| true)?;
    if !holds {
        let mut result = not_identified(prepared.query, TIERED_JOINT_ADJUSTMENT_REFUSE);
        result.required_assumptions = named_no_latent_assumption();
        result.derivation.push("tiered.joint.closure_admg", TIERED_JOINT_ADJUSTMENT_REFUSE);
        result.diagnostics.push(no_latent_diagnostic());
        result.diagnostics.push(Diagnostic::new(
            "identify.tiered.joint.adjustment",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            TIERED_JOINT_ADJUSTMENT_REFUSE,
        ));
        result.performance.candidates_examined = prepared.treatments.len() as u64;
        return Ok(result);
    }
    let mut result = joint_result(
        prepared.query,
        admg.nodes(),
        &z,
        &prepared.treatments,
        prepared.outcome,
        prepared.treatments.len() as u64,
    );
    result.required_assumptions = named_no_latent_assumption();
    result.derivation.push(
        "tiered.joint.closure",
        format!(
            "O(p) treatment-set closure |Z|={} certified with one m-separation check per treatment; not subset search",
            set.len()
        ),
    );
    result.derivation.push(
        "tiered.joint.closure_admg",
        "joint ADMG generalized adjustment on the CoDetermined closure (known ancestral ADMG, not a MAG Markov equivalence class)",
    );
    result.diagnostics.push(no_latent_diagnostic());
    Ok(result)
}

fn node_of(
    admg: &Admg,
    variable: antecedent_core::VariableId,
) -> Result<DenseNodeId, IdentificationError> {
    crate::prepared::dense_of_static(admg.nodes(), variable)
}

/// Single-treatment closure. With `admg`, the closure must pass the generalized
/// back-door check on that graph (the same check as the joint path); without
/// one, the graph is the background's own closure ADMG, on which the check
/// holds by construction (every back-door path leaves `T` through an
/// earlier-tier parent or a same-tier spouse, and each such path meets a
/// conditioned non-collider in the closure before it can reach `Y`).
fn identify_closure(
    background: &TieredBackground,
    admg: Option<&Admg>,
    query: &AverageEffectQuery,
) -> Result<IdentificationResult, IdentificationError> {
    let set = background.tier_closure(query.treatment, query.outcome)?;
    if let Some(reason) = post_treatment_modifier(background, query, false)? {
        return Ok(modifier_refusal(query, reason));
    }
    let holds = match admg {
        None => true,
        Some(admg) => {
            let t = node_of(admg, query.treatment)?;
            let y = node_of(admg, query.outcome)?;
            let z = set.iter().map(|&v| node_of(admg, v)).collect::<Result<Vec<_>, _>>()?;
            joint_adjustment_holds(admg, &[t], y, &z, |_, _| true)?
        }
    };
    if !holds {
        let mut result =
            not_identified(CausalQuery::AverageEffect(query.clone()), TIERED_ADJUSTMENT_REFUSE);
        result.required_assumptions = named_no_latent_assumption();
        result.derivation.push("tiered.closure_admg", TIERED_ADJUSTMENT_REFUSE);
        result.diagnostics.push(no_latent_diagnostic());
        result.diagnostics.push(Diagnostic::new(
            "identify.tiered.adjustment",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            TIERED_ADJUSTMENT_REFUSE,
        ));
        return Ok(result);
    }
    let (estimand, arena) = estimand_for_set(query, &set, "generalized.adjustment")?;
    let mut derivation = DerivationTrace::default();
    derivation.push(
        "tiered.closure",
        if admg.is_some() {
            format!(
                "O(p) tier-closure |Z|={} certified as generalized.adjustment by one \
                 generalized back-door check on the supplied ADMG",
                set.len()
            )
        } else {
            format!(
                "O(p) tier-closure |Z|={} certified as generalized.adjustment on the \
                 background's own closure ADMG",
                set.len()
            )
        },
    );
    let mut result = IdentificationResult::identified(
        CausalQuery::AverageEffect(query.clone()),
        vec![estimand],
        arena,
        derivation,
        named_no_latent_assumption(),
        IdentificationPerformanceRecord { candidates_examined: 1, sets_returned: 1 },
    );
    result.diagnostics.push(no_latent_diagnostic());
    Ok(result)
}

fn estimand_for_set(
    query: &AverageEffectQuery,
    set: &[antecedent_core::VariableId],
    method: &'static str,
) -> Result<(IdentifiedEstimand, CausalExprArena), IdentificationError> {
    let (estimands, arena) = estimands_for_sets(query, &[(set, method)])?;
    Ok((estimands.into_iter().next().expect("one set"), arena))
}

fn estimands_for_sets(
    query: &AverageEffectQuery,
    sets: &[(&[antecedent_core::VariableId], &'static str)],
) -> Result<(Vec<IdentifiedEstimand>, CausalExprArena), IdentificationError> {
    let active = crate::intervention_support::require_set_value(&query.active, "tiered")?;
    let control = crate::intervention_support::require_set_value(&query.control, "tiered")?;
    let mut arena = CausalExprArena::new();
    let mut estimands = Vec::with_capacity(sets.len());
    for (set, method) in sets {
        let functional = arena.backdoor_ate(
            query.treatment,
            query.outcome,
            set,
            active.clone(),
            control.clone(),
        );
        estimands.push(IdentifiedEstimand::backdoor(*method, Arc::from(set.to_vec()), functional));
    }
    Ok((estimands, arena))
}

fn named_no_latent_assumption() -> AssumptionSet {
    let mut set = AssumptionSet::new();
    set.push(AssumptionRecord {
        assumption: Assumption::Custom {
            id: Arc::from(NO_LATENT_TO_OUTCOME),
            description: Arc::from(
                "no latent path into the outcome from outside the declared tier order",
            ),
        },
        source: AssumptionSource::AlgorithmDefault { algorithm: Arc::from("tiered.closure") },
        scope: AssumptionScope::Identification,
        status: AssumptionStatus::Declared,
    });
    set.push(crate::assumptions::causal_markov("tiered.closure"));
    set
}

fn no_latent_diagnostic() -> Diagnostic {
    Diagnostic::new(
        NO_LATENT_TO_OUTCOME,
        DiagnosticKind::Scientific,
        DiagnosticSeverity::Info,
        "tier-closure identification assumes no latent path to the outcome; \
         attach an E-value on the estimate",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generalized::GeneralizedAdjustmentIdentifier;
    use antecedent_core::{
        CausalSchemaBuilder, IdentificationStatus, Intervention, ResponseFunctional, Value,
        VariableId,
    };
    use antecedent_graph::WithinTier;

    /// `CoDetermined` facet tier: earlier confounder, bidirected clique, outcome.
    /// `n` is the node count (`z` + `t1` + `t2` + co-facets + `y`).
    fn facet_width_joint(n: u32) -> (antecedent_core::CausalSchema, TieredBackground) {
        assert!(n >= 4);
        let mut b = CausalSchemaBuilder::new();
        b = b.continuous("z").finish();
        b = b.continuous("t1").finish();
        b = b.continuous("t2").finish();
        let mut treatment_tier = vec!["t1".to_string(), "t2".to_string()];
        for i in 0..(n - 4) {
            let name = format!("f{i}");
            b = b.continuous(name.clone()).finish();
            treatment_tier.push(name);
        }
        b = b.continuous("y").finish();
        let schema = b.build().unwrap();
        let tier_refs: Vec<&str> = treatment_tier.iter().map(String::as_str).collect();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["z"], tier_refs, vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        (schema, background)
    }

    fn assert_joint_width_identified(n: u32, elapsed_ok: impl Fn(std::time::Duration) -> bool) {
        let (schema, background) = facet_width_joint(n);
        let query = joint_query(&schema, "t1", "t2", "y");
        let expected = background
            .tier_closure_set(
                &[schema.id_of("t1").unwrap(), schema.id_of("t2").unwrap()],
                schema.id_of("y").unwrap(),
            )
            .unwrap();
        assert_eq!(expected.len(), n as usize - 3, "Z = closure minus treatments");
        assert!(expected.iter().any(|&v| v == schema.id_of("z").unwrap()));
        assert!(!expected.iter().any(|&v| v == schema.id_of("t1").unwrap()));
        assert!(!expected.iter().any(|&v| v == schema.id_of("t2").unwrap()));
        let started = std::time::Instant::now();
        let id = identify_tiered_joint(&background, &schema, &query).unwrap();
        let elapsed = started.elapsed();
        assert!(elapsed_ok(elapsed), "{n}-node joint closure took {elapsed:?}");
        assert_eq!(id.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(id.estimands[0].adjustment_set.as_ref(), expected.as_ref());
        assert_eq!(id.performance.candidates_examined, 2);
        assert!(id.required_assumptions.entries.iter().any(|a| matches!(
            &a.assumption,
            Assumption::Custom { id, .. } if id.as_ref() == NO_LATENT_TO_OUTCOME
        )));
        assert!(id.diagnostics.iter().any(|d| d.code.as_ref() == NO_LATENT_TO_OUTCOME));
    }

    fn joint_query(
        schema: &antecedent_core::CausalSchema,
        t1: &str,
        t2: &str,
        y: &str,
    ) -> ResponseQuery {
        ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: schema.id_of(y).unwrap(),
            interventions: Arc::from([
                Intervention::set(schema.id_of(t1).unwrap(), Value::f64(1.0)),
                Intervention::set(schema.id_of(t2).unwrap(), Value::f64(1.0)),
            ]),
        })
    }

    fn bg() -> (antecedent_core::CausalSchema, TieredBackground) {
        let schema = CausalSchemaBuilder::new()
            .continuous("era")
            .finish()
            .continuous("t")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let bg = TieredBackground::from_named(
            &schema,
            &[vec!["era"], vec!["t"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        (schema, bg)
    }

    #[test]
    fn site_unknown_tiers_are_graph_dependent_never_identified() {
        let schema = CausalSchemaBuilder::new()
            .continuous("era")
            .finish()
            .continuous("peer")
            .finish()
            .continuous("t")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["era"], vec!["peer", "t"], vec!["y"]],
            WithinTier::Unknown,
        )
        .unwrap();
        let q =
            AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
        let id = identify_tiered_unknown(&background, &q).unwrap();
        // Two declared orientation scenarios are an envelope, not one identified set: the
        // status is graph-dependent, never stronger, whatever the per-scenario sets are.
        assert_eq!(id.status, IdentificationStatus::GraphDependent);
        assert_ne!(id.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(id.estimands.len(), 2);
        assert_eq!(identify_tiered(&background, &q).unwrap().status, id.status);
        assert!(
            IdentificationStatus::GraphDependent.strength_rank()
                < IdentificationStatus::IdentifiedUnderPriorRestrictions.strength_rank()
        );
        // A modifier in the treatment's own tier is not an identified envelope.
        let refused = identify_tiered_unknown(
            &background,
            &q.clone().with_effect_modifiers([schema.id_of("peer").unwrap()]),
        )
        .unwrap();
        assert_eq!(refused.status, IdentificationStatus::NotIdentified);
        assert!(refused.status.strength_rank() < id.status.strength_rank());
        assert!(refused.estimands.is_empty());
        assert!(
            id.diagnostics.iter().any(|d| d.code.as_ref() == "tiered.unknown.canonical_scenarios")
        );
    }

    #[test]
    fn codetermined_certifies_closure() {
        let (schema, background) = bg();
        let q =
            AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
        let id = identify_tiered(&background, &q).unwrap();
        assert_eq!(id.estimands.len(), 1);
        assert_eq!(id.estimands[0].adjustment_set.as_ref(), &[schema.id_of("era").unwrap()]);
        assert!(id.required_assumptions.entries.iter().any(|a| matches!(
            &a.assumption,
            Assumption::Custom { id, .. } if id.as_ref() == NO_LATENT_TO_OUTCOME
        )));
    }

    #[test]
    fn closure_is_checked_against_the_supplied_admg() {
        let (schema, background) = bg();
        let q =
            AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
        let mut admg = background.to_admg(&schema).unwrap();
        let on_closure = identify_tiered_on(&background, &admg, &q).unwrap();
        assert_eq!(on_closure.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(
            on_closure.estimands[0].adjustment_set,
            identify_tiered(&background, &q).unwrap().estimands[0].adjustment_set
        );
        let t = DenseNodeId::from_raw(schema.id_of("t").unwrap().raw());
        let y = DenseNodeId::from_raw(schema.id_of("y").unwrap().raw());
        admg.insert_bidirected(t, y).unwrap();
        let refused = identify_tiered_on(&background, &admg, &q).unwrap();
        assert_eq!(refused.status, IdentificationStatus::NotIdentified);
        assert!(refused.estimands.is_empty());
        assert!(refused.diagnostics.iter().any(|d| {
            d.code.as_ref() == "identify.tiered.adjustment" && d.kind == DiagnosticKind::Scientific
        }));
    }

    /// The unchecked `identify_tiered` shortcut relies on the closure passing the
    /// back-door check on its own closure ADMG; verify that with same-tier
    /// spouses on both sides of the treatment tier.
    #[test]
    fn closure_passes_the_backdoor_check_on_its_own_admg() {
        let schema = CausalSchemaBuilder::new()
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
            .unwrap();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["era", "scale"], vec!["design", "t"], vec!["m", "y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        let admg = background.to_admg(&schema).unwrap();
        for (t, y) in [("t", "y"), ("t", "m"), ("design", "y"), ("era", "y")] {
            let q =
                AverageEffectQuery::binary_ate(schema.id_of(t).unwrap(), schema.id_of(y).unwrap());
            let checked = identify_tiered_on(&background, &admg, &q).unwrap();
            let shortcut = identify_tiered(&background, &q).unwrap();
            assert_eq!(
                checked.status,
                IdentificationStatus::NonparametricallyIdentified,
                "{t}->{y}"
            );
            assert_eq!(checked.estimands[0].adjustment_set, shortcut.estimands[0].adjustment_set);
        }
    }

    #[test]
    fn unknown_keeps_two_sets() {
        let schema = CausalSchemaBuilder::new()
            .continuous("era")
            .finish()
            .continuous("scale")
            .finish()
            .continuous("design")
            .finish()
            .continuous("t")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["era", "scale"], vec!["design", "t"], vec!["y"]],
            WithinTier::Unknown,
        )
        .unwrap();
        let q =
            AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
        let id = identify_tiered(&background, &q).unwrap();
        assert_eq!(id.estimands.len(), 2);
        assert_ne!(id.estimands[0].adjustment_set, id.estimands[1].adjustment_set);
        assert_eq!(id.status, antecedent_core::IdentificationStatus::GraphDependent);
        let _ = VariableId::from_raw(0);
    }

    #[test]
    fn closure_is_linear_in_p() {
        let n = 200u32;
        let mut b = CausalSchemaBuilder::new();
        let mut names = Vec::new();
        for i in 0..n {
            let name = format!("v{i}");
            b = b.continuous(name.clone()).finish();
            names.push(name);
        }
        let schema = b.build().unwrap();
        let mut tiers = Vec::new();
        let chunk = 10usize;
        for c in names.chunks(chunk) {
            tiers.push(c.iter().map(String::as_str).collect::<Vec<_>>());
        }
        let background =
            TieredBackground::from_named(&schema, &tiers, WithinTier::CoDetermined).unwrap();
        let t = schema.id_of(&names[50]).unwrap();
        let y = schema.id_of(&names[n as usize - 1]).unwrap();
        let q = AverageEffectQuery::binary_ate(t, y);
        let started = std::time::Instant::now();
        let id = identify_tiered(&background, &q).unwrap();
        assert!(
            started.elapsed().as_millis() < 200,
            "200-node tier ID took {:?}",
            started.elapsed()
        );
        assert!(!id.estimands[0].adjustment_set.is_empty());
    }

    #[test]
    fn identification_p667_under_one_second() {
        let n = 667u32;
        let mut b = CausalSchemaBuilder::new();
        let mut names = Vec::new();
        for i in 0..n {
            let name = format!("v{i}");
            b = b.continuous(name.clone()).finish();
            names.push(name);
        }
        let schema = b.build().unwrap();
        let mut tiers = Vec::new();
        for c in names.chunks(7) {
            tiers.push(c.iter().map(String::as_str).collect::<Vec<_>>());
        }
        let background =
            TieredBackground::from_named(&schema, &tiers, WithinTier::CoDetermined).unwrap();
        let t = schema.id_of(&names[80]).unwrap();
        let y = schema.id_of(&names[n as usize - 1]).unwrap();
        let q = AverageEffectQuery::binary_ate(t, y);
        let started = std::time::Instant::now();
        let id = identify_tiered(&background, &q).unwrap();
        assert!(
            started.elapsed().as_secs_f64() < 1.0,
            "p=667 tier ID took {:?}",
            started.elapsed()
        );
        assert!(!id.estimands[0].adjustment_set.is_empty());
    }

    #[test]
    fn joint_closure_growth_stays_cubic_in_p() {
        // The facet clique carries C(p-2, 2) bidirected edges, and the joint
        // closure measures roughly cubic in p (unoptimized: ~230 ms at p=200,
        // ~8.1 s at p=667). An absolute bound measures the machine, not the
        // algorithm, and fails under parallel test load; bound the growth
        // instead. Compare paired runs and take the median ratio: independent
        // minima can come from different load regimes, while the median resists
        // a few interrupted pairs. Alternate their order to limit drift bias.
        // Doubling p costs ~8x when cubic; 12x leaves headroom and still rejects
        // a quartic regression (16x).
        assert_joint_width_identified(100, |_| true);
        assert_joint_width_identified(200, |_| true);
        let (small_schema, small_bg) = facet_width_joint(100);
        let small_query = joint_query(&small_schema, "t1", "t2", "y");
        let (large_schema, large_bg) = facet_width_joint(200);
        let large_query = joint_query(&large_schema, "t1", "t2", "y");
        let time = |bg: &TieredBackground, schema: &CausalSchema, query: &ResponseQuery| {
            let started = std::time::Instant::now();
            identify_tiered_joint(bg, schema, query).unwrap();
            started.elapsed()
        };
        let mut ratios = Vec::with_capacity(9);
        for round in 0..9 {
            let (small, large) = if round % 2 == 0 {
                (
                    time(&small_bg, &small_schema, &small_query),
                    time(&large_bg, &large_schema, &large_query),
                )
            } else {
                let large = time(&large_bg, &large_schema, &large_query);
                let small = time(&small_bg, &small_schema, &small_query);
                (small, large)
            };
            ratios.push(large.as_secs_f64() / small.as_secs_f64().max(1e-6));
        }
        ratios.sort_by(f64::total_cmp);
        let growth = ratios[ratios.len() / 2];
        assert!(
            growth < 12.0,
            "p 100 -> 200 median growth was {growth:.1}x (paired ratios: {ratios:?})"
        );
        let large = time(&large_bg, &large_schema, &large_query);
        assert!(large.as_secs() < 10, "200-node joint closure took {large:?}");
    }

    #[test]
    fn single_treatment_closure_examines_one_candidate_at_scale() {
        // (node count, tier width, treatment index): the closure is certified directly, as
        // exactly one candidate set equal to the tier closure, never by enumeration.
        for (n, width, treatment_index) in [(200u32, 10usize, 50usize), (667, 7, 80)] {
            let mut b = CausalSchemaBuilder::new();
            let mut names = Vec::new();
            for i in 0..n {
                let name = format!("v{i}");
                b = b.continuous(name.clone()).finish();
                names.push(name);
            }
            let schema = b.build().unwrap();
            let mut tiers = Vec::new();
            for c in names.chunks(width) {
                tiers.push(c.iter().map(String::as_str).collect::<Vec<_>>());
            }
            let background =
                TieredBackground::from_named(&schema, &tiers, WithinTier::CoDetermined).unwrap();
            let t = schema.id_of(&names[treatment_index]).unwrap();
            let y = schema.id_of(&names[n as usize - 1]).unwrap();
            let q = AverageEffectQuery::binary_ate(t, y);
            let id = identify_tiered(&background, &q).unwrap();
            let expected = background.tier_closure(t, y).unwrap();
            assert!(!id.estimands[0].adjustment_set.is_empty(), "p={n}");
            assert_eq!(id.estimands[0].adjustment_set.as_ref(), expected.as_ref(), "p={n}");
            assert_eq!(id.performance.candidates_examined, 1, "p={n}");
            assert_eq!(id.performance.sets_returned, 1, "p={n}");
        }
    }

    #[test]
    fn joint_identification_p667_examines_two_candidates() {
        // The p=667 facet clique (~221k bidirected edges). The bound is the work
        // done, not the clock: the helper asserts the closure set has exactly
        // p - 3 members, that the joint search examined exactly two candidate
        // sets, and that the adjustment set equals the tier closure. A search
        // that slid into enumeration would examine more than two.
        assert_joint_width_identified(667, |_| true);
    }

    #[test]
    fn same_tier_pair_is_joint_admg_adjustment() {
        let schema = CausalSchemaBuilder::new()
            .continuous("z")
            .finish()
            .continuous("t1")
            .finish()
            .continuous("t2")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        let admg = background.to_admg(&schema).unwrap();
        let t1 = antecedent_graph::DenseNodeId::from_raw(schema.id_of("t1").unwrap().raw());
        let t2 = antecedent_graph::DenseNodeId::from_raw(schema.id_of("t2").unwrap().raw());
        let mut descendants = antecedent_graph::BitSet::default();
        let mut ws = antecedent_graph::GraphWorkspace::default();
        admg.descendants_of(&[t1], &mut descendants, &mut ws);
        assert!(!descendants.contains(t2), "walking ↔ as a directed path would put t2 in De(t1)");
        let id =
            identify_tiered_joint(&background, &schema, &joint_query(&schema, "t1", "t2", "y"))
                .unwrap();
        assert_eq!(id.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(id.estimands[0].adjustment_set.as_ref(), &[schema.id_of("z").unwrap()]);
        assert!(!id.estimands[0].adjustment_set.iter().any(|&v| v == schema.id_of("t2").unwrap()));
        assert!(id.derivation.steps.iter().any(|s| s.rule.as_ref() == "tiered.joint.closure_admg"));
        assert!(id.derivation.steps.iter().any(|s| s.rule.as_ref() == "tiered.joint.closure"));
        assert!(id.required_assumptions.entries.iter().any(|a| matches!(
            &a.assumption,
            Assumption::Custom { id, .. } if id.as_ref() == NO_LATENT_TO_OUTCOME
        )));
        assert!(id.diagnostics.iter().any(|d| d.code.as_ref() == NO_LATENT_TO_OUTCOME));
        let direct = GeneralizedAdjustmentIdentifier::new()
            .identify_joint_admg_response(&admg, &joint_query(&schema, "t1", "t2", "y"))
            .unwrap();
        assert_eq!(direct.estimands[0].adjustment_set, id.estimands[0].adjustment_set);
    }

    #[test]
    fn treatment_sibling_and_cross_tier_pairs_also_identify() {
        let sibling_schema = CausalSchemaBuilder::new()
            .continuous("z")
            .finish()
            .continuous("t")
            .finish()
            .continuous("u")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let sibling = TieredBackground::from_named(
            &sibling_schema,
            &[vec!["z"], vec!["t", "u"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        let sibling_id = identify_tiered_joint(
            &sibling,
            &sibling_schema,
            &joint_query(&sibling_schema, "t", "u", "y"),
        )
        .unwrap();
        assert_eq!(sibling_id.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(
            sibling_id.estimands[0].adjustment_set.as_ref(),
            &[sibling_schema.id_of("z").unwrap()]
        );

        let cross_schema = CausalSchemaBuilder::new()
            .continuous("z")
            .finish()
            .continuous("t1")
            .finish()
            .continuous("t2")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let cross = TieredBackground::from_named(
            &cross_schema,
            &[vec!["z"], vec!["t1"], vec!["t2"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        let cross_id = identify_tiered_joint(
            &cross,
            &cross_schema,
            &joint_query(&cross_schema, "t1", "t2", "y"),
        )
        .unwrap();
        assert_eq!(cross_id.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(
            cross_id.estimands[0].adjustment_set.as_ref(),
            &[cross_schema.id_of("z").unwrap()]
        );
    }

    #[test]
    fn unknown_joint_has_no_single_admg() {
        let schema = CausalSchemaBuilder::new()
            .continuous("z")
            .finish()
            .continuous("t1")
            .finish()
            .continuous("t2")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
            WithinTier::Unknown,
        )
        .unwrap();
        let err =
            identify_tiered_joint(&background, &schema, &joint_query(&schema, "t1", "t2", "y"))
                .unwrap_err();
        assert!(err.to_string().contains("no single ADMG"));
    }

    /// 20 same-tier co-facets plus an earlier confounder: generic subset search
    /// caps at 16 candidates; the O(p) closure shortcut must still identify.
    const JOINT_COFACETS: usize = 20;

    fn many_cofacet_joint() -> (antecedent_core::CausalSchema, TieredBackground, Vec<String>) {
        let mut b = CausalSchemaBuilder::new();
        b = b.continuous("z").finish();
        b = b.continuous("t1").finish();
        b = b.continuous("t2").finish();
        let mut facets = Vec::new();
        for i in 0..JOINT_COFACETS {
            let name = format!("f{i}");
            b = b.continuous(name.clone()).finish();
            facets.push(name);
        }
        b = b.continuous("y").finish();
        let schema = b.build().unwrap();
        let mut treatment_tier = vec!["t1", "t2"];
        treatment_tier.extend(facets.iter().map(String::as_str));
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["z"], treatment_tier, vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        (schema, background, facets)
    }

    #[test]
    fn many_cofacets_use_closure_shortcut_not_subset_search() {
        let (schema, background, facets) = many_cofacet_joint();
        let expected = background
            .tier_closure_set(
                &[schema.id_of("t1").unwrap(), schema.id_of("t2").unwrap()],
                schema.id_of("y").unwrap(),
            )
            .unwrap();
        assert_eq!(
            expected.len(),
            1 + JOINT_COFACETS,
            "Z = earlier confounder + {JOINT_COFACETS} co-facets"
        );
        assert!(expected.iter().any(|&v| v == schema.id_of("z").unwrap()));
        for name in &facets {
            assert!(expected.iter().any(|&v| v == schema.id_of(name).unwrap()), "{name}");
        }

        let admg = background.to_admg(&schema).unwrap();
        let query = joint_query(&schema, "t1", "t2", "y");
        // The generic search's maximal set is z + every co-facet. Declare a 16-candidate ceiling so
        // this fixture overflows it; the default (no ceiling) is covered by the default-limit tests.
        let generic = GeneralizedAdjustmentIdentifier {
            config: crate::generalized::GeneralizedAdjustmentConfig {
                max_candidates: 16,
                ..Default::default()
            },
        }
        .identify_joint_admg_response(&admg, &query)
        .unwrap();
        assert_eq!(
            generic.status,
            IdentificationStatus::NonparametricallyIdentified,
            "the ceiling skips the search for a smaller set, not the decision: {:?}",
            generic.diagnostics
        );
        let mut generic_set = generic.estimands[0].adjustment_set.to_vec();
        generic_set.sort_unstable();
        let mut expected_set = expected.to_vec();
        expected_set.sort_unstable();
        assert_eq!(generic_set, expected_set, "the certified maximal set is the tier closure");
        assert!(
            generic.diagnostics.iter().any(|d| {
                d.kind == DiagnosticKind::Execution
                    && d.code.as_ref() == crate::JOINT_SEARCH_BOUNDED_DIAGNOSTIC_CODE
            }),
            "the unfinished search is execution, not a third status: {:?}",
            generic.diagnostics
        );

        let started = std::time::Instant::now();
        let id = identify_tiered_joint(&background, &schema, &query).unwrap();
        assert!(
            started.elapsed().as_millis() < 200,
            "O(p) joint closure took {:?}",
            started.elapsed()
        );
        assert_eq!(id.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(id.estimands[0].adjustment_set.as_ref(), expected.as_ref());
        assert_eq!(id.performance.candidates_examined, 2);
        assert!(id.derivation.steps.iter().any(|s| s.rule.as_ref() == "tiered.joint.closure"));
        assert!(id.required_assumptions.entries.iter().any(|a| matches!(
            &a.assumption,
            Assumption::Custom { id, .. } if id.as_ref() == NO_LATENT_TO_OUTCOME
        )));
        assert!(id.diagnostics.iter().any(|d| d.code.as_ref() == NO_LATENT_TO_OUTCOME));
        assert!(!id.diagnostics.iter().any(|d| {
            d.code.as_ref() == crate::generalized::CAPPED_COMPLETION_DIAGNOSTIC_CODE
                || d.kind == DiagnosticKind::Scientific
                    && d.code.as_ref() == "identify.tiered.joint.adjustment"
        }));
    }

    /// The closure set is named by variable; the ADMG's node order is its own. On a graph
    /// whose nodes are stored `y, t2, t1, z` the variable `z` sits at dense index 3, so
    /// reading its id as a dense index would test `y` instead and refuse.
    #[test]
    fn joint_closure_on_a_reordered_admg_maps_variables_to_nodes() {
        let schema = CausalSchemaBuilder::new()
            .continuous("z")
            .finish()
            .continuous("t1")
            .finish()
            .continuous("t2")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        let ordered = background.to_admg(&schema).unwrap();
        let variable_at = |i: usize| match ordered.nodes()[i] {
            antecedent_graph::NodeRef::Static(v) => v,
            _ => unreachable!("Admg holds only static nodes"),
        };
        let mut reordered = Admg::empty();
        for name in ["y", "t2", "t1", "z"] {
            let variable = schema.id_of(name).unwrap();
            reordered.add_node(antecedent_graph::NodeRef::Static(variable)).unwrap();
        }
        for i in 0..ordered.node_count() {
            let from = node_of(&reordered, variable_at(i)).unwrap();
            for &child in ordered.children(DenseNodeId::from_index(i)) {
                let to = node_of(&reordered, variable_at(child.as_usize())).unwrap();
                reordered.insert_directed(from, to).unwrap();
            }
        }
        let query = joint_query(&schema, "t1", "t2", "y");
        let id = identify_tiered_joint_on(&background, &reordered, &query).unwrap();
        assert_eq!(id.status, IdentificationStatus::NonparametricallyIdentified);
        assert_eq!(id.estimands[0].adjustment_set.as_ref(), &[schema.id_of("z").unwrap()]);
        let in_order = identify_tiered_joint_on(&background, &ordered, &query).unwrap();
        assert_eq!(in_order.estimands[0].adjustment_set, id.estimands[0].adjustment_set);
    }

    #[test]
    fn drawn_treatment_outcome_on_closure_admg_is_scientific() {
        let schema = CausalSchemaBuilder::new()
            .continuous("z")
            .finish()
            .continuous("t1")
            .finish()
            .continuous("t2")
            .finish()
            .continuous("y")
            .finish()
            .build()
            .unwrap();
        let background = TieredBackground::from_named(
            &schema,
            &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
            WithinTier::CoDetermined,
        )
        .unwrap();
        let mut admg = background.to_admg(&schema).unwrap();
        let t1 = DenseNodeId::from_raw(schema.id_of("t1").unwrap().raw());
        let y = DenseNodeId::from_raw(schema.id_of("y").unwrap().raw());
        admg.insert_bidirected(t1, y).unwrap();
        let set = background
            .tier_closure_set(
                &[schema.id_of("t1").unwrap(), schema.id_of("t2").unwrap()],
                schema.id_of("y").unwrap(),
            )
            .unwrap();
        let z: Vec<_> = set.iter().map(|v| DenseNodeId::from_raw(v.raw())).collect();
        let prepared =
            prepare_joint_response(admg.nodes(), &joint_query(&schema, "t1", "t2", "y")).unwrap();
        assert!(
            !joint_adjustment_holds(&admg, &prepared.targets, prepared.y, &z, |_, _| true).unwrap(),
            "drawn T↔Y must fail the closure check"
        );
        let id = GeneralizedAdjustmentIdentifier::new()
            .identify_joint_admg_response(&admg, &joint_query(&schema, "t1", "t2", "y"))
            .unwrap();
        assert_eq!(id.status, IdentificationStatus::NotIdentified);
        assert!(id.diagnostics.iter().any(|d| d.kind == DiagnosticKind::Scientific));
        assert!(
            !id.diagnostics.iter().any(|d| {
                d.code.as_ref() == crate::generalized::CAPPED_COMPLETION_DIAGNOSTIC_CODE
            })
        );
    }
}
