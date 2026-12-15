//! Identity sites of the scientific-target encodings (`assurance/identity/identity_sites.toml`,
//! `core.scientific_target.*`), checked with the category laws of
//! [`crate::identity_site_laws`] over the fixtures of the scientific-target tests.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::identity_site_laws::{digest, multiset_law, ordered_law, set_law, set_law_restricted};
use crate::scientific_target::{HistoryIndexedTargetLaw, StructuralAction};

/// Conditioning is a set (sorted and deduplicated by `Conditioning::on`); the world binding
/// writes the stored, sorted list.
#[test]
fn site_conditioning_on_and_world_binding() {
    set_law(&[vid(5), vid(6), vid(7)], |items| {
        Some(
            static_contrast(TargetPopulation::AllObserved, Conditioning::on(items.iter().copied()))
                .identity(),
        )
    });
}

/// The world binding writes the conditioning in its stored order, which `Conditioning::on`
/// makes ascending: a reordering of the declaration never reaches the bytes.
#[test]
fn site_world_binding_conditioning() {
    let declared = [vid(7), vid(5), vid(6)];
    // `Conditioning::on` sorts and drops repeats before `WorldBinding::encode` writes
    // the stored list, so the encoded conditioning is a set of variable ids.
    let admitted = |items: &[VariableId]| {
        Some(digest(&binding(
            TargetPopulation::AllObserved,
            Conditioning::on(items.iter().copied()),
        )))
    };
    assert!(admitted(&declared).is_some(), "the base binding is admitted");
    set_law(&declared, admitted);
    let base = binding(TargetPopulation::AllObserved, Conditioning::on(declared));
    assert_eq!(base.conditioning().variables(), &[vid(5), vid(6), vid(7)]);
    // The writer also records population, unit and outcome. Dropping any of them
    // would leave these digests equal.
    assert_ne!(
        digest(&base),
        digest(&binding(TargetPopulation::Treated, Conditioning::on(declared)))
    );
    assert_ne!(
        digest(&base),
        digest(&binding_with(
            TargetPopulation::AllObserved,
            "visit",
            vid(1),
            "1",
            Conditioning::on(declared),
        ))
    );
    assert_ne!(
        digest(&base),
        digest(&binding_with(
            TargetPopulation::AllObserved,
            "subject",
            vid(4),
            "1",
            Conditioning::on(declared),
        ))
    );
    assert!(matches!(
        WorldBinding::new(
            TargetPopulation::AllObserved,
            ObservationUnit::new("subject").unwrap(),
            OutcomeQuantity::mean(vid(1), QuantityUnits::dimensionless()).unwrap(),
            Conditioning::on([vid(1)]),
        ),
        Err(ScientificTargetError::ConditioningIncludesOutcome)
    ));
}

fn arms(mediators: &[VariableId]) -> Option<MediationArms> {
    MediationArms::new(
        vid(0),
        mediators.iter().copied(),
        set_level(vid(0), 0.0),
        set_level(vid(0), 1.0),
        MediationComponent::Total,
    )
    .ok()
}

#[test]
fn site_mediation_arms_mediators() {
    set_law(&[vid(5), vid(6), vid(7)], |items| {
        let target = MediationTarget::new(
            binding(TargetPopulation::AllObserved, Conditioning::unconditional()),
            TimeFrame::static_decision(),
            None,
            arms(items)?,
            [],
        )
        .ok()?;
        Some(digest(&target))
    });
}

#[test]
fn site_mediation_target_premises() {
    let premises = [
        CrossWorldPremise::Composition,
        CrossWorldPremise::CrossWorldIndependence,
        CrossWorldPremise::PathSpecificNested,
    ];
    set_law(&premises, |items| {
        let target = MediationTarget::new(
            binding(TargetPopulation::AllObserved, Conditioning::unconditional()),
            TimeFrame::static_decision(),
            None,
            arms(&[vid(2)])?,
            items.iter().copied(),
        )
        .ok()?;
        Some(digest(&target))
    });
}

#[test]
fn site_model_assumptions_records() {
    let records = [
        record(Assumption::CausalMarkov, AssumptionScope::Global, AssumptionStatus::Declared),
        record(Assumption::Positivity, AssumptionScope::Global, AssumptionStatus::Declared),
        record(
            Assumption::Custom { id: Arc::from("x"), description: Arc::from("a") },
            AssumptionScope::Global,
            AssumptionStatus::Declared,
        ),
    ];
    set_law(&records, |items| Some(with_records(items.to_vec()).identity()));
}

/// The scope of an assumption over variables is a set: the encoding sorts and deduplicates.
#[test]
fn site_assumption_scope_variables() {
    set_law(&[vid(5), vid(6), vid(7)], |items| {
        Some(digest(&AssumptionScope::Variables { variables: Arc::from(items) }))
    });
}

/// `WorldCollection::new` sorts worlds by id and refuses a repeated id; the encoding digests
/// each world's content (ids and reference flags dropped) as a multiset.
#[test]
fn site_world_collection() {
    let worlds =
        [static_world(0, true, 0.0), static_world(1, false, 1.0), static_world(2, false, 2.0)];
    set_law(&worlds, |items| WorldCollection::new(items.to_vec()).ok().map(|c| digest(&c)));
    // Two worlds with the same content under different ids are two worlds of the multiset.
    let pair = WorldCollection::new([static_world(0, true, 0.0), static_world(1, false, 1.0)]);
    let triple = WorldCollection::new([
        static_world(0, true, 0.0),
        static_world(1, false, 1.0),
        static_world(2, false, 1.0),
    ]);
    assert_ne!(digest(&pair.unwrap()), digest(&triple.unwrap()));
    multiset_law(&[1.0, 2.0, 3.0], |levels| {
        let worlds: Vec<InterventionWorld> = levels
            .iter()
            .enumerate()
            .map(|(index, &level)| static_world(u32::try_from(index).unwrap(), index == 0, level))
            .collect();
        WorldCollection::new(worlds).ok().map(|c| digest(&c))
    });
}

fn world_of(action: WorldAction) -> Option<[u8; 32]> {
    world_in(action, TimeFrame::static_decision())
}

/// A structural action is read at the equilibrium of a feedback model, not at a static
/// decision time.
fn world_in(action: WorldAction, time: TimeFrame) -> Option<[u8; 32]> {
    let world = InterventionWorld::new(
        world_id(0),
        action,
        true,
        binding(TargetPopulation::AllObserved, Conditioning::unconditional()),
        time,
    )
    .ok()?;
    WorldCollection::new([world]).ok().map(|c| digest(&c))
}

/// Simultaneous interventions are a set: sorted by target variable, a repeated variable refused.
#[test]
fn site_canonical_interventions() {
    let interventions = [set_level(vid(0), 1.0), set_level(vid(2), 0.0), set_level(vid(3), 1.0)];
    set_law(&interventions, |items| world_of(WorldAction::at_decision(items.to_vec()).ok()?));
}

/// Structural actions are a set: sorted by variable and kind, a conflicting repeat refused.
#[test]
fn site_canonical_structural() {
    let actions = [
        StructuralAction::hard_clamp(vid(0), 1.0).unwrap(),
        StructuralAction::additive_shock(vid(2), 0.5).unwrap(),
        StructuralAction::additive_shock(vid(3), -0.5).unwrap(),
    ];
    set_law(&actions, |items| {
        world_in(WorldAction::structural(items.to_vec()).ok()?, TimeFrame::equilibrium())
    });
}

fn linear_contrast(terms: &[(ScientificWorldId, f64)]) -> Option<InterventionContrast> {
    let worlds = WorldCollection::new([
        static_world(0, true, 0.0),
        static_world(1, false, 1.0),
        static_world(2, false, 2.0),
    ])
    .ok()?;
    InterventionContrast::linear(worlds, terms.iter().copied(), world_id(0)).ok()
}

/// Linear terms are a set keyed by world (a repeated world is refused); the encoding writes
/// a per-term digest multiset.
#[test]
fn site_intervention_contrast_linear_terms() {
    let terms = [(world_id(0), -1.0), (world_id(1), 0.5), (world_id(2), 0.5)];
    set_law_restricted(&terms, |items| linear_contrast(items).map(|c| digest(&c)));
    let other = [(world_id(0), -1.0), (world_id(1), 0.25), (world_id(2), 0.75)];
    assert_ne!(
        digest(&linear_contrast(&terms).unwrap()),
        digest(&linear_contrast(&other).unwrap())
    );
}

/// Experiments are a set keyed by history (sorted, a repeated history refused); coordinates
/// are ordered (each history's levels align with them).
#[test]
fn site_history_indexed_target_law() {
    let experiments = [(vec![0_u32, 0], 0.25), (vec![0, 1], 0.25), (vec![1, 0], 0.5)];
    set_law_restricted(&experiments, |items| {
        HistoryIndexedTargetLaw::new("snapshot", [vid(0), vid(1)], items.to_vec())
            .ok()
            .map(|law| digest(&law))
    });
    let other = [(vec![0_u32, 0], 0.5), (vec![0, 1], 0.25), (vec![1, 0], 0.25)];
    let build = |xs: &[(Vec<u32>, f64)]| {
        HistoryIndexedTargetLaw::new("snapshot", [vid(0), vid(1)], xs.to_vec()).unwrap()
    };
    assert_ne!(digest(&build(&experiments)), digest(&build(&other)));
    ordered_law(&[vid(0), vid(1)], |coordinates| {
        HistoryIndexedTargetLaw::new("snapshot", coordinates.iter().copied(), experiments.to_vec())
            .ok()
            .map(|law| digest(&law))
    });
}

#[test]
fn site_structural_action_parameters_and_variant_roles() {
    use crate::identity_site_laws::injective;
    ordered_law(&[1.0, 2.0, 3.0], |parameters| {
        Some(digest(&StructuralAction::replace_mechanism(vid(0), "family", parameters).ok()?))
    });
    let family = [
        StructuralAction::hard_clamp(vid(0), 1.0).unwrap(),
        StructuralAction::additive_shock(vid(0), 1.0).unwrap(),
        StructuralAction::initial_state(vid(0), "family", 1.0).unwrap(),
        StructuralAction::replace_mechanism(vid(0), "family", &[1.0]).unwrap(),
        StructuralAction::replace_mechanism(vid(0), "other", &[1.0]).unwrap(),
        StructuralAction::replace_mechanism(vid(1), "family", &[1.0]).unwrap(),
    ];
    injective(&family, Clone::clone, |action| Some(digest(action)));
    assert_eq!(
        digest(&StructuralAction::hard_clamp(vid(0), -0.0).unwrap()),
        digest(&StructuralAction::hard_clamp(vid(0), 0.0).unwrap())
    );
}

#[test]
fn site_world_action_direct_canonical_sets_and_roles() {
    let actions = [
        StructuralAction::hard_clamp(vid(0), 1.0).unwrap(),
        StructuralAction::additive_shock(vid(1), 2.0).unwrap(),
        StructuralAction::additive_shock(vid(2), 3.0).unwrap(),
    ];
    set_law(&actions, |items| {
        WorldAction::structural(items.to_vec()).ok().map(|action| digest(&action))
    });
    let interventions = [set_level(vid(0), 1.0), set_level(vid(1), 2.0), set_level(vid(2), 3.0)];
    set_law(&interventions, |items| {
        WorldAction::at_decision(items.to_vec()).ok().map(|action| digest(&action))
    });
    let intervention = set_level(vid(0), 1.0);
    let simultaneous = WorldAction::at_decision([intervention.clone()]).unwrap();
    let pulse = WorldAction::schedule(intervention.clone(), TemporalPolicy::pulse(0)).unwrap();
    let sustained = WorldAction::schedule(intervention, TemporalPolicy::sustained(0, 0)).unwrap();
    assert_ne!(digest(&simultaneous), digest(&pulse));
    assert_ne!(digest(&pulse), digest(&sustained));
    assert!(WorldAction::structural([actions[0].clone(), actions[0].clone()]).is_err());
}

#[test]
fn site_dose_time_surface_grid_alignment_and_admission() {
    use crate::identity_site_laws::injective;
    let cases = [(1_u32, 2_u32), (1, 3), (2, 2), (2, 3)];
    let make = |(high, later): &(u32, u32)| {
        let shared = binding(TargetPopulation::AllObserved, Conditioning::unconditional());
        let law = InitialLaw::named("origin").unwrap();
        let mut built = Vec::new();
        for (di, level) in [0.0, f64::from(*high)].into_iter().enumerate() {
            for (hi, horizon) in [1, *later].into_iter().enumerate() {
                let id = world_id(u32::try_from(di * 2 + hi).unwrap());
                let time =
                    TimeFrame::temporal(horizon, HistoryWindow::max_lag(1), law.clone()).unwrap();
                let action =
                    WorldAction::schedule(set_level(vid(0), level), TemporalPolicy::pulse(0))
                        .unwrap();
                built.push(
                    InterventionWorld::new(id, action, id.raw() == 0, shared.clone(), time)
                        .unwrap(),
                );
            }
        }
        let cells: Vec<_> = built.iter().map(InterventionWorld::id).collect();
        let worlds = WorldCollection::new(built).unwrap();
        DoseTimeSurface::new(worlds, vid(0), [0.0, f64::from(*high)], [1, *later], cells).unwrap()
    };
    injective(&cases, |case| *case, |case| Some(digest(&make(case))));
    let (_, built) = dose_time_worlds();
    let worlds = WorldCollection::new(built).unwrap();
    assert!(
        DoseTimeSurface::new(
            worlds.clone(),
            vid(0),
            [1.0, 0.0],
            [1, 2],
            [world_id(0), world_id(1), world_id(2), world_id(3)]
        )
        .is_err()
    );
    assert!(
        DoseTimeSurface::new(
            worlds.clone(),
            vid(0),
            [0.0, 1.0],
            [1, 1],
            [world_id(0), world_id(1), world_id(2), world_id(3)]
        )
        .is_err()
    );
    assert!(
        DoseTimeSurface::new(
            worlds,
            vid(0),
            [0.0, 1.0],
            [1, 2],
            [world_id(1), world_id(0), world_id(2), world_id(3)]
        )
        .is_err()
    );
}

#[test]
fn site_composition_assumption_premises_exact_record_order_and_roles() {
    use crate::assumption::{
        Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
        AssumptionStatus,
    };
    use crate::identity_site_laws::injective;
    use crate::scientific_target::composition_quote::composition_assumptions_identity;
    let mut atoms = Vec::new();
    for assumption in [false, true] {
        for derived in [false, true] {
            for variables in [vec![0_u32], vec![1], vec![0, 1], vec![1, 0], vec![0, 0]] {
                atoms.push((assumption, derived, variables));
            }
        }
    }
    let cases: Vec<_> = (0..atoms.len())
        .flat_map(|i| {
            (0..atoms.len()).map({
                let atoms = &atoms;
                move |j| vec![atoms[i].clone(), atoms[j].clone()]
            })
        })
        .collect();
    injective(&cases, Clone::clone, |keys| {
        let entries = keys
            .iter()
            .map(|(assumption, derived, variables)| AssumptionRecord {
                assumption: if *assumption {
                    Assumption::Consistency
                } else {
                    Assumption::Positivity
                },
                source: if *derived {
                    AssumptionSource::Derived { from: Arc::from("premise") }
                } else {
                    AssumptionSource::UserDeclared
                },
                scope: AssumptionScope::Variables {
                    variables: variables.iter().map(|&id| vid(id)).collect::<Vec<_>>().into(),
                },
                status: AssumptionStatus::Declared,
            })
            .collect();
        Some(composition_assumptions_identity(&AssumptionSet { entries }))
    });
    let mut record = AssumptionRecord {
        assumption: Assumption::Positivity,
        source: AssumptionSource::UserDeclared,
        scope: AssumptionScope::Global,
        status: AssumptionStatus::Declared,
    };
    let base = composition_assumptions_identity(&AssumptionSet { entries: vec![record.clone()] });
    record.status = AssumptionStatus::Supported;
    assert_ne!(base, composition_assumptions_identity(&AssumptionSet { entries: vec![record] }));
}
