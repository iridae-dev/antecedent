//! Fuzz the facade analysis entries that validate a declared request: the categorical and vector
//! treatment fits, the effect-constancy test, the latent-class fit, the nonlinear mediation
//! estimate, the uncertain-initial-state preparation and the cohort transport from a retained
//! result. The first byte picks one entry; the rest is decoded (never failing) into the request
//! tables or bytes for it, and every call accepts the input or returns its typed refusal.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]

use std::collections::BTreeSet;

use antecedent::analysis::categorical_treatment::{
    CategoricalSpecWire, CategoricalTreatment, CategoricalTreatmentRequest, CovarianceKindWire,
    LevelScaleWire, MonotonicityDirectionWire,
};
use antecedent::analysis::cohort_decision::{CohortBinding, CohortColumn};
use antecedent::analysis::effect_constancy::{
    DependenceWire, EffectConstancy, EffectConstancyRequestWire, EffectEstimandWire, FamilyWire,
    PartitionWire,
};
use antecedent::analysis::latent_class_effects::{
    LatentClassConfigWire, LatentClassDataWire, LatentClassEffects, LatentClassRequestWire,
};
use antecedent::analysis::nonlinear_mediation::{
    MediationConfigWire, MediationDataWire, MediationPremisesWire, NonlinearMediation,
    NonlinearMediationRequestWire,
};
use antecedent::analysis::transported_cohort::{
    SelectionShiftDeclaration, TransportedCohort, transport_cohort_effect_from_result,
};
use antecedent::analysis::vector_treatment::{
    AdjustmentColumnRequest, ContrastWire, TreatmentRequest, VectorTreatment,
    VectorTreatmentRequest,
};
use antecedent::analysis::{TemporalInitialState, TemporalWindow};
use antecedent_core::ExecutionContext;
use antecedent_estimate::temporal_dependent_interval::{
    SequenceHistory, TemporalUnitPanel, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use antecedent_estimate::temporal_refresh::ObservationPeriod;
use antecedent_io::temporal_initial_state_artifact::TemporalPremisesWire;
use libfuzzer_sys::fuzz_target;

/// A cursor over the fuzz bytes whose reads never fail.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn byte(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.byte()) / 255.0
    }

    /// A value in a modest range with frequent non-finite, zero and negative values.
    fn wild(&mut self) -> f64 {
        match self.byte() % 12 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -1.0,
            5 => 1e300,
            6 => f64::MIN_POSITIVE,
            _ => f64::from(self.byte()) / 16.0 - 2.0,
        }
    }

    /// A value in `[-4, 4]`, wild only rarely.
    fn value(&mut self) -> f64 {
        if self.byte().is_multiple_of(40) { self.wild() } else { self.unit() * 8.0 - 4.0 }
    }

    fn values(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.value()).collect()
    }

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn label(&mut self) -> String {
        format!("g{}", self.byte() % 4)
    }

    fn labels(&mut self, n: usize) -> Vec<String> {
        (0..n).map(|_| self.label()).collect()
    }

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

fn categorical(r: &mut Reader) {
    let n = r.count(40);
    let adjustment = (0..r.count(2))
        .map(|i| AdjustmentColumnRequest { name: format!("z{i}"), values: r.values(n) })
        .collect();
    let declared = r.count(4);
    let spec = CategoricalSpecWire {
        declared_levels: (0..declared).map(|i| format!("g{i}")).collect(),
        scale: if r.flag() { LevelScaleWire::Ordered } else { LevelScaleWire::Unordered },
        reference: r.label(),
        min_level_rows: r.count(4) as u64,
        pairwise: (0..r.count(3)).map(|_| (r.label(), r.label())).collect(),
        monotonicity: match r.byte() % 3 {
            0 => None,
            1 => Some(MonotonicityDirectionWire::NonDecreasing),
            _ => Some(MonotonicityDirectionWire::NonIncreasing),
        },
        covariance: match r.byte() % 7 {
            0 => CovarianceKindWire::ModelBased,
            1 => CovarianceKindWire::Hc0,
            2 => CovarianceKindWire::Hc1,
            3 => CovarianceKindWire::Hc2,
            4 => CovarianceKindWire::Hc3,
            5 => CovarianceKindWire::ClusterRobust,
            _ => CovarianceKindWire::NeweyWest,
        },
    };
    let request = CategoricalTreatmentRequest {
        outcome: r.values(n),
        row_snapshot: "snapshot".to_owned(),
        adjustment,
        levels: r.labels(n),
        spec,
    };
    if let Ok(answer) = CategoricalTreatment::evaluate(&request)
        && let Ok(bytes) = answer.export("fuzz")
    {
        let _ = CategoricalTreatment::consume(&bytes, None);
    }
}

fn vector(r: &mut Reader) {
    let n = r.count(40);
    let names = ["t0", "t1", "t2"];
    let adjustment: Vec<AdjustmentColumnRequest> = (0..r.count(2))
        .map(|i| AdjustmentColumnRequest { name: format!("z{i}"), values: r.values(n) })
        .collect();
    let adjustment_names: Vec<String> = adjustment.iter().map(|c| c.name.clone()).collect();
    let treatments: Vec<TreatmentRequest> = (0..r.count(3))
        .map(|i| {
            let length = if r.byte().is_multiple_of(32) { r.count(40) } else { n };
            TreatmentRequest {
                name: names[i % names.len()].to_owned(),
                values: r.values(length),
                adjustment_set: if r.flag() { adjustment_names.clone() } else { Vec::new() },
                row_snapshot: if r.byte().is_multiple_of(32) {
                    "other".to_owned()
                } else {
                    "snapshot".to_owned()
                },
            }
        })
        .collect();
    let contrasts = (0..r.count(3))
        .map(|i| ContrastWire {
            name: format!("c{i}"),
            weights: (0..r.count(3))
                .map(|_| (names[usize::from(r.byte()) % names.len()].to_owned(), r.value()))
                .collect(),
        })
        .collect();
    let covariance = ["model_based", "hc0", "hc1", "hc2", "hc3", "robust"];
    let request = VectorTreatmentRequest {
        outcome: r.values(n),
        row_snapshot: "snapshot".to_owned(),
        adjustment,
        treatments,
        covariance: covariance[usize::from(r.byte()) % covariance.len()].to_owned(),
        contrasts,
    };
    if let Ok(answer) = VectorTreatment::evaluate(&request)
        && let Ok(bytes) = answer.export("fuzz")
    {
        let _ = VectorTreatment::consume(&bytes, None);
    }
}

fn effect_constancy(r: &mut Reader) {
    let k = r.count(5);
    let estimand = |r: &mut Reader| EffectEstimandWire {
        estimand: "ate".to_owned(),
        units: "unit".to_owned(),
        regime: if r.byte().is_multiple_of(16) { "other".to_owned() } else { "regime".to_owned() },
        population: "population".to_owned(),
    };
    let support = ["supported", "partial", "unsupported", "unknown"];
    let partitions: Vec<PartitionWire> = (0..k)
        .map(|i| PartitionWire {
            label: if r.byte().is_multiple_of(32) { "p0".to_owned() } else { format!("p{i}") },
            coordinate: "age".to_owned(),
            support: support[usize::from(r.byte()) % support.len()].to_owned(),
            estimand: estimand(r),
            effect: r.value(),
            standard_error: r.value().abs(),
        })
        .collect();
    let covariance_len = if r.flag() { k * k } else { r.count(k * k + 2) };
    let dependence = if r.flag() {
        DependenceWire { kind: "independent".to_owned(), covariance: Vec::new() }
    } else {
        DependenceWire { kind: "covariance".to_owned(), covariance: r.values(covariance_len) }
    };
    let family = if r.flag() {
        FamilyWire { kind: "all_pairs".to_owned(), reference: None }
    } else {
        FamilyWire {
            kind: "against_reference".to_owned(),
            reference: Some(format!("p{}", r.count(k))),
        }
    };
    let request = EffectConstancyRequestWire { partitions, dependence, family, alpha: r.unit() };
    if let Ok(answer) = EffectConstancy::evaluate(&request)
        && let Ok(bytes) = answer.export("fuzz")
    {
        let _ = EffectConstancy::consume(&bytes, None);
    }
}

fn latent_class(r: &mut Reader) {
    let n = r.count(48);
    let width = r.count(2);
    let config = LatentClassConfigWire {
        classes: r.count(4) as u32,
        seed: u64::from(r.byte()),
        restarts: 1 + r.count(2) as u32,
        max_iterations: 1 + r.count(30) as u32,
        tolerance: if r.flag() { 1e-6 } else { r.wild() },
        min_class_weight: if r.flag() { 0.05 } else { r.wild() },
        min_separation: if r.flag() { 0.1 } else { r.wild() },
        variance_floor: if r.flag() { 1e-3 } else { r.wild() },
        bootstrap_replicates: r.count(2) as u32,
        initial_labels: if r.flag() {
            Some((0..r.count(n + 1)).map(|_| u32::from(r.byte() % 5)).collect())
        } else {
            None
        },
        assume_conditional_randomization: r.flag(),
    };
    let data = LatentClassDataWire {
        outcome: r.values(n),
        treatment: r.values(n),
        covariate_names: (0..width).map(|i| format!("x{i}")).collect(),
        covariates: (0..width.saturating_sub(usize::from(r.byte().is_multiple_of(16))))
            .map(|_| r.values(n))
            .collect(),
    };
    let request = LatentClassRequestWire { config, data };
    if let Ok(answer) = LatentClassEffects::fit(&request)
        && let Ok(bytes) = answer.export("fuzz")
    {
        let _ = LatentClassEffects::consume(&bytes, None);
    }
}

fn nonlinear_mediation(r: &mut Reader) {
    let n = r.count(48);
    let width = r.count(2);
    let binary = |r: &mut Reader| -> f64 {
        if r.byte().is_multiple_of(32) { r.wild() } else { f64::from(r.byte() % 2) }
    };
    let premises = MediationPremisesWire {
        unmeasured_treatment_outcome_confounding: r.byte().is_multiple_of(16),
        unmeasured_treatment_mediator_confounding: r.byte().is_multiple_of(16),
        unmeasured_mediator_outcome_confounding: r.byte().is_multiple_of(16),
        treatment_induced_mediator_outcome_confounders: if r.byte().is_multiple_of(16) {
            vec!["w".to_owned()]
        } else {
            Vec::new()
        },
        cross_world_independence: r.byte() % 8 != 0,
    };
    let config = MediationConfigWire {
        estimand: if r.byte().is_multiple_of(8) {
            "interventional_effects".to_owned()
        } else {
            "natural_effects".to_owned()
        },
        outcome_degree: r.count(3) as u32,
        quadrature_nodes: r.count(24) as u32,
        integration_tolerance: if r.flag() { 0.05 } else { r.wild() },
        min_arm_count: r.count(6) as u32,
        max_support_violation: if r.flag() { 0.2 } else { r.wild() },
        bootstrap_replicates: r.count(2) as u32,
        seed: u64::from(r.byte()),
    };
    let data = MediationDataWire {
        treatment: (0..n).map(|_| binary(r)).collect(),
        mediator: r.values(n),
        outcome: r.values(n),
        covariate_names: (0..width).map(|i| format!("x{i}")).collect(),
        covariates: (0..width).map(|_| r.values(n)).collect(),
    };
    let request = NonlinearMediationRequestWire { premises, config, data };
    if let Ok(answer) = NonlinearMediation::estimate(&request)
        && let Ok(bytes) = answer.export("fuzz")
    {
        let _ = NonlinearMediation::consume(&bytes, None);
    }
}

fn temporal_initial_state(r: &mut Reader) {
    let units: Vec<UnitHistories> = (0..r.count(8))
        .map(|unit| UnitHistories {
            unit_id: if r.byte().is_multiple_of(32) { 0 } else { unit as u64 },
            histories: (0..1 + r.count(3))
                .map(|h| {
                    SequenceHistory::two_step(
                        if r.byte().is_multiple_of(32) { 0 } else { h as u64 },
                        u32::from(r.byte() % 3),
                        u32::from(r.byte() % 2),
                        u32::from(r.byte() % 3),
                        u32::from(r.byte() % 2),
                        r.value(),
                    )
                })
                .collect(),
        })
        .collect();
    let Ok(panel) = TemporalUnitPanel::new("snapshot", if r.flag() { Some(units) } else { None })
    else {
        return;
    };
    let premises = TemporalPremisesWire {
        initial_state_variable: if r.byte().is_multiple_of(16) {
            String::new()
        } else {
            "s0".to_owned()
        },
        time_order: ["s0", "a1", "l2", "a2", "y"].map(str::to_owned).to_vec(),
        source_regime: "source".to_owned(),
        target_regime: "target".to_owned(),
        graph_id: "graph".to_owned(),
        proof_id: "proof".to_owned(),
    };
    let sequence = [u32::from(r.byte() % 2), u32::from(r.byte() % 2)];
    let spec = if r.flag() {
        InitialStateSpec::Point(u32::from(r.byte() % 3))
    } else {
        let population =
            if r.flag() { InitialStatePopulation::Target } else { InitialStatePopulation::Source };
        let states: Vec<(u32, f64)> =
            (0..r.count(3)).map(|i| (i as u32, if r.flag() { 0.5 } else { r.unit() })).collect();
        match InitialStateLaw::new(population, "law-snapshot", states) {
            Ok(law) => InitialStateSpec::Law(law),
            Err(_) => InitialStateSpec::Point(0),
        }
    };
    let fixed_state = if r.flag() { Some(u32::from(r.byte() % 3)) } else { None };
    let window = TemporalWindow {
        horizon: if r.flag() { 2 } else { r.count(4) },
        lag_alignment: vec![("s0".to_owned(), 0), ("y".to_owned(), 1)],
        intervention_history: vec!["a1".to_owned(), "a2".to_owned()],
        selection_targets: BTreeSet::from(["s0".to_owned()]),
        period: ObservationPeriod { start: i64::from(r.byte()), end: i64::from(r.byte()) },
        graph_id: if r.byte().is_multiple_of(8) { Some("other".to_owned()) } else { None },
        proof_id: None,
    };
    let _ = TemporalInitialState::prepare(
        premises,
        sequence,
        spec,
        fixed_state,
        panel,
        if r.flag() { Some(&window) } else { None },
    );
}

fn cohort_transport(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let rows = r.count(6);
    let weight = if rows == 0 { 0.0 } else { 1.0 / rows as f64 };
    let cohort = CohortBinding::new(
        "snapshot",
        "target",
        (0..rows).map(|i| format!("r{i}")).collect(),
        vec!["x".to_owned()],
        vec![CohortColumn::Numeric(r.values(rows))],
        vec![if r.byte().is_multiple_of(16) { r.wild() } else { weight }; rows],
    );
    let Ok(cohort) = cohort else {
        return;
    };
    let shift = if r.flag() {
        Some(SelectionShiftDeclaration::new("source", "target", "S", &["x"], &["x"]))
    } else {
        None
    };
    let claim = if r.flag() { Some("claim") } else { None };
    let units = if r.byte().is_multiple_of(8) { "" } else { "unit" };
    if let Ok(transported) = transport_cohort_effect_from_result(
        r.rest(),
        claim,
        "source",
        &cohort,
        shift.as_ref(),
        &ctx,
    ) {
        let _ = TransportedCohort::decision_source(&transported, units, &ctx);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&pick, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match pick % 7 {
        0 => categorical(&mut r),
        1 => vector(&mut r),
        2 => effect_constancy(&mut r),
        3 => latent_class(&mut r),
        4 => nonlinear_mediation(&mut r),
        5 => temporal_initial_state(&mut r),
        _ => cohort_transport(&mut r),
    }
});
