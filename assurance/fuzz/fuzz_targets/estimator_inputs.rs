//! Fuzz the estimation, identification and validation inputs: overlap and posterior requests,
//! Bayesian g-computation settings, binary policy designs, longitudinal histories, censoring
//! tables, marginal-sensitivity strata, matched sets, nested-Markov counts, refutation targets,
//! equilibrium regime rows, discretization plans and discovery workspaces, all decoded from raw
//! bytes.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use antecedent_discovery::DiscoveryWorkspace;
use antecedent_estimate::bayesian::BayesianGComputationAte;
use antecedent_estimate::joint_panel::decomposition::ChangeComponent;
use antecedent_estimate::longitudinal_regime::{
    SequentialDrInputs, SubjectHistories, evaluate_sequential_dr_value,
};
use antecedent_estimate::nested_markov_binary::{
    AdmgDeclaration, NestedMarkovInput, Regime, RegimeCounts, binary_cells,
};
use antecedent_estimate::overlap::OverlapPolicy;
use antecedent_estimate::policy_value::{
    BinaryIpwDesign, BinaryPolicyLimits, evaluate_binary_ipw_policy,
};
use antecedent_estimate::posterior_mean::PosteriorRequest;
use antecedent_estimate::survival::KnownCensoring;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::CompiledCausalModel;
use antecedent_model::discretized_scm::{DiscretizationMethod, DiscretizationPlan};
use antecedent_model::nonlinear_equilibrium::{Clamp, RegimeRow};
use antecedent_validate::msm_sensitivity::{MsmOutcomeLaw, MsmStratum, msm_ate_bounds_at};
use antecedent_validate::rosenbaum::{MatchedSet, MatchedSetScore, matched_sets_upper_p};
use antecedent_validate::{RefutationTarget, TargetFamily, TargetQuadrant};
use libfuzzer_sys::fuzz_target;

const MAX_ITEMS: usize = 16;

fn real(chunk: &[u8]) -> f64 {
    let mut raw = [0u8; 8];
    raw[..chunk.len()].copy_from_slice(chunk);
    f64::from_le_bytes(raw)
}

fn reals(data: &[u8], n: usize) -> Vec<f64> {
    data.chunks(8).take(n).map(real).collect()
}

fn flags(data: &[u8], n: usize) -> Vec<bool> {
    data.iter().take(n).map(|b| b & 1 == 1).collect()
}

fn pick<T: Copy>(options: &[T], byte: u8) -> T {
    options[usize::from(byte) % options.len()]
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    let numbers = reals(rest, MAX_ITEMS);
    let at = |i: usize| numbers.get(i).copied().unwrap_or(0.5);

    // Overlap and posterior-mean requests.
    let overlap = pick::<OverlapPolicy>(
        &[
            OverlapPolicy::ExplicitOverride,
            OverlapPolicy::RequireDiagnostics {
                clip: (selector & 1 == 1).then(|| at(0)),
                trim: (selector & 2 == 2).then(|| at(1)),
            },
            OverlapPolicy::Default,
        ],
        selector,
    );
    let _ = OverlapPolicy::canonical(overlap);
    let _ = OverlapPolicy::bounds(overlap);
    let _ = pick::<PosteriorRequest>(
        &[
            PosteriorRequest::IndependentNormal { scale: at(2) },
            PosteriorRequest::MappedCoefficient,
            PosteriorRequest::ExternalPower,
            PosteriorRequest::CredibleBand,
        ],
        selector >> 2,
    );
    let _ = pick::<ChangeComponent>(
        &[
            ChangeComponent::Exposure,
            ChangeComponent::Saturation,
            ChangeComponent::Population,
            ChangeComponent::Mechanism,
        ],
        selector >> 4,
    );

    // Bayesian g-computation settings.
    let mut gcomp = if selector & 1 == 0 {
        BayesianGComputationAte::new()
    } else {
        BayesianGComputationAte::conjugate()
    };
    gcomp.overlap = overlap;
    gcomp.prior_scale = at(3);
    gcomp.n_draws = usize::from(selector);
    gcomp.seed = u64::from(selector);
    let _ = &gcomp.backend;
    let _ = gcomp.effective_likelihood();

    // Binary policy value under known propensities.
    let n = rest.len().min(MAX_ITEMS);
    let outcome = reals(rest, n);
    let assignment = flags(rest, n);
    let actions = flags(&rest[rest.len().min(1)..], n);
    let propensity = vec![at(4); n.max(1)];
    let costs = vec![at(5); n.max(1)];
    let design = BinaryIpwDesign {
        assignment: &assignment,
        actions: &actions,
        propensity: &propensity,
        reference: None,
        costs: &costs,
        reference_costs: None,
        available: None,
    };
    invariants::checked(evaluate_binary_ipw_policy(
        &outcome,
        &design,
        &BinaryPolicyLimits::default(),
    ));

    // Longitudinal histories and the sequential doubly robust value.
    let periods = usize::from(selector % 3) + 1;
    let cells = n / periods * periods;
    let treatment = flags(rest, cells);
    let observed = flags(&rest[rest.len().min(2)..], cells);
    let probabilities: Vec<f64> = (0..cells).map(&at).collect();
    let histories = SubjectHistories {
        treatment: &treatment,
        treatment_probability: &probabilities,
        outcome_observed: &observed,
        censoring_probability: &probabilities,
        periods,
        minimum_probability: at(6),
    };
    let regime = SequentialDrInputs {
        actions: &treatment,
        observation_history: &observed,
        q_predictions: &probabilities,
    };
    invariants::checked(evaluate_sequential_dr_value(&outcome, &histories, &regime));

    // Known censoring survival.
    let censoring = KnownCensoring {
        times: &probabilities,
        survival: &probabilities,
        minimum_probability: at(7),
    };
    let _ = censoring.minimum_probability;

    // Marginal sensitivity strata.
    let strata: Vec<MsmStratum> = numbers
        .chunks(4)
        .map(|c| MsmStratum {
            mass: c.first().copied().unwrap_or(0.0),
            propensity: c.get(1).copied().unwrap_or(0.5),
            treated: MsmOutcomeLaw {
                values: vec![0.0, 1.0],
                probabilities: vec![c.get(2).copied().unwrap_or(0.5), 0.5],
            },
            control: MsmOutcomeLaw {
                values: vec![0.0, 1.0],
                probabilities: vec![c.get(3).copied().unwrap_or(0.5), 0.5],
            },
        })
        .collect();
    invariants::checked(msm_ate_bounds_at(&strata, at(8)));

    // Matched sets.
    let sets: Vec<MatchedSet> = numbers
        .chunks(3)
        .map(|c| MatchedSet { outcomes: c.to_vec(), treated: usize::from(selector) % 4 })
        .collect();
    invariants::checked(matched_sets_upper_p(
        &sets,
        pick::<MatchedSetScore>(
            &[MatchedSetScore::Outcomes, MatchedSetScore::AlignedRanks],
            selector,
        ),
        at(9),
    ));

    // Nested-Markov counts.
    let input = NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts {
            regime: Regime::Observational,
            levels: vec![2; 4],
            cells: (0..16).map(&at).collect(),
        }],
    };
    let _ = binary_cells(&input);

    // Refutation targets.
    let family = TargetFamily::parse(&String::from_utf8_lossy(&rest[..rest.len().min(24)]))
        .unwrap_or(TargetFamily::ScalarAverageEffect);
    let quadrant = TargetQuadrant { temporal: selector & 1 == 1, bayesian: selector & 2 == 2 };
    let mut source = [0u8; 32];
    for (slot, byte) in source.iter_mut().zip(rest) {
        *slot = *byte;
    }
    let labels: Vec<String> = rest.iter().take(4).map(|b| format!("c{}", b % 3)).collect();
    let _ = RefutationTarget::new(family, quadrant, labels, source);
    let _ = RefutationTarget::scalar_average_effect(quadrant, source);

    // Equilibrium regime rows.
    let row = RegimeRow {
        values: numbers.clone(),
        clamps: vec![Clamp { variable: usize::from(selector % 4), value: at(10) }],
    };
    let _ = row.clamps.len();

    // Compiled causal model, discretization plan and discovery workspace over one small graph.
    let nodes = u32::from(selector % 6) + 1;
    let mut dag = Dag::with_variables(nodes);
    for pair in rest.chunks(2).take(12) {
        if let [from, to] = pair {
            let _ = dag.insert_directed(
                DenseNodeId::from_raw(u32::from(*from) % nodes),
                DenseNodeId::from_raw(u32::from(*to) % nodes),
            );
        }
    }
    let _ = CompiledCausalModel::compile(dag);
    let names: Vec<String> = (0..nodes).map(|i| format!("x{i}")).collect();
    let _ = DiscretizationPlan::uniform(
        DiscretizationMethod::EqualProbabilityQuantile,
        &names,
        usize::from(selector >> 4) + 1,
    );
    let _ = DiscoveryWorkspace::default();
});
