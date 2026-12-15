//! Engineering tests of the surface `adaptive_policy_search.rs` covers. `adaptive_policy_search.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#[path = "../src/identity_laws.rs"]
#[allow(dead_code, reason = "each fixture uses a subset of the shared laws")]
mod identity_laws;

use antecedent_core::reason_details::adaptive_policy_search as details;
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_design::adaptive_policy::{AdaptivePolicyFamily, PolicyFeature, PolicyRule};
use antecedent_design::adaptive_policy_search::{
    AdaptivePolicySearchError, ChanceBound, DrawSplit, HeldOutDesign, HeldOutRequirement,
    PolicyConstraints, PolicyObjective, PolicyPath, PolicyRolloutSource, PolicySearchOptions,
    PolicyStanding, PreparedAdaptivePolicySearch, ResponseStanding, StandingRequest,
};

const STATE: VariableId = VariableId::from_raw(0);

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        let mut s = Self(seed ^ 0x9E37_79B9_7F4A_7C15);
        for _ in 0..4 {
            s.next();
        }
        s
    }
    fn next(&mut self) -> u64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let mut z = self.0;
        z ^= z >> 33;
        z = z.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        z ^ (z >> 33)
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.unit()).cos()
    }
}

#[allow(
    dead_code,
    reason = "a shape shared with adaptive_policy_search.rs, whose tests use the rest"
)]
#[derive(Clone, Copy)]
enum Dynamics {
    /// z_{t+1} = rho `z_t` + sigma e; utility sum `u_t` (`z_t` - k); cost unit per treatment.
    Treatment { rho: f64, sigma: f64, k: f64 },
    /// x_{t+1} = a `x_t` + `u_t` + w; utility -(sum q x^2 + r u^2) - qf `x_T^2`.
    Lq { a: f64, q: f64, r: f64, qf: f64, sigma: f64, x0: f64 },
}

struct Sim {
    dynamics: Dynamics,
    horizon: usize,
    n_opt: usize,
    n_held: usize,
    identified: bool,
    held_out: HeldOutDesign,
    observable: Option<Vec<VariableId>>,
}

impl Sim {
    fn treatment() -> Self {
        Self {
            dynamics: Dynamics::Treatment { rho: 0.6, sigma: 0.8, k: 0.5 },
            horizon: 10,
            n_opt: 3000,
            n_held: 4000,
            identified: false,
            held_out: HeldOutDesign::IndependentDraws,
            observable: None,
        }
    }
}

impl PolicyRolloutSource for Sim {
    fn identity(&self) -> String {
        "independent-simulator".into()
    }
    fn n_draws(&self, split: DrawSplit) -> usize {
        match split {
            DrawSplit::Optimization => self.n_opt,
            DrawSplit::HeldOut => self.n_held,
        }
    }
    fn horizon(&self) -> usize {
        self.horizon
    }
    fn standing(&self) -> ResponseStanding {
        ResponseStanding {
            identified: self.identified,
            basis: if self.identified {
                "randomised sequential assignment with sequential exchangeability".into()
            } else {
                "observational fit; sequential exchangeability not established".into()
            },
        }
    }
    fn heldout_design(&self) -> HeldOutDesign {
        self.held_out.clone()
    }
    fn observable_variables(&self) -> Option<Vec<VariableId>> {
        self.observable.clone()
    }
    fn rollout(
        &self,
        family: &AdaptivePolicyFamily,
        theta: &[f64],
        split: DrawSplit,
        _ctx: &ExecutionContext,
    ) -> Result<Vec<PolicyPath>, AdaptivePolicySearchError> {
        let (n, base) = match split {
            DrawSplit::Optimization => (self.n_opt, 1_000_003_u64),
            DrawSplit::HeldOut => (self.n_held, 7_777_777_u64),
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut rng = Lcg::new(base.wrapping_mul(1_000_003).wrapping_add(i as u64));
            let mut utility = 0.0;
            let (mut actions, mut costs, mut exposures) = (vec![], vec![], vec![]);
            match self.dynamics {
                Dynamics::Treatment { rho, sigma, k } => {
                    let stationary = sigma / (1.0 - rho * rho).sqrt();
                    let mut z = stationary * rng.normal();
                    for t in 0..self.horizon {
                        let u = family
                            .action(theta, t, &[z])
                            .map_err(|e| AdaptivePolicySearchError::Source(e.to_string()))?;
                        utility += u * (z - k);
                        actions.push(u);
                        costs.push(u);
                        exposures.push(u);
                        z = rho * z + sigma * rng.normal();
                    }
                }
                Dynamics::Lq { a, q, r, qf, sigma, x0 } => {
                    let mut x = x0;
                    for t in 0..self.horizon {
                        let u = family
                            .action(theta, t, &[x])
                            .map_err(|e| AdaptivePolicySearchError::Source(e.to_string()))?;
                        utility -= q * x * x + r * u * u;
                        actions.push(u);
                        costs.push(u.abs());
                        exposures.push(u.abs());
                        x = a * x + u + sigma * rng.normal();
                    }
                    utility -= qf * x * x;
                }
            }
            out.push(PolicyPath { utility, actions, step_costs: costs, step_exposures: exposures });
        }
        Ok(out)
    }
}

// ---- hand-derived references -------------------------------------------------------------

fn threshold_family(id: &str) -> AdaptivePolicyFamily {
    AdaptivePolicyFamily::new(
        id,
        vec![PolicyFeature::Current(STATE)],
        &[(-4.0, 4.0)],
        PolicyRule::Threshold { feature: 0 },
        (0.0, 1.0),
        (-1.0, 1.0),
    )
    .unwrap()
}
fn schedule_family(steps: usize, lo: f64, hi: f64) -> AdaptivePolicyFamily {
    AdaptivePolicyFamily::new(
        "schedule",
        vec![PolicyFeature::Current(STATE)],
        &[(-4.0, 4.0)],
        PolicyRule::Schedule { steps },
        (lo, hi),
        (-1.0, 1.0),
    )
    .unwrap()
}

fn options(seed: u64) -> PolicySearchOptions {
    PolicySearchOptions { seed, max_evaluations: 1500, ..PolicySearchOptions::default() }
}

fn run(
    families: Vec<AdaptivePolicyFamily>,
    constraints: PolicyConstraints,
    sim: &Sim,
    opts: PolicySearchOptions,
) -> Result<
    antecedent_design::adaptive_policy_search::AdaptivePolicySearchResult,
    AdaptivePolicySearchError,
> {
    let ctx = ExecutionContext::for_tests(5);
    PreparedAdaptivePolicySearch::compile(
        families,
        Some(0),
        constraints,
        PolicyObjective::ExpectedUtility,
        opts,
    )?
    .execute_kernel(sim, &ctx)
}

#[test]
fn per_step_action_cost_and_infeasible_constraints_are_enforced_on_paths() {
    let sim = Sim::treatment();
    // The family can act up to 1.0; the realised-action constraint caps it at 0.5.
    let capped =
        PolicyConstraints { per_step_action: Some((0.0, 0.5)), ..PolicyConstraints::default() };
    let result = run(vec![threshold_family("threshold")], capped, &sim, options(4)).unwrap();
    let e = &result.families[0].in_sample;
    assert!(e.feasible && e.constraints[0].violations == 0);
    assert!(result.families[0].theta[2] <= 0.5 + 1e-12);

    let cost = PolicyConstraints {
        cumulative_cost: Some(ChanceBound { bound: -1.0, max_violation_probability: 0.0 }),
        ..PolicyConstraints::default()
    };
    let infeasible = run(vec![threshold_family("threshold")], cost, &sim, options(4)).unwrap();
    assert_eq!(infeasible.selected, None);
    assert!(!infeasible.families[0].in_sample.feasible);
    assert!(infeasible.flags.iter().any(|f| f.contains("satisfying every constraint")));
}

#[test]
fn standing_is_fitted_model_unless_requested_and_supported() {
    let mut sim = Sim::treatment();
    let mut opts = options(1);
    opts.max_evaluations = 200;
    let label = |sim: &Sim, standing| {
        let mut o = opts.clone();
        o.standing = standing;
        run(vec![threshold_family("t")], PolicyConstraints::default(), sim, o)
    };
    let r = label(&sim, StandingRequest::FittedModel).unwrap();
    assert_eq!(r.standing.label(), "fitted_model_optimization");
    let refused = label(&sim, StandingRequest::IdentifiedPolicyEffect).unwrap_err();
    assert!(matches!(refused, AdaptivePolicySearchError::IdentificationUnsupported(_)));
    assert_eq!(refused.reason_code(), Some("adaptive_policy_identification_unsupported"));
    assert_eq!(
        refused.refusal(),
        Some(("adaptive_policy_identification_unsupported", details::IDENTIFICATION_UNSUPPORTED))
    );
    assert!(refused.to_string().starts_with(details::IDENTIFICATION_UNSUPPORTED));
    sim.identified = true;
    let r = label(&sim, StandingRequest::IdentifiedPolicyEffect).unwrap();
    assert!(matches!(r.standing, PolicyStanding::IdentifiedPolicyEffect { .. }));
    let r = label(&sim, StandingRequest::FittedModel).unwrap();
    assert_eq!(r.standing.label(), "fitted_model_optimization", "identified but not requested");
}

#[test]
fn held_out_evaluation_is_required_or_flagged_and_reports_selection_optimism() {
    let mut sim = Sim::treatment();
    let mut opts = options(6);
    opts.max_evaluations = 300;
    let with =
        run(vec![threshold_family("t")], PolicyConstraints::default(), &sim, opts.clone()).unwrap();
    assert!(with.selection_optimism.is_some());
    sim.held_out = HeldOutDesign::Unavailable("one fitted cohort; no separated units".into());
    sim.n_held = 0;
    let flagged =
        run(vec![threshold_family("t")], PolicyConstraints::default(), &sim, opts.clone()).unwrap();
    assert!(flagged.families[0].held_out.is_none() && flagged.selection_optimism.is_none());
    assert!(flagged.flags.iter().any(|f| f.contains("held-out evaluation unavailable")));
    opts.held_out = HeldOutRequirement::Required;
    let refused =
        run(vec![threshold_family("t")], PolicyConstraints::default(), &sim, opts).unwrap_err();
    assert!(matches!(refused, AdaptivePolicySearchError::HeldOutUnsupported(_)));
    assert_eq!(
        refused.refusal(),
        Some(("adaptive_policy_heldout_unsupported", details::HELD_OUT_UNSUPPORTED))
    );
    assert!(refused.to_string().starts_with(details::HELD_OUT_UNSUPPORTED));
}

#[test]
fn a_fixed_seed_replays_exactly_and_a_new_seed_changes_the_record() {
    let sim = Sim::treatment();
    let o = PolicySearchOptions { max_evaluations: 150, ..options(21) };
    let make = |o: PolicySearchOptions| {
        PreparedAdaptivePolicySearch::compile(
            vec![schedule_family(10, 0.0, 1.0), threshold_family("t")],
            Some(0),
            PolicyConstraints::default(),
            PolicyObjective::ExpectedUtility,
            o,
        )
        .unwrap()
    };
    let ctx = ExecutionContext::for_tests(5);
    let first = make(o.clone()).execute_kernel(&sim, &ctx).unwrap();
    assert!(make(o.clone()).verify_replay(&first, &sim, &ctx).unwrap());
    let other = make(PolicySearchOptions { seed: 22, ..o }).execute_kernel(&sim, &ctx).unwrap();
    assert_ne!(first.record_identity, other.record_identity);
    assert!(first.admitted_bytes() > 0);
    let problem = [7_u8; 32];
    let evaluation = |objective: f64| antecedent_design::adaptive_policy_search::PolicyEvaluation {
        n_draws: 4,
        objective,
        mean_utility: objective,
        standard_error: 0.0,
        constraints: Vec::new(),
        feasible: true,
        draw_utilities: vec![objective],
    };
    let attempt = |theta: Vec<f64>, objective: f64| {
        antecedent_design::adaptive_policy_search::PolicyAttempt {
            theta,
            objective: Some(objective),
            excess_violation: 0.0,
            feasible: true,
            failure: None,
        }
    };
    let family =
        |id: &str, theta: Vec<f64>| antecedent_design::adaptive_policy_search::FamilySearchResult {
            family_id: id.into(),
            family_identity: [0; 32],
            theta: theta.clone(),
            in_sample: evaluation(1.0),
            held_out: Some(evaluation(0.5)),
            attempts: vec![attempt(theta, 1.0)],
            evaluations: 3,
            generations: 1,
            stop: antecedent_design::adaptive_policy_search::SearchStop::SpreadConverged,
        };
    let listed = [family("a", vec![1.0, 0.0]), family("b", vec![0.0, 1.0])];
    identity_laws::ordered_laws(&listed, |families| {
        Some(antecedent_design::adaptive_policy_search::record_identity(
            problem, "source", families,
        ))
    });
    let mut swapped_theta = listed.clone();
    swapped_theta[0].theta = vec![0.0, 1.0];
    swapped_theta[0].attempts[0].theta = vec![0.0, 1.0];
    assert_ne!(
        antecedent_design::adaptive_policy_search::record_identity(problem, "source", &listed),
        antecedent_design::adaptive_policy_search::record_identity(
            problem,
            "source",
            &swapped_theta,
        ),
    );
    let mut other_problem = problem;
    other_problem[0] = 8;
    assert_ne!(
        antecedent_design::adaptive_policy_search::record_identity(problem, "source", &listed),
        antecedent_design::adaptive_policy_search::record_identity(
            other_problem,
            "source",
            &listed
        ),
    );
}

#[test]
fn lower_tail_objective_is_no_larger_than_the_mean() {
    let sim = Sim::treatment();
    let ctx = ExecutionContext::for_tests(5);
    let run_with = |objective| {
        PreparedAdaptivePolicySearch::compile(
            vec![threshold_family("t")],
            None,
            PolicyConstraints::default(),
            objective,
            PolicySearchOptions { max_evaluations: 200, ..options(8) },
        )
        .unwrap()
        .execute_kernel(&sim, &ctx)
        .unwrap()
    };
    let mean = run_with(PolicyObjective::ExpectedUtility);
    let tail = run_with(PolicyObjective::LowerTailMean { alpha: 0.1 });
    assert!(tail.families[0].in_sample.objective < mean.families[0].in_sample.objective);
}

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

/// `PreparedAdaptivePolicySearch::identity`: the families are an ordered list (the baseline
/// is an index into it), so one declaration has one identity and listing the families in
/// another order is another search.
#[test]
fn identity_site_prepared_search_families_are_ordered() {
    let make = |families: Vec<AdaptivePolicyFamily>, baseline: usize| {
        PreparedAdaptivePolicySearch::compile(
            families,
            Some(baseline),
            PolicyConstraints::default(),
            PolicyObjective::ExpectedUtility,
            options(21),
        )
        .unwrap()
        .identity()
    };
    let listed = make(vec![schedule_family(10, 0.0, 1.0), threshold_family("t")], 0);
    assert_ne!(listed, make(vec![threshold_family("t"), schedule_family(10, 0.0, 1.0)], 1));
    assert_ne!(listed, make(vec![schedule_family(10, 0.0, 1.0), threshold_family("u")], 0));
    let families = [schedule_family(10, 0.0, 1.0), threshold_family("t"), threshold_family("u")];
    identity_laws::ordered_laws(&families, |listed| {
        PreparedAdaptivePolicySearch::compile(
            listed.to_vec(),
            None,
            PolicyConstraints::default(),
            PolicyObjective::ExpectedUtility,
            options(21),
        )
        .ok()
        .map(|search| search.identity())
    });
}
