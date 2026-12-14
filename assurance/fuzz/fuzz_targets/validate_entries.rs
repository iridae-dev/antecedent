//! Fuzz the predictive-check and staleness entries and the prior resolution that reads a prepared
//! Bayesian design. The first byte picks one entry; the rest is decoded (never failing) into a
//! small design, a coefficient prior, a check specification, a table, a staleness policy or
//! baseline bytes for it, and every call accepts the input or returns its typed refusal.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::inference::{
    BayesianConfig, resolve_bayesian_prior_with_conflict, select_linear_power_prior,
    select_linear_prior,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{
    BayesianGCompWorkspace, BayesianGComputationAte, OverlapPolicy, PreparedBayesianProblem,
    SerialDependence,
};
use antecedent_identify::IdentificationStatus;
use antecedent_prob::power_prior_alpha::AlphaCriterion;
use antecedent_prob::{
    AlphaSelectionOptions, ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior,
    InvGammaPrior, LinearTarget, PriorSet, PriorSpec, compose_external_priors_with_alphas,
};
use antecedent_stats::{CompiledDesign, GlmFamily};
use antecedent_validate::{
    Multiplicity, PosteriorPredictiveCheck, PriorPredictiveCheck, PriorSensitivity,
    StalenessBaseline, StalenessPlan, StalenessPolicy, assess_exported_baseline,
};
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

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

fn family(r: &mut Reader) -> GlmFamily {
    match r.byte() % 5 {
        0 => GlmFamily::BinomialLogit,
        1 => GlmFamily::BinomialProbit,
        2 => GlmFamily::GaussianIdentity,
        3 => GlmFamily::PoissonLog,
        _ => GlmFamily::NegativeBinomial,
    }
}

/// A prepared design over fuzzed columns: `rows` rows and `covariates` adjustment columns.
fn prepared_problem(
    r: &mut Reader,
    rows: usize,
    covariates: usize,
) -> Option<PreparedBayesianProblem> {
    let treatment: Vec<f64> = (0..rows).map(|_| f64::from(r.byte() % 2)).collect();
    let outcome = r.values(rows);
    let columns: Vec<Vec<f64>> = (0..covariates).map(|_| r.values(rows)).collect();
    let ids: Vec<VariableId> =
        (0..covariates).map(|i| VariableId::from_raw(2 + i as u32)).collect();
    let named: Vec<(VariableId, &[f64])> =
        ids.iter().copied().zip(columns.iter().map(Vec::as_slice)).collect();
    let design = CompiledDesign::linear_adjustment(&treatment, &named, &outcome, &[]).ok()?;
    Some(PreparedBayesianProblem {
        target_moments: None,
        design,
        method: Arc::from("backdoor.adjustment"),
        adjustment_set: Arc::<[VariableId]>::from(ids),
        active: 1.0,
        control: 0.0,
        overlap: OverlapPolicy::ExplicitOverride,
        coef_names: None,
        unit_ids: None,
        serial_dependence: SerialDependence::Iid,
        preparation: None,
    })
}

/// A coefficient prior: the weakly informative one, one of the wrong width, an isotropic one of
/// a fuzzed scale, or none at all.
fn prior(r: &mut Reader, width: usize) -> PriorSet {
    match r.byte() % 4 {
        0 => PriorSet::weakly_informative(width),
        1 => PriorSet::weakly_informative(width + 1),
        2 => {
            let mut set = PriorSet::new();
            set.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(
                width,
                r.wild(),
            )));
            if r.flag() {
                set.push(PriorSpec::ResidualInvGamma(InvGammaPrior {
                    shape: r.wild(),
                    scale: r.wild(),
                }));
            }
            set
        }
        _ => PriorSet::new(),
    }
}

fn prior_predictive(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let rows = r.count(24);
    let covariates = r.count(2);
    let Some(problem) = prepared_problem(r, rows, covariates) else {
        return;
    };
    let check = PriorPredictiveCheck {
        n_sims: r.count(40) as u32,
        seed: u64::from(r.byte()),
        family: family(r),
    };
    let _ = check.check(&problem, &ctx);
    let prior = prior(r, problem.design.ncols);
    invariants::checked(check.check_with_prior(&problem, &prior, &ctx));
    let _ = PriorPredictiveCheck::for_estimator(&BayesianGComputationAte::conjugate(), &ctx);
}

fn posterior_predictive(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let rows = r.count(24);
    let covariates = r.count(2);
    let Some(problem) = prepared_problem(r, rows, covariates) else {
        return;
    };
    let mut estimator = BayesianGComputationAte::conjugate();
    estimator.n_draws = 1 + r.count(40);
    estimator.seed = u64::from(r.byte());
    let sensitivity = PriorSensitivity {
        scales: Arc::from([1.0, r.wild()]),
        ..PriorSensitivity::standard_grid()
    };
    let identification = IdentificationStatus::NonparametricallyIdentified;
    let mut workspace = BayesianGCompWorkspace::default();
    let result = if r.flag() {
        PriorSensitivity::evaluate(
            &sensitivity,
            &estimator,
            &problem,
            identification,
            &mut workspace,
            &ctx,
        )
    } else {
        PriorSensitivity::evaluate_in_force(
            &sensitivity,
            &estimator,
            &problem,
            identification,
            &mut workspace,
            &ctx,
        )
    };
    if let Ok((summary, posteriors)) = result {
        assert_eq!(summary.effect_means.len(), sensitivity.scales.len());
        assert_eq!(posteriors.len(), sensitivity.scales.len());
    }
    let Ok(posterior) = estimator.fit(
        &problem,
        IdentificationStatus::NonparametricallyIdentified,
        &mut BayesianGCompWorkspace::default(),
        &ctx,
    ) else {
        return;
    };
    let check = PosteriorPredictiveCheck {
        n_sims: r.count(40) as u32,
        family: family(r),
        seed: u64::from(r.byte()),
    };
    invariants::checked(check.check_with_context(&problem, &posterior, &ctx));
    // A design of another width than the draws were fitted for: the draw columns do not fit.
    let other_rows = r.count(24);
    let other_covariates = r.count(3);
    if let Some(other) = prepared_problem(r, other_rows, other_covariates) {
        invariants::checked(check.check_with_context(&other, &posterior, &ctx));
    }
    let _ = PosteriorPredictiveCheck::for_estimator(&estimator, &ctx);
}

fn table(r: &mut Reader, rows: usize, columns: usize) -> Option<TabularData> {
    let data: Vec<Vec<f64>> = (0..columns).map(|_| r.values(rows)).collect();
    let named: Vec<(String, &[f64])> =
        data.iter().enumerate().map(|(i, column)| (format!("v{i}"), column.as_slice())).collect();
    TabularData::from_f64_columns(named.iter().map(|(n, c)| (n.as_str(), *c))).ok()
}

fn policy(r: &mut Reader) -> StalenessPolicy {
    let mut policy = StalenessPolicy::default();
    if r.flag() {
        policy.alpha = r.wild();
    }
    if r.flag() {
        policy.smd_threshold = r.wild();
    }
    if r.flag() {
        policy.positivity_epsilon = r.wild();
    }
    if r.flag() {
        policy.min_complete_fraction = r.wild();
    }
    policy.multiplicity =
        if r.flag() { Multiplicity::Holm } else { Multiplicity::BenjaminiHochberg };
    policy.bins = r.count(12);
    policy.subsample = r.count(40);
    policy.permutations = r.count(20) as u32;
    policy.seed = u64::from(r.byte());
    policy.min_rows = r.count(8) as u64;
    policy.min_rows_per_arm = r.count(4) as u64;
    if r.flag() {
        policy.period_column = Some(format!("v{}", r.count(4)));
    }
    policy
}

fn staleness(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let columns = 2 + r.count(3);
    let rows = r.count(32);
    let Some(baseline_data) = table(r, rows, columns) else {
        return;
    };
    let plan = StalenessPlan {
        plan_identity: "plan".to_owned(),
        treatment: Some(format!("v{}", r.count(columns))),
        outcome: Some(format!("v{}", r.count(columns))),
        adjustment: (0..r.count(2)).map(|_| format!("v{}", r.count(columns))).collect(),
        bayesian: r.flag(),
        implications: None,
    };
    let built = policy(r);
    let Ok(baseline) = StalenessBaseline::build(&baseline_data, &plan, &built, &ctx) else {
        return;
    };
    let new_rows = r.count(32);
    let Some(new_data) = table(r, new_rows, columns) else {
        return;
    };
    let assessed = policy(r);
    let _ = baseline.assess(&new_data, &assessed, &ctx);
    if let Ok(bytes) = baseline.export() {
        let _ = assess_exported_baseline(&bytes, &new_data, &assessed, &ctx);
    }
}

fn staleness_bytes(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let _ = StalenessBaseline::consume(r.rest());
    let rows = r.count(16);
    let columns = 2 + r.count(2);
    if let Some(data) = table(r, rows, columns) {
        let assessed = policy(r);
        let _ = assess_exported_baseline(r.rest(), &data, &assessed, &ctx);
    }
}

fn prior_resolution(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let rows = r.count(24);
    let covariates = r.count(2);
    let Some(problem) = prepared_problem(r, rows, covariates) else {
        return;
    };
    let mut config = match r.byte() % 3 {
        0 => BayesianConfig::conjugate().prior_from_artifact(Arc::<[u8]>::from(r.rest()), None),
        1 => BayesianConfig::conjugate().prior(prior(r, problem.design.ncols)),
        _ => BayesianConfig::conjugate(),
    };
    if r.flag() {
        config.prior_variance_multiplier = Some(r.wild());
    }
    let _ = resolve_bayesian_prior_with_conflict(
        &config,
        &problem,
        if r.flag() { Some(&ctx) } else { None },
    );
}

fn power_prior_selection(r: &mut Reader) {
    let cols = 1 + r.count(2);
    let rows = r.count(24);
    let x = r.values(rows * cols);
    let y = r.values(rows);
    let width = if r.flag() { cols } else { r.count(3) };
    let functional = r.values(width);
    let target = LinearTarget { x: &x, y: &y, n_rows: rows, n_cols: cols, functional: &functional };
    let sources: Vec<ExternalPriorSource> = (0..r.count(2))
        .map(|i| ExternalPriorSource {
            id: Arc::from(format!("source{i}")),
            prior: {
                let extra = usize::from(r.byte().is_multiple_of(4));
                prior(r, cols + extra)
            },
            weight: ExternalPriorWeight::power(r.unit()).unwrap_or_else(|_| {
                ExternalPriorWeight::power(1.0).expect("one is a valid power weight")
            }),
            ess: if r.flag() { Some(r.wild()) } else { None },
        })
        .collect();
    let baseline = prior(r, cols);
    let criterion = if r.flag() {
        AlphaCriterion::EmpiricalBayes
    } else {
        AlphaCriterion::CrossValidated { folds: r.count(4) }
    };
    let mut options = AlphaSelectionOptions::new(criterion);
    options.grid = (0..r.count(4)).map(|_| if r.flag() { r.unit() } else { r.wild() }).collect();
    options.level = if r.flag() { 0.5 + 0.49 * r.unit() } else { r.wild() };
    options.discrepancy_bound = if r.flag() { Some(r.unit()) } else { None };
    options.seed = u64::from(r.byte());
    let _ = select_linear_power_prior(&sources, &baseline, target, &options);
    let _ = select_linear_prior(&sources, &baseline, target, &options);
    let requested: Vec<f64> = (0..r.count(3)).map(|_| r.wild()).collect();
    let applied: Vec<f64> = (0..r.count(3)).map(|_| r.wild()).collect();
    let _ = compose_external_priors_with_alphas(&sources, &requested, &applied, &baseline);
}

fuzz_target!(|data: &[u8]| {
    let Some((&pick, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match pick % 7 {
        0 => prior_predictive(&mut r),
        1 => posterior_predictive(&mut r),
        2 => staleness(&mut r),
        3 => staleness_bytes(&mut r),
        4 => power_prior_selection(&mut r),
        _ => prior_resolution(&mut r),
    }
});
