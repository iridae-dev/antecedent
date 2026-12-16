//! Multiple imputation on the matching and stratification estimators of the average-effect
//! route, and on a graph-posterior mixture of effect posteriors.
//!
//! Each frequentist test reproduces the route's completed tables with the public imputer,
//! refits the same study on every completed table with no missing-data declaration (propensity
//! fit, matching and stratum formation all run again on each table), and pools the per-table
//! estimates and variances by Rubin's rules written out here. The route's report must equal that
//! reference. The graph-posterior tests compare the stacked mixture with per-table references
//! and check that a construction without a justified pooling rule is refused with its own
//! detail.
#![allow(
    deprecated,
    reason = "these tests call the direct discovery functions the compiled route is compared with"
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "integration test with deterministic fixtures and a hand-written reference"
)]

use antecedent::discovery::BayesianDiscoverParams;
use antecedent::result::ImputationReport;
use antecedent::{
    BayesianConfig, CausalError, GraphSelectionPerImputation, InferenceMode, RefuteSuite, Study,
    StudyResult, estimate_with_graph_selection_per_imputation,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::{ImputationSpec, TabularData};
use antecedent_discovery::GraphPosterior;
use antecedent_estimate::multiple_imputation::{ImputationColumn, ImputationUnits, Imputer};

const IMPUTATIONS: u32 = 6;
const EFFECT: f64 = 1.0;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x4D49_0003)
}

fn spec() -> ImputationSpec {
    ImputationSpec::new().with_imputations(IMPUTATIONS).with_iterations(4).with_seed(17)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(v(0), v(1))
}

/// `SplitMix64` uniform stream.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * w).cos()
    }
}

/// Treatment `t`, outcome `y = t + 0.7 z + 1.2 w + e`, confounder `z` and a predictor `w` of the
/// outcome and of its missingness; `y` is missing at random given `w`, `z` for one row in ten.
fn raw_columns(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Stream(seed);
    let (mut t, mut y, mut z, mut w) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let zi = rng.normal();
        let wi = rng.normal();
        let ti = f64::from(u8::from(rng.next() < 1.0 / (1.0 + (-0.8 * zi).exp())));
        let yi = EFFECT * ti + 0.7 * zi + 1.2 * wi + rng.normal();
        let p_missing = 1.0 / (1.0 + (-(1.2 * wi - 0.6)).exp());
        y.push(if rng.next() < p_missing { f64::NAN } else { yi });
        z.push(if i % 10 == 3 { f64::NAN } else { zi });
        t.push(ti);
        w.push(wi);
    }
    vec![t, y, z, w]
}

/// The registered detail of a `missing_policy_not_applicable` refusal.
fn refusal(error: &CausalError) -> Option<&str> {
    assert_eq!(error.reason_code(), Some("missing_policy_not_applicable"), "{error}");
    error.detail()
}

fn report_of(result: &StudyResult) -> &ImputationReport {
    let missing = result.missing_data().as_ref().expect("a missing-data report");
    assert_eq!(missing.policy().name(), "multiple_imputation");
    missing.imputation.as_ref().expect("an imputation report")
}

// ------------------------------------------------------------------ the hand-written reference

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * (1.0 + b.abs())
}

// ------------------------------------------------------------------ matching and stratification

// ------------------------------------------------------------------ graph-posterior mixtures

/// Mean, standard deviation and draw count of a result's effect posterior.
fn effect_summary(result: &StudyResult) -> (f64, f64, usize) {
    let posterior = result.posterior.as_ref().expect("an effect posterior");
    let column = posterior.effect_column().expect("an effect column");
    (posterior.summaries.mean[column], posterior.summaries.sd[column], posterior.draws.n_draws)
}

// ------------------------------------------------------------------ static mediation

// ------------------------------------------------------------------ graph selection per table

fn selection_study(table: &TabularData, posterior: GraphPosterior) -> antecedent::StudyBuilder {
    Study::tabular(table.clone())
        .graph_posterior(posterior)
        .query(query())
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(300).prior_scale(30.0),
        ))
        .refute(RefuteSuite::None)
}

#[test]
fn graph_selection_is_rerun_on_every_completed_table_and_the_posteriors_are_stacked() {
    antecedent::evidence_unit!("capability", "discovery.graph_selection_per_imputation");
    // `[t, y, z]` only: three variables are enumerated exactly.
    let values: Vec<Vec<f64>> = raw_columns(700, 59).into_iter().take(3).collect();
    let names = ["t", "y", "z"];
    let data = TabularData::from_f64_columns(
        names.iter().zip(&values).map(|(name, column)| (*name, column.as_slice())),
    )
    .unwrap();
    let variables = vec![v(0), v(1), v(2)];
    let selection =
        GraphSelectionPerImputation::new(BayesianDiscoverParams::default(), variables.clone());
    let result = estimate_with_graph_selection_per_imputation(
        &data,
        spec(),
        &selection,
        &ctx(),
        selection_study,
    )
    .unwrap();
    assert_eq!(result.unit().unwrap().record_id(), "discovery.graph_selection_per_imputation",);
    let report = report_of(&result);
    assert_eq!(report.pooling.as_ref(), "stacked_graph_posterior_rerun");
    assert_eq!(report.estimator.as_ref(), "bayesian.gcomp");
    assert_eq!(report.points.len(), IMPUTATIONS as usize);

    let prepared = selection.prepare(&data, spec(), &ctx()).unwrap();
    let calls = std::cell::Cell::new(0);
    for repetition in 1..=2 {
        let repeated = prepared
            .run(&ctx(), |table, posterior| {
                calls.set(calls.get() + 1);
                selection_study(table, posterior)
            })
            .unwrap();
        assert_eq!(calls.get(), repetition * IMPUTATIONS);
        assert!(repeated.posterior.is_none());
        assert_eq!(result.unit().unwrap().record_id(), repeated.unit().unwrap().record_id());
        let again = report_of(&repeated);
        assert_eq!(again.assumptions_digest, report.assumptions_digest);
        assert_eq!(again.points.len(), report.points.len());
        for (lhs, rhs) in again.points.iter().zip(report.points.iter()) {
            assert_eq!(lhs.to_bits(), rhs.to_bits());
        }
        assert_eq!(again.within.to_bits(), report.within.to_bits());
        assert_eq!(again.between.to_bits(), report.between.to_bits());
        assert_eq!(again.total.to_bits(), report.total.to_bits());
    }

    // The reference: the search and the effect study run separately on each completed table.
    let columns: Vec<ImputationColumn> = names
        .iter()
        .zip(&values)
        .map(|(name, column)| ImputationColumn::new(*name, column.clone()))
        .collect();
    let imputer = Imputer::new(columns, spec(), ImputationUnits::Rows).unwrap();
    let mut means = Vec::new();
    let mut table_draws = 0;
    for j in 0..spec().imputations {
        let table = imputer.impute(j, &ctx()).unwrap();
        let completed: Vec<Vec<f64>> = table.columns().iter().map(|c| c.to_vec()).collect();
        let completed = TabularData::from_f64_columns(
            names.iter().zip(&completed).map(|(name, column)| (*name, column.as_slice())),
        )
        .unwrap();
        let posterior = antecedent::discovery::discover_exact_dag_posterior(
            &completed,
            &variables,
            &BayesianDiscoverParams::default(),
            &ctx(),
        )
        .unwrap();
        let fit = selection_study(&completed, posterior).build().unwrap().run(&ctx()).unwrap();
        let (mean, _, draws) = effect_summary(&fit);
        table_draws = draws;
        means.push(mean);
    }
    assert!(result.posterior.is_none(), "unsupported composite draws must not be published");
    assert!(result.interval().is_none(), "the composite interval is not supported");
    let interval_refusal = GraphSelectionPerImputation::interval().unwrap_err();
    assert_eq!(interval_refusal.reason_code(), Some("route_not_supported"));
    assert_eq!(
        interval_refusal.detail(),
        Some(antecedent_core::reason_details::graph_selection_imputation::INTERVAL_NOT_MEASURED)
    );
    let effect = result.estimate().as_effect().unwrap();
    let pooled_mean = effect.ate;
    let pooled_sd = effect.uncertainty.analytic.se;
    let pooled_draws = table_draws * IMPUTATIONS as usize;
    let mean_of_completed_table_points = report.points.iter().sum::<f64>() / f64::from(IMPUTATIONS);
    assert!(
        close(pooled_mean, mean_of_completed_table_points, 1e-12),
        "a uniform mixture of equal-length posteriors gives each table the same weight"
    );
    let reference = means.iter().sum::<f64>() / means.len() as f64;
    let mc = 8.0 * pooled_sd / (pooled_draws as f64).sqrt();
    assert!((pooled_mean - reference).abs() < mc, "stacked {pooled_mean} against {reference}");
    assert!(report.between >= 0.0 && report.total >= report.within);

    // Variables out of column order cannot index the posterior's atoms.
    let shuffled =
        GraphSelectionPerImputation::new(BayesianDiscoverParams::default(), vec![v(1), v(0), v(2)]);
    let error = estimate_with_graph_selection_per_imputation(
        &data,
        spec(),
        &shuffled,
        &ctx(),
        selection_study,
    )
    .unwrap_err();
    refusal(&error);
}
