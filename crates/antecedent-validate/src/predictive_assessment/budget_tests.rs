//! Diagnostic bin and level counts once refused outright are decided by the execution
//! context's budgets: a context with a small budget refuses, and the default budgets admit.

use super::*;
use antecedent_core::ExecutionContext;

const EXHAUSTED: &str = "execution_resource_limit";

fn key(i: u64) -> ObservationKey {
    ObservationKey::from_key("budget-test", &i.to_le_bytes())
}

fn target() -> PredictiveTarget {
    PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "mmHg")
}

fn predictor(name: &str, laws: Vec<ForecastLaw>) -> PredictorLaws {
    PredictorLaws {
        name: name.to_owned(),
        source: LawSource::Native { model: name.to_owned() },
        target: target(),
        laws,
        fit: FitDeclaration::NotFitted,
    }
}

fn spec(
    outcomes: Vec<Outcome>,
    predictors: Vec<PredictorLaws>,
    score: ScoreKind,
) -> PredictiveAssessmentSpec {
    PredictiveAssessmentSpec::new(
        RealizedObservations {
            target: target(),
            ids: (0..outcomes.len() as u64).map(key).collect(),
            outcomes,
        },
        predictors,
        ValidationDesign::HeldOutSplit,
        vec![score],
    )
}

fn refused(spec: &PredictiveAssessmentSpec, ctx: &ExecutionContext) -> (String, String) {
    let error = assess_predictive_laws(spec, ctx).expect_err("the request must be refused");
    (error.reason_code().to_owned(), error.detail().to_owned())
}

#[test]
fn bins_and_levels_are_charged_to_the_context_budgets() {
    let mut request = spec(
        vec![Outcome::Real(0.1); 5],
        vec![predictor("a", vec![ForecastLaw::gaussian(0.0, 1.0); 5])],
        ScoreKind::Crps,
    );
    request.pit_bins = 100_001;
    request.interval_levels = (1..=300).map(|i| f64::from(i) / 301.0).collect();
    let ctx = ExecutionContext::for_tests(7);
    assert!(assess_predictive_laws(&request, &ctx).is_ok());
    let small = ctx.with_fit_work_limit(1_000);
    assert_eq!(
        refused(&request, &small),
        (EXHAUSTED.to_owned(), detail::RESOURCE_LIMIT_EXCEEDED.to_owned())
    );
    let tight = ExecutionContext::for_tests(7).with_memory_limit(Some(1_024));
    assert_eq!(
        refused(&request, &tight),
        (EXHAUSTED.to_owned(), detail::RESOURCE_LIMIT_EXCEEDED.to_owned())
    );
    let window: Vec<f64> = (0..50).map(|i| f64::from(i) / 50.0).collect();
    assert!(distribution_drift(&window, &window, 100_001).is_ok());
    assert!(distribution_drift(&window, &window, 1).is_err());
}

#[test]
fn the_diagnostics_of_the_former_largest_request_fit_the_default_fit_work_limit() {
    let (work, bytes) = super::calibration::diagnostic_cost(1 << 24, 100_000, 100_000, 256);
    assert!(work > ExecutionContext::DEFAULT_COMPOSITION_WORK_LIMIT);
    assert!(work <= ExecutionContext::DEFAULT_FIT_WORK_LIMIT);
    assert!(ExecutionContext::for_tests(7).memory_limit_bytes().is_none_or(|limit| bytes <= limit));
}
