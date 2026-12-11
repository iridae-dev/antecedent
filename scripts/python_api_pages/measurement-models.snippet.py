from antecedent import measurement_models as mm
from antecedent.outcomes import require_success

# A noisy test with declared sensitivity and specificity measures a latent condition.
model = mm.MeasurementModel(
    indicator=mm.MeasurementVariable(
        "schema:test_positive", "noisy_misclassified", "unit"
    ),
    construct=mm.MeasurementVariable("construct:infected", "latent_scientific", "unit"),
    parameters=mm.BinaryParameters(
        (mm.BinaryRates(0.9, 0.8, 1e-4, 4e-4),), min_youden=0.1
    ),
    population_id="cohort",
    regime_id="observational",
    evidence=mm.ParameterEvidence.declared("lab"),
)
analysis = mm.AnalysisBinding(
    construct_id="construct:infected", population_id="cohort", regime_id="observational"
)
prepared = mm.prepare_measurement_model(
    model, analysis, mm.BinaryPrevalenceData(410, 1000)
)

estimate = require_success(prepared.estimate())
print(estimate.point, estimate.naive_point)
assert abs(estimate.point - 0.3) < 1e-9  # corrected; the recorded rate is 0.41
