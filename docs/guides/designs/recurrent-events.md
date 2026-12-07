# Recurrent events in an ordinary study

`antecedent.recurrent.prepare` turns fully observed, bounded event histories into one outcome
per unit, then compiles the ordinary average-effect study. `estimand="count"` counts all events
while eligible during the declared window; `estimand="first_event"` is one if any such event
occurred. More than one event in a period is supported. These answer different questions.

Supply numeric baseline columns with one row per unit, unique unit names, increasing period
boundaries, nonnegative integer counts, and unit-by-period `at_risk` and `observed` masks. State
`independent_units=True`, `within_unit_dependence="arbitrary"`, and `risk_is_outcome=True`.
The last declaration means that changes in eligibility are part of the outcome under study.
An off-risk period is fully observed and ineligible, not a censored period. The native preparer
refuses incomplete follow-up, events outside the risk set, duplicate units and unsupported
independence declarations. It cannot verify the caller's eligibility, observation, sampling or
causal assumptions. It does not fit an event process or account for censoring.

The returned `PreparedRecurrentStudy.study` is an ordinary prepared analysis. Its native data
snapshot binds the caller-attested source snapshot, the complete checked preparation identity and a
declaration of the boundaries and outcome premises. The program identity remains independent
of the data, while changing source preparation changes the data snapshot identity. The wrapper
adds no recurrent-specific interval, coverage result, or calibration: any uncertainty is from
the ordinary downstream estimator under its own assumptions.
