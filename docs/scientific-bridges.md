# Scientific bridges

A claim answers a question about one scientific quantity. A consumer often asks
about another: the construct a measurement stands for, the behavior a stated
preference predicts, the terminal outcome a surrogate tracks, the causal
quantity a prediction approximates, the response a parameter encodes, the
utility an endpoint is scored against. The claim does not answer those
questions by being renamed. A **bridge** is the explicit, separately identified
derivation that states the extra assumptions under which the source answers the
downstream question. Declare one whenever a result about one quantity is about to
feed a decision, a composition or a report about another. The
[experiment-to-next-study tutorial](tutorials/experiment-to-next-study.md) declares
a bridge between an experiment's estimand and a retained response; the
[Python section](#python) below shows the calls.

A bridge produces a *new* claim. The source claim is not modified and stays
separately inspectable; the derived claim has its own identity (it binds the
contract, every declared assumption and the source claim identity), its own
provenance chain, and a handoff receipt that lists what the bridge did not
establish. A bridge of a point claim carries **one mean** (the plug-in value of the mapping); where the source claim
declares a standard error and the mapping declares its uncertainty and its dependence on the source, it also
carries the [propagated variance](#propagated-uncertainty-of-a-point-source) of that mean. The interval of that
mean is a separate, scoped request (below) that needs the source claim's standard error. A bridge whose
source is the aligned draws of a posterior or a predictive law carries **those draws**
([Bridges of distributions](#bridges-of-distributions)). Fixed affine maps also carry sharp
identified sets and jointly aligned outcome laws.

## The contract

| Part | What it states |
|---|---|
| kind | one of six bridges (below) |
| source and target | the full `ScientificQuantity` coordinate and the *class* of each (construct, measured outcome, stated preference, realized behavior, surrogate, terminal outcome, predictive quantity, causal quantity, parameter, response, endpoint, utility) |
| value kinds | what kind of object the source value is and the consumer requires |
| evidence scope | the population and regime the bridge's own evidence (validation trials, measurement model, linkage study) was established for |
| mapping | identity, a declared affine map, the trial-level least-squares line, or a binary-misclassification correction |
| mapping uncertainty | optional: the variances of a declared affine map's intercept and slope and their covariance; absent is an exact map |
| source dependence | optional: the source estimate and the mapping declared independent (naming the evidence), or the covariance of the slope estimator and the source estimator; absent is not a declaration of independence |
| estimand bridge | optional: the translation of an experiment's population, window, dose, duration and exposure regime into the bridge's target, with the recency and spend differences |
| assumptions | declared, each with an identity, a statement and the evidence it rests on |
| transportability premise | required when the evidence scope is not the claim's population and regime |

## The six bridges

| Bridge | Principal assumption | Mapping | Independent truth in the tests |
|---|---|---|---|
| latent construct and measured outcome | the measurement model, named by its identity | Rogan-Gladen inversion and its forward map | 0.31 recorded at sensitivity 0.9, specificity 0.8 is 11/70 latent |
| stated preference and realized behavior | a behavioral linkage | identity, or a declared calibration | stated 0.5 under calibration 0.6 is 0.3 |
| surrogate and terminal outcome | validation of the surrogate | trial-level least squares inside the validated range | four trials: slope 0.92, intercept 0.06, 0.8 maps to 0.796 |
| predictive quantity and causal quantity | a named identification | identity | association 0.54 refused, standardized effect 0.30 bridged |
| model parameter and intervention response | the parameter's interpretation | declared affine contrast | coefficient 2.5, contrast +0.4 is 1.0 |
| scientific endpoint and decision utility | a declared utility function | declared affine utility | 0.3 at 30,000 per unit is 9,000 |

An affine map of a mean is exact for the mean of the mapped quantity because
expectation commutes with affine maps. A nonlinear map is not the map of the mean:
`g(E[X]) != E[g(X)]`. The bridge never reports `g` of the mean as the mean of `g(X)`; a
nonlinear map of a bridged point value asks for the second-moment expectation of the
propagated law (below) and refuses a mean alone.

## Refusals

Every refusal has a registered reason code, a `scientific_bridge.*` detail and
the declaration or evidence that would support the request; the remedies are listed under
[scientific bridge refusals](reference/refusal-codes.md#scientific-bridges).

| Request | Code | Detail |
|---|---|---|
| association as intervention | `bridge_substitution_refused` | `association_as_intervention` |
| proxy as construct | `proxy_offered_as_construct` | `proxy_as_construct` |
| stated preference as realized behavior | `bridge_substitution_refused` | `stated_preference_as_realized_behavior` |
| predictive importance as causal effect | `bridge_substitution_refused` | `predictive_importance_as_causal_effect` (closed) |
| model score as probability | `bridge_substitution_refused` | `model_score_as_probability` (closed) |
| scientific endpoint as utility | `bridge_substitution_refused` | `scientific_endpoint_as_utility` |
| a missing assumption | `bridge_assumption_missing` | `assumption_missing`, `assumption_evidence_missing` |
| a transported bridge without its premise | `bridge_assumption_missing` | `transport_premise_missing` |
| population, regime, horizon, conditioning, quantity or units mismatch | `bridge_binding_mismatch` | `population_mismatch`, `regime_mismatch`, ... |
| validation minimums not met, an extrapolated surrogate effect, an unattainable recorded prevalence | `bridge_mapping_not_supported` | `validation_trials_too_few`, `outside_validated_range`, `outside_attainable_range`, ... |
| a mean, law, posterior, identified set or joint law where another is required | `bridge_substitution_refused` | `value_kind_substitution` |
| an interval of a bridged claim with no level named, or a posterior or joint law | `route_not_supported` | `interval_not_supported` |
| an interval of a bridged value with no source standard error | `required_option_missing` | `interval_source_uncertainty_required` |
| an interval of a map the construction does not cover | `route_not_supported` | `interval_scope_outside_measured` |
| draws offered by an associational, refused, bounded or incomplete claim | `bridge_mapping_not_supported` | `source_not_draws` |
| sampling, bootstrap or empirical draws supplied to a posterior or predictive declaration | `distribution_meaning_mismatch` | `draws_meaning_mismatch` |
| draws that are independent marginals | `joint_law_required` | `draws_not_aligned` |
| draws that are non-finite, constant under a declared covariance, or a target that repeats a coordinate of the table | `scientific_bridge_invalid` | `draws_unusable` |
| draws outside the validated surrogate range, or no admissible rates for a recorded prevalence | `bridge_mapping_not_supported` | `draws_outside_domain` |
| an uncertain map, a trial-level line or a correction with no declared dependence on the source | `sampling_dependence_unknown` | `source_dependence_missing` |
| a trial-level line or a correction that declares its mapping uncertainty a second time | `scientific_bridge_invalid` | `mapping_uncertainty_invalid` |
| a declared covariance no joint law has | `bridge_mapping_not_supported` | `dependence_not_a_covariance` |
| a bridge mapping with no chain expression offered as a chain stage | `route_not_supported` | `chain_stage_not_affine` |
| a point source with a standard error through an uncertain map with no declared dependence (or the reverse), or a propagation requested of a trial-level line or correction with none | `sampling_dependence_unknown` / `bridge_assumption_missing` | `source_dependence_missing`, `mapping_uncertainty_missing` |
| a propagation requested of a source that declared no standard error, or a negative or non-finite one | `scientific_bridge_invalid` | `source_variance_invalid` |
| a nonlinear map of a bridged mean alone, or an exponential of a law that is not declared normal | `bridge_mapping_not_supported` | `nonlinear_mean_not_expectation`, `nonlinear_law_insufficient` |
| a point correction that declares a slope covariance | `scientific_bridge_invalid` | `source_dependence_invalid` |

The two closed pairs refuse whatever is declared: no calibration bridge is
supported for a model score, and no assumption turns the importance of a feature
in a predictive model into a causal effect. Ask the causal question directly.

## Mean, law, posterior, set, joint law

A mean, a predictive law, a posterior, an identified set and a joint outcome
law are not interchangeable, and no bridge relaxes that rule. A bridge carries
a value of one kind to a quantity of the same kind. A point mean and the aligned
draws of a posterior or a predictive law have executed routes. Fixed affine bridges also carry identified sets and jointly aligned outcomes. A consumer that requires a law from a bridged
mean is refused at `BridgedClaim::require_value_kind`, and one that requires a
mean from bridged draws at `BridgedDistributionClaim::require_value_kind`.

## Bridges of distributions

When the source is a posterior or a predictive law, the claim is a table of aligned draws (a column
of a `DistributionArtifact` whose rows are joint realizations), and so is the bridged claim: the
same table with the bridged column in place of the source column. Row `i` of the output is the
image of row `i` of the input, every other column keeps its place, and the table's alignment
identity is the source's, so the bridged column still pairs by index with every column it was
sampled with. A bridge that broke the pairing would silently turn a joint law into marginals, so
independent marginals are refused.

A distribution's meaning must agree with both endpoint declarations. Fixed identity and affine
maps preserve the declared `posterior`, `predictive_law`, `bootstrap` or `estimator_sampling`
meaning and locate input columns by their quantity coordinates. A fixed joint-outcome image
uses paired empirical, interventional-predictive or posterior-predictive outcomes.

For a fitted trial-level line and a bootstrap source, each draw uses a new pairs bootstrap
of the validation trials. Declare `SourceDependence.independent(evidence)` when the source
estimate comes from a separate study. To estimate the mean surrogate effect on the same
trials that fit the line, declare `SourceDependence.shared_trial_mean(evidence)` and use
`prepared.shared_trial_bootstrap_source(draws, seed=seed)`. The bridge regenerates the trial
indices from that seed and checks each source mean against its corresponding refit. Every
refit must satisfy the declared validation thresholds and contain its source value within
the resampled surrogate range. The resulting distribution reports an uncalibrated spread.

What each mapping adds to the spread of its source:

| Mapping | Draws |
| --- | --- |
| identity, declared affine with no mapping uncertainty | exact: `a + b m` for each draw `m`, bit for bit |
| declared affine with mapping uncertainty | each row draws the intercept `a` and slope `b` from their declared normal law, conditionally on that row's source draw through the declared covariance `c` of the slope and the source estimate |
| trial-level line, `k >= 5` trials | the Student-t law of the least-squares coefficients on `k - 2` degrees of freedom (a scale mixture, one `sqrt(nu / chi2_nu)` per row), covariance `s^2 (X'X)^-1`; a predictive law adds the trial residual `s`; every draw must lie in the validated range, and a law is neither truncated nor extrapolated |
| measurement correction | sensitivity and specificity drawn from Beta laws of their declared means and variances, redrawn per row until the pair makes the recorded prevalence attainable (`1 - Sp <= q <= Se`, Youden above its minimum); a row no rates produce is refused |

The source's spread comes only from its draws and the mapping's spread only from the mapping, so
neither is counted twice: the only link is the declared dependence. A trial-level line or a
correction takes its uncertainty from its own evidence and so declares none a second time, and an
uncertain map that declares no dependence is refused rather than assumed independent. For a normal
mapping law the moments of the bridged draws are those of `a + b M` under the trivariate covariance
`[[Va, d, 0], [d, Vb, c], [0, c, V]]`: mean `a0 + b0 mu + c` and variance
`Va + mu^2 Vb + b0^2 V + 2 mu b0 c + 2 mu d + Vb V + c^2`, which is the delta-method variance of
`BridgeContract::propagate_affine_uncertainty` (exact here). The coefficients are drawn from a
deterministic stream of the seed, so the mapped table is a function of the contract, the source
table and the seed.

The bridged table is read as an `uncalibrated_spread` with calibration `not_measured`. An interval is
requested through the same calibration lookup as the interval of a bridged mean, on the mean twin
of the bridge at the source's mean with the standard deviation of the draws as the source standard
error. A map with uncertain coefficients (propagated by draws, which no construction here covers) and
a declared slope-source covariance (the records were measured with independent evidence) are refused
`interval_scope_outside_measured`; a design outside a record is reported with its calibration status. The declared assumptions stay unresolved
obligations, together with the assumption that the mapping's evidence is independent of the other
columns of the table, which the bridge cannot check.

### As a stage of a propagation chain

`BridgedDistribution::chain_stage` expresses every bridge of draws as a measurement-mapping stage of
a propagation chain. The stage reads columns of one aligned draw table, the source draws and the
draws of the mapping the bridge made, and reproduces the bridged column row by row (bit for bit on
the same draws), so a chain of bridge, transport and utility propagates the source, the mapping and
every later stage jointly: the utility is the mean of the utility of each joint draw and not the
utility of the mean.

| Bridge | Columns the stage reads | Stage |
| --- | --- | --- |
| identity, declared or trial-fitted line (mean) | source, slope, intercept | `source * slope + intercept`, the coefficients as inputs |
| predictive law through a trial-level line | source, slope, intercept, residual | `source * slope + intercept + residual` |
| measurement correction, measured to latent | source, sensitivity, specificity | `(q + sp - 1) / (se + sp - 1)` |
| measurement correction, latent to measured | source, sensitivity, specificity | `se * p + (1 - sp) * (1 - p)` |

The residual of a predictive law is an input of its own that declares its own disturbance factor, so
the stage adds the new trial's residual variance to the mean line's spread once; it shares only the
Student-t scale with the coefficients, a parameter of the mapping. The correction is an expression
stage: a ratio over aligned draws of the rates and the observed rate. The division is guarded and
never silent. A chain refuses a denominator whose draws reach zero or cross it, or whose magnitude
falls below the model's smallest supported Youden index
(`propagation_chain.denominator_not_bounded`), and a corrected rate outside `[0, 1]` is refused
(`propagation_chain.stage_left_domain`), not clipped. The rates were drawn conditionally on each
row's source draw (the recorded value must be attainable), so the source and the rates declare that
conditioning as a shared model factor, and the rates declare the mapping as a shared parameter
factor: evidence that two stages share is declared, not counted twice. A declared slope covariance
enters the chain as a shared factor of the source and the slope, as before. In Python the same
formulas are written with `antecedent.propagation_chain.expression`, `term_*` and `divide`.

### As a node of a composition bundle

A bridge artifact is a `scientific_bridge` bundle node, replayed by its own consumer. A bridge of
draws publishes the bridged aligned table (`law = joint_draw`, trust `unverified`, the digest a
decision over it retains), so a decision result rests on the bridge node as on a distribution; a
decision computed over another realization of the bridge, or a bridge of a table other than the
distribution upstream of it, is refused `composition_bundle.tampered_quantity`. A bridged mean
publishes `mean_only`. An `observation_query` node is replayed through the observation-query
consumer and a parameter-redraw query publishes its aligned draws the same way; a
`propagation_chain` node is replayed stage by stage and publishes its answer's value and spread (the
record keeps summaries, not the output column).

## Propagated uncertainty of a point source

A bridge whose source is a single number (a point claim and the standard error declared with it) maps
that number to the plug-in value `g(x)`, which stays the value of the claim. When the mapping carries
uncertainty of its own, the plug-in value alone hides it, so the claim also carries the first-order
(delta-method) propagated variance and mean of the bridged quantity. For a source value `x`, a source
variance `V = se^2` and a declared covariance `c` of the slope estimator and the source estimator:

| Mapping | Propagated variance | Propagated mean |
|---|---|---|
| declared affine `a + b x`, with the declared mapping uncertainty and source dependence | `Va + x^2 Vb + b^2 V + 2 x b c + 2 x Cov(a, b) + Vb V + c^2` | `a + b x + c` |
| trial-level line | the same formula at the least-squares moments `Vb = s^2 / Sxx`, `Va = s^2 (1/k + xbar^2 / Sxx)`, `Cov(a, b) = -s^2 xbar / Sxx`: the variance of the fitted mean line `s^2 (1/k + (x - xbar)^2 / Sxx)` plus the source terms (a new trial's residual is a predictive quantity and is not included) | `a + b x + c` |
| binary-misclassification correction | `(V + p^2 Var(Se) + (1 - p)^2 Var(Sp)) / J^2` measured to latent; `J^2 V + x^2 Var(Se) + (1 - x)^2 Var(Sp)` latent to measured; `J = Se + Sp - 1` | the plug-in value |
| a nonlinear map `g` of the bridged quantity (`square`) | `E[g(X)]` from the second moment of the propagated law: `E[X^2] = mean^2 + variance`, reported beside `g(mean)` | the bias-corrected `E[g(X)]` |

The variance is **not an interval**. It is recorded on the claim as an uncertainty component labelled
`uncalibrated_spread`, calibration `not_measured`: it is a first-order propagation that no coverage record
measured. The interval of the bridged value stays a separate, scoped request, reported with its calibration
status (below), and an affine map that declares uncertainty is no exact transform of the source interval, so its
interval request refuses `interval_scope_outside_measured`.

The dependence is never assumed. An affine map that declares its uncertainty must declare how the source
estimate depends on it (independent with named evidence, or a covariance), and the reverse; the propagation
refuses `source_dependence_missing` or `mapping_uncertainty_missing` and names the declaration that would
support it. A trial-level line and a correction take their uncertainty from their own evidence and declare none
a second time; a correction declares only independence (it has no slope estimator). A trial-level line or
correction whose contract declares no dependence keeps its measured interval route and carries no propagated
variance; asking for it refuses `source_dependence_missing`. A covariance whose square exceeds the product of
the slope variance and the source variance has no joint law and is refused `dependence_not_a_covariance`.

The standard error enters the claim identity when a variance is propagated (a claim propagated from another
standard error is another claim), and a bridge that carries no propagation keeps its identity.

## Transport

A surrogate relationship validated in one population and used in another needs
its own transportability premise. The contract states it: the relation the
bridge uses is the same in the claim's population and regime as in the one it
was established for, with an identity and the evidence it rests on. Without it
the bridge is refused naming the premise; with it the derived claim is labelled
transported and the premise travels as an unresolved obligation. The premise is
a declaration. The bridge performs no selection-diagram derivation of
invariance, and a transported value is never presented as native evidence.

## Lifecycle

`PreparedScientificBridge::prepare` checks the contract once, before any
number is formed. `derive` with a refreshed source claim about the same
quantity keeps the contract, its identity, the assumptions and the verdict and
recomputes the value, the fit and the claim identity; it refuses a claim about
another quantity or units. `with_contract` is the only way assumptions, mapping
or scope change and re-runs every check. A refused derivation or replacement
leaves the prepared bridge as it was. A withdrawn or superseded source makes the
derived claim inapplicable and preserves its history.

## Artifact

`scientific_bridge_v1` stores the contract (with the full measurement model
where a correction is used, and the mapping uncertainty, source dependence and
estimand bridge where declared), the source claim as the bridge saw it and the
derived identity, value and fit. A contract that declares any of the three, a
bridge of draws, and a point bridge that carries a propagated variance (which stores
the source standard error as its bit pattern, the nonlinear map when one was asked for,
and the propagated mean and variance) are written in format version 2 under the feature
marker `scientific_bridge_extended_v1`; every other bridge keeps its version-1 bytes and
identity, and a version-1 reader refuses version 2 before interpreting its
payload. A consumer derives a propagated variance again from the stored standard error and map
and requires the propagated mean, variance, nonlinear expectation and the claim identity to
equal the stored bits. A bridge of draws embeds the source draw table, the seed of the mapping's
random stream and the summary of the mapped table; the consumer maps the stored
draws again and requires the contract identity, claim identity, mean, variance,
draw count, alignment and the digest of the mapped table to equal the stored
values bit for bit. A consumer rebuilds both, applies every
support check again, derives the claim again and requires the stored values to
match bit for bit, against an identity it retained independently of the bytes.
Replay protects against corruption, unsealed edits and resealed edits that
change the answer. It does not protect against a producer that seals a bridge
whose declared assumptions are false: those are declarations.

## Python

`antecedent.scientific_bridge` builds the contract and presents the result; every check,
mapping, identity and refusal is Rust's.

```python
from antecedent import scientific_bridge as sb
from antecedent.outcomes import require_success

bridge = sb.prepare_scientific_bridge(contract)      # checks before any number is formed
claim = require_success(bridge.derive(sb.SourceClaim.declared("biomarker-effect", 0.8, surrogate)))
claim.value, claim.fit.r_squared, claim.unresolved   # 0.796, 529/535, ("assumption:validation",)
exported = claim.export("surrogate-bridge")
again = sb.consume_scientific_bridge_artifact(bytes(exported), exported.expectation.identity)
claim.require_value_kind("predictive_law")            # raises: value_kind_substitution
claim.interval().refusal                              # route_not_supported (no level named)

claim = require_success(bridge.derive(
    sb.SourceClaim.declared("biomarker-effect", 0.8, surrogate, standard_error=0.1)
))
claim.interval(0.95)                                  # the interval of the bridged value, with
                                                      # its calibration status

claim = require_success(uncertain_bridge.derive(      # a mapping that declares its uncertainty
    sb.SourceClaim.declared("intent", 0.5, stated, standard_error=0.05, nonlinear="square")
))
claim.value                                           # the plug-in value
claim.propagated_variance, claim.propagated_mean      # delta-method variance; E[g(X)] for the square
claim.propagated_uncertainty().value.reading          # "uncalibrated_spread" (calibration "not_measured")
```

`derive`, `interval`, `propagated_uncertainty`, `freshness` and
`consume_scientific_bridge_artifact` return an `Outcome`: a refusal is in `.refusal` rather than
raised, and `require_success` raises it instead. `prepare_scientific_bridge` and
`require_value_kind` raise `ScientificBridgeRefusal` directly. The contract's construction (the
`BridgeContract`, its `ScientificQuantity` source and target, a `TrialLevelMapping` and an
`Assumption`) is shown in full in the `antecedent.scientific_bridge` module docstring.

A bridge of draws is prepared with `prepare_distribution_bridge` and bridges a
`JointDistributionArtifact` (the `consume_scientific_bridge_artifact` of its export returns a
`ConsumedBridgeDistribution`):

```python
contract = sb.BridgeContract(
    ..., mapping=sb.AffineMapping(intercept=0.5, slope=2.0),
    mapping_uncertainty=sb.MappingUncertainty("calibration-fit", slope_variance=0.04),
    source_dependence=sb.SourceDependence.independent("disjoint-samples"),
    source_value="posterior", target_value="posterior",
)
bridged = require_success(sb.prepare_distribution_bridge(contract).derive(posterior_draws, seed=7))
bridged.distribution()        # the aligned draws of the terminal outcome
bridged.reading               # "uncalibrated_spread"
parts = bridged.chain_stage("terminal")   # sources and a measurement-mapping stage for pc.propagate
                                          # (an affine map, a predictive line or a correction)
bridged.interval(0.95).refusal  # uncertain coefficients: interval_scope_outside_measured
```

Refusals are `ScientificBridgeRefusal` (a `CausalUnsupportedError`) with `reason_code`, `detail`
and `remedy`. A mean-valued bridged claim retains its target quantity and can reach
`Contract.evaluate` and `InverseQuery.evaluate` directly when its units, population, regime
and functional meaning match the consumer. `claim.as_mean_source()` exposes the canonical
`results.MeanSource` explicitly. The handoff remains point-only; see
[producer-consumer-matrix.md](producer-consumer-matrix.md).

## Interval of a bridged value

A bridged value is a function of the source estimate and of what the mapping
was estimated from, so its interval has two parts, both stated and nothing
else: the source claim's **declared standard error** (a declared point value
states none, so the request refuses without one) and the mapping's own
estimation uncertainty.

| Mapping | Interval | Reference |
| --- | --- | --- |
| identity, declared affine | the source interval mapped (ends ordered); the map is declared exact | normal |
| trial-level line, `k` validation trials | `value +- t * sqrt(s^2 (1 + 1/k + (x - xbar)^2 / Sxx) + slope^2 se^2)`, the prediction interval of a new trial's terminal effect | Student-t, `k - 2` degrees of freedom |
| binary-misclassification correction | delta method: `Var(p) = (se_q^2 + p^2 Var(Se) + (1 - p)^2 Var(Sp)) / J^2`, `J = Se + Sp - 1`, clipped to `[0, 1]` | normal |

An identity or affine map adds no uncertainty and nothing to measure, so its
interval is supported as an exact transform of the declared source interval.
An estimating mapping's interval is reported with its calibration status, read
from the shipped coverage table: `calibrated` only where a current record
measured the construction. The coverage design spans surrogate bridges over 15,
20 and 40 validation trials and corrections with rates estimated from 100, 200
and 400 validation units, at level 0.95. A correction with a Youden index below
0.3 or a rate standard error above 0.05 is outside the construction and refuses
(`interval_scope_outside_measured`). The trial
effects are treated as exact points, as the mapping does; the declared
assumptions of the bridge stay unresolved obligations; invariance across
populations is a declared premise; none of this is individual-level surrogacy.
The interval is not stored in the artifact: the source standard error is held
beside the derived result and is supplied again to a consumer that wants it.

## What is not supported

No propagated variance read as an interval or as a calibrated uncertainty, no assumed independence of the
source and an uncertain mapping, no nonlinear map of a mean alone. No interval outside the constructed range or without the source standard error (for a
bridge of draws: none for an uncertain map or a declared source-mapping covariance),
no associational claim as a source, no truncation or extrapolation of draws
outside a mapping's validated range, no calibration of a model score, no individual-level
surrogacy, no extrapolation of a trial-level relationship beyond the validated
range, no differential measurement error without the claim's arm.

## Patient-level surrogate identification

A parallel randomized trial can identify an interval for the probability of terminal benefit among patients whose binary surrogate would improve with treatment. The endpoints must both be observed for each patient. The patient-level target requires consistency, no interference, positive individual random assignment, complete follow-up, and monotonicity of the surrogate. Under monotonicity the difference in surrogate prevalence identifies the proportion of improvers, which must be positive. The calculation uses the within-arm joint distributions of the surrogate and terminal endpoint. Even identical joint arm distributions can allow distinct probabilities of individual terminal benefit.

```python
from antecedent.outcomes import require_success
from antecedent.patient_surrogate import (
    PatientSurrogateDesign,
    PopulationJointSurrogateLaw,
    compile_patient_surrogate,
)

design = PatientSurrogateDesign(
    trial_id="adjunct-study",
    population="enrolled-adults",
    surrogate="early_response",
    outcome="terminal_benefit",
    surrogate_visit=1,
    outcome_visit=4,
    control="standard",
    treatment="adjunct",
    consistency_and_no_interference=True,
    randomized_exchangeability=True,
    complete_joint_follow_up=True,
    monotone_surrogate=True,
)
law = PopulationJointSurrogateLaw("declared-joint-laws", (3, 0, 1, 0), (0, 0, 1, 3))
plan = require_success(compile_patient_surrogate(design, law))
result = require_success(plan.execute())
assert result.bounds == (2 / 3, 1.0)
assert require_success(result.decide(2, 3)).reading == "all_at_or_above"
assert require_success(result.decide(4, 5)).reading == "ambiguous"
```

For the declared exact arm laws the whole interval comprises compatible population values. The exact-rational comparison includes equality at a threshold. Complete finite patient rows yield empirical plug-in bounds, which require additional sampling inference before they can support a population decision. A portable export preserves the named trial, its premises and joint evidence together with the bounds and program identity.

[Frangakis and Rubin, Principal Stratification in Causal Inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC4137767/)

### Intervals when the mapping is estimated

For a posterior interval, supply one joint posterior table with the source functional and deviations from the reference intercept and slope. The intercept deviation has the target units. The slope deviation has the quotient of target and source units. For every row Antecedent computes `(a + delta_a) + (b + delta_b) * x` and retains its weight. The two weighted inverse-CDF quantiles define the equal-tailed interval. A discrete posterior can assign more than the requested mass to that closed interval. Both probabilities are available in the result.

```python
plan = sb.compile_posterior_bridge_interval(
    contract, posterior, intercept_shift=offset, slope_shift=slope,
    domain=(0.0, 3.0), level=0.50,
)
interval = require_success(plan.execute())
decision_plan = plan.compile_threshold(contract.target, 0.0)
decision = require_success(decision_plan.execute())
```

For example, mapped values of 0, 4 and 12 with probabilities 0.50, 0.25 and 0.25 give endpoints of 0 and 4 at level 0.50. The attained mass is 0.75. A cutoff of 0 returns `unresolved`, since the posterior assigns mass to the cutoff. The decision retains the source interval identity and the `posterior_credible` reading.

For a sampling interval, the target is the estimated trial-level terminal effect at the mean surrogate effect. Use `SharedValidationTrials()` when the mean and regression use the same trials. Use `IndependentTrialStudy(study_id, surrogate_effects)` when a separately sampled series supplies the mean. In the first design, each validation-pair resample supplies both the source mean and the fitted regression. In the second, independent streams resample the source trials and the validation pairs. The percentile endpoints are computed from the resulting refitted values.

```python
plan = sb.compile_trial_bridge_confidence_interval(
    contract, sb.SharedValidationTrials(), replicates=399, level=0.95, seed=167,
    release_design="shared_uniform_gaussian_v1",
)
interval = require_success(plan.execute())
```

The release-design argument declares the independently sampled validation-pair law, with a uniform surrogate effect on [−1, 1] and a terminal effect equal to 0.1 plus 0.9 times the surrogate plus Gaussian noise with standard deviation 0.35. For separate source evidence, `independent_shifted_uniform_v1` also declares an equally sized independent uniform source sample on [−0.25, 0.75]. Publication requires a current record for that declaration, the refit settings and the exact measured sample size. The calibration counts a refused replicate as a miss. The interval carries the record and its digest. A three-way threshold decision reports `above` or `below` when the entire interval is strictly on that side, and `unresolved` otherwise. Its calibration field describes the decision procedure separately. Both programs export retained artifacts for fresh-process replay with the expected program and result identities. If a historical artifact replays numerically and its coverage record is no longer current, the interval and threshold decision report `sampling_nominal`.

## Held-out preference-to-behavior example

The [held-out preference bridge example](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/heldout_preference_bridge.py)
uses four distinct sets of synthetic row identities: paired observations to fit a
preference-to-behavior relation, target-population held-out behavior for its
predictive check, paired survey-measurement validation, and the target survey.
The conditional behavior rates in the fit rows are 1/4 and 3/4. The held-out Brier
score is 3/16, calculated from actual distinct rows; the predictive assessment
checks the fit identities for overlap and its artifact replays the score.

The measurement model estimates sensitivity and specificity from its separate
paired validation rows, then transports those rates under an explicit invariance
declaration to correct the target survey. Its artifact replays the correction. The
example retains the measurement artifact and its independent byte identity. The
measurement bridge replays its correction and the original transport declaration,
checks the transport and target model identities, and binds the resulting point and
standard error to the bridge source. A separate retained receipt preserves those
producer inputs for replay; the ordinary bridge export alone does not. The survey is supplied
as `BinaryPrevalenceRows`, so the measurement producer binds each participant key and response
into its artifact and exposes canonical observation IDs on replay. The example compares those
IDs with the behavior-fit declaration. The producer also retains the paired calibration
participants and checks that their reference/recorded values reproduce the fitted error rates
and variances, refusing shared survey/calibration rows. Aggregate-only measurement artifacts
retain unknown row provenance, and behavior-fit identities remain a declaration: this comparison
does not authenticate the fitted mapping or establish currentness.
The scientific bridge maps the corrected preference mean to a behavior mean
under a separate, unresolved cross-population behavioral premise. It carries the
measurement estimate's delta-method standard error and fitted conditional-rate
uncertainty, including the negative covariance between the fitted intercept and
slope. Independence of the source and mapping estimators is explicitly declared
from the disjoint row sets. The replayed bridge reports their propagated spread;
the affine decision uses the bridged point. In this fixed fixture the corrected preference
and bridged behavior means are both 1/2, so an offer with utility `behavior - 0.45`
beats a zero-utility hold by 0.05.

A held-out score is a check on the supplied cases, not proof of invariance or
causality. The propagated spread is uncalibrated and is not a posterior or an interval. The
decision remains point-based and does not use this variance; the measurement-to-bridge
source is a replayed point and standard error, not a law. This example does not validate
the assumptions. An overlapping fit, incompatible target scope, absent measurement
invariance, missing dependence declaration or mismatched transport premise receives its
existing typed refusal.

The existing shared-trial bootstrap is a different supported dependence route. It retains
caller-supplied pairs of trial-level surrogate and terminal effects in the bridge contract,
resamples the same trial pairs for the source mean and fitted line, and checks their replicate
alignment on replay. Those input pairs are declared trial summaries. The participant-level route below uses
original survey, validation, and behavior observations.

## Joint inference from shared measurement and behavior observations

Use `finite_joint_decision` when the evidence includes original partially observed
categorical rows and the model has an explicit finite set of joint hypotheses.
Give each hypothesis one complete joint probability table per population and a
prior weight. A participant contributes one row with a stable namespace and key.
For example, one participant can carry both a paired validation response and a
behavioral outcome in that row. The compiler sums the full joint probabilities
compatible with each row's observed fields, under the declared sampling and
missingness premises.

When providing the measurement bridge receipt, pass its independently retained
byte identity and a mapping from the reference construct and recorded indicator
to the joint table's variables and levels. The compiler replays measurement and
transport, reconciles the original survey and paired validation rows, and requires
each hypothesis to preserve the transported conditional measurement rates. Each
population keeps its own joint table. Rates and outcome probabilities may vary
across hypotheses, which share one set of posterior weights.

The decision reads the named event probabilities as aligned posterior parameters.
Each row contains the probabilities from the same hypothesis, so evaluating a
nonlinear utility uses their joint uncertainty. This is inference under the
declared finite observational model. Retain the returned receipt bytes and their
identity separately. `consume_finite_joint_decision` replays the original transport,
measurements, joint posterior, and compiled decision in a fresh worker. The
[conformance case](../python/tests/test_joint_measurement_bridge.py) checks this
workflow against independent enumeration and exercises changed transport, duplicate
participant, changed observation, and receipt-integrity refusals.

For current use, pass the independently retained decision receipt and existing
ledger sources to `register_finite_joint_decision`. A measurement-backed model
requires `survey` and `calibration` sources for their exact replayed participants.
Its `transport` source uses `Lineage.transform(calibration, transport_identity)`
with the identity from the retained transport receipt. Supply an `observations`
source for participants who contribute fields outside the survey and calibration
records. A participant in both calibration and behavior appears in both source
declarations. The ledger records shared observations as reuse and the joint
likelihood still accounts for that participant once. A model without a measurement
receipt uses only `observations`.

Retain the returned binding identity separately and call
`current_finite_joint_decision` with the trusted ledger head. The check refuses
when a required source is withdrawn or superseded. The host serializes the
current-use check and publication with ledger writes. Historical consumption of
the retained receipt remains available after withdrawal.

## Continuous, hierarchical and mixed-outcome joint inference

Use `joint_participant_decision` when the model has continuous parameters, group-level
parameters, or fields that mix categorical behavior with Gaussian measurements. Declare a
`support` of retained prior draws or an exactly weighted deterministic grid. Each support point
gives its continuous `parameters`, one joint `cells` law over the categorical fields and, for
each Gaussian field, a `[mean, sd]` pair in every categorical cell. A participant contributes
one joint likelihood term at each point: the cell probabilities compatible with its observed
categorical fields, each multiplied by the Gaussian densities of its observed measurements.
Absent fields are marginalized under the declared missingness assumption. The Gaussian fields
are conditionally independent given the categorical cell, so a participant's measurements
multiply their per-cell densities. Categorical levels are JSON integers; a value written `1.0` is
read as a measurement and refused as an observed level outside the declared variable.

A `hierarchy` names exchangeable `groups`, states why they are exchangeable, and gives each
hyperparameter point a population law over the support. Every group has its own parameter, which
is integrated out exactly; `prior` then weights the hyperparameter points. Delivered rows pair a
hyperparameter point with a support point for `target_group`, or for a new group drawn from the
population when no target group is named. A hierarchy without an exchangeability assumption and
a row whose group is not declared are refused.

Projections read categorical event probabilities (`level`), Gaussian means (`mean`) or declared
continuous `parameter` values. Every posterior row projects the same support point, so the
compiled decision evaluates a nonlinear utility on each aligned row and weights it by the exact
posterior mass. The result is conditional on the declared model and makes no identification or
calibration claim.

Evidence comes from one or more `sources`: a measurement survey, behavioral log, trial arm,
choice responses or validation sample. Each source names its identity `namespace`, the model
fields it records and its participant rows. The evidence ledger decides which sources share
participants by stable identity before any number is formed. With
`composition="joint_participants"` a participant seen by several sources is merged into one row,
shared fields must agree, and the participant contributes a single likelihood term. Pooling the
sources as independent would count that participant once per source, so `"independent_sources"`
is refused whenever any participant is shared. Sources in different namespaces cannot be
compared by identity and are refused unless a `disjoint_assumption` states why they cannot share
people. A participant row that disagrees across sources and an unsupported field kind are also
refused.

`joint_participant_decision` returns the decision and its receipt, like `finite_joint_decision`.
Retain the receipt bytes and their identity separately.
`consume_joint_participant_decision` replays the sources, composition, posterior and compiled
decision in a fresh worker, and `joint_participant_composition` reads the number of participants,
source rows and the shared-participant count for each source pair from a replayed receipt.
`register_joint_participant_decision` links the receipt to the evidence-ledger sources that hold
each source's participants, and `current_joint_participant_decision` replays it only while that
ledger standing is still current, as `register_finite_joint_decision` does. The
[conformance case](../python/tests/test_joint_participant_inference.py) checks the posterior
against brute-force enumeration over support points and group parameters, shows that naive
per-source pooling double counts a shared participant, and exercises the refusals above.

### Weighted draw identity and replay

Posterior and predictive bridges bind explicitly supplied weights in row order,
including uniform weights. The v2 draw digest also binds distribution meaning,
ordered scientific coordinates and each coordinate’s support. An absent support
mask and an all-supported mask have the same meaning.
Rebuild older posterior and predictive bridges from the original aligned source and declaration
before reuse. Replay rejects the old claim because its digest omitted these inputs.
Sampling bridges already bind the serialized replicate table.

A bridge can summarize nonuniformly weighted draws, but the plain chain stage
cannot carry their weights, so `chain_stage` refuses these rows. A bridged
transport decision over weighted posterior or predictive draws drops rows of zero
mass and re-weights the rest in the chain, so its decision summarizes the weighted
law. Sampling replicates stay refused.
