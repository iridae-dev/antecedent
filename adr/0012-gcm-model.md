# ADR 0012: Compiled SCM, counterfactuals, attribution and regimes

## Compiled model and overlays

The graphical causal model fits mechanisms on a graph and samples under interventions and
counterfactual worlds. Cloning the structural model per intervention, or walking the
semantic graph per draw, is forbidden on the hot path.

- Each DAG compiles once into a `CompiledCausalModel`: topological order, parent gather
  plans and a mechanism store.
- Interventions are immutable `InterventionOverlay` views. The model is never cloned per
  world or per draw.
- Mechanisms dispatch through monomorphized or enum kernels, never trait-object-per-scalar.
- Nonlinear mechanism families are typed `MechanismSlot` variants. Tree ensembles fit
  through the learner contract and are stored as a provider-independent tree map, so the
  hot path stays an enum kernel and a saved model evaluates without any ML provider. An
  additive-noise family keeps exact residual abduction; a categorical family uses the
  `U(0,1)` inverse CDF with posterior abduction. Candidate sets, per-node constraints,
  declared validation splits and the resulting scores are part of the assignment record.
- Programmable interventions are typed value expressions (`ValueExpr`) attached to a node,
  either as a transform of its generated value or as an assignment replacing its
  mechanism. They compile to postfix column programs stored on the overlay and run by one
  executor inside the per-node precedence, so forward sampling, conditional sampling, the
  do-samplers, noise replay and counterfactual evaluation share their meaning. Reads of
  other variables join the graph's parent edges to fix the evaluation order. A cycle, an
  unknown or undeclared read, a type that does not fit the node and conflicting
  directives are coded refusals.

## Provider-supplied conditional laws

A conditional law supplied by a provider is an executable mechanism, a `MechanismSlot::Dynamic`
over a `DynamicMechanism`, and enters a compiled model like any other mechanism. The
provider's declaration (ADR 0025) is the one declaration of the law, and its contents are
specified there. The model reads from it:

- the parents, in order, and for each parent the domain over which the law is valid;
- the output support, declared by the provider and never inferred from training rows, because
  rows show where the law was fitted, not where it is valid;
- the atoms of an otherwise continuous law, and whether the support is discrete (finite
  levels, or integer-valued without bound), because the abduction of a value with positive
  mass differs from that of a continuous value;
- the operations the law supplies, which are the provider's declared capabilities (a mean, a
  sample, a CDF, a quantile, a density);
- how its disturbance couples across worlds (see Counterfactuals);
- what the provider says stays invariant across regimes or populations. This is information
  carried on the declaration and is never read as an admission: transport and regime
  admissions come only from the analyst's request.

Execution:

- A provider law runs on the sampling path under interventions through the same per-node
  precedence as every other mechanism.
- A parent value outside its declared domain, or a value outside the output support, is a
  typed refusal at intervention, sampling and abduction. The law is never evaluated outside
  its declared region.
- A closed-form question uses declared forms only when every mechanism in the composition has
  one. A law whose declared form is linear-Gaussian or a finite table (`MechanismForm`)
  enters the closed-form composition, so the do-law, the intervals and stacking apply to it.
  A law with a declared form and no executor is a declared mechanism and needs the analyst's
  acknowledgement like any other declared mechanism.
- A law with an executor and no closed form is answered by sampling through the compiled
  model, and the result reports its Monte Carlo standard error and draw count. An interval
  that needs parameter uncertainty is not available through an executed law, because the
  executor exposes no parameters; the refusal names that reason.
- An operation the law did not declare is a typed refusal naming the mechanism and the
  operation. It is never synthesised from another operation: a density is not assumed
  standard normal, a CDF is not built from samples, and a mean is not drawn from a sample
  unless the law declares it.
- A provider law keeps its origin. Pooling, refitting or revising never turns it into a fitted
  mechanism: a refit accepts a provider law only with the same declaration and a fresh
  receipt, and an operation that would rebuild it as a fitted mechanism refuses.

## Counterfactuals

Counterfactuals abduce exogenous noise once and reuse it across action overlays,
recording `NoiseInferenceKind` on results. Exogenous noise is retained in a `NoiseTable`
and replayed through the same compiled model under an overlay. The per-node precedence is
shared with forward sampling, so replay never clones the model per draw or coalition.
Streaming counterfactual summaries match retained-draw aggregates.

A counterfactual through a provider law requires an explicitly declared disturbance coupling
(`DisturbanceCoupling`), because a law's operations do not determine how its disturbance is
shared across worlds. Each coupling has one meaning:

- **Additive residual.** The disturbance is the residual about the conditional mean. The
  coupling asserts that the residual law does not depend on the parents, so it is admissible
  only on an unbounded real output, and verification probes the claim. The law must supply a
  mean and a sample, and forward draws take the residual from the law at a declared reference
  point.
- **Rank-preserving.** The disturbance is a unit-uniform rank, and the law must supply a CDF
  and a quantile. Forward evaluation is the quantile at that rank. Abduction of a continuous
  value is the distribution function, checked by replaying the rank through the quantile.
  Abduction of a value with positive mass (finite levels, integer support, declared atoms) is
  a draw from the rank interval of that value, labelled as a posterior draw rather than an
  inversion.
- **None.** The law declares no coupling. Forward sampling and exact replay of the same draws
  work, and abduction is a typed refusal.

A coupling is never inferred from the operations a law happens to supply, since the same
operations are consistent with different couplings and each gives a different counterfactual.

These rules bind a law that enters through a provider declaration. A dynamic mechanism bound
without one is a development mechanism: it keeps the additive-noise behaviour it documents,
its disturbance is the additive residual, it carries no provider identity, and it gains no
standing from running.

## Observation queries

An observation query on a continuous joint law conditions it on a value, on a linear
aggregate of its coordinates, or on an interval, and returns a conditional law with its own
identity. A linear aggregate is built from declared aggregate operators (a sum, a mean, an
end-of-window value over a declared window), not from an ad hoc expression. Conditioning on a
value or aggregate of a Gaussian law is exact. Interval evidence and non-Gaussian laws are
computed by sampling, and the Monte Carlo error is reported with the conditional law.

## Attribution

Attribution explains distribution change, unit change and mechanism change, with Shapley
and path decompositions, robust variants, posterior contribution blocks and graph-sensitive
root-cause ranking. It lives in `antecedent-attribution`, and the facade and Python bind
the same Rust entry points as the model.

- Exact Shapley methods enforce `max_exact_components`. Monte Carlo modes always report
  their budget and standard error. Coalition evaluations use a semantic cache under
  `ExecutionContext.cache_policy`.
- Mechanism-change detection is a separate API from attribution.
- Robust attribution uses regression hybrids rather than full density estimation.
- Anomaly attribution APIs are kept.
- Across regimes, the caller supplies the `RegimeAssignment`; attribution and
  mechanism-change then compare the regimes. ADR 0014 owns where regimes come from.

## Mediation and path-specific effects

- Linear temporal mediation is the natural-effect estimator surface.
- Nonparametric path-specific identification ships through `PathSpecificIdentifier`
  (recanting, surgery and general identification) with `functional.effect`. The model's
  `path_decompose` contribution stays linear-Gaussian.
