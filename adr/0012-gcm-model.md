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

## Counterfactuals

Counterfactuals abduce exogenous noise once and reuse it across action overlays,
recording `NoiseInferenceKind` on results. Exogenous noise is retained in a `NoiseTable`
and replayed through the same compiled model under an overlay. The per-node precedence is
shared with forward sampling, so replay never clones the model per draw or coalition.
Streaming counterfactual summaries match retained-draw aggregates.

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
  mechanism-change then compare the regimes. Unsupervised regime search is not part of
  the library (ADR 0014 owns regime refinement of supplied labels).

## Mediation and path-specific effects

- Linear temporal mediation is the natural-effect estimator surface.
- Nonparametric path-specific identification ships through `PathSpecificIdentifier`
  (recanting, surgery and general identification) with `functional.effect`. The model's
  `path_decompose` contribution stays linear-Gaussian.
