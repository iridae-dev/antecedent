# ADR 0048: Mechanism pooling

A parent mechanism and its contextual specializations (ADR 0047) are partially pooled by a
hierarchical normal model. Scalar pooling is the one-coordinate case of the joint route:
one route, `MechanismRevisionSession::pool`, one result type, `PooledMechanismSet`, one
artifact, `mechanism_revision_v1`, and one evidence gate. A joint belief is consumed by the
existing composition, decision and design-ranking routes; the pooling is not a second
hierarchical modelling framework.

## One request, one route

`MechanismRevisionSession::pool` takes a request that may carry a joint declaration. Without
it, the request pools each parameter on its own (the scalar case). With it, the same call
pools the contexts jointly over an ordered set of parameter coordinates. There is no second
entry point and no second public pooling type: the pooled result is `PooledMechanismSet`,
extended with the joint posterior.

A **coordinate** is a stable parameter identity: the output variable of a mechanism and one
parameter term of it (the intercept, or the coefficient on a named parent), the same
`ParameterId` composition uses. A joint declaration lists the coordinates as an ordered set.
Every index of every covariance, pooled vector and draw column refers to that order, and the
order is part of the premises and so of the artifact identity. The coordinates cover every
parameter of every pooled mechanism, because composition needs a mechanism's parameter law as
a vector over all of them. A list that omits one, repeats one or names one a member lacks is
refused.

A **member** is one context (the parent, and each specialization). In a joint pooling it is a
set of versions: for each pooled variable, the version of that variable's mechanism in that
context. The members' versions are the live versions of the session's lineage, the variable
at the same position agrees across members, and each specialization is the parent's quantity
in another population or regime. Parent and specialization relations and the lineage are
read, never restated.

## Admission

Pooling is admitted only when:

1. the revision declares the exchangeability of the specializations around the parent, under a
   named assumption;
2. each specialization is the parent's quantity in another population or regime, and differs
   in nothing but the context;
3. the evidence ledger admits a combination (`Combine`) of the members' evidence as pairwise
   independent: disjoint known observations and active sources. The ledger is asked on a
   copy, so the check never changes it.

An undeclared exchangeability, no specializations, a repeated version, a coordinate that
differs in more than the context, double-counted or undecidable evidence and a retired
source are each a typed refusal.

`check_pooling_admission` and `check_joint_pooling_admission` (in
`antecedent_contract::mechanism_revision`) share one private evidence function, so the two
gates cannot drift. A source that backs two versions of one member is the member's own
evidence and is counted once; a source shared between members is double counting. The replay
artifact stores the sources of each member, not only their union, because who owns which
source is a premise of the admission; a consumer holding the ledger asks about the members as
they were admitted, so a source moved from one member to another is refused rather than
absorbed into a union.

The likelihood factors over contexts, which states that the contexts' estimates are
independent given their parameters. That is what pairwise-independent admission establishes,
and it is the only dependence between contributing sources the route represents. Evidence
declared dependent (shared known or declared observations, a declared cross-context estimate
covariance) is refused. Nothing is pooled as if independent when it is not.

## The model

For contexts `u = 1..U` (the exchangeable set) and `d` coordinates, the summary data are the
context's estimate `y_u` (its fitted parameters) and its within-context covariance `V_u`
(`d x d`), taken as known:

```text
y_u | theta_u ~ Normal(theta_u, V_u)
theta_u | mu  ~ Normal(mu, T)           T the between-context covariance, declared, d x d
mu            ~ flat                    (ParentAndChildren)
mu            ~ Normal(y_0, V_0)        (ChildrenAroundParent; the parent is the prior of mu)
```

This is the multivariate normal hierarchical model with known covariances (Lindley and Smith,
1972, J. R. Stat. Soc. B 34:1-41; Gelman et al., 2013, Bayesian Data Analysis 3rd ed.,
chapter 5; van Houwelingen, Arends and Stijnen, 2002, Stat. Med. 21:589-624; Jackson, Riley
and White, 2011, Stat. Med. 30:2481-2498). With `S_u = V_u + T`, `B_u = T S_u^{-1}` (the own
weight matrix: `I` is no pooling, `0` is complete pooling) and
`Lambda = sum_u S_u^{-1} (+ V_0^{-1})`, the posterior is exact given `T` and the `V_u`:

```text
mu_hat    = Lambda^{-1} ( sum_u S_u^{-1} y_u (+ V_0^{-1} y_0) )        Cov(mu | y) = Lambda^{-1}
m_u       = B_u y_u + (I - B_u) mu_hat
Cov(theta_u | y)          = B_u V_u + (I - B_u) Lambda^{-1} (I - B_u)'
Cov(theta_u, theta_w | y) = (I - B_u) Lambda^{-1} (I - B_w)'            (u != w)
```

- The cross-context block is the covariance created by the common mean. It is zero only when
  no context shares the mean (`B = I`). The stacked `U d x U d` matrix is symmetric and
  positive semidefinite and is retained as the joint posterior of every parameter of every
  exchangeable context.
- With `d = 1` the model is the scalar pooling: own weight `tau^2 / (tau^2 + v)`, shrunk value
  `w y + (1 - w) mu_hat`, and a pooled interval of the pooled value plus or minus the normal
  quantile times its posterior standard error, which includes the uncertainty of the common
  mean. A diagonal `T` and diagonal `V_u` decouple the coordinates, and every coordinate is
  exactly the scalar pooling at its `tau^2`.
- Under `ChildrenAroundParent` the parent is returned unchanged with the numbers it came in
  with, the joint result covers the specializations only, and no covariance between the parent
  and a specialization is claimed: the parent's estimate is the prior of the common mean, not
  an exchangeable unit whose posterior is updated.
- The scalar route pools the residual scale on the log scale from the reported standard errors
  of `log sigma`; the joint route pools mean parameters and keeps each member's own residual
  scale. A finite-table (tabular) mechanism pools on the additive log-ratio scale with
  half-count continuity for a boundary probability, in the scalar route only.
- Linear algebra uses the existing kernels (`antecedent_stats::gram`,
  `covariance::symmetric_eigen`, `synthesis::random_effects_reml` and
  `random_effects_dersimonian_laird`). There is no new solver.

## The between-context covariance: fixed and estimated are two claims

The request names which claim it makes:

- **Fixed** (`BetweenContext::Fixed`): a full `d x d` matrix the analyst declares, under a
  named covariance declaration id. The pooled posterior is the exact posterior given it. This
  is the claim that is measured. `T` may be singular (a coordinate that does not vary between
  contexts, or perfectly correlated coordinates); `S_u = V_u + T` must be invertible.
- **Estimated diagonal** (`BetweenContext::EstimatedDiagonal`): each coordinate's `tau_k^2` is
  estimated from that coordinate's own estimates and variances by the scalar REML or
  DerSimonian-Laird routine (`TauTreatment::Reml` or `DerSimonianLaird`, whose
  method-of-moments form is `max(0, (Q - (k - 1)) / (W - sum w^2 / W))`), and
  `T = diag(tau_k^2)`. It is a plug-in: the result is labelled estimated, assumes no
  between-context correlation of the true parameters, understates its own uncertainty, and no
  coverage is claimed for it.
- A prior over `T` or an unrestricted covariance estimate is not offered, so nothing can be
  silently replaced by a fixed or an estimated value.

The covariance declaration id and the treatment are premises of the artifact.

## The within-context covariance: supplied or derived

`V_u` is declared per member, never inferred.

- **Derived:** assembled from the versions' own reported parameter covariances
  (`MechanismUncertainty`, which carries the full covariance among the coefficients of one
  mechanism), one block per variable in coordinate order. Blocks of different variables are
  zero only when the member declares them independent by design with a justification, or
  carry cross-mechanism covariance blocks the member supplies (`CrossCovarianceBlock`). A
  member with several variables and neither is refused: independence is never assumed.
- **Supplied:** the full `d x d` matrix over the coordinates, from a joint fit. It must
  reproduce each version's own reported marginal block; a contradiction is refused.

Every `V_u` and `T` is validated before use, in this order: dimension, finiteness, symmetry
within a relative tolerance, positive semidefiniteness. A failure is refused with the specific
detail, and the matrix is never repaired, symmetrized in place or regularized. `S_u` and
`Lambda` (and `V_0`) are factored by Cholesky, and a singular one is refused, never jittered.
Within-context covariances are the covariance of the estimator (`SamplingDistribution`) or of a
posterior (`Posterior`) according to the versions' declared meaning. All members and the result
use one meaning, and a mix is refused.

## How the joint result reaches composition

The pooled result is not a parameter list the caller reassembles. For each member the set
carries:

- `member_mechanisms(i)`: the pooled mechanisms of context `i`, one `MechanismInput` per
  variable, with the pooled means and with `uncertainty` equal to that variable's block of
  `Cov(theta_i | y)` (the full matrix with its off-diagonal, `Posterior` meaning);
- `dependence_for(i, composition_variables, independent_of)`: the
  `DependenceInput::CrossCovariance` for a composition of those variables, one block per pair
  taken from `Cov(theta_i | y)`. A pair with a variable the pooling does not cover is a zero
  block only when the caller lists that variable in `independent_of` (an explicit, recorded
  declaration); a variable that is neither pooled nor declared independent is refused.

Composition propagates the aligned law with its existing delta method, so the covariance among
the coefficients of a mechanism and between mechanisms reaches every composed contrast.
Nothing infers realized-outcome covariance from parameter covariance: the law is over
parameters, and composition separates parameter uncertainty from each mechanism's outcome
noise. Where a downstream consumer cannot represent the dependence, the route reports that
unmet obligation as a typed refusal and never drops the cross terms. The joint route supports
linear-Gaussian mechanisms. A tabular member is refused, because no covariance semantics of the
additive log-ratio cells are established for it, and the scalar route remains available for it.

## The pooled joint as a belief

`PooledMechanismSet::joint_law(members, draws, ctx)` publishes the joint posterior as an
aligned `DistributionArtifact` (joint alignment, semantic `parameter_posterior`, trust
`unverified`, equal weights) with one column per (member, coordinate). The column quantity is
the member's output `ScientificQuantity` with the parameter term as its functional
(`mechanism_parameter:<intercept|coefficient:parent>`), so a decision contract names its
inputs by the coordinates it reads and the rows stay aligned. The existing routes take it
unchanged: `decision.Contract` evaluates a nonlinear utility or a hard constraint over several
columns, and `DesignDecision.from_contract(prior=...)` and `rank_designs` value a candidate
study over it (`AlignedDecisionPriorWire`). No pooling-specific decision or valuation engine
exists. The value is the design-ranking route's, with every one of its checks, and is
conditional on the belief.

The draws are moment matched: `n` seeded standard normal rows are centred and whitened by
their own sample covariance and then mapped by a square root of the posterior covariance (from
the symmetric eigendecomposition, so a singular posterior is valid). The sample mean of the rows
is the pooled mean and their `1/n` sample covariance is the pooled joint covariance up to
rounding, so a decision whose utility is a quadratic of the coordinates reads the retained
covariance exactly, and only the tail behaviour of nonlinear and constrained functionals carries
sampling variability. Whitening needs more rows than columns, so `n > (members × coordinates)`;
this is the rank of the sample covariance, not a limit. The draw streams are keyed by the
pooling identity and the column, so they do not depend on the order of the members requested.

## Artifact and replay

`mechanism_revision_v1` carries `Pooling` (scalar) and `JointPooling` payloads beside `Stacked`
(ADR 0047). The premises record the lineage and the memberships; the ordered coordinates; every
member's versions, its ledger sources by member, its parameter estimates as bit patterns and its
within-context covariance with how it was declared; the between-context treatment, covariance
(bits) and declaration id; the exchangeability and its assumption; the covariance meaning; the
numerical configuration; and the admission identity. The result records the pooled means, the
joint posterior and each member's own weight matrix as bits. The premises digest covers all of
it, so a changed covariance entry, coordinate, evidence membership, assumption or estimate
changes the digest.

The independent consumer recomputes the premises digest, rebuilds the lineage, replays the
pooling from the stored premises with the same kernels, and requires identical bits. Given a
ledger, it re-checks the member evidence as admitted. A resealed edit is caught by the retained
digest and the replay, and an unresealed one by the stored digest. Historical replay (what was
computed) and current standing (what the ledger and the lineage say now) stay distinct:
consumption never changes a ledger, and standing is read by revalidation.

## Evidence, identification and revalidation

Pooling creates no causal identification standing. It is a statistical realization of pooled
parameters under a declared exchangeability, and a claim resting on pooled versions is
model-conditional (`RevisionRoute::ModelConditional`) and depends on every version of every
member. A claim made through `PooledMechanismSet::claim` is `recompute` when a source of any
member's evidence is superseded, replaced or updated, `withdrawn` when it is withdrawn or
retired, and `still_valid` when it does not rest on the pooled versions
(`RevisionVerification`, ADR 0047). A different `T` or `V_u` is a different pooling with a
different admission identity, and the caller recomputes its claims against the new pooled set.

## Refusals and resources

Refusal details live in `contract/reason_details.toml` under the `mechanism_revision` family,
under existing reason codes: covariance missing, wrong shape, not finite, not symmetric, not
positive semidefinite or singular; coordinates incompatible; dependence unsupported; family
unsupported; representation unsupported; and draws invalid. The evidence conditions keep the
`pooling_*` details. Never: substituting independence, regularizing a covariance, symmetrizing
in place, or discarding a cross covariance.

There are no constant limits on the number of coordinates, contexts or draws. The work of a
pooling (`O(U d^3)` to factor the `S_u`, `O((U d)^2 d)` for the joint matrix) and of a joint law
(`O(n (U d)^2 + (U d)^3)`), and the memory of the joint matrix and the draws, are quoted and
admitted from the execution's budget and admission pool (`admit_execution_quote`) before
anything is allocated, and a quote the execution cannot admit is refused with its stop code.
Cancellation is polled per member and per block of rows and reports
`mechanism_revision.cancelled`, never a partial result.

## Claims

Numerical verification (exact given the covariances), posterior uncertainty (the retained
covariance) and empirical measurement are three separate statements and are not merged.

- Scalar pooling claims that the pooled value plus or minus the normal quantile times its
  posterior standard error covers that context's parameter, at a declared between-context
  variance.
- The joint point is the pooled mean vector and joint posterior covariance, exact given the
  declared covariances, with no sampling claim.
- The joint region is the 95% ellipsoid of the pooled posterior of a context's coefficient
  vector, `{theta : (theta - m)' C^{-1} (theta - m) <= chi2_{d,0.95}}`. It is claimed to cover
  that context's realized parameters at a declared fixed `T`, and the within-context
  covariances are estimates taken as known, so the finite-sample shortfall is the plug-in one.
- The joint decision is the decision a nonlinear contract makes over the pooled joint belief,
  claimed to attain the planted optimum at the declared design.
- An estimated diagonal `T` is not scored and carries no coverage claim. The published joint
  law is labelled as not measured; the claim above is the unit's measurement, not a
  per-artifact statement.
- A joint pooling's claims are its own: the scalar route's coverage is not inherited.

## Bounds of the route

The route is a bounded family: known covariances, a declared fixed or plug-in diagonal
between-context covariance, and linear-Gaussian mechanisms. Estimating a full between-context
covariance, uncertainty over it, finite-table covariance semantics and a joint pooling of the
residual scale are refused by name.
