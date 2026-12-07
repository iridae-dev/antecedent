# ADR 0048: Multivariate partial pooling of mechanisms

- Status: Accepted
- Date: 2026-12-08

## Context

ADR 0047 partially pools a parent mechanism and its contextual specializations one scalar at a
time. Each intercept and coefficient is shrunk on its own from its reported variance, so the
pooled mechanism's parameter covariance is diagonal. Three things the data and the model carry
are lost:

- the covariance between the coefficients of one mechanism (a fitted intercept and slope are
  correlated, and so are the coefficients of two mechanisms fitted on one dataset);
- the covariance between the true parameters of one context, which is the reason a context's
  evidence about one coefficient can inform another;
- the covariance between contexts, which is created by the common mean they are shrunk to and
  which a decision over several contexts depends on.

Composition (`PosteriorDependence`), the scientific distribution interface
(`DistributionArtifact`, aligned joint draws) and the decision and design-ranking contracts
(`DecisionContract`, `AlignedDecisionPriorWire`) already represent joint parameter laws. What is
missing is the pooling that produces one, and the rules that keep it honest. This decision adds
exactly that to the existing lifecycle. It is not a second hierarchical modelling framework: the
route is the one `MechanismRevisionSession::pool`, the evidence rules are the unchanged
ledger admission of ADR 0047, the artifact is `mechanism_revision_v1`, and a joint belief is
consumed by the existing decision and ranking routes.

## Decision

### One request, one route

`MechanismRevisionSession::pool` takes a request that may carry a *joint declaration*. Without
it the request means what it meant: the scalar pooling of ADR 0047, byte for byte (numerics,
identities, artifacts, refusals). With it the same call pools the contexts jointly over an
ordered set of parameter coordinates. There is no second entry point and no second public
pooling type: the pooled result is the existing `PooledMechanismSet`, extended with the joint
posterior.

A **coordinate** is a stable parameter identity: the output variable of a mechanism and one
parameter term of it (the intercept, or the coefficient on a named parent), the same
`ParameterId` composition uses. The declaration lists the coordinates as an ordered set. Every
index of every covariance, every pooled vector and every draw column refers to that order; the
order is part of the premises and so of the artifact identity, and two requests that differ only
in the order of the same coordinates are different requests with different identities. The
coordinates must cover every parameter of every pooled mechanism (each intercept and each
coefficient): a mechanism's parameter law is a vector over all of them, and composition needs
that vector. A coordinate list that omits one, repeats one, or names one a member does not have
is refused (`joint_pooling_coordinates_incompatible`).

A **member** is one context (the parent, and each specialization) and in a joint pooling it is
one *set of versions*: for each pooled variable, the version of that variable's mechanism in
that context. The members' versions are the live versions of the session's lineage; the variable
of the version at the same position agrees across members and each specialization is the
parent's quantity in another population or regime (the existing coordinate rule, applied per
variable). Parent/specialization relations and the lineage are read, never restated.

### Contract extension

In `antecedent_contract::mechanism_revision` (next to `check_pooling_admission`):

- `JointPoolingCoordinate` (a variable and a parameter term, both as plain identities, so the
  contract crate does not depend on the model crate) and `JointPoolingDeclaration` (the ordered
  coordinates, the declared between-context covariance treatment, the named covariance
  declaration id);
- `JointPoolingMember` (the versions and output quantities of one context, its ledger sources,
  and whether its within-context covariance is *supplied* or *derived* and with what cross
  declaration);
- `check_joint_pooling_admission`: runs the unchanged ledger admission of `check_pooling_admission`
  on the members' evidence (every refusal of ADR 0047 applies unweakened: undeclared
  exchangeability, no specializations, a repeated version, a coordinate that differs in more than
  the context, double-counted or undecidable evidence, a retired source), and adds the refusals
  that belong to the joint claim (below). The evidence part is one private function both gates
  call, so the two cannot drift. A source that backs two versions of one member is the member's
  own evidence and is counted once; a source shared between *members* is double counting and
  refused, as before.
- `JointPoolingAdmission`: what the gate granted (the `PoolingAdmission`, the coordinates, the
  covariance declaration id) with a canonical identity.

No existing struct gains a field and no existing function changes behaviour; the extension is new
types and a new function.

### The model

For contexts `u = 1..U` (the exchangeable set) and `d` coordinates, the summary data are the
context's estimate `y_u` (the vector of its fitted parameters) and its within-context
covariance `V_u` (`d x d`), taken as known:

```text
y_u | theta_u ~ Normal(theta_u, V_u)
theta_u | mu  ~ Normal(mu, T)           T the between-context covariance, declared, d x d
mu            ~ flat                    (ParentAndChildren)
mu            ~ Normal(y_0, V_0)        (ChildrenAroundParent; the parent is the prior of mu)
```

This is the multivariate normal hierarchical model with known covariances (Lindley and Smith,
1972, J. R. Stat. Soc. B 34:1-41; Gelman, Carlin, Stern, Dunson, Vehtari and Rubin, 2013,
Bayesian Data Analysis 3rd ed., chapter 5 and section 3.5; the multivariate random-effects
meta-analysis of van Houwelingen, Arends and Stijnen, 2002, Stat. Med. 21:589-624, and Jackson,
Riley and White, 2011, Stat. Med. 30:2481-2498, with the between-study covariance fixed). With
`S_u = V_u + T`, `B_u = T S_u^{-1}` (the own weight matrix; `I` is no pooling, `0` complete
pooling) and `Lambda = sum_u S_u^{-1} (+ V_0^{-1})`, the posterior is exact given `T` and the
`V_u`:

```text
mu_hat    = Lambda^{-1} ( sum_u S_u^{-1} y_u (+ V_0^{-1} y_0) )        Cov(mu | y) = Lambda^{-1}
m_u       = B_u y_u + (I - B_u) mu_hat
Cov(theta_u | y)          = B_u V_u + (I - B_u) Lambda^{-1} (I - B_u)'
Cov(theta_u, theta_w | y) = (I - B_u) Lambda^{-1} (I - B_w)'            (u != w)
```

The cross-context block is the covariance created by the common mean; it is zero only when no
context shares the mean (`B = I`). The stacked `U d x U d` matrix is symmetric and positive
semidefinite and is retained as the *joint posterior* of every parameter of every exchangeable
context. The scalar route of ADR 0047 is the case `d = 1`; a diagonal `T` and diagonal `V_u`
decouple the coordinates and every coordinate is exactly the scalar pooling at its fixed
`tau^2` (verification item 1). Under `ChildrenAroundParent` the parent is returned unchanged with
the numbers it came in with (as in the scalar route), the joint result covers the specializations
only, and no covariance between the parent and a specialization is claimed or reported: the model
treats the parent's estimate as the prior of the common mean, not as an exchangeable unit whose
posterior is updated.

Linear algebra uses the existing kernels: `antecedent_stats::gram` (Cholesky, solve, invert),
`antecedent_stats::covariance::symmetric_eigen` (validation and the square root of a
semidefinite matrix) and `antecedent_stats::synthesis::random_effects_reml` and
`random_effects_dersimonian_laird` for the estimated diagonal below. There is no new solver.

### The between-context covariance: fixed, estimated and uncertain are three claims

Fixed, estimated and uncertain covariance are scientifically distinct and the request names
which it makes:

- **Fixed** (`BetweenContext::Fixed`): a full `d x d` matrix the analyst declares, under a named
  covariance declaration id. The pooled posterior is the exact posterior given it. This is the
  claim that is measured (coverage of the joint posterior) at a declared value. `T` may be
  singular (a coordinate that does not vary between contexts, or perfectly correlated
  coordinates); `S_u = V_u + T` must be invertible.
- **Estimated diagonal** (`BetweenContext::EstimatedDiagonal`): each coordinate's `tau_k^2` is
  estimated from that coordinate's own estimates and variances by the scalar REML or
  DerSimonian-Laird routine (`TauTreatment::Reml` or `DerSimonianLaird`) and `T = diag(tau_k^2)`.
  It is a plug-in: the result is labelled estimated, assumes no between-context correlation of
  the true parameters, understates its own uncertainty, and *no coverage is claimed for it*
  (as for the scalar plug-in of ADR 0047). It reduces to the scalar route with the same treatment
  coordinate by coordinate.
- **Uncertain** (a prior over `T`, or an unrestricted covariance estimate): not part of this
  decision. A request for it is refused with `joint_pooling_covariance_treatment_unsupported`;
  nothing is silently replaced by a fixed or an estimated value. It is a separate extension.

The covariance declaration id and the treatment are premises of the artifact.

### The within-context covariance: supplied or derived

`V_u` is declared per member, one of two ways, never inferred:

- **Derived**: assembled from the versions' own reported parameter covariances
  (`MechanismUncertainty`, which already carries the full covariance among the coefficients of
  one mechanism): one block per variable, in coordinate order. Blocks of different variables are
  zero only when the member declares them *independent by design* with a justification, or carry
  the cross-mechanism covariance blocks the member supplies (`CrossCovarianceBlock`, the type
  composition already uses). A member with several variables and neither is refused
  (`joint_pooling_covariance_missing`): independence is never assumed.
- **Supplied**: the full `d x d` matrix over the coordinates, from a joint fit. It must reproduce
  each version's own reported marginal block (the rule composition applies to a joint law:
  `uncertainty_marginal_inconsistent_with_joint`); a contradiction is refused.

Every `V_u` and `T` is validated before use, in this order: dimension (`d x d` for the declared
coordinates), finiteness, symmetry within a relative tolerance, positive semidefiniteness; a
failure is refused with the specific detail and the matrix is never repaired, symmetrized in
place or regularized. `S_u` and `Lambda` (and `V_0` where used) are factored by Cholesky; a
failure is `joint_pooling_covariance_singular` (invertibility is required there), never a jitter.
Within-context covariances are read as the covariance of the *estimator* (`SamplingDistribution`)
or of a posterior (`Posterior`) according to the versions' declared meaning; all members and the
result use one meaning and a mix is refused (the composition rule).

### Dependence between contributing evidence

The likelihood above factors over contexts, which is the statement that the contexts' estimates
are independent given their parameters. That is what the ledger's pairwise-independent
`StatisticalPooling` admission establishes, and it is the only dependence between contributing
sources the route represents. A member (or the ledger) declaring that contexts' evidence is
dependent (shared observations that are known or declared, a declared cross-context estimate
covariance) is refused with `joint_pooling_dependence_unsupported`; shared observations the
ledger can decide are refused as `pooling_evidence_double_counted` and undecidable overlap as
`pooling_evidence_overlap_unknown`, as in ADR 0047. Nothing is pooled as if independent when it
is not.

### How the joint result reaches composition

The pooled result is not a parameter list the caller reassembles. For each member the set
carries:

- `member_mechanisms(i)`: the pooled mechanisms of context `i`, one `MechanismInput` per variable,
  with the pooled means and with `uncertainty` equal to that variable's block of
  `Cov(theta_i | y)` (the *full* matrix, with its off-diagonal, `Posterior` meaning); the
  residual scale is the member's own (the joint route pools mean parameters; the scalar route
  still pools `log sigma`);
- `dependence_for(i, composition_variables, independent_of)`: the `DependenceInput::CrossCovariance`
  for a composition of those variables, one block per pair taken from `Cov(theta_i | y)`. A pair
  with a variable the pooling does not cover is a zero block only when the caller lists that
  variable in `independent_of` (an explicit, recorded declaration); a variable that is neither
  pooled nor declared independent is refused (`joint_pooling_representation_unsupported`).

Composition then propagates the aligned law with its existing delta method, so the covariance
among the coefficients of a mechanism and between mechanisms reaches every composed contrast
(verification item 4). Nothing infers realized-outcome covariance from parameter covariance: the
law is over parameters, and the composition already separates parameter uncertainty from the
outcome noise of each mechanism. Where a downstream consumer cannot represent the dependence
(a finite-table mechanism, whose parameter law is point-only; a composition variable the pooling
does not cover and the caller has not declared independent), the route reports that unmet
obligation as a typed refusal and never drops the cross terms. The joint route supports
linear-Gaussian mechanisms; a tabular member is refused (`joint_pooling_family_unsupported`)
because no covariance semantics of the additive log-ratio cells are established for it, and the
scalar route remains available for it.

### Scientific distributions and design ranking: the pooled joint as a belief

`PooledMechanismSet::joint_law(members, draws, ctx)` publishes the joint posterior as an aligned
`DistributionArtifact` (joint alignment, semantic `parameter_posterior`, calibration
`not_measured`, trust `unverified`, equal weights) with one column per (member, coordinate): the
column quantity is the member's output `ScientificQuantity` with the parameter term as its
functional (`mechanism_parameter:<intercept|coefficient:parent>`), so a decision contract names
its inputs by the coordinates it reads and the rows stay aligned. This is the representation the
existing routes already take: `decision.Contract` evaluates a nonlinear utility or a hard
constraint over several of its columns, and `DesignDecision.from_contract(prior=...)` and
`rank_designs` value a candidate study over it (`AlignedDecisionPriorWire`). No pooling-specific
decision or valuation engine exists or is added; the value is the design-ranking route's, with
every one of its checks, and is conditional on the belief.

The draws are *moment matched*: `n` seeded standard normal rows are centred and whitened by their
own sample covariance and then mapped by a square root of the posterior covariance (from the
symmetric eigendecomposition, so a singular posterior is valid), so that the sample mean of the
rows is the pooled mean and their `1/n` sample covariance is the pooled joint covariance up to
rounding. A decision whose utility is a quadratic of the coordinates therefore reads the retained
covariance exactly (`E[x_a x_b] = m_a m_b + C_ab`), with sampling variability only in the tail
behaviour of nonlinear and constrained functionals. Whitening needs more rows than columns, so `n >
(members x coordinates)` is required (`joint_pooling_draws_invalid` otherwise): this bound is the
rank of the sample covariance, not a limit. The draw streams are keyed by the pooling identity and
the column, so they do not depend on the order of the members requested.

### Artifact and replay

`mechanism_revision_v1` gains one payload variant, `JointPooling`, beside `Pooling` and
`Stacked` (a wire enum; the existing payloads and their identities are byte-identical). Its
premises record: the lineage and the memberships as before; the ordered coordinates; every
member's versions, its ledger sources by member, its parameter estimates as bit patterns and
its within-context covariance with how it was declared (supplied, derived with the cross blocks
and independence justification); the between-context treatment, covariance (bits) and covariance
declaration id; the exchangeability and its assumption; the covariance meaning; the numerical
configuration (kernel tolerances, the moment-matching rule); and the admission identity. Its result
records the pooled means, the `U d x U d` joint posterior and each member's own weight matrix as
bits. The premises digest covers all of it, so a changed covariance entry, coordinate, evidence
membership, assumption or estimate changes the digest.

The independent consumer recomputes the premises digest, rebuilds the lineage, replays the pooling
from the stored premises with the same kernels and requires identical bits, and given a ledger
re-checks the member evidence as admitted (the members as they were admitted, not their union).
A resealed edit is caught by the retained digest and by the replay; an unresealed one by the
stored digest. Historical replay (what was computed) and current standing (what the ledger and the
lineage say now) stay distinct: consumption never changes a ledger, and standing is read by
revalidation.

### Evidence, identification and revalidation

Nothing in the admission is weakened and nothing is added to identification. A joint pooling
creates no causal identification standing: it is a statistical realization of pooled parameters
under a declared exchangeability, and a claim resting on pooled versions is model-conditional
(`RevisionRoute::ModelConditional`) and depends on every version of every member. A claim made
through `PooledMechanismSet::claim` depends on all the members' versions; when a source of any
member's evidence is superseded, replaced or updated the claim is `recompute`, when it is withdrawn
or retired the claim is `withdrawn`, and a claim that does not rest on the pooled versions is
`still_valid` (verification item 8). The classification is `RevisionVerification` of ADR 0047.
Revision of the covariance declaration itself (a different `T` or `V_u`) is a different pooling
with a different admission identity; its claims are recomputed by the caller against the new
pooled set.

### Refusals

Registered under the `mechanism_revision` family, narrowly, only where an existing reason does not
say it (the existing `pooling_*` details keep every condition they already name):

| Detail | Condition |
|--------|-----------|
| `joint_pooling_covariance_missing` | a covariance the joint claim needs is not declared: cross covariance between the variables of a member, or no between-context covariance |
| `joint_pooling_covariance_shape` | a covariance whose dimension is not that of the declared coordinates |
| `joint_pooling_covariance_not_finite` | a non-finite entry |
| `joint_pooling_covariance_not_symmetric` | an asymmetric covariance |
| `joint_pooling_covariance_not_psd` | a matrix with a negative eigenvalue |
| `joint_pooling_covariance_singular` | a covariance that must be inverted is singular (`V_u + T`, `V_0`, the precision of the common mean) |
| `joint_pooling_coordinates_incompatible` | coordinates repeated, not covering, or members whose variables, parameters or order differ |
| `joint_pooling_dependence_unsupported` | contributing evidence declared dependent in a way the pooling likelihood does not represent |
| `joint_pooling_family_unsupported` | a mechanism that is not linear-Gaussian |
| `joint_pooling_covariance_treatment_unsupported` | an uncertain or unrestricted covariance treatment |
| `joint_pooling_representation_unsupported` | a downstream consumer cannot represent the pooled dependence, or a composition variable is neither pooled nor declared independent |
| `joint_pooling_draws_invalid` | a joint law asked with too few rows or a member that is not exchangeable |

The ledger conditions (overlap, retired source, undeclared exchangeability) keep their ADR 0047
details. Cancellation keeps `mechanism_revision.cancelled`. Never: substituting independence,
regularizing a covariance, symmetrizing in place, or discarding a cross covariance.

### Resources and cancellation

There are no constant limits on the number of coordinates, contexts or draws. The work of a
pooling (`O(U d^3)` to factor the `S_u`, `O((U d)^2 d)` for the joint matrix) and of a joint law
(`O(n (U d)^2 + (U d)^3)`) and the memory of the joint matrix and the draws are quoted and
admitted from the execution's budget and admission pool (`admit_execution_quote`) before anything
is allocated; a quote the execution cannot admit is refused with its stop code
(`execution_resource_limit`). Cancellation is polled per member and per block of rows and reports
`mechanism_revision.cancelled`, never a partial result.

## The unit and its claims

One unit is registered by this decision: `structural.mechanism_joint_partial_pooling` (program cell
`MechanismJointPartialPooling`, family `Structural`), the route one: *the hierarchical normal model
over an ordered coordinate vector with its admission gate*. Its entries are the joint declaration of
`pool`, `PooledMechanismSet::export` for the joint payload, the joint law, and the consumer's
replay. The scalar unit `structural.mechanism_partial_pooling` is unchanged and keeps its own
claims; the joint unit does not inherit its coverage (different method, different claim). The
capability record has three published products:

- `mechanism_revision.joint_partial_pooling.point.1`: the pooled mean vectors and joint
  posterior covariance, exact given the declared covariances (hand-verified, no sampling claim);
- `mechanism_revision.joint_partial_pooling.joint_region.1`: the 95% ellipsoid of the pooled
  posterior of a context's coefficient vector, `{theta : (theta - m)' C^{-1} (theta - m) <=
  chi2_{d,0.95}}`, claimed to cover that context's realized parameters at a declared fixed `T`;
  an estimated diagonal `T` is not scored and no coverage is claimed for it. The documented
  approximation is that the within-context covariances are estimates taken as known (and the
  design's estimator variances are plug-in), so the finite-sample shortfall is the plug-in one;
- `mechanism_revision.joint_partial_pooling.decision.1`: the decision a nonlinear contract makes
  over the pooled joint belief, claimed to attain the optimum of the planted truth at the declared
  design.

The published joint law carries `calibration = not_measured` as an artifact label: the claim above
is the unit's measurement, not a per-artifact calibration statement. Numerical verification
(exact given the covariances), posterior uncertainty (the retained covariance) and empirical
calibration (the measurement) are three separate statements and are not merged.

Provenance: `assurance/verification/provenance/structural.mechanism_joint_partial_pooling.toml`
cites Lindley and Smith (1972); Gelman et al. (2013) ch. 5 and section 3.5; van Houwelingen,
Arends and Stijnen (2002); Jackson, Riley and White (2011) (multivariate meta-analysis, with the
between-study covariance fixed); and Jackson, White and Thompson (2010, Stat. Med. 29:1282-1297)
for the moment estimator whose diagonal case is the estimated treatment. It names the
implementation items, the assertion tests, the deviations (known covariances; moment-matched
Monte Carlo rows) and the derivations.

## Assertions registered by this decision

The assertions are new scientific content, registered here and earned separately (ADR 0031 for the
records, ADR 0042 for verification, ADR 0043 for measurement, ADR 0033 for fuzz and adversarial
evidence). A verification test declares `antecedent::evidence_unit!("capability",
"structural.mechanism_joint_partial_pooling")`, runs the public entry and compares each published
value with a number written in the test from the formula; it reads no expectation from the
library and shares no helper or fixture with a measurement assay.

### Verification: `structural.mechanism_joint_partial_pooling`

In `crates/antecedent/tests/mechanism_joint_partial_pooling_verification.rs`:

1. `a_diagonal_covariance_reduces_to_the_scalar_pooling_of_each_coordinate`: coordinates
   `(c1, c2)`, contexts `y_1 = (1, 10)`, `V_1 = diag(1, 4)`, `y_2 = (3, 6)`, `V_2 = diag(3, 4)`,
   `T = diag(1, 4)`, parent and child exchangeable. Coordinate 1: weights `(1/2, 1/4)`, common mean
   `5/3`, own weights `(1/2, 1/4)`, pooled `(4/3, 2)`, variances `(5/6, 3/2)`, cross-context
   covariance `1/2`. Coordinate 2: common mean 8, own weight `1/2`, pooled `(9, 7)`, variances
   `(3, 3)`, cross-context covariance 1. Every covariance between coordinates is zero.
2. `a_correlated_two_parameter_example_has_the_independently_derived_posterior`:
   `V_1 = V_2 = [[2, 1], [1, 2]]`, `T = 2 I`, `y_1 = (1, 0)`, `y_2 = (0, 1)`. Common mean
   `(1/2, 1/2)` with covariance `[[2, 1/2], [1/2, 2]]`; `B = (2/15) [[4, -1], [-1, 4]]`; pooled
   means `(5/6, 1/6)` and `(1/6, 5/6)`; `Cov(theta_u) = [[22/15, 19/30], [19/30, 22/15]]`;
   `Cov(theta_1, theta_2) = [[8/15, 11/30], [11/30, 8/15]]`. The independent derivation is the
   inverse of the `4 x 4` posterior precision `[[A, C], [C, A]]` with `A = V^{-1} + T^{-1}/2`,
   `C = -T^{-1}/2` (the flat-mean prior precision `T^{-1} (x) (I - 11'/2)`), whose block
   eigen-decomposition gives `(A + C)^{-1} = [[2, 1], [1, 2]]` and `(A - C)^{-1} = (1/15) [[14, 4],
   [4, 14]]`; the cross-context blocks are half their sum and difference.
3. `evidence_about_one_parameter_informs_another`: the same covariances with `y_1 = (1, 0)`,
   `y_2 = (-1, 0)`. Both contexts observed the second coordinate at 0, yet the pooled values are
   `(8/15, -2/15)` and `(-8/15, 2/15)` (the scalar route, from the same marginals, gives
   `(1/2, 0)`); the covariances are those of item 2.
4. `the_covariance_survives_a_composed_contrast`: the chain `X -> M -> Y` with `M` and `Y` pooled
   (coordinates `M.intercept, M.X, Y.intercept, Y.M`), `T = diag(0, 2, 0, 2)`, within covariance
   `diag(1, 2, 1, 2)` with the cross block between `M.X` and `Y.M` equal to 1, slope estimates
   as item 2. The composed contrast `E[Y | do(X = 1)] - E[Y | do(X = 0)]` is `a b = 5/36` with
   first-order variance `b^2 V_aa + a^2 V_bb + 2 a b C_ab = 667/540`, against `572/540` with
   the cross term dropped.
5. `a_nonlinear_decision_depends_on_the_retained_covariance`: both contexts estimate the slopes
   `(1, -1/10)`, with the cross covariance `+1` in one pooling and `-1` in the other, everything
   else equal. The pooled means and marginal variances (`22/15`) agree; `Cov(a, b) = +19/30` and
   `-19/30`. The contract (hold: 0, act: `x_a x_b`) has `E[act] = -1/10 + 19/30 = 8/15` (act) and
   `-1/10 - 19/30 = -11/15` (hold); a constraint on `x_a + x_b` has variance `22/15 + 22/15 +
   2 (19/30)` against `... - 2 (19/30)`. The values are read from the joint law through the
   public decision route.
6. `incompatible_coordinates_invalid_covariance_and_overlapping_evidence_are_refused`: each
   refusal of the table above with its detail, and the ADR 0047 evidence refusals through the
   joint gate: a child lacking a coefficient; coordinates repeated or not covering; a covariance
   of the wrong length, with a `NaN`, asymmetric by `0.1`, with eigenvalue `-0.1`; a singular `V_u
   + T`; a missing cross covariance for two variables of a member; undeclared exchangeability; a
   shared observation; an undecidable overlap; a declared dependence; a tabular mechanism; an
   uncertain covariance treatment; a composition variable neither pooled nor declared independent.
   A refused request leaves the session and ledger unchanged.
7. `a_sealed_joint_pooling_replays_in_a_fresh_consumer_and_an_altered_covariance_is_detected`:
   the artifact is consumed from bytes alone (and with the retained premises digest) to the same
   result bits; an edit of one between-context covariance entry, one coordinate, one estimate, or
   one member's evidence, with and without resealing, is refused with its reason.
8. `claims_on_a_joint_pooling_are_recomputed_or_withdrawn_when_evidence_changes`: a claim made
   through the pooling is `still_valid`; after a member's source is superseded it is `recompute`;
   after the source is withdrawn it is `withdrawn`; a claim on another variable stays valid.
9. `an_estimated_diagonal_between_covariance_is_the_scalar_estimate_per_coordinate`: three contexts
   with coordinate 1 estimates `(0, 1, 2)` (variance `1/4`) and coordinate 2 estimates `(1, 1, 1)`
   (variance `1/4`): the REML estimates are `3/4` and `0`, the pooled coordinate-1 values
   `(1/4, 1, 7/4)` with variance `5/24`, and coordinate 2 is fully pooled (`1`, variance `1/12`).
10. `contexts_around_the_parent_take_the_parent_as_the_prior_of_the_common_mean_jointly`:
    `V_0 = V = [[2, 1], [1, 2]]`, `T = 2 I`, parent `(0, 0)`, children `y = (1, 0)` and `(-1, 0)`:
    the common mean covariance `(3/55) [[18, 7], [7, 18]]`, child 1 pooled `(8/15, -2/15)` with
    covariance `[[40/33, 79/165], [79/165, 40/33]]`, the child cross covariance `[[46/165, 7/33],
    [7/33, 46/165]]`, and the parent unchanged.
11. `the_joint_law_has_the_pooled_moments_and_the_members_requested`: the published rows have the
    sample mean and `1/n` covariance of item 2 (to rounding), one column per member and
    coordinate with the declared quantities, are seed-deterministic and independent of the order of
    the members, refuse `n <= U d`, and a quote the execution cannot admit refuses with
    `execution_resource_limit`.

Engineering tests (not verification) in `mechanism_joint_partial_pooling_engineering.rs` cover the
rest of the surface: the diagonal route against the scalar `pool_mechanism_parameters` bit for bit,
cancellation, member order, the unchanged identity and artifact bytes of a scalar pooling, and the
Python-facing JSON.

### Measurement

All assays run the facade end to end on rows simulated inside the replicate, with a sample-size grid
`n = 100, 200, 400` rows per context, 0.95 nominal level and 400 replicates per grid point; a
refusal counts as a miss and no band is chosen.

- `joint_pooled_region_covers_the_context_coefficient_vector`: product
  `mechanism_revision.joint_partial_pooling.joint_region.1`. Design: three contexts with
  `(intercept, slope)` vectors `theta_j ~ N(mu, T)`, `mu = (0, 0.5)`, `T = [[0.04, 0.02], [0.02,
  0.04]]`; each context simulates `n` rows `Y = theta_j0 + theta_j1 X + N(0, 1)`, `X ~ N(0, 1)`, and
  its estimate and covariance come from least squares; the parent and two specializations are pooled
  at the true `T` with the parent exchangeable. Truth: the first specialization's realized `theta`.
  Score: the pooled posterior ellipsoid at `chi2_{2,0.95} = -2 ln 0.05` covers it. A second
  assay scores each coordinate's marginal interval for the same replicates, because a joint region
  can cover while a marginal does not.
- `joint_pooled_belief_attains_the_planted_optimum_decision`: product
  `mechanism_revision.joint_partial_pooling.decision.1`. Design: two contexts whose planted
  coefficient vectors are fixed (`theta = (a, b)` with `a b` of a known sign), estimates simulated as
  above, pooled at the declared `T`; the contract (hold: 0, act: `x_a x_b`) is evaluated over the
  moment-matched joint law of the pooled context and the design-ranking value of a study of `b` is
  ranked. Truth: the planted optimal action (the sign of `a b`). Score: the chosen action attains
  the planted optimum. The score is a rate of attaining the optimum over the replicates, not a band.
- `joint_pooled_point_matches_the_hand_posterior`: product
  `mechanism_revision.joint_partial_pooling.point.1`, an exact assay of the pooled means and joint
  covariance at the fixture of verification item 2, scored against the written values.

Every published product has a `LABEL_REVIEW` entry in the measurement harness (what it publishes,
what it is scored against and why the score is the claim). The group ids are allocated from 2715.

### Fuzz and adversarial evidence (ADR 0033)

The surface elements are the joint declaration of `pool`, the covariance inputs, the joint law and
the consumed artifact. Fuzz: random coordinate orders, covariance matrices (including singular,
near-singular and indefinite ones), member counts and draw counts must either refuse with a
registered detail or return a posterior that is symmetric, positive semidefinite, equal to the
scalar route on diagonal input and invariant under a relabelling of the members; the joint law must
have the pooled moments; a consumed artifact with any byte mutated must refuse or replay to the same
bits. Adversarial: the cases of verification item 6 and 7 as named inputs, and the near-misses
(a covariance symmetric within tolerance but not equal, a `T` whose `V_u + T` is singular only in
one context, evidence shared by two versions of one member versus by two members, a coordinate order
that is a permutation of the declared one).

## Consequences

- A caller jointly pools compatible related mechanisms through the `pool` they already use,
  composes the result without reconstructing dependence, evaluates a decision and values studies
  over the joint belief with the existing contracts, exports and independently replays the result,
  and revalidates affected claims when evidence changes.
- The scalar pooling is unchanged: no numeric, identity, artifact or refusal of ADR 0047 changes
  (a diff of the scalar module, its tests and its artifact bytes is the check).
- The joint route is a bounded family: known covariances, a declared fixed (or plug-in diagonal)
  between-context covariance, linear-Gaussian mechanisms. Estimating a full between-context
  covariance, uncertainty over it, finite-table covariance semantics and a joint pooling of the
  residual scale are separate extensions; each is refused by name now.
- A joint pooling's claims are its own: the scalar unit's coverage is not inherited. The
  moment-matched rows make a quadratic decision exact and are a Monte Carlo representation for
  every other functional.
- `RevisionPayloadWire` and `ConsumedRevisionPayload` gain a variant (non-exhaustive, so consumers
  outside the crate already match with a wildcard; the exhaustive matches inside the crate are
  extended). The reason details above are registered under existing reason codes; no new code is
  added.
