# ADR 0044: Cyclic equilibrium models

This specification states the semantics of cyclic equilibrium models and how their posterior
is sampled.

## Solution semantics

The contract is `cyclic.solution.v1`, and the cyclic identity domains (`cyclic_solution`,
`cyclic_recovery`) are in ADR 0022.

- The specified family is the linear equilibrium `X = KX + c + ε` with an exact zero
  diagonal. `K[i, j]` is j's direct mechanism into i. A hard clamp deletes the clamped
  equations and leaves the free block `(I − K_FF) X_F = K_FH a + c_F + ε_F`, which is
  factored, never inverted. The free disturbance stays the marginal law of the free
  variables.
- The sufficient bound `ρ(|K|) < 1` (admission gap `1e-12`) certifies family-wide
  contraction. It is not a simple-SCM certificate: unique solvability of every subset is a
  different claim, and the bound does not issue it. `ρ(K) < 1` on the signed matrix,
  invertibility of `(I − K)`, physical stability and iterative-solver convergence stay
  separate statuses. Physical stability is unclaimed, and the bound is not a solver result.
- A failed bound is not an identification failure. Both the admitted and the insufficient
  certificate report that the model was not marked unidentified, and the insufficient
  certificate names a query-specific free-block check. Specified-model algebra does not
  identify `K` from observations.
- σ-separation is the conditional-independence query on a directed mixed graph that may
  contain cycles. The answer carries its assumptions: the observational Markov reading needs
  unique solvability per strongly connected component, which the query does not check; a
  simple SCM and σ-faithfulness are not assumed; failure to separate is not a proof of
  dependence. Ordinary d-separation on cyclic graphs stays unsettled, and acyclification
  edges used by the procedure are not original direct mechanisms.

## Condensation

Condensation is the feedback schedule. `CyclicDigraph::condensation` orders directed
strongly connected components, sources before sinks, with minimum dense-id tie breaks.
`CyclicMixedGraph::condensation` reads the same directed edges. A bidirected edge is latent
confounding and does not join a component. An acyclic condensation does not support
ordinary DAG adjustment inside a feedback block. The schedule is a construction-time dense
index (ADR 0004).

## Posterior sampler

`sample_cyclic_posterior` draws the parameters of a specified equilibrium family by tuned
random-walk Metropolis over the sampled coordinates, with an exact Gibbs block for the
coordinates whose conditional law is Gaussian.

### Parameter-independent work is done once per fit

A likelihood plan is built from the template and the rows once. It holds the validated model
shape, the largest expression tape size for admission, the expression tapes, the read sets,
each distinct regime's free set, strongly connected blocks and disturbance Cholesky factor,
and each row's regime. A proposal binds its values onto a copy of the template, which cannot
change the shape, the expression structure or the covariance, so none of that is recomputed.
What depends on the parameter values stays per evaluation: the read sets of legacy
mechanisms (a coefficient of exactly zero is not a read), the contraction certificate of each
regime's blocks and the Jacobian determinant. The plan evaluates the same arithmetic in the
same order as `log_likelihood`, so the likelihood and every draw are bit-identical.

### The conditionally conjugate block

Write the free residual of one row `z = a - M theta_B`, where `theta_B` is a block of the
sampled coordinates. The log posterior of `theta_B` given the rest is an exact Gaussian, with
precision `sum M' S^-1 M + I / prior_sd^2` and mean `precision^-1 sum M' S^-1 a`, when all of
the following hold:

1. the residual is affine in `theta_B` with a row-state matrix `M` that does not depend on
   the other sampled coordinates;
2. the Jacobian determinant `log |det(I - J_FF)|` of every row and the contraction
   certificate of every block do not depend on `theta_B`;
3. the disturbance covariance is fixed and the prior is independent zero-mean normal.

Eligibility is read from the mechanism structure of the compiled model, never from a list of
names. An intercept is eligible in every mechanism: it enters outside the activation and
outside the expression, so the residual is affine in it and it is absent from the Jacobian.
A legacy coefficient `(equation, parent)` of an identity-activation mechanism is eligible
when no row has both the equation and the parent free, because the coefficient then never
appears in a free-system Jacobian and `M` is the parent's observed value. A coefficient
inside a feedback loop, a nonlinear activation and an expression parameter are not eligible
and stay on Metropolis.

### The sampler

The eligible coordinates form one block. Each iteration of each chain moves the remaining
coordinates by the tuned Metropolis step, whose proposal covariance and step are tuned and
frozen over the remaining coordinates, then redraws the block from its exact conditional
normal. With no remaining coordinate the chain is a Gibbs sampler of independent block
draws. A model with no eligible coordinate takes the plain Metropolis path, and its draws are
bit-identical to the reference Metropolis sampler on the unplanned density. The diagnostics
gates (R-hat at most 1.01, bulk and tail ESS at least 100) read the retained draws of every
coordinate.
