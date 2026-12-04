# ADR 0044: A conditionally conjugate block in the cyclic posterior sampler

- Status: Accepted
- Date: 2026-12-04

## Context

`sample_cyclic_posterior` draws the parameters of a specified equilibrium family by tuned
random-walk Metropolis over every sampled coordinate. Each density evaluation validated the
model, rebuilt the read sets and expression tapes, factored the disturbance covariance and
certified every block, although only the sampled parameter values change between
evaluations. A posterior over a few coefficients whose conditional law is Gaussian still paid
for thousands of such evaluations and the diagnostics gates (R-hat at most 1.01, bulk and tail
ESS at least 100) needed long chains.

## Decision

### Parameter-independent work is done once per fit

A likelihood plan is built from the template and the rows once. It holds the validated
model shape, the largest expression tape size for admission, the expression tapes, the read
sets, each distinct regime's free set, strongly connected blocks and disturbance Cholesky
factor, and each row's regime. A proposal binds its values onto a copy of the template, which
cannot change the shape, the expression structure or the covariance, so none of that is
recomputed. What depends on the parameter values stays per evaluation: the read sets of
legacy mechanisms (a coefficient of exactly zero is not a read), the contraction certificate
of each regime's blocks and the Jacobian determinant. The plan evaluates the same arithmetic
in the same order as `log_likelihood`, so the likelihood and every draw are bit-identical.

### The block that is conditionally conjugate

Write the free residual of one row `z = a - M theta_B`, where `theta_B` is a block of the
sampled coordinates. The log posterior of `theta_B` given the rest is an exact Gaussian, with
precision `sum M' S^-1 M + I / prior_sd^2` and mean `precision^-1 sum M' S^-1 a`, when all of
the following hold:

1. the residual is affine in `theta_B` with a row-state matrix `M` that does not depend on the
   other sampled coordinates;
2. the Jacobian determinant `log |det(I - J_FF)|` of every row and the contraction certificate
   of every block do not depend on `theta_B`;
3. the disturbance covariance is fixed and the prior is independent zero-mean normal.

Both are read from the mechanism structure of the compiled model, not from a list of names.
An intercept satisfies the conditions in every mechanism: it enters outside the activation and
outside the expression, so the residual is affine in it and it is absent from the Jacobian. A
legacy coefficient `(equation, parent)` of an identity-activation mechanism satisfies them when
no row has both the equation and the parent free, because the coefficient then never appears
in a free-system Jacobian; the residual is then affine in it with `M` the parent's observed
value. A coefficient that sits inside a feedback loop, a nonlinear activation and an expression
parameter do not satisfy them and stay on Metropolis.

### The sampler

The eligible coordinates form one block. Each iteration of each chain moves the remaining
coordinates by the tuned Metropolis step, whose proposal covariance and step are tuned and
frozen exactly as before over the remaining coordinates, then redraws the block from its exact
conditional normal. With no remaining coordinate the chain is a Gibbs sampler of independent
block draws. A model with no eligible coordinate takes the unchanged Metropolis path. The
posterior is unchanged; the diagnostics and gates are unchanged and read the retained draws of
every coordinate.

## Evidence

The likelihood plan equals `log_likelihood` bit for bit on affine, nonlinear and compositional
models, and draws of a model with no eligible coordinate equal the draws of the reference
Metropolis sampler on the unplanned density bit for bit. On a conditionally linear fixture the
sample mean and variance match the closed-form posterior of the Gaussian linear model, and the
eligibility test names which coordinates of a mixed list are conjugate.

## Consequences

Draws of a posterior with an eligible block change from the previous sampler (the target is the
same, the Markov chain is not), and so do the records bound to them. Draws of every other
posterior are bit-identical. Chains that previously needed thousands of Metropolis steps per
effective draw produce independent draws.
