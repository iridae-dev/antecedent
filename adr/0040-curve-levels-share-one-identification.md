# ADR 0040: The levels of a response curve share one identification

- Status: Accepted
- Date: 2026-12-03

## Context

A response curve over an ADMG is the identified mean `E[Y | do(T = t)]` at each point `t` of a
grid. The complete ID algorithm of Shpitser and Pearl (2006) ran once per grid point, then again
for the cell-count refutation of the curve, then once per perturbed refit of the row-resampling
refuters. Each run builds the same recursion over the same graph and writes the same functional.

## Decision

### The recursion does not read the level

Shpitser and Pearl (2006, Theorem 2 and Corollary 1) decide identifiability of `P(y | do(x))`
from the graph and the two sets `y` and `x` alone, and the functional the recursion returns is
a function of the same two sets. The value assigned to `x` enters only as the value baked into
the factors that carry a `do` label (`intervention_for_factor` in the emission of the
expression), after every branch of the recursion has been taken. No branch compares a level.

It follows that, for a single hard-set variable, the result at one level is the result at any
other level with the value of that variable replaced in the arena's intervention-assignment
sets. Identification of the first level decides identifiability of every level.

### What is carried

`rebind_set_level` takes an identified, single-level result and returns it at another level: the
arena's assignment sets of the variable are replaced one to one, the query is replaced, and
every other field (estimands, derivation, performance record, assumptions) is carried as it is.
The replacement is refused (`None`, and the caller identifies afresh) when two assignment sets
would merge, when the result carries per-estimand claims, or when it is not an identified
result. The facade helper additionally refuses any pair of queries that differs in anything
but the level, and any identifier other than general ID.

### Evidence

`rebinding_a_curve_level_equals_identifying_that_level` compares the arena, estimands,
derivation, performance record and assumptions of the rebound result with a fresh run at the
level, on a backdoor chain, a confounded chain, the napkin and a confounded mediator, at four
levels each. `mean_curve_by_rebinding_equals_one_recursion_per_level` compares the curve of the
identifier with one recursion per level.

## Consequences

The recursion runs once per curve. The identification a run produced is reused by the
refutation of that run, which reads the graph and not the rows. No result changes.
