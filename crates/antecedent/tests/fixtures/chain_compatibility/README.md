# Propagation chain compatibility fixtures

The chain producers and consumers at `39c48c65ca76c5b98db5eb876657663f4b33a414` generated
these byte fixtures before the planner refactor, in a test build with
`antecedent/development`. The fixtures pin the original bytes and identities. Keep them
fixed when changing the planner or codecs.

The [record fixtures](../../../../antecedent-io-core/tests/fixtures/chain_compatibility)
cover a v1 posterior summary, v2 predictive and changed posterior records, a v3 assumption
envelope, a v4 joint posterior, a deferred declaration, and a dependent pool attached to a
posterior artifact. Their identity files contain the retained-record identity, or the
draft identity for the deferred declaration. The v1 summary uses the historical wire
shape constructed by the existing compatibility test.

| Facade fixture | What it binds |
|---|---|
| `v1_independent_product` | Independent draw table construction and the v1 lowered chain |
| `v2_predictive_decision` | A scalar predictive chain and the compiled decision |
| `v3_robust_decision` | An assumption envelope and robust decision |
| `v4_joint_decision` | Ordered joint outputs and nonlinear utility, including the decision's carried method provenance |
| `deferred_bound` | A chain lowered before its moments are supplied, then bound and sealed |

The facade identity files contain the retained-record identity followed by the lowered
program identity. The deferred fixture also pins the draft identity separately. The tests
compare fresh output against the stored bytes and replay the stored artifacts under the
pinned identities. The deferred declaration is checked as a draft. Replay uses the bound
artifact.

The decision wrappers include the writer's library version in the embedded contract
container. They also retain the method provenance where the format carries it. Fresh byte
comparisons pin those fields for this producer baseline. Historical replay always uses the
captured bytes.
