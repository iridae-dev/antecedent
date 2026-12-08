# ADR 0014: Causal discovery

## Latent-confounder discovery

LPCMCI is its own type and returns a `TemporalPag` (ADR 0013). Discriminating paths and
rule scheduling are separate modules.

## Regime and multi-environment discovery

- `JpcmciPlus` and `Rpcmci` are separate types, never PCMCI+ flags.
- Multi-environment sample plans share column geometry and lag maps. Sibling series are
  never cloned.
- Unsupervised regime search is not part of the library. The caller supplies a
  `RegimeAssignment`, which RPCMCI may refine by alternating optimisation. Attribution
  across regimes belongs to ADR 0012.
