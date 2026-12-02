<!-- generated from benches/baselines/baselines.toml (compiled_routes); do not edit -->
# Compiled-route benchmark baseline

Commit: 261f0d6af2 (the commit the benches were written against; nothing has been measured)

Workloads, all in `crates/antecedent/benches/user_path.rs`:

- `recipe_*`: `support::recipe` for every axis coordinate and for one representative
  coordinate per route family.
- `route_family/<family>/{compile,study_run,compiled_execution}`: static adjustment, temporal,
  mediation, GCM attribution, graph posterior, graphless and construction.
- `replicates/<loop>/<small|medium>`: bootstrap and posterior-draw loops, including the
  mechanism-refit loops of the change attribution.
- `compiler_overhead/*`: the propensity-weighting bootstrap fit raw and through each stage of
  the compiled path.

Established: 2026-12-02
Machine class: not measured

No timing is published yet.

```bash
cargo bench -p antecedent --bench user_path
```
