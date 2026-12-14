# Binary64 numerical integrity

Run from any directory with Python 3 and the workspace Rust toolchain.
Install its compiler and LLVM tooling components if needed.

```sh
rustup component add rustc-dev llvm-tools
python3 tools/numerical-integrity/run.py
python3 tools/numerical-integrity/run.py --inventory-only --json
python3 tools/numerical-integrity/run.py -p antecedent-stats --details
```

The check command builds the workspace libraries with coverage and runs the
standalone Rust oracles. It exits with 1 when checks fail or it finds unresolved
coverage, and 2 when it cannot inspect or run the requested configuration. Use
`--json` for the whole report, or `--details` for source locations. Cargo diagnostics
go to stderr. Builds, compiler output and LLVM profiles are temporary. The
command is independent of CI, benchmarks and assurance records.

## What the report tells you

- The compiler scans library bodies for typed binary64 operators, conversions,
  comparisons, methods, reductions and numeric library calls. It resolves
  private functions and compiled macro bodies. It traces calls made by the
  oracles through their test helpers and reports their direct library endpoints.
- The report lists each compiled crate, the target and feature sets passed to
  the compiler, and every discovered site. It also names declared features of
  selected packages that were inactive in the run. A Cargo package selection
  also builds its dependency libraries.
  Use `--features` and `--no-default-features` to enumerate other configurations.
  A non-host target can be inventoried with `--target ... --inventory-only`.
- Source gaps show sites that no passing oracle reached. The report identifies
  which of those sites were reached by a failing oracle. Regime gaps show
  candidate regimes without an observed relevant site in the routine. This
  allows an underflow fallback to be reached only on underflow inputs, without
  requiring ordinary inputs to reach that fallback. Candidate regimes are
  conservative and may need a domain check to establish applicability.
  Comparison outcomes
  are reported from the instrumented build when LLVM emits branch counters.
  Reaching a site under a regime tells you which inputs exercised it. It is
  independent of whether the oracle's assertions constrain that particular site.
- The scanner works within the chosen build and sees through typed calls in
  workspace source. Erased types, indirect dispatch, generic code before
  instantiation, code in external dependencies and inactive features limit what
  the resulting inventory can classify. The inventory is a starting point for
  closing coverage gaps and makes no completeness claim about those paths.

## Adding an oracle

Place the Rust tests in `checks/<library_crate_name>.rs`. The command discovers
those files and the Rust test declarations automatically. Prefix a test with
one of `ordinary__`, `overflow__`, `underflow__`, `cancellation__`, `boundary__`
or `nonfinite__`. The test must call a real workspace implementation and assert
against an independent expected value or a documented numerical invariant.
Use binary64 inputs with a known construction, and distinguish between a
representable answer with a bad intermediate and an unrepresentable result.

The initial cases cover Euclidean distances across binary64 exponents,
centered CUSUM, compensated means, sigmoid tails and adjacent-value variance.
Treat the remaining regime gaps in the report as open work when evaluating
suite coverage.

Use `--case 'antecedent_stats::*cusum*'` to replay a finding after selecting
its package. Unselected checks appear as skipped and do not earn coverage.
A failing numerical case remains visible even when the runner also reports
coverage gaps. The suite can therefore carry a reproducer while the
production correction is handled independently.

Use `--baseline-unit-coverage` to also run the existing library unit tests and
compare their source reach with the binary64 oracles. Cargo discovers the unit
test binaries. Their results are reported separately and never fill an oracle
coverage gap. This mode is useful for triage where an existing test executes
the code but has no assertions about binary64 range or precision.
