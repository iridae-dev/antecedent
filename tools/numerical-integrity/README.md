# Binary64 numerical integrity

The [prioritized findings](FINDINGS.md) record confirmed numerical failures
and their replays. The [Linux amd64 review](reviews/2026-12-15-linux-amd64/README.md)
records the ranked warnings, replay commands, and coverage gaps from the
development NSan run.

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
test binaries across the selected workspace packages. In a workspace-wide NSan
run this includes packages outside the standalone oracle build. Their results
are reported separately and never fill an oracle coverage gap. This mode
shows where an existing test executes the code without assertions about
binary64 range or precision.

## Precision diagnostics and the faer boundary

```sh
python3 tools/numerical-integrity/run.py -p antecedent-stats --check-faer --case '*faer*' --json
python3 tools/numerical-integrity/run.py -p antecedent-stats --shadow-clang /path/to/clang --check-faer --json
```

`--check-faer` enables hooks at the shared adapter in the diagnostic build.
They recompute QR reconstruction and orthogonality, least-squares optimality,
QR right-hand-side projection, triangular inversion, inverse information, thin
SVD, and self-adjoint eigen residuals in binary128.
The report ties each check to the test that triggered the operation. Expensive
calls exceeding two million estimated matrix terms are reported as unchecked.
The checks take the actual binary64 inputs and outputs, so they can be used
without a separate reference implementation of each Antecedent estimator.

`--shadow-clang` uses LLVM NSan on workspace libraries. It pairs LLVM
floating-point operations with higher-precision counterparts while executing
the original binary64 control flow. It requires an x86_64 GNU/Linux host and
a compatible Clang with the compiler-rt numerical sanitizer. The runner must
successfully compile, link, run and observe a known cancellation before it
will report results. Shadow warnings include the sanitizer's original stack
and remain distinct from failed deterministic or faer checks.

LLVM 22 can crash while instrumenting the complete statistics crate. The
runner bisects crashing batches of automatically discovered LLVM definitions and
records the isolated rejections in the JSON report. It also reports definitions
without detectable shadow operations and modules that could not be instrumented.
Install the Clang/LLVM tools and matching development package, including
`opt`, `llc`, `llvm-as`, `llvm-ar`, `llvm-config`, and `clang++`. Before
NSan runs, a small LLVM pass materializes floating-point constant expressions
that depend on relocated addresses, which would otherwise crash LLVM 22.
The original operand bits and arithmetic are preserved.

With no package selection, the split run discovers every standalone case, builds
its workspace dependency closure, and inventories the full workspace separately.
Sites outside the oracle build remain visible even if no standalone case can
execute them. Use `--json` for raw diagnostics and the per-module instrumentation
manifest. Console output groups repeated warnings by their workspace stack location
and diagnostic kind. Review a warning alongside an independent output check before
adding it to the prioritized findings.

Use `--shadow-unit-tests` to run the library unit tests Cargo discovers for the
selected packages under NSan in place of the standalone checks. With no `-p`, it uses
all workspace library packages. The linker instruments a copy of each linked
workspace archive and the test executable's own LLVM code. The resulting
report includes source reach, grouped warnings by test binary, and missed
instrumentation. The tests keep their original inputs and assertions. Use `--unit-timeout`
with a per-binary limit in seconds when a runner has a fixed time budget.
Warnings already emitted by a timed-out binary remain in the report. Its
coverage is collected if a valid LLVM profile is available.

```sh
python3 tools/numerical-integrity/run.py --shadow-clang clang --shadow-unit-tests --json > unit-shadow.json
python3 tools/numerical-integrity/triage.py unit-shadow.json
python3 tools/numerical-integrity/triage.py unit-shadow.json --replays 25
```

The triage command ranks finite values lost, rounded-to-zero results, and
branch changes ahead of other warnings. It retains a representative stack
and the exact existing test name when available. `--replays` batches the
selected tests by Cargo package so one build can replay several related
warnings. Pass several JSON reports from the same commit to combine their
warnings into one queue. A ranked warning is a lead to check against an independent
mathematical expectation, and the fix queue records confirmed failures.


faer and the other dependency crates are compiled normally. A faer residual
check certifies the boundary result against its stated tolerance. It provides
no shadow propagation through faer internals. Treat a diagnostic from a path
with unsupported instructions, inline assembly or uninstrumented calls as
limited to the portions the sanitizer can observe.

The portable tool tests include a separate compiler control that receives
both the binary64 result and its binary128 shadow from an actual instrumented
object. That fixture implements only the runtime symbols needed by the
control. Use an upstream runtime for library runs.
