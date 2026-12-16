# Refresh the performance snapshot

[Public workflows](README.md) · [Detailed measurements](measurements.md)

Run commands from the repository root. The report uses Python 3.11 or newer
and the standard library. To verify the checked-in pages without building
Antecedent or timing anything, run

```sh
python3 benchmarks/performance/report.py --check
```

Omit `--check` to render both pages from [latest.json](latest.json). Run
`python3 benchmarks/performance/coverage_inventory.py` to list the exact
scientific unit labels found in the structured samples. A label match says
which route ran. It does not certify performance or scientific coverage.

## Measure a new snapshot

Use an idle Apple Silicon Mac. The kernel probes use Darwin process clocks.
Use a release build with the development, measurement-internal, ml-full and
ml-neural features. Reuse matching artifacts where available. The runner
links only the standalone probes and uses Cargo fingerprints to resolve the
dependencies of the selected release library.

Set these inputs for the build being measured.

| Variable | Value |
| --- | --- |
| `ENGINE_REVISION` | Git commit used to build both the extension and the Rust library |
| `FACADE` | Path to its hashed `target/release/deps/libantecedent-*.rlib` with the adjacent Cargo fingerprint directory intact |
| `STAGE` | Absolute directory containing the matching `antecedent` Python package and compiled extension |
| `PY` | Python with the project test and tutorial dependencies, including NumPy and PyArrow. Defaults to `python/.venv/bin/python` |
| `SP` | Python with the specialist fixture dependencies. Defaults to `PY` |

For example, with the three build inputs exported and the Python environments available, run

```sh
PY=python/.venv/bin/python SP=/path/to/specialist/bin/python bash benchmarks/performance/refresh.sh
python3 benchmarks/performance/report.py --check
```

The runner uses the local specialist fixtures for the Python stage probe.
It runs no external implementations. It requests one thread for Rayon,
OpenMP, OpenBLAS, Accelerate, MKL and NumExpr. It prints a temporary directory
containing the executables, logs, result streams and raw samples. Inspect
that directory if a probe fails. Remove it when finished.

A successful run replaces the same three files here. Commit `latest.json`,
`README.md` and `measurements.md` together. The snapshot records the measured
engine commit, compiler and release library digest in `run`. Each public
workflow records its extension digest in `build.native_sha256`. Its
`revision` and `working_tree_dirty` describe the harness checkout at launch,
which can differ from the staged engine. The caller supplies the engine
commit because the binary digest alone cannot identify its source.

## Read the data

- `cases` contains per-worker measurements, fixture dimensions, checks and
  available native counters. Durations ending in `_ns` use nanoseconds.
- `probes` contains the standalone probes' output lines keyed by relative
  filename. CSV probes include the header unless the rows are simple
  resampling operation and microsecond pairs. The focused Python scripts
  live under [workflow_hotspots](workflow_hotspots/).
- The native solver checks repeated fit results in memory. Resampling checks
  the result streams byte for byte. The snapshot stores hashes of these
  streams and the declaration artifacts so large payloads stay local.
- Other standalone source probes in this directory support targeted
  investigations. Only the programs invoked by [refresh.sh](refresh.sh)
  contribute to the published run.
