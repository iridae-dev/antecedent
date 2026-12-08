# ADR 0008: Licensing, provenance and reference baselines

## License and contributions

- Dual license: MIT OR Apache-2.0.
- Contributions require Developer Certificate of Origin sign-off. CI enforces the DCO
  trailers. There is no CLA.
- Source files carry SPDX headers.

## Provenance

- Algorithm provenance is machine readable, under `assurance/verification/provenance/`.
  Substantive algorithms ship with a provenance TOML record.
- Clean-implementation rule: no source translation from a pinned baseline and no
  line-by-line port of one.

## Reference baselines

Reference projects are pinned in `assurance/verification/baselines/`, one file per
project. A pin records the project, the package version, the reference commit and the
command and environment that generate the reference outputs. The package version is
authoritative because it is the version recorded in the frozen fixture environment; the
commit is provenance metadata, not a claim that every package maps to one source
revision. A baseline is an oracle pin only: it interprets reference blocks and executed
comparisons and is never an implementation source.

- Parity means capability parity, not parity with a reference project's API. Every
  required capability is closed by a record or stated as a documented limit. A permanent
  product contract is stated as such in its record, not tracked as a deviation list.
- A pin change requires a regression review of every fixture that cites the pin.
