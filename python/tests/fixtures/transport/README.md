# Structural transport fixture

`not_certified_v2.cbor` is a Rust-generated, Python-framed schema-v2 certificate
whose variable names are bound into the certificate identity.
It retains an explicitly inconclusive result on a two-node graph and two source
selection diagrams. It contains no numerical or impossibility claim.

Regenerate intentionally with:

```sh
cargo test -p antecedent-io-core --lib -- --ignored write_not_certified_fixture
```

Python independently consumes, re-exports and consumes it again in
`test_frozen_rust_not_certified_consumes_without_upgrade`.
The earlier `not_certified_v1.cbor` remains as a negative fixture: its names are
not bound into its identity and the v2 consumer refuses it.
