A result can be exported as an artifact: bytes with an identity. `result.export()` returns it, `bytes(artifact)` is the encoding, and `antecedent.load` opens it again. Keep `artifact.expectation` on the producing side and pass it as `expected=` when loading, so the consumer checks the identity it expects. Loading restores the report and the answer, not the dataset or a live study.

`compiled_study` saves and reopens a study itself, and `state` holds incremental state that is refreshed as data arrive. `release_migration` and `legacy_posterior` read artifacts written by a previous release.

Next, [recalculate and refresh](recalculate.md) when the data or settings change.
