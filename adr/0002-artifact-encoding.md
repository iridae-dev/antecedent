# ADR 0002: Artifacts, wire formats and interchange

## Encoding

Canonical durable artifacts use:

- CBOR for semantic metadata;
- Arrow IPC for large arrays;
- a sectioned, versioned container with BLAKE3 checksums;
- optional Zstandard compression.

JSON is for debugging and interchange, not the canonical durable encoding.
Internal Rust structs are never serialized directly; explicit versioned wire types
mediate. `antecedent-io` owns the container format and the wire types. The wire
types encode the full query and result contract (grid dimensions, observation
assumptions, structural identification, empirical support, uncertainty kind,
assumptions, provenance), so that structural identification, empirical support and
statistical uncertainty are never conflated on disk.

## Format version

- `antecedent_io::STABLE_FORMAT` (in `crates/antecedent-io-core/src/migrate.rs`) is the
  source of truth for the stable durable format. `SUPPORTED_SOURCE_FORMATS` in the same
  file lists the formats a reader migrates from. This specification does not repeat
  either value.
- Two artifact kinds are stored at a scoped later format and are never relabeled to the
  stable one: a compiled study, and an analysis result that withholds a mediation point.
  Any other artifact at a later format fails as unsupported.
- A prepared study is saved as one `study` container: the CAUSAL frame with the plan, its
  seals, statements outside identity, optional node values, source content and, while a
  family migrates, its earlier artifact held verbatim as a node. The compiled study kind is
  retired into it the same way as the earlier propagation-chain formats (below). It is the
  only file format: every export returns a study container and a load reads only that kind.
  A per-family encoding is never a file of its own; it is the payload of an embedded node
  until its operation is a native node.
- An unknown format version fails. A reader refuses an artifact whose
  minimum-reader version exceeds its own stable format.
- The stable format advances only together with a migration from every supported source
  format. A change that needs no new wire shape does not advance it. Adding a public
  companion record is additive and does not by itself advance the format.
- A source format is dropped without a migration only where the specification of its area
  retires the earlier shape because keeping it would leave two encodings of one object. A
  reader then refuses the earlier shape with a typed reason that names the conversion, and
  the conversion is a separate one-way step, never a fallback inside the reader. The earlier
  propagation-chain formats are retired this way (ADR 0049).
- Package version and artifact format are independent. A package release does not set
  the format, and a format advance does not set the package version. Package releases are
  recorded in `CHANGELOG.md` and the release notes.
- Public API breaks are explicit: export returns container bytes, scientific readings
  stay immutable, and a removed name is not kept as a silent alias.
- `docs/artifacts.md` follows the live stable-format constant.

## Wire validation

- Decoding validates every query and rejects integer-size overflow rather than silently
  truncating.
- Credible draw vectors are in-process retention. The response wire decodes them as
  absent, so retaining or dropping them never changes the format.
- A response envelope is the payload of a partially identified response and of nothing
  else. It may be coordinate-free (`dimension = 0`, empty grid), so that the identified
  set of a scalar or vector functional, such as a binary-instrument ATE bound, is
  representable.
- A Jacobian envelope does not exist: the envelope wire carries no outcome or treatment
  extents, so its rows could be validated only against a row-major convention the format
  has never stated. Adding one needs its own wire shape.

## Interchange

`antecedent-io` ships DOT, JSON, GML and NetworkX directed-graph interchange as the
string-graph surface for graph parsing.
