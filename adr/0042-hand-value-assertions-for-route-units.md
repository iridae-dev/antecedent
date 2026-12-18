# ADR 0042: Verification and measurement assertions

A unit is supported on a current verification record (ADR 0032), and a unit that publishes a
product owes a measurement (ADR 0031). This specification states what the tests behind those
records assert and how they are scored.

## Tolerance classes

There is no project-wide epsilon. A fixture declares one of `Exact`, `StableFloat`,
`BackendSensitive`, `ResidualBased`, `MonteCarlo` or `PosteriorDistribution`
(`crates/antecedent-core/src/tolerance.rs`). Conformance and property tests attach a
tolerance class to each comparison, and changing a fixture's class needs an explicit
justification. These are fixture comparison classes, not result uncertainty types.

## Verification tests

A verification test runs a unit's compiled route and compares what the route publishes with
a value that does not go through the route.

- Every unit owes a verification test of its own. A shared capability unit is split to one
  unit per route, so each route owes its own test.
- The comparison is a hand-written value: arithmetic from a stated formula, a quantity fixed
  by the construction of the data, a finite structural model enumerated by hand, a rational
  or closed-form value, or a truth planted in the data. Every value the route publishes in
  the fixture is compared.
- The test declares the unit with its literal id (`evidence_unit!`) and is ignored in the
  default lane with the reason that routes it to the verification lane.
- A measurement assay is never a verification test, and a test that only compares two forms
  of the same computation, or checks finiteness and structure, does not verify a unit.
- Where an existing test already runs the unit's route and compares its output with such an
  independent oracle, that test declares the unit instead of a new one being written, and it
  keeps its lane.
- Where a measurement assay of the same unit already holds the fixture, the verification
  test repeats the fixture instead of sharing a helper with the assay. The assay's source,
  and so its record, does not change when the verification test does.
- A cross-shape agreement test is handling evidence for a shape (ADR 0032), not a
  verification of the method, so the rule against comparing two forms of one computation does
  not apply to it. It runs the unit's compiled route at the verified shape and at the other
  shape on fixtures related by the exact relation the specification states, compares the two
  under the relation's tolerance class, declares the unit with `evidence_unit!` and runs in the
  verification lane. It is valid only beside a current verification test of the unit at the
  verified shape.

## Measurement producers

A unit that publishes a product owes an ignored test that runs the unit's own compiled route
through its real entry, declares the unit and scores the published product against a truth
that the test holds independently of the library path. Each unit has one assay, bound by the
`inference_outputs` entry of its record through `allocated_coverage_records`.

- Where the product is a deterministic function of the input, an exact hand-value assay is
  scored as one fixture with the comparison written in the test.
- Where the product carries sampling error, a repeated-sampling producer scores it on a
  known-truth generating process: a published interval by its coverage, a point estimate or a
  decision by its distance from the truth or by whether it attains the planted optimum.
- A route that publishes values and states no accuracy claim is scored as a decision, not
  given an interval claim.
- Assays score the claim at its design. No band is chosen or asserted in the test, and a
  miss is a finding about the route, not a reason to adjust the assay.
- A producer entry names a product some route of its unit publishes. An entry for a product
  no route publishes is removed with the record that binds it.
- The assertions of an assay are scientific content, and they earn measurement records fresh.
