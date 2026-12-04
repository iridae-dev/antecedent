# ADR 0043: Measurement producers for route units that published without one

- Status: Accepted
- Date: 2026-12-04

## Context

A unit that publishes a product owes a measurement: an ignored test that runs the unit's own
compiled route through its real entry, declares the unit, and scores the published product
against a truth the test holds independently of the library path (ADR 0042 covers the
verification side). Forty-one units published with no such test. Where the product is a
deterministic function of the input, an exact hand-value assay is enough. Where it carries
sampling error, a repeated-sampling producer scores it on a known-truth generating process.

## Decision

Each unit gets one assay in a `*_producers_measurement.rs` target (or
`discovered_envelope_measurement.rs`), bound by the `inference_outputs` entry of its record
through `allocated_coverage_records`. The assertions below are new scientific content: what the
route is claimed to recover, and how recovery is scored.

- Exact assays, scored as one fixture each with the comparison written in the test:
  - cyclic action-world, family and external-equilibrium routes: the linear fixed point by
    Cramer's rule or substitution, the clamped intervention, the abduced counterfactuals;
  - structural routes: OLS and HC3 of a balanced 12-row design (native fit and compact
    refit), the multinomial covariance `17/216`, `11/216` (declared scenario covariance),
    Bayes' rule on the declared error tables (dependent and joint measured observation),
    cut-edge arrow strengths and per-row abduction (fitted attribution and simulation), the
    extremal vertices of the mechanism box (joint Z sensitivity), the enumerated latent-model
    truths (scenario envelope), the widest Bonferroni Wald band over hand-fitted trial lines
    (assessed robust decision);
  - the chain's three collider-free orientations and the compelled collider's one member
    (discovered class envelope, assayed under both the class route and the structural
    unit that publishes the same enumeration);
  - hand utilities, Dirichlet-multinomial value of information and structural obligations
    (planning units); closed-form weights, sampling variance, Kish size (prior transport);
    counted cell means (joint-cells learner fit); a leader of utility 2 or 0 with
    probability one half (sequential policy reliability leader).
- Joint-panel planted recovery, scored by coverage at 0.95 over 400 replicates per grid
  point: the response and time-varying routes publish Gaussian parameter draws (stated in the
  source as a local Gaussian approximation, not a posterior), so the percentile interval of
  those draws is scored for the planted interaction contrast `24/49` of the lag-zero panel;
  the imputation route is scored through its Rubin t interval. Program search publishes values
  only and states no accuracy claim, so it is scored as a decision: the selected program must
  attain the planted optimum. No band is chosen; a miss is a finding about the route.
- Sequential policy reliability: the published rollout standard error is scored as a Wald
  interval at 0.95 for the known mean, over 400 replicates per grid point.
- Repeated-sampling producers at 400 replicates per grid point:
  - the four measured-exposure draw units are scored through the pooled Rubin interval
    against the planted effect;
  - the sample-split effect against the structural coefficient;
  - the cyclic target-feedback decision by the nearest-rank 95% interval of its published
    draws against a fresh target unit;
  - the three graph-imputation decision units against the frame effect or future individual;
  - the static class transport, whole procedure (PC with the analytic G-squared test, class
    enumeration, identification in every member, estimate, percentile interval) against the
    target contrast enumerated from the target model; it belongs to the static estimate unit,
    the unit that publishes the interval, and a second assay scores that interval conditional
    on the oracle-recovered class (d-separation oracle in place of the test).
- Planted-graph recovery for discovery: bootstrap-stable links equal the planted link set
  (frequency at least one half); regime labels agree to at least 94% up to permutation and
  each regime graph holds the planted lagged link and not its reverse; the structural
  Hamming distance of each per-population and sample-split structure to the planted class is
  zero. A refusal or error is a miss.

## Consequences

Every unit in the slice has a producer the measurement lane can run. The assertions are
scientific and earn measurement records fresh; none is carried. The raw conditional interval
`transport.cpdag_class_envelope.candidate_contrast_interval` is published by no route of
`design_based.discovered_class_transport` or `structural.discovered_transport_envelope`; the
interval a route publishes is `transport.discovered_static_estimate.contrast_interval` of
`design_based.discovered_static_transport_estimate`, measured by the two assays above. The
`candidate_contrast_interval` producer entries are therefore stale and await a record decision.
