# ADMG front-door FunctionalEffect numeric pin

**Suite path:** `assurance/verification/conformance/estimate/admg_frontdoor_functional`

This fixture is the numeric companion to
`assurance/verification/conformance/identify/general_id_frontdoor`.  It uses the same projected ADMG,
`T -> M -> Y` with `T <-> Y`, and freezes a fully enumerated binary empirical
law.  There is no random data generation.

For the table (1000 rows), `P(T=1)=0.3`, `P(M=1|T=0)=0.2`, and
`P(M=1|T=1)=0.8`.  `P(Y=1|M,T)` is `0.1, 0.5` at `M=0` and `0.6, 0.9` at `M=1`
(for `T=0, 1`), so the mediator effect differs by arm.  Averaging over the
observed treatment law gives `g(0)=0.7*0.1+0.3*0.5=0.22` and
`g(1)=0.7*0.6+0.3*0.9=0.69`.  The front-door functional is therefore

`[0.2*g(0) + 0.8*g(1)] - [0.8*g(0) + 0.2*g(1)] = 0.6*0.47 = 0.282`.

The table is deliberately unbalanced and interactive: weighting the inner sum
uniformly over `T` instead of by `P(T)` gives `0.6*0.45 = 0.27`, and a linear
product of coefficients gives neither, so both mistakes fail the `1e-12` pin.

`crates/antecedent/tests/pag_admg_numeric_pins.rs` and
`python/tests/test_pag_admg_numeric_pins.py` pin that number for explicit and
accepted ADMGs through every supported Frequentist validation level; the Rust
test also pins prepared estimate and same-schema refresh reuse.

## Expected summary

Top-level keys: `case, columns, contingency_table, frequentist, graph, identification, oracle, query, schema_version` (9 fields).
