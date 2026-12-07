# Mechanism revision pooling

**Suite path:** `assurance/verification/conformance/composition/mechanism_revision`

A parent mechanism for Y has coefficient 0.5 with variance 0.01 and a child
specialization has coefficient 0.9 with variance 0.04. With the between-context
variance fixed at 0.04 the coefficient weights on own estimates are 0.8 for
the parent and 0.5 for the child. The precision-weighted common mean is
(20*0.5 + 12.5*0.9)/32.5, so the pooled parent coefficient is
0.8*0.5 + 0.2*mu and the pooled child coefficient is 0.5*0.9 + 0.5*mu.

The executing test
(`mechanism_partial_pooling_verification.rs`) loads `expected.json`, pools the
two contexts through the compiled partial-pooling route and compares the own
weights, the common mean and the pooled coefficients with the stored closed
forms within 1e-12. The oracle is closed form, worked by hand from the formulas,
not a recorded library output. The pooled values are model-conditional point
values of the pooled parameters; interval coverage is not measured here.

## Expected summary

Top-level keys: `calibration, child_estimate, child_variance, child_weight, common_mean, evidence_kind, evidence_proposition, evidence_roles, evidence_source, limitations, oracle, parent_estimate, parent_variance, parent_weight, pooled_child, pooled_parent, schema_version, tau_squared` (18 fields).
