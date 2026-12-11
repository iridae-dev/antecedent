Use these routes when a conclusion rests on something the data cannot test, such as no unmeasured confounding, outcomes missing at random, or one mechanism shared by two populations. Each route carries the assumption as a declared range and reports how far the answer can move and where a conclusion tips. The range is an assumption range. It is never merged with sampling uncertainty.

You pass exact stratum quantities (`msm_sensitivity`), arm outcomes with missing entries (`mnar_sensitivity`), or an existing result (`validation`). You get back an object with the identified value, the range at a chosen strength of violation, and a tipping point.

To act on a range, hand it to a decision with `sensitivity_decision` on the [decide page](decide.md).
