# Supplied decision inputs

Run python_supplied_decisions.py with python/tests on PYTHONPATH. Local Python
3.11, optimized native extension with cached release dependencies. Median µs per
call over seven groups of five, including Python result creation. Each column
is measured independently. The reference ranks at a retained session look,
which includes checking the current source. A supplied posterior is fixed and
has a different publication unit. Compare every numerical field by float bits
and the ranking, method and uncertainty flags before timing.

| Input | Reference | Prepare | Prepare and run | Run |
| --- | ---: | ---: | ---: | ---: |
| Pooled, 5 observations | 359.39 | 14.11 | 112.95 | 82.31 |
| Pooled, 400 observations | 8272.11 | 13.27 | 7874.14 | 7993.01 |
| Hierarchical, seven respondents | 34468.50 | 26.53 | 33708.53 | 33577.30 |

The small pooled example benefits most. No material improvement over a fresh
binding is evident in the two expensive rankings. Each run repeats the full
calculation, with seed 13 for the pooled examples.

## Distribution functionals

The reference uses evaluate_functional with a prebuilt DecisionInput. The
prepared route takes the same supported law directly. It costs more to bind
than a single reference call. Use it when executing repeatedly. The two
paths agree on result bits and exported source bytes.

| Functional | Reference | Prepare | Prepare and run | Run |
| --- | ---: | ---: | ---: | ---: |
| Variance | 95.76 | 110.52 | 133.03 | 20.05 |
| Quantile at 0.75 | 87.52 | 106.04 | 125.24 | 19.45 |
