Use these modules when the variable you observe is a noisy stand-in for the one you care about. A measurement model declares how the recorded indicator relates to the latent construct, for example a test's sensitivity and specificity. You pass the model, the analysis it serves and the data; you get a corrected estimate next to the naive one.

`exposure_measurement` and `measurement_exposure` declare errors in an exposure that `analyze` consumes through its `measurement=` argument. `scientific_bridge` connects one scientific quantity to another, and `predictive_assessment` scores a predictive law against held-out data with proper scores and calibration checks.

Corrected estimates are results like any other: [read them](results.md) and [cite them](evidence.md).
