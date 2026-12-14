# Survival and competing-risk performance

**3.2.0 tip · December 14, 2026 · Apple M1 Max.** This reference follows randomized survival from preparation through estimation, resampling, and artifact consumption. It records **39 public stage/size cells** and **36 native cells** on the same input shape and planted event schedule. The fixture has 128, 512, or 2,048 subjects per arm, ties at known event times, and follow-up through the horizon. [Public samples](survival-samples-ddc24cabb2.json) · [Native samples](native-scaling-ddc24cabb2.csv) · [Run the benchmarks](reproduce.md#tutorial-workflows-and-native-scaling)

The ordinary RMST contrast is **0.25** time units and the ordinary cause-one cumulative incidence difference is **−0.125**. The delayed-entry variant changes the risk sets and checks both contrasts against the corresponding hand calculation. The fixed-weight variant applies caller-supplied censoring probabilities on a four-point grid. Each timed public call has a separate checked warmup and seven measured repetitions in a fresh worker. The artifact consumer checks the stored answer and retained identity.

## Public route stages

| Operation | 128 per arm ms (range) | 512 per arm ms (range) | 2,048 per arm ms (range) | Peak worker MiB, largest input |
| --- | ---: | ---: | ---: | ---: |
| Prepare the Kaplan–Meier / RMST study | 0.703 (0.649–1.151) | 1.042 (0.957–1.334) | 1.492 (1.331–1.691) | 117.4 |
| Execute prepared Kaplan–Meier / RMST | 1.355 (1.233–1.595) | 1.376 (1.160–1.556) | 1.460 (1.341–1.629) | 115.6 |
| Complete Kaplan–Meier / RMST from resident input | 2.358 (2.063–2.775) | 2.231 (2.098–3.009) | 3.320 (2.974–3.562) | 118.7 |
| Kaplan–Meier / RMST with delayed entry | 1.364 (1.128–1.627) | 1.592 (1.354–1.696) | 1.293 (1.135–1.641) | 117.6 |
| Kaplan–Meier / RMST with fixed censoring weights | 1.432 (1.265–1.773) | 1.694 (1.604–1.905) | 1.669 (1.598–1.885) | 154.2 |
| Kaplan–Meier / RMST with a 299-draw pointwise interval | 3.775 (3.623–4.263) | 7.153 (6.795–7.366) | 19.570 (19.365–19.779) | 147.9 |
| Kaplan–Meier / RMST with a 399-draw simultaneous band | 8.041 (7.538–8.255) | 16.040 (15.786–16.405) | 49.389 (49.099–49.725) | 144.6 |
| Encode the Kaplan–Meier / RMST result | 0.479 (0.417–0.595) | 0.414 (0.374–0.522) | 0.428 (0.369–0.514) | 115.5 |
| Verify and consume the stored RMST result | 1.082 (0.995–1.366) | 0.948 (0.897–1.353) | 0.959 (0.904–1.418) | 120.8 |
| Execute prepared Aalen–Johansen incidence | 1.420 (1.284–1.612) | 1.436 (1.164–1.745) | 1.363 (1.144–1.621) | 116.0 |
| Aalen–Johansen with delayed entry | 1.257 (1.116–1.620) | 1.668 (1.407–2.012) | 1.457 (1.226–1.691) | 115.2 |
| Aalen–Johansen with fixed censoring weights | 1.721 (1.507–1.928) | 3.396 (1.767–4.615) | 1.638 (1.496–2.086) | 149.4 |
| Aalen–Johansen with a 399-draw simultaneous band | 9.088 (8.834–9.397) | 19.258 (18.869–27.338) | 60.229 (59.769–60.722) | 146.3 |

At 512 subjects per arm, the full resident-table RMST point route takes **2.231 ms**, including **1.042 ms** median for the separate prepare-only call. Prepared point execution takes **1.376 ms** and the 399-draw route with scalar intervals and a simultaneous band takes **16.040 ms**. The corresponding 299-draw pointwise cell omits the band. The two interval cells use different resampling counts.

All **399** requested subject replicates were valid in the 512-per-arm RMST band cell. The point estimate encodes to **12,050 bytes**. The stored-result check is timed separately from the analysis. Worker RSS includes Python and fixture setup and describes the complete worker footprint.

## Native risk sets and resampling

The point rows instantiate the underlying product-limit and Aalen–Johansen risk-set operations directly. The interval and band rows isolate the native 299-draw pointwise bootstrap and 399-draw whole-grid band construction, respectively. On the higher-level route, requesting a band also returns pointwise intervals. Allocator counts and extra live peaks use a separate invocation of the operation. [Sweep methodology](native-scaling-results.md#measurement-contract)

| Native operation, 512 per arm | Median µs | Allocation calls | Allocated bytes | Peak additional live bytes |
| --- | ---: | ---: | ---: | ---: |
| Kaplan–Meier/RMST, point, ordinary risk sets | 11.04 | 60 | 47,752 | 9,792 |
| Kaplan–Meier/RMST, point, delayed entry | 15.54 | 76 | 64,072 | 13,888 |
| Kaplan–Meier/RMST, point, delayed entry and known censoring | 27.37 | 61 | 41,888 | 11,328 |
| Kaplan–Meier/RMST, pointwise interval | 4,939.25 | 18,099 | 14,881,400 | 40,440 |
| Kaplan–Meier/RMST, simultaneous band | 6,533.83 | 24,202 | 19,869,712 | 39,000 |
| Aalen–Johansen, point, ordinary risk sets | 12.73 | 69 | 56,016 | 9,792 |
| Aalen–Johansen, point, delayed entry | 17.14 | 85 | 72,336 | 13,888 |
| Aalen–Johansen, point, delayed entry and known censoring | 29.35 | 70 | 50,152 | 11,328 |
| Aalen–Johansen, pointwise interval | 6,088.92 | 20,790 | 17,352,336 | 40,440 |
| Aalen–Johansen, simultaneous band | 8,154.92 | 27,802 | 23,175,312 | 39,000 |

The native RMST band allocates **19.87 MB cumulatively**, with a **38.1 KiB** additional live-heap peak. The point risk-set call allocates **47,752 bytes**. The full route makes the resampling cost visible, and the native heap counters identify where allocation churn enters.

The fixture fixes the event grid at four points and keeps both arms supported through the horizon. It establishes row-count scaling for these variants. A dense set of distinct event times, stratified fitted censoring, and estimation of censoring weights need separate results.
