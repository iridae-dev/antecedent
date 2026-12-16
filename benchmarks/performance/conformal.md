# Conformal prediction

## Fixed Gaussian split

The comparative Rust profile enters through `declared_law::conformal_gaussian`. That function returns a lower bound, upper bound and width. It used to expand a fixed law into one owned copy per observation and prepare an artifact it never returned. It now admits the law once, preserves the program question, and computes those bounds directly. Each call checks the input, reads the outcomes and recomputes the rank and width. The implementation retains no outcomes or calibrated results.

### Final comparison against df6258af2f

This run uses the production changes through bba6e9cc02. The `wire` selector includes input JSON parsing, the actual model-backed Gaussian declaration builder, synthetic observation identities, preparation of the v1 question digest, split calibration and construction of the three-field JSON value. The focused binary excludes planner dispatch, the support gate, publication, any Python boundary and baseline report formatting. These ratios compare Antecedent revisions. They do not measure performance against MAPIE.

Median microseconds per call across 21 alternating process pairs. Each process runs one initial call at each size, then the repeated cases, with 10 calls per batch at 1,000 and one at 10,000. The first 10,000-row call can reuse the public key blocks populated by the 1,000-row case. Changed calls add 0.000123 to every outcome after the first on each iteration. The timer includes that change and retains results for comparison. Cache hits depend on encoded length, declaration content and key layout. Changing the encoded length can require rebuilding the suffix. Batch order is fixed within a process, so differences between warm cases should not be attributed to the change in outcomes.

| Rows | Call | Before µs | After µs | Speedup |
| ---: | --- | ---: | ---: | ---: |
| 1,000 | First at size | 3,233.0 | 325.0 | 9.95× |
| 1,000 | Warm | 3,103.2 | 47.1 | 65.89× |
| 1,000 | Warm, changed outcomes | 3,081.1 | 42.7 | 72.16× |
| 10,000 | First at size | 31,814.0 | 2,568.0 | 12.39× |
| 10,000 | Warm | 30,658.0 | 296.0 | 103.57× |
| 10,000 | Warm, changed outcomes | 30,897.0 | 233.0 | 132.61× |

### General calibration and export

The ordinary prepared API still retains all ordered law digests and can export a portable artifact. The final comparison below uses 11 alternating pairs of eight calls. Times are median microseconds per batch. Combined excludes the separate export timer.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| identity-repeat | 7268 | 211 | 34.45× |
| admit-repeat | 7441 | 209 | 35.60× |
| record-repeat | 1865 | 77 | 24.22× |
| question-repeat | 2693 | 815 | 3.30× |
| seal-repeat | 5652 | 878 | 6.44× |
| export-repeat | 4919 | 2743 | 1.79× |
| combined-repeat | 18009 | 2191 | 8.22× |
| identity-vary | 7194 | 201 | 35.79× |
| admit-vary | 7455 | 210 | 35.50× |
| record-vary | 1866 | 1880 | 0.99× |
| question-vary | 2959 | 1011 | 2.93× |
| seal-vary | 6171 | 1071 | 5.76× |
| export-vary | 5568 | 2987 | 1.86× |
| combined-vary | 18973 | 4634 | 4.09× |
| identity-distinct | 7860 | 8077 | 0.97× |
| admit-distinct | 8141 | 8320 | 0.98× |
| record-distinct | 1856 | 1885 | 0.98× |
| question-distinct | 3066 | 1017 | 3.01× |
| seal-distinct | 6089 | 1146 | 5.31× |
| export-distinct | 5602 | 3071 | 1.82× |
| combined-distinct | 19657 | 12633 | 1.56× |

### Correctness

The paired runner checks complete probe output for every execution, including program question digests, interval bounds and widths, artifact identities and serialized bytes where applicable. Every general export also replayed with its retained identity. Signed-zero and mixed runs of Gaussian, moments, finite table, location-scale and weighted or unweighted draw laws matched the original per-row content digests. The release probe passed 21 admission, validation and artifact tests. The standalone stats module passed 24 additional tests with a debug test-support core. No full workspace build was run.

## Reproduction and incremental runs

Baseline df6258af2f, arm64 macOS, rustc 1.97.1, optimized thin LTO. The [probe](conformal/probe.rs) runs eight split calibrations per batch with 1,024 Gaussian calibration rows and one test row. Repeat holds all parameters constant. Vary changes the mean on every row under one declaration. Distinct also changes the native model per row and declares the common predictor assumption. Keys are unique counter bytes and the predictor is not fitted. Incremental comparisons use nine alternating pairs unless specified otherwise. Times are median batch microseconds. The combined timer covers disjointness, admission, record and question construction, law extraction, calibration and in-memory artifact creation. It excludes predictor construction, the facade publication gate, report assembly, export and replay. Individual timers overlap. The seal timer includes cloning the record and result.

The [builder](conformal/build.py) compiles the admission, validation, statistics and wire modules and extracts the Gaussian builder and facade record functions from each revision. It uses compatible release dependencies in target/release/deps. Set SERDE_RLIB or the corresponding uppercase crate name with suffix _RLIB to select a matching build when multiple exist. The probe compares program questions, identities and complete exported bytes via the paired runner and replays each export against its retained identity.

```sh
b=benchmarks/performance
out=$(mktemp -d)
python3 "$b/conformal/build.py" df6258af2f "$out/start"
python3 "$b/conformal/build.py" - "$out/end"
python3 "$b/pair_resampling.py" "$out/start" "$out/end" wire 21
python3 "$b/pair_resampling.py" "$out/start" "$out/end" '' 11
python3 "$b/pair_resampling.py" "$out/start" "$out/end" fixed 15
python3 "$b/conformal/build.py" - "$out/tests" --test
"$out/tests"
```

## Collapse adjacent equal law identities

The equality check includes the full declaration, form, dimension, basis and operation set. Distinct identities still go through canonical set encoding. All three outputs matched and eight focused tests passed.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| identity-repeat | 7154 | 204 | 35.07× |
| admit-repeat | 7685 | 372 | 20.66× |
| combined-repeat | 18207 | 10899 | 1.67× |
| identity-vary | 7235 | 201 | 36.00× |
| admit-vary | 7781 | 367 | 21.20× |
| combined-vary | 19125 | 11715 | 1.63× |
| identity-distinct | 7933 | 8058 | 0.98× |
| admit-distinct | 8439 | 8313 | 1.02× |
| combined-distinct | 20012 | 19741 | 1.01× |

## Compute the portable seal at export

Compared with a1956adc94. In-memory calibration retains the identity alone. Export still seals the complete wire with its actual identifier and replay independently recomputes the seal. All outputs matched and eight tests passed.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| seal-repeat | 5511 | 2738 | 2.01× |
| export-repeat | 4950 | 5079 | 0.97× |
| combined-repeat | 10775 | 7973 | 1.35× |
| seal-vary | 6067 | 2960 | 2.05× |
| export-vary | 5525 | 5590 | 0.99× |
| combined-vary | 11531 | 8602 | 1.34× |
| seal-distinct | 6095 | 3070 | 1.99× |
| export-distinct | 5450 | 5480 | 0.99× |
| combined-distinct | 19626 | 16377 | 1.20× |

## Retain a digest per row without rehashing identical content

Compared with 861a3ddab6. Bit comparisons guard reuse, including signed zeros. Five forms have explicit comparisons. Mixtures and products retain the per-row encoder. The record timer improved 24.86× for repeated laws and cost about 3% more for distinct content. Eight focused tests, the complete byte comparison and a signed-zero sequence against independent per-row digests passed.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| record-repeat | 1840 | 74 | 24.86× |
| combined-repeat | 7884 | 6114 | 1.29× |
| record-vary | 1845 | 1899 | 0.97× |
| combined-vary | 8426 | 8534 | 0.99× |
| record-distinct | 1842 | 1900 | 0.97× |
| combined-distinct | 16175 | 16242 | 1.00× |

## Encode v1 digest lists directly

Compared with d204e8c635. The question and identity still hash definite CBOR arrays of unsigned integers. Ciborium writes the other fields. Export and verification use the original full-wire codec. All three comparisons matched and nine tests passed, including every byte value and sequence length boundaries up to 65,536.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| question-repeat | 2707 | 966 | 2.80× |
| seal-repeat | 2712 | 1016 | 2.67× |
| combined-repeat | 6139 | 2630 | 2.33× |
| question-vary | 2950 | 1098 | 2.69× |
| seal-vary | 2995 | 1143 | 2.62× |
| combined-vary | 8557 | 4795 | 1.78× |
| question-distinct | 2951 | 1094 | 2.70× |
| seal-distinct | 3022 | 1150 | 2.63× |
| combined-distinct | 16427 | 12703 | 1.29× |

## Reuse encoded digest rows

Compared with c98b997574. Stage a single digest in a 66-byte buffer and reuse its occupied prefix only after full digest equality. Every output matched and nine tests passed.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| question-repeat | 966 | 804 | 1.20× |
| seal-repeat | 1026 | 865 | 1.19× |
| combined-repeat | 2631 | 2276 | 1.16× |
| question-vary | 1129 | 1009 | 1.12× |
| seal-vary | 1154 | 1056 | 1.09× |
| combined-vary | 4852 | 4628 | 1.05× |
| question-distinct | 1115 | 1010 | 1.10× |
| seal-distinct | 1166 | 1086 | 1.07× |
| combined-distinct | 12688 | 12547 | 1.01× |

## Fixed Gaussian split workflow

The comparative Rust profile calls conformal_gaussian. This bounds-only API now admits one predictor and publishes the original program question. It expands the means under the original admission charge and polls cancellation at the same rows. It returns the calibrated bounds directly. Prepared intervals still own their replay artifacts. The fixed selector compares the identity input and outcome bits including signed bounds at 1, 9, 1,000 and 10,000 rows. Fifteen pairs use deterministic sine outcomes. First times one execution per shape, then fixed times 10 calls at 1,000 rows or one at 10,000. Timers start with a built law, include cloned laws and generated keys where applicable, and exclude JSON, dispatch, publication and report formatting. Sixteen tests passed. These are Rust timings, not a direct MAPIE comparison. Changes relative to 55f48ea170 follow.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 787 | 309 | 2.55× |
| fixed-1000 | 6511 | 2723 | 2.39× |
| first-10000 | 7727 | 2781 | 2.78× |
| fixed-10000 | 6577 | 2631 | 2.50× |

## Fixed Gaussian path versus df6258af2f

Use the same builder and paired runner with selector fixed and 15 pairs.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 2867 | 297 | 9.65× |
| fixed-1000 | 27678 | 2625 | 10.54× |
| first-10000 | 28504 | 2627 | 10.85× |
| fixed-10000 | 27751 | 2518 | 11.02× |

## Bounded synthetic key reuse

Against 50b652f2e5. The first 16,384 deterministic observation keys are populated in blocks of 64. No caller data is retained. The first 10,000-row call follows the 1,000-row call and can reuse its first 960 keys. Cold timings are roughly flat. Sixteen tests and the fixed output comparison passed.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 294 | 301 | 0.98× |
| fixed-1000 | 2592 | 1493 | 1.74× |
| first-10000 | 2604 | 2622 | 0.99× |
| fixed-10000 | 2498 | 1339 | 1.87× |

## Select the split width without a distinctness sort

Against d79378d0b2. The interval outcome publishes the lower bound alone. It uses the same checked scores, lease, finite-sample rank and selection kernel. The full statistical API still computes distinctness and the upper bound. All fixed cases matched, including the vacuous rank. The 16 release module tests and 24 standalone stats tests (debug test-support core) passed.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 315 | 289 | 1.09× |
| fixed-1000 | 1504 | 1400 | 1.07× |
| first-10000 | 2598 | 2472 | 1.05× |
| fixed-10000 | 1335 | 1206 | 1.11× |

## Reuse public key encodings

Relative to ca77d86e83. Each lazily initialized block also retains at most 4,224 encoded bytes (under 1.6 MiB total for keys and bytes across all blocks). The question encoder compares every key before copying any cached block. A mismatch falls back to the original row encoder. All 17 tests passed, including a mixed record exceeding the cache limit.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 289 | 299 | 0.97× |
| fixed-1000 | 1412 | 1134 | 1.25× |
| first-10000 | 2498 | 2479 | 1.01× |
| fixed-10000 | 1224 | 936 | 1.31× |

## Reuse aligned BLAKE3 subtrees of fixed v1 question suffixes

Relative to b2afc80b12. The probe now also rotates outcomes on every changed call and compares every question digest and outcome, with rotation included in the timer. Every prefix is encoded and hashed again. One per-thread entry stores the repeated law digest, layout, right subtree chaining values and at most 128 KiB of deterministic padding from the public key array. Eligibility requires 256–16,384 deterministic keys, identical calibration and single test digests, NotFitted and no coverage annotation. Input offsets must match. Misses build the tree from the original bytes. Nineteen tests passed, including comparisons with CanonicalWriter around subtree boundaries and a separate v1 tuple encoder on mutated inputs. The locked BLAKE3 version remains 1.8.7. The manifest now requires 1.8.5 or later for the subtree API.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 304 | 318 | 0.96× |
| fixed-1000 | 1164 | 485 | 2.40× |
| changed-1000 | 1134 | 468 | 2.42× |
| first-10000 | 2601 | 2554 | 1.02× |
| fixed-10000 | 1022 | 295 | 3.46× |
| changed-10000 | 1030 | 232 | 4.44× |

## Reuse partial key blocks

Against 12d764a330. Requests of at least 64 rows populate the last partial block once. Only its requested prefix enters the question. The 19 focused tests and complete fixed probe passed.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 311 | 320 | 0.97× |
| fixed-1000 | 476 | 382 | 1.25× |
| changed-1000 | 459 | 363 | 1.26× |
| first-10000 | 2521 | 2509 | 1.00× |
| fixed-10000 | 290 | 277 | 1.05× |
| changed-10000 | 229 | 220 | 1.04× |

## Validate uniform declarations once per role

Against 8a94c22464. Each role keeps one representative only if all declaration and identity inputs match. A differing basis, dimension, operation, form or declaration retains every row and the original refusal indices. The reference bytes and 20 tests passed, including denial of a required capability at row 17.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| admit-repeat | 375 | 213 | 1.76× |
| combined-repeat | 2383 | 2248 | 1.06× |
| admit-vary | 367 | 207 | 1.77× |
| combined-vary | 4764 | 4578 | 1.04× |
| admit-distinct | 8253 | 8334 | 0.99× |
| combined-distinct | 12706 | 12846 | 0.99× |

## Serialize the portable wire once

Against 5b4bcc198b. Hash the tagged pair with the empty seal, then replace the last empty string with the computed seal. If the expected final field is absent, use the independent serializer. The verifier still recomputes the original seal. All exported bytes matched. Twenty-one tests passed, including independent v1 serialization at artifact ID length boundaries and rejection of altered bytes.

| Stage | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| export-repeat | 5078 | 2798 | 1.81× |
| export-vary | 5502 | 3036 | 1.81× |
| export-distinct | 5622 | 3071 | 1.83× |

## Implicit fixed split inputs

Against 99e760be23 with the wire selector. Fifteen alternating pairs, ten calls at 1,000 rows and one at 10,000 for the repeated batches. Synthetic keys and repeated law digests are produced on a suffix miss. A hit still hashes all supplied outcomes and recalibrates. Artifact verification continues to read the full ordered inputs. All 22 tests passed including independent digest comparisons through 50,000 rows, signed zeros and changed outcomes.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 321 | 319 | 1.01× |
| fixed-1000 | 466 | 427 | 1.09× |
| changed-1000 | 425 | 384 | 1.11× |
| first-10000 | 2545 | 2524 | 1.01× |
| fixed-10000 | 297 | 202 | 1.47× |
| changed-10000 | 234 | 197 | 1.19× |

## Encode full-width outcomes directly

Against a90832de7a. Finite outcomes that cannot round-trip through binary32 require binary64 in canonical CBOR. Shorter encodings and exceptional values still use ciborium. Same wire batches and 15 pairs. All 23 tests passed, including special values, signed zeros and independent serialization of questions and seals.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 311 | 311 | 1.00× |
| fixed-1000 | 418 | 383 | 1.09× |
| changed-1000 | 383 | 336 | 1.14× |
| first-10000 | 2483 | 2465 | 1.01× |
| fixed-10000 | 200 | 160 | 1.25× |
| changed-10000 | 195 | 156 | 1.25× |

## Python outcome conversion

Median of 61 calls on the same updated extension, using the comparative Gaussian law, seed 73 and alpha 0.1. Compare the explicit Python float list comprehension with passing the original list. Each returned dictionary matched. The binding also accepts aligned native float64 vectors in logical order and preserves Python float conversions for other iterables. Tests cover reversed, strided and byte-swapped arrays, strings, errors and a conversion that extends its own list. All 87 declared-law and result tests passed.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| 1000 | 67.38 | 48.92 | 1.38× |
| 10000 | 327.04 | 179.50 | 1.82× |
| 50000 | 1443.92 | 713.62 | 2.02× |
