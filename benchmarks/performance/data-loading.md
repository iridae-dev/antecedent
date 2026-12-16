# Arrow and file loading microbenchmarks

Measured on Apple Silicon (arm64), rustc 1.97.1, with the data crate at
`c57826883f` as baseline. Run the ignored test with the same harness on both
versions. Only the data package has opt-level 3. Dependencies use the test
profile. The IPC feature enables the shared file conversion code.

```sh
cargo --config 'profile.test.package.antecedent-data.opt-level=3' test --offline -p antecedent-data --features ipc --lib loading_benchmark -- --ignored --nocapture
```

Each row reports median wall time in nanoseconds over 21 calls after one
warm-up. Timings include output destruction and exclude input construction
and verification. These measure in-memory stages with combined changes.
They do not estimate disk throughput or attribute gains to individual edits.

| Stage | Before ns | After ns | Time saved |
|---|---:|---:|---:|
| file-Date32 | 991,583 | 758,083 | 23.5% |
| file-Date64 | 989,250 | 800,375 | 19.1% |
| arrow-Microsecond | 394,125 | 207,875 | 47.3% |
| file-Timestamp(Microsecond, None) | 999,125 | 794,209 | 20.5% |
| arrow-Nanosecond | 406,666 | 214,416 | 47.3% |
| file-Timestamp(Nanosecond, None) | 1,019,167 | 794,041 | 22.1% |
| file-Utf8 | 2,609,417 | 2,285,667 | 12.4% |
| codes | 3,746,416 | 1,841,833 | 50.8% |
| file-LargeUtf8 | 2,611,083 | 2,237,708 | 14.3% |
| file-Utf8View | 2,576,334 | 2,208,750 | 14.3% |
| float | 579,250 | 114,542 | 80.2% |
| int | 550,875 | 86,084 | 84.4% |
| time | 551,958 | 91,583 | 83.4% |
| vector | 589,292 | 119,459 | 79.7% |

## Changes and inputs

- File Date32, Date64 and timestamp conversion now consume typed arrays
  directly. Each avoids a temporary vector of optional i64 values.
- Utf8, LargeUtf8 and Utf8View ingestion stream borrowed labels into the
  category index, avoiding a temporary vector of optional string references.
- Arrow timestamp conversion dispatches once per array. Both paths retain
  checked integer multiplication, zero storage for nulls and exact nanoseconds.
- Nullable Arrow input copies packed bits from the slice offset. Chunk
  assembly writes packed bits at the running row offset.
- Float, integer, timestamp, category and fixed-vector concatenation reserve
  payload and validity capacity from checked row totals. Vector width uses
  checked multiplication. Floating-point payloads still use slice copies.

File and Arrow conversions use 65,536 rows with every seventh row null.
The categorical case joins five such chunks. Other joins use 13 chunks
of 8,191 rows with repeating 0xad validity bytes and nonzero padding.
Float inputs include negative zero, the smallest positive subnormal,
the largest finite value and a NaN payload. Integers include i64 extrema.

## Bit comparison

All 14 before/after BLAKE3 hashes matched. The harness hashes the file
column digest (zeros for non-file cases), raw validity bytes, little-endian
payloads including invalid slots, and category domain debug output where
applicable. Debug formatting can change between library versions.
The shared hashes below are in table order.

```text
file-Date32 b5089bba95174bd5d436bd30bdaac33f65934e983d2f4edb14a855cce3e6204a
file-Date64 c29865f1c87096f976b90c910bfe9fa264609b04c0a2bf89f1980c0165c97f31
arrow-Microsecond d8070cc504b1362da5dbde61e6534a9ea27e81f19db4390f61533fca60f2f3cb
file-Timestamp(Microsecond, None) 119e592808d017288177aee529ba1ed2a9a8f27dd7a1918ebafa85afb11a220e
arrow-Nanosecond 9e163648851b4dbbc057efdad215863464433029b5f0c4bc6267909d913d8987
file-Timestamp(Nanosecond, None) 42cfd5ef6549450b762189942ccd1dd2ce2309ce8b7cf604b7fd8203b950af11
file-Utf8 cba879de375b94b949f874a398e02d19723181fb0feea248017ecceb1a101297
codes c381e9036ba7082dca4d6e90c72fa7ae418e6d6422a6ae07ede176002476e8f8
file-LargeUtf8 cba879de375b94b949f874a398e02d19723181fb0feea248017ecceb1a101297
file-Utf8View cba879de375b94b949f874a398e02d19723181fb0feea248017ecceb1a101297
float d71ff281d86a7d4e42bbb81ce139ca6da45dac1cf07ddd406720c9ae0660ad3b
int 5068ca3d028bac7540983952e7f97c99c750dabf72ad7575a1fe73c8260a15f3
time 7b005320fa740a614778d1c8b392085f02b730889b162e4d37436ec9dd6073a8
vector 16c52579198d8a586beea789f5286f87a2736828caadaa048ea0a536df3a9f5e
```
