// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use std::hint::black_box;
use std::time::Instant;

fn measure<T>(name: &str, mut run: impl FnMut() -> T, bytes: impl FnOnce(T) -> Vec<u8>) {
    let reference = bytes(run());
    let mut samples = [0; 21];
    for elapsed in &mut samples {
        let start = Instant::now();
        black_box(run());
        *elapsed = start.elapsed().as_nanos();
    }
    samples.sort_unstable();
    println!("BENCH {name} {} {} {}", samples[10], reference.len(), blake3::hash(&reference));
}

#[test]
#[ignore = "native serialization microbenchmarks"]
fn serialization_benchmark() {
    let mut state = 42u64;
    let words: Vec<_> = (0..131_072)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        })
        .collect();
    let small: Vec<_> =
        words.iter().map(|x| u32::try_from(x & u64::from(u32::MAX)).unwrap()).collect();
    let floats: Vec<_> = words.iter().copied().map(f64::from_bits).collect();
    let raw = f64s_to_le_bytes(&floats);
    measure("save-f64", || f64s_to_le_bytes(black_box(&floats)), std::convert::identity);
    measure(
        "load-f64",
        || f64s_from_le_bytes(black_box(&raw)),
        |v| v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
    measure("save-u32", || u32s_to_le_bytes(black_box(&small)), std::convert::identity);
    measure("save-u64", || u64s_to_le_bytes(black_box(&words)), std::convert::identity);
    let header = ArtifactContainer {
        kind: "bench",
        note: "serialization",
        max_bytes: None,
        artifact_id: "artifact",
        library_version: "3.2.0",
    };
    let repeated = vec![42u8; raw.len()];
    for (name, invariant) in [("study-raw", &raw), ("study-zstd", &repeated)] {
        measure(
            name,
            || {
                crate::compiled_study::write(crate::compiled_study::StudyParts {
                    invariant,
                    bodies: &[],
                    claim: Some(b"claim"),
                })
                .unwrap()
                .bytes
            },
            std::convert::identity,
        );
    }
    for (case, count, payload) in [
        ("tiny", 1, &raw[..128]),
        ("raw", 1, &raw[..]),
        ("zstd", 1, &repeated[..]),
        ("wide", 128, &raw[..256]),
        ("mixed", 8, &raw[..65536]),
    ] {
        let names: Vec<_> = (0..count).map(|i| format!("section-{i}")).collect();
        let ids: Vec<_> = names.iter().map(String::as_str).collect();
        let parts: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| OutSection {
                id,
                content_type: CONTENT_BYTES,
                bytes: if case == "mixed" && i % 2 == 1 {
                    &repeated[..payload.len()]
                } else {
                    payload
                },
            })
            .collect();
        let save = || encode_container(&header, black_box(&parts)).unwrap();
        let file = save();
        let load = || decode_container("bench", 1 << 24, &ids, black_box(&file)).unwrap();
        for (part, actual) in parts.iter().zip(load()) {
            assert_eq!(part.bytes, actual);
        }
        measure(&format!("save-{case}"), save, std::convert::identity);
        measure(&format!("load-{case}"), load, |v| v.concat());
        if case == "wide" {
            measure("kind-wide", || container_kind(black_box(&file)).unwrap(), String::into_bytes);
        }
    }
}
