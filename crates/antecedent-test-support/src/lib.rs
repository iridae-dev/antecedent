//! Shared helpers for the Antecedent workspace's integration tests.
//!
//! This crate is `publish = false` and is only ever a `[dev-dependencies]` entry of
//! other workspace crates. It depends on `std`, `serde` and `serde_json` alone and on no
//! Antecedent crate, so it can never introduce a dependency cycle. Helpers that name
//! Antecedent types, and the calibration harness, stay crate-local.

#![forbid(unsafe_code)]

pub mod slice_cases;

use std::path::{Path, PathBuf};

/// The `assurance/verification/conformance/` directory at the repository root joined with `relative`.
///
/// Read at run time from the calling test's `CARGO_MANIFEST_DIR`, which cargo and nextest
/// set: a compiled-in path would name the checkout that built the binary. Every crate that
/// uses this lives at `crates/<name>`, so `../..` is the repository root.
#[must_use]
pub fn conformance_dir(relative: &str) -> PathBuf {
    Path::new(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance")
    .join(relative)
}

/// Parse `expected.json` from a conformance fixture directory.
///
/// # Panics
///
/// Panics if the file is missing or is not valid JSON.
#[must_use]
pub fn load_expected_json(dir: &Path) -> serde_json::Value {
    let raw = std::fs::read_to_string(dir.join("expected.json")).expect("expected.json");
    serde_json::from_str(&raw).expect("parse expected.json")
}

/// Read a fixture's bytes, panicking with `regenerate_hint` when it is missing.
///
/// # Panics
///
/// Panics, naming the path and `regenerate_hint`, if the file cannot be read.
#[must_use]
pub fn read_fixture_bytes(dir: &Path, name: &str, regenerate_hint: &str) -> Vec<u8> {
    let path = dir.join(name);
    std::fs::read(&path).unwrap_or_else(|error| {
        panic!("missing cross-surface fixture {} ({error}); {regenerate_hint}", path.display())
    })
}

/// Parse the JSON fixture `name` in `dir` into `T`, panicking with `regenerate_hint` when the
/// file is missing.
///
/// # Panics
///
/// Panics if the file is missing or does not parse as `T`.
#[must_use]
pub fn load_json_fixture<T: serde::de::DeserializeOwned>(
    dir: &Path,
    name: &str,
    regenerate_hint: &str,
) -> T {
    let bytes = read_fixture_bytes(dir, name, regenerate_hint);
    serde_json::from_slice(&bytes).unwrap_or_else(|error| panic!("{name} does not parse: {error}"))
}

/// Assert `|actual - expected| <= tolerance`.
///
/// # Panics
///
/// Panics, naming both values and the tolerance, when they differ by more.
#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        within(actual, expected, tolerance),
        "{actual} differs from {expected} by more than {tolerance}"
    );
}

/// Assert two slices have one length and agree elementwise within `tolerance`.
///
/// # Panics
///
/// Panics on a length mismatch or on the first element that differs by more than `tolerance`.
#[track_caller]
pub fn assert_all_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "slice lengths differ");
    for (actual, expected) in actual.iter().zip(expected) {
        assert_close(*actual, *expected, tolerance);
    }
}

/// Assert two floats have identical bits (so `NaN` equals the same `NaN` and `0.0` differs from `-0.0`).
///
/// # Panics
///
/// Panics, naming both values, when the bit patterns differ.
#[track_caller]
pub fn assert_bits_eq(actual: f64, expected: f64) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{actual} differs from {expected} bit for bit"
    );
}

/// Assert two slices have one length and identical bits elementwise.
///
/// # Panics
///
/// Panics on a length mismatch or on the first element whose bits differ.
#[track_caller]
pub fn assert_all_bits_eq(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "slice lengths differ");
    for (actual, expected) in actual.iter().zip(expected) {
        assert_bits_eq(*actual, *expected);
    }
}

/// Whether two floats have identical bits.
#[must_use]
pub fn bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// `|a - b| <= tol`.
#[must_use]
pub fn within(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

/// Dot product of two slices, truncated to the shorter.
///
/// Kept here rather than calling `antecedent_kernels::dot`: this crate depends on no Antecedent
/// crate, and a test oracle should not share code with the function it checks.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The logistic function `1 / (1 + exp(-x))`.
///
/// The textbook formula on purpose: it is the independent oracle the tests compare
/// `antecedent_kernels::sigmoid` and the model code against, and it is accurate on the moderate
/// arguments tests use.
#[must_use]
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// A copy of `bytes` with every bit of the final byte flipped.
///
/// # Panics
///
/// Panics if `bytes` is empty.
#[must_use]
pub fn flip_last_byte(bytes: &[u8]) -> Vec<u8> {
    let mut copy = bytes.to_vec();
    *copy.last_mut().expect("non-empty artifact") ^= 0xFF;
    copy
}
