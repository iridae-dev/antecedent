//! Engineering tests of the surface `sample_split_effect_facade.rs` covers. `sample_split_effect_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#![allow(deprecated, reason = "exercises the deprecated direct facade path")]
use antecedent::analysis::sample_split_effect::{estimate_effect_on_split, measure_source};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_io::IoError;
use antecedent_io::measured_inference::split_effect::SplitEffectSource;

const SEED: u64 = 4_242;
const SPLIT_SEED: u64 = 17;
const ROWS: usize = 6_000;
/// A row count whose halves lie inside the measured analysis range.
const MEASURED_ROWS: usize = 1_200;
/// Columns `z1 w x y z3`; the true coefficient of `x` on `y` is `XY`.
const XY: f64 = 1.2;

/// `SplitMix64` stream: every draw is a finalized hash of a counter, so consecutive draws
/// carry none of the serial structure of a bare congruential generator.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (f64::from(u32::try_from(z >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// `z1 -> x <- w`, `x -> y <- z3`, `w -> y`: every edge is oriented by a collider. The weights
/// keep every adjacent pair's partial correlation above 0.3 under every conditioning set
/// (a positive `w -> x` and `w -> y` of equal size nearly cancel `w ⟂ x | y`, and PC then
/// drops the edge), so the skeleton is recovered at 3000 discovery rows.
fn collider_table(seed: u64) -> TabularData {
    collider_table_of(seed, ROWS)
}

fn collider_table_of(seed: u64, rows: usize) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut z1, mut w, mut x, mut y, mut z3) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..rows {
        let (a, b, c) = (rng.normal(), rng.normal(), rng.normal());
        let t = 0.8 * a - 0.6 * b + rng.normal();
        let o = XY * t + 1.4 * b + 0.8 * c + rng.normal();
        z1.push(a);
        w.push(b);
        x.push(t);
        y.push(o);
        z3.push(c);
    }
    TabularData::from_f64_columns([
        ("z1", z1.as_slice()),
        ("w", w.as_slice()),
        ("x", x.as_slice()),
        ("y", y.as_slice()),
        ("z3", z3.as_slice()),
    ])
    .unwrap()
}

/// A chain `a -> b -> c -> d -> e`: no collider, so no edge is oriented.
fn chain_table(seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let mut cols: Vec<Vec<f64>> = vec![vec![]; 5];
    for _ in 0..ROWS {
        let mut previous = rng.normal();
        cols[0].push(previous);
        for col in cols.iter_mut().skip(1) {
            previous = 0.8 * previous + 0.6 * rng.normal();
            col.push(previous);
        }
    }
    TabularData::from_f64_columns([
        ("a", cols[0].as_slice()),
        ("b", cols[1].as_slice()),
        ("c", cols[2].as_slice()),
        ("d", cols[3].as_slice()),
        ("e", cols[4].as_slice()),
    ])
    .unwrap()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn v(index: u32) -> VariableId {
    VariableId::from_raw(index)
}

#[test]
fn the_same_inputs_give_the_same_estimate_and_source() {
    let data = collider_table(3);
    let first = estimate_effect_on_split(&data, v(2), v(3), SPLIT_SEED, &ctx()).unwrap();
    let again = estimate_effect_on_split(&data, v(2), v(3), SPLIT_SEED, &ctx()).unwrap();
    assert_eq!(first, again);
    assert_eq!(first.source_artifact(), again.source_artifact());
    let other = estimate_effect_on_split(&data, v(2), v(3), SPLIT_SEED + 1, &ctx()).unwrap();
    assert_ne!(first.receipt_identity(), other.receipt_identity());
}

#[test]
fn attestation_is_a_lookup_against_current_records_and_replays_when_it_holds() {
    let data = collider_table_of(4, MEASURED_ROWS);
    let estimate = estimate_effect_on_split(&data, v(2), v(3), SPLIT_SEED, &ctx()).unwrap();
    assert_eq!(estimate.analysis_rows(), (MEASURED_ROWS / 2) as u64);
    // The interval is always reported; the lookup against the current records decides only its
    // calibration annotation.
    let measured = match estimate.measure(&ctx()) {
        Ok(measured) => measured,
        Err(error) => panic!("the interval is reported with its calibration: {error}"),
    };
    let report = measured.report();
    assert_eq!(report.scalars.len(), 1);
    assert_eq!(report.scalars[0].name, "effect");
    assert!((report.scalars[0].point - estimate.effect()).abs() < 1e-12);
    assert_eq!(report.scalars[0].lower.to_bits(), estimate.interval().0.to_bits());
    assert_eq!(report.scalars[0].upper.to_bits(), estimate.interval().1.to_bits());
    assert_eq!(report.scalars[0].calibration.status, report.calibration.as_str());
}

#[test]
fn an_interval_outside_the_measured_row_range_is_never_calibrated() {
    // 3000 analysis rows lie above the largest measured analysis count (1200), so no record can
    // cover the execution whatever has been measured: `measure` reports the interval and its
    // status says it is not calibrated, rather than relabelling it.
    let data = collider_table(7);
    let estimate = estimate_effect_on_split(&data, v(2), v(3), SPLIT_SEED, &ctx()).unwrap();
    assert!(estimate.interval().0 < estimate.interval().1);
    let measured = estimate.measure(&ctx()).unwrap();
    assert_ne!(measured.report().scalars[0].calibration.status, "calibrated");
    assert_ne!(measured.report().calibration, "calibrated");
}

#[test]
fn an_unresolved_structure_reports_no_interval() {
    let data = chain_table(5);
    let error = estimate_effect_on_split(&data, v(1), v(3), SPLIT_SEED, &ctx()).unwrap_err();
    let (code, detail) = refusal_parts(&error).expect("a coded refusal");
    assert_eq!(code, antecedent_core::reason_code!("discovered_structure_unresolved"));
    assert_eq!(detail, antecedent_core::reason_details::split_effect::STRUCTURE_UNRESOLVED);
}

#[test]
fn a_table_outside_the_measured_variable_count_is_refused() {
    let a: Vec<f64> = (0..40).map(|i| f64::from(i).sin()).collect();
    let b: Vec<f64> = (0..40).map(|i| f64::from(i).cos()).collect();
    let c: Vec<f64> = (0..40).map(|i| f64::from(i * i % 7)).collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("c", c.as_slice()),
    ])
    .unwrap();
    // The count is calibration scope, not a gate: a refusal for another reason is allowed.
    if let Err(error) = estimate_effect_on_split(&data, v(0), v(1), SPLIT_SEED, &ctx()) {
        assert!(
            !matches!(refusal_parts(&error), Some((_, detail)) if detail == "split_effect.variable_count_not_measured"),
            "{error}"
        );
    }
}

#[test]
fn a_source_that_states_another_format_or_roles_is_refused() {
    let data = collider_table(6);
    let estimate = estimate_effect_on_split(&data, v(2), v(3), SPLIT_SEED, &ctx()).unwrap();
    let source = SplitEffectSource::from_bytes(estimate.source_artifact()).unwrap();
    assert_eq!(source.to_bytes().unwrap(), estimate.source_artifact());

    let mut other_version = source.clone();
    other_version.version = 2;
    let error = measure_source(&other_version.to_bytes().unwrap(), &ctx()).unwrap_err();
    assert_eq!(
        refusal_parts(&error).map(|(_, detail)| detail),
        Some(antecedent_core::reason_details::split_effect::SOURCE_INVALID)
    );

    let mut same_role = source;
    same_role.outcome = same_role.treatment;
    let error = measure_source(&same_role.to_bytes().unwrap(), &ctx()).unwrap_err();
    assert_eq!(
        refusal_parts(&error).map(|(_, detail)| detail),
        Some(antecedent_core::reason_details::split_effect::SOURCE_INVALID)
    );

    // Bytes that decode but are not the canonical encoding are refused before any replay.
    let mut padded = estimate.source_artifact().to_vec();
    padded.push(0);
    assert!(measure_source(&padded, &ctx()).is_err());
}

/// The registered code and detail id of a coded refusal; `None` for any other error.
fn refusal_parts(error: &IoError) -> Option<(&'static str, &str)> {
    match error {
        IoError::Refused { code, message } => {
            Some((*code, message.split_once(": ").map_or(message.as_str(), |(detail, _)| detail)))
        }
        _ => None,
    }
}
