// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::file_source::{BenchmarkColumnState, FileColumn, FileColumnKind};
use crate::global_index::GlobalId;
use arrow_array::{
    Date32Array, Date64Array, LargeStringArray, StringArray, StringViewArray,
    TimestampMicrosecondArray, TimestampNanosecondArray,
};
use std::hint::black_box;
use std::time::Instant;

fn measure(name: &str, mut load: impl FnMut() -> (OwnedColumn, [u8; 32])) {
    let (column, digest) = load();
    let mut hash = blake3::Hasher::new();
    hash.update(&digest);
    hash.update(column.as_view().validity().raw_bytes());
    match column {
        OwnedColumn::Categorical(c) => {
            for code in c.codes.iter() {
                hash.update(&code.raw().to_le_bytes());
            }
            hash.update(format!("{:?}", c.domain).as_bytes());
        }
        OwnedColumn::Timestamp(c) => {
            for x in c.values_ns.iter() {
                hash.update(&x.to_le_bytes());
            }
        }
        OwnedColumn::Int64(c) => {
            for x in c.values.iter() {
                hash.update(&x.to_le_bytes());
            }
        }
        OwnedColumn::Float64(c) => {
            for x in c.values.as_slice() {
                hash.update(&x.to_le_bytes());
            }
        }
        OwnedColumn::FixedVector(c) => {
            for x in c.values.iter() {
                hash.update(&x.to_le_bytes());
            }
        }
        OwnedColumn::Boolean(_) => unreachable!(),
    }
    let mut times = [0; 21];
    for t in &mut times {
        let start = Instant::now();
        black_box(load());
        *t = start.elapsed().as_nanos();
    }
    times.sort_unstable();
    println!("{name} {} {}", times[10], hash.finalize());
}

#[test]
#[ignore = "timing harness: isolated loader timings"]
fn loaders() {
    let id = VariableId::from_raw(0);
    let nums: Vec<_> = (0..65536).map(|i| (i % 7 != 0).then_some(i - 32768)).collect();
    let wide: Vec<_> = nums.iter().map(|v| v.map(i64::from)).collect();
    let labels: Vec<_> = nums.iter().map(|v| v.map(|i| if i < 0 { "a" } else { "b" })).collect();
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(Date32Array::from(nums)),
        Arc::new(Date64Array::from(wide.clone())),
        Arc::new(TimestampMicrosecondArray::from(wide.clone())),
        Arc::new(TimestampNanosecondArray::from(wide)),
        Arc::new(StringArray::from(labels.clone())),
        Arc::new(LargeStringArray::from(labels.clone())),
        Arc::new(StringViewArray::from(labels)),
    ];
    for array in arrays {
        let kind = match array.data_type() {
            DataType::Timestamp(unit, _) => {
                measure(&format!("arrow-{unit:?}"), || {
                    (
                        super::super::convert::timestamp_column(id, array.as_ref(), *unit).unwrap(),
                        [0; 32],
                    )
                });
                FileColumnKind::Timestamp { timezone: None }
            }
            DataType::Date32 | DataType::Date64 => FileColumnKind::Timestamp { timezone: None },
            _ => FileColumnKind::Categorical { ordered: false },
        };
        let field = FileColumn { name: "x".into(), kind, nullable: true, arrow_type: "x".into() };
        let load = || {
            let mut state = BenchmarkColumnState::new(field.clone(), 0);
            let col = state.convert(array.as_ref(), GlobalId::new(0)).unwrap();
            (col, state.take_digest())
        };
        measure(&format!("file-{:?}", array.data_type()), load);
        if array.data_type() == &DataType::Utf8 {
            let chunks = vec![load().0; 5];
            measure("codes", || (concat_chunks(&chunks).unwrap(), [0; 32]));
        }
    }
    let n: usize = 8191;
    let mask = ValidityBitmap::from_bytes(vec![0xad; n.div_ceil(8)], n).unwrap();
    let floats: Vec<_> = (0..n)
        .map(|i| {
            if mask.is_valid(i) {
                [-0.0, f64::from_bits(1), f64::MAX][i % 3]
            } else {
                f64::from_bits(0x7ff8_0000_0000_0034)
            }
        })
        .collect();
    for (name, col) in [
        (
            "float",
            OwnedColumn::Float64(Float64Column::new(id, floats.clone(), mask.clone()).unwrap()),
        ),
        ("int", OwnedColumn::Int64(Int64Column::new(id, vec![i64::MAX; n], mask.clone()).unwrap())),
        (
            "time",
            OwnedColumn::Timestamp(
                TimestampColumn::new(id, vec![i64::MIN; n], mask.clone()).unwrap(),
            ),
        ),
        (
            "vector",
            OwnedColumn::FixedVector(
                FixedVectorColumn::new(id, 2, floats.repeat(2), mask).unwrap(),
            ),
        ),
    ] {
        let chunks = vec![col; 13];
        measure(name, || (concat_chunks(&chunks).unwrap(), [0; 32]));
    }
}
