// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::{Value, VariableId};
use std::sync::Arc;
#[derive(Debug)]
struct ExactDistribution {
    outcomes: Arc<[VariableId]>,
    atoms: Arc<[Arc<[Value]>]>,
    probabilities: Arc<[f64]>,
    support: Arc<[u8]>,
}
#[derive(Debug)]
struct EstimationError(&'static str);
impl EstimationError {
    fn refused(_: &str, m: &'static str) -> Self {
        Self(m)
    }
    fn refused_detail(_: &str, _: &str, m: &'static str) -> Self {
        Self(m)
    }
}
fn invalid_request(m: &'static str) -> EstimationError {
    EstimationError(m)
}
include!("body.rs");
fn main() {
    let vars: Arc<[_]> = (0..4).map(VariableId::from_raw).collect();
    let joint = ExactDistribution {
        outcomes: vars.clone(),
        atoms: (0..65536)
            .map(|i| (0..4).map(|j| Value::Int64((i >> (j * 4)) & 15)).collect::<Arc<_>>())
            .collect(),
        probabilities: (0..65536).map(|i| (i % 7 + 1) as f64 / 262139.).collect(),
        support: vec![1, 2].into(),
    };
    for (label, k) in [("one", 1), ("two", 2), ("moved", 0)] {
        if !label.contains(&std::env::args().nth(1).unwrap_or_default()) {
            continue;
        }
        let outcomes = Arc::from(&vars[..4 - k]);
        let levels: Vec<_> = vars[4 - k..].iter().map(|&v| (v, Value::Float64(13.))).collect();
        let start = std::time::Instant::now();
        let mut result = None;
        for _ in 0..4 {
            result = Some(condition(std::hint::black_box(&joint), &outcomes, &levels).unwrap());
        }
        eprintln!("transport-{label},{}", start.elapsed().as_micros());
        let r = result.unwrap();
        println!("{:?} {:?}", r.outcomes, r.support);
        let mut bytes = Vec::new();
        for (a, p) in r.atoms.iter().zip(r.probabilities.iter()) {
            bytes.extend(p.to_le_bytes());
            for x in a.iter() {
                let Value::Int64(v) = x else { panic!() };
                bytes.extend(v.to_le_bytes());
            }
        }
        std::io::Write::write_all(&mut std::io::stdout(), &bytes).unwrap();
    }

    let small = ExactDistribution {
        outcomes: vars.clone(),
        atoms: joint.atoms[..2].into(),
        probabilities: Arc::from([0., 1.]),
        support: joint.support.clone(),
    };
    for level in [0., 1., 2.] {
        println!(
            "{:?}",
            condition(&small, &Arc::from([vars[2], vars[1]]), &[(vars[0], Value::Float64(level))])
        );
    }
}
