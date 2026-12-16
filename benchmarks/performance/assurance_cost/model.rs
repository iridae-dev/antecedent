// SPDX-License-Identifier: MIT OR Apache-2.0
mod error {
    #[derive(Debug)]
    pub enum ModelError {
        Shape { message: String },
        Unsupported { message: String },
    }
}
mod batch;
use batch::{MechanismWorkspace, NoiseBatchMut, ParentBatch, ValueBatchMut};
use error::ModelError;
mod antecedent_graph {
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct DenseNodeId(u32);
    impl DenseNodeId {
        pub fn from_raw(i: u32) -> Self {
            Self(i)
        }
        pub fn as_usize(self) -> usize {
            self.0 as usize
        }
    }
}
mod compile {
    use super::antecedent_graph::DenseNodeId;
    use std::sync::Arc;
    include!("plan.rs");
    pub enum MechanismSlot {
        Vacant,
        Dynamic {},
        Pending {},
        Constant { value: f64 },
        LinearGaussian { intercept: f64, coeffs: Arc<[f64]>, sigma: f64 },
        HierarchicalLinear { intercept: f64, coeffs: Arc<[f64]> },
        Bvar { intercept: f64, coeffs: Arc<[f64]> },
    }
}
use compile::MechanismSlot;
type CausalRng = ();
pub enum NoiseInferenceMode {
    Invertible,
}
include!("body.rs");
fn main() {
    probe();
}
pub(crate) fn probe() {
    use crate::compile::ParentGatherPlan;
    use antecedent_graph::DenseNodeId;
    use std::hint::black_box as bb;
    let filter = std::env::args().nth(1).unwrap_or_default();
    let sizes: &[usize] = if std::env::var_os("ASSURANCE_BOUNDARIES").is_some() {
        &[2, 3, 4, 5, 7, 8, 9, 15, 16]
    } else {
        &[1, 17, 256, 4097]
    };
    for &n in sizes {
        for degree in [1usize, 4, 9] {
            let nodes = 12;
            let mut noise: Vec<f64> = (0..nodes * n).map(|i| (i as f64 * 1.7).sin()).collect();
            let mut out = vec![0.; n * nodes];
            let order: Vec<_> = (0..nodes).map(|i| DenseNodeId::from_raw(i as u32)).collect();
            let gathers: Vec<_> = order
                .iter()
                .enumerate()
                .map(|(i, &child)| ParentGatherPlan {
                    child,
                    parents: order[i.saturating_sub(degree)..i].iter().rev().copied().collect(),
                })
                .collect();
            let slots: Vec<_> = gathers
                .iter()
                .map(|g| MechanismSlot::LinearGaussian {
                    intercept: -0.125,
                    coeffs: (0..g.n_parents()).map(|i| 0.75 / (1 + i) as f64).collect(),
                    sigma: 1.,
                })
                .collect();
            let mut ws = MechanismWorkspace::default();
            let repeats = match n {
                1 => 4096,
                17 => 2048,
                256 => 256,
                _ => 16,
            };
            let noise = NoiseBatchMut::new(n, nodes, &mut noise).unwrap();
            let mut values = ValueBatchMut::new(n, nodes, &mut out).unwrap();
            evaluate_batch_topo(&order, &gathers, &slots, &noise, &mut values, &mut ws).unwrap();
            let label = format!("topo-{n}x{degree}");
            if label.contains(&filter) {
                let t = std::time::Instant::now();
                for _ in 0..repeats {
                    evaluate_batch_topo(bb(&order), &gathers, &slots, &noise, &mut values, &mut ws)
                        .unwrap();
                    bb(&values);
                }
                eprintln!("{label},{}", t.elapsed().as_micros());
                println!("{label} {:?}", out.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
            let cols: Vec<_> = out.chunks_exact(n).take(degree).collect();
            let coeffs: Vec<_> = (0..degree).map(|i| 1. / (i + 1) as f64).collect();
            let mut result = vec![0.; n];
            for kind in ["noise", "mean", "invert"] {
                let label = format!("{kind}-{n}x{degree}");
                if !label.contains(&filter) {
                    continue;
                }
                let t = std::time::Instant::now();
                for _ in 0..repeats * 12 {
                    if kind == "noise" {
                        evaluate_linear_with_noise(-0.25, bb(&coeffs), &cols, &out, &mut result);
                    } else if kind == "invert" {
                        infer_noise_column_rng(
                            bb(slots.last().unwrap()),
                            &out[n * 11..],
                            ParentBatch { n_rows: n, n_parents: degree, values: &out },
                            &mut result,
                            &mut (),
                        )
                        .unwrap();
                    } else {
                        linear_mean_column(-0.25, bb(&coeffs), &cols, &mut result);
                    }
                    bb(&result);
                }
                eprintln!("{label},{}", t.elapsed().as_micros());
                println!("{label} {:?}", result.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
        }
    }
}
