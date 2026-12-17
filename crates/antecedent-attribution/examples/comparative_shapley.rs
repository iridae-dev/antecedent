// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact quadratic coalition game shared with the Python SHAP reference.
use antecedent_attribution::{
    Coalition, CoalitionPayoff, error::AttributionError, estimate_shapley,
};
use antecedent_core::{ComponentId, ExecutionContext, ShapleyConfig};
use std::time::Instant;

struct Game;
impl CoalitionPayoff for Game {
    fn value(&mut self, coalition: &Coalition) -> Result<f64, AttributionError> {
        let total: usize = coalition.players().map(|i| i + 1).sum();
        Ok((total * total) as f64)
    }
}

fn main() {
    let count = std::env::args().nth(1).unwrap().parse::<u32>().unwrap();
    assert!((1..=16).contains(&count));
    let players: Vec<_> = (0..count).map(ComponentId::from_raw).collect();
    let ctx = ExecutionContext::production(9_766_501, 1);
    let config = ShapleyConfig::exact();
    for _ in 0..13 {
        let start = Instant::now();
        let result = estimate_shapley(&players, &config, &mut Game, &ctx).unwrap();
        println!("{} {:?}", start.elapsed().as_nanos(), result.values);
    }
}
