// SPDX-License-Identifier: MIT OR Apache-2.0
type TemporalCounterfactualError = String;
fn invalid(_: (), msg: Option<String>) -> String {
    msg.unwrap()
}
include!("body.rs");
fn main() {
    for h in [8usize, 128, 1024] {
        let mut fit = GeneralMechanismFit {
            fit_id: "test".into(),
            mechanisms: (0..=h)
                .rev()
                .map(|j| GeneralNodeMechanism {
                    node: 2 * j,
                    intercept: 0.1,
                    parent_coefficients: (0..2 * j).rev().take(3).map(|p| (p, 0.15)).collect(),
                    noise_halfwidth: None,
                })
                .collect(),
        };
        let t = std::time::Instant::now();
        for _ in 0..if h == 8 { 4096 } else { 32 } {
            std::hint::black_box(check_fit(h, std::hint::black_box(&fit)).unwrap());
        }
        eprintln!("world-validation-{h},{}", t.elapsed().as_micros());
        let m = check_fit(h, &fit).unwrap();
        println!("{:?}", m.iter().map(|x| x.node).collect::<Vec<_>>());
        let noise = vec![0.3; h + 1];
        let mut values = vec![0.; node_count(h)];
        let mut actions = vec![0.; h];
        let t = std::time::Instant::now();
        let mut result = Vec::new();
        for i in 0..(131072 / h) {
            actions[i % h] += 0.01;
            result.push(replay(&m, &noise, &actions, &mut values).to_bits());
        }
        eprintln!("world-replay-{h},{}", t.elapsed().as_micros());
        println!("{result:?} {values:?}");
        fit.mechanisms[0].node = 2;
        println!("{:?}", check_fit(h, &fit).unwrap_err());
        fit.mechanisms[h].intercept = f64::INFINITY;
        println!("{:?}", check_fit(h, &fit).unwrap_err());
    }
}
