// SPDX-License-Identifier: MIT OR Apache-2.0
include!("body.rs");
fn main() {
    for (n, rows) in [(12, 48), (36, 128), (64, 256), (96, 384), (128, 512)] {
        let constraints = (0..rows)
            .map(|i| LinearConstraint {
                coefficients: (0..n)
                    .map(|j| {
                        if j == i % n {
                            1.0
                        } else if j == (i + 1) % n {
                            -0.3
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                sense: ConstraintSense::AtLeast,
                rhs: -0.02 * (i % 5) as f64,
            })
            .chain([LinearConstraint {
                coefficients: vec![1.; n],
                sense: ConstraintSense::Equal,
                rhs: 1.,
            }])
            .collect();
        let mut p = LinearProgram {
            objective: vec![0.; n],
            constraints,
            lower: vec![0.; n],
            upper: vec![1.; n],
        };
        let t = std::time::Instant::now();
        let mut out = vec![];
        for j in 0..3 {
            p.objective.fill(0.);
            p.objective[j] = 1.;
            out.push(solve(&p, LpOptions::default()).unwrap());
            out.push(maximize(&p, LpOptions::default()).unwrap());
        }
        eprintln!("preference-bounds-{n},{}", t.elapsed().as_micros());
        assert!(out.iter().all(|v| matches!(v, LpOutcome::Optimal(_))));
        println!("{out:?}");
        let cols: Vec<Vec<_>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { 3. } else { ((i * 137 + j * 231) as f64).sin() * 0.02 })
                    .collect()
            })
            .collect();
        for width in [4, n - 1, n] {
            let set: Vec<_> = (0..width).collect();
            let beta = least_squares(&cols, &set, &p.objective).unwrap();
            println!("{:?}", beta.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
    }
}
