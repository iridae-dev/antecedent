// SPDX-License-Identifier: MIT OR Apache-2.0
pub(crate) fn probe() {
    use std::hint::black_box as bb;
    let filter = std::env::args().nth(1).unwrap_or_default();
    macro_rules! bench {
        ($label:expr,$n:expr,$body:expr) => {{
            let label = $label;
            if label.contains(&filter) {
                let start = std::time::Instant::now();
                for _ in 0..$n {
                    let _ = bb($body);
                }
                eprintln!("{label},{}", start.elapsed().as_micros());
                println!("{label} {:?}", $body);
            }
        }};
    }
    for &(width, levels) in &[(4, 2), (6, 2), (8, 4)] {
        let size = usize::pow(levels, width);
        let vars: Vec<_> = (0..width).map(VariableId::from_raw).collect();
        let axes: Arc<[_]> = vars
            .iter()
            .map(|&variable| DiscreteAxis {
                variable,
                values: (0..levels).map(|i| Value::Int64(i as i64)).collect(),
            })
            .collect();
        let counts: Vec<u64> = (0..size).map(|i| (i * 37 % 11) as u64).collect();
        let total = counts.iter().sum::<u64>() as f64;
        let probs: Arc<[_]> = counts.iter().map(|&c| c as f64 / total).collect();
        let make = || {
            ExactDiscreteLaw::try_new(
                "p",
                RegimeId::from_raw(0),
                [],
                axes.clone(),
                bb(probs.clone()),
                "s",
                LawTolerance::default(),
            )
            .unwrap()
        };
        let law = make().with_empirical_counts(counts.clone()).unwrap();
        let repeats = if size > 1000 { 16 } else { 2000 };
        bench!(format!("construct-{size}"), repeats, make().probabilities().len());
        bench!(
            format!("counts-{size}"),
            repeats,
            bb(&law).clone().with_empirical_counts(counts.clone()).unwrap().origin()
        );
        let a = Assignment::from_pairs(vars.iter().map(|&v| (v, Value::Float64(1.))));
        bench!(format!("positions-{size}"), 30000, law.positions(bb(&vars), &a).unwrap());
        let data = ExactTransportData::try_new([law.clone()], size).unwrap();
        let cached = data.clone().with_shared_factor_cache(100);
        for (name, k) in [("prior", 0), ("conditional", 2)] {
            let spec = crate::FactorSpec {
                population: "p",
                regime: Some(RegimeId::from_raw(0)),
                domain: crate::DomainRef::Observational,
                intervention: &[],
                variables: &vars[k..k + 1],
                conditioned_on: &vars[..k],
            };
            bench!(
                format!("lookup-{name}-{size}"),
                30000,
                data.require_factor(bb(&spec)).unwrap().regime().raw()
            );
            for (mode, provider) in [("uncached", &data), ("cached", &cached)] {
                bench!(
                    format!("factor-{mode}-{name}-{size}"),
                    15000,
                    provider.probability_checked(bb(&spec), &a).unwrap().to_bits()
                );
                if filter.is_empty() {
                    for mask in 0..1 << width {
                        let env = Assignment::from_pairs(
                            vars.iter()
                                .enumerate()
                                .map(|(i, &v)| (v, Value::Int64((mask >> i) & 1))),
                        );
                        println!(
                            "{:?}",
                            provider.probability_checked(&spec, &env).map(f64::to_bits)
                        );
                    }
                    println!("{:?}", provider.probability_checked(&spec, &Assignment::new()));
                }
            }
        }
        let all = law.positions(&vars, &a).unwrap();
        bench!(format!("joint-{size}"), 150000, law.mass(bb(&all)).to_bits());
        bench!(format!("observed-full-{size}"), 30000, law.observed(bb(&all)));
        for (name, subset) in [
            ("prefix", vec![0, 1]),
            ("suffix", vec![width as usize - 2, width as usize - 1]),
            ("skip", vec![0, 2]),
        ] {
            let constraints: Vec<_> = subset.iter().map(|&i| all[i]).collect();
            bench!(format!("cold-{name}-{size}"), repeats, compute_marginal(bb(&law), bb(&subset)));
            bench!(
                format!("support-{name}-{size}"),
                repeats,
                compute_observed(bb(&law), &counts, bb(&subset))
            );
            bench!(format!("hot-{name}-{size}"), 30000, law.mass(bb(&constraints)).to_bits());
            bench!(format!("observed-{name}-{size}"), 20000, law.observed(bb(&constraints)));
        }
        if !filter.is_empty() {
            continue;
        }
        for mask in 0..1usize << width {
            let axes: Vec<_> = (0..width as usize).filter(|i| mask & (1 << i) != 0).collect();
            let m = compute_marginal(&law, &axes);
            let o = compute_observed(&law, &counts, &axes);
            println!(
                "{:?} {:?}",
                m.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                o.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            let mut c: Vec<_> = axes.iter().rev().map(|&i| all[i]).collect();
            for p in [(0, 1), (0, 0)] {
                println!("{:?}", (law.mass(&c).to_bits(), law.observed(&c)));
                c.push(p);
            }
            println!("{:?}", (law.mass(&c).to_bits(), law.observed(&c)));
        }
    }
}
