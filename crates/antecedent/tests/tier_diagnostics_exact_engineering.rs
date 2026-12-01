//! Engineering tests of the surface `tier_diagnostics_exact.rs` covers. `tier_diagnostics_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{RefuteSuite, Study, TierDesign, tier_diagnostics};
use antecedent_core::{AverageEffectQuery, ExecutionContext};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{TieredBackground, WithinTier};

fn unknown_data() -> TabularData {
    let (mut era, mut t, mut m, mut y) = (vec![], vec![], vec![], vec![]);
    for _ in 0..4 {
        for a in [-1.0, 1.0] {
            for t_i in [0.0, 1.0] {
                // Cell weights 3:1 / 1:3 make the treatment depend on era.
                let weight = if (a < 0.0) == (t_i < 0.5) { 3 } else { 1 };
                for _ in 0..weight {
                    for e_m in [-1.0, 1.0] {
                        for e_y in [-1.0, 1.0] {
                            let m_i = t_i + 0.2 * a + 0.5 * e_m;
                            era.push(a);
                            t.push(t_i);
                            m.push(m_i);
                            y.push(-t_i + 2.0 * m_i + 0.2 * a + e_y);
                        }
                    }
                }
            }
        }
    }
    TabularData::from_f64_columns([
        ("era", era.as_slice()),
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

fn query(data: &TabularData) -> AverageEffectQuery {
    let schema = data.schema();
    AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap())
}

#[test]
fn unknown_scenario_diagnostics_carry_the_exact_scenario_effects_and_adjustment_sets() {
    let data = unknown_data();
    let ctx = ExecutionContext::for_tests(47);
    let background = TieredBackground::from_named(
        data.schema(),
        &[vec!["era"], vec!["t", "m"], vec!["y"]],
        WithinTier::Unknown,
    )
    .unwrap();
    let result = Study::tabular(data.clone())
        .tiered_background(background)
        .unwrap()
        .query(query(&data))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let diagnostics = tier_diagnostics(&result, &ctx).unwrap();
    let schema = data.schema();
    let (era, m) = (schema.id_of("era").unwrap(), schema.id_of("m").unwrap());
    let TierDesign::UnknownScenarios { scenarios } = &diagnostics.design else {
        panic!("an Unknown study reports its scenarios, got {:?}", diagnostics.design);
    };
    assert_eq!(scenarios.len(), 2);
    // y = t + 0.6 era + e_m + e_y given {era}: total effect -1 + 2 * 1 = 1; given {era, m}: -1.
    assert_eq!(scenarios[0].adjustment, vec![era]);
    assert!((scenarios[0].effect - 1.0).abs() < 1e-9, "total effect {}", scenarios[0].effect);
    assert_eq!(scenarios[1].adjustment, vec![era, m]);
    assert!((scenarios[1].effect + 1.0).abs() < 1e-9, "direct effect {}", scenarios[1].effect);
    assert!(diagnostics.overlap.unavailable().is_some());
    assert!(diagnostics.evalue.point.unavailable().is_some());
}
