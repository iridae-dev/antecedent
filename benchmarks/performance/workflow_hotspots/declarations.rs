//! Native declaration compilation and evidence materialization on fresh studies.
//! Pass an empty output directory to retain canonical records for byte comparison.
use antecedent::prelude::ExecutionContext;
use antecedent::{PanelDidQuery, Study};
use antecedent_core::{CausalQuery, LongitudinalRegimeMethod, LongitudinalRegimeQuery, VariableId};
use antecedent_data::TabularData;
use std::{hint::black_box, path::PathBuf, sync::Arc, time::Instant};

fn measure(label: &str, query: CausalQuery, y: &[f64]) {
    let dir = PathBuf::from(std::env::args_os().nth(1).unwrap());
    let data = TabularData::from_f64_columns([("y", y)]).unwrap();
    let ctx = ExecutionContext::for_tests(23);
    let mut times = [Vec::new(), Vec::new(), Vec::new()];
    let mut reference = None;
    for i in 0..14 {
        let study = Study::tabular(data.clone()).query(query.clone()).build().unwrap();
        let start = Instant::now();
        let prepared = study.prepare(&ctx).unwrap();
        let result = prepared.estimate_retained(&ctx).unwrap();
        let estimated = Instant::now();
        let first = prepared.execution_record_with_quantity_labels(&result, &ctx, None).unwrap();
        let recorded = Instant::now();
        let next = prepared.execution_record_with_quantity_labels(&result, &ctx, None).unwrap();
        let end = Instant::now();
        if i >= 2 {
            for (stage, duration) in
                times.iter_mut().zip([estimated - start, recorded - estimated, end - recorded])
            {
                stage.push(duration.as_secs_f64() * 1000.);
            }
        }
        let bytes = antecedent::io::to_cbor(black_box(&first)).unwrap();
        assert_eq!(bytes, antecedent::io::to_cbor(black_box(&next)).unwrap());
        if let Some(expected) = &reference {
            assert_eq!(expected, &bytes);
        } else {
            std::fs::write(dir.join(format!("{label}.cbor")), &bytes).unwrap();
            let artifact = prepared.encode_contracted_result(&result, label, &ctx).unwrap();
            std::fs::write(dir.join(format!("{label}.artifact")), artifact).unwrap();
            reference = Some(bytes);
        }
    }
    print!("{label}");
    for mut stage in times {
        stage.sort_by(f64::total_cmp);
        print!(" {:.6}", (stage[5] + stage[6]) * 0.5);
    }
    println!();
}

fn main() {
    let outcome = VariableId::from_raw(0);
    for n in [1000, 10000] {
        let ids: Vec<Arc<str>> = (0..2 * n).map(|i| Arc::from(format!("unit-{}", i % n))).collect();
        let treated: Vec<_> = (0..2 * n).map(|i| i % 2 == 1).collect();
        let post: Vec<_> = (0..2 * n).map(|i| i >= n).collect();
        let y: Vec<_> = (0..2 * n)
            .map(|i| f64::from(i % 7) + f64::from(treated[i as usize] && post[i as usize]))
            .collect();
        let panel = PanelDidQuery::new(outcome, treated, post, ids.clone(), ids);
        measure(&format!("panel-{n}"), CausalQuery::PanelDid(panel), &y);
    }
    let n = 1000;
    for periods in [2, 8, 16] {
        let len = n * periods;
        let folds: Arc<[u32]> = (0..n).map(|i| (i % 3) as u32).collect();
        let query = LongitudinalRegimeQuery {
            outcome,
            periods,
            calibration_design: None,
            method: LongitudinalRegimeMethod::SequentialDoublyRobust,
            treatment_history: (0..len).map(|i| i % 7 != 2).collect(),
            regime_actions: vec![true; len].into(),
            treatment_probabilities: vec![0.8; len].into(),
            censoring_probabilities: vec![1.; len].into(),
            outcome_observed: vec![true; n].into(),
            subject_ids: (0..n).map(|i| Arc::from(format!("unit-{i}"))).collect(),
            observation_history: Some(vec![true; len].into()),
            q_predictions: Some((0..len).map(|i| (i % 11) as f64 / 7.).collect()),
            fold_ids: Arc::clone(&folds),
            prediction_fold_ids: Some(folds),
            period_outcome_predictions: None,
            known_fixed_outcome_predictions: false,
            stabilizing_numerator_probabilities: None,
            excluded_fold_predictions: true,
            probabilities_known_by_design: true,
            minimum_probability: 0.01,
            rule_id: None,
            rule_version: None,
            rule_provenance: None,
        };
        let y: Vec<_> = (0..n).map(|i| (i % 13) as f64 / 3.).collect();
        measure(&format!("regime-{periods}"), CausalQuery::LongitudinalRegime(query), &y);
    }
}
