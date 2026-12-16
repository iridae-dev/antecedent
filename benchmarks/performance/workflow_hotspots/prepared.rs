// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::{DataDiagnostics, EstimatorId, RefuteSuite, Study};
use antecedent_core::{ExecutionContext, VariableId};
fn main() {
    let ctx = ExecutionContext::for_tests(73);
    for n in [1000, 10000, 100000] {
        let (data, dag, query) = confounded_scm(n, 73);
        let (other, _, _) = confounded_scm(n, 74);
        let study = Study::tabular(data.clone())
            .graph(dag)
            .query(query)
            .estimator(EstimatorId::LinearAdjustmentAte)
            .refute(RefuteSuite::None)
            .data_diagnostics(Some(DataDiagnostics::default()))
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        let prepared = study.prepare(&ctx).unwrap();
        let result = study.run(&ctx).unwrap();
        let expected = result.estimate().as_effect().unwrap().ate.to_bits();
        let retained = prepared.estimate_retained(&ctx).unwrap();
        assert_eq!(expected, retained.estimate().as_effect().unwrap().ate.to_bits());
        let record = |handle: &antecedent::PreparedStudy| {
            handle.execution_record_with_quantity_labels(&retained, &ctx, None)
        };
        let report = record(&prepared.clone()).unwrap();
        println!("{n} {expected} {:?}", report.0.data_snapshot);
        let rebound = prepared.rebind_data(other.clone(), &ctx).unwrap().materialize(&ctx).unwrap();
        let other_result = rebound.estimate_retained(&ctx).unwrap();
        assert_eq!(
            other_result.estimate().as_effect().unwrap().ate.to_bits(),
            prepared.estimate(&other, &ctx).unwrap().estimate().as_effect().unwrap().ate.to_bits()
        );
        assert!(record(&rebound).is_err());
        let other_report =
            rebound.execution_record_with_quantity_labels(&other_result, &ctx, None).unwrap();
        println!("{:?}", other_report.0.data_snapshot);
        macro_rules! bench {
            ($name:expr,$body:expr) => {{
                let start = std::time::Instant::now();
                for _ in 0..5 {
                    std::hint::black_box($body.unwrap());
                }
                eprintln!("{}-{n},{}", $name, start.elapsed().as_micros());
            }};
        }
        bench!("run", study.run(&ctx));
        bench!("prepare", study.prepare(&ctx));
        bench!("retained", prepared.estimate_retained(&ctx));
        bench!("record", record(&prepared.clone()));
        bench!("other", prepared.estimate(&other, &ctx));
    }
}
