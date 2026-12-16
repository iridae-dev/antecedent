// SPDX-License-Identifier: MIT OR Apache-2.0
mod aggregate;
mod budget;
mod dense;
mod error;
mod reconcile;
mod compose {
    pub mod gaussian_linear;
}
use aggregate::{AggregateOperator, RowKind, RowSpec};
use antecedent_core::{CanonicalWriter, CausalRng, ExecutionContext, SemanticDigest, mix64};
use antecedent_kernels::standard_normal;
use antecedent_stats::result_law::*;
use budget::{admit, f64_bytes};
use compose::gaussian_linear::law_error;
use dense::{numerical, psd_factor};
use error::ModelError;
use reconcile::{ErrorCovariance, SummingStructure, reconcile};
struct PredictiveLaw {
    law: GaussianLaw,
    law_identity: SemanticDigest,
}
fn main() {
    let ctx = ExecutionContext::production(1, 1);
    for (m, count) in [(2, 1000), (2, 10000), (4, 4096), (8, 2048), (24, 512)] {
        let op = AggregateOperator::from_rows(
            m,
            vec![RowSpec::new("total", RowKind::Flow, (0..m).map(|i| (i, 1.)).collect())],
        )
        .unwrap();
        let names: Vec<_> = (0..m).map(|i| format!("b{i}")).collect();
        let structure = SummingStructure::from_aggregates(&op, &names).unwrap();
        let n = m + 1;
        let cov: Vec<_> = (0..n * n).map(|i| if i % n == i / n { 1. } else { 0.1 }).collect();
        let law = GaussianLaw::new(
            (0..n).map(|i| i as f64).collect(),
            &cov,
            NormalityBasis::DeclaredModelLaw,
        )
        .unwrap();
        let decl = declaration(2);
        let pred = PredictiveLaw { law, law_identity: SemanticDigest::from_bytes([4; 32]) };
        let draws = || ResultLaw::Draws(pred.draws(count, 73, &ctx).unwrap());
        let input = draws();
        let project = |x: &ResultLaw| {
            reconcile(&structure, x, &decl, structure.row_names(), &ErrorCovariance::Identity, &ctx)
                .unwrap()
        };
        let out = project(&input);
        println!(
            "{:?} {:?} {:?} {:?}",
            input.content_digest(),
            out.law_identity(),
            out.law().content_digest(),
            out.coherence()
        );
        for x in
            input.as_draws().unwrap().values().iter().chain(out.all_levels()).chain(out.bottom())
        {
            std::io::Write::write_all(&mut std::io::stdout().lock(), &x.to_le_bytes()).unwrap();
        }
        macro_rules! bench {
            ($name:expr,$body:expr) => {{
                let start = std::time::Instant::now();
                for _ in 0..8 {
                    std::hint::black_box($body);
                }
                eprintln!("{}-{count}x{n},{}", $name, start.elapsed().as_micros());
            }};
        }
        let mut seed = 0;
        bench!("new-seed", {
            seed += 1;
            pred.draws(count, seed, &ctx)
        });
        let _ = draws();
        bench!("draw", draws());
        bench!("project", project(&input));
        bench!("combined", project(&draws()));
    }
}
