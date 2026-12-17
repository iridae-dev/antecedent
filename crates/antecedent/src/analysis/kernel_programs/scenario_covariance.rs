//! The shared-row covariance of declared scenario estimates as a compiled program family.
//!
//! A covariance specification (`scenario_covariance_artifact::CovarianceSpec`) carries the
//! shared row table, the scenario declarations in matrix order and the method (a seeded
//! whole-row bootstrap or exact enumeration of the resampling distribution). Compiling one
//! binds the digest of its canonical bytes into a six-layer program under the
//! `SharedScenarioCovariance` route. Computing passes the support gate of the route's unit and
//! then calls `CovarianceSpec::compute` / `compute_within`, the calls the direct path makes:
//! the bootstrap draws come from the declared seed, so the matrix, the means, the replicate
//! ids and every digest are the direct path's.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::DataClassification;
use antecedent_core::ExecutionContext;
use antecedent_core::execution::{
    CheckpointBinding, CheckpointEligibility, CheckpointRefusal, DETAIL_MALFORMED,
    ReductionGuarantee, StreamGuarantee, WorkUnitGuarantee,
};
use antecedent_estimate::scenario_covariance::{
    BootstrapUnits, ScenarioCovariance, SharedRowBootstrapOptions,
};
use antecedent_io::IoError;
use antecedent_io::scenario_covariance_artifact::{
    CovarianceMethodWire, CovarianceSpec, FunctionalWire, ScenarioCovarianceConsumeLimits,
};

use super::unit_checkpoint::{self, PendingUnits, RetainedUnits};
use super::{KernelProgram, KernelProgramShape, KernelRealization, canonical_cbor, io_refusal};
use crate::analysis::Study;
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

const SCENARIO_COVARIANCE: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::SharedScenarioCovariance,
    plan_id: "transport.shared_scenario_covariance",
    functional: FunctionalKind::InterventionalDistribution,
    evaluator: "shared_row_resampling_covariance",
    realization: KernelRealization::Score,
    uncertainty: UncertaintyReading::Sampling,
    role: EvidenceRole::JointScenarios,
    graph_class: "cpdag_completions",
    data: DataClassification::Tabular,
    design: "one replicate identity across scenarios over the shared rows",
};

/// The bootstrap's work, streams and reduction: replicate `r` draws from the stream
/// `replicate_id(seed, r)` alone and the covariance reduces the replicates in index order.
const BOOTSTRAP_ELIGIBILITY: CheckpointEligibility = CheckpointEligibility {
    operation: "shared_row_bootstrap_covariance",
    work_unit: "one whole-row bootstrap replicate",
    units: WorkUnitGuarantee::Indexed,
    streams: StreamGuarantee::PerUnit,
    reduction: ReductionGuarantee::OriginalUnitOrder,
    stages: &["checkpoint_restore", "replicates", "reduce"],
};

/// Exact enumeration walks one composition tree and accumulates probability mass along the
/// walk; it has no unit boundary a state can be resumed at.
const ENUMERATION_ELIGIBILITY: CheckpointEligibility = CheckpointEligibility {
    operation: "exact_enumeration_covariance",
    work_unit: "one count vector of the enumeration walk",
    units: WorkUnitGuarantee::Undivided,
    streams: StreamGuarantee::PerUnit,
    reduction: ReductionGuarantee::OriginalUnitOrder,
    stages: &["checkpoint_restore", "enumeration", "reduce"],
};

/// Frozen replicate-stream derivation the checkpoint binds.
const REPLICATE_STREAMS: &str = "scenario_covariance.replicate_id.splitmix_mix64.v1";

/// The specification as the kernel reads it. A score term's cell pattern is a conjunction of
/// column codes (a row matches when every pair holds), so it is a set: sorted, each pair once.
/// The scenarios (matrix order), the terms (summed in order), the rows and every other list keep
/// their declared order.
fn canonical_spec(spec: &CovarianceSpec) -> CovarianceSpec {
    let mut canonical = spec.clone();
    for scenario in &mut canonical.scenarios {
        if let FunctionalWire::LinearScore { terms } = &mut scenario.functional {
            for term in terms {
                term.pattern =
                    antecedent_core::canonical_order::set(std::mem::take(&mut term.pattern));
            }
        }
    }
    canonical
}

/// A compiled scenario covariance: the specification and the program that binds it.
#[derive(Clone, Debug)]
pub struct CompiledScenarioCovariance {
    program: KernelProgram<CovarianceSpec>,
}

impl Study {
    /// Compile the shared-row covariance of the scenarios `spec` declares under the
    /// `SharedScenarioCovariance` route. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, cancellation, or a specification that does not
    /// encode.
    pub fn compile_scenario_covariance(
        spec: CovarianceSpec,
        ctx: &ExecutionContext,
    ) -> Result<CompiledScenarioCovariance, CausalError> {
        let canonical = canonical_cbor(&canonical_spec(&spec))?;
        let program = KernelProgram::compile(&SCENARIO_COVARIANCE, spec, &canonical, ctx)?;
        Ok(CompiledScenarioCovariance { program })
    }
}

impl CompiledScenarioCovariance {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// The specification the program binds.
    #[must_use]
    pub const fn spec(&self) -> &CovarianceSpec {
        self.program.input()
    }

    /// Pass the support gate and compute the joint covariance, as `CovarianceSpec::compute`
    /// does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the unit is not supported,
    /// and the refusals of the estimators and the method.
    pub fn covariance(&self, ctx: &ExecutionContext) -> Result<ScenarioCovariance, IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        publication.finish(self.program.input().compute_kernel(ctx))
    }

    /// [`Self::covariance`] under the caller's bounds, as `CovarianceSpec::compute_within` does.
    ///
    /// # Errors
    ///
    /// As [`Self::covariance`]; more rows than `limits.max_rows` is `execution_resource_limit`.
    pub fn covariance_within(
        &self,
        ctx: &ExecutionContext,
        limits: &ScenarioCovarianceConsumeLimits,
    ) -> Result<ScenarioCovariance, IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        publication.finish(self.program.input().compute_within_kernel(ctx, limits))
    }
}

/// A bounded step of a checkpointed bootstrap covariance.
#[doc(hidden)]
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "A public step enum; the completed covariance is moved out once and boxing would change the public variant payload."
)]
pub enum CovarianceStep {
    /// Replicates remain. The state carries computation and no covariance.
    Pending(PendingUnits),
    /// Every replicate contributed in replicate order and the covariance is published.
    Complete(ScenarioCovariance),
}

fn encode_outcome(outcome: Option<&[f64]>) -> Vec<u8> {
    outcome.map_or_else(
        || vec![0],
        |row| {
            let mut bytes = Vec::with_capacity(1 + row.len() * 8);
            bytes.push(1);
            for value in row {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            bytes
        },
    )
}

fn malformed(message: &str) -> IoError {
    unit_checkpoint::refusal(&CheckpointRefusal {
        detail: DETAIL_MALFORMED,
        message: message.to_owned(),
    })
}

fn decode_outcome(payload: &[u8], width: usize) -> Result<Option<Vec<f64>>, IoError> {
    match payload.split_first() {
        Some((0, [])) => Ok(None),
        Some((1, rest)) if rest.len() == width * 8 => {
            let row: Vec<f64> = rest
                .chunks_exact(8)
                .map(|chunk| f64::from_bits(u64::from_le_bytes(chunk.try_into().expect("8 bytes"))))
                .collect();
            if row.iter().all(|value| value.is_finite()) {
                Ok(Some(row))
            } else {
                Err(malformed("a replicate holds a non-finite estimate"))
            }
        }
        _ => Err(malformed("a replicate payload has the wrong shape")),
    }
}

impl CompiledScenarioCovariance {
    /// The checkpoint guarantees of the compiled method.
    #[must_use]
    pub fn checkpoint_eligibility(&self) -> CheckpointEligibility {
        match self.program.input().method {
            CovarianceMethodWire::SharedRowBootstrap { .. } => BOOTSTRAP_ELIGIBILITY,
            CovarianceMethodWire::ExactEnumeration { .. } => ENUMERATION_ELIGIBILITY,
        }
    }

    /// Run at most `work` bootstrap replicates not yet held (every replicate not yet held when
    /// `work` is `None`), resuming the retained `deliveries`, and either return the state of
    /// the replicates completed or, when every replicate is held, reduce them in replicate
    /// order and publish the covariance [`Self::covariance`] publishes. `implementation`
    /// identifies the executable that produced the state. Deliveries of one replicate
    /// contribute once. A method with no replicate units runs whole when no limit and no
    /// state is given.
    ///
    /// # Errors
    ///
    /// The support refusal, a method with no replicate units asked to resume or to run a
    /// bounded step (`unit_checkpoint.not_eligible`), no work, state that is not the retained
    /// state of this program, input and implementation, two payloads of one replicate,
    /// cancellation before publication, and the refusals of [`Self::covariance`].
    pub fn advance(
        &self,
        work: Option<u64>,
        implementation: &[u8; 32],
        deliveries: &[RetainedUnits<'_>],
        ctx: &ExecutionContext,
    ) -> Result<CovarianceStep, IoError> {
        let publication = self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))?;
        let step = self.advance_units(work, implementation, deliveries, ctx);
        if matches!(step, Ok(CovarianceStep::Pending(_))) {
            publication.finish_without_product(step)
        } else {
            publication.finish(step)
        }
    }

    fn advance_units(
        &self,
        work: Option<u64>,
        implementation: &[u8; 32],
        deliveries: &[RetainedUnits<'_>],
        ctx: &ExecutionContext,
    ) -> Result<CovarianceStep, IoError> {
        let eligibility = self.checkpoint_eligibility();
        let spec = self.program.input();
        let CovarianceMethodWire::SharedRowBootstrap { replicates, seed, max_failure_fraction } =
            &spec.method
        else {
            if work.is_none() && deliveries.is_empty() {
                unit_checkpoint::check_cancelled(ctx)?;
                return spec.compute_kernel(ctx).map(CovarianceStep::Complete);
            }
            return Err(unit_checkpoint::refusal(
                &eligibility.admit().expect_err("a method with no units is not admitted"),
            ));
        };
        unit_checkpoint::admit(&eligibility, work)?;
        unit_checkpoint::check_cancelled(ctx)?;
        let estimators = spec.estimators()?;
        let units = BootstrapUnits::new(
            &estimators,
            &SharedRowBootstrapOptions {
                replicates: *replicates,
                seed: *seed,
                max_failure_fraction: *max_failure_fraction,
            },
        )
        .map_err(IoError::from)?;
        let total = u64::try_from(units.replicates()).unwrap_or(u64::MAX);
        let width = units.width();
        let payload_bytes = 1 + width * 8;
        let per_unit = u64::try_from(payload_bytes).unwrap_or(u64::MAX).saturating_mul(2);
        let resident = total.saturating_mul(per_unit).saturating_add(65_536);
        let _admitted = ctx.acquire_admission(0, resident).map_err(|error| IoError::Refused {
            code: antecedent_core::reason_code!("execution_resource_limit"),
            message: format!(
                "{}: {error}",
                antecedent_core::reason_details::unit_checkpoint::RESOURCE_LIMIT
            ),
        })?;
        let program = self.plan_view().identity();
        let binding = CheckpointBinding::new(
            eligibility.operation,
            program.as_bytes(),
            &units.input_identity(),
            implementation,
            REPLICATE_STREAMS,
            total,
        );
        let mut state = unit_checkpoint::restore(binding, deliveries, payload_bytes)?;
        eligibility.report_units(ctx, state.completed(), total);
        let mut counts = Vec::new();
        for unit in unit_checkpoint::runnable(&state, work) {
            unit_checkpoint::check_cancelled(ctx)?;
            let index = usize::try_from(unit).unwrap_or(usize::MAX);
            let outcome = units.evaluate(index, &mut counts);
            state
                .record(unit, encode_outcome(outcome.as_deref()))
                .map_err(|refused| unit_checkpoint::refusal(&refused))?;
            eligibility.report_units(ctx, state.completed(), total);
        }
        unit_checkpoint::check_cancelled(ctx)?;
        let Some(payloads) = state.ordered_payloads() else {
            return Ok(CovarianceStep::Pending(PendingUnits::of(&state)));
        };
        let outcomes = payloads
            .into_iter()
            .map(|payload| decode_outcome(payload, width))
            .collect::<Result<Vec<_>, _>>()?;
        let covariance = units.reduce(&outcomes, ctx).map_err(IoError::from)?;
        unit_checkpoint::check_cancelled(ctx)?;
        eligibility.report_reduced(ctx);
        Ok(CovarianceStep::Complete(covariance))
    }
}

#[cfg(test)]
mod site_tests {
    use antecedent_core::SemanticDigest;
    use antecedent_io::scenario_covariance_artifact::{
        CovarianceMethodWire, CovarianceScenarioWire, RowTableWire, ScoreTermWire,
    };

    use super::*;
    use crate::identity_laws::{ordered_laws, set_laws};

    fn term(coefficient: f64, pattern: &[(&str, i64)]) -> ScoreTermWire {
        ScoreTermWire {
            coefficient,
            pattern: pattern.iter().map(|&(column, code)| (column.to_owned(), code)).collect(),
        }
    }

    fn scenario(id: &str, terms: Vec<ScoreTermWire>) -> CovarianceScenarioWire {
        CovarianceScenarioWire {
            id: id.to_owned(),
            snapshot: "snapshot:rows".into(),
            dependence: "shared_rows".into(),
            unit_ids: None,
            functional: FunctionalWire::LinearScore { terms },
        }
    }

    fn spec(scenarios: Vec<CovarianceScenarioWire>) -> CovarianceSpec {
        CovarianceSpec {
            table: RowTableWire {
                columns: vec!["z".into(), "x".into(), "y".into()],
                unit_ids: vec!["u0".into(), "u1".into()],
                rows: vec![vec![0, 1, 1], vec![1, 0, 1]],
            },
            scenarios,
            method: CovarianceMethodWire::ExactEnumeration {
                max_compositions: 100,
                max_failure_mass: 0.0,
            },
        }
    }

    fn identity(spec: CovarianceSpec) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        Study::compile_scenario_covariance(spec, &ctx).unwrap().lowered().identity()
    }

    /// `compile_scenario_covariance`: a score term's cell pattern is a set (a conjunction of
    /// column codes); the scenarios (matrix order) and the terms (summed in order) are ordered.
    #[test]
    fn site_scenario_covariance_patterns_are_sets_and_scenarios_ordered() {
        set_laws(&[("x", 1), ("y", 1), ("z", 0)], |pattern| {
            Some(identity(spec(vec![scenario("a", vec![term(1.0, pattern)])])))
        });
        ordered_laws(&["a", "b", "c"], |ids| {
            let scenarios =
                ids.iter().map(|id| scenario(id, vec![term(1.0, &[("x", 1)])])).collect();
            Some(identity(spec(scenarios)))
        });
        ordered_laws(&[1.0, 2.0, 3.0], |coefficients| {
            let terms = coefficients.iter().map(|&c| term(c, &[("x", 1)])).collect();
            Some(identity(spec(vec![scenario("a", terms)])))
        });
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use antecedent_io::scenario_covariance_artifact::{
        CovarianceScenarioWire, RowTableWire, ScoreTermWire,
    };

    use super::*;

    const ROWS: [[i64; 3]; 6] = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 0], [1, 1, 1], [1, 1, 0]];
    const IMPLEMENTATION: [u8; 32] = [5; 32];

    fn scenario(id: &str, terms: &[(f64, &[(&str, i64)])]) -> CovarianceScenarioWire {
        CovarianceScenarioWire {
            id: id.into(),
            snapshot: "snapshot:rows".into(),
            dependence: "shared_rows".into(),
            unit_ids: None,
            functional: FunctionalWire::LinearScore {
                terms: terms
                    .iter()
                    .map(|(coefficient, pattern)| ScoreTermWire {
                        coefficient: *coefficient,
                        pattern: pattern.iter().map(|(c, v)| ((*c).to_owned(), *v)).collect(),
                    })
                    .collect(),
            },
        }
    }

    fn spec(method: CovarianceMethodWire) -> CovarianceSpec {
        CovarianceSpec {
            table: RowTableWire {
                columns: vec!["z".into(), "x".into(), "y".into()],
                unit_ids: (0..ROWS.len()).map(|i| format!("u{i}")).collect(),
                rows: ROWS.iter().map(|row| row.to_vec()).collect(),
            },
            scenarios: vec![
                scenario("a", &[(1.0, &[("x", 1), ("y", 1)]), (-1.0, &[("x", 0), ("y", 1)])]),
                scenario("c", &[(1.0, &[("z", 1), ("y", 1)])]),
            ],
            method,
        }
    }

    fn bootstrap() -> CovarianceMethodWire {
        CovarianceMethodWire::SharedRowBootstrap {
            replicates: 40,
            seed: 7,
            max_failure_fraction: 0.0,
        }
    }

    fn pending(step: CovarianceStep) -> PendingUnits {
        match step {
            CovarianceStep::Pending(pending) => pending,
            CovarianceStep::Complete(_) => panic!("expected an unfinished checkpoint"),
        }
    }

    fn detail(error: &IoError) -> &str {
        match error {
            IoError::Refused { message, .. } => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn interrupted_and_resumed_equals_uninterrupted_bit_for_bit() {
        let ctx = ExecutionContext::for_tests(1);
        let compiled = Study::compile_scenario_covariance(spec(bootstrap()), &ctx).unwrap();
        let direct = compiled.covariance(&ctx).unwrap();
        let first = pending(compiled.advance(Some(15), &IMPLEMENTATION, &[], &ctx).unwrap());
        assert_eq!((first.completed, first.total), (15, 40));
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let second = pending(compiled.advance(Some(15), &IMPLEMENTATION, &held, &ctx).unwrap());
        assert_eq!(second.completed, 30);
        let held = [(second.bytes.as_slice(), second.identity.as_str())];
        let CovarianceStep::Complete(resumed) =
            compiled.advance(Some(15), &IMPLEMENTATION, &held, &ctx).unwrap()
        else {
            panic!("every replicate is held");
        };
        assert_eq!(resumed, direct);
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&resumed.covariance), bits(&direct.covariance));
        assert_eq!(resumed.replicate_digest, direct.replicate_digest);
    }

    /// The estimate rows a retained state holds, read from its bytes by the documented layout
    /// (header of digest, total and count, then unit, length and payload per unit; a payload is
    /// a tag byte and one little-endian `f64` per scenario).
    fn held_rows(bytes: &[u8], width: usize) -> Vec<Vec<f64>> {
        let word = |at: usize| {
            usize::try_from(u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())).unwrap()
        };
        let mut at = 48;
        let mut rows = Vec::new();
        for _ in 0..word(40) {
            let length = word(at + 8);
            let payload = &bytes[at + 16..at + 16 + length];
            assert_eq!(payload[0], 1, "every replicate of this table has an estimate");
            rows.push(
                payload[1..]
                    .chunks_exact(8)
                    .map(|c| f64::from_bits(u64::from_le_bytes(c.try_into().unwrap())))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(rows[rows.len() - 1].len(), width);
            at += 16 + length;
        }
        rows
    }

    /// The hand reducer: the mean and the divisor-`R - 1` sample covariance of the replicate
    /// rows, computed with no part of the reduction the program uses. The last replicate's
    /// row is recovered from the published mean, so the hand rows are the replicates the
    /// published covariance was reduced from.
    #[test]
    fn resumed_covariance_equals_a_hand_reduction_of_the_held_replicates() {
        let ctx = ExecutionContext::for_tests(1);
        let compiled = Study::compile_scenario_covariance(spec(bootstrap()), &ctx).unwrap();
        let first = pending(compiled.advance(Some(39), &IMPLEMENTATION, &[], &ctx).unwrap());
        let mut rows = held_rows(&first.bytes, 2);
        assert_eq!(rows.len(), 39);
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let CovarianceStep::Complete(resumed) =
            compiled.advance(None, &IMPLEMENTATION, &held, &ctx).unwrap()
        else {
            panic!("every replicate is held");
        };
        let last: Vec<f64> = (0..2)
            .map(|j| 40.0 * resumed.means[j] - rows.iter().map(|row| row[j]).sum::<f64>())
            .collect();
        rows.push(last);
        let count = rows.len() as f64;
        let mean = |j: usize| rows.iter().map(|row| row[j]).sum::<f64>() / count;
        for i in 0..2 {
            assert!((mean(i) - resumed.means[i]).abs() < 1e-12);
            for j in 0..2 {
                let hand =
                    rows.iter().map(|row| (row[i] - mean(i)) * (row[j] - mean(j))).sum::<f64>()
                        / (count - 1.0);
                assert!(
                    (hand - resumed.entry(i, j)).abs() <= 1e-12 * (1.0 + hand.abs()),
                    "entry ({i}, {j}): hand {hand}, published {}",
                    resumed.entry(i, j)
                );
            }
        }
    }

    #[test]
    fn no_limit_runs_every_replicate_and_an_undivided_method_runs_whole() {
        let ctx = ExecutionContext::for_tests(1);
        let compiled = Study::compile_scenario_covariance(spec(bootstrap()), &ctx).unwrap();
        let direct = compiled.covariance(&ctx).unwrap();
        let CovarianceStep::Complete(whole) =
            compiled.advance(None, &IMPLEMENTATION, &[], &ctx).unwrap()
        else {
            panic!("no limit runs every replicate");
        };
        assert_eq!(whole, direct);
        let exact = CovarianceMethodWire::ExactEnumeration {
            max_compositions: 10_000,
            max_failure_mass: 0.0,
        };
        let compiled = Study::compile_scenario_covariance(spec(exact), &ctx).unwrap();
        let direct = compiled.covariance(&ctx).unwrap();
        let CovarianceStep::Complete(whole) =
            compiled.advance(None, &IMPLEMENTATION, &[], &ctx).unwrap()
        else {
            panic!("an undivided method runs whole");
        };
        assert_eq!(whole, direct);
    }

    #[test]
    fn a_duplicate_delivery_contributes_once() {
        let ctx = ExecutionContext::for_tests(1);
        let compiled = Study::compile_scenario_covariance(spec(bootstrap()), &ctx).unwrap();
        let direct = compiled.covariance(&ctx).unwrap();
        let first = pending(compiled.advance(Some(25), &IMPLEMENTATION, &[], &ctx).unwrap());
        let early = pending(compiled.advance(Some(10), &IMPLEMENTATION, &[], &ctx).unwrap());
        let held = [
            (first.bytes.as_slice(), first.identity.as_str()),
            (early.bytes.as_slice(), early.identity.as_str()),
            (first.bytes.as_slice(), first.identity.as_str()),
        ];
        let CovarianceStep::Complete(merged) =
            compiled.advance(Some(40), &IMPLEMENTATION, &held, &ctx).unwrap()
        else {
            panic!("every replicate is held");
        };
        assert_eq!(merged, direct);
        let again = pending(compiled.advance(Some(5), &IMPLEMENTATION, &held[..1], &ctx).unwrap());
        let repeat = pending(compiled.advance(Some(5), &IMPLEMENTATION, &held[..1], &ctx).unwrap());
        assert_eq!(again, repeat, "resuming the same state twice changes nothing");
        assert_eq!(again.completed, 30);
    }

    #[test]
    fn tampered_or_incompatible_state_is_refused() {
        let ctx = ExecutionContext::for_tests(1);
        let compiled = Study::compile_scenario_covariance(spec(bootstrap()), &ctx).unwrap();
        let first = pending(compiled.advance(Some(10), &IMPLEMENTATION, &[], &ctx).unwrap());
        let mut edited = first.bytes.clone();
        *edited.last_mut().unwrap() ^= 1;
        let held = [(edited.as_slice(), first.identity.as_str())];
        let error = compiled.advance(Some(5), &IMPLEMENTATION, &held, &ctx).unwrap_err();
        assert!(
            detail(&error)
                .starts_with(antecedent_core::reason_details::unit_checkpoint::BINDING_MISMATCH),
            "{error:?}"
        );
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let error = compiled.advance(Some(5), &[6; 32], &held, &ctx).unwrap_err();
        assert!(
            detail(&error)
                .starts_with(antecedent_core::reason_details::unit_checkpoint::BINDING_MISMATCH),
            "{error:?}"
        );
        let other = CovarianceMethodWire::SharedRowBootstrap {
            replicates: 40,
            seed: 8,
            max_failure_fraction: 0.0,
        };
        let other = Study::compile_scenario_covariance(spec(other), &ctx).unwrap();
        let error = other.advance(Some(5), &IMPLEMENTATION, &held, &ctx).unwrap_err();
        assert!(
            detail(&error)
                .starts_with(antecedent_core::reason_details::unit_checkpoint::BINDING_MISMATCH),
            "{error:?}"
        );
        let error = compiled.advance(Some(0), &IMPLEMENTATION, &[], &ctx).unwrap_err();
        assert!(
            detail(&error)
                .starts_with(antecedent_core::reason_details::unit_checkpoint::INVALID_WORK),
            "{error:?}"
        );
    }

    #[test]
    fn cancellation_before_publication_publishes_nothing() {
        let ctx = ExecutionContext::for_tests(1);
        let compiled = Study::compile_scenario_covariance(spec(bootstrap()), &ctx).unwrap();
        let first = pending(compiled.advance(Some(10), &IMPLEMENTATION, &[], &ctx).unwrap());
        let cancelled = ExecutionContext::for_tests(1);
        cancelled.cancellation.cancel();
        let held = [(first.bytes.as_slice(), first.identity.as_str())];
        let error = compiled.advance(Some(30), &IMPLEMENTATION, &held, &cancelled).unwrap_err();
        assert!(
            detail(&error).starts_with(antecedent_core::reason_details::unit_checkpoint::CANCELLED),
            "{error:?}"
        );
        let resumed = compiled.advance(Some(30), &IMPLEMENTATION, &held, &ctx).unwrap();
        assert!(matches!(resumed, CovarianceStep::Complete(_)));
    }

    #[test]
    fn a_method_without_unit_boundaries_is_not_checkpointed() {
        let ctx = ExecutionContext::for_tests(1);
        let exact = CovarianceMethodWire::ExactEnumeration {
            max_compositions: 10_000,
            max_failure_mass: 0.0,
        };
        let compiled = Study::compile_scenario_covariance(spec(exact), &ctx).unwrap();
        let error = compiled.advance(Some(1), &IMPLEMENTATION, &[], &ctx).unwrap_err();
        assert!(
            detail(&error)
                .starts_with(antecedent_core::reason_details::unit_checkpoint::NOT_ELIGIBLE),
            "{error:?}"
        );
    }

    /// A checkpoint of every unit under the genuine binding of `header` (the first 40 bytes of a
    /// state this program produced) holding the forged `payloads`, resealed under its own
    /// identity, so the seal verifies and only the payload decoder can refuse it.
    fn resealed(header: &[u8], payloads: &[Vec<u8>]) -> (Vec<u8>, String) {
        let mut bytes = header[..40].to_vec();
        bytes.extend_from_slice(&(payloads.len() as u64).to_le_bytes());
        for (unit, payload) in payloads.iter().enumerate() {
            bytes.extend_from_slice(&(unit as u64).to_le_bytes());
            bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            bytes.extend_from_slice(payload);
        }
        let identity = antecedent_core::CanonicalWriter::digest_bytes_hex(
            antecedent_core::execution::UNIT_CHECKPOINT_TAG,
            &bytes,
        );
        (bytes, identity)
    }

    #[test]
    fn adversarial_resealed_forged_replicate_payloads_are_refused_typed() {
        let ctx = ExecutionContext::for_tests(1);
        let compiled = Study::compile_scenario_covariance(spec(bootstrap()), &ctx).unwrap();
        let first = pending(compiled.advance(Some(1), &IMPLEMENTATION, &[], &ctx).unwrap());
        let row = |tag: u8, values: &[f64]| {
            let mut payload = vec![tag];
            for value in values {
                payload.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            payload
        };
        let forged = [
            row(1, &[f64::NAN, 1.0]),
            row(1, &[1.0, f64::INFINITY]),
            row(1, &[1.0]),
            row(1, &[1.0, 2.0, 3.0]),
            row(2, &[1.0, 2.0]),
            row(0, &[1.0]),
            Vec::new(),
        ];
        for payload in forged {
            let (bytes, identity) = resealed(&first.bytes, &vec![payload; 40]);
            let held = [(bytes.as_slice(), identity.as_str())];
            let error = compiled.advance(Some(1), &IMPLEMENTATION, &held, &ctx).unwrap_err();
            assert!(
                detail(&error)
                    .starts_with(antecedent_core::reason_details::unit_checkpoint::MALFORMED),
                "{error:?}"
            );
        }
    }
}
