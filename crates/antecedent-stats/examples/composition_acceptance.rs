//! Generate the declaration admission cases used to select composition replay traces.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::fmt::Write as _;
#[cfg(not(test))]
use std::path::PathBuf;

use antecedent_core::SemanticDigest;
use antecedent_stats::result_law::{
    AlignmentKey, Basis, BetaFactor, Check, ColumnCoordinate, Coordinates, DeclaredLaw, DrawsLaw,
    GaussianLaw, Independence, LawDeclaration, LawEvidence, LawParts, LocationScaleLaw,
    MixtureBasis, MixtureLaw, MomentsLaw, NormalityBasis, OperationOrigin, Premise, ProductFactor,
    ProductLaw, ProviderSource, QuantityCoordinates, Reading, ReadingChange, Regime, ResultLaw,
    SpecGroup, StandingEffect, Subject, TableLaw, TableOperation, admit, admit_group,
};
use serde::Serialize;

#[derive(Clone, Copy)]
struct OperationCase {
    operation: TableOperation,
    group: &'static SpecGroup,
}

impl OperationCase {
    fn id(self) -> String {
        if self.group.name.is_empty() {
            self.operation.name().to_owned()
        } else {
            format!("{}.{}", self.operation.name(), self.group.name)
        }
    }
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Admission {
    Admitted {
        reading: &'static str,
        carries_law: bool,
        standing: &'static str,
        output: &'static str,
    },
    Refused {
        reasons: Vec<Refusal>,
    },
    NoLawInput,
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd, Serialize)]
struct Refusal {
    premise: &'static str,
    supply: &'static str,
}

#[derive(Serialize)]
struct Fixture {
    form: &'static str,
    model_backed: bool,
    reading: &'static str,
    subject: &'static str,
    basis: &'static str,
}

#[derive(Serialize)]
struct Outcome {
    steps: Vec<usize>,
    fixtures: Vec<usize>,
}

#[derive(Serialize)]
struct Sequence {
    operations: Vec<String>,
    outcomes: Vec<Outcome>,
}

const fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn forms() -> [ResultLaw; 7] {
    let gaussian = GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap();
    let shifted = GaussianLaw::new(vec![1.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap();
    let independence = Independence::from_evidence(digest(9));
    [
        ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).unwrap()),
        ResultLaw::Gaussian(gaussian.clone()),
        ResultLaw::Mixture(
            MixtureLaw::new(vec![0.5, 0.5], vec![gaussian, shifted], MixtureBasis::DeclaredPrior)
                .unwrap(),
        ),
        ResultLaw::Table(TableLaw::new(vec![0.0, 1.0], vec![0.5, 0.5]).unwrap()),
        ResultLaw::LocationScale(LocationScaleLaw::new(0.0, 1.0, 8.0).unwrap()),
        ResultLaw::Product(
            ProductLaw::new(
                vec![ProductFactor::Beta(BetaFactor::new(2.0, 2.0).unwrap())],
                &independence,
            )
            .unwrap(),
        ),
        ResultLaw::Draws(DrawsLaw::new(vec![0.0, 1.0], 1, None, AlignmentKey::Unaligned).unwrap()),
    ]
}

fn coordinates(reading: Reading) -> Coordinates {
    let regime = if reading == Reading::Observational {
        Regime::observed()
    } else {
        Regime::with_schedule(digest(2))
    };
    Coordinates::uniform(ColumnCoordinate::new(QuantityCoordinates {
        population: digest(1),
        regime,
        horizon: digest(3),
        functional: digest(4),
        units: digest(5),
    }))
}

fn fixtures() -> Vec<(Fixture, DeclaredLaw)> {
    let mut fixtures = Vec::new();
    for law in forms() {
        for model_backed in [false, true] {
            for reading in [
                Reading::Observational,
                Reading::Interventional,
                Reading::Counterfactual { coupling: digest(10) },
            ] {
                for (subject, basis) in [
                    (Subject::Outcome, Basis::Predictive),
                    (Subject::Outcome, Basis::Posterior),
                    (Subject::Parameter, Basis::Predictive),
                ] {
                    let origin = if model_backed {
                        OperationOrigin::ModelBacked
                    } else {
                        OperationOrigin::Form
                    };
                    let declaration = LawDeclaration::new(LawParts {
                        declaration: digest(6),
                        coordinates: coordinates(reading),
                        provider: digest(7),
                        source: ProviderSource::Native { mechanism_version: digest(8) },
                        reading,
                        subject,
                        basis,
                        evidence: LawEvidence::declared(vec![digest(9)]),
                    })
                    .unwrap();
                    let fixture = Fixture {
                        form: law.form().name(),
                        model_backed,
                        reading: reading.kind().name(),
                        subject: subject.name(),
                        basis: basis.name(),
                    };
                    fixtures.push((
                        fixture,
                        DeclaredLaw::new(law.clone(), declaration, origin).unwrap(),
                    ));
                }
            }
        }
    }
    fixtures
}

fn predicted_refusal(law: &DeclaredLaw, check: Check) -> Option<Premise> {
    match check {
        Check::Declares(operation) => {
            (!law.declares(operation)).then_some(Premise::OperationDeclared(operation))
        }
        Check::AnyDeclared(operations) => {
            (!operations.iter().any(|&operation| law.declares(operation)))
                .then_some(Premise::OperationDeclared(operations[0]))
        }
        Check::ModelBacked => (!matches!(law.origin(), OperationOrigin::ModelBacked)).then_some(
            Premise::OperationDeclared(antecedent_stats::result_law::Operation::ConditionalLaw),
        ),
        Check::Reading(required) => {
            let found = law.declaration().reading().kind();
            (found != required).then_some(Premise::Reading { required, found })
        }
        Check::Subject(required) => {
            let found = law.declaration().subject();
            (found != required).then_some(Premise::Subject { required, found })
        }
        Check::Basis(required) => {
            let found = law.declaration().basis();
            (found != required).then_some(Premise::Basis { found })
        }
    }
}

fn standing_name(effect: StandingEffect) -> &'static str {
    match effect {
        StandingEffect::Preserves => "preserves",
        StandingEffect::Breaks => "breaks",
        StandingEffect::Unmeasurable => "unmeasurable",
        _ => panic!("a standing effect needs a table name"),
    }
}

fn next_reading(change: ReadingChange, input: Reading) -> Option<Reading> {
    match change {
        ReadingChange::Unchanged => Some(input),
        ReadingChange::Schedule if input == Reading::Observational => Some(Reading::Observational),
        ReadingChange::Schedule | ReadingChange::Interventional => Some(Reading::Interventional),
        ReadingChange::Counterfactual => Some(Reading::Counterfactual { coupling: digest(10) }),
        ReadingChange::NotALaw | ReadingChange::Terminal => None,
    }
}

fn step(law: &DeclaredLaw, operation: OperationCase) -> (Admission, Option<DeclaredLaw>) {
    let missing: Vec<_> = operation
        .group
        .premises
        .iter()
        .filter_map(|premise| Some((premise, predicted_refusal(law, premise.check?)?)))
        .collect();
    let actual = admit_group(operation.operation, operation.group.name, law);
    if operation.group.name == operation.operation.specification().groups[0].name {
        assert_eq!(admit(operation.operation, law), actual, "{}", operation.id());
    }
    match (missing.is_empty(), actual) {
        (false, Err(unmet)) => {
            let expected: Vec<_> =
                missing.iter().map(|(spec, premise)| (*premise, spec.supply)).collect();
            let observed: Vec<_> = unmet.iter().map(|item| (item.premise, item.supply)).collect();
            assert_eq!(observed, expected, "{}", operation.id());
            let reasons = missing
                .into_iter()
                .map(|(spec, _)| Refusal { premise: spec.id, supply: spec.supply.name() })
                .collect();
            return (Admission::Refused { reasons }, None);
        }
        (true, Ok(())) => {}
        _ => panic!("{} disagrees with production admission", operation.id()),
    }
    let input = *law.declaration().reading();
    let reading = next_reading(operation.group.effect.reading, input);
    let status = Admission::Admitted {
        reading: reading.unwrap_or(input).kind().name(),
        carries_law: reading.is_some(),
        standing: standing_name(operation.group.effect.standing),
        output: operation.group.effect.output.name(),
    };
    let output = reading.map(|reading| {
        let declaration = if reading == input {
            law.declaration().clone()
        } else {
            // Moving between observed and scheduled regimes requires changing both fields.
            LawDeclaration::new(LawParts {
                declaration: *law.declaration().declaration(),
                coordinates: coordinates(reading),
                provider: *law.declaration().provider(),
                source: law.declaration().source().clone(),
                reading,
                subject: law.declaration().subject(),
                basis: law.declaration().basis(),
                evidence: law.declaration().evidence().clone(),
            })
            .unwrap()
        };
        DeclaredLaw::new(law.law().clone(), declaration, law.origin().clone()).unwrap()
    });
    (status, output)
}

#[derive(Default)]
struct AdmissionIndex {
    positions: BTreeMap<Admission, usize>,
    entries: Vec<Admission>,
}

impl AdmissionIndex {
    fn index(&mut self, step: Admission) -> usize {
        *self.positions.entry(step.clone()).or_insert_with(|| {
            let index = self.entries.len();
            self.entries.push(step);
            index
        })
    }

    fn row(
        &mut self,
        operations: &[OperationCase],
        cases: BTreeMap<Vec<Admission>, Vec<usize>>,
    ) -> Sequence {
        Sequence {
            operations: operations.iter().map(|case| case.id()).collect(),
            outcomes: cases
                .into_iter()
                .map(|(steps, fixtures)| Outcome {
                    steps: steps.into_iter().map(|step| self.index(step)).collect(),
                    fixtures,
                })
                .collect(),
        }
    }
}

/// Render the matrix from the compiled specifications and production admission function.
pub fn generate() -> String {
    let operations: Vec<_> = TableOperation::ALL
        .into_iter()
        .flat_map(|operation| {
            operation
                .specification()
                .groups
                .iter()
                .map(move |group| OperationCase { operation, group })
        })
        .collect();
    let fixtures = fixtures();
    let mut index = AdmissionIndex::default();
    let mut pairs = Vec::new();
    let mut triples = Vec::new();
    for &first in &operations {
        for &second in &operations {
            let mut cases = BTreeMap::<_, Vec<_>>::new();
            let mut prefixes = Vec::new();
            for (index, (_, law)) in fixtures.iter().enumerate() {
                let (a, first_law) = step(law, first);
                let (b, second_law) = first_law
                    .as_ref()
                    .map_or((Admission::NoLawInput, None), |law| step(law, second));
                cases.entry(vec![a.clone(), b.clone()]).or_default().push(index);
                if let Some(law) = second_law {
                    prefixes.push((index, a, b, law));
                }
            }
            pairs.push(index.row(&[first, second], cases));
            if prefixes.is_empty() {
                continue;
            }
            for &third in &operations {
                let mut cases = BTreeMap::<_, Vec<_>>::new();
                for (index, a, b, law) in &prefixes {
                    let (c, _) = step(law, third);
                    cases.entry(vec![a.clone(), b.clone(), c]).or_default().push(*index);
                }
                triples.push(index.row(&[first, second, third], cases));
            }
        }
    }
    let specifications: Vec<_> = operations
        .iter()
        .map(|operation| {
            let premises: Vec<_> = operation
                .group
                .premises
                .iter()
                .map(|premise| {
                    serde_json::json!({
                        "id": premise.id,
                        "supply": premise.supply.name(),
                        "checked_at_admission": premise.check.is_some(),
                    })
                })
                .collect();
            let effect = operation.group.effect;
            serde_json::json!({
                "id": operation.id(),
                "operation": operation.operation.name(),
                "group": operation.group.name,
                "premises": premises,
                "effect": {
                    "reading": effect.reading.name(),
                    "alignment": effect.alignment.name(),
                    "standing": standing_name(effect.standing),
                    "output": effect.output.name(),
                },
            })
        })
        .collect();
    let fixtures: Vec<_> = fixtures.iter().map(|(fixture, _)| fixture).collect();
    let mut out = String::new();
    writeln!(out, "{{\"schema\":\"antecedent.composition_admission.v1\",").unwrap();
    writeln!(out, "\"specifications\":{},", serde_json::to_string(&specifications).unwrap())
        .unwrap();
    writeln!(out, "\"fixtures\":{},", serde_json::to_string(&fixtures).unwrap()).unwrap();
    writeln!(out, "\"admissions\":{},", serde_json::to_string(&index.entries).unwrap()).unwrap();
    for (name, rows, end) in [("pairs", pairs, ","), ("triples", triples, "")] {
        writeln!(out, "\"{name}\":[").unwrap();
        let len = rows.len();
        for (index, row) in rows.iter().enumerate() {
            let separator = if index + 1 == len { "" } else { "," };
            writeln!(out, "{}{separator}", serde_json::to_string(row).unwrap()).unwrap();
        }
        writeln!(out, "]{end}").unwrap();
    }
    writeln!(out, "}}").unwrap();
    out
}

#[cfg(not(test))]
fn main() {
    let mut args = std::env::args_os().skip(1);
    let mode = args.next().expect("usage: composition_acceptance --check|--write PATH");
    let path = PathBuf::from(args.next().expect("expected output path"));
    assert!(args.next().is_none(), "expected only a mode and output path");
    let generated = generate();
    match mode.to_str() {
        Some("--write") => std::fs::write(path, generated).expect("write matrix"),
        Some("--check") => assert!(
            std::fs::read_to_string(path).is_ok_and(|text| text == generated),
            "composition admission matrix is stale; regenerate it with --write"
        ),
        _ => panic!("expected --check or --write"),
    }
}
