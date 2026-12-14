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
    MixtureBasis, MixtureLaw, MomentsLaw, NormalityBasis, ObligationRef, OperationOrigin,
    OutputForm, OutputOperations, Premise, ProductFactor, ProductLaw, ProviderSource,
    QuantityCoordinates, Reading, ReadingChange, Regime, ResultLaw, SpecGroup, StandingEffect,
    Subject, TableLaw, TableOperation, admit, admit_group,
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
        #[serde(skip_serializing_if = "Option::is_none")]
        form: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        model_backed: Option<bool>,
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

fn fixtures(forms: &[ResultLaw]) -> Vec<(Fixture, DeclaredLaw)> {
    let mut fixtures = Vec::new();
    for law in forms {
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
        ReadingChange::Observational => Some(Reading::Observational),
        ReadingChange::Schedule if input == Reading::Observational => Some(Reading::Observational),
        ReadingChange::Schedule | ReadingChange::Interventional => Some(Reading::Interventional),
        ReadingChange::Counterfactual => Some(Reading::Counterfactual { coupling: digest(10) }),
        ReadingChange::NotALaw | ReadingChange::Terminal => None,
    }
}

fn step(
    law: &DeclaredLaw,
    operation: OperationCase,
    shapes: &[ResultLaw],
    observe: &impl Fn(&str, &DeclaredLaw, &DeclaredLaw),
) -> (Admission, Option<DeclaredLaw>) {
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
    let input = law.declaration();
    let effect = operation.group.effect;
    let reading = next_reading(effect.reading, *input.reading());
    // The declaration fixtures exercise the first listed method. Concrete requests
    // need the appropriate method and its operation-specific inputs.
    let output = effect.law_outputs.first().map(|output| {
        let reading = reading.expect("a carried law has a reading");
        let (subject, basis) = effect.meaning.unwrap_or((input.subject(), input.basis()));
        let coordinate = if reading == *input.reading() {
            input.coordinates().clone()
        } else {
            // Moving between observed and scheduled regimes changes both fields.
            coordinates(reading)
        };
        let mut declaration = LawDeclaration::new(LawParts {
            declaration: *input.declaration(),
            coordinates: coordinate,
            provider: *input.provider(),
            source: *input.source(),
            reading,
            subject,
            basis,
            evidence: input.evidence().clone(),
        })
        .unwrap();
        // Synthetic identities exercise union across steps. These declarations model
        // every listed kind, without claiming that a concrete request discharged it.
        for inherited in input.obligations() {
            declaration = declaration.with_obligation(inherited.clone());
        }
        for kind in effect.obligations {
            declaration = declaration.with_obligation(ObligationRef::new(digest(11), *kind));
        }
        let data = match output.form {
            OutputForm::Input => law.law(),
            OutputForm::Fixed(form) => shapes
                .iter()
                .find(|candidate| candidate.form() == form)
                .expect("declaration matrix has a representative of the output form"),
            OutputForm::StateIndexed => panic!("a state family needs a concrete request"),
        };
        let origin = match output.operations {
            OutputOperations::Retained => law.origin().clone(),
            OutputOperations::FromForm => OperationOrigin::Form,
        };
        DeclaredLaw::new(data.clone(), declaration, origin).unwrap()
    });
    if let Some(next) = &output {
        observe(&operation.id(), law, next);
    }
    let status = Admission::Admitted {
        reading: reading.unwrap_or(*input.reading()).kind().name(),
        carries_law: output.is_some(),
        standing: standing_name(effect.standing),
        output: effect.output.name(),
        form: output.as_ref().map(|law| law.law().form().name()),
        model_backed: output
            .as_ref()
            .map(|law| matches!(law.origin(), OperationOrigin::ModelBacked)),
    };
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
#[must_use]
pub fn generate() -> String {
    generate_with(|_, _, _| {})
}

/// Also inspect the actual declarations at each surviving step before table compression.
pub fn generate_with(observe: impl Fn(&str, &DeclaredLaw, &DeclaredLaw)) -> String {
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
    let shapes = forms();
    let fixtures = fixtures(&shapes);
    let mut index = AdmissionIndex::default();
    let mut pairs = Vec::new();
    let mut triples = Vec::new();
    for &first in &operations {
        for &second in &operations {
            let mut cases = BTreeMap::<_, Vec<_>>::new();
            let mut prefixes = Vec::new();
            for (index, (_, law)) in fixtures.iter().enumerate() {
                let (a, first_law) = step(law, first, &shapes, &observe);
                let (b, second_law) =
                    first_law.as_ref().map_or((Admission::NoLawInput, None), |law| {
                        step(law, second, &shapes, &observe)
                    });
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
                    let (c, _) = step(law, third, &shapes, &observe);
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
                    "law_outputs": effect.law_outputs.iter().map(|output| serde_json::json!({
                        "method": output.method,
                        "form": output.form.name(),
                        "operations": output.operations.name(),
                    })).collect::<Vec<_>>(),
                    "coordinates": effect.coordinates.iter().map(|field| field.name()).collect::<Vec<_>>(),
                    "obligations": effect.obligations,
                    "meaning": effect.meaning.map(|(subject, basis)| (subject.name(), basis.name())),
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
