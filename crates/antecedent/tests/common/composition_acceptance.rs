//! The compiled-composition checks shared by the hand-written cases and the generated ones.
//!
//! `CompiledAcceptance` loads the generated compositions and compares an executed node of a
//! law plan with the admission the specifications predicted for it. The plan builders are the
//! fixtures both test targets start from.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(dead_code, reason = "shared by several test binaries, each of which uses a subset")]

use antecedent::analysis::law_plan::{LawPlan, LawPlanNode, LawPlanOperation};
use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, LatentSeries, NowcastDeclaration, NowcastScope, NowcastTarget,
    ObservedSeries, ReconciliationDeclaration, StateSpaceDeclaration, StructureRow, WindowKind,
};

pub fn local_level(state_cov: f64) -> StateSpaceDeclaration {
    StateSpaceDeclaration {
        n_states: 1,
        n_shocks: 1,
        transition: vec![1.0],
        disturbance_loading: vec![1.0],
        state_cov: vec![state_cov],
        initial_mean: vec![0.0],
        initial_cov: vec![1.0],
        state_input: vec![],
    }
}

pub fn scope() -> NowcastScope {
    NowcastScope {
        population: "population".into(),
        regime: "regime".into(),
        units: "units".into(),
        intervention: "none".into(),
        evidence: vec![],
    }
}

/// The monthly indicator: the latent level at each period plus noise of variance 1.
pub fn indicator(values: Vec<Option<f64>>) -> ObservedSeries {
    ObservedSeries {
        name: "ind".into(),
        latent: "x".into(),
        kind: WindowKind::EndOfWindow,
        length: 1,
        stride: 1,
        offset: 0,
        allow_incomplete_trailing: false,
        variance: 1.0,
        values,
    }
}

/// The quarterly series: the sum of the latent level over three months plus noise of variance 1.
pub fn quarterly(values: Vec<Option<f64>>) -> ObservedSeries {
    ObservedSeries {
        name: "gdp".into(),
        latent: "x".into(),
        kind: WindowKind::Sum,
        length: 3,
        stride: 3,
        offset: 0,
        allow_incomplete_trailing: false,
        variance: 1.0,
        values,
    }
}

pub fn targets() -> Vec<NowcastTarget> {
    vec![
        NowcastTarget::Window {
            name: "q_sum".into(),
            latent: "x".into(),
            kind: WindowKind::Sum,
            start: 0,
            length: 3,
        },
        NowcastTarget::Window {
            name: "last_month".into(),
            latent: "x".into(),
            kind: WindowKind::EndOfWindow,
            start: 2,
            length: 1,
        },
    ]
}

pub fn declaration(observed: Vec<ObservedSeries>) -> NowcastDeclaration {
    NowcastDeclaration {
        model: local_level(1.0),
        clock: 3,
        latent: vec![LatentSeries::selecting("x", 1, 0)],
        observed,
        targets: targets(),
        scope: scope(),
        smooth: false,
        reconciliation: None,
    }
}

pub fn law_plan() -> LawPlan {
    let mut forecast = declaration(vec![indicator(vec![Some(1.0), Some(2.0), None])]);
    forecast.targets.push(NowcastTarget::Window {
        name: "first_two_months".into(),
        latent: "x".into(),
        kind: WindowKind::Sum,
        start: 0,
        length: 2,
    });
    let reconciliation = ReconciliationDeclaration {
        bottom: vec!["first_two_months".into(), "last_month".into()],
        aggregates: vec![StructureRow::sum_of("q_sum", &["first_two_months", "last_month"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 16,
        seed: 9,
    };
    LawPlan {
        nodes: vec![
            LawPlanNode {
                id: "forecast".into(),
                operation: LawPlanOperation::Nowcast { declaration: Box::new(forecast) },
            },
            LawPlanNode {
                id: "coherent".into(),
                operation: LawPlanOperation::Reconcile {
                    input: "forecast".into(),
                    declaration: reconciliation,
                },
            },
        ],
        output: "coherent".into(),
    }
}

pub struct CompiledAcceptance {
    pub matrix: serde_json::Value,
    pub checked: std::collections::BTreeMap<Vec<String>, std::collections::BTreeSet<usize>>,
}

impl CompiledAcceptance {
    pub fn new() -> Self {
        let matrix: serde_json::Value =
            serde_json::from_str(include_str!("../../../../contract/composition_acceptance.json"))
                .unwrap();
        Self { matrix, checked: std::collections::BTreeMap::new() }
    }

    pub fn observed_predictive_model_fixture(&self) -> usize {
        self.matrix["fixtures"]
            .as_array()
            .unwrap()
            .iter()
            .position(|fixture| {
                fixture["form"] == "gaussian"
                    && fixture["model_backed"] == true
                    && fixture["reading"] == "observational"
                    && fixture["subject"] == "outcome"
                    && fixture["basis"] == "predictive"
            })
            .unwrap()
    }

    pub fn check(
        &mut self,
        operations: &[&str],
        fixture: usize,
        nodes: &[antecedent::analysis::law_plan::LawPlanNodeResult],
    ) {
        self.check_output(operations, fixture, nodes, None);
    }

    pub fn steps(&self, operations: &[&str], fixture: usize) -> &[serde_json::Value] {
        let section = if operations.len() == 2 { "pairs" } else { "triples" };
        let row = self.matrix[section]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["operations"] == serde_json::json!(operations))
            .unwrap();
        row["outcomes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|outcome| {
                outcome["fixtures"].as_array().unwrap().contains(&serde_json::json!(fixture))
            })
            .unwrap()["steps"]
            .as_array()
            .unwrap()
    }

    pub fn check_output(
        &mut self,
        operations: &[&str],
        fixture: usize,
        nodes: &[antecedent::analysis::law_plan::LawPlanNodeResult],
        terminal: Option<&str>,
    ) {
        let steps = self.steps(operations, fixture);
        assert_eq!(steps.len(), nodes.len() + usize::from(terminal.is_some()));
        for (step, node) in steps.iter().zip(nodes) {
            let prediction =
                &self.matrix["admissions"][usize::try_from(step.as_u64().unwrap()).unwrap()];
            assert_eq!(prediction["status"], "admitted");
            assert_eq!(prediction["carries_law"], true);
            assert_eq!(prediction["reading"], node.law().declaration().reading().kind().name());
            assert_eq!(prediction["form"], node.law().law().form().name());
            assert_eq!(
                prediction["model_backed"],
                matches!(
                    node.law().origin(),
                    antecedent_stats::result_law::OperationOrigin::ModelBacked
                )
            );
            assert_eq!(node.law().declaration().basis().name(), "predictive");
        }
        if let Some(standing) = terminal {
            let prediction = &self.matrix["admissions"]
                [usize::try_from(steps[nodes.len()].as_u64().unwrap()).unwrap()];
            assert_eq!(prediction["status"], "admitted");
            assert_eq!(prediction["carries_law"], false);
            assert_eq!(prediction["standing"], standing);
        }
        self.record(operations, fixture);
    }

    pub fn check_refusal(
        &mut self,
        operations: &[&str],
        fixture: usize,
        premise: &str,
        supply: antecedent_stats::result_law::Supply,
    ) {
        let steps = self.steps(operations, fixture);
        let prediction = &self.matrix["admissions"]
            [usize::try_from(steps.last().unwrap().as_u64().unwrap()).unwrap()];
        assert_eq!(prediction["status"], "refused");
        assert_eq!(
            prediction["reasons"],
            serde_json::json!([{"premise": premise, "supply": supply.name()}])
        );
        self.record(operations, fixture);
    }

    pub fn record(&mut self, operations: &[&str], fixture: usize) {
        let recorded =
            self.checked.entry(operations.iter().map(|name| (*name).into()).collect()).or_default();
        assert!(recorded.insert(fixture));
    }

    pub fn check_coverage(&self) {
        let mut counts = [(0usize, 0usize); 2];
        for (section, (total, executed)) in ["pairs", "triples"].into_iter().zip(&mut counts) {
            for row in self.matrix[section].as_array().unwrap() {
                let fixtures = row["outcomes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|outcome| outcome["fixtures"].as_array().unwrap());
                let operations =
                    serde_json::from_value::<Vec<String>>(row["operations"].clone()).unwrap();
                let checked = self.checked.get(&operations);
                for fixture in fixtures {
                    *total += 1;
                    if checked.is_some_and(|ids| {
                        ids.contains(&(usize::try_from(fixture.as_u64().unwrap()).unwrap()))
                    }) {
                        *executed += 1;
                    }
                }
            }
        }
        let [(pairs, checked_pairs), (triples, checked_triples)] = counts;
        let coverage = format!(
            "Compiled declaration fixtures: {checked_pairs}/{pairs} pair cases, {checked_triples}/{triples} triple cases"
        );
        println!("{coverage}");
        if std::env::var_os("ANTECEDENT_REQUIRE_FULL_COMPOSITION_EXECUTION").is_some() {
            assert!(checked_pairs == pairs && checked_triples == triples, "{coverage}");
        }
    }
}

fn fitted_mechanism(
    name: &str,
    population: &str,
    intercept: f64,
    parent: Option<(&str, f64)>,
) -> antecedent_model::compose::MechanismDescriptor {
    use antecedent_model::compose::{
        Domain, MechanismContext, MechanismDescriptor, MechanismForm, MechanismOrigin,
        MechanismProvenance, ParentBinding,
    };

    MechanismDescriptor {
        variable: name.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma: 1.0,
            coefficients: parent
                .map(|(name, coefficient)| (name.into(), coefficient))
                .into_iter()
                .collect(),
        },
        parents: parent
            .map(|(parent, _)| ParentBinding {
                variable: parent.into(),
                units: "u".into(),
                transform: "identity".into(),
                domain: Domain::Real,
            })
            .into_iter()
            .collect(),
        conditioning_set: parent.map(|(parent, _)| parent.into()).into_iter().collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: population.into(), regime: "observed".into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("{population}:fit:{name}"),
            evidence_id: format!("{population}:data:{name}"),
        },
        latents: Vec::new(),
        uncertainty: None,
    }
}

/// The declaration that transports a law fitted in `source` to the population `target`: the
/// selection diagram names `source` as its source population.
pub fn transport_declaration(
    source: &str,
    target: &str,
) -> Box<antecedent_io_core::MechanismCompositionPremisesWire> {
    use antecedent_io_core::MechanismCompositionPremisesWire;
    use antecedent_model::compose::{
        ComposedModelSpec, MechanismContext, PosteriorDependence, SelectionDiagramDeclaration,
        SelectionNodeDeclaration,
    };

    let spec = ComposedModelSpec {
        target: MechanismContext { population: target.into(), regime: "observed".into() },
        mechanisms: vec![fitted_mechanism("x", target, 4.0, None)],
        edges: Vec::new(),
        invariances: Vec::new(),
        selection_diagrams: vec![SelectionDiagramDeclaration {
            source_population: source.into(),
            target_population: target.into(),
            selection_nodes: vec![SelectionNodeDeclaration {
                name: "selection".into(),
                points_into: vec!["x".into()],
            }],
        }],
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    };
    Box::new(MechanismCompositionPremisesWire::from_spec(&spec))
}

pub fn fitted_transport_plan() -> LawPlan {
    use antecedent_io_core::MechanismCompositionPremisesWire;
    use antecedent_model::compose::{ComposedModelSpec, MechanismContext, PosteriorDependence};

    let source = ComposedModelSpec {
        target: MechanismContext { population: "source".into(), regime: "observed".into() },
        mechanisms: vec![
            fitted_mechanism("x", "source", 1.0, None),
            fitted_mechanism("y", "source", 2.0, Some(("x", 3.0))),
        ],
        edges: vec![("x".into(), "y".into())],
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    };
    LawPlan {
        nodes: vec![
            LawPlanNode {
                id: "source".into(),
                operation: LawPlanOperation::FittedGaussian {
                    declaration: Box::new(MechanismCompositionPremisesWire::from_spec(&source)),
                },
            },
            LawPlanNode {
                id: "target".into(),
                operation: LawPlanOperation::Transport {
                    input: "source".into(),
                    declaration: transport_declaration("source", "target"),
                },
            },
        ],
        output: "target".into(),
    }
}

/// The five coordinates the generated fixtures vary: form, model backing, reading, subject and
/// basis, as the matrix names them.
pub type Signature = (String, bool, String, String, String);

/// The coordinates of one published node, as the matrix names them.
pub fn node_signature(node: &antecedent::analysis::law_plan::LawPlanNodeResult) -> Signature {
    (
        node.law().law().form().name().to_owned(),
        matches!(node.law().origin(), antecedent_stats::result_law::OperationOrigin::ModelBacked),
        node.law().declaration().reading().kind().name().to_owned(),
        node.law().declaration().subject().name().to_owned(),
        node.law().declaration().basis().name().to_owned(),
    )
}

/// The coordinates of one fixture of the matrix.
pub fn fixture_signature(fixture: &serde_json::Value) -> Signature {
    let text = |key: &str| fixture[key].as_str().unwrap().to_owned();
    (
        text("form"),
        fixture["model_backed"].as_bool().unwrap(),
        text("reading"),
        text("subject"),
        text("basis"),
    )
}

/// How an executed node differs from an admitted prediction, if it does. The comparison covers
/// the reading, the form, the model backing and that the step carries a law.
pub fn node_disagreement(
    prediction: &serde_json::Value,
    node: &antecedent::analysis::law_plan::LawPlanNodeResult,
) -> Option<String> {
    if prediction["status"] != "admitted" {
        return Some(format!(
            "the specification predicts {} but the graph admitted `{}`",
            prediction["status"],
            node.id()
        ));
    }
    if prediction["carries_law"] != true {
        return Some(format!("the specification predicts no law but `{}` carries one", node.id()));
    }
    let (form, model_backed, reading, _, _) = node_signature(node);
    if prediction["reading"] != reading.as_str() {
        return Some(format!(
            "reading: predicted {} executed {reading} at `{}`",
            prediction["reading"],
            node.id()
        ));
    }
    if prediction["form"] != form.as_str() {
        return Some(format!(
            "form: predicted {} executed {form} at `{}`",
            prediction["form"],
            node.id()
        ));
    }
    if prediction["model_backed"] != model_backed {
        return Some(format!(
            "model backing: predicted {} executed {model_backed} at `{}`",
            prediction["model_backed"],
            node.id()
        ));
    }
    None
}
