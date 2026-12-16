//! The transport identity moves with every field that changes a result or a
//! verdict, each changed at unchanged shape: the marginal parameter law, the
//! produced-variable support, a parent's fitted domain, the conditioning set
//! and the numbers of a finite table. A natively refitted finite table is a
//! typed finding, not an unsupported-error.

mod transport_fixture;

use antecedent_model::compose::{
    CompositionError, Domain, MechanismForm, MechanismUncertainty, ParameterId, ParameterTerm,
    PosteriorDependence, TabularRow, UncertaintyMeaning,
};
use antecedent_model::mechanism_transport::{
    DETAIL_FAMILY_UNSUPPORTED, MechanismTransportRequest, transport_linear_gaussian,
};
use transport_fixture::{
    Selection, diagram, edges, outcome_invariance, source_x, source_y, target_context, target_x,
};

fn request() -> MechanismTransportRequest {
    MechanismTransportRequest {
        target: target_context(),
        diagram: diagram(Selection::TreatmentSelected),
        source_mechanisms: vec![source_x(), source_y()],
        target_mechanisms: vec![target_x()],
        edges: edges(),
        invariances: vec![outcome_invariance()],
        dependence: PosteriorDependence::Unknown,
    }
}

fn identity_of(request: &MechanismTransportRequest) -> [u8; 32] {
    transport_linear_gaussian(request).unwrap().identity()
}

#[test]
fn live_transport_preserves_joint_parameter_covariance_associations() {
    let parameter = |mechanism: &str, term| ParameterId { mechanism: mechanism.into(), term };
    let parameters = [
        parameter("x", ParameterTerm::Intercept),
        parameter("y", ParameterTerm::Intercept),
        parameter("y", ParameterTerm::Coefficient("x".into())),
    ];
    let mut cases = Vec::new();
    for first in [1.0_f64, 2.0] {
        for second in [3.0_f64, 4.0] {
            for cross in [0.1_f64, 0.2] {
                for reverse in [false, true] {
                    let mut req = request();
                    let order = if reverse { [2, 1, 0] } else { [0, 1, 2] };
                    let terms = order.iter().map(|&i| parameters[i].clone()).collect();
                    // Strictly diagonally dominant, symmetric, with distinct cross terms.
                    let matrix = [[first, cross, 0.3], [cross, second, 0.4], [0.3, 0.4, 5.0]];
                    let covariance = order
                        .iter()
                        .flat_map(|&i| order.iter().map(move |&j| matrix[i][j]))
                        .collect();
                    req.dependence = PosteriorDependence::Joint {
                        meaning: UncertaintyMeaning::SamplingDistribution,
                        parameters: terms,
                        covariance,
                    };
                    let transported = transport_linear_gaussian(&req).unwrap();
                    cases.push((
                        (first.to_bits(), second.to_bits(), cross.to_bits()),
                        transported.identity(),
                    ));
                }
            }
        }
    }
    for (left_key, left_identity) in &cases {
        for (right_key, right_identity) in &cases {
            assert_eq!(
                left_identity == right_identity,
                left_key == right_key,
                "parameter covariance: {left_key:?} {right_key:?}"
            );
        }
    }
    // Reordering only the axes changes which parameters share each covariance.
    let covariance = vec![1.0, 0.1, 0.3, 0.1, 3.0, 0.4, 0.3, 0.4, 5.0];
    let mut original = request();
    original.dependence = PosteriorDependence::Joint {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: parameters.to_vec(),
        covariance: covariance.clone(),
    };
    let mut mismatched = original.clone();
    let mut reversed = parameters.to_vec();
    reversed.reverse();
    mismatched.dependence = PosteriorDependence::Joint {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: reversed,
        covariance,
    };
    assert_ne!(identity_of(&original), identity_of(&mismatched));
}

fn uncertainty(variance: f64) -> MechanismUncertainty {
    MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("x".into())],
        covariance: vec![variance, 0.0, 0.0, variance],
    }
}

#[test]
fn a_changed_parameter_law_moves_the_identity_at_unchanged_shape() {
    let mut a = request();
    a.source_mechanisms[1].uncertainty = Some(uncertainty(0.04));
    let mut b = request();
    b.source_mechanisms[1].uncertainty = Some(uncertainty(0.09));
    let base = identity_of(&request());
    assert_ne!(identity_of(&a), identity_of(&b));
    assert_ne!(identity_of(&a), base);

    let mut meaning = request();
    let mut u = uncertainty(0.04);
    u.meaning = UncertaintyMeaning::Posterior;
    meaning.source_mechanisms[1].uncertainty = Some(u);
    assert_ne!(identity_of(&a), identity_of(&meaning));
}

#[test]
fn the_transport_identity_moves_with_each_field_that_changes_a_result() {
    // joint law meaning moves the identity and parameter order is canonical
    {
        let x = ParameterId { mechanism: "x".into(), term: ParameterTerm::Intercept };
        let y = ParameterId { mechanism: "y".into(), term: ParameterTerm::Intercept };
        let slope =
            ParameterId { mechanism: "y".into(), term: ParameterTerm::Coefficient("x".into()) };
        let covariance = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut sampling = request();
        sampling.dependence = PosteriorDependence::Joint {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters: vec![x.clone(), y.clone(), slope.clone()],
            covariance: covariance.clone(),
        };
        let mut posterior = sampling.clone();
        posterior.dependence = PosteriorDependence::Joint {
            meaning: UncertaintyMeaning::Posterior,
            parameters: vec![x.clone(), y.clone(), slope.clone()],
            covariance: covariance.clone(),
        };
        assert_ne!(identity_of(&sampling), identity_of(&posterior));
        let mut reordered = sampling.clone();
        reordered.dependence = PosteriorDependence::Joint {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters: vec![slope, x, y],
            covariance,
        };
        assert_eq!(identity_of(&sampling), identity_of(&reordered));
    }

    // a changed parameter law moves the identity at unchanged shape
    {
        let mut a = request();
        a.source_mechanisms[1].uncertainty = Some(uncertainty(0.04));
        let mut b = request();
        b.source_mechanisms[1].uncertainty = Some(uncertainty(0.09));
        let base = identity_of(&request());
        assert_ne!(identity_of(&a), identity_of(&b));
        assert_ne!(identity_of(&a), base);

        let mut meaning = request();
        let mut u = uncertainty(0.04);
        u.meaning = UncertaintyMeaning::Posterior;
        meaning.source_mechanisms[1].uncertainty = Some(u);
        assert_ne!(identity_of(&a), identity_of(&meaning));
    }

    // a changed support or parent domain moves the identity
    {
        let base = identity_of(&request());

        let mut output = request();
        output.source_mechanisms[1].output_support = Domain::Interval { lo: -100.0, hi: 100.0 };
        assert_ne!(identity_of(&output), base);

        // The producer's bounded support is contained in the consumer's fitted
        // domain either way, so both stay coherent; only the fit description moves.
        let mut bounded = request();
        bounded.target_mechanisms[0].output_support = Domain::Interval { lo: -10.0, hi: 10.0 };
        let mut parent = bounded.clone();
        parent.source_mechanisms[1].parents[0].domain = Domain::Interval { lo: -1e6, hi: 1e6 };
        assert_ne!(identity_of(&bounded), base);
        assert_ne!(identity_of(&parent), identity_of(&bounded));
    }
}

#[test]
fn a_natively_refitted_finite_table_is_a_typed_finding_not_an_unsupported_error() {
    let mut req = request();
    req.target_mechanisms[0].form = MechanismForm::Tabular {
        levels: vec!["0".into(), "1".into()],
        rows: vec![TabularRow {
            parent_levels: vec![],
            probabilities: vec![("0".into(), 0.5), ("1".into(), 0.5)],
        }],
    };
    match transport_linear_gaussian(&req).unwrap_err() {
        CompositionError::Incoherent { findings } => {
            assert!(
                findings.iter().any(|f| f.detail == DETAIL_FAMILY_UNSUPPORTED && f.subject == "x"),
                "{findings:?}"
            );
        }
        other => panic!("expected an incoherent composition, got {other:?}"),
    }
}
