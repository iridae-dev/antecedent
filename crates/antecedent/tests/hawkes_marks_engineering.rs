//! Engineering tests of the surface `hawkes_marks.rs` covers. `hawkes_marks.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent::Study;
use antecedent::analysis::events::{
    EventBinding, EventForecastRequest, EventHistory, EventSource, EventWindow, EventWorldRequest,
    PathFunctional, PathOutput,
};
use antecedent::prelude::ExecutionContext;
use antecedent_model::mechanism_expr::MechanismExpression;
use antecedent_model::nonlinear_sde::{
    SdeDiffusion, SdeInput, SdeInterpolation, SdeScheme, SdeSimulationPolicy, SdeSystem, SdeWorld,
};

fn history() -> EventHistory {
    EventHistory {
        catalog: vec!["mention".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "news".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 1.0 },
        left: vec![],
        events: vec![],
        gaps: vec![],
    }
}

#[test]
fn sixteen_intervention_worlds_stay_inside_the_sde_world_cap() {
    let ctx = ExecutionContext::for_tests(0);
    let request = EventForecastRequest {
        history: history(),
        forecast: EventWindow { start: 1.0, end: 3.0 },
        source: EventSource::Fixture { paths: vec![vec![], vec![]] },
        paths: 2,
        max_events: 8,
        seed: 7,
    };
    let law = Study::prepare_event_forecast(request, None, &ctx).unwrap().execute(&ctx).unwrap();
    let worlds = EventWorldRequest {
        system: SdeSystem {
            variables: vec!["x".into()],
            inputs: vec![SdeInput {
                name: "news".into(),
                interpolation: SdeInterpolation::PiecewiseConstant,
                times: vec![1.0],
                values: vec![0.0],
                envelope: Some([0.0, 16.0]),
            }],
            parameters: vec![],
            drift: vec![MechanismExpression::Variable { variable: 1 }],
            diffusion: vec![SdeDiffusion {
                expression: MechanismExpression::Constant { value: 0.0 },
                square_root: false,
            }],
            boundaries: vec![],
        },
        population: "example".into(),
        horizon: 2,
        time_unit: "hour".into(),
        origin: "origin".into(),
        policy: SdeSimulationPolicy {
            start: 1.0,
            step: 1.0,
            steps: 2,
            paths: 2,
            output_every: 1,
            scheme: SdeScheme::EulerMaruyama,
            seed: 92,
            weak_tolerance: 0.01,
            check_step: true,
            retain_final_samples: false,
        },
        initial: vec![0.0],
        worlds: (0..16)
            .map(|i| SdeWorld { id: format!("hold-{i}"), actions: vec![], inputs: vec![] })
            .collect(),
        bindings: vec![EventBinding { kind: 0, input: "news".into(), magnitude: 1.0, decay: 1.0 }],
        outputs: vec![PathOutput {
            state: "x".into(),
            world: "baseline".into(),
            variable_id: "example.x".into(),
            units: "score".into(),
            functional: PathFunctional::Maximum,
        }],
    };
    Study::prepare_event_worlds(&law, worlds, None, &ctx).unwrap();
}

mod compiled_programs {
    //! Independent checks of the marked, offspring and immigrant-challenge programs. Each
    //! expected value is written out here from the defining formula of the conditional
    //! intensity: a directly summed likelihood, a closed-form mean count or offspring
    //! functional, or the maximum-likelihood point of a piecewise-constant Poisson rate.

    use antecedent::Study;
    use antecedent::analysis::events::{
        Arrival, BaselineFeature, DiagnosticStatus, EventError, EventHistory, EventWindow,
        ExcitationChallenge, ExcludedShock, HawkesFitSpec, HawkesParameters,
        MarkPrototype, MarkedArrival, MarkedFitSpec, MarkedHistory, MarkedParameters,
        ReleaseComparisonRequest,
    };
    use antecedent::prelude::ExecutionContext;

    /// Five arrivals one apart on [0, 5), then fifteen a third apart on [5, 10).
    fn stepped_history() -> EventHistory {
        let first = (0..5).map(|i| f64::from(i) + 0.5);
        let second = (0..15).map(|j| 5.0 + (f64::from(j) + 0.5) / 3.0);
        EventHistory {
            catalog: vec!["post".into()],
            time_unit: "hour".into(),
            origin: "origin".into(),
            source: "log".into(),
            empty_origin: 0.0,
            window: EventWindow { start: 0.0, end: 10.0 },
            left: vec![],
            events: first.chain(second).map(|time| Arrival { time, kind: 0 }).collect(),
            gaps: vec![],
        }
    }

    fn stepped_challenge(tolerance: f64) -> ExcitationChallenge {
        ExcitationChallenge {
            history: stepped_history(),
            fit: HawkesFitSpec { decay: vec![0.5], column_cap: 0.9, iterations: 2000 },
            alternative: BaselineFeature { knots: vec![0.0, 5.0], values: vec![0.0, 1.0] },
            source: 0,
            target: 0,
            horizon: 1.0,
            tolerance,
        }
    }

    #[test]
    fn each_new_program_runs_under_its_own_unit() {
        let ctx = ExecutionContext::for_tests(0);
        let bound = |view: antecedent::planner::PlanView, route: &str, unit: &str| {
            assert_eq!(view.route().as_str(), route);
            let decision = view.unit_support().expect("the route is bound to a unit");
            assert_eq!(decision.unit(), unit);
        };
        let history = MarkedHistory {
            time_unit: "hour".into(),
            origin: "origin".into(),
            source: "log".into(),
            empty_origin: 0.0,
            window: EventWindow { start: 0.0, end: 1.0 },
            left: vec![],
            events: vec![MarkedArrival { time: 0.5, prototype: 0 }],
            prototypes: vec![MarkPrototype { source: vec![1.0], target: vec![1.0], mass: 1.0 }],
        };
        let parameters =
            MarkedParameters { baseline: vec![1.0], excitation: vec![0.2], decay: vec![1.0] };
        bound(
            Study::prepare_marked_likelihood(history, parameters, &ctx).unwrap().plan_view(),
            "MarkedEventProcess",
            "forecast.marked_event_process",
        );
        bound(
            Study::prepare_excitation_challenge(stepped_challenge(0.05), &ctx).unwrap().plan_view(),
            "HawkesExcitation",
            "forecast.hawkes_excitation",
        );
        let shock = ExcludedShock {
            history: EventHistory {
                catalog: vec!["release".into(), "activity".into()],
                ..stepped_history()
            },
            feature: BaselineFeature { knots: vec![0.0, 5.0], values: vec![0.0, 1.0] },
            source: 0,
            target: 1,
            horizon: 1.0,
            instrument: "launch_window".into(),
        };
        bound(
            Study::prepare_shock_query(shock, &ctx).unwrap().plan_view(),
            "HawkesParameterBridge",
            "forecast.hawkes_parameter_bridge",
        );
    }

    fn one_mark(events: Vec<MarkedArrival>) -> MarkedHistory {
        MarkedHistory {
            time_unit: "hour".into(),
            origin: "origin".into(),
            source: "log".into(),
            empty_origin: 0.0,
            window: EventWindow { start: 0.0, end: 1.0 },
            left: vec![],
            events,
            prototypes: vec![MarkPrototype { source: vec![1.0], target: vec![1.0], mass: 1.0 }],
        }
    }

    #[test]
    fn marked_declarations_outside_the_model_refuse_before_execution() {
        let ctx = ExecutionContext::for_tests(0);
        // A lifetime mass of one is critical: the prototype branching matrix has no positive
        // subinvariance witness.
        let critical =
            MarkedParameters { baseline: vec![1.0], excitation: vec![1.0], decay: vec![1.0] };
        assert!(matches!(
            Study::prepare_marked_likelihood(one_mark(vec![]), critical, &ctx),
            Err(EventError::Unstable)
        ));
        let tied = vec![
            MarkedArrival { time: 0.5, prototype: 0 },
            MarkedArrival { time: 0.5, prototype: 0 },
        ];
        let stable =
            MarkedParameters { baseline: vec![1.0], excitation: vec![0.2], decay: vec![1.0] };
        assert!(matches!(
            Study::prepare_marked_likelihood(one_mark(tied), stable, &ctx),
            Err(EventError::Invalid(_))
        ));
        // The reproduction cap must lie strictly inside (0, 1).
        let open = MarkedFitSpec { decay: vec![1.0], reproduction_cap: 1.0, iterations: 100 };
        assert!(matches!(
            Study::prepare_marked_fit(
                one_mark(vec![MarkedArrival { time: 0.5, prototype: 0 }]),
                open,
                &ctx
            ),
            Err(EventError::Invalid(_))
        ));
    }

    #[test]
    fn excitation_queries_outside_the_kernel_refuse_and_a_withheld_reading_compares_nothing() {
        let ctx = ExecutionContext::for_tests(0);
        let kernel =
            || HawkesParameters { baseline: vec![0.5], branching: vec![0.4], decay: vec![1.0] };
        assert!(matches!(
            Study::prepare_excitation_offspring(kernel(), 1, 1.0, &ctx),
            Err(EventError::Invalid(_))
        ));
        assert!(matches!(
            Study::prepare_excitation_offspring(kernel(), 0, 0.0, &ctx),
            Err(EventError::Invalid(_))
        ));
        // The stepped challenge withholds at tolerance 0.05, so no release is scored.
        let compared = Study::prepare_release_comparison(
            ReleaseComparisonRequest {
                parameters: kernel(),
                challenge: stepped_challenge(0.05),
                earlier: 10.0,
                later: 13.0,
                window_end: 15.0,
            },
            &ctx,
        )
        .unwrap()
        .execute(&ctx)
        .unwrap();
        assert_eq!(compared.reading.status, DiagnosticStatus::Withheld);
        assert!(compared.comparison.is_none());
    }
}
