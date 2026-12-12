#!/usr/bin/env python3
"""Run conformance reference generators in ``--check`` mode.

Exact float documents are compared with ``numpy.isclose(..., rtol=0)`` inside
the generators (not ``dict !=``). ``generate_frontdoor.py`` compares the
committed CSV columns the same way. None of these rerun a Monte Carlo study.

    python3 scripts/check_conformance_references.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from _repo import REPO_ROOT

GENERATORS = (
    "assurance/verification/conformance/response/joint_panel/reference.py",
    "assurance/verification/conformance/estimate/rd_sharp/reference.py",
    "assurance/verification/conformance/estimate/cpdag_ate_envelope/reference.py",
    "assurance/verification/conformance/estimate/pag_ate_envelope_identified/reference.py",
    "assurance/verification/conformance/estimate/path_specific_edge_gformula/reference.py",
    "assurance/verification/conformance/gcm/sparse_feedback_equilibrium/reference.py",
    "assurance/verification/conformance/gcm/external_mechanism_feedback/reference.py",
    "assurance/verification/conformance/estimate/interacted_did_unbalanced_panel/reference.py",
    "assurance/verification/conformance/transport/typed_mechanism_shift/reference.py",
    "assurance/verification/conformance/graph/latent_projection/reference.py",
    "assurance/verification/conformance/identify/efficient_adjustment/reference.py",
    "assurance/verification/conformance/identify/id_hedge/reference.py",
    "assurance/verification/conformance/design/decision_margin_interval/reference.py",
    "assurance/verification/conformance/composition/transported_composition/reference.py",
    "assurance/verification/conformance/response/horizon_one_transport/reference.py",
    "assurance/verification/conformance/gcm/ou_trajectory_likelihood/reference.py",
    "assurance/verification/conformance/gcm/nonlinear_sde_ensemble/reference.py",
    "assurance/verification/conformance/estimate/temporal_class_envelope/identified_pag_reference.py",
    "assurance/verification/conformance/validate/mnar_sensitivity/reference.py",
    "assurance/verification/conformance/design/adaptive_policy_search/reference.py",
    "assurance/verification/conformance/bayesian/posterior_moments/generate.py",
    "assurance/verification/conformance/bayesian/predictive_checks/reference.py",
    "assurance/verification/conformance/validate/conformal_intervals/reference.py",
    "assurance/verification/conformance/composition/aggregate_observation/reference.py",
    "assurance/verification/conformance/composition/provider_composition/reference.py",
    "assurance/verification/conformance/composition/provider_composition_interval/reference.py",
    "assurance/verification/conformance/composition/provider_law_verification/reference.py",
    "assurance/verification/conformance/estimate/noisy_estimators/generate_frontdoor.py",
    "assurance/verification/conformance/composition/release_boundary/reference.py",
    "assurance/verification/conformance/composition/rollout/reference.py",
    "assurance/verification/conformance/composition/source_projection/reference.py",
    "assurance/verification/conformance/estimate/frontdoor_functional/reference.py",
    "assurance/verification/conformance/estimate/cross_world_dag_validation/reference.py",
    "assurance/verification/conformance/estimate/cross_world_class_truth/reference.py",
    "assurance/verification/conformance/recalculation/bayesian_retention/reference.py",
    "assurance/verification/conformance/recalculation/checked_static_design/reference.py",
    "assurance/verification/conformance/recalculation/design_ar/reference.py",
    "assurance/verification/conformance/recalculation/temporal_history/reference.py",
    "assurance/verification/conformance/response/temporal_confounded_pulse/reference.py",
    "assurance/verification/conformance/transport/nested_fisher/reference.py",
    "assurance/verification/conformance/transport/quadratic_dose/reference.py",
    "assurance/verification/conformance/attribution/anomaly_root_cause/reference.py",
    "assurance/verification/conformance/attribution/arrow_strength/reference.py",
    "assurance/verification/conformance/attribution/distribution_change_grid/reference.py",
    "assurance/verification/conformance/attribution/mechanism_unit_change/reference.py",
    "assurance/verification/conformance/attribution/path_allocation/reference.py",
    "assurance/verification/conformance/bayesian/graph_effect_envelope/reference.py",
    "assurance/verification/conformance/bayesian/prior_bank_ess/reference.py",
    "assurance/verification/conformance/bayesian/prior_bank_power_mixture/reference.py",
    "assurance/verification/conformance/bayesian/prior_bank_weighted_target/reference.py",
    "assurance/verification/conformance/bayesian/prior_conjugate_moment_match/reference.py",
    "assurance/verification/conformance/bayesian/conjugate_count_posteriors/reference.py",
    "assurance/verification/conformance/estimate/bayesian_structural_transport/reference.py",
    "assurance/verification/conformance/validate/riesz_sensitivity/reference.py",
    "assurance/verification/conformance/attribution/distribution_change_y_shift/reference.py",
    "assurance/verification/conformance/attribution/structure_change_grid/reference.py",
    "assurance/verification/conformance/bayesian/conjugate_gaussian/reference.py",
    "assurance/verification/conformance/context/prediction_smoke/reference.py",
    "assurance/verification/conformance/estimate/aipw/reference.py",
    "assurance/verification/conformance/estimate/distance_matching/reference.py",
    "assurance/verification/conformance/estimate/efficient_backdoor/reference.py",
    "assurance/verification/conformance/estimate/frontdoor/reference.py",
    "assurance/verification/conformance/estimate/glm_adjustment/reference.py",
    "assurance/verification/conformance/estimate/iv_2sls/reference.py",
    "assurance/verification/conformance/estimate/propensity_ipw/reference.py",
    "assurance/verification/conformance/gcm/do_sampling_grid/reference.py",
    "assurance/verification/conformance/gcm/do_sampling_weighting/reference.py",
    "assurance/verification/conformance/gcm/gcm_fit_intervene/reference.py",
    "assurance/verification/conformance/population_time/effect_constancy_consumers/reference.py",
    "assurance/verification/conformance/response/intervention_response/reference.py",
    "assurance/verification/conformance/response/observation_primitives/reference.py",
    "assurance/verification/conformance/response/staged_derivatives/reference.py",
    "assurance/verification/conformance/response/temporal_dose_horizon/reference.py",
    "assurance/verification/conformance/response/temporal_observation/reference.py",
    "assurance/verification/conformance/response/trial_transport/reference.py",
    "assurance/verification/conformance/response/two_point_curve_average_effect/reference.py",
    "assurance/verification/conformance/bayesian/conditional_effect/reference.py",
    "assurance/verification/conformance/context/conditional_effect/reference.py",
    "assurance/verification/conformance/bayesian/shared_functional_ate/reference.py",
    "assurance/verification/conformance/bayesian/temporal_mediation/reference.py",
    "assurance/verification/conformance/estimate/staged_static_kinds/reference.py",
    "assurance/verification/conformance/estimate/staged_transport/reference.py",
    "assurance/verification/conformance/estimate/functional_validation/reference.py",
    "assurance/verification/conformance/context/path_specific_natural/reference.py",
    "assurance/verification/conformance/estimate/bayesian_interference/reference.py",
    "assurance/verification/conformance/estimate/bayesian_robust_ate/reference.py",
    "assurance/verification/conformance/estimate/bayesian_iv/reference.py",
    "assurance/verification/conformance/estimate/bayesian_rd/reference.py",
    "assurance/verification/conformance/bayesian/laplace_glm/reference.py",
    "assurance/verification/conformance/bayesian/temporal_pulse/reference.py",
    "assurance/verification/conformance/bayesian/temporal_sustained/reference.py",
    "assurance/verification/conformance/estimate/temporal_conditional/reference.py",
    "assurance/verification/conformance/estimate/temporal_cross_world/reference.py",
    "assurance/verification/conformance/estimate/temporal_derivative/reference.py",
    "assurance/verification/conformance/estimate/admg_frontdoor_distribution/reference.py",
    "assurance/verification/conformance/estimate/admg_frontdoor_functional/reference.py",
    "assurance/verification/conformance/estimate/bayesian_trial_transport/reference.py",
    "assurance/verification/conformance/estimate/nested_counterfactual/reference.py",
    "assurance/verification/conformance/estimate/temporal_class_mediation_truth/reference.py",
    "assurance/verification/conformance/gcm/nested_temporal_counterfactual/reference.py",
    "assurance/verification/conformance/bayesian/known_truth_mixtures/reference.py",
    "assurance/verification/conformance/bayesian/temporal_class_envelope/reference.py",
    "assurance/verification/conformance/estimate/temporal_class_envelope/reference.py",
    "assurance/verification/conformance/estimate/temporal_class_response_truth/reference.py",
    "assurance/verification/conformance/estimate/temporal_class_posterior_response_truth/reference.py",
    "assurance/verification/conformance/identify/numeric_identification_cases/reference.py",
    "assurance/verification/conformance/estimate/staged_attribution/reference.py",
    "assurance/verification/conformance/estimate/attribution_refuter_states/reference.py",
    "assurance/verification/conformance/estimate/class_attribution_truth/reference.py",
    "assurance/verification/conformance/estimate/class_attribution_refuter_states/reference.py",
    "assurance/verification/conformance/estimate/temporal_adjustment/reference.py",
    "assurance/verification/conformance/estimate/learner_ate/reference.py",
    "assurance/verification/conformance/bayesian/response_surfaces/reference.py",
    "assurance/verification/conformance/bayesian/temporal_observed_response/reference.py",
    "assurance/verification/conformance/bayesian/temporal_prior_transfer/reference.py",
    "assurance/verification/conformance/gcm/lgssm/reference.py",
    "assurance/verification/conformance/gcm/gaussian_process/reference.py",
    "assurance/verification/conformance/state/rolling_mechanism_diagnostics/reference.py",
    "assurance/verification/conformance/graph/pag_mag_completion/reference.py",
    "assurance/verification/conformance/identify/idc/reference.py",
    "assurance/verification/conformance/estimate/interventional_distribution/reference.py",
    "assurance/verification/conformance/response/randomized_interference/reference.py",
    "assurance/verification/conformance/design/candidate_ranking/reference.py",
    "assurance/verification/conformance/state/nowcast_kalman/reference.py",
    "assurance/verification/conformance/composition/law_reconciliation/reference.py",
    "assurance/verification/conformance/design/declared_law_decision/reference.py",
)


def python_executable() -> str:
    venv = REPO_ROOT / "python" / ".venv" / "bin" / "python"
    if venv.is_file():
        return str(venv)
    return sys.executable


def has_inline_environment(path: Path) -> bool:
    """A PEP 723 header means the generator declares (and locks) its own environment."""
    with path.open(encoding="utf-8") as handle:
        return any(line.strip() == "# /// script" for _, line in zip(range(40), handle, strict=False))


def main() -> int:
    executable = python_executable()
    failed = False
    for rel in GENERATORS:
        path = REPO_ROOT / rel
        if has_inline_environment(path):
            command = ["uv", "run", "--script", str(path), "--check"]
        else:
            command = [executable, str(path), "--check"]
        print(" ".join(command))
        result = subprocess.run(command, cwd=REPO_ROOT, check=False)
        if result.returncode != 0:
            failed = True
    if failed:
        print("conformance reference check FAILED", file=sys.stderr)
        return 1
    print("conformance reference check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
