#!/usr/bin/env bash
set -euo pipefail

# Fast local regression gate.
#
# Expensive scientific recovery and sampler-validation tests remain part of
# the authoritative complete suite, among them the small evidence fit of the
# products of the new preparation, which takes over two minutes:
#
#     pytest -q

python -m pytest -q \
    --ignore=tests/test_background_gradient_recovery.py \
    --ignore=tests/test_multi_observation_recovery.py \
    --ignore=tests/test_multi_observation_dynesty.py \
    --ignore=tests/test_sersic_point_source_recovery.py \
    --ignore=tests/test_bulge_disk_recovery.py \
    --ignore=tests/test_boxy_sersic_recovery.py \
    --ignore=tests/test_core_sersic_recovery.py \
    --ignore=tests/test_bulge_broken_disk_recovery.py \
    --ignore=tests/test_bulge_disk_bar_recovery.py \
    --ignore=tests/test_bulge_disk_ring_recovery.py \
    --ignore=tests/test_bulge_disk_spiral_recovery.py \
    --ignore=tests/test_empirical_psf_builder_benchmark.py \
    --ignore=tests/test_noise_model_workflow.py \
    --ignore=tests/test_preparation_release_truth.py \
    -k "not test_dynesty_generic_fit_runs \
        and not test_gaussian_mixture_reference_is_valid \
        and not test_normal_marginal_prior_is_preserved \
        and not test_nautilus_runs_with_two_processes \
        and not test_marginalized_evidence_agrees_with_the_complete_estimator \
        and not test_cusp_on_a_pixel_centre_is_a_smooth_problem \
        and not test_marginal_likelihood_matches_brute_force_integration \
        and not test_the_size_mode_of_a_psf_from_the_stars_follows_the_size_of_each_star \
        and not test_the_scatter_of_the_stars_is_measured_against_a_common_reference \
        and not test_the_smooth_templates_hold_for_a_kolmogorov_psf \
        and not test_the_mean_size_mode_of_a_psf_from_the_stars_holds_little_of_their_scatter \
        and not test_the_modes_rarely_fail_with_the_right_psf \
        and not test_an_evidence_fit_runs_on_the_products_and_signs_its_checkpoint" \
    "$@"
