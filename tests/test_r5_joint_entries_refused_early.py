"""A joint configuration refuses unknown likelihood and sampler entries early.

The joint ``fit.sampler`` was read only when the fit built the sampler, after
every image was prepared, and an unknown entry of the joint
``fit.likelihood`` was refused only through an observation that inherited the
block. Both are refused when the joint configuration is read, by the rules of
the fit of one image, before any observation configuration is loaded.
"""

from __future__ import annotations

import pytest

from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_observation_configs,
)


def _joint(**fit):
    return {
        "observations": {"g": "missing_g.yaml", "r": "missing_r.yaml"},
        "fit": {"models": ["single_sersic"], **fit},
    }


def test_an_unknown_sampler_entry_is_refused_before_any_observation_is_read():
    config = _joint(sampler={"name": "dynesty", "nlive": 50})

    with pytest.raises(ValueError, match="Unsupported configuration entries"):
        resolve_multi_observation_observation_configs(config)


def test_a_sampler_without_a_name_is_validated_as_nautilus():
    config = _joint(sampler={"seed": 3, "mode": "static"})

    with pytest.raises(ValueError, match="does not define a BayMorph mode"):
        resolve_multi_observation_observation_configs(config)


def test_a_sampler_that_is_not_a_mapping_is_refused():
    with pytest.raises(TypeError, match="fit.sampler must be a mapping"):
        resolve_multi_observation_observation_configs(_joint(sampler=["nautilus"]))


def test_an_unknown_joint_likelihood_entry_is_refused():
    config = _joint(
        likelihood={
            "type": "correlated_gaussian",
            "correlation_logdet_fingerprint": "abc",
        }
    )

    with pytest.raises(ValueError, match="fit.likelihood"):
        resolve_multi_observation_observation_configs(config)


def test_a_valid_sampler_reaches_the_observations():
    config = _joint(
        sampler={"name": "dynesty", "seed": 4, "init": {"nlive": 50}},
    )

    # The envelope passes, so the resolver goes on to the observations, whose
    # entries here are not configurations.
    with pytest.raises(TypeError, match="Observation 'g' configuration"):
        resolve_multi_observation_observation_configs(config)
