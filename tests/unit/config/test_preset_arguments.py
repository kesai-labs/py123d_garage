# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""A preset named as module:function(name=value, ...) is called with those keyword arguments, checked first."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from py123d_garage.common.config_help import load_config
from py123d_garage.common.config_help.preset_handling import call_preset, preset_arguments
from py123d_garage.config.presets.training import bevformer as bevformer_training
from py123d_garage.config.presets.training import latent_transfuser as latent_transfuser_training
from py123d_garage.config.schema.training.training_config import TrainingConfig

_FACTORY = "py123d_garage.config.presets.training.bevformer:vit_s"


def test_a_plain_path_has_no_arguments() -> None:
    assert preset_arguments(_FACTORY) == (_FACTORY, {})
    assert preset_arguments(f"{_FACTORY}()") == (_FACTORY, {})


def test_arguments_are_literal_keywords() -> None:
    assert preset_arguments(f"{_FACTORY}(num_views=3, name='a/b', flags=[True, None])") == (
        _FACTORY,
        {"num_views": 3, "name": "a/b", "flags": [True, None]},
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ("(3)", "only name=value"),
        ("(**options)", "only name=value"),
        ("(num_views=print(3))", "not a literal"),
        ("(num_views=3", "not a call"),
    ],
)
def test_other_arguments_are_refused(arguments: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        preset_arguments(f"{_FACTORY}{arguments}")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ("(num_cameras=3)", "unexpected keyword"),
        ("(num_views=3.0)", "is not a"),
        ("(num_views='3')", "is not a"),
    ],
)
def test_arguments_must_fit_the_factory(arguments: str, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        call_preset(f"{_FACTORY}{arguments}")


def test_the_command_line_calls_the_factory_with_its_arguments() -> None:
    config = load_config(TrainingConfig, "train", args=[f"training='{_FACTORY}(num_views=3, num_past_frames=2)'"])
    built = bevformer_training.vit_s(num_views=3, num_past_frames=2)
    assert config.policy_config.bevformer_config is not None
    assert built.policy_config.bevformer_config is not None
    assert config.policy_config.bevformer_config.camera_config == built.policy_config.bevformer_config.camera_config
    assert [source.cache_root for source in config.offline_data_sources] == [
        source.cache_root.replace("${oc.env:PY123D_GARAGE_DATA_ROOT}", "/data") for source in built.offline_data_sources
    ]


@pytest.mark.parametrize(("num_views", "num_past_frames"), [(1, 0), (1, 2), (3, 0), (3, 1)])
@pytest.mark.parametrize(
    ("training_preset", "cache_preset"),
    [
        (bevformer_training.vit_s, bevformer_training.cache),
        (bevformer_training.resnet34, bevformer_training.cache),
        (latent_transfuser_training.resnet34, latent_transfuser_training.cache),
    ],
)
def test_a_camera_setting_reads_its_own_stores(
    training_preset: Callable[..., TrainingConfig],
    cache_preset: Callable[..., TrainingConfig],
    num_views: int,
    num_past_frames: int,
) -> None:
    training = training_preset(num_views=num_views, num_past_frames=num_past_frames)
    cache = cache_preset(num_views=num_views, num_past_frames=num_past_frames)
    training_policy = training.policy_config.bevformer_config or training.policy_config.transfuser_config
    cache_policy = cache.policy_config.bevformer_config or cache.policy_config.transfuser_config
    assert training_policy is not None
    assert cache_policy is not None
    assert training_policy.camera_config == cache_policy.camera_config
    assert [source.cache_root for source in training.offline_data_sources] == [
        source.cache_root for source in cache.offline_data_sources
    ]
    default_roots = {source.cache_root for source in training_preset().offline_data_sources}
    assert default_roots.isdisjoint(source.cache_root for source in training.offline_data_sources)
