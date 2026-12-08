# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

import pytest

from py123d_garage.training.gradient_all_reduce import (
    GradientAllReduce,
    choose_gradient_all_reduce,
    nvlink_multicast_supported,
    resolve_gradient_all_reduce,
)


@pytest.mark.parametrize(
    ("nvlink_domain", "expected"),
    [
        (True, GradientAllReduce(symmetric_memory=True, bf16=False)),
        (False, GradientAllReduce(symmetric_memory=False, bf16=True)),
    ],
)
def test_auto_takes_symmetric_memory_inside_an_nvlink_domain_and_bf16_outside(
    nvlink_domain: bool,
    expected: GradientAllReduce,
) -> None:
    assert choose_gradient_all_reduce(None, None, nvlink_domain) == expected


@pytest.mark.parametrize("nvlink_domain", [True, False])
def test_symmetric_memory_turned_off_leaves_bf16_to_the_hardware(nvlink_domain: bool) -> None:
    """Off on NVLink gives the plain fp32 all-reduce, not bf16."""
    expected = GradientAllReduce(symmetric_memory=False, bf16=not nvlink_domain)
    assert choose_gradient_all_reduce(False, None, nvlink_domain) == expected


@pytest.mark.parametrize("nvlink_domain", [True, False])
def test_one_turned_on_turns_the_other_auto_off(nvlink_domain: bool) -> None:
    assert choose_gradient_all_reduce(True, None, nvlink_domain) == GradientAllReduce(symmetric_memory=True, bf16=False)
    assert choose_gradient_all_reduce(None, True, nvlink_domain) == GradientAllReduce(symmetric_memory=False, bf16=True)


@pytest.mark.parametrize("nvlink_domain", [True, False])
def test_both_turned_off_gives_the_plain_fp32_all_reduce(nvlink_domain: bool) -> None:
    assert choose_gradient_all_reduce(False, False, nvlink_domain) == GradientAllReduce(
        symmetric_memory=False,
        bf16=False,
    )


def test_both_turned_on_is_refused() -> None:
    with pytest.raises(AssertionError, match="exclude each other"):
        choose_gradient_all_reduce(True, True, nvlink_domain=True)


def test_one_rank_reduces_nothing() -> None:
    assert resolve_gradient_all_reduce(None, None, num_nodes=1) == GradientAllReduce(symmetric_memory=False, bf16=False)


def test_the_multicast_probe_answers_without_raising() -> None:
    """False on a machine without a CUDA driver, a GPU or NVSwitch; the probe must never raise."""
    assert isinstance(nvlink_multicast_supported(0), bool)
