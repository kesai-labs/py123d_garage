# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The attention statistics: known values on made-up attentions, the hooks on a BEVFormer policy, the JSON lines."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from py123d_garage.policy.base_bev.blocks.self_attention import SelfAttentionBlock
from py123d_garage.policy.base_bev.training_callbacks import (
    FILE_NAME,
    FORMAT,
    AttentionStatisticsCallback,
    attention_statistics,
)
from tests.regression.policy.bevformer.test_bevformer_modern_layers import _policy
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation


def test_uniform_attention_has_no_sink() -> None:
    query = torch.zeros(1, 2, 5, 4)
    key = torch.randn(1, 2, 20, 4)
    kinds = {"first": (torch.arange(20) < 4).expand(1, -1)}
    statistics = attention_statistics(query, key, None, kinds)
    for head in range(2):
        assert statistics["entropy"][head] == pytest.approx(1.0, abs=1e-5)
        assert statistics["sink_ratio"][head] == pytest.approx(1.0, abs=1e-4)
        assert statistics["saturation"][head] == 0.0
        assert statistics["logit_max"][head] == 0.0
        assert statistics["enrichment_first"][head] == pytest.approx(1.0, abs=1e-4)


def test_a_sink_key_shows() -> None:
    key = torch.zeros(1, 1, 50, 8)
    key[0, 0, 7] = 10.0
    query = torch.ones(1, 1, 6, 8)
    kinds = {"sink": (torch.arange(50) == 7).expand(1, -1)}
    statistics = attention_statistics(query, key, None, kinds)
    assert statistics["sink_ratio"][0] == pytest.approx(50.0, rel=1e-3)
    assert statistics["top1pct_mass"][0] == pytest.approx(1.0, rel=1e-3)
    assert statistics["entropy"][0] < 0.01
    assert statistics["saturation"][0] == 1.0
    assert statistics["sink_key"][0] == {"index": 7, "kinds": ["sink"]}
    assert statistics["enrichment_sink"][0] == pytest.approx(50.0, rel=1e-3)
    assert statistics["logit_max"][0] == pytest.approx(80.0 / math.sqrt(8))


def test_the_mask_limits_the_keys() -> None:
    query, key = torch.zeros(1, 1, 2, 4), torch.randn(1, 1, 4, 4)
    mask = torch.tensor([[True, True, False, False], [True, True, False, False]])
    statistics = attention_statistics(query, key, mask, {})
    # Two keys share all attention: each gets half, against a uniform quarter over the four keys.
    assert statistics["sink_ratio"][0] == pytest.approx(1.0, abs=1e-4)
    assert statistics["entropy"][0] == pytest.approx(1.0, abs=1e-5)


def test_a_self_attention_sink_counts_only_the_other_queries() -> None:
    # Every query attends to query 3: the other five see a sink, query 3 itself only its own key.
    tokens = torch.zeros(1, 1, 6, 8)
    tokens[0, 0, 3] = 10.0
    statistics = attention_statistics(torch.ones(1, 1, 6, 8), tokens, None, {}, own_key_apart=True)
    assert statistics["sink_ratio"][0] == pytest.approx(6.0, rel=1e-3)
    assert statistics["sink_key"][0]["index"] == 3
    assert statistics["self_share"][0] == pytest.approx(1.0 / 6.0, rel=1e-3)


def test_queries_keeping_to_themselves_are_no_sink() -> None:
    tokens = 10.0 * torch.eye(6)[None, None]
    statistics = attention_statistics(tokens, tokens, None, {}, own_key_apart=True)
    assert statistics["self_share"][0] == pytest.approx(1.0, abs=1e-3)
    assert statistics["sink_ratio"][0] < 0.01
    uniform = attention_statistics(torch.zeros(1, 1, 6, 6), tokens, None, {}, own_key_apart=True)
    assert uniform["sink_ratio"][0] == pytest.approx(1.0, abs=1e-4)
    assert uniform["self_share"][0] == pytest.approx(1.0 / 6.0, abs=1e-4)


def test_token_groups_split_the_attention_by_who_reads_whom() -> None:
    """Tokens 0-2 read only tokens 3-5, tokens 3-5 read all six evenly."""
    logits = torch.zeros(6, 6)
    logits[:3, :3] = -1e4
    # One-hot keys, so the logits are the queries.
    query = (logits * math.sqrt(6))[None, None]
    key = torch.eye(6)[None, None]
    first = torch.tensor([True, True, True, False, False, False])
    statistics = attention_statistics(query, key, None, {}, token_groups={"first": first, "second": ~first})
    assert statistics["share_first_to_second"][0] == pytest.approx(1.0, abs=1e-4)
    assert statistics["share_first_to_first"][0] == pytest.approx(0.0, abs=1e-4)
    assert statistics["share_second_to_first"][0] == pytest.approx(0.5, abs=1e-4)
    assert statistics["share_second_to_second"][0] == pytest.approx(0.5, abs=1e-4)


def test_the_hooked_queries_and_keys_give_the_attention_output() -> None:
    """The q_norm and k_norm outputs are what the softmax sees: they reproduce the self-attention's output."""
    torch.manual_seed(0)
    layer = SelfAttentionBlock(256, 8, 512, 0.0, 0.0).eval()
    captured: dict[str, Any] = {}
    layer.q_norm.register_forward_hook(lambda _m, _i, out: captured.__setitem__("query", out))
    layer.k_norm.register_forward_hook(lambda _m, _i, out: captured.__setitem__("key", out))
    positioned, values = torch.randn(2, 33, 256), torch.randn(2, 33, 256)
    output = layer._qk_norm_self_attention(positioned, values)  # pyright: ignore[reportPrivateUsage]
    attention = cast(nn.MultiheadAttention, layer.self_attention)
    value = F.linear(values, attention.in_proj_weight[512:], attention.in_proj_bias[512:])
    value = value.view(2, 33, 8, 32).transpose(1, 2)
    weights = (captured["query"] @ captured["key"].transpose(-1, -2) / math.sqrt(32)).softmax(-1)
    rebuilt = attention.out_proj((weights @ value).transpose(1, 2).reshape(2, 33, 256))
    torch.testing.assert_close(rebuilt, output, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("registers", [0, 4])
def test_the_callback_measures_a_policy(tmp_path: Path, registers: int) -> None:
    policy = _policy(num_fusion_registers=registers, num_attention_sink_registers=4)
    frames = torch.randint(0, 256, (1, 3, 128, 128), dtype=torch.uint8)
    callback = AttentionStatisticsCallback(output_dir=tmp_path)
    callback._batch = (_features(frames, 2), _navigation())  # pyright: ignore[reportPrivateUsage]
    trainer = MagicMock(spec=L.Trainer)
    trainer.precision_plugin = SimpleNamespace(train_step_context=contextlib.nullcontext)
    policy.train()
    blocks = callback._measure(policy, cast(Any, trainer))  # pyright: ignore[reportPrivateUsage]
    assert policy.training
    encoder = blocks["encoder_self_attention"]
    assert len(encoder) == len(policy.bev_encoder.fusion_layers)
    assert "decoder_cross_attention" in blocks
    for layer in [*encoder, *blocks["decoder_cross_attention"]]:
        summary = layer["summary"]
        assert 0.0 <= summary["entropy_min_head"] <= 1.0
        assert summary["sink_ratio_max_head"] >= 1.0 - 1e-4
        assert math.isfinite(summary["logit_max"])
        assert summary["activation_ratio"] >= 1.0
        assert 0.0 < summary["channel_share"] <= 1.0
        assert 0.0 < summary["token_share"] <= 1.0
    decoder_self = blocks["decoder_self_attention"]
    assert len(decoder_self) == len(blocks["decoder_cross_attention"])
    for layer in decoder_self:
        assert 0.0 <= layer["summary"]["entropy_min_head"] <= 1.0
        assert 0.0 < layer["summary"]["self_share_mean"] <= 1.0
    summary = encoder[0]["summary"]
    assert ("enrichment_registers_max_head" in summary) == (registers > 0)
    # The attention sinks have their own row.
    assert "enrichment_attention_sinks_max_head" in summary
    assert 0.0 < summary["locality_mean"] < 2.0
    # Two frames: each frame's cells split their attention between the frames and the registers.
    for group in ("current", "past"):
        to_cells = summary[f"share_{group}_to_current_mean"] + summary[f"share_{group}_to_past_mean"]
        assert 0.0 < to_cells <= 1.0 + 1e-4
    assert summary["position_to_content_ratio"] > 0.0
    assert summary["frame_to_content_ratio"] > 0.0
    assert all(not hook for module in policy.modules() for hook in (module._forward_hooks, module._forward_pre_hooks))  # pyright: ignore[reportPrivateUsage]

    callback._append({"type": "epoch", "epoch": 0, "seeds": [{"seed": 0, **blocks}]})  # pyright: ignore[reportPrivateUsage]
    callback._append({"type": "epoch", "epoch": 1, "seeds": [{"seed": 0, **blocks}]})  # pyright: ignore[reportPrivateUsage]
    lines = [json.loads(line) for line in (tmp_path / FILE_NAME).read_text().splitlines()]
    assert lines[0]["format"] == FORMAT
    assert "sink_ratio" in lines[0]["definitions"]
    assert [line["epoch"] for line in lines[1:]] == [0, 1]
    scalars = callback._scalars([{"seed": 0, **blocks}])  # pyright: ignore[reportPrivateUsage]
    assert "attention/encoder_l0/sink_ratio_max_head" in scalars
    assert "attention/decoder_self_l0/self_share_mean" in scalars
    assert "attention/encoder_l0/share_current_to_past_mean" in scalars
    assert "attention/encoder_l0/position_to_content_ratio" in scalars


def test_a_failing_measurement_does_not_stop_training(caplog: pytest.LogCaptureFixture) -> None:
    callback = AttentionStatisticsCallback()
    callback._batch = (None, None)  # pyright: ignore[reportPrivateUsage]
    trainer = MagicMock(spec=L.Trainer, is_global_zero=True, current_epoch=3)
    callback.on_train_epoch_end(trainer, MagicMock(spec=L.LightningModule))
    assert "Attention statistics of epoch 3 failed" in caplog.text
