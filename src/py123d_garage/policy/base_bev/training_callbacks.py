# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The BEV policies' training callbacks: the speed gain (on the speed token alone and on a consistent faster input) with
the plan's error behind a lead agent, the planning decoder's embeddings and context tokens, the image token scale, and
the attention health statistics of the BEV encoder's self-attention and the planning decoder's cross-attention and
self-attention, measured once per epoch and written to attention_statistics.jsonl in the run dir, with headline scalars
in W&B.

The measures follow the known failure modes of softmax attention: attention sinks with massive activations (Xiao et
al. 2023, "Efficient Streaming Language Models with Attention Sinks"; Sun et al. 2024, "Massive Activations in Large
Language Models"), growing attention logits (Dehghani et al. 2023, "Scaling Vision Transformers to 22 Billion
Parameters"; Wortsman et al. 2023, "Small-scale proxies for large-scale Transformer training instabilities") and
attention entropy collapse (Zhai et al. 2023, "Stabilizing Transformer Training by Preventing Attention Entropy
Collapse").
"""

from __future__ import annotations

import functools
import json
import logging
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import jaxtyping as jt
import lightning as L
import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from py123d.datatypes import DefaultBoxDetectionLabel
from py123d.geometry import PoseSE2Index
from timm.layers.norm import LayerNorm2d
from torch import nn
from typing_extensions import override

from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.api.training_module import SeededTrainingModule, TrainingBatch
from py123d_garage.common.kernelizable import native_functions
from py123d_garage.policy.base_bev.bev_encoder import AttentionLayout
from py123d_garage.policy.base_bev.blocks.self_attention import SelfAttentionBlock
from py123d_garage.policy.base_bev.blocks.transformer_decoder_layer import CrossAttentionDecoderLayer
from py123d_garage.policy.base_bev.camera_rotate_shift import moved_navigation
from py123d_garage.policy.base_bev.features import BevCameraGeometryFeatures, BevFeatures
from py123d_garage.policy.base_bev.labels import BevLabels
from py123d_garage.policy.base_bev.planning_decoder.flow_planning_decoder import (
    AdaptiveNormDecoderLayer,
    AdaptiveNormTransformerDecoder,
)
from py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder import PlanningContextEncoder

if TYPE_CHECKING:
    from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
    from py123d_garage.policy.base_bev.base_bev_policy import BaseBevPolicy
    from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import CenterNetLabels

logger = logging.getLogger(__name__)

FORMAT = "attention_statistics/1"
FILE_NAME = "attention_statistics.jsonl"

# Batch rows measured; the encoder's attention over about 2000 tokens has 4 M weights per head and row.
_MAX_ROWS = 2
# A weight above this counts as a saturated softmax.
_SATURATED_WEIGHT = 0.9

DEFINITIONS: dict[str, str] = {
    "about": (
        "One line per epoch after this header. Measured at the end of the epoch, in eval mode on the same rows of the "
        f"run's first batch every epoch (first {_MAX_ROWS} rows of seed 0's share), so a change between epochs comes "
        "from training, not from the data. A resumed run appends: take the last line of an epoch. Each attention block "
        "lists per layer 'heads' (one value per head) and 'summary' (the worst head or the mean, as named). The flow "
        "decoder runs its attentions once per integration step: the last step is measured, the cross-attention over "
        "all noise draws, the self-attention on single draws."
    ),
    "encoder_self_attention": (
        "The BEV encoder's self-attention blocks (BEVFormer): every frame's BEV cells (oldest frame first) and the "
        "registers attend to all of them."
    ),
    "decoder_cross_attention": (
        "Planning decoder layers' cross-attention: the planner queries attend to the BEV planning grid tokens, then the "
        "fusion registers, then the status tokens (speed, ego history, target points)."
    ),
    "decoder_self_attention": (
        "Planning decoder layers' self-attention among the planner queries, for two or more queries. A query attending "
        "to itself is no sink, so sink_ratio, top1pct_mass and sink_key count only the attention a key receives from "
        "the other queries; with few queries read sink_ratio against their number, its upper bound."
    ),
    "self_share": (
        "Self-attention only: mean weight a query puts on itself. 1 / queries is uniform; toward 1 the head is idle, "
        "every query keeping to itself."
    ),
    "entropy": (
        "Mean over queries of the weights' entropy divided by log(keys the query may attend to). 1 is uniform attention "
        "(a head that ignores its keys), 0 is all weight on one key. Collapse: the worst head falling toward 0 over "
        "epochs while the loss gets noisy (Zhai et al. 2023)."
    ),
    "saturation": (
        f"Share of queries whose largest weight is above {_SATURATED_WEIGHT}. Rising toward 1 with the logits means "
        "saturated softmaxes, whose gradients vanish."
    ),
    "sink_ratio": (
        "The largest share of all attention one key receives, times the number of keys. 1 is attention spread evenly "
        "over the keys; a sink is one key taking a large share: tens or more. Read with sink_key and the enrichments: "
        "a sink on registers is what registers are for, a sink on BEV cells (often cells no camera sees) is undesired."
    ),
    "top1pct_mass": (
        "Share of all attention landing on the 1 % most attended keys (at least one key). 0.01 is uniform; above 0.5 "
        "means a few keys absorb most attention."
    ),
    "sink_key": "Index and kind of the most attended key of each head, on the first measured row.",
    "logit_max": (
        "Largest attention logit q.k / sqrt(head dim) among the allowed pairs. A softmax saturates from about 10 to 20; "
        "steady growth over epochs is the logit growth instability (Dehghani et al. 2023, Wortsman et al. 2023). Layers "
        "with QK-norm (the planner, the fusion layers) bound it through the norm weights."
    ),
    "logit_rms": "Root mean square of the allowed logits; growth with logit_max means all logits scale up.",
    "query_norm": "Mean L2 norm of a head's queries as the softmax sees them (after the QK-norm where there is one).",
    "key_norm": "Mean L2 norm of a head's keys as the softmax sees them. Unbounded growth of either drives logit growth.",
    "enrichment": (
        "Per kind of key: its share of the received attention divided by its share of the keys. 1 is proportional, "
        "above 1 attracts attention. Encoder kinds: past_frames, registers. Decoder kinds: bev, registers, status."
    ),
    "locality": (
        "Encoder, BEV queries to BEV keys: the attention weighted distance between the query's cell and the key's cell, "
        "divided by the mean distance to all cells. 1 is no locality, toward 0 is local."
    ),
    "share": (
        "Encoder, share_<a>_to_<b>: the attention weight the BEV cells of frame group a (current: the newest frame, "
        "past: the earlier ones) put on the cells of group b, mean over a's cells. A group's two shares and its weight "
        "on the registers sum to 1. Even attention gives each group its share of the keys; share_current_to_past near "
        "0 means the current frame does not read the past one."
    ),
    "position_to_content_ratio": (
        "Encoder, in a layer's summary: root mean square of the cell and frame embedding added to the BEV tokens' "
        "queries and keys, divided by that of the normalized tokens it is added to. How much position counts against "
        "content in who attends to whom: well below 1 the embedding barely matters, above 1 it dominates. "
        "frame_to_content_ratio is the same for the difference between the newest and the oldest frame's embedding "
        "of one cell, what tells the frames apart."
    ),
    "activation_ratio": (
        "Largest absolute activation of the token stream divided by its median absolute activation: the encoder layer's "
        "output tokens, the decoder's residual stream entering the layer. Massive activations, 100 or more, mark sink "
        "tokens (Sun et al. 2024); tens are common."
    ),
    "channel_share": (
        "Largest channel's share of the same token stream's squared norm, summed over the tokens. An even spread is "
        "1 / channels. One channel holding a large share with a flat token_share is an offset shared by all tokens, "
        "which shifts every key alike."
    ),
    "token_share": (
        "Largest token's share of the same token stream's squared norm, summed over the channels. An even spread is "
        "1 / tokens. One token holding a large share is a high-norm token, the usual attention sink; read with "
        "sink_key."
    ),
    "wandb": (
        "W&B scalars attention/<block>_l<layer>/<name>: the summary values, over the seeds the worst (largest, or "
        "smallest for entropy_min_head); share_current_to_past_mean and the two content ratios as the seeds' mean."
    ),
}


def _rounded(value: float) -> float | None:
    """
    A float at 4 significant digits for the JSON lines; None for a non-finite value.

    Args:
        value: the value

    Returns:
        the rounded value, or None
    """
    return float(f"{value:.4g}") if math.isfinite(value) else None


def attention_statistics(
    query: torch.Tensor,
    key: torch.Tensor,
    mask: torch.Tensor | None,
    key_kinds: dict[str, torch.Tensor],
    distances: torch.Tensor | None = None,
    own_key_apart: bool = False,
    token_groups: dict[str, torch.Tensor] | None = None,
) -> dict[str, list[Any]]:
    """
    The statistics of one attention, per head.

    Args:
        query: the queries as the softmax sees them, (batch, heads, queries, head dim)
        key: the keys as the softmax sees them, (batch, heads, keys, head dim)
        mask: True where a query may attend to a key, (queries, keys); None allows all
        key_kinds: per kind of key, which keys of each row are of that kind, (batch, keys)
        distances: per query and key, the distance between their cells, NaN where either is not a cell, (queries, keys);
            None skips the locality
        own_key_apart: for a self-attention whose key i is query i: the weight a query puts on itself is reported as
            self_share and left out of what the keys receive
        token_groups: for a self-attention whose key i is query i: per group, which tokens are in it, (tokens,); the
            weight each group's queries put on each group's keys is reported as share_<group>_to_<group>

    Returns:
        per statistic, one value per head
    """
    query = query[:_MAX_ROWS].float()
    key = key[:_MAX_ROWS].float()
    batch, heads, num_queries, head_dim = query.shape
    num_keys = key.shape[2]
    allowed = mask.to(query.device) if mask is not None else query.new_ones(num_queries, num_keys, dtype=torch.bool)
    valid_queries = allowed.any(-1)
    attended_keys = allowed.any(0)
    num_attended_keys = int(attended_keys.sum())
    num_allowed = allowed.sum(-1).float()
    log_allowed = num_allowed.clamp(min=2).log()
    top_count = max(1, math.ceil(0.01 * num_attended_keys))
    kinds = {name: kind[:batch].to(query.device) & attended_keys for name, kind in key_kinds.items()}
    kind_fractions = {name: kind.sum(-1).float() / num_attended_keys for name, kind in kinds.items()}
    # Per query and key whether both are cells, their distance, and per query the mean distance to all cells.
    locality: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if distances is not None:
        distances = distances.to(query.device)
        cell_pairs = distances.isfinite() & allowed
        cell_distances = torch.where(cell_pairs, distances, 0.0)
        uniform = cell_distances.sum(-1) / cell_pairs.sum(-1).clamp(min=1)
        locality = (cell_pairs, cell_distances, uniform, cell_pairs.any(-1) & (uniform > 0))
    statistics: dict[str, list[Any]] = {
        name: []
        for name in (
            "entropy",
            "saturation",
            "sink_ratio",
            "top1pct_mass",
            "sink_key",
            "logit_max",
            "logit_rms",
            "query_norm",
            "key_norm",
            *(f"enrichment_{name}" for name in kinds),
            *(["locality"] if distances is not None else []),
            *(["self_share"] if own_key_apart else []),
            *(f"share_{source}_to_{target}" for source in token_groups or {} for target in token_groups or {}),
        )
    }
    groups = {name: group.to(query.device) for name, group in (token_groups or {}).items()}
    for head in range(heads):
        head_query, head_key = query[:, head], key[:, head]
        logits = head_query @ head_key.transpose(-1, -2) / math.sqrt(head_dim)
        weights = logits.masked_fill(~allowed, float("-inf")).softmax(-1)
        weights = torch.where(valid_queries[:, None], weights, 0.0)
        entropy = -(weights * weights.clamp(min=1e-30).log()).sum(-1) / log_allowed
        if own_key_apart:
            own = torch.eye(num_queries, dtype=torch.bool, device=weights.device)
            statistics["self_share"].append(weights[:, own][:, valid_queries].mean().item())
            # Each key's mean over the other queries, so uniform attention still gives every key 1 / keys.
            others = max(int(valid_queries.sum()) - 1, 1)
            received = weights.masked_fill(own, 0.0)[:, valid_queries].sum(1) / others
        else:
            received = weights[:, valid_queries].mean(1)
        statistics["entropy"].append(entropy[:, valid_queries & (num_allowed > 1)].mean().item())
        statistics["saturation"].append((weights.amax(-1)[:, valid_queries] > _SATURATED_WEIGHT).float().mean().item())
        statistics["sink_ratio"].append((received.amax(-1) * num_attended_keys).mean().item())
        statistics["top1pct_mass"].append(received.topk(top_count, dim=-1).values.sum(-1).mean().item())
        sink = int(received[0].argmax())
        sink_kinds = [name for name, kind in kinds.items() if bool(kind[0, sink])]
        statistics["sink_key"].append({"index": sink, "kinds": sink_kinds})
        allowed_logits = logits[:, allowed]
        statistics["logit_max"].append(allowed_logits.max().item())
        statistics["logit_rms"].append(allowed_logits.square().mean().sqrt().item())
        statistics["query_norm"].append(head_query.square().sum(-1).sqrt().mean().item())
        statistics["key_norm"].append(head_key.square().sum(-1).sqrt().mean().item())
        for name, kind in kinds.items():
            share = (received * kind).sum(-1)
            present = kind_fractions[name] > 0
            enrichment = (share[present] / kind_fractions[name][present]).mean().item() if present.any() else math.nan
            statistics[f"enrichment_{name}"].append(enrichment)
        if locality is not None:
            cell_pairs, cell_distances, uniform, local_queries = locality
            on_cells = weights * cell_pairs
            read = (on_cells * cell_distances).sum(-1) / on_cells.sum(-1).clamp(min=1e-30)
            statistics["locality"].append((read / uniform.clamp(min=1e-30))[:, local_queries].mean().item())
        for source, source_tokens in groups.items():
            for target, target_tokens in groups.items():
                share = weights[:, source_tokens][:, :, target_tokens].sum(-1).mean().item()
                statistics[f"share_{source}_to_{target}"].append(share)
    return statistics


def _summary(statistics: dict[str, list[Any]]) -> dict[str, float]:
    """
    The headline values of one attention's per-head statistics.

    Args:
        statistics: per statistic, one value per head

    Returns:
        the worst head or the mean, as each name says
    """
    summary: dict[str, float] = {
        "entropy_min_head": min(statistics["entropy"]),
        "entropy_mean": sum(statistics["entropy"]) / len(statistics["entropy"]),
        "saturation_max_head": max(statistics["saturation"]),
        "sink_ratio_max_head": max(statistics["sink_ratio"]),
        "top1pct_mass_max_head": max(statistics["top1pct_mass"]),
        "logit_max": max(statistics["logit_max"]),
        "logit_rms_max_head": max(statistics["logit_rms"]),
        "query_norm_max_head": max(statistics["query_norm"]),
        "key_norm_max_head": max(statistics["key_norm"]),
    }
    for name, values in statistics.items():
        if name.startswith("enrichment_"):
            finite = [value for value in values if math.isfinite(value)]
            if finite:
                summary[f"{name}_max_head"] = max(finite)
    if "self_share" in statistics:
        summary["self_share_mean"] = sum(statistics["self_share"]) / len(statistics["self_share"])
        summary["self_share_max_head"] = max(statistics["self_share"])
    if "locality" in statistics:
        summary["locality_mean"] = sum(statistics["locality"]) / len(statistics["locality"])
    for name, values in statistics.items():
        if name.startswith("share_"):
            summary[f"{name}_mean"] = sum(values) / len(values)
    return summary


def _activation_ratio(tokens: torch.Tensor) -> float:
    """
    Largest over median absolute activation of a token stream.

    Args:
        tokens: the activations

    Returns:
        the ratio
    """
    magnitudes = tokens[:_MAX_ROWS].detach().float().abs().flatten()
    return (magnitudes.max() / magnitudes.median().clamp(min=1e-12)).item()


def _norm_shares(tokens: torch.Tensor, channel_dim: int = -1) -> tuple[float, float]:
    """
    Largest channel's and largest token's share of a token stream's squared norm, per batch row, averaged over the
    rows.

    Args:
        tokens: the activations, batch first
        channel_dim: the channel dimension; every other dimension after the batch counts as tokens

    Returns:
        the channel share and the token share
    """
    energy = tokens[:_MAX_ROWS].detach().float().square().movedim(channel_dim, -1).flatten(1, -2)
    total = energy.sum((1, 2)).clamp(min=1e-12)
    channel_share = (energy.sum(1).amax(-1) / total).mean().item()
    token_share = (energy.sum(2).amax(-1) / total).mean().item()
    return channel_share, token_share


def _store(record: dict[str, Any], name: str, transform: Callable[[Any], Any] | None = None) -> Callable[..., None]:
    """
    A forward hook that stores the module's output in record under name, the last call's output on repeated calls.

    Args:
        record: the captured tensors, filled in place
        name: the key
        transform: applied to the output before storing; None stores it detached

    Returns:
        the hook
    """

    def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        del module, inputs
        record[name] = transform(output) if transform is not None else output.detach()

    return hook


def _cell_distances(
    frames: int,
    grid: tuple[int, int],
    num_registers: int,
) -> torch.Tensor:
    """
    The distance in cells between the cells of every pair of encoder tokens, NaN where either is a register.

    Args:
        frames: camera frames, one BEV grid each
        grid: rows and columns of a BEV grid
        num_registers: register tokens after the grids

    Returns:
        the distances, (tokens, tokens)
    """
    rows, columns = grid
    cell_y, cell_x = torch.meshgrid(
        torch.arange(rows, dtype=torch.float32),
        torch.arange(columns, dtype=torch.float32),
        indexing="ij",
    )
    cells = torch.stack([cell_x.flatten(), cell_y.flatten()], -1).repeat(frames, 1)
    positions = torch.cat([cells, torch.full((num_registers, 2), math.nan)])
    return torch.cdist(positions, positions)


class AttentionStatisticsCallback(L.Callback):
    """
    Measures every seed's attention health once per epoch (see DEFINITIONS) and writes it to attention_statistics.jsonl
    in the run dir, with headline scalars in W&B.

    Forward hooks on the modules each attention calls capture its queries and keys, during one eval-mode forward
    without gradients on the uncompiled policy, with the fused kernels off so the native code runs; the hooks go
    before training resumes. Policies without encoder self-attention blocks or planning decoder layers write nothing.
    """

    def __init__(self, output_dir: Path | None = None) -> None:
        """
        Initializes the callback.

        Args:
            output_dir: where attention_statistics.jsonl goes; None for the run dir
        """
        self._output_dir = output_dir
        self._batch: tuple[Any, Any] | None = None

    @override
    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: TrainingBatch,
        batch_idx: int,
    ) -> None:
        """Keep the first rows of seed 0's share of the first loaded batch for the whole run."""
        del outputs, batch_idx
        if self._batch is None and trainer.is_global_zero:
            seed_rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            rows = slice(seed_rows.start, seed_rows.start + _MAX_ROWS)
            self._batch = (
                batch.features.apply(lambda tensor: tensor[rows].clone()),
                batch.navigation.apply(lambda tensor: tensor[rows].clone()),
            )

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Measure every seed, append the epoch's line and log the headline scalars; a failure only warns."""
        if self._batch is None or not trainer.is_global_zero:
            return
        try:
            self._record_epoch(trainer, pl_module)
        except Exception:
            logger.warning(
                f"Attention statistics of epoch {trainer.current_epoch} failed; training goes on",
                exc_info=True,
            )

    def _record_epoch(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """
        Measure every seed, append the epoch's line and log the headline scalars.

        Args:
            trainer: the trainer
            pl_module: the training module
        """
        module = cast(SeededTrainingModule, pl_module)
        seeds: list[dict[str, Any]] = []
        for seed, policy_module in enumerate(module.policies):
            policy = cast(nn.Module, getattr(policy_module, "_orig_mod", policy_module))
            measured = self._measure(policy, trainer)
            if measured:
                seeds.append({"seed": seed, **measured})
        if not seeds:
            return
        learning_rate = None
        if trainer.optimizers:
            learning_rate = _rounded(float(trainer.optimizers[0].param_groups[0]["lr"]))
        line: dict[str, Any] = {
            "type": "epoch",
            "epoch": trainer.current_epoch,
            "global_step": trainer.global_step,
            "learning_rate": learning_rate,
            "seeds": seeds,
        }
        self._append(line)
        pl_module.log_dict(self._scalars(seeds), on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]

    def _measure(self, policy: nn.Module, trainer: L.Trainer) -> dict[str, Any]:
        """
        Run one forward of a seed's policy with the hooks on and turn the captures into statistics.

        Args:
            policy: the seed's uncompiled policy
            trainer: the trainer, for its precision context

        Returns:
            the seed's blocks, empty without measured attentions
        """
        assert self._batch is not None
        features, navigation = self._batch
        layout = cast("BaseBevPolicy[Any, Any, Any]", policy).self_attention_layout()
        encoder_blocks = (
            [block for block in policy.modules() if isinstance(block, SelfAttentionBlock)] if layout is not None else []
        )
        planner = cast("BaseBevPolicy[Any, Any, Any]", policy).planning_decoder_modules()
        decoder_layers = [layer for layer in planner if isinstance(layer, CrossAttentionDecoderLayer)]
        if not encoder_blocks and not decoder_layers:
            return {}
        record: dict[str, Any] = {}
        handles = self._hooks(policy, encoder_blocks, decoder_layers, record)
        policy.eval()
        try:
            with torch.no_grad(), native_functions(), trainer.precision_plugin.train_step_context():
                cast("BaseBevPolicy[Any, Any, Any]", policy).forward(features, navigation)
        finally:
            for handle in handles:
                handle.remove()
            policy.train()
        blocks: dict[str, Any] = {}
        if layout is not None and encoder_blocks:
            blocks["encoder_self_attention"] = [
                self._encoder_layer(record, index, layout) for index in range(len(encoder_blocks))
            ]
        if decoder_layers:
            blocks["decoder_cross_attention"] = [
                self._decoder_layer(record, index) for index in range(len(decoder_layers))
            ]
            if record["decoder0_self_query"].shape[2] > 1:
                blocks["decoder_self_attention"] = [
                    self._decoder_self_layer(record, index) for index in range(len(decoder_layers))
                ]
        return blocks

    @staticmethod
    def _hooks(
        policy: nn.Module,
        encoder_blocks: list[SelfAttentionBlock],
        decoder_layers: list[CrossAttentionDecoderLayer],
        record: dict[str, Any],
    ) -> list[torch.utils.hooks.RemovableHandle]:
        """
        Register the capturing hooks.

        Args:
            policy: the seed's policy
            encoder_blocks: the BEV encoder's self-attention blocks
            decoder_layers: the planning decoder layers
            record: the captured tensors, filled in place

        Returns:
            the hook handles
        """
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def encoder_embedding(index: int) -> Callable[..., None]:
            def hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                del module
                embedding = args[1] if len(args) > 1 else kwargs["embedding"]
                record[f"encoder{index}_embedding"] = embedding.detach()

            return hook

        def decoder_inputs(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            del module
            record["decoder_mask"] = args[4] if len(args) > 4 else kwargs.get("cross_attention_mask")
            record["decoder_self_mask"] = args[3] if len(args) > 3 else kwargs.get("self_attention_mask")

        for index, block in enumerate(encoder_blocks):
            handles.append(block.q_norm.register_forward_hook(_store(record, f"encoder{index}_query")))
            handles.append(block.k_norm.register_forward_hook(_store(record, f"encoder{index}_key")))
            handles.append(block.register_forward_hook(_store(record, f"encoder{index}_activation")))
            handles.append(
                block.self_attention_norm.register_forward_hook(_store(record, f"encoder{index}_normalized")),
            )
            handles.append(block.register_forward_pre_hook(encoder_embedding(index), with_kwargs=True))
        for index, decoder in enumerate(decoder_layers):
            handles.append(decoder.cross_q_norm.register_forward_hook(_store(record, f"decoder{index}_query")))
            handles.append(decoder.cross_k_norm.register_forward_hook(_store(record, f"decoder{index}_key")))
            handles.append(decoder.self_q_norm.register_forward_hook(_store(record, f"decoder{index}_self_query")))
            handles.append(decoder.self_k_norm.register_forward_hook(_store(record, f"decoder{index}_self_key")))
            handles.append(
                decoder.norm2.register_forward_hook(
                    lambda module, inputs, output, index=index: record.__setitem__(
                        f"decoder{index}_activation",
                        inputs[0].detach(),
                    ),
                ),
            )
        for module in cast("BaseBevPolicy[Any, Any, Any]", policy).planning_decoder_modules():
            if isinstance(module, AdaptiveNormTransformerDecoder):
                handles.append(module.register_forward_pre_hook(decoder_inputs, with_kwargs=True))
            if isinstance(module, PlanningContextEncoder):
                adapter = module.dimension_adapter
                handles.append(adapter.register_forward_hook(_store(record, "decoder_grid", lambda out: out.shape)))
                if module.register_adapter is not None:
                    handles.append(
                        module.register_adapter.register_forward_hook(
                            _store(record, "decoder_registers", lambda out: out.shape),
                        ),
                    )
        return handles

    @staticmethod
    def _encoder_layer(record: dict[str, Any], index: int, layout: AttentionLayout) -> dict[str, Any]:
        """
        One encoder self-attention block's statistics.

        Args:
            record: the captured tensors
            index: the block
            layout: the token stream's grids and registers

        Returns:
            the block's per-head statistics and summary
        """
        query, key = record[f"encoder{index}_query"], record[f"encoder{index}_key"]
        batch, num_tokens = min(query.shape[0], _MAX_ROWS), key.shape[2]
        cells = layout.grid[0] * layout.grid[1]
        num_extra = layout.num_registers + layout.num_attention_sinks
        frames = (num_tokens - num_extra) // cells
        past = torch.zeros(num_tokens, dtype=torch.bool, device=key.device)
        past[: (frames - 1) * cells] = True
        kinds = {"past_frames": past.expand(batch, -1)}
        first_sink = frames * cells + layout.num_registers
        if layout.num_registers:
            registers = torch.zeros(num_tokens, dtype=torch.bool, device=key.device)
            registers[frames * cells : first_sink] = True
            kinds["registers"] = registers.expand(batch, -1)
        if layout.num_attention_sinks:
            sinks = torch.zeros(num_tokens, dtype=torch.bool, device=key.device)
            sinks[first_sink:] = True
            kinds["attention_sinks"] = sinks.expand(batch, -1)
        distances = _cell_distances(frames, layout.grid, num_extra)
        token_groups: dict[str, torch.Tensor] | None = None
        if frames > 1:
            current = torch.zeros(num_tokens, dtype=torch.bool, device=key.device)
            current[(frames - 1) * cells : frames * cells] = True
            token_groups = {"current": current, "past": past}
        statistics = attention_statistics(query, key, None, kinds, distances, token_groups=token_groups)
        summary = _summary(statistics)
        summary["activation_ratio"] = _activation_ratio(record[f"encoder{index}_activation"])
        summary["channel_share"], summary["token_share"] = _norm_shares(record[f"encoder{index}_activation"])
        cell_tokens = frames * cells
        content_rms = record[f"encoder{index}_normalized"][:, :cell_tokens].float().square().mean().sqrt()
        embedding = record[f"encoder{index}_embedding"][:1, :cell_tokens].float()
        summary["position_to_content_ratio"] = (embedding.square().mean().sqrt() / content_rms).item()
        if frames > 1:
            frame_step = embedding[0, -cells:] - embedding[0, :cells]
            summary["frame_to_content_ratio"] = (frame_step.square().mean().sqrt() / content_rms).item()
        return {"layer": index, "heads": statistics, "summary": summary}

    @staticmethod
    def _decoder_layer(record: dict[str, Any], index: int) -> dict[str, Any]:
        """
        One planning decoder layer's cross-attention statistics.

        Args:
            record: the captured tensors
            index: the layer

        Returns:
            the layer's per-head statistics and summary
        """
        query, key = record[f"decoder{index}_query"], record[f"decoder{index}_key"]
        num_rows, num_keys = query.shape[2], key.shape[2]
        mask = record.get("decoder_mask")
        if mask is not None:
            # Noise draws attend as one row of draws x queries, the mask repeated per draw.
            mask = mask.repeat(num_rows // mask.shape[0], 1)
        kinds: dict[str, torch.Tensor] = {}
        if "decoder_grid" in record:
            grid_shape = record["decoder_grid"]
            num_bev = int(grid_shape[-2] * grid_shape[-1])
            num_registers = int(record["decoder_registers"][1]) if "decoder_registers" in record else 0
            batch = min(query.shape[0], _MAX_ROWS)
            positions = torch.arange(num_keys, device=key.device)
            kinds["bev"] = (positions < num_bev).expand(batch, -1)
            if num_registers:
                kinds["registers"] = ((positions >= num_bev) & (positions < num_bev + num_registers)).expand(batch, -1)
            if num_keys > num_bev + num_registers:
                kinds["status"] = (positions >= num_bev + num_registers).expand(batch, -1)
        statistics = attention_statistics(query, key, mask, kinds)
        summary = _summary(statistics)
        summary["activation_ratio"] = _activation_ratio(record[f"decoder{index}_activation"])
        summary["channel_share"], summary["token_share"] = _norm_shares(record[f"decoder{index}_activation"])
        return {"layer": index, "heads": statistics, "summary": summary}

    @staticmethod
    def _decoder_self_layer(record: dict[str, Any], index: int) -> dict[str, Any]:
        """
        One planning decoder layer's self-attention statistics.

        Args:
            record: the captured tensors
            index: the layer

        Returns:
            the layer's per-head statistics and summary
        """
        query, key = record[f"decoder{index}_self_query"], record[f"decoder{index}_self_key"]
        statistics = attention_statistics(query, key, record.get("decoder_self_mask"), {}, own_key_apart=True)
        return {"layer": index, "heads": statistics, "summary": _summary(statistics)}

    def _append(self, line: dict[str, Any]) -> None:
        """
        Append the epoch's line, after the header when the file is new.

        Args:
            line: the epoch's record
        """
        if self._output_dir is None:
            from py123d_garage.common.config_help.config_handling import run_dir

            self._output_dir = run_dir()
        path = self._output_dir / FILE_NAME
        with path.open("a") as file:
            if file.tell() == 0:
                file.write(json.dumps({"type": "header", "format": FORMAT, "definitions": DEFINITIONS}) + "\n")
            file.write(json.dumps(_round_all(line)) + "\n")

    @staticmethod
    def _scalars(seeds: list[dict[str, Any]]) -> dict[str, float]:
        """
        The W&B headline scalars: per layer the summary's main values, the worst over the seeds.

        Args:
            seeds: every seed's blocks

        Returns:
            the scalars by name
        """
        names = (
            "entropy_min_head",
            "sink_ratio_max_head",
            "logit_max",
            "saturation_max_head",
            "activation_ratio",
            "channel_share",
            "token_share",
            "self_share_mean",
        )
        # Not a health limit with a worst side: the mean over the seeds.
        mean_names = ("share_current_to_past_mean", "position_to_content_ratio", "frame_to_content_ratio")
        values: dict[str, list[float]] = {}
        for seed in seeds:
            for block, short in (
                ("encoder_self_attention", "encoder"),
                ("decoder_cross_attention", "decoder"),
                ("decoder_self_attention", "decoder_self"),
            ):
                for layer in seed.get(block, []):
                    for name in (*names, *mean_names):
                        value = layer["summary"].get(name)
                        if value is not None and math.isfinite(value):
                            values.setdefault(f"attention/{short}_l{layer['layer']}/{name}", []).append(value)
        scalars: dict[str, float] = {}
        for key, seed_values in values.items():
            if key.endswith("entropy_min_head"):
                scalars[key] = min(seed_values)
            elif key.endswith(mean_names):
                scalars[key] = sum(seed_values) / len(seed_values)
            else:
                scalars[key] = max(seed_values)
        return scalars


def _round_all(value: Any) -> Any:
    """
    Round every float of a nested record to 4 significant digits, non-finite ones to None.

    Args:
        value: the record or a part of it

    Returns:
        the rounded record
    """
    if isinstance(value, float):
        return _rounded(value)
    if isinstance(value, dict):
        return {key: _round_all(item) for key, item in cast(dict[str, Any], value).items()}
    if isinstance(value, list):
        return [_round_all(item) for item in cast(list[Any], value)]
    return value


def _record_token_scale(
    token_rms: dict[int, torch.Tensor],
    shares: dict[int, dict[str, float]],
    level: int,
    module: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    output: torch.Tensor,
) -> None:
    """
    Forward hook that stores the RMS of one image level's projected tokens, and the norm shares of the level's
    features before and of its tokens after the projection.

    Args:
        token_rms: the RMS by level, filled in place
        shares: the channel and token shares by level, filled in place
        level: the image feature level of the hooked projection
        module: the hooked projection
        inputs: the projection's inputs, the level's image features, channels second
        output: the projected tokens, channels second
    """
    del module
    token_rms[level] = output.detach().float().pow(2).mean().sqrt()
    feature_channel_share, feature_token_share = _norm_shares(inputs[0], channel_dim=1)
    token_channel_share, token_token_share = _norm_shares(output, channel_dim=1)
    shares[level] = {
        "image_feature_channel_share": feature_channel_share,
        "image_feature_token_share": feature_token_share,
        "image_token_channel_share": token_channel_share,
        "image_token_token_share": token_token_share,
    }


class ImageTokenScaleCallback(L.Callback):
    """
    Logs every seed's image token RMS per feature level each epoch, measured at the output of the policy's image token
    projections (BaseBevPolicy.image_token_projections), and per level the largest channel's and the largest token's
    share of the squared norm (see DEFINITIONS), of the image features entering the projection and of the tokens
    leaving it, the worst over the seeds.

    The attentions add what they sample from these tokens to the BEV queries; tokens several times larger than the
    queries drown them, as ConvNeXt's un-normalized stage outputs do. The shares show whether an image encoder's
    outlier channels or high-norm tokens (DINOv2's artifact tokens) reach the tokens; the projection's GroupNorm holds
    the tokens' channel share at 1 / groups or below until its learned channel weights spread. Measured on rank 0 on one seed's rows of the
    first loaded batch, in eval mode without gradients; a policy without image token projections logs nothing.
    """

    def __init__(self) -> None:
        """Initializes the callback."""
        self._batch: tuple[Any, Any] | None = None

    @override
    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: TrainingBatch,
        batch_idx: int,
    ) -> None:
        """Keep one seed's rows of the first loaded batch."""
        del outputs, batch_idx
        if self._batch is None and trainer.is_global_zero:
            rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            self._batch = (
                batch.features.apply(lambda tensor: tensor[rows].clone()),
                batch.navigation.apply(lambda tensor: tensor[rows].clone()),
            )

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Run every seed's forward on the kept rows and log the RMS of each projection's output."""
        if self._batch is None or not trainer.is_global_zero:
            return
        features, navigation = self._batch
        metrics: dict[str, torch.Tensor | float] = {}
        rms_by_level: dict[int, list[torch.Tensor]] = {}
        worst_shares: dict[str, float] = {}
        for seed, policy_module in enumerate(cast(SeededTrainingModule, pl_module).policies):
            policy = cast("BaseBevPolicy[Any, Any, Any]", getattr(policy_module, "_orig_mod", policy_module))
            projections = policy.image_token_projections()
            if not projections:
                return
            token_rms: dict[int, torch.Tensor] = {}
            shares: dict[int, dict[str, float]] = {}
            handles = [
                projection.register_forward_hook(functools.partial(_record_token_scale, token_rms, shares, level))
                for level, projection in enumerate(projections)
            ]
            policy.eval()
            try:
                with torch.no_grad(), trainer.precision_plugin.train_step_context():
                    policy.forward(features, navigation)
            finally:
                for handle in handles:
                    handle.remove()
                policy.train()
            for level, rms in sorted(token_rms.items()):
                metrics[f"metric/image_token_rms_level{level}_seed{seed}"] = rms
                rms_by_level.setdefault(level, []).append(rms)
            for level, level_shares in shares.items():
                for name, share in level_shares.items():
                    key = f"metric/{name}_level{level}"
                    worst_shares[key] = max(worst_shares.get(key, 0.0), share)
        for level, values in rms_by_level.items():
            metrics[f"metric/image_token_rms_level{level}"] = torch.stack(values).mean()
        metrics.update(worst_shares)
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]


_GAIN_HORIZON_S = 2.0
_GAIN_SPEED_FACTOR = 1.1
_GAIN_MIN_SPEED_MPS = 5.0
_FAST_MIN_SPEED_MPS = 15.0
# A lead agent: the center of a vehicle, person or two-wheeler box this far ahead at most, within this lateral offset.
_LEAD_AGENT_LABELS = frozenset(
    {DefaultBoxDetectionLabel.VEHICLE, DefaultBoxDetectionLabel.PERSON, DefaultBoxDetectionLabel.TWO_WHEELER},
)
_LEAD_AGENT_MAX_AHEAD_M = 25.0
# The feature type consistently_faster returns as it gets it.
_Features = TypeVar("_Features", bound=BevFeatures)
_LEAD_AGENT_MAX_LATERAL_M = 2.0


def scaled_past_poses(
    camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
    factor: float,
) -> jt.Float[torch.Tensor, "batch frames views 4 4"]:
    """
    The past camera rows' poses with the ego displacement since each row scaled by factor, the rotation kept.

    inv(C_anchor) C_past is the past row's ego pose in the anchor's BEV frame for any rig the rows share, so scaling its
    translation makes the ego look factor times faster over the past rows.

    Args:
        camera_from_bev: every row's cameras from the BEV frame, oldest row first, the anchor last.
        factor: the scale of the ego displacement.

    Returns:
        the poses, the anchor row unchanged.
    """
    poses = camera_from_bev.double()
    anchor = poses[:, -1:]
    relative = cast(torch.Tensor, torch.linalg.solve(anchor, poses))  # pyright: ignore[reportUnknownMemberType]
    relative[..., :3, 3] *= factor
    return (anchor @ relative).to(camera_from_bev.dtype)


def consistently_faster(features: _Features, factor: float) -> _Features:
    """
    The features of the same scene driven factor times faster: the speed input, the past ego poses and, with camera
    geometry, the past camera rows' poses all scaled; the images stay.

    Args:
        features: the features as loaded.
        factor: the speed scale.

    Returns:
        the scaled features.
    """
    changes: dict[str, torch.Tensor] = {"velocity": features.velocity * factor}
    if features.ego_history is not None:
        history = features.ego_history.clone()
        history[..., PoseSE2Index.XY] *= factor
        changes["ego_history"] = history
    if isinstance(features, BevCameraGeometryFeatures) and features.camera_from_bev.shape[-4] > 1:
        changes["camera_from_bev"] = scaled_past_poses(features.camera_from_bev, factor)
    return replace(features, **changes)


def lead_agent_ahead(center_net: CenterNetLabels, config: BevPolicyConfig) -> jt.Bool[torch.Tensor, " batch"]:
    """
    Whether a vehicle, person or two-wheeler box center lies in the corridor just ahead of the ego, per sample.

    Args:
        center_net: the current frame's CenterNet labels, (batch, ...).
        config: the policy's config, for the raster's geometry and class channels.

    Returns:
        per sample, whether a lead agent is within _LEAD_AGENT_MAX_AHEAD_M ahead and _LEAD_AGENT_MAX_LATERAL_M aside;
        False for a sample without box annotations.
    """
    lidar = config.lidar_config
    pixels_per_meter = lidar.bev_pixels_per_meter / config.bev_semantic_config.bev_downsample_factor
    channels = [
        channel
        for channel, labels in config.box_detection_config.detection_classes.items()
        if _LEAD_AGENT_LABELS.intersection(labels)
    ]
    heatmap = center_net.center_net_heatmap
    centers = (center_net.center_net_pixel_weight[:, 0] > 0) & (heatmap[:, channels] >= 1.0).any(dim=1)
    height, width = centers.shape[-2:]
    offset = center_net.center_net_offset.float()
    columns = torch.arange(width, device=heatmap.device, dtype=torch.float32)
    rows = torch.arange(height, device=heatmap.device, dtype=torch.float32)
    x = (columns[None, None, :] + offset[:, 0]) / pixels_per_meter + lidar.bev_min_x_m
    y = (rows[None, :, None] + offset[:, 1]) / pixels_per_meter + lidar.bev_min_y_m
    ahead = (x > 0.0) & (x <= _LEAD_AGENT_MAX_AHEAD_M) & (y.abs() <= _LEAD_AGENT_MAX_LATERAL_M)
    return (centers & ahead).flatten(1).any(dim=1) & center_net.center_net_has_box_annotations.bool()


class SpeedGainCallback(L.Callback):
    """
    Logs every seed's speed gain each epoch: the planned progress at 2 s gained per m/s of extra speed, and the plan's
    progress error behind a lead agent.

    - metric/speed_gain: the speed input alone scaled by 1.1. It reads near 3 on BEVFormer, as the past camera row
      still shows the old speed; a seed a few percent below its twins under-drives at highway speed in closed loop
      long before any score shows it.
    - metric/speed_gain_consistent: the speed input, the past ego poses and the past camera rows' poses scaled
      together, a consistent "10 % faster" scene; physics says 2.0.
    - metric/along_track_error_lead_agent and metric/along_track_error_no_lead_agent: the median of the planned minus
      the logged progress at 2 s, over the samples with and without a vehicle, person or two-wheeler box center up to
      25 m ahead and 2 m aside; positive plans further than the driver did. Read the lead agent one against the other
      for a planner that does not hold back behind an agent; metric/lead_agent_samples counts the measured samples.
    - metric/along_track_error_fast: the same error over the samples above 15 m/s.

    Measured on rank 0 on one seed's rows of the first loaded batch, kept on the device, in eval mode without
    gradients; one batch, so read the trend over the epochs and the seeds, not one value.
    """

    def __init__(self, config: BevPolicyConfig) -> None:
        """
        Initializes the callback.

        Args:
            config: the policy's config: the planned waypoints' time offsets, which pick the waypoint nearest the
                horizon, and the box labels' geometry.
        """
        self._config = config
        offsets_s = torch.tensor(list(config.trajectory_offsets_us), dtype=torch.float64) / 1e6
        self._horizon_index = int(torch.argmin((offsets_s - _GAIN_HORIZON_S).abs()))
        self._batch: tuple[Any, Any, Any] | None = None

    @override
    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: TrainingBatch,
        batch_idx: int,
    ) -> None:
        """Keep one seed's rows of the first loaded batch of a policy with a speed input and a planner (trajectory labels)."""
        del outputs, batch_idx
        if (
            self._batch is None
            and trainer.is_global_zero
            # A stage without the planning decoder (the pretrain) has no trajectory labels and plans nothing.
            and cast(BevLabels, batch.labels).trajectory is not None
        ):
            # One seed's share of the loaded batch: the epoch-end forwards run eagerly next to the step's memory.
            rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            self._batch = (
                batch.features.apply(lambda tensor: tensor[rows].clone()),
                batch.labels.apply(lambda tensor: tensor[rows].clone()),
                batch.navigation.apply(lambda tensor: tensor[rows].clone()),
            )

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Measure and log every seed's gain on the moving rows and its along-track error on the fast ones."""
        if self._batch is None or not trainer.is_global_zero:
            return
        features, labels, navigation = self._batch
        features = cast(BevCameraGeometryFeatures, features)
        labels = cast(BevLabels, labels)
        speed = features.velocity.float().view(-1)
        moving = speed > _GAIN_MIN_SPEED_MPS
        fast = speed > _FAST_MIN_SPEED_MPS
        if not bool(moving.any()):
            return
        # Kept only with trajectory labels.
        assert labels.trajectory is not None
        label_x = labels.trajectory.float()[:, self._horizon_index, 0]
        faster_features = replace(features, velocity=features.velocity * _GAIN_SPEED_FACTOR)
        consistent_features = consistently_faster(features, _GAIN_SPEED_FACTOR)
        center_net = labels.current_frame().center_net
        lead = None if center_net is None else lead_agent_ahead(center_net, self._config)
        metrics: dict[str, torch.Tensor] = {}
        per_seed: dict[str, list[torch.Tensor]] = {}
        for seed, policy_module in enumerate(cast(SeededTrainingModule, pl_module).policies):
            policy = cast("BaseBevPolicy[Any, Any, Any]", getattr(policy_module, "_orig_mod", policy_module))
            policy.eval()
            try:
                with torch.no_grad(), trainer.precision_plugin.train_step_context():
                    planned = policy.forward(features, navigation).ego_trajectory_xy.float()
                    faster = policy.forward(faster_features, navigation).ego_trajectory_xy.float()
                    consistent = policy.forward(consistent_features, navigation).ego_trajectory_xy.float()
            finally:
                policy.train()
            planned_x = planned[:, self._horizon_index, 0]
            extra_m = speed * (_GAIN_SPEED_FACTOR - 1.0)
            seed_metrics = {
                "speed_gain": ((faster[:, self._horizon_index, 0] - planned_x) / extra_m)[moving].median(),
                "speed_gain_consistent": ((consistent[:, self._horizon_index, 0] - planned_x) / extra_m)[
                    moving
                ].median(),
            }
            error = planned_x - label_x
            if bool(fast.any()):
                seed_metrics["along_track_error_fast"] = error[fast].median()
            if lead is not None and bool(lead.any()):
                seed_metrics["along_track_error_lead_agent"] = error[lead].median()
            if lead is not None and bool((~lead).any()):
                seed_metrics["along_track_error_no_lead_agent"] = error[~lead].median()
            for name, value in seed_metrics.items():
                metrics[f"metric/{name}_seed{seed}"] = value
                per_seed.setdefault(name, []).append(value)
        for name in (
            "speed_gain",
            "speed_gain_consistent",
            "along_track_error_lead_agent",
            "along_track_error_no_lead_agent",
        ):
            if name in per_seed:
                metrics[f"metric/{name}"] = torch.stack(per_seed[name]).mean()
        if lead is not None:
            metrics["metric/lead_agent_samples"] = lead.sum().float()
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]


# Rows of the first loaded batch the head gradients are measured on: the heads run with gradients, one backward per head.
_HEAD_GRADIENT_ROWS = 8
# Each head's loss terms, by the prefixes BaseBevPolicy.loss_weights names them with.
_HEAD_LOSS_PREFIXES: dict[str, tuple[str, ...]] = {
    "planning": ("loss_trajectory", "loss_path", "loss_action"),
    "center_net": ("loss_center_net",),
    "bev_semantic": ("loss_bev_semantic",),
    "semantic": ("loss_semantic",),
    "depth": ("loss_depth",),
    "image_detr": ("loss_detr",),
}


def _leaf(tensor: torch.Tensor) -> torch.Tensor:
    """
    A detached copy of an encoder output that the heads' gradients stop at.

    Args:
        tensor: the encoder output.

    Returns:
        the leaf, requiring gradients.
    """
    return tensor.detach().requires_grad_(True)


class HeadGradientCallback(L.Callback):
    """
    Logs each head's gradient into the shared BEV encoder's outputs every epoch: which head drives the encoder.

    For each head (planning, CenterNet, BEV semantic, perspective semantic, depth, image DETR) the norm of the gradient
    of its weighted loss (BaseBevPolicy.loss_weights, so as the encoder receives it, the planner's through its gradient
    gate) with respect to the BEV encoder's outputs the heads read: metric/head_gradient_norm/<head> with respect to the
    BEV grids and the registers, metric/head_image_gradient_norm/<head> with respect to the image features the
    perspective heads and the image DETR decoder read, and metric/head_gradient_share/<head> the head's share of the sum
    of the BEV norms. Means over the seeds. Measured on rank 0 on the first rows of seed 0's share of the first loaded
    batch: the encoder without gradients, then the heads in train mode as the step runs them (their BatchNorms on
    their running statistics, which the measurement leaves unchanged), with the random generator's state restored.
    """

    def __init__(self) -> None:
        """Initializes the callback without a batch."""
        self._batch: tuple[Any, Any, Any] | None = None

    @override
    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: TrainingBatch,
        batch_idx: int,
    ) -> None:
        """Keep the first rows of seed 0's share of the first loaded batch."""
        del outputs, batch_idx
        if self._batch is None and trainer.is_global_zero:
            seed_rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            start = seed_rows.start or 0
            rows = slice(start, min(seed_rows.stop, start + _HEAD_GRADIENT_ROWS))
            self._batch = (
                batch.features.apply(lambda tensor: tensor[rows].clone()),
                batch.labels.apply(lambda tensor: tensor[rows].clone()),
                batch.navigation.apply(lambda tensor: tensor[rows].clone()),
            )

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Measure and log every head's gradient norms, as means over the seeds."""
        if self._batch is None or not trainer.is_global_zero:
            return
        features, labels, navigation = self._batch
        norms: dict[str, list[torch.Tensor]] = {}
        image_norms: dict[str, list[torch.Tensor]] = {}
        for policy_module in cast(SeededTrainingModule, pl_module).policies:
            policy = cast("BaseBevPolicy[Any, Any, Any]", getattr(policy_module, "_orig_mod", policy_module))
            seed_norms, seed_image_norms = self._seed_norms(trainer, policy, features, labels, navigation)
            for head, norm in seed_norms.items():
                norms.setdefault(head, []).append(norm)
            for head, norm in seed_image_norms.items():
                image_norms.setdefault(head, []).append(norm)
        if not norms and not image_norms:
            return
        means = {head: torch.stack(values).mean() for head, values in norms.items()}
        total = torch.stack(list(means.values())).sum() if means else None
        metrics: dict[str, torch.Tensor] = {}
        for head, mean in means.items():
            metrics[f"metric/head_gradient_norm/{head}"] = mean
            if total is not None and total > 0:
                metrics[f"metric/head_gradient_share/{head}"] = mean / total
        for head, values in image_norms.items():
            metrics[f"metric/head_image_gradient_norm/{head}"] = torch.stack(values).mean()
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]

    @staticmethod
    def _seed_norms(
        trainer: L.Trainer,
        policy: BaseBevPolicy[Any, Any, Any],
        features: BevCameraGeometryFeatures,
        labels: BevLabels,
        navigation: NavigationConditioning,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        One seed's gradient norms per head, with respect to the BEV outputs and to the image features.

        Args:
            trainer: the trainer, whose precision context the forward runs in.
            policy: the seed's policy, in train mode.
            features: the measured rows' features.
            labels: their labels.
            navigation: their navigation.

        Returns:
            per head with a weighted loss, the norm with respect to the BEV grids and registers, and, where the head
            reads them, the norm with respect to the image features.
        """
        weights = policy.loss_weights(trainer.current_epoch)
        batch_norms = [module for module in policy.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
        training_norms = [module for module in batch_norms if module.training]
        devices = [features.camera_feature.device] if features.camera_feature.is_cuda else []
        with torch.random.fork_rng(devices=devices):  # pyright: ignore[reportUnknownMemberType]
            for module in training_norms:
                module.eval()
            try:
                with trainer.precision_plugin.train_step_context():
                    with torch.no_grad():
                        encoding = policy.encode(features)
                    bev_frames = [_leaf(frame) for frame in encoding.bev_frames]
                    image_frames = [_leaf(frame) for frame in encoding.image_frames]
                    registers = None if encoding.registers is None else _leaf(encoding.registers)
                    frame_image_features = (
                        None if encoding.frame_image_features is None else _leaf(encoding.frame_image_features)
                    )
                    encoding = replace(
                        encoding,
                        bev_frames=bev_frames,
                        image_frames=image_frames,
                        registers=registers,
                        frame_image_features=frame_image_features,
                    )
                    predictions = policy._forward_heads(  # pyright: ignore[reportPrivateUsage]
                        features,
                        moved_navigation(features, navigation),
                        encoding,
                    )
                    losses = policy.compute_loss(labels, predictions)
            finally:
                for module in training_norms:
                    module.train()
        bev_inputs = [*bev_frames, *([] if registers is None else [registers])]
        image_inputs = [*image_frames, *([] if frame_image_features is None else [frame_image_features])]
        norms: dict[str, torch.Tensor] = {}
        image_norms: dict[str, torch.Tensor] = {}
        for head, prefixes in _HEAD_LOSS_PREFIXES.items():
            terms = [
                weights[name] * loss.float()
                for name, loss in losses.items()
                if name.startswith(prefixes) and weights.get(name, 0.0) > 0.0 and loss.requires_grad
            ]
            if not terms:
                continue
            gradients = torch.autograd.grad(
                torch.stack(terms).sum(),
                [*bev_inputs, *image_inputs],
                retain_graph=True,
                allow_unused=True,
            )
            bev_gradients = [gradient for gradient in gradients[: len(bev_inputs)] if gradient is not None]
            image_gradients = [gradient for gradient in gradients[len(bev_inputs) :] if gradient is not None]
            if bev_gradients:
                norms[head] = torch.nn.utils.get_total_norm(bev_gradients).float()
            if image_gradients:
                image_norms[head] = torch.nn.utils.get_total_norm(image_gradients).float()
        return norms, image_norms


def embedding_statistics(
    embedding: torch.Tensor,
    start: torch.Tensor,
    grid: tuple[int, int] | None,
) -> dict[str, float]:
    """
    How much of a learned embedding is still its start, and what structure it has.

    Args:
        embedding: the embedding now, one row per token, (tokens, channels)
        start: the same embedding at the start of the training, (tokens, channels)
        grid: rows and columns of the grid the tokens lie on, row by row; None for tokens without a grid

    Returns:
        cosine_to_start, the cosine between the embedding and its start as flat vectors: 1 is the start unchanged,
        near 0 a learned embedding with nothing of the start left; effective_rank, (sum s^2)^2 / sum s^4 over the
        singular values s: how many directions the tokens span; with two or more tokens mean_pair_cosine, the mean
        cosine between two different tokens: 1 is all tokens alike, 0 unrelated ones; with a grid neighbour_cosine, the
        mean cosine between cells next to each other: above mean_pair_cosine the embedding is smooth over the grid.
    """
    embedding = embedding.float()
    statistics = {
        "cosine_to_start": torch.nn.functional.cosine_similarity(
            embedding.flatten(),
            start.float().flatten(),
            0,
        ).item(),
    }
    singular_values = cast(torch.Tensor, torch.linalg.svdvals(embedding))  # pyright: ignore[reportUnknownMemberType]
    squared_singular_values = singular_values.square()
    statistics["effective_rank"] = (
        squared_singular_values.sum().square() / squared_singular_values.square().sum().clamp(min=1e-30)
    ).item()
    directions = torch.nn.functional.normalize(embedding, dim=-1)
    num_tokens = directions.shape[0]
    if num_tokens > 1:
        statistics["mean_pair_cosine"] = (
            (directions.sum(0).square().sum() - num_tokens) / (num_tokens * (num_tokens - 1))
        ).item()
    if grid is not None:
        cells = directions.view(*grid, -1)
        along_columns = (cells[:, :-1] * cells[:, 1:]).sum(-1)
        along_rows = (cells[:-1] * cells[1:]).sum(-1)
        statistics["neighbour_cosine"] = torch.cat([along_columns.flatten(), along_rows.flatten()]).mean().item()
    return statistics


# Speeds at which the speed token's make-up is measured.
_SPEED_TOKEN_SPEEDS_MPS: tuple[float, ...] = (5.0, 10.0, 20.0)
# Rows of the first loaded batch the BEV tokens' size is measured on.
_PLANNER_ROWS = 8
# The adaptive-norm layer's modulation output in AdaptiveNormTransformerDecoder.forward's order: per sublayer its
# shift, scale and gate.
_SUBLAYERS = ("self_attention", "cross_attention", "feed_forward")
_MODULATIONS = ("shift", "scale", "gate")


def _rms(tensor: torch.Tensor) -> float:
    return tensor.float().square().mean().sqrt().item()


class PlannerStatisticsCallback(L.Callback):
    """
    Logs once per epoch, as the seeds' mean, how the planning decoder's learned embeddings and queries develop and what
    its context tokens are made of.

    - embedding/planner.<name>/<statistic>: embedding_statistics and rms of the BEV tokens' position embedding (on the
      planning grid; DETR's fixed sine, so constant), the status and register position embeddings, and the waypoint,
      action and path queries.
    - planner/bev_position_to_content: rms of the part of the BEV position embedding that differs between cells over
      the rms of the BEV tokens it is added to (after their projection and LayerNorm); the sine gives about 0.25. Only
      that part tells the cells apart.
    - planner/speed_token_rms_<v>mps: rms of the speed token at v m/s with its position embedding;
      planner/speed_token_speed_share_<v>mps: rms of its speed-dependent part (the token at v minus the token at
      0 m/s) over that; near 0 the planner cannot tell speeds apart, whatever the token's size;
      planner/speed_token_to_bev_content: the token's rms at 10 m/s over the BEV tokens'.
    - planner/layer<i>_<sublayer>/<statistic> for the flow planner's adaptive-norm layers, sublayer self_attention,
      cross_attention or feed_forward, over every flow step of the inference: gate_mean and gate_p99, the mean and 99th
      percentile of |1 + gate| that scales the sublayer's update (1 at the start); scale_mean and scale_p99 the same for
      |1 + scale| of the normalized input; shift_rms; update_to_stream, the rms of the gated update over the rms of the
      residual stream it is added to. planner/gate_p99_max and planner/update_to_stream_max are the largest over the
      sublayers: a sublayer writing updates far above the stream's size shows there first.

    The starts are taken when the training starts and again at the planning decoder's restart epoch, which redraws them.
    Measured on rank 0, the BEV tokens' size on the first rows of seed 0's share of the first batch with trajectory
    labels, in eval mode without gradients.
    """

    def __init__(self, restart_epoch: int | None) -> None:
        """
        Initializes the callback.

        Args:
            restart_epoch: the epoch the planning decoder restarts at, planning_config.restart_epoch; None for none.
        """
        self._restart_epoch = restart_epoch
        self._starts: list[dict[str, torch.Tensor]] = []
        self._restart_taken = False
        self._batch: tuple[Any, Any] | None = None

    @staticmethod
    def _planner(policy_module: nn.Module) -> nn.Module:
        policy = cast("BaseBevPolicy[Any, Any, Any]", getattr(policy_module, "_orig_mod", policy_module))
        return cast(nn.Module, policy.planning_decoder)

    @staticmethod
    def _embeddings(planner: nn.Module) -> dict[str, tuple[torch.Tensor, tuple[int, int] | None]]:
        """
        The planning decoder's learned embeddings and queries with their grid.

        Args:
            planner: a seed's planning decoder.

        Returns:
            per name the embedding, one row per token, and its grid or None.
        """
        encoder = cast(PlanningContextEncoder, planner.planning_context_encoder)
        position = encoder.bev_position_embedding().detach()[0]
        channels, height, width = position.shape
        embeddings: dict[str, tuple[torch.Tensor, tuple[int, int] | None]] = {
            "bev_position_embedding": (position.permute(1, 2, 0).reshape(height * width, channels), (height, width)),
            "status_position_embedding": (encoder.status_pos_embedding.detach()[0], None),
        }
        if encoder.register_pos_embedding is not None:
            embeddings["register_position_embedding"] = (encoder.register_pos_embedding.detach()[0], None)
        for name in ("query", "action_query", "path_query"):
            query = getattr(planner, name, None)
            if isinstance(query, nn.Parameter):
                embeddings[name] = (query.detach()[0], None)
        return embeddings

    def _take_starts(self, pl_module: L.LightningModule) -> None:
        self._starts = [
            {
                name: embedding.float().cpu().clone()
                for name, (embedding, _) in self._embeddings(self._planner(policy_module)).items()
            }
            for policy_module in cast(SeededTrainingModule, pl_module).policies
        ]

    @override
    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Keep every seed's embeddings as they start."""
        if trainer.is_global_zero:
            self._take_starts(pl_module)

    @override
    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: TrainingBatch,
        batch_idx: int,
    ) -> None:
        """At the restart epoch's first batch, after the planning decoder was redrawn, keep the new starts."""
        del batch, batch_idx
        if (
            trainer.is_global_zero
            and not self._restart_taken
            and self._restart_epoch is not None
            and trainer.current_epoch == self._restart_epoch
        ):
            self._take_starts(pl_module)
            self._restart_taken = True

    @override
    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: TrainingBatch,
        batch_idx: int,
    ) -> None:
        """Keep the first rows of seed 0's share of the first loaded batch with trajectory labels."""
        del outputs, batch_idx
        if self._batch is None and trainer.is_global_zero and cast(BevLabels, batch.labels).trajectory is not None:
            seed_rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            start = seed_rows.start or 0
            rows = slice(start, min(seed_rows.stop, start + _PLANNER_ROWS))
            self._batch = (
                batch.features.apply(lambda tensor: tensor[rows].clone()),
                batch.navigation.apply(lambda tensor: tensor[rows].clone()),
            )

    def _bev_content_rms(self, trainer: L.Trainer, policy_module: nn.Module) -> float | None:
        """
        The rms of the BEV tokens the position embedding is added to, on the kept rows.

        Args:
            trainer: the trainer, for its precision context.
            policy_module: a seed's policy.

        Returns:
            the rms, or None before a batch with trajectory labels was seen.
        """
        if self._batch is None:
            return None
        features, navigation = self._batch
        policy = cast("BaseBevPolicy[Any, Any, Any]", getattr(policy_module, "_orig_mod", policy_module))
        encoder = policy.planning_decoder.planning_context_encoder
        captured: list[torch.Tensor] = []

        def keep(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
            del module, inputs
            tokens = output.detach().float()
            if encoder.bev_token_norm is not None:
                tokens = encoder.bev_token_norm(tokens.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            captured.append(tokens)

        handle = encoder.dimension_adapter.register_forward_hook(keep)
        policy.eval()
        try:
            with torch.no_grad(), trainer.precision_plugin.train_step_context():
                policy.forward(features, navigation)
        finally:
            handle.remove()
            policy.train()
        return _rms(captured[0]) if captured else None

    def _modulation_statistics(self, trainer: L.Trainer, policy_module: nn.Module) -> dict[str, float]:
        """
        The flow planner's gates, scales, shifts and update sizes per layer and sublayer, on the kept rows.

        The planning decoder runs natively here, so its residual dropouts and norms are called as modules: a dropout's
        output is a sublayer's update before its gate, the next norm's input the stream after the update.

        Args:
            trainer: the trainer, for its precision context.
            policy_module: a seed's policy.

        Returns:
            the statistics by name; none without kept rows or without an adaptive-norm decoder.
        """
        if self._batch is None:
            return {}
        policy = cast("BaseBevPolicy[Any, Any, Any]", getattr(policy_module, "_orig_mod", policy_module))
        decoders = [
            module for module in policy.planning_decoder.modules() if isinstance(module, AdaptiveNormTransformerDecoder)
        ]
        if not decoders:
            return {}
        values: dict[tuple[int, str, str], list[torch.Tensor]] = {}
        ratios: dict[tuple[int, str], list[float]] = {}
        modulations: dict[int, dict[str, torch.Tensor]] = {}
        pending: list[tuple[int, str, torch.Tensor]] = []
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def keep_modulation(index: int) -> Callable[[nn.Module, Any, torch.Tensor], None]:
            def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
                del module, inputs
                chunks = output.detach().float().chunk(len(_MODULATIONS) * len(_SUBLAYERS), dim=-1)
                named = {
                    f"{sublayer}_{modulation}": chunks[position * len(_MODULATIONS) + offset]
                    for position, sublayer in enumerate(_SUBLAYERS)
                    for offset, modulation in enumerate(_MODULATIONS)
                }
                modulations[index] = named
                for sublayer in _SUBLAYERS:
                    for modulation in ("gate", "scale"):
                        values.setdefault((index, sublayer, modulation), []).append(
                            (1.0 + named[f"{sublayer}_{modulation}"]).abs().flatten(),
                        )
                    values.setdefault((index, sublayer, "shift"), []).append(named[f"{sublayer}_shift"].flatten())

            return hook

        def keep_update(index: int, sublayer: str) -> Callable[[nn.Module, Any, torch.Tensor], None]:
            def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
                del module, inputs
                gate = modulations[index][f"{sublayer}_gate"]
                pending.append((index, sublayer, (1.0 + gate.reshape(gate.shape[0], 1, -1)) * output.detach().float()))

            return hook

        def close_update(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            del module
            if not pending:
                return
            index, sublayer, update = pending.pop()
            stream = inputs[0].detach().float() - update
            ratios.setdefault((index, sublayer), []).append(_rms(update) / max(_rms(stream), 1e-12))

        for decoder in decoders:
            layers = cast("list[AdaptiveNormDecoderLayer]", list(decoder.layers))
            for index, layer in enumerate(layers):
                handles.append(layer.modulation.register_forward_hook(keep_modulation(index)))
                dropouts = (layer.dropout1, layer.dropout2, layer.dropout3)
                handles.extend(
                    dropout.register_forward_hook(keep_update(index, sublayer))
                    for sublayer, dropout in zip(_SUBLAYERS, dropouts, strict=True)
                )
                handles.extend(
                    norm.register_forward_pre_hook(close_update) for norm in (layer.norm1, layer.norm2, layer.norm3)
                )
            handles.append(decoder.norm.register_forward_pre_hook(close_update))
        features, navigation = self._batch
        policy.eval()
        try:
            with torch.no_grad(), trainer.precision_plugin.train_step_context(), native_functions():
                policy.forward(features, navigation)
        finally:
            for handle in handles:
                handle.remove()
            policy.train()
        statistics: dict[str, float] = {}
        for (index, sublayer, modulation), tensors in values.items():
            joined = torch.cat(tensors)
            prefix = f"planner/layer{index}_{sublayer}"
            if modulation == "shift":
                statistics[f"{prefix}/shift_rms"] = _rms(joined)
            else:
                statistics[f"{prefix}/{modulation}_mean"] = float(joined.mean())
                statistics[f"{prefix}/{modulation}_p99"] = float(torch.quantile(joined, 0.99))
        for (index, sublayer), sizes in ratios.items():
            statistics[f"planner/layer{index}_{sublayer}/update_to_stream"] = sum(sizes) / len(sizes)
        for name in ("gate_p99", "update_to_stream"):
            sublayer_values = [value for key, value in statistics.items() if key.endswith(f"/{name}")]
            if sublayer_values:
                statistics[f"planner/{name}_max"] = max(sublayer_values)
        return statistics

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Measure every seed's embeddings against their starts and its context tokens, and log the seeds' means."""
        if not self._starts or not trainer.is_global_zero:
            return
        per_seed: dict[str, list[float]] = {}
        policies = cast(SeededTrainingModule, pl_module).policies
        for policy_module, starts in zip(policies, self._starts, strict=True):
            planner = self._planner(policy_module)
            encoder = cast(PlanningContextEncoder, planner.planning_context_encoder)
            embeddings = self._embeddings(planner)
            for name, (embedding, grid) in embeddings.items():
                statistics = embedding_statistics(embedding.cpu(), starts[name], grid)
                statistics["rms"] = _rms(embedding)
                for statistic, value in statistics.items():
                    per_seed.setdefault(f"embedding/planner.{name}/{statistic}", []).append(value)
            content_rms = self._bev_content_rms(trainer, policy_module)
            position = embeddings["bev_position_embedding"][0]
            if content_rms:
                per_seed.setdefault("planner/bev_position_to_content", []).append(
                    _rms(position - position.mean(dim=0, keepdim=True)) / content_rms,
                )
            if getattr(encoder, "velocity_encoder", None) is not None:
                position_embedding = encoder.status_pos_embedding.detach()[0, 0].float()
                with torch.no_grad():
                    speeds = torch.tensor([0.0, *_SPEED_TOKEN_SPEEDS_MPS], device=position_embedding.device)
                    tokens = encoder.encode_speed(speeds)[:, 0].float()
                for index, speed in enumerate(_SPEED_TOKEN_SPEEDS_MPS, start=1):
                    token = tokens[index] + position_embedding
                    name = f"{speed:g}mps"
                    per_seed.setdefault(f"planner/speed_token_rms_{name}", []).append(_rms(token))
                    per_seed.setdefault(f"planner/speed_token_speed_share_{name}", []).append(
                        _rms(tokens[index] - tokens[0]) / max(_rms(token), 1e-12),
                    )
                    if speed == 10.0 and content_rms:
                        per_seed.setdefault("planner/speed_token_to_bev_content", []).append(_rms(token) / content_rms)
            for name, value in self._modulation_statistics(trainer, policy_module).items():
                per_seed.setdefault(name, []).append(value)
        metrics = {key: sum(values) / len(values) for key, values in per_seed.items()}
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]


NORM_FILE_NAME = "norm_statistics.jsonl"
# The parts the W&B scalars group the norms by, by the first matching name fragment; the rest is "other".
_NORM_GROUPS = (("vision_encoder", "vision_encoder"), ("bev_encoder", "bev_encoder"), ("planning_decoder", "planner"))
NORM_DEFINITIONS = {
    "mean_to_std_p50": "Median over the tokens of |token mean| / token std, over the channels the norm normalizes. "
    "What RMSNorm would no longer remove: near 0 RMSNorm equals LayerNorm here, near 1 or above the mean is a large "
    "part of each token.",
    "mean_to_std_p99": "The same, 99th percentile over the tokens.",
    "token_rms_spread_high": "99th over 50th percentile of the tokens' rms: how much larger the largest tokens are. "
    "A per-token norm removes it; DyT's one scale per channel (tanh(alpha x)) cannot.",
    "token_rms_spread_low": "50th over 1st percentile of the tokens' rms: how much smaller the smallest tokens are.",
    "max_abs_to_rms": "Largest |x| over the rms of the whole input: what DyT's tanh would clip first.",
    "beyond_3_rms": "Share of the values beyond 3 times the input's rms.",
    "beyond_6_rms": "Share of the values beyond 6 times the input's rms.",
    "channel_rms_spread": "Largest over median channel rms: one or a few channels carrying most of the size.",
}


def _norm_input_statistics(module: nn.LayerNorm, x: torch.Tensor) -> dict[str, float]:
    """
    How the input of one norm is shaped, the statistics of NORM_DEFINITIONS.

    Args:
        module: the norm; a LayerNorm2d normalizes over dimension 1, every other LayerNorm over its last dimensions.
        x: the norm's input.

    Returns:
        the statistics by name.
    """
    x = x.detach().float()
    if isinstance(module, LayerNorm2d):
        x = x.movedim(1, -1)
    channels = math.prod(module.normalized_shape)
    tokens = x.reshape(-1, channels)
    mean = tokens.mean(dim=-1)
    std = tokens.std(dim=-1, unbiased=False).clamp(min=1e-12)
    token_rms = tokens.square().mean(dim=-1).sqrt().clamp(min=1e-12)
    rms = float(tokens.square().mean().sqrt().clamp(min=1e-12))
    magnitude = tokens.abs()
    channel_rms = tokens.square().mean(dim=0).sqrt()
    mean_to_std = mean.abs() / std
    rms_quantiles = torch.quantile(token_rms, torch.tensor([0.01, 0.5, 0.99], device=token_rms.device))
    return {
        "mean_to_std_p50": float(mean_to_std.median()),
        "mean_to_std_p99": float(torch.quantile(mean_to_std, 0.99)),
        "token_rms_spread_high": float(rms_quantiles[2] / rms_quantiles[1]),
        "token_rms_spread_low": float(rms_quantiles[1] / rms_quantiles[0]),
        "max_abs_to_rms": float(magnitude.max()) / rms,
        "beyond_3_rms": float((magnitude > 3.0 * rms).float().mean()),
        "beyond_6_rms": float((magnitude > 6.0 * rms).float().mean()),
        "channel_rms_spread": float(channel_rms.max() / channel_rms.median().clamp(min=1e-12)),
    }


class NormStatisticsCallback(L.Callback):
    """
    Measures once per epoch what every LayerNorm of every seed's policy receives, for a later choice of norm
    (RMSNorm, DyT): the statistics of NORM_DEFINITIONS per norm, in norm_statistics.jsonl in the run dir, and per part
    (vision_encoder, bev_encoder, planner, other) the largest over its norms as W&B scalars norm/<part>/<statistic>,
    the seeds' mean. A norm called several times in the forward (frames, flow steps) reports the mean of its calls.

    One eval-mode forward without gradients on the uncompiled policy and the first rows of seed 0's share of the first
    loaded batch, with the fused kernels off, so the planner's adaptive norms call their LayerNorms. Monitoring only;
    a failure warns and training goes on.
    """

    def __init__(self, output_dir: Path | None = None) -> None:
        """
        Initializes the callback.

        Args:
            output_dir: where norm_statistics.jsonl goes; None for the run dir.
        """
        self._output_dir = output_dir
        self._batch: tuple[Any, Any] | None = None

    @override
    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: STEP_OUTPUT,
        batch: TrainingBatch,
        batch_idx: int,
    ) -> None:
        """Keep the first rows of seed 0's share of the first loaded batch for the whole run."""
        del outputs, batch_idx
        if self._batch is None and trainer.is_global_zero:
            seed_rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            start = seed_rows.start or 0
            rows = slice(start, min(seed_rows.stop, start + _MAX_ROWS))
            self._batch = (
                batch.features.apply(lambda tensor: tensor[rows].clone()),
                batch.navigation.apply(lambda tensor: tensor[rows].clone()),
            )

    def _measure(self, policy: nn.Module, trainer: L.Trainer) -> dict[str, dict[str, float]]:
        """
        One forward of a seed's policy with a hook on every LayerNorm.

        Args:
            policy: the seed's uncompiled policy.
            trainer: the trainer, for its precision context.

        Returns:
            per norm name the mean of its calls' statistics.
        """
        assert self._batch is not None
        calls: dict[str, list[dict[str, float]]] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def keep(name: str) -> Callable[[nn.Module, tuple[Any, ...]], None]:
            def hook(module: nn.Module, inputs: tuple[Any, ...]) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].numel():
                    calls.setdefault(name, []).append(_norm_input_statistics(cast(nn.LayerNorm, module), inputs[0]))

            return hook

        for name, module in cast("list[tuple[str, nn.Module]]", list(policy.named_modules())):  # pyright: ignore[reportUnknownArgumentType]
            if isinstance(module, nn.LayerNorm):
                handles.append(module.register_forward_pre_hook(keep(name)))
        features, navigation = self._batch
        policy.eval()
        try:
            with torch.no_grad(), trainer.precision_plugin.train_step_context(), native_functions():
                policy.forward(features, navigation)
        finally:
            for handle in handles:
                handle.remove()
            policy.train()
        return {
            name: {statistic: sum(call[statistic] for call in measured) / len(measured) for statistic in measured[0]}
            for name, measured in calls.items()
        }

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Measure every seed, append the epoch's line and log the worst norm per part; a failure only warns."""
        if self._batch is None or not trainer.is_global_zero:
            return
        try:
            seeds = [
                self._measure(cast(nn.Module, getattr(policy_module, "_orig_mod", policy_module)), trainer)
                for policy_module in cast(SeededTrainingModule, pl_module).policies
            ]
        except Exception:
            logger.warning(f"Norm statistics of epoch {trainer.current_epoch} failed; training goes on", exc_info=True)
            return
        self._append(
            {
                "type": "epoch",
                "epoch": trainer.current_epoch,
                "global_step": trainer.global_step,
                "seeds": [{"seed": seed, "norms": norms} for seed, norms in enumerate(seeds)],
            },
        )
        per_seed: dict[str, list[float]] = {}
        for norms in seeds:
            worst: dict[str, float] = {}
            for name, statistics in norms.items():
                part = next((part for fragment, part in _NORM_GROUPS if fragment in name), "other")
                for statistic, value in statistics.items():
                    key = f"norm/{part}/{statistic}"
                    worst[key] = max(worst.get(key, -math.inf), value)
            for key, value in worst.items():
                per_seed.setdefault(key, []).append(value)
        metrics = {key: sum(values) / len(values) for key, values in per_seed.items()}
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]

    def _append(self, line: dict[str, Any]) -> None:
        """
        Append the epoch's line, after the header when the file is new.

        Args:
            line: the epoch's record.
        """
        if self._output_dir is None:
            from py123d_garage.common.config_help.config_handling import run_dir

            self._output_dir = run_dir()
        path = self._output_dir / NORM_FILE_NAME
        with path.open("a") as file:
            if file.tell() == 0:
                file.write(json.dumps({"type": "header", "definitions": NORM_DEFINITIONS}) + "\n")
            file.write(json.dumps(_round_all(line)) + "\n")
