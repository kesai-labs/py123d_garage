# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""BEVFormer's training callbacks: deformable sampling health, fusion update sizes, learned embedding statistics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import lightning as L
import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import nn
from typing_extensions import override

from py123d_garage.api.training_module import SeededTrainingModule, TrainingBatch
from py123d_garage.policy.base_bev.training_callbacks import embedding_statistics
from py123d_garage.policy.bevformer.bev_encoder import BevEncoder, FusionLayer

if TYPE_CHECKING:
    from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy

# Batch rows measured, as the attention statistics.
_MAX_ROWS = 2


class DeformableSamplingCallback(L.Callback):
    """
    Logs, per fusion layer and image level, how the spatial cross-attention's deformable sampling uses that level.

    metric/deformable_level_weight_l<layer>_level<level>: the share of the softmax attention weight the level receives,
    over the queries a view sees (pillar heights the view does not see get no weight). A level near 0 is dead.
    metric/deformable_off_image_l<layer>_level<level>: the share of the level's attention weight on samples outside the
    image, which read zeros; metric/deformable_off_image_samples_l<layer>_level<level>: the same unweighted, over the
    samples of reference points the view sees. Flat or falling over the epochs is healthy; at init about 3, 5, 10 and
    20 % from the finest level to the coarsest on reference points spread over the lower half of the image.
    metric/deformable_reach_px_l<layer>_level<level>: the attention-weighted distance of the level's samples from their
    reference point, in the level's pixels: how far a BEV cell looks around its pillar. Set at init by the start
    pattern (spatial_points_start_near), whose bias barely moves in training; the query-dependent part does.
    metric/deformable_content_offset_px_l<layer>_level<level>: the mean length of that query-dependent part (the offset
    minus the sampling offsets' bias), 0 at init: how much a cell moves its samples by what it sees. It grows when the
    offsets learn and stays near 0 when they do not.
    metric/deformable_entropy_l<layer>: the attention entropy over all samples of a head, 1 for uniform weights (the
    init), lower when a head concentrates; metric/deformable_top_weight_l<layer>: the top sample's weight, 1 / samples
    at init.
    Means over the seeds. Measured on rank 0 at the end of every epoch, in eval mode without gradients, on the first
    rows of seed 0's share of the first loaded batch.
    """

    def __init__(self) -> None:
        """Initializes the callback without a batch."""
        self._features: Any = None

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
        if self._features is None and trainer.is_global_zero:
            seed_rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            start = seed_rows.start or 0
            rows = slice(start, min(seed_rows.stop, start + _MAX_ROWS))
            self._features = batch.features.apply(lambda tensor: tensor[rows].clone())

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Run every seed's BEV encoder on the kept rows, collect the sampling statistics and log their means."""
        if self._features is None or not trainer.is_global_zero:
            return
        per_seed: list[list[torch.Tensor]] = []
        num_points = 0
        for policy_module in cast(SeededTrainingModule, pl_module).policies:
            policy = cast("BevformerPolicy", getattr(policy_module, "_orig_mod", policy_module))
            attentions = [
                cast(FusionLayer, layer).spatial_cross_attention.deformable_attention
                for layer in policy.bev_encoder.fusion_layers
            ]
            num_points = attentions[0].num_points
            for attention in attentions:
                attention.sampling_statistics = []
            policy.eval()
            try:
                with torch.no_grad(), trainer.precision_plugin.train_step_context():
                    policy.encode(self._features)
                per_seed.append(
                    [
                        torch.stack(cast(list[torch.Tensor], attention.sampling_statistics)).sum(0)
                        for attention in attentions
                    ],
                )
            finally:
                for attention in attentions:
                    attention.sampling_statistics = None
                policy.train()
        metrics: dict[str, torch.Tensor] = {}
        for layer, layer_sums in enumerate(zip(*per_seed, strict=True)):
            weight, pairs, off_weight, samples, off_samples, reach, content, entropy, top = torch.stack(
                layer_sums,
            ).unbind(1)
            level_weight = (weight / pairs.clamp(min=1.0)).mean(0)
            off_image = (off_weight / weight.clamp(min=1e-12)).mean(0)
            off_image_samples = (off_samples / samples.clamp(min=1.0)).mean(0)
            level_reach = (reach / weight.clamp(min=1e-12)).mean(0)
            level_content = (content / samples.clamp(min=1.0)).mean(0)
            num_samples = level_weight.shape[0] * num_points
            heads_pairs = pairs[:, 0].clamp(min=1.0)
            metrics[f"metric/deformable_entropy_l{layer}"] = (
                entropy.sum(1) / heads_pairs / torch.log(torch.tensor(float(num_samples)))
            ).mean()
            metrics[f"metric/deformable_top_weight_l{layer}"] = (top.sum(1) / heads_pairs).mean()
            for level in range(level_weight.shape[0]):
                metrics[f"metric/deformable_level_weight_l{layer}_level{level}"] = level_weight[level]
                metrics[f"metric/deformable_off_image_l{layer}_level{level}"] = off_image[level]
                metrics[f"metric/deformable_off_image_samples_l{layer}_level{level}"] = off_image_samples[level]
                metrics[f"metric/deformable_reach_px_l{layer}_level{level}"] = level_reach[level]
                metrics[f"metric/deformable_content_offset_px_l{layer}_level{level}"] = level_content[level]
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]


_FUSION_SUBLAYERS = ("spatial_cross_attention", "self_attention", "feed_forward")


class FusionUpdateCallback(L.Callback):
    """
    Logs, per fusion layer, how large each sublayer's update is against the residual stream it is added to, and how
    the stream grows through the layers: what a deeper or wider BEV encoder changes first.

    metric/fusion_update_to_stream_l<layer>_<sublayer>: the rms of the sublayer's update over the rms of the stream it
    is added to, sublayer spatial_cross_attention, self_attention or feed_forward (the self-attention and feed-forward
    streams include the registers). metric/fusion_update_to_stream_max: the largest of them.
    metric/fusion_stream_rms_l<layer>: the stream's rms entering the layer; metric/fusion_stream_rms_out: entering the
    final norm. Means over the seeds. Measured on rank 0 at the end of every epoch, in eval mode without gradients, on
    the first rows of seed 0's share of the first loaded batch.
    """

    def __init__(self) -> None:
        """Initializes the callback without a batch."""
        self._features: Any = None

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
        if self._features is None and trainer.is_global_zero:
            seed_rows = cast(SeededTrainingModule, pl_module).seed_rows(0)
            start = seed_rows.start or 0
            rows = slice(start, min(seed_rows.stop, start + _MAX_ROWS))
            self._features = batch.features.apply(lambda tensor: tensor[rows].clone())

    @staticmethod
    def _measure(policy: BevformerPolicy, features: Any, trainer: L.Trainer) -> dict[str, float]:
        """
        Run one seed's BEV encoder on the kept rows with hooks on each sublayer's norm (the stream before the update)
        and on its output (the update).

        Args:
            policy: the seed's policy.
            features: the kept rows.
            trainer: the trainer, for its precision context.

        Returns:
            the seed's statistics by name.
        """
        statistics: dict[str, float] = {}
        streams: dict[tuple[int, str], torch.Tensor] = {}
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def rms(tensor: torch.Tensor) -> float:
            return float(tensor.detach().float().square().mean().sqrt())

        def keep_stream(layer: int, sublayer: str) -> Any:
            def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                del module
                streams[(layer, sublayer)] = inputs[0].detach()
                if sublayer == _FUSION_SUBLAYERS[0]:
                    statistics[f"metric/fusion_stream_rms_l{layer}"] = rms(inputs[0])

            return hook

        def keep_update(layer: int, sublayer: str) -> Any:
            def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
                del module, inputs
                stream = streams.pop((layer, sublayer))
                statistics[f"metric/fusion_update_to_stream_l{layer}_{sublayer}"] = rms(output) / max(
                    rms(stream),
                    1e-12,
                )

            return hook

        def keep_output(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            del module
            statistics["metric/fusion_stream_rms_out"] = rms(inputs[0])

        encoder = policy.bev_encoder
        if not encoder.fusion_layers[0].pre_norm:
            # Post-norm layers have no norm in front of a sublayer to read the stream from.
            return statistics
        for layer, fusion_layer in enumerate(cast("list[FusionLayer]", list(encoder.fusion_layers))):
            block = fusion_layer.self_attention_block
            norms = (fusion_layer.spatial_norm, block.self_attention_norm, block.feedforward_norm)
            outputs = (
                fusion_layer.spatial_cross_attention,
                block.self_attention_dropout,
                block.feedforward_output_dropout,
            )
            for sublayer, norm, output in zip(_FUSION_SUBLAYERS, norms, outputs, strict=True):
                handles.append(norm.register_forward_pre_hook(keep_stream(layer, sublayer)))
                handles.append(output.register_forward_hook(keep_update(layer, sublayer)))
        handles.append(encoder.fusion_output_norm.register_forward_pre_hook(keep_output))
        policy.eval()
        try:
            with torch.no_grad(), trainer.precision_plugin.train_step_context():
                policy.encode(features)
        finally:
            for handle in handles:
                handle.remove()
            policy.train()
        updates = [value for key, value in statistics.items() if key.startswith("metric/fusion_update_to_stream_l")]
        if updates:
            statistics["metric/fusion_update_to_stream_max"] = max(updates)
        return statistics

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Measure every seed's BEV encoder on the kept rows and log the seeds' means."""
        if self._features is None or not trainer.is_global_zero:
            return
        per_seed: dict[str, list[float]] = {}
        for policy_module in cast(SeededTrainingModule, pl_module).policies:
            policy = cast("BevformerPolicy", getattr(policy_module, "_orig_mod", policy_module))
            for name, value in self._measure(policy, self._features, trainer).items():
                per_seed.setdefault(name, []).append(value)
        metrics = {name: sum(values) / len(values) for name, values in per_seed.items()}
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]


class EmbeddingStatisticsCallback(L.Callback):
    """
    Logs embedding_statistics of the BEV encoder's learned embeddings and queries once per epoch, as the seeds' mean:
    embedding/<name>/<statistic> for bev_position_embedding and bev_queries (on the BEV grid) and frame_embedding.

    The start is each seed's embedding when the training starts, so a resumed training compares with its resume point.
    Read with weight_norm/bev_encoder.<name>: an additive embedding that keeps a cosine to its start near 1 at a norm
    far above the one a run with a small start reaches is still its random start, not a learned embedding.
    """

    def __init__(self) -> None:
        """Initializes the callback without the starts."""
        self._starts: list[dict[str, torch.Tensor]] = []

    @staticmethod
    def _embeddings(bev_encoder: BevEncoder) -> dict[str, tuple[torch.Tensor, tuple[int, int] | None]]:
        """
        The encoder's learned embeddings and queries with their grid.

        Args:
            bev_encoder: a seed's BEV encoder

        Returns:
            per name the embedding, one row per token, and its grid or None.
        """
        return {
            "bev_position_embedding": (bev_encoder.bev_position_embedding.detach(), bev_encoder.bev_shape),
            "bev_queries": (bev_encoder.bev_queries.detach(), bev_encoder.bev_shape),
            "frame_embedding": (bev_encoder.frame_embedding.detach().flatten(1), None),
        }

    @override
    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Keep every seed's embeddings as they start."""
        if not trainer.is_global_zero:
            return
        for policy_module in cast(SeededTrainingModule, pl_module).policies:
            policy = cast("BevformerPolicy", getattr(policy_module, "_orig_mod", policy_module))
            self._starts.append(
                {
                    name: embedding.float().cpu().clone()
                    for name, (embedding, _) in self._embeddings(policy.bev_encoder).items()
                },
            )

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Measure every seed's embeddings against their starts and log the seeds' means."""
        if not self._starts or not trainer.is_global_zero:
            return
        per_seed: dict[str, list[float]] = {}
        for policy_module, starts in zip(cast(SeededTrainingModule, pl_module).policies, self._starts, strict=True):
            policy = cast("BevformerPolicy", getattr(policy_module, "_orig_mod", policy_module))
            for name, (embedding, grid) in self._embeddings(policy.bev_encoder).items():
                for statistic, value in embedding_statistics(embedding.cpu(), starts[name], grid).items():
                    per_seed.setdefault(f"embedding/{name}/{statistic}", []).append(value)
        metrics = {key: sum(values) / len(values) for key, values in per_seed.items()}
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, rank_zero_only=True)  # pyright: ignore[reportUnknownMemberType]
