# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
DETR box decoder: learned queries read context tokens and are matched to the labelled boxes.

Every decoder layer's queries are scored with the shared heads (DETR's auxiliary losses), and in training noised copies
of the labelled boxes, in groups, are decoded back to their boxes without matching (DN-DETR, Li et al. 2022), which
steadies the early matching.

By DetrConfig.frames the decoder predicts the current camera row's boxes, every row's (one query group per row, each
matched on its own), or one tube per agent (one query, a class, and a box in every row, matched once over the rows that
see the agent).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import cast

import jaxtyping as jt
import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from py123d_garage.common.config_help.import_string import import_class
from py123d_garage.common.linear_assignment import batched_linear_assignment
from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig, DetrConfig, DetrFrames
from py123d_garage.datatypes.tensor import TensorBundle
from py123d_garage.policy.base_bev.blocks.transformer_decoder_layer import CrossAttentionDecoderLayer

# Units of the regressed (length, width, sin yaw, cos yaw, speed) after the position: meters and m/s per unit of network
# output and of the loss, fixed so the decoder does not depend on the BEV range.
_SIZE_HEADING_SPEED_SCALES = (5.0, 5.0, 1.0, 1.0, 10.0)
# Box centers nearer than this count as this far in the log range, so a box on the ego does not reach log(0).
_MIN_RANGE_M = 1.0
# Upper edges of the label distances the center error is reported in; the last band is everything beyond.
_METRIC_RANGE_BANDS_M = (30.0, 60.0)
# Smallest box extent and speed the denoising noise scales with, so a pole or a parked car still moves.
_MIN_NOISE_EXTENT_M = 1.0
_MIN_NOISE_SPEED_MPS = 1.0
# Smallest factor the noise may scale a box's length and width by.
_MIN_NOISE_SIZE_FACTOR = 0.1


@dataclass(frozen=True)
class DetrBoxLabels(TensorBundle):
    """
    The labelled boxes of a sample in fixed slots per frame, padded with the no-object class: one frame (the current
    camera row), or one per camera row, oldest first; in a tube a slot is one agent in every row.
    """

    # Detection class per frame and slot; num_box_classes (no object) on the padding slots.
    detr_box_classes: jt.Int64[torch.Tensor, "*batch frames slots"]
    # (x, y, length, width, yaw, speed) per frame and slot in meters, radians and m/s in the ego frame; zero on padding.
    detr_boxes: jt.Float[torch.Tensor, "*batch frames slots 6"]
    # False where the source annotates no boxes: unknown, not empty, so the sample adds no box loss.
    detr_has_box_annotations: jt.Bool[torch.Tensor, "*batch"]


@dataclass(frozen=True)
class _RowLabels:
    """DetrBoxLabels with every frame a row of its own, the layout the matching and the denoising read."""

    detr_box_classes: jt.Int64[torch.Tensor, "rows slots"]
    detr_boxes: jt.Float[torch.Tensor, "rows slots 6"]
    detr_has_box_annotations: jt.Bool[torch.Tensor, " rows"]


@dataclass(frozen=True)
class DetrBoxPrediction(TensorBundle):
    """The DETR decoder's output per query."""

    # Class logits of the last layer per frame; the last class is no object. A tube has one class for all frames.
    detr_class_logits: jt.Float[torch.Tensor, "*batch class_frames queries classes_and_none"]
    # The last layer's regressed box per frame in the loss units: the position, as (x, y) or (cos azimuth, sin azimuth,
    # log range), then length, width, sin yaw, cos yaw and speed; DetrDecoder.box_centers_m turns it into meters.
    detr_boxes: jt.Float[torch.Tensor, "*batch frames queries columns"]
    # The same of every earlier layer, first layer first, for the auxiliary losses; None with one layer or without them.
    detr_aux_class_logits: jt.Float[torch.Tensor, "*batch layers class_frames queries classes_and_none"] | None = None
    detr_aux_boxes: jt.Float[torch.Tensor, "*batch layers frames queries columns"] | None = None
    # The projected context tokens, which the denoising queries read in the loss; None without denoising.
    detr_context: jt.Float[torch.Tensor, "*batch tokens embed"] | None = None


def _assign_slots(
    cost: jt.Float[torch.Tensor, "batch queries slots"],
    valid: jt.Bool[torch.Tensor, "batch slots"],
) -> jt.Int64[torch.Tensor, "batch queries"]:
    """
    Hungarian matching of the queries to the labelled slots, every query to a slot.

    A slot without a box costs every query the same, so the boxes are matched as if it were not there: the slots are
    the assignment's rows, the labelled ones first, and the empty ones only take the queries left over. A square
    matrix's last rows search the longest paths, so solving only the labelled rows is far cheaper.

    Args:
        cost: each query's cost for each slot; the empty slots' entries are ignored.
        valid: which slots hold a box.

    Returns:
        each query's slot.
    """
    _, num_queries, num_slots = cost.shape
    assert num_queries == num_slots, f"as many queries as slots, got {num_queries} and {num_slots}"
    order = torch.sort((~valid).to(torch.uint8), dim=1, stable=True).indices
    slot_cost = (
        cost.masked_fill(~valid[:, None, :], 0.0)
        .transpose(1, 2)
        .gather(
            1,
            order[..., None].expand(-1, -1, num_queries),
        )
    )
    _, slot_queries = batched_linear_assignment(slot_cost, valid.sum(dim=1))
    return torch.empty_like(order).scatter_(1, slot_queries, order)


class DetrDecoder(nn.Module):
    """Learned box queries, transformer decoder layers over the context tokens, and a class and a box head."""

    def __init__(self, config: BevPolicyConfig, detr_config: DetrConfig, in_channels: int) -> None:
        """
        Initializes the projection of the context tokens, one query per label slot, the decoder layers, the heads and
        the embedding of the denoising queries.

        Args:
            config: BEV policy config.
            detr_config: the decoder's options.
            in_channels: width of the context tokens.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        act_layer = import_class(config.head_activation, nn.Module)
        self._loss_config = config.loss_config
        self._detr_config = detr_config
        # The speed enters the box loss only where the labels carry it, with the box velocity head.
        self._regress_speed = config.box_detection_config.predict_box_velocity
        embed_dims = detr_config.embed_dims
        self.num_classes = config.box_detection_config.num_box_classes
        self._tube = detr_config.frames == DetrFrames.tube
        self.num_frames = 1 if detr_config.frames == DetrFrames.current else config.camera_config.num_camera_rows
        self.context_projection = nn.Linear(in_channels, embed_dims)
        self.queries = nn.Parameter(0.02 * torch.randn(config.box_detection_config.max_num_boxes, embed_dims))
        # The query groups' camera row, zero at the start; per_frame only.
        self.frame_embedding: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.num_frames, 1, embed_dims))
            if detr_config.frames == DetrFrames.per_frame
            else None
        )
        self.layers = nn.ModuleList(
            [
                # Cross-attention first, per-head query and key norms, a SwiGLU feed-forward.
                CrossAttentionDecoderLayer(
                    embed_dims,
                    detr_config.num_heads,
                    dim_feedforward=detr_config.feedforward_channels or 2 * embed_dims,
                    dropout=detr_config.dropout,
                )
                for _ in range(detr_config.num_decoder_layers)
            ],
        )
        # One norm and one pair of heads for every layer's queries, as DETR's auxiliary losses share them.
        self.norm = nn.LayerNorm(embed_dims)
        self.class_head = nn.Linear(embed_dims, self.num_classes + 1)
        # Position columns: (x, y), or (cos azimuth, sin azimuth, log range) in the polar form.
        self._num_position_columns = 3 if detr_config.polar_position else 2
        num_box_columns = self._num_position_columns + len(_SIZE_HEADING_SPEED_SCALES)
        self._num_box_columns = num_box_columns
        # A tube query regresses its box in every frame.
        self.box_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            act_layer(),
            nn.Linear(embed_dims, embed_dims),
            act_layer(),
            nn.Linear(embed_dims, num_box_columns * (self.num_frames if self._tube else 1)),
        )
        self._heading_columns = slice(self._num_position_columns + 2, self._num_position_columns + 4)
        # Position, size and heading enter the matching cost, without the speed; the heading only if match_heading.
        self._matched_columns = self._heading_columns.stop if detr_config.match_heading else self._heading_columns.start
        heading_classes = torch.ones(self.num_classes + 1, dtype=torch.bool)
        if detr_config.heading_classes is not None:
            heading_classes[:] = False
            heading_classes[detr_config.heading_classes] = True
        self.register_buffer("heading_classes", heading_classes, persistent=False)
        class_weights = torch.ones(self.num_classes + 1)
        class_weights[-1] = detr_config.no_object_weight
        self.register_buffer("class_weights", class_weights, persistent=False)
        # A denoising query is its (noised) class's embedding plus an embedding of its noised box in the loss units.
        self.denoising_class_embedding: nn.Embedding | None = None
        self.denoising_box_embedding: nn.Sequential | None = None
        if detr_config.num_denoising_groups:
            self.denoising_class_embedding = nn.Embedding(self.num_classes, embed_dims)
            # At the learned queries' scale (0.02), not nn.Embedding's N(0, 1), ~50x larger, which the pre-norm layers would
            # barely move while they overwrite the learned queries.
            nn.init.normal_(self.denoising_class_embedding.weight, std=0.02)
            self.denoising_box_embedding = nn.Sequential(
                nn.Linear(num_box_columns, embed_dims),
                act_layer(),
                nn.Linear(embed_dims, embed_dims),
            )

    @override
    def forward(self, context_tokens: jt.Float[torch.Tensor, "batch tokens embed"]) -> DetrBoxPrediction:
        """
        Predicts a class and a box from every query after every layer.

        Args:
            context_tokens: the tokens the queries read.

        Returns:
            the last layer's class logits and boxes in the loss units, the earlier layers' for the auxiliary losses,
            and the projected context for the denoising queries.
        """
        context = self.context_projection(context_tokens)
        queries = self.queries.to(context.dtype)
        if self.frame_embedding is not None:
            # Every frame's group of the shared queries, frames one after another.
            queries = (queries[None] + self.frame_embedding.to(context.dtype)).flatten(0, 1)
        class_logits, flat_boxes = self._decode(queries.expand(context.shape[0], -1, -1), context)
        class_logits = [self._by_frame(logits, per_query=self._tube) for logits in class_logits]
        boxes = [self._by_frame(layer_boxes, per_query=False) for layer_boxes in flat_boxes]
        detr = self._detr_config
        aux = detr.aux_loss and len(class_logits) > 1
        return DetrBoxPrediction(
            detr_class_logits=class_logits[-1],
            detr_boxes=boxes[-1],
            detr_aux_class_logits=torch.stack(class_logits[:-1], dim=1) if aux else None,
            detr_aux_boxes=torch.stack(boxes[:-1], dim=1) if aux else None,
            detr_context=context if detr.num_denoising_groups else None,
        )

    def _by_frame(
        self,
        outputs: jt.Float[torch.Tensor, "batch queries channels"],
        per_query: bool,
    ) -> jt.Float[torch.Tensor, "batch frames slots out_channels"]:
        """
        One layer's head outputs per frame and slot.

        Args:
            outputs: the head's output per query; a tube's box head gives every frame's box of a query side by side.
            per_query: one output per query for all frames, as a tube's class.

        Returns:
            the outputs, one frame for a per-query output.
        """
        batch, num_queries, channels = outputs.shape
        if not self._tube:
            return outputs.view(batch, self.num_frames, -1, channels)
        if per_query:
            return outputs[:, None]
        return outputs.view(batch, num_queries, self.num_frames, -1).transpose(1, 2)

    def _decode(
        self,
        queries: jt.Float[torch.Tensor, "rows queries embed"],
        context: jt.Float[torch.Tensor, "batch tokens embed"],
        self_attention_mask: jt.Bool[torch.Tensor, "rows 1 queries queries"] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Runs the decoder layers and scores the queries after each.

        Args:
            queries: the queries.
            context: the projected context tokens.
            self_attention_mask: True where a query may attend to another, per row, (batch, 1, queries, queries);
                None for none.

        Returns:
            per layer, first first, the class logits and the boxes in the loss units.
        """
        class_logits: list[torch.Tensor] = []
        boxes: list[torch.Tensor] = []
        # Each query's starting embedding is its position, re-added in every layer as DETR's query_pos, so a query's
        # identity does not fade from the residual stream.
        position = queries
        for layer in self.layers:
            queries = layer(queries, context, tgt_mask=self_attention_mask, query_position=position)
            normalized = self.norm(queries)
            class_logits.append(self.class_head(normalized))
            hidden = cast(nn.Sequential, self.box_head[:-1])(normalized)
            # The last projection in fp32: in bf16 a log range of 8 to 11 steps by 0.3 m at 20 m and 1.9 m at 60 m.
            with torch.autocast(hidden.device.type, enabled=False):
                boxes.append(self.box_head[-1](hidden.float()))
        return class_logits, boxes

    def _targets(
        self,
        boxes: jt.Float[torch.Tensor, "*batch slots 6"],
    ) -> jt.Float[torch.Tensor, "*batch slots columns"]:
        """
        The labelled boxes in the loss units of the box head.

        Args:
            boxes: (x, y, length, width, yaw, speed) per slot in meters, radians and m/s.

        Returns:
            the position (x, y) over position_scale_m, or (cos, sin) of the azimuth over azimuth_scale_rad and the log
            range over log_range_scale, then length and width over 5 m, sin and cos of the yaw, and speed over 10 m/s.
        """
        detr = self._detr_config
        x, y = boxes[..., 0].float(), boxes[..., 1].float()
        if detr.polar_position:
            azimuth = torch.atan2(y, x)
            position = [
                torch.cos(azimuth) / detr.azimuth_scale_rad,
                torch.sin(azimuth) / detr.azimuth_scale_rad,
                torch.log(torch.hypot(x, y).clamp(min=_MIN_RANGE_M)) / detr.log_range_scale,
            ]
        else:
            position = [x / detr.position_scale_m, y / detr.position_scale_m]
        yaw = boxes[..., 4].float()
        rest = torch.stack(
            [boxes[..., 2].float(), boxes[..., 3].float(), torch.sin(yaw), torch.cos(yaw), boxes[..., 5].float()],
            dim=-1,
        ) / torch.tensor(_SIZE_HEADING_SPEED_SCALES, device=boxes.device)
        return torch.cat([torch.stack(position, dim=-1), rest], dim=-1)

    def box_centers_m(
        self,
        boxes: jt.Float[torch.Tensor, "*batch queries columns"],
    ) -> jt.Float[torch.Tensor, "*batch queries 2"]:
        """
        The predicted box centers in meters in the ego frame.

        Args:
            boxes: predicted boxes in the loss units.

        Returns:
            (x, y) per query.
        """
        detr = self._detr_config
        if not detr.polar_position:
            return boxes[..., :2] * detr.position_scale_m
        azimuth = torch.atan2(boxes[..., 1], boxes[..., 0])
        distance = torch.exp(boxes[..., 2] * detr.log_range_scale)
        return torch.stack([distance * torch.cos(azimuth), distance * torch.sin(azimuth)], dim=-1)

    def _match(
        self,
        class_logits: jt.Float[torch.Tensor, "batch queries classes_and_none"],
        boxes: jt.Float[torch.Tensor, "batch queries columns"],
        labels: _RowLabels,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Hungarian matching of the queries to the labelled boxes, as in DETR.

        The cost of a query and a box is loss_weight_detr_class_to_box times minus the query's probability of the box's
        class plus the L1 distance of position, size and, with match_heading, heading in the loss units.

        Args:
            class_logits: one layer's class logits.
            boxes: the same layer's boxes in the loss units.
            labels: the padded labelled boxes.

        Returns:
            each query's slot, whether that slot holds a box, the boxes in the loss units, and whether each slot holds an
            annotated box.
        """
        logits = class_logits.float()
        boxes = boxes.float()
        classes = labels.detr_box_classes
        targets = self._targets(labels.detr_boxes)
        valid = (classes < self.num_classes) & labels.detr_has_box_annotations[:, None]
        with torch.no_grad():
            class_cost = -logits.softmax(dim=-1).gather(2, classes[:, None, :].expand(-1, logits.shape[1], -1))
            box_cost = torch.cdist(boxes[..., : self._matched_columns], targets[..., : self._matched_columns], p=1)
            # The matching depends on the class-to-box ratio of the loss weights only.
            cost = self._loss_config.loss_weight_detr_class_to_box * class_cost + box_cost
            # The assignment kernel never finishes on a non-finite cost, which a diverged step would hand it.
            matched_slots = _assign_slots(torch.nan_to_num(cost), valid)
        matched = valid.gather(1, matched_slots)
        return matched_slots, matched, targets, valid

    def _box_errors(
        self,
        boxes: jt.Float[torch.Tensor, "*batch queries columns"],
        targets: jt.Float[torch.Tensor, "*batch queries columns"],
        classes: jt.Int64[torch.Tensor, "*batch queries"],
    ) -> jt.Float[torch.Tensor, "*batch queries"]:
        """
        The L1 error of each query's box against its target in the loss units.

        Args:
            boxes: the predicted boxes.
            targets: each query's target box.
            classes: each query's target class; the heading counts only for the heading classes, the speed only with
                the box velocity head.

        Returns:
            the summed error per query.
        """
        column_errors = (boxes - targets).abs()
        # heading_classes is all true by default.
        has_heading = cast(torch.Tensor, self.heading_classes)[classes][..., None].to(column_errors.dtype)
        heading = self._heading_columns
        speed_errors = column_errors[..., heading.stop :].sum(dim=-1) if self._regress_speed else 0.0
        return (
            column_errors[..., : heading.start].sum(dim=-1)
            + (column_errors[..., heading] * has_heading).sum(dim=-1)
            + speed_errors
        )

    def _matched_losses(
        self,
        class_logits: jt.Float[torch.Tensor, "batch queries classes_and_none"],
        boxes: jt.Float[torch.Tensor, "batch queries columns"],
        labels: _RowLabels,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        One layer's class and box losses after its own Hungarian matching.

        Args:
            class_logits: the layer's class logits.
            boxes: the layer's boxes in the loss units.
            labels: the padded labelled boxes.

        Returns:
            the class-weighted cross-entropy over all queries and the L1 of the matched queries' boxes per labelled box.
        """
        class_weights = cast(torch.Tensor, self.class_weights)
        logits = class_logits.float()
        matched_slots, matched, targets, _ = self._match(class_logits, boxes, labels)
        annotated = labels.detr_has_box_annotations[:, None]
        matched_classes = torch.where(
            matched,
            labels.detr_box_classes.gather(1, matched_slots),
            torch.full_like(matched_slots, self.num_classes),
        )
        matched_targets = targets.gather(1, matched_slots[..., None].expand(-1, -1, targets.shape[-1]))
        class_losses = F.cross_entropy(
            logits.flatten(0, 1),
            matched_classes.flatten(),
            weight=class_weights,
            reduction="none",
        ).view_as(matched_classes)
        loss_class = (class_losses * annotated).sum() / (class_weights[matched_classes] * annotated).sum().clamp(
            min=1e-6,
        )
        box_errors = self._box_errors(boxes.float(), matched_targets, matched_classes)
        loss_box = (box_errors * matched).sum() / matched.sum().clamp(min=1)
        return loss_class, loss_box

    def _frame_rows(self, labels: DetrBoxLabels) -> _RowLabels:
        """
        The labels with every frame a batch row of its own, frames of a sample one after another.

        Args:
            labels: the padded labelled boxes per frame.

        Returns:
            the labels of (batch x frames) rows.
        """
        num_frames = labels.detr_box_classes.shape[1]
        return _RowLabels(
            detr_box_classes=labels.detr_box_classes.flatten(0, 1),
            detr_boxes=labels.detr_boxes.flatten(0, 1),
            detr_has_box_annotations=labels.detr_has_box_annotations.repeat_interleave(num_frames),
        )

    def _tube_match(
        self,
        class_logits: jt.Float[torch.Tensor, "batch 1 queries classes_and_none"],
        boxes: jt.Float[torch.Tensor, "batch frames queries columns"],
        labels: DetrBoxLabels,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Hungarian matching of the tube queries to the agents, once over every frame.

        A query's cost for an agent is loss_weight_detr_class_to_box times minus its probability of the agent's class
        plus the L1 distance of position, size and, with match_heading, heading in the loss units, averaged over the
        frames that see the agent.

        Args:
            class_logits: one layer's class logits, one per query.
            boxes: the same layer's boxes per frame in the loss units.
            labels: the padded agents per frame.

        Returns:
            each query's slot, whether that slot holds an agent, the boxes per frame in the loss units, which frames see
            each slot's agent, and each slot's class.
        """
        logits = class_logits[:, 0].float()
        boxes = boxes.float()
        frame_classes = labels.detr_box_classes
        present = (frame_classes < self.num_classes) & labels.detr_has_box_annotations[:, None, None]
        # An agent has one class; no object where no frame sees it.
        classes = frame_classes.masked_fill(~present, self.num_classes).amin(dim=1)
        valid = present.any(dim=1)
        targets = self._targets(labels.detr_boxes)
        with torch.no_grad():
            class_cost = -logits.softmax(dim=-1).gather(2, classes[:, None, :].expand(-1, logits.shape[1], -1))
            columns = self._matched_columns
            frame_costs = torch.cdist(boxes[..., :columns].flatten(0, 1), targets[..., :columns].flatten(0, 1), p=1)
            frame_costs = frame_costs.view(*present.shape[:2], boxes.shape[2], -1) * present[:, :, None, :]
            box_cost = frame_costs.sum(dim=1) / present.sum(dim=1).clamp(min=1)[:, None, :]
            cost = self._loss_config.loss_weight_detr_class_to_box * class_cost + box_cost
            matched_slots = _assign_slots(torch.nan_to_num(cost), valid)
        matched = valid.gather(1, matched_slots)
        return matched_slots, matched, targets, present, classes

    def _tube_losses(
        self,
        class_logits: jt.Float[torch.Tensor, "batch 1 queries classes_and_none"],
        boxes: jt.Float[torch.Tensor, "batch frames queries columns"],
        labels: DetrBoxLabels,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        One layer's class and box losses of the tube queries after their matching.

        Args:
            class_logits: the layer's class logits, one per query.
            boxes: the layer's boxes per frame in the loss units.
            labels: the padded agents per frame.

        Returns:
            the class-weighted cross-entropy over all queries and the L1 of the matched queries' boxes per seen box.
        """
        class_weights = cast(torch.Tensor, self.class_weights)
        matched_slots, matched, targets, present, classes = self._tube_match(class_logits, boxes, labels)
        annotated = labels.detr_has_box_annotations[:, None]
        matched_classes = torch.where(
            matched,
            classes.gather(1, matched_slots),
            torch.full_like(matched_slots, self.num_classes),
        )
        class_losses = F.cross_entropy(
            class_logits[:, 0].float().flatten(0, 1),
            matched_classes.flatten(),
            weight=class_weights,
            reduction="none",
        ).view_as(matched_classes)
        loss_class = (class_losses * annotated).sum() / (class_weights[matched_classes] * annotated).sum().clamp(
            min=1e-6,
        )
        num_frames = boxes.shape[1]
        slots = matched_slots[:, None, :].expand(-1, num_frames, -1)
        matched_targets = targets.gather(2, slots[..., None].expand(-1, -1, -1, targets.shape[-1]))
        # A matched query's box counts in the frames that see its agent.
        seen = present.gather(2, slots) & matched[:, None, :]
        box_errors = self._box_errors(
            boxes.float(),
            matched_targets,
            matched_classes[:, None, :].expand(-1, num_frames, -1),
        )
        loss_box = (box_errors * seen).sum() / seen.sum().clamp(min=1)
        return loss_class, loss_box

    def _denoising_queries(
        self,
        labels: _RowLabels,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Noised copies of the labelled boxes, num_denoising_groups per sample, as queries.

        Each copy's center moves up to denoising_box_noise times the box's larger extent along x and y, its length and
        width scale by up to that share, its yaw turns by up to that share of pi and its speed changes by up to that
        share of itself; with denoising_label_noise its class is swapped for a random one.

        Args:
            labels: the padded labelled boxes.

        Returns:
            the queries, (batch x groups, slots, embed), whether each slot holds an annotated box, and each slot's
            class, both (batch x groups, slots).
        """
        detr = self._detr_config
        assert self.denoising_class_embedding is not None
        assert self.denoising_box_embedding is not None
        groups = detr.num_denoising_groups
        classes = labels.detr_box_classes.repeat_interleave(groups, dim=0)
        valid = (classes < self.num_classes) & labels.detr_has_box_annotations.repeat_interleave(groups, dim=0)[:, None]
        boxes = labels.detr_boxes.float().repeat_interleave(groups, dim=0)
        noise = 2.0 * torch.rand_like(boxes) - 1.0
        scale = detr.denoising_box_noise
        extent = boxes[..., 2:4].amax(dim=-1, keepdim=True).clamp(min=_MIN_NOISE_EXTENT_M)
        noised = torch.cat(
            [
                boxes[..., 0:2] + scale * noise[..., 0:2] * extent,
                boxes[..., 2:4] * (1.0 + scale * noise[..., 2:4]).clamp(min=_MIN_NOISE_SIZE_FACTOR),
                boxes[..., 4:5] + scale * math.pi * noise[..., 4:5],
                boxes[..., 5:6] + scale * noise[..., 5:6] * boxes[..., 5:6].abs().clamp(min=_MIN_NOISE_SPEED_MPS),
            ],
            dim=-1,
        )
        swapped = torch.rand(classes.shape, device=classes.device) < detr.denoising_label_noise
        random_classes = torch.randint_like(classes, self.num_classes)
        # Padding slots take class 0 for the embedding; their queries are masked and add no loss.
        noised_classes = torch.where(swapped, random_classes, classes).clamp(max=self.num_classes - 1)
        queries = self.denoising_class_embedding(noised_classes) + self.denoising_box_embedding(self._targets(noised))
        if self.frame_embedding is not None:
            # The rows are samples' frames one after another, each repeated per group.
            frames = torch.arange(len(classes), device=classes.device) // groups % self.num_frames
            queries = queries + self.frame_embedding[frames].to(queries.dtype)
        return queries, valid, classes

    def _denoising_losses(
        self,
        context: jt.Float[torch.Tensor, "batch tokens embed"],
        labels: DetrBoxLabels,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The class and box losses of the denoising queries, each decoded back to the box it was noised from.

        The groups are rows of their own, so no group sees another and the matching queries see none; inside a group a
        query sees the other boxes' queries and itself, never a padding slot's.

        Args:
            context: the projected context tokens.
            labels: the padded labelled boxes.

        Returns:
            the cross-entropy against the true classes and the L1 against the true boxes per noised box, averaged over
            the layers when aux_loss is on, else of the last layer.
        """
        detr = self._detr_config
        rows = self._frame_rows(labels)
        queries, valid, classes = self._denoising_queries(rows)
        num_rows, num_slots = valid.shape
        # True where a query may attend: a labelled slot's key, and a padding query's own, so no row is empty.
        allowed = valid[:, None, :] | torch.eye(num_slots, dtype=torch.bool, device=valid.device)
        # The context stays one row per sample: the cross-attention reads a sample's frames and groups, consecutive
        # rows, as one row of queries, so the image tokens are projected once, not once per group.
        class_logits, boxes = self._decode(queries.to(context.dtype), context, allowed[:, None])
        if not detr.aux_loss:
            class_logits, boxes = class_logits[-1:], boxes[-1:]
        targets = self._targets(rows.detr_boxes).repeat_interleave(detr.num_denoising_groups, dim=0)
        true_classes = classes.clamp(max=self.num_classes - 1)
        num_boxes = valid.sum().clamp(min=1)
        class_losses: list[torch.Tensor] = []
        box_losses: list[torch.Tensor] = []
        for layer_logits, layer_boxes in zip(class_logits, boxes, strict=True):
            class_loss = F.cross_entropy(layer_logits.float().flatten(0, 1), true_classes.flatten(), reduction="none")
            class_losses.append((class_loss.view(num_rows, num_slots) * valid).sum() / num_boxes)
            box_losses.append((self._box_errors(layer_boxes, targets, true_classes) * valid).sum() / num_boxes)
        return torch.stack(class_losses).mean(), torch.stack(box_losses).mean()

    def compute_loss(self, predictions: DetrBoxPrediction, labels: DetrBoxLabels) -> dict[str, torch.Tensor]:
        """
        Class and box losses after Hungarian matching of the queries to the labelled boxes, and those of the denoising
        queries.

        Samples without box annotations add nothing; the heading enters the box loss only for the heading classes. With
        aux_loss every layer is matched on its own and the losses are averaged over the layers, so more layers do not
        weigh more against the other heads. Every frame is matched on its own, a tube once over its frames.

        Args:
            predictions: the decoder's outputs.
            labels: the padded labelled boxes.

        Returns:
            loss_detr_class, the class-weighted cross-entropy over all queries, and loss_detr_box, the L1 of the
            matched queries' boxes in the loss units per labelled box; with denoising, loss_detr_denoising_class and
            loss_detr_denoising_box.
        """
        layers = [(predictions.detr_class_logits, predictions.detr_boxes)]
        if predictions.detr_aux_class_logits is not None and predictions.detr_aux_boxes is not None:
            layers += list(
                zip(predictions.detr_aux_class_logits.unbind(1), predictions.detr_aux_boxes.unbind(1), strict=True),
            )
        if self._tube:
            per_layer = [self._tube_losses(logits, boxes, labels) for logits, boxes in layers]
        else:
            # Every frame matched on its own.
            rows = self._frame_rows(labels)
            per_layer = [
                self._matched_losses(logits.flatten(0, 1), boxes.flatten(0, 1), rows) for logits, boxes in layers
            ]
        class_losses, box_losses = zip(*per_layer, strict=True)
        losses = {
            "loss_detr_class": torch.stack(class_losses).mean(),
            "loss_detr_box": torch.stack(box_losses).mean(),
        }
        if predictions.detr_context is not None:
            denoising_class, denoising_box = self._denoising_losses(predictions.detr_context, labels)
            losses["loss_detr_denoising_class"] = denoising_class
            losses["loss_detr_denoising_box"] = denoising_box
        return losses

    def compute_metrics(self, predictions: DetrBoxPrediction, labels: DetrBoxLabels) -> dict[str, torch.Tensor]:
        """
        The last layer's detection quality after the same matching as the loss.

        A query detects when its most likely class is an object class. Precision is the share of detecting queries
        matched to a box of that class, recall the share of boxes whose query detects their class; the center error is
        the mean distance of the matched queries' centers to their boxes, by the box's distance from the ego. All of
        them in the current frame: a tube after its matching over every frame, counting the agents the current frame
        sees.

        Args:
            predictions: the decoder's outputs.
            labels: the padded labelled boxes.

        Returns:
            detr_precision, detr_recall, detr_class_accuracy (of the matched queries) and detr_center_error_m_<band>.
        """
        with torch.no_grad():
            current_boxes = predictions.detr_boxes[:, -1]
            current_logits = predictions.detr_class_logits[:, -1]
            label_classes = labels.detr_box_classes[:, -1]
            label_boxes = labels.detr_boxes[:, -1]
            if self._tube:
                matched_slots, matched, _, present, _ = self._tube_match(
                    predictions.detr_class_logits,
                    predictions.detr_boxes,
                    labels,
                )
                valid = present[:, -1]
                matched = matched & valid.gather(1, matched_slots)
            else:
                current = _RowLabels(
                    detr_box_classes=label_classes,
                    detr_boxes=label_boxes,
                    detr_has_box_annotations=labels.detr_has_box_annotations,
                )
                matched_slots, matched, _, valid = self._match(current_logits, current_boxes, current)
            predicted_classes = current_logits.float().argmax(dim=-1)
            box_classes = label_classes.gather(1, matched_slots)
            annotated = labels.detr_has_box_annotations[:, None].expand_as(matched)
            detecting = (predicted_classes < self.num_classes) & annotated
            correct = matched & (predicted_classes == box_classes)
            metrics = {
                "detr_precision": (correct & detecting).sum() / detecting.sum().clamp(min=1),
                "detr_recall": correct.sum() / valid.sum().clamp(min=1),
                "detr_class_accuracy": correct.sum() / matched.sum().clamp(min=1),
            }
            label_centers = label_boxes[..., :2].float().gather(1, matched_slots[..., None].expand(-1, -1, 2))
            offsets = self.box_centers_m(current_boxes.float()) - label_centers
            errors = torch.hypot(offsets[..., 0], offsets[..., 1])
            distances = torch.hypot(label_centers[..., 0], label_centers[..., 1])
            edges = (0.0, *_METRIC_RANGE_BANDS_M, math.inf)
            for lower, upper in itertools.pairwise(edges):
                in_band = matched & (distances >= lower) & (distances < upper)
                name = f"detr_center_error_m_{int(lower)}_{'inf' if math.isinf(upper) else int(upper)}"
                metrics[name] = (errors * in_band).sum() / in_band.sum().clamp(min=1)
        return metrics
