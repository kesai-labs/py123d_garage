# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The OpenGigaFlow policy network."""

from __future__ import annotations

import torch
from torch import nn

from py123d_garage.data_generation.carla.expert.constants import (
    BOUNDARY_FEATURES,
    BOUNDARY_SLOTS,
    CONTEXT_FEATURES,
    EGO_FEATURES,
    JERK_LAT,
    JERK_LONG,
    LANE_FEATURES,
    LANE_SLOTS,
    PARTNER_FEATURES,
    PARTNER_SLOTS,
    TRAFFIC_FEATURES,
    TRAFFIC_SLOTS,
    TRAFFIC_STATES,
    TRAFFIC_TYPES,
)


class _Encoder(nn.Module):
    """Linear -> RMSNorm or LayerNorm -> ReLU -> Linear."""

    def __init__(self, in_features: int, width: int, layer_norm: bool):
        super().__init__()
        norm = nn.LayerNorm(width, eps=1e-5) if layer_norm else nn.RMSNorm(width, eps=1e-5)
        self.net = nn.Sequential(
            nn.Linear(in_features, width),
            norm,
            nn.ReLU(),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ExpertPolicy(nn.Module):
    """OpenGigaFlow actor: six encoders, a ReLU trunk and the 12-class jerk head."""

    action_table: torch.Tensor

    def __init__(
        self,
        state_dict: dict[str, torch.Tensor],
        trunk_activation: str = "relu",
    ):
        super().__init__()

        def width(name: str) -> int:
            return state_dict[f"actor_backbone.{name}.0.weight"].shape[0]

        names = ["ego", "lane", "boundary", "partner", "traffic_control", "context"]
        inputs = [
            EGO_FEATURES,
            LANE_FEATURES,
            BOUNDARY_FEATURES,
            PARTNER_FEATURES,
            TRAFFIC_FEATURES - 2 + TRAFFIC_TYPES + TRAFFIC_STATES,
            CONTEXT_FEATURES,
        ]
        layer_norm = "actor_backbone.ego_encoder.1.bias" in state_dict
        self.encoders = nn.ModuleDict(
            {n: _Encoder(i, width(f"{n}_encoder"), layer_norm) for n, i in zip(names, inputs, strict=True)},
        )
        trunk_layers = sorted(
            int(k.split(".")[2])
            for k in state_dict
            if k.startswith("actor_backbone.backbone.") and k.endswith(".weight")
        )
        act = {"relu": nn.ReLU, "gelu": nn.GELU}[trunk_activation]
        trunk = []
        for index in trunk_layers:
            weight = state_dict[f"actor_backbone.backbone.{index}.weight"]
            trunk += [act(), nn.Linear(weight.shape[1], weight.shape[0])]
        self.trunk = nn.Sequential(*trunk, act())
        head = state_dict["actor_head.0.weight"]
        self.head = nn.Sequential(
            nn.Linear(head.shape[1], head.shape[0]),
            nn.ReLU(),
            nn.Linear(head.shape[0], len(JERK_LONG) * len(JERK_LAT)),
        )

        own = {}
        for n in names:
            prefix = f"actor_backbone.{n}_encoder"
            own[f"encoders.{n}.net.0.weight"] = state_dict[f"{prefix}.0.weight"]
            own[f"encoders.{n}.net.0.bias"] = state_dict[f"{prefix}.0.bias"]
            own[f"encoders.{n}.net.1.weight"] = state_dict[f"{prefix}.1.weight"]
            if layer_norm:
                own[f"encoders.{n}.net.1.bias"] = state_dict[f"{prefix}.1.bias"]
            own[f"encoders.{n}.net.3.weight"] = state_dict[f"{prefix}.3.weight"]
            own[f"encoders.{n}.net.3.bias"] = state_dict[f"{prefix}.3.bias"]
        for position, index in enumerate(trunk_layers):
            for p in ("weight", "bias"):
                own[f"trunk.{2 * position + 1}.{p}"] = state_dict[f"actor_backbone.backbone.{index}.{p}"]
        for i in (0, 2):
            for p in ("weight", "bias"):
                own[f"head.{i}.{p}"] = state_dict[f"actor_head.{i}.{p}"]
        self.load_state_dict(own)
        self.eval()

        table = torch.tensor([[jl, jt] for jl in JERK_LONG for jt in JERK_LAT])
        self.register_buffer("action_table", table)

    def _pool(
        self,
        name: str,
        slots: torch.Tensor,
        count: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.encoders[name](slots)
        valid = (
            torch.arange(slots.shape[1], device=slots.device)[None, :] < count.long().clamp(0, slots.shape[1])[:, None]
        )
        pooled = encoded.masked_fill(
            ~valid[..., None],
            torch.finfo(encoded.dtype).min,
        ).amax(dim=1)
        return torch.where(
            valid.any(dim=1, keepdim=True),
            pooled,
            torch.zeros_like(pooled),
        )

    def logits(self, rows: torch.Tensor) -> torch.Tensor:
        """Observation rows [batch, row width] -> action logits [batch, 12]."""
        batch = rows.shape[0]
        sizes = [
            EGO_FEATURES,
            CONTEXT_FEATURES,
            PARTNER_SLOTS * PARTNER_FEATURES,
            LANE_SLOTS * LANE_FEATURES,
            BOUNDARY_SLOTS * BOUNDARY_FEATURES,
            TRAFFIC_SLOTS * TRAFFIC_FEATURES,
            4,
        ]
        ego, context, partner, lane, boundary, traffic, counts = torch.split(
            rows,
            sizes,
            dim=1,
        )
        traffic = traffic.reshape(batch, TRAFFIC_SLOTS, TRAFFIC_FEATURES)
        traffic = torch.cat(
            [
                traffic[..., :-2],
                nn.functional.one_hot(traffic[..., -2].long(), TRAFFIC_TYPES).to(
                    rows.dtype,
                ),
                nn.functional.one_hot(traffic[..., -1].long(), TRAFFIC_STATES).to(
                    rows.dtype,
                ),
            ],
            dim=-1,
        )
        features = torch.cat(
            [
                self.encoders["ego"](ego),
                self._pool(
                    "lane",
                    lane.reshape(batch, LANE_SLOTS, LANE_FEATURES),
                    counts[:, 0],
                ),
                self._pool(
                    "boundary",
                    boundary.reshape(batch, BOUNDARY_SLOTS, BOUNDARY_FEATURES),
                    counts[:, 1],
                ),
                self._pool(
                    "partner",
                    partner.reshape(batch, PARTNER_SLOTS, PARTNER_FEATURES),
                    counts[:, 2],
                ),
                self._pool("traffic_control", traffic, counts[:, 3]),
                self.encoders["context"](context),
            ],
            dim=1,
        )
        return self.head(self.trunk(features))

    def mean_action(self, logits: torch.Tensor) -> torch.Tensor:
        """Probability-weighted jerk (long, lat), each normalised to [-1, 1]."""
        mean = torch.softmax(logits, dim=1) @ self.action_table
        long = torch.where(
            mean[:, 0] < 0,
            mean[:, 0] / -JERK_LONG[0],
            mean[:, 0] / JERK_LONG[-1],
        )
        return torch.stack([long, mean[:, 1] / JERK_LAT[-1]], dim=1).clamp(-1.0, 1.0)
