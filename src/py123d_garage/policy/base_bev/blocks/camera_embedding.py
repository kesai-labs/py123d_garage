# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The camera embedding of image tokens: every frame's and view's features as one token sequence, each token marked with
its frame, its view and, optionally, the ray its pixel sees; and the ray embedding of a token grid that spans a canvas of
frames and views.
"""

from __future__ import annotations

import jaxtyping as jt
import torch
from torch import nn
from typing_extensions import override

from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
from py123d_garage.policy.base_bev.features import unproject_pixels

# Meters of camera position per unit of the ray embedding's input.
_CAMERA_POSITION_SCALE_M = 10.0
# Inputs of a ray embedding: the ray direction and the camera position in the BEV frame, and whether the lens inverts.
_NUM_RAY_INPUTS = 7


def zero_start_mlp(num_inputs: int, channels: int) -> nn.Sequential:
    """
    A two-layer network whose output is zero at the start, so a model begins as without it.

    Args:
        num_inputs: width of the input features.
        channels: width of the hidden layer and the output.

    Returns:
        the network.
    """
    mlp = nn.Sequential(nn.Linear(num_inputs, channels), nn.GELU(), nn.Linear(channels, channels))
    last = mlp[-1]
    assert isinstance(last, nn.Linear)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return mlp


def ray_mlp(channels: int) -> nn.Sequential:
    """
    The embedding of a token's ray, zero at the start, so a model begins as without it.

    Args:
        channels: width of the tokens it is added to.

    Returns:
        the two-layer network.
    """
    return zero_start_mlp(_NUM_RAY_INPUTS, channels)


class CameraEmbedding(nn.Module):
    """Flattens the feature maps of all frames and views to tokens and adds a learned frame and view embedding."""

    def __init__(self, config: BevPolicyConfig, channels: int) -> None:
        """
        Initializes one embedding per camera frame and per view of the config, at zero, and the ray embedding.

        Args:
            config: BEV policy config.
            channels: channels of the feature maps.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        camera = config.camera_config
        num_frames = 1 + camera.num_past_camera_rows if camera.past_camera_offset_us else 1
        num_views = max((len(camera_ids) for camera_ids in camera.input_cameras.values()), default=1)
        self.frame_embedding = nn.Parameter(torch.zeros(num_frames, 1, 1, channels))
        self.view_embedding = nn.Parameter(torch.zeros(num_views, 1, channels))
        self.ray_embedding: nn.Sequential | None = ray_mlp(channels) if config.image_detr_config.ray_embedding else None

    @override
    def forward(
        self,
        image_features: jt.Float[torch.Tensor, "batch frames views channels height width"],
        camera_from_bev: jt.Float[torch.Tensor, "batch camera_frames camera_views 4 4"] | None = None,
        camera_model: jt.Float[torch.Tensor, "batch camera_frames camera_views parameters"] | None = None,
    ) -> jt.Float[torch.Tensor, "batch tokens channels"]:
        """
        Turns the feature maps into one token sequence.

        Args:
            image_features: the feature map of every frame, oldest first, and view; a BEV encoder that encodes several
                frames or views as one map hands that map as one frame or one view, their tiles laid out as the canvas.
            camera_from_bev: each frame's and view's camera from the BEV frame; needed with the ray embedding.
            camera_model: each frame's and view's lens, columns by CameraModelIndex; needed with the ray embedding.

        Returns:
            the tokens of all frames and views, each with its frame's, its view's and its ray's embedding.

        Raises:
            ValueError: if the ray embedding is on but the camera geometry is missing.
        """
        _, num_frames, num_views, _, height, width = image_features.shape
        tokens = image_features.flatten(4).transpose(3, 4)
        if self.ray_embedding is not None:
            if camera_from_bev is None or camera_model is None:
                raise ValueError("the ray embedding needs the camera geometry of every frame and view of the features.")
            rays = token_rays(height, width, camera_from_bev, camera_model, num_frames, num_views)
            tokens = tokens + self.ray_embedding(rays).to(tokens.dtype)
        # The current frame is the last; fewer maps than the config has frames or views share the embeddings they get.
        tokens = (
            tokens
            + self.frame_embedding[-num_frames:].to(tokens.dtype)
            + self.view_embedding[:num_views].to(tokens.dtype)
        )
        return tokens.flatten(1, 3)


class CanvasRayEmbedding(nn.Module):
    """Adds to a token grid that spans the camera canvas, frames stacked and views side by side, the ray of each token."""

    def __init__(self, channels: int) -> None:
        """
        Initializes the ray embedding, zero at the start.

        Args:
            channels: channels of the token grid.
        """
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.ray_embedding = ray_mlp(channels)

    @override
    def forward(
        self,
        tokens: jt.Float[torch.Tensor, "batch channels height width"],
        camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
        camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
    ) -> jt.Float[torch.Tensor, "batch channels height width"]:
        """
        Embeds every token's ray into it.

        Args:
            tokens: the token grid over the whole canvas.
            camera_from_bev: each canvas row's and tile's camera from the BEV frame.
            camera_model: each canvas row's and tile's lens.

        Returns:
            the tokens plus their rays' embedding.
        """
        batch, _, height, width = tokens.shape
        rays = token_rays(height, width, camera_from_bev, camera_model, 1, 1).view(batch, height, width, -1)
        return tokens + self.ray_embedding(rays).permute(0, 3, 1, 2).to(tokens.dtype)


def token_rays(
    height: int,
    width: int,
    camera_from_bev: jt.Float[torch.Tensor, "batch camera_frames camera_views 4 4"],
    camera_model: jt.Float[torch.Tensor, "batch camera_frames camera_views parameters"],
    num_maps_down: int,
    num_maps_across: int,
) -> jt.Float[torch.Tensor, "batch maps_down maps_across tokens 7"]:
    """
    Each token's ray in the BEV frame for feature maps that each cover a block of the canvas' camera tiles.

    The camera frames stack top to bottom and the views side by side, as the canvas holds them; each of the
    num_maps_down x num_maps_across maps covers an equal block of them, e.g. one map per frame and view, or one map for
    the whole canvas.

    Args:
        height: rows of each map's token grid.
        width: columns of each map's token grid.
        camera_from_bev: each frame's and view's camera from the BEV frame.
        camera_model: each frame's and view's lens.
        num_maps_down: maps along the frames.
        num_maps_across: maps along the views.

    Returns:
        (ray x, y, z, camera x, y, z over 10 m, 1 where the lens inverts) per token of each map, row by row.

    Raises:
        ValueError: if the maps do not split the frames and views evenly or a tile gets no whole tokens.
    """
    batch, num_frames, num_views = camera_from_bev.shape[:3]
    frames_per_map, views_per_map = num_frames // num_maps_down, num_views // num_maps_across
    if (
        frames_per_map * num_maps_down != num_frames
        or views_per_map * num_maps_across != num_views
        or height % frames_per_map
        or width % views_per_map
    ):
        raise ValueError(
            f"{num_maps_down} x {num_maps_across} maps of {height} x {width} tokens do not split "
            f"{num_frames} frames and {num_views} views into whole tiles.",
        )
    tile_height, tile_width = height // frames_per_map, width // views_per_map
    rays = _tile_rays(tile_height, tile_width, camera_from_bev, camera_model)
    # (batch, maps down, frames per map, maps across, views per map, tile rows, tile columns, inputs) to whole maps.
    rays = rays.view(
        batch,
        num_maps_down,
        frames_per_map,
        num_maps_across,
        views_per_map,
        tile_height,
        tile_width,
        _NUM_RAY_INPUTS,
    )
    rays = rays.permute(0, 1, 3, 2, 5, 4, 6, 7)
    return rays.reshape(batch, num_maps_down, num_maps_across, height * width, _NUM_RAY_INPUTS)


def split_rays(
    rays: jt.Float[torch.Tensor, "*batch 7"],
) -> tuple[
    jt.Float[torch.Tensor, "*batch 3"],
    jt.Float[torch.Tensor, "*batch 3"],
    jt.Float[torch.Tensor, "*batch"],
]:
    """
    Splits token_rays' output into its parts.

    Args:
        rays: (ray x, y, z, camera x, y, z over 10 m, 1 where the lens inverts) per token.

    Returns:
        the ray directions, the camera positions in meters, and 1 where the lens inverts.
    """
    return rays[..., :3], rays[..., 3:6] * _CAMERA_POSITION_SCALE_M, rays[..., 6]


def _tile_rays(
    height: int,
    width: int,
    camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
    camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
) -> jt.Float[torch.Tensor, "batch frames views tokens 7"]:
    """
    The ray through each token's center of one camera tile and its camera's position, both in the BEV frame.

    Args:
        height: rows of the tile's token grid, which spans the whole image.
        width: columns of the tile's token grid.
        camera_from_bev: each frame's and view's camera from the BEV frame.
        camera_model: each frame's and view's lens.

    Returns:
        (ray x, y, z, camera x, y, z over 10 m, 1 where the lens inverts) per token, row by row.
    """
    rows = (torch.arange(height, device=camera_model.device, dtype=torch.float32) + 0.5) / height
    columns = (torch.arange(width, device=camera_model.device, dtype=torch.float32) + 0.5) / width
    locations = torch.stack(torch.meshgrid(columns, rows, indexing="xy"), dim=-1).reshape(-1, 2)
    return rays_at(locations, camera_from_bev, camera_model)


def rays_at(
    locations: jt.Float[torch.Tensor, "tokens 2"],
    camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
    camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
) -> jt.Float[torch.Tensor, "batch frames views tokens 7"]:
    """
    The ray through each image location of every frame's and view's camera and that camera's position, in the BEV frame.

    Args:
        locations: normalized (x, y) image locations, 0 to 1 across the image.
        camera_from_bev: each frame's and view's camera from the BEV frame.
        camera_model: each frame's and view's lens.

    Returns:
        (ray x, y, z, camera x, y, z over 10 m, 1 where the lens inverts) per location.
    """
    with torch.no_grad(), torch.autocast(camera_model.device.type, enabled=False):
        directions, valid = unproject_pixels(locations.to(camera_model.device), camera_model)
        bev_from_camera = torch.inverse(camera_from_bev.float())
        rays = torch.einsum("bfvij,bfvtj->bfvti", bev_from_camera[..., :3, :3], directions)
        positions = (bev_from_camera[..., None, :3, 3] / _CAMERA_POSITION_SCALE_M).expand_as(rays)
        return torch.cat([rays, positions, valid[..., None].float()], dim=-1)
