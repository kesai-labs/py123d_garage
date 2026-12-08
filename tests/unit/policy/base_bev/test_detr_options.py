# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""
The DETR decoder's options: the polar position, the heading classes, the metrics, the ray embedding, the auxiliary
losses, the denoising queries and the frames (current, per_frame, tube).
"""

from __future__ import annotations

import pytest
import torch
from scipy.optimize import linear_sum_assignment

from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, DetrConfig, DetrFrames
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.blocks.camera_embedding import CameraEmbedding
from py123d_garage.policy.base_bev.features import _camera_model_parameters
from py123d_garage.policy.base_bev.perception_decoder.detr_decoder import (
    DetrBoxLabels,
    DetrBoxPrediction,
    DetrDecoder,
    _assign_slots,  # pyright: ignore[reportPrivateUsage]
)
from tests.unit.policy.base_bev.camera_geometry import _NUPLAN_DISTORTION, _pinhole

# (x, y, length, width, yaw, speed) of a near car, a far car ahead and a cone to the left.
_BOXES = torch.tensor(
    [[12.0, -3.0, 4.5, 1.9, 0.2, 5.0], [180.0, 4.0, 4.6, 2.0, 0.0, 20.0], [8.0, 6.0, 0.4, 0.4, 1.0, 0.0]],
)
_CLASSES = torch.tensor([0, 0, 3])


def _decoder(**options: object) -> DetrDecoder:
    # The current camera row and one past row, for the per_frame and tube decoders.
    config = BevformerConfig(camera_config=CameraConfig(past_camera_offset_us=1_000_000, num_past_camera_rows=1))
    return DetrDecoder(config, DetrConfig(use_detr=True, **options), in_channels=8)  # pyright: ignore[reportArgumentType]


def _labels(num_slots: int, num_classes: int, num_frames: int = 1) -> DetrBoxLabels:
    """The three boxes in every frame, in the first slots."""
    boxes = torch.zeros(1, num_frames, num_slots, 6)
    boxes[0, :, :3] = _BOXES
    classes = torch.full((1, num_frames, num_slots), num_classes)
    classes[0, :, :3] = _CLASSES
    return DetrBoxLabels(detr_box_classes=classes, detr_boxes=boxes, detr_has_box_annotations=torch.tensor([True]))


def _perfect(decoder: DetrDecoder, labels: DetrBoxLabels) -> DetrBoxPrediction:
    """A prediction whose first queries are exactly the labelled boxes with confident classes; a tube's class once."""
    classes = labels.detr_box_classes.amin(dim=1, keepdim=True) if _is_tube(decoder) else labels.detr_box_classes
    logits = torch.full((*classes.shape, decoder.num_classes + 1), -10.0)
    logits.scatter_(3, classes[..., None], 10.0)
    return DetrBoxPrediction(detr_class_logits=logits, detr_boxes=decoder._targets(labels.detr_boxes))  # pyright: ignore[reportPrivateUsage]


def _is_tube(decoder: DetrDecoder) -> bool:
    return decoder._tube  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("polar_position", [False, True])
def test_a_perfect_prediction_costs_nothing_and_scores_full(polar_position: bool) -> None:
    decoder = _decoder(polar_position=polar_position)
    labels = _labels(decoder.queries.shape[0], decoder.num_classes)
    prediction = _perfect(decoder, labels)

    torch.testing.assert_close(
        decoder.box_centers_m(prediction.detr_boxes)[0, 0, :3],
        _BOXES[:, :2],
        atol=1e-3,
        rtol=0,
    )
    assert float(decoder.compute_loss(prediction, labels)["loss_detr_box"]) == pytest.approx(0.0, abs=1e-5)
    metrics = decoder.compute_metrics(prediction, labels)
    assert float(metrics["detr_precision"]) == pytest.approx(1.0)
    assert float(metrics["detr_recall"]) == pytest.approx(1.0)
    for band in ("0_30", "30_60", "60_inf"):
        assert float(metrics[f"detr_center_error_m_{band}"]) == pytest.approx(0.0, abs=1e-3)


def test_the_polar_position_weighs_an_error_in_proportion_to_the_distance() -> None:
    decoder = _decoder(polar_position=True)
    labels = _labels(decoder.queries.shape[0], decoder.num_classes)
    near, far = _perfect(decoder, labels), _perfect(decoder, labels)
    # 10 % too far each: 1.2 m for the near car, 18 m for the far one.
    for prediction, slot in ((near, 0), (far, 1)):
        boxes = labels.detr_boxes.clone()
        boxes[0, 0, slot, :2] *= 1.1
        prediction.detr_boxes[0, 0, slot] = decoder._targets(boxes)[0, 0, slot]  # pyright: ignore[reportPrivateUsage]
    near_loss = float(decoder.compute_loss(near, labels)["loss_detr_box"])
    far_loss = float(decoder.compute_loss(far, labels)["loss_detr_box"])
    assert near_loss == pytest.approx(far_loss, rel=1e-3)
    assert near_loss > 0.0


def test_the_heading_of_classes_without_one_costs_nothing() -> None:
    decoder = _decoder(heading_classes=[0, 1, 2])
    labels = _labels(decoder.queries.shape[0], decoder.num_classes)
    prediction = _perfect(decoder, labels)
    turned = labels.detr_boxes.clone()
    turned[0, 0, 2, 4] += 1.5
    prediction.detr_boxes[0, 0, 2] = decoder._targets(turned)[0, 0, 2]  # pyright: ignore[reportPrivateUsage]
    assert float(decoder.compute_loss(prediction, labels)["loss_detr_box"]) == pytest.approx(0.0, abs=1e-5)


def test_the_ray_embedding_starts_at_zero_and_needs_the_camera_geometry() -> None:
    config = BevformerConfig(image_detr_config=DetrConfig(ray_embedding=True))
    tokens = CameraEmbedding(config, channels=8)
    features = torch.randn(2, 1, 1, 8, 3, 4)
    camera_from_ego = torch.eye(4)
    camera_from_ego[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    geometry = (camera_from_ego.expand(2, 1, 1, 4, 4), camera_model.expand(2, 1, 1, -1))

    with_rays = tokens(features, *geometry)

    torch.testing.assert_close(with_rays, features.flatten(4).transpose(3, 4).flatten(1, 3))
    with pytest.raises(ValueError, match="camera geometry"):
        tokens(features)


def _context(batch: int = 2) -> torch.Tensor:
    return torch.randn(batch, 12, 8, generator=torch.Generator().manual_seed(0))


def _two_samples(decoder: DetrDecoder, annotated: bool) -> DetrBoxLabels:
    """The labelled sample and an empty one, annotated or not; the empty one is all padding slots."""
    labels = _labels(decoder.queries.shape[0], decoder.num_classes)
    return DetrBoxLabels(
        detr_box_classes=torch.cat(
            [labels.detr_box_classes, torch.full_like(labels.detr_box_classes, decoder.num_classes)],
        ),
        detr_boxes=torch.cat([labels.detr_boxes, torch.zeros_like(labels.detr_boxes)]),
        detr_has_box_annotations=torch.tensor([True, annotated]),
    )


def test_every_layer_is_scored_and_the_losses_average_over_them() -> None:
    torch.manual_seed(0)
    decoder = _decoder(num_decoder_layers=3, num_denoising_groups=0).train()
    prediction = decoder(_context())
    assert prediction.detr_aux_class_logits is not None
    assert prediction.detr_aux_boxes is not None
    assert prediction.detr_aux_class_logits.shape == (2, 2, *prediction.detr_class_logits.shape[1:])
    assert prediction.detr_aux_boxes.shape == (2, 2, *prediction.detr_boxes.shape[1:])
    assert prediction.detr_context is None
    labels = _two_samples(decoder, annotated=True)
    losses = decoder.compute_loss(prediction, labels)
    assert set(losses) == {"loss_detr_class", "loss_detr_box"}
    last_only = decoder.compute_loss(
        DetrBoxPrediction(detr_class_logits=prediction.detr_class_logits, detr_boxes=prediction.detr_boxes),
        labels,
    )
    # The average over three layers is not the last layer's loss alone.
    assert float(losses["loss_detr_box"]) != pytest.approx(float(last_only["loss_detr_box"]))


@pytest.mark.parametrize("annotated", [False, True])
def test_the_denoising_losses_are_finite_with_an_all_padding_sample_and_train_their_embeddings(annotated: bool) -> None:
    """A sample without boxes is all padding slots: each query still sees itself, so no attention row is empty."""
    torch.manual_seed(0)
    decoder = _decoder(num_decoder_layers=2, num_denoising_groups=3).train()
    prediction = decoder(_context())
    assert prediction.detr_context is not None
    losses = decoder.compute_loss(prediction, _two_samples(decoder, annotated))
    assert {"loss_detr_denoising_class", "loss_detr_denoising_box"} <= set(losses)
    assert all(torch.isfinite(loss) for loss in losses.values())
    (losses["loss_detr_denoising_class"] + losses["loss_detr_denoising_box"]).backward()
    assert decoder.denoising_class_embedding is not None
    assert decoder.denoising_box_embedding is not None
    for parameter in [*decoder.denoising_class_embedding.parameters(), *decoder.denoising_box_embedding.parameters()]:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert decoder.denoising_class_embedding.weight.grad is not None
    assert decoder.denoising_class_embedding.weight.grad.abs().sum() > 0


def test_a_padding_slot_does_not_reach_the_boxes_of_its_group() -> None:
    """Changing what a padding slot holds leaves the denoising losses of the labelled boxes unchanged."""
    torch.manual_seed(0)
    decoder = _decoder(num_decoder_layers=2, num_denoising_groups=1, denoising_label_noise=0.0).eval()
    context = _context(batch=1)
    labels = _labels(decoder.queries.shape[0], decoder.num_classes)
    garbage = labels.detr_boxes.clone()
    garbage[0, 0, 3:] = 50.0 * torch.randn_like(garbage[0, 0, 3:])
    garbage_labels = DetrBoxLabels(
        detr_box_classes=labels.detr_box_classes,
        detr_boxes=garbage,
        detr_has_box_annotations=labels.detr_has_box_annotations,
    )
    losses = []
    for current in (labels, garbage_labels):
        torch.manual_seed(1)
        losses.append(decoder._denoising_losses(decoder.context_projection(context), current))  # pyright: ignore[reportPrivateUsage]
    torch.testing.assert_close(losses[0][0], losses[1][0])
    torch.testing.assert_close(losses[0][1], losses[1][1])


def test_per_frame_decodes_one_query_group_per_camera_row_and_matches_each_row_on_its_own() -> None:
    torch.manual_seed(0)
    decoder = _decoder(frames=DetrFrames.per_frame, num_decoder_layers=2).train()
    num_slots = decoder.queries.shape[0]
    prediction = decoder(_context(batch=1))
    assert decoder.num_frames == 2
    assert prediction.detr_class_logits.shape == (1, 2, num_slots, decoder.num_classes + 1)
    assert prediction.detr_boxes.shape[:3] == (1, 2, num_slots)
    labels = _labels(num_slots, decoder.num_classes, num_frames=2)
    losses = decoder.compute_loss(prediction, labels)
    assert all(torch.isfinite(loss) for loss in losses.values())
    torch.stack(list(losses.values())).sum().backward()
    assert decoder.frame_embedding is not None
    assert decoder.frame_embedding.grad is not None
    assert decoder.frame_embedding.grad.abs().sum() > 0
    # A perfect prediction in both rows costs nothing.
    assert float(decoder.compute_loss(_perfect(decoder, labels), labels)["loss_detr_box"]) == pytest.approx(
        0.0,
        abs=1e-5,
    )


def test_a_tube_predicts_every_row_and_its_agent_costs_only_in_the_rows_that_see_it() -> None:
    torch.manual_seed(0)
    decoder = _decoder(frames=DetrFrames.tube, num_decoder_layers=2, num_denoising_groups=0).train()
    num_slots = decoder.queries.shape[0]
    prediction = decoder(_context(batch=1))
    assert prediction.detr_class_logits.shape == (1, 1, num_slots, decoder.num_classes + 1)
    assert prediction.detr_boxes.shape[:3] == (1, 2, num_slots)
    losses = decoder.compute_loss(prediction, _labels(num_slots, decoder.num_classes, num_frames=2))
    assert set(losses) == {"loss_detr_class", "loss_detr_box"}
    torch.stack(list(losses.values())).sum().backward()

    # The cone is not seen in the past row: its tube's box there may be anything.
    labels = _labels(num_slots, decoder.num_classes, num_frames=2)
    labels.detr_box_classes[0, 0, 2] = decoder.num_classes
    perfect = _perfect(decoder, labels)
    perfect.detr_boxes[0, 0, 2] = 99.0
    assert float(decoder.compute_loss(perfect, labels)["loss_detr_box"]) == pytest.approx(0.0, abs=1e-5)
    metrics = decoder.compute_metrics(perfect, labels)
    assert float(metrics["detr_recall"]) == pytest.approx(1.0)
    assert float(metrics["detr_precision"]) == pytest.approx(1.0)


def test_the_slot_matching_reaches_the_optimum_of_the_labelled_slots_and_gives_every_query_a_slot() -> None:
    generator = torch.Generator().manual_seed(0)
    cost = torch.rand(8, 30, 30, generator=generator)
    valid = torch.rand(8, 30, generator=generator) < 0.3
    valid[0], valid[1] = False, True
    slots = _assign_slots(cost, valid)
    for matrix, matrix_valid, matrix_slots in zip(cost, valid, slots, strict=True):
        assert sorted(matrix_slots.tolist()) == list(range(30))
        labelled = matrix[:, matrix_valid].numpy()
        best = labelled[linear_sum_assignment(labelled)].sum()
        matched = matrix_valid[matrix_slots]
        torch.testing.assert_close(matrix[matched, matrix_slots[matched]].sum(), torch.tensor(best, dtype=matrix.dtype))


@pytest.mark.parametrize("frames", [DetrFrames.current, DetrFrames.per_frame])
def test_the_denoising_groups_read_one_context_row_as_if_each_had_its_own(frames: DetrFrames) -> None:
    torch.manual_seed(0)
    decoder = _decoder(num_decoder_layers=2, num_denoising_groups=3, frames=frames).eval()
    context = decoder.context_projection(_context())
    num_rows = context.shape[0] * decoder.num_frames * 3
    queries = torch.randn(num_rows, decoder.queries.shape[0], context.shape[-1])
    shared = decoder._decode(queries, context)  # pyright: ignore[reportPrivateUsage]
    copied = decoder._decode(queries, context.repeat_interleave(decoder.num_frames * 3, dim=0))  # pyright: ignore[reportPrivateUsage]
    for shared_outputs, copied_outputs in zip(shared, copied, strict=True):
        for shared_layer, copied_layer in zip(shared_outputs, copied_outputs, strict=True):
            torch.testing.assert_close(shared_layer, copied_layer)
