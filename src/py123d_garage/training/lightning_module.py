# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
# Adapted from kesai-labs/lead (MIT License).

"""Lightning module that trains one policy per seed, one after the other or as one recorded CUDA graph."""

from __future__ import annotations

import functools
import logging
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import jaxtyping as jt
import lightning as L
import torch
import torch.distributed as dist
from lightning.fabric.utilities.apply_func import move_data_to_device
from lightning.pytorch.utilities.types import STEP_OUTPUT, OptimizerLRSchedulerConfig
from torch import Tensor, nn
from torch.optim import Optimizer
from typing_extensions import override

from py123d_garage.api.abstract_policy import AnyPolicy
from py123d_garage.api.abstract_policy_tensors import (
    AbstractFeatures,
    AbstractLabels,
    AbstractPredictions,
    NavigationConditioning,
)
from py123d_garage.common.config_help import run_dir
from py123d_garage.common.row_blocks import row_blocks
from py123d_garage.common.sensor.hood_swap import swap_hoods
from py123d_garage.common.sensor.photometric_augmentation import augment_camera_batch
from py123d_garage.config.schema.training.training_config import (
    OptimizerConfig,
    TrainingConfig,
    WeightDecayTarget,
)
from py123d_garage.training.checkpointing import (
    prune_checkpoints,
    save_averaged_models,
    split_checkpoint,
)
from py123d_garage.training.concurrent_seeds_training import (
    CapturedSeedsStep,
    SeedInputs,
    policy_forward_and_loss,
    split_micro_batches,
)
from py123d_garage.training.dataset import TrainingSample
from py123d_garage.training.gradient_all_reduce import (
    GradientAllReduce,
    choose_stagger_seeds,
    resolve_gradient_all_reduce,
)
from py123d_garage.training.lr_scheduler import LearningRates, LearningRateScheduler, matching_prefixes
from py123d_garage.training.muon import Muon
from py123d_garage.training.nadamw import NAdamW
from py123d_garage.training.pinned_batches import PinnedBatchSlots, SlotBatch

if TYPE_CHECKING:
    # Exists only in NCCL builds of torch.
    from torch.distributed import ProcessGroupNCCL

LOG = logging.getLogger(__name__)

# Keeps the seeds of re-initializations at different epochs apart from each other and from the seeds' own.
_REINIT_SEED_STRIDE = 1000


# torch.compile modes without inductor's CUDA graphs, for the policies inside the hand-recorded step.
_CONCURRENT_COMPILE_MODES = {
    "reduce-overhead": "default",
    "max-autotune": "max-autotune-no-cudagraphs",
}


def _multi_rank_nccl_backend() -> ProcessGroupNCCL | None:
    """
    Find the default process group's NCCL backend.

    Returns:
        the backend, or None without a process group of more than one rank
    """
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return None
    group = dist.distributed_c10d._get_default_group()  # pyright: ignore[reportPrivateUsage]
    return cast("ProcessGroupNCCL", group._get_backend(torch.device("cuda")))  # pyright: ignore[reportPrivateUsage]


def widened_transport_tensor(tensor: Tensor) -> Tensor:
    """
    Widens a tensor that travels in a narrow type the device cannot compute on.

    uint16 halves a 16-bit label in the batch slots, but CUDA has no indexing for it.

    Args:
        tensor: a tensor of the batch on its device.

    Returns:
        the tensor as int32 if it is uint16, else the tensor itself.
    """
    return tensor.to(torch.int32) if tensor.dtype == torch.uint16 else tensor


def seed_rank(global_rank: int, world_size: int, epoch: int) -> None:
    """
    Seed the CPU and CUDA generators of one rank, so every rank draws its own dropout masks, flow noise, target point
    drops and augmentations.

    Lightning's DDP setup seeds every rank alike when the trainer starts fitting, after the training script has run; the
    seed therefore has to be set again when training starts. A resume starts from a seed of its own epoch.

    Args:
        global_rank: this process's rank among all ranks.
        world_size: the number of ranks.
        epoch: the epoch training starts at.
    """
    torch.manual_seed(epoch * world_size + global_rank)  # pyright: ignore[reportUnknownMemberType]


class StepCaptureCallback(L.Callback):
    """
    A callback told when the concurrent training step is recorded: at the first step, and again whenever the policies
    changed which parameters they train or which modules run in training mode. The recording compiles what changed.
    """

    def on_before_step_capture(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """
        Runs before the step is compiled and recorded.

        Args:
            trainer: the trainer
            pl_module: the module whose step is recorded
        """

    def on_after_step_capture(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """
        Runs once the step is recorded.

        Args:
            trainer: the trainer
            pl_module: the module whose step was recorded
        """


class PolicyLightningModule(L.LightningModule):
    """
    Trains one policy per seed on its own rows of each loaded batch.

    The concurrent step is recorded for the policies as they are: a policy's epoch hook that freezes parameters or
    changes a module's training mode makes the module record the step again, without knowing what the policy changed.
    """

    def __init__(self, policies: Sequence[AnyPolicy], training_config: TrainingConfig):
        """
        Initialise the module, loading initial weights and compiling the policies.

        Args:
            policies: one policy per seed; policy i was built under seed i
            training_config: the training config
        """
        super().__init__()
        self.training_config: TrainingConfig = training_config
        self._seeds: list[int] = list(range(training_config.num_seeds))
        assert len(policies) == len(self._seeds), f"{len(policies)} policies for seeds {self._seeds}"
        assert training_config.num_seeds <= training_config.effective_loaded_batch_factor, (
            f"{training_config.num_seeds} seeds need loaded_batch_factor >= {training_config.num_seeds}"
        )
        self._loss_weights: dict[str, float] = {}
        self._h2d_stream: torch.cuda.Stream | None = None
        self._h2d_event: torch.cuda.Event | None = None
        # The loader's page-locked batch slots, if its workers collate into them.
        self.batch_slots: PinnedBatchSlots | None = None
        self._concurrent = training_config.concurrent_seeds
        # The recorded step owns backward and all-reduce, so the module takes the optimizer step itself.
        self.automatic_optimization = not self._concurrent
        # Decided by configure_optimizers, once the process group exists.
        self._gradient_all_reduce = GradientAllReduce(symmetric_memory=False, bf16=False)
        assert self._concurrent or (not training_config.serial_seeds and training_config.seed_micro_batches == 1), (
            "serial_seeds and seed_micro_batches belong to the recorded step; set accumulate_grad_batches=1"
        )
        self._captured: CapturedSeedsStep | None = None
        # What the recorded step was recorded for, see _trainable_structure.
        self._captured_structure: list[tuple[tuple[bool, ...], tuple[bool, ...]]] = []
        self._nadamw: NAdamW | None = None
        self._gradient_pool: torch.cuda.MemPool | None = None
        self._loss_weight_tensors: dict[str, Tensor] = {}
        self._start_parameters: list[dict[str, Tensor]] = []
        # Per policy and module, the parameters and their copies from before a log step's optimizer step; the update
        # ratio is measured from them after the step.
        self._pre_step_parameters: list[dict[str, tuple[list[Tensor], list[Tensor]]]] = []
        # The global step and every seed's skipped-step count at the last log step, for _stop_on_stuck_seed.
        self._skips_at_last_log: tuple[int, Tensor] | None = None
        # The loaded batch of the current log step, written out with a stuck seed's weights.
        self._log_step_batch: TrainingSample | None = None

        initial_weights_files = list(training_config.initial_weights_files)
        if initial_weights_files:
            assert len(initial_weights_files) in (1, len(policies)), (
                f"{len(initial_weights_files)} initial_weights_files for {len(policies)} seeds; give one or one per seed"
            )
            if len(initial_weights_files) == 1:
                initial_weights_files *= len(policies)
            state_dicts: dict[str, dict[str, Tensor]] = {}
            for policy, initial_weights_file in zip(policies, initial_weights_files, strict=True):
                if initial_weights_file not in state_dicts:
                    LOG.info(f"Loading initial policy weights from {initial_weights_file}")
                    state_dicts[initial_weights_file] = torch.load(
                        initial_weights_file,
                        map_location="cpu",
                        weights_only=True,
                    )
                state_dict = state_dicts[initial_weights_file]
                missing, unexpected = cast(
                    tuple[list[str], list[str]],
                    policy.load_state_dict(
                        state_dict,
                        strict=training_config.initial_weights_strict,
                    ),
                )
                if missing or unexpected:
                    LOG.info(
                        f"Initial weights: {len(missing)} missing keys, {len(unexpected)} unexpected keys",
                    )

        prepared_policies: list[AnyPolicy] = []
        for policy in policies:
            # Lightning's fit never calls train(), and the recorded step keeps the modes it was recorded in, so the
            # policy's own train() runs here: it keeps a frozen BEV encoder in eval mode.
            policy.train()
            if training_config.channels_last:
                # cuDNN's bf16 convolutions expect NHWC; NCHW would transpose every convolution's input and output.
                policy = cast(
                    AnyPolicy,
                    policy.to(memory_format=torch.channels_last),  # pyright: ignore[reportCallIssue]
                )
            # mode=None is torch.compile's default mode, not "do not compile".
            if training_config.compile_mode is not None:
                # The recorded step captures the kernels itself, so inductor must not add its own CUDA graphs; a compile
                # ahead must not either, since inductor's CUDA graph trees belong to the thread that creates them.
                mode = training_config.compile_mode
                if self._concurrent or training_config.compile_ahead:
                    mode = _CONCURRENT_COMPILE_MODES.get(mode, mode)
                compiled_policy = cast(
                    AnyPolicy,
                    torch.compile(  # pyright: ignore[reportUnknownMemberType]
                        policy,
                        dynamic=False,
                        backend="inductor",
                        mode=mode,
                    ),
                )
                # A flow decoder's loss reruns the planner, so the loss is a large share of the step. OptimizedModule
                # hands unknown attributes to the wrapped policy, whose compute_loss must stay eager for the
                # per-source scalars, so the compiled one goes onto the wrapper itself.
                object.__setattr__(
                    compiled_policy,
                    "compute_loss",
                    torch.compile(  # pyright: ignore[reportUnknownMemberType]
                        policy.compute_loss,
                        dynamic=False,
                        backend="inductor",
                        mode=mode,
                    ),
                )
                policy = compiled_policy
            prepared_policies.append(policy)
        self.policies = nn.ModuleList(prepared_policies)

    def warm_up_compile(
        self,
        batch: TrainingSample,
        train_step_context: Callable[[], AbstractContextManager[None]],
    ) -> None:
        """
        Run every seed's forward, loss and backward once as the first training step would, which compiles them.

        Leaves no trace in the training state: the CPU and device generators, every buffer (batch-norm statistics) and
        the gradients are restored, and the optimizer does not exist yet.

        Args:
            batch: a loaded batch on the policies' device
            train_step_context: the trainer's context around a training step, e.g. its autocast
        """
        device = batch.source_indices.device
        raw_policies = self._raw_policies()
        saved_buffers = [{name: buffer.clone() for name, buffer in policy.named_buffers()} for policy in raw_policies]
        loss_weights = self.policy.loss_weights(self.current_epoch)
        try:
            with torch.random.fork_rng(devices=[device]):  # pyright: ignore[reportUnknownMemberType]
                inputs = self._seed_inputs(self._augmented(batch))
                with train_step_context():
                    for policy_module, seed_inputs in zip(self.policies, inputs, strict=True):
                        # The first step compiles for one micro-batch's shape.
                        micro_batches = self.training_config.seed_micro_batches if self._concurrent else 1
                        features, labels, navigation = split_micro_batches(seed_inputs, micro_batches)[0]
                        total_loss, _, _ = policy_forward_and_loss(
                            cast(AnyPolicy, policy_module),
                            features,
                            labels,
                            navigation,
                            loss_weights,
                            self.training_config.channels_last,
                        )
                        total_loss.backward()  # pyright: ignore[reportUnknownMemberType]
                torch.cuda.synchronize(device)
        finally:
            for policy, buffers in zip(raw_policies, saved_buffers, strict=True):
                for name, buffer in policy.named_buffers():
                    buffer.copy_(buffers[name])
            for parameter in self.parameters():
                parameter.grad = None

    def run_eager_step(
        self,
        batch: TrainingSample,
        train_step_context: Callable[[], AbstractContextManager[None]],
    ) -> None:
        """
        Run one eager forward and backward of policy 0 on seed 0's rows of a loaded batch, or the first
        extensions_check_batch_size of them; the extensions try their kernels inside it.

        Args:
            batch: the loaded batch, on the CPU
            train_step_context: the trainer's context around a training step, e.g. its autocast
        """
        policy = self._raw_policies()[0]
        device = next(policy.parameters()).device
        # The step runs before the first epoch fills self._loss_weights.
        loss_weights = self.policy.loss_weights(self.current_epoch)
        with torch.random.fork_rng(devices=[device]):  # pyright: ignore[reportUnknownMemberType]
            features, labels, navigation = self._seed_inputs(self._augmented(batch.to(device)))[0]
            check_rows = self.training_config.extensions_check_batch_size
            if check_rows is not None:
                features = features.apply(lambda tensor: tensor[:check_rows])
                labels = labels.apply(lambda tensor: tensor[:check_rows])
                navigation = navigation.apply(lambda tensor: tensor[:check_rows])
            with train_step_context():
                total_loss, _, _ = policy_forward_and_loss(
                    policy,
                    features,
                    labels,
                    navigation,
                    loss_weights,
                    self.training_config.channels_last,
                )
            total_loss.backward()  # pyright: ignore[reportUnknownMemberType]

    def release_recorded_step(self) -> None:
        """Drop the recorded CUDA graph and its captured collectives; called before the process group goes."""
        self._captured = None

    def _trainable_structure(self) -> list[tuple[tuple[bool, ...], tuple[bool, ...]]]:
        """
        Describe what a recorded step depends on in the policies beyond the tensors it reads.

        Returns:
            per policy, whether each parameter requires a gradient and whether each module is in training mode
        """
        return [
            (
                tuple(parameter.requires_grad for parameter in policy.parameters()),
                tuple(module.training for module in cast(nn.Module, policy).modules()),
            )
            for policy in self._raw_policies()
        ]

    def _capture_step(self, inputs: Sequence[SeedInputs]) -> CapturedSeedsStep:
        """
        Record the concurrent step for the policies as they are now, with the optimizer updates of the parameters that
        require a gradient.

        Args:
            inputs: one seed's features, labels and navigation per seed

        Returns:
            the recorded step
        """
        started = perf_counter()
        capture_callbacks = [
            callback
            for callback in cast("list[L.Callback]", self.trainer.callbacks)  # pyright: ignore[reportAttributeAccessIssue]
            if isinstance(callback, StepCaptureCallback)
        ]
        for callback in capture_callbacks:
            callback.on_before_step_capture(self.trainer, self)
        if self._nadamw is not None:
            self._nadamw.select_trainable_parameters()
        graphed_optimizer = self._graphed_optimizer()
        self._loss_weight_tensors = {
            name: torch.tensor(weight, device=self.device) for name, weight in self._loss_weights.items()
        }
        stagger_seeds = choose_stagger_seeds(
            self.training_config.stagger_seeds,
            self._gradient_all_reduce,
            self.trainer.world_size,
            len(self.policies),
            self.training_config.serial_seeds,
        )
        LOG.info(f"Staggered seeds: {stagger_seeds} (setting {self.training_config.stagger_seeds})")
        captured = CapturedSeedsStep(
            cast(list[AnyPolicy], list(self.policies)),
            self._loss_weight_tensors,
            self.training_config.channels_last,
            flat_grads=None if self._nadamw is None else self._nadamw.flat_gradients,
            seed_updates=None if graphed_optimizer is None else graphed_optimizer.graph_updates(),
            copy_gradients=self.training_config.batched_gradient_copy,
            skip_gradient_zeroing=self.training_config.skip_gradient_zeroing,
            reduce_dtype=torch.bfloat16 if self._gradient_all_reduce.bf16 else None,
            stagger_seeds=stagger_seeds,
            serial_seeds=self.training_config.serial_seeds,
            micro_batches=self.training_config.seed_micro_batches,
        )
        captured.capture(inputs)
        self._captured = captured
        self._captured_structure = self._trainable_structure()
        for callback in capture_callbacks:
            callback.on_after_step_capture(self.trainer, self)
        LOG.info(f"Compiled and recorded the training step in {perf_counter() - started:.0f} s")
        return captured

    @override
    def zero_grad(self, set_to_none: bool = True) -> None:
        """
        Zero the gradients, through NAdamW's buffers when it is the optimizer, so the gradient views survive.

        Trainer._run_stage calls this once before the first step.
        """
        if self._nadamw is None:
            super().zero_grad(set_to_none)
        else:
            self._nadamw.zero_grad()

    @property
    def policy(self) -> AnyPolicy:
        """The first policy without its torch.compile wrapper; datasets, loss weights and visualizations are its."""
        return self._raw_policies()[0]

    def _raw_policies(self) -> list[AnyPolicy]:
        """
        Unwrap the compiled policies.

        Returns:
            every seed's policy without its torch.compile wrapper
        """
        return [cast(AnyPolicy, getattr(policy, "_orig_mod", policy)) for policy in self.policies]

    def _graphed_optimizer(self) -> NAdamW | None:
        """
        Find the optimizer whose updates the step's graph records.

        Returns:
            the NAdamW recorded in the graph, or None when the updates run after the replay
        """
        if self._nadamw is None or not self.training_config.optimizer_config.nadamw_in_graph:
            return None
        return self._nadamw

    def _across_seeds(self, values_by_name: dict[str, list[Tensor]]) -> dict[str, Tensor]:
        """
        Summarize per-seed scalars as each seed's value, the non-NaN mean and the spread.

        Args:
            values_by_name: every seed's value of each scalar, in seed order

        Returns:
            the scalars under <name>_seed<seed>, <name> for the mean and <name>_std for the spread
        """
        scalars: dict[str, Tensor] = {}
        for name, values in values_by_name.items():
            for seed, value in zip(self._seeds, values, strict=True):
                scalars[f"{name}_seed{seed}"] = value
            stacked = torch.stack(values)
            scalars[name] = stacked.nanmean()
            if len(values) > 1:
                scalars[f"{name}_std"] = stacked.std()
        return scalars

    @override
    def training_step(
        self,
        batch: TrainingSample,
        batch_idx: int,
    ) -> jt.Float[Tensor, ""]:
        """
        Run every policy on its own rows of the loaded batch and return the summed loss.

        In the concurrent mode the seeds run as one replayed CUDA graph and the module takes the optimizer step itself.
        """
        log_step = self._is_scalar_log_step()
        self._log_step_batch = batch if log_step else None
        inputs = self._seed_inputs(batch)
        seed_totals: list[Tensor] = []
        seed_losses: list[dict[str, Tensor]] = []
        seed_predictions: list[AbstractPredictions] = []
        seed_labels: list[AbstractLabels] = [labels for _, labels, _ in inputs]
        if self._concurrent:
            captured = self._captured if self._captured is not None else self._capture_step(inputs)
            graphed_optimizer = self._graphed_optimizer()
            if graphed_optimizer is not None:
                graphed_optimizer.load_hyperparameters()
            for seed_index, (features, labels, navigation) in enumerate(inputs):
                captured.copy_inputs(seed_index, features, labels, navigation)
            captured.replay()
            seed_totals = captured.totals
            seed_losses = captured.losses
            seed_predictions = captured.predictions
            seed_labels = captured.labels
        else:
            for policy_module, (features, labels, navigation) in zip(self.policies, inputs, strict=True):
                total_loss, losses, predictions = policy_forward_and_loss(
                    cast(AnyPolicy, policy_module),
                    features,
                    labels,
                    navigation,
                    self._loss_weights,
                    self.training_config.channels_last,
                )
                seed_totals.append(total_loss)
                seed_losses.append(losses)
                seed_predictions.append(predictions)

        values_by_name: dict[str, list[Tensor]] = defaultdict(list)
        debug_scalars: dict[str, Tensor] = {}
        if log_step:
            for total_loss, losses in zip(seed_totals, seed_losses, strict=True):
                for name, value in losses.items():
                    values_by_name[f"train/unscaled_{name}"].append(value.float())
                    values_by_name[f"train/scaled_{name}"].append(self._loss_weights[name] * value.float().reshape(()))
                values_by_name["train/loss_step"].append(total_loss)
            with torch.no_grad():
                for policy_module, seed, labels, predictions in zip(
                    self.policies,
                    self._seeds,
                    seed_labels,
                    seed_predictions,
                    strict=True,
                ):
                    for name, tensor in predictions.named_tensors():
                        debug_scalars[f"outputs/{name}_min_seed{seed}"] = tensor.min().float()
                        debug_scalars[f"outputs/{name}_max_seed{seed}"] = tensor.max().float()
                    policy = cast(AnyPolicy, policy_module)
                    metrics: dict[str, Tensor] = policy.compute_metrics(labels, predictions)
                    for name, value in metrics.items():
                        values_by_name[f"metric/{name}"].append(value.float())
                debug_scalars |= self._data_source_scalars(batch.source_indices, seed_labels, seed_predictions)

        # Disjoint parameters: the summed loss gives every policy the gradient of its own loss.
        summed_loss = torch.stack(seed_totals).sum()
        self.log(  # pyright: ignore[reportUnknownMemberType]
            "train/loss_epoch",
            summed_loss / len(self.policies),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        # Every synced on_step scalar costs a barrier and an all_reduce, and Lightning writes them only on log steps.
        if log_step:
            scalars = self._across_seeds(values_by_name)
            metric_names = [name for name in scalars if name.startswith("metric/")]
            self.log_dict(  # pyright: ignore[reportUnknownMemberType]
                {name: value for name, value in scalars.items() if name not in metric_names},
                on_step=True,
                on_epoch=False,
                sync_dist=True,
            )
            self.log_dict(  # pyright: ignore[reportUnknownMemberType]
                {**{name: scalars[name] for name in metric_names}, **debug_scalars},
                on_step=True,
                on_epoch=False,
                rank_zero_only=True,
            )
        if self._concurrent:
            # Manual optimization: Lightning's wrapper counts the step and fires on_before_optimizer_step, which logs
            # the gradient norms; NAdamW clips inside the recorded step.
            cast(Optimizer, self.optimizers()).step()
            cast(LearningRateScheduler, self.lr_schedulers()).step()
        return summed_loss

    def _seed_inputs(self, batch: TrainingSample) -> list[SeedInputs]:
        """
        Split the already augmented loaded batch into every policy's inputs.

        Args:
            batch: the loaded batch

        Returns:
            each seed's features, labels and navigation
        """
        disjoint_rows = self._disjoint_rows(len(batch.scene_apis))
        inputs: list[SeedInputs] = []
        for seed_index in range(len(self.policies)):
            features: AbstractFeatures = batch.features
            labels: AbstractLabels = batch.labels
            navigation: NavigationConditioning = batch.navigation
            if disjoint_rows:
                rows = self.seed_rows(seed_index)
                features = features.apply(lambda tensor, rows=rows: tensor[rows])
                labels = labels.apply(lambda tensor, rows=rows: tensor[rows])
                navigation = navigation.apply(lambda tensor, rows=rows: tensor[rows])
            inputs.append((features, labels, navigation))
        return inputs

    def _augmented(self, batch: TrainingSample) -> TrainingSample:
        """
        Augment the loaded batch's cameras once for all seeds and widen its transport-typed labels.

        Args:
            batch: the loaded batch on the device

        Returns:
            the batch with augmented features and labels in types the device computes on
        """
        augment_camera = functools.partial(self._augment_camera, vehicle_types=batch.vehicle_types)
        return replace(
            batch,
            features=self.policy.augment_features(batch.features, augment_camera),
            labels=batch.labels.apply(widened_transport_tensor),
        )

    def _augment_camera(
        self,
        rgb: jt.Shaped[Tensor, "batch 3 height width"],
        num_tiles: int,
        num_rows: int,
        front_tile: int,
        *,
        vehicle_types: jt.Int[Tensor, " batch"],
    ) -> jt.Shaped[Tensor, "batch 3 height width"]:
        """
        Augment a stitched camera batch with the configured hood swap, then the photometric effects.

        Args:
            rgb: batched channel-first stitched camera images in [0, 255], on device.
            num_tiles: cameras side by side in a row.
            num_rows: frames stacked top to bottom.
            front_tile: the tile of the front camera.
            vehicle_types: the recording vehicle's physical-ai-av type per sample, -1 for a hoodless one.

        Returns:
            the augmented batch, same dtype, device and layout.
        """
        augmentation = self.training_config.camera_augmentation
        # The step runs under mixed-precision autocast, which would turn the image filters' outputs into bf16.
        with torch.autocast(rgb.device.type, enabled=False):
            if augmentation.hood_swap:
                hood_swap = augmentation.hood_swap_config
                rgb = swap_hoods(
                    rgb,
                    vehicle_types,
                    hood_swap.probability,
                    hood_swap.alpasim_probability,
                    num_tiles,
                    num_rows,
                    front_tile,
                )
            if augmentation.photometric_augmentation:
                photometric = augmentation.photometric_augmentation_config
                rgb = augment_camera_batch(
                    rgb,
                    photometric.max_softening,
                    photometric.max_noise_std,
                    photometric.min_jpeg_quality,
                    num_tiles,
                    num_rows,
                )
        return rgb

    def seed_rows(self, seed_index: int) -> slice:
        """
        Pick the rows of the loaded batch a seed trains on in the current epoch.

        Args:
            seed_index: the seed's index

        Returns:
            the seed's rows
        """
        seed_batch_size = self.training_config.dataloader_config.batch_size
        epochs_per_super_epoch = int(self.training_config.effective_loaded_batch_factor)
        chunk = (seed_index + self.current_epoch) % epochs_per_super_epoch
        return slice(chunk * seed_batch_size, (chunk + 1) * seed_batch_size)

    def _disjoint_rows(self, loaded_batch_size: int) -> bool:
        """Whether a loaded batch of this size gives every seed its own rows instead of one shared batch."""
        return loaded_batch_size > self.training_config.dataloader_config.batch_size

    def _data_source_scalars(
        self,
        source_indices: Tensor,
        seed_labels: Sequence[AbstractLabels],
        seed_predictions: Sequence[AbstractPredictions],
    ) -> dict[str, Tensor]:
        """
        Score every loss and metric per offline data source and seed, with the mean over the seeds that have the source.

        Args:
            source_indices: the data source index of each loaded row
            seed_labels: every seed's labels
            seed_predictions: every seed's predictions

        Returns:
            the scores as data_sources_<name>/<source index> per seed, their non-NaN mean and their spread
        """
        loaded_batch_size = len(source_indices)
        seed_scores: list[dict[str, Tensor]] = []
        # The raw policies: the compiled compute_loss would recompile for every per-source row count.
        for seed_index, (policy, labels, predictions) in enumerate(
            zip(self._raw_policies(), seed_labels, seed_predictions, strict=True),
        ):
            seed_sources = source_indices
            if self._disjoint_rows(loaded_batch_size):
                seed_sources = source_indices[self.seed_rows(seed_index)]
            scores: dict[str, Tensor] = {}
            for source_index in cast(list[int], seed_sources.unique().tolist()):  # pyright: ignore[reportUnknownMemberType]
                rows = seed_sources == source_index
                source_labels = labels.apply(lambda tensor, rows=rows: tensor[rows])
                source_predictions = predictions.apply(lambda tensor, rows=rows: tensor[rows])
                source_scores = policy.compute_loss(source_labels, source_predictions) | policy.compute_metrics(
                    source_labels,
                    source_predictions,
                )
                for name, value in source_scores.items():
                    scores[f"data_sources_{name}/{source_index}"] = value.float().reshape(())
            seed_scores.append(scores)
        missing = torch.tensor(torch.nan, device=source_indices.device)
        names = sorted({name for scores in seed_scores for name in scores})
        return self._across_seeds({name: [scores.get(name, missing) for scores in seed_scores] for name in names})

    def _is_scalar_log_step(self) -> bool:
        """
        Check whether Lightning writes on_step scalars at this step.

        Returns:
            True on a scalar log step
        """
        log_every_n_steps = max(
            1,
            self.training_config.lightning_trainer_config.log_every_n_steps,
        )
        return (self.global_step + 1) % log_every_n_steps == 0

    def _stop_on_stuck_seed(self, skipped_steps: Tensor) -> None:
        """
        Stop the training when a seed skipped every step since the last log step: a non-finite gradient that comes
        back on every batch leaves its weights unchanged, so the seed would stay frozen for the rest of the run.

        Args:
            skipped_steps: per model, the steps the optimizer skipped so far

        Raises:
            RuntimeError: if a seed skipped every step of the last log interval
        """
        skipped = skipped_steps.detach().cpu()
        previous = self._skips_at_last_log
        self._skips_at_last_log = (self.global_step, skipped)
        if previous is None:
            return
        previous_step, previous_skipped = previous
        steps = self.global_step - previous_step
        if steps <= 0:
            return
        stuck = [
            seed for seed, skips in zip(self._seeds, skipped - previous_skipped, strict=True) if float(skips) >= steps
        ]
        if stuck:
            self._dump_stuck_seeds(stuck)
            raise RuntimeError(
                f"seeds {stuck} skipped all {steps} steps since step {previous_step} for a non-finite gradient norm "
                f"(skipped so far: {[int(count) for count in skipped]}): their weights no longer change",
            )

    def _dump_stuck_seeds(self, stuck: list[int]) -> None:
        """
        On rank 0, write each stuck seed's weights and the current log step's loaded batch to the run dir, so the
        non-finite step can be replayed offline: a stuck seed's weights stopped changing at its first skipped step.

        Writes stuck_seed<seed>_step<step>.pth (the policy's state dict) per stuck seed and stuck_batch_step<step>.pth
        (the batch's features, labels and navigation on the CPU, and every seed's rows of it). The batch is the current
        one, which need not be one the seed fails on.

        Args:
            stuck: the stuck seeds
        """
        if not self.trainer.is_global_zero:
            return
        output_dir = run_dir()
        step = self.global_step
        for seed_index, (seed, raw_policy) in enumerate(zip(self._seeds, self._raw_policies(), strict=True)):
            if seed in stuck:
                path = output_dir / f"stuck_seed{seed}_step{step}.pth"
                torch.save(move_data_to_device(raw_policy.state_dict(), "cpu"), path)
                LOG.error(f"Wrote seed {seed}'s weights (index {seed_index}) to {path}")
        batch = self._log_step_batch
        if batch is not None:
            path = output_dir / f"stuck_batch_step{step}.pth"
            torch.save(
                {
                    "features": batch.features.to("cpu"),
                    "labels": batch.labels.to("cpu"),
                    "navigation": batch.navigation.to("cpu"),
                    "seed_rows": {seed: self.seed_rows(index) for index, seed in enumerate(self._seeds)},
                    "global_step": step,
                    "epoch": self.current_epoch,
                },
                path,
            )
            LOG.error(f"Wrote the loaded batch of step {step} to {path}")

    @override
    def on_before_optimizer_step(self, optimizer: Optimizer) -> None:
        """
        Log the learning rate and gradient norms on log steps, and clip in the concurrent mode unless NAdamW does.
        """
        gradient_clip_val = self.training_config.lightning_trainer_config.gradient_clip_val
        if self._is_scalar_log_step():
            norms_by_name: dict[str, list[Tensor]] = defaultdict(list)
            for raw_policy in self._raw_policies():
                grads_by_module: dict[str, list[Tensor]] = defaultdict(list)
                for name, parameter in raw_policy.named_parameters():
                    if parameter.grad is not None:
                        grads_by_module[name.split(".", 1)[0]].append(parameter.grad)
                for module_name, grads in grads_by_module.items():
                    norms_by_name[f"grad_norm/{module_name}"].append(torch.nn.utils.get_total_norm(grads))
                total_norm = torch.nn.utils.get_total_norm(
                    [grad for grads in grads_by_module.values() for grad in grads],
                )
                norms_by_name["grad_norm/total"].append(total_norm)
                if gradient_clip_val:
                    norms_by_name["grad_norm/clip_scale"].append((gradient_clip_val / total_norm).clamp(max=1.0))
            if self._nadamw is not None:
                # Steps the optimizer skipped for a non-finite gradient norm so far, one count per model; 0 is healthy.
                norms_by_name["grad_norm/skipped_steps"] = list(self._nadamw.skipped_steps.unbind())
                self._stop_on_stuck_seed(self._nadamw.skipped_steps)
            self.log_dict(  # pyright: ignore[reportUnknownMemberType]
                {"trainer/lr": optimizer.param_groups[0]["lr"], **self._across_seeds(norms_by_name)},
                on_step=True,
                on_epoch=False,
                rank_zero_only=True,
            )
        if self._concurrent and self._nadamw is None:
            trainer_config = self.training_config.lightning_trainer_config
            self.configure_gradient_clipping(
                optimizer,
                trainer_config.gradient_clip_val,
                trainer_config.gradient_clip_algorithm,
            )

    @override
    def configure_gradient_clipping(
        self,
        optimizer: Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Clip every policy's gradient norm on its own, since a joint clip would couple the policies."""
        del optimizer
        assert gradient_clip_algorithm is None or gradient_clip_algorithm == "norm", gradient_clip_algorithm
        if gradient_clip_val:
            for policy in self.policies:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), gradient_clip_val)

    @override
    def transfer_batch_to_device(
        self,
        batch: TrainingSample | SlotBatch,
        device: torch.device,
        dataloader_idx: int,
    ) -> TrainingSample:
        """Copy and augment the batch on a separate stream, overlapping the previous step's compute."""
        slot_batch = batch if isinstance(batch, SlotBatch) else None
        if slot_batch is not None:
            assert self.batch_slots is not None
            batch = self.batch_slots.materialize(slot_batch)
        assert isinstance(batch, TrainingSample)
        if device.type != "cuda" or not self.training_config.copy_batch_on_side_stream:
            copied = super().transfer_batch_to_device(batch, device, dataloader_idx)
            if slot_batch is not None and self.batch_slots is not None:
                self.batch_slots.release(slot_batch, torch.cuda.current_stream(device))
            return self._augmented(copied)
        stream = self._h2d_stream
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._h2d_stream = stream
            self._h2d_event = torch.cuda.Event()
        with torch.cuda.stream(stream):
            # The batch is pinned, so its copy need not block the host.
            copied = batch.to(device, non_blocking=True)
            if slot_batch is not None and self.batch_slots is not None:
                self.batch_slots.release(slot_batch, stream)
            moved = self._augmented(copied)
        assert self._h2d_event is not None
        self._h2d_event.record(stream)
        return moved

    @override
    def on_train_batch_start(
        self,
        batch: TrainingSample,
        batch_idx: int,
    ) -> None:
        """
        Make the compute stream wait until the batch copy and augmentation have finished, and on a log step copy the
        parameters the update ratio is measured from.
        """
        del batch_idx
        self._copy_pre_step_parameters()
        if self._h2d_event is not None:
            compute_stream = torch.cuda.current_stream()
            self._h2d_event.wait(compute_stream)
            for bundle in (batch.features, batch.labels, batch.navigation):
                for _, tensor in bundle.named_tensors():
                    tensor.record_stream(compute_stream)

    @override
    def on_train_epoch_start(self) -> None:
        """
        Refresh the loss weights and run every policy's epoch hook, clearing re-initialized parameters' moments; where
        a hook changed what its policy trains, drop the recorded step, so the epoch's first step records it again.
        """
        self._loss_weights = self.policy.loss_weights(self.current_epoch)
        for name, tensor in self._loss_weight_tensors.items():
            tensor.fill_(self._loss_weights[name])
        for seed, raw_policy in zip(self._seeds, self._raw_policies(), strict=True):
            # A re-initialization draws from its own seed and epoch, the same on every rank; manual_seed also seeds the
            # CUDA generator, which the fork hands back so each rank keeps its own noise stream.
            forked_devices = [self.device] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=forked_devices):  # pyright: ignore[reportUnknownMemberType]
                torch.manual_seed(seed + _REINIT_SEED_STRIDE * self.current_epoch)  # pyright: ignore[reportUnknownMemberType]
                reinitialized = raw_policy.on_train_epoch_start(self.current_epoch)
            if not reinitialized:
                continue
            if self._nadamw is not None:
                self._nadamw.clear_moments(reinitialized)
                self._nadamw.resync_averages(reinitialized)
                self._nadamw.resync_starts(reinitialized)
            else:
                optimizer = cast(Optimizer, cast(Any, self.optimizers()).optimizer)
                for parameter in reinitialized:
                    optimizer.state.pop(parameter, None)
        if self._captured is not None and self._trainable_structure() != self._captured_structure:
            trainable = sum(
                parameter.numel() for parameter in self._raw_policies()[0].parameters() if parameter.requires_grad
            )
            LOG.info(
                f"The policies changed what they train at epoch {self.current_epoch} ({trainable} trainable "
                "parameters per policy now); the training step is recorded again",
            )
            self._captured = None

    def _param_groups(self, raw_policy: AnyPolicy, optimizer_config: OptimizerConfig) -> list[dict[str, Any]]:
        """
        Split one policy's parameters into groups by learning rate, warmups, weight decay and, with Muon, optimizer.

        Only the weight matrices and kernels of leaf modules decay; embedding tables and free parameters do not. A
        parameter's learning rate and warmups are LearningRates'. Its weight decay is weight_decay, or that of its
        longest weight_decays prefix: toward zero the entry's strength for the matrices, toward start a start_decay for
        every parameter under the prefix, scaled so the pull follows learning_rate without the multipliers.
        With muon.enabled every decayed matrix of at least muon.min_rows output rows and muon.min_columns inputs
        outside the muon.exclude prefixes goes to Muon, the rest to AdamW; a fused projection's Muon group orthogonalizes
        each of its row blocks (row_blocks) on its own.

        Args:
            raw_policy: the uncompiled policy
            optimizer_config: the learning rate, weight decays, multipliers and Muon settings

        Returns:
            per learning rate, the unmultiplied first, the Muon groups when enabled, the decayed group, then the
            undecayed group; each group carries start_decay and warmups, with Muon also use_muon and row_blocks

        Raises:
            ValueError: if a multiplier's, a weight decay's, a warmup's or an exclusion's prefix matches none of the
                policy's parameter names, or a parameter pulled toward its start has a learning rate of 0.
        """
        learning_rates = LearningRates(
            optimizer_config,
            self.training_config.lr_schedule_config,
            self.training_config.effective_max_epochs,
        )
        decays = {entry.prefix: entry for entry in optimizer_config.weight_decays}
        muon = optimizer_config.muon
        excluded = muon.exclude if muon.enabled else []
        parameter_names = {id(parameter): name for name, parameter in raw_policy.named_parameters()}
        unmatched = learning_rates.unmatched_prefixes(parameter_names.values())
        for setting, prefixes in (("weight_decays", list(decays)), ("muon.exclude", excluded)):
            matched = {prefix for name in parameter_names.values() for prefix in matching_prefixes(prefixes, name)}
            if set(prefixes) - matched:
                unmatched[setting] = sorted(set(prefixes) - matched)
        for setting, prefixes in unmatched.items():
            raise ValueError(f"{setting} prefixes match no parameter: {prefixes}")
        # Keyed by (peak learning rate, matrix, Muon, row blocks, weight decay, start decay, warmups); without Muon the
        # groups and their order are the AdamW-only ones. The empty name is a parameter under no prefix.
        shared_warmups = learning_rates.warmups("")
        parameters_by_group: dict[
            tuple[float, bool, bool, int, float, float, tuple[tuple[float, float], ...]],
            list[Tensor],
        ] = {
            **(
                {
                    (
                        learning_rates.peak("", use_muon=True),
                        True,
                        True,
                        1,
                        optimizer_config.weight_decay,
                        0.0,
                        shared_warmups,
                    ): [],
                }
                if muon.enabled
                else {}
            ),
            (
                learning_rates.peak("", use_muon=False),
                True,
                False,
                1,
                optimizer_config.weight_decay,
                0.0,
                shared_warmups,
            ): [],
            (learning_rates.peak("", use_muon=False), False, False, 1, 0.0, 0.0, shared_warmups): [],
        }
        seen: set[int] = set()
        for module in cast(torch.nn.Module, raw_policy).modules():
            # MultiheadAttention owns its in_proj weights directly but has out_proj as a child.
            is_leaf = next(module.children(), None) is None or isinstance(module, torch.nn.MultiheadAttention)
            for parameter in module.parameters(recurse=False):
                if id(parameter) in seen or not parameter.requires_grad:
                    continue
                seen.add(id(parameter))
                is_matrix = parameter.ndim >= 2 and is_leaf and not isinstance(module, torch.nn.Embedding)
                name = parameter_names[id(parameter)]
                blocks = row_blocks(module, parameter)
                use_muon = (
                    muon.enabled
                    and is_matrix
                    and parameter.shape[0] // blocks >= muon.min_rows
                    and parameter.numel() // parameter.shape[0] >= muon.min_columns
                    and not matching_prefixes(excluded, name)
                )
                peak_lr = learning_rates.peak(name, use_muon)
                weight_decay = optimizer_config.weight_decay if is_matrix else 0.0
                start_decay = 0.0
                decay_prefixes = matching_prefixes(decays, name)
                if decay_prefixes:
                    decay = decays[max(decay_prefixes, key=len)]
                    if decay.toward == WeightDecayTarget.zero:
                        weight_decay = decay.strength if is_matrix else 0.0
                    elif peak_lr == 0.0:
                        raise ValueError(f"{name} has a learning rate of 0, so nothing pulls it toward its start")
                    else:
                        weight_decay = 0.0
                        start_decay = decay.strength * optimizer_config.learning_rate / peak_lr
                key = (
                    peak_lr,
                    is_matrix,
                    use_muon,
                    blocks if use_muon else 1,
                    weight_decay,
                    start_decay,
                    learning_rates.warmups(name),
                )
                parameters_by_group.setdefault(key, []).append(parameter)
        return [
            {
                "params": parameters,
                "weight_decay": weight_decay,
                "start_decay": start_decay,
                "lr": peak_lr,
                # Lists, as a checkpoint's weights_only load hands them back.
                "warmups": [list(warmup) for warmup in warmups],
                **({"use_muon": use_muon, "row_blocks": blocks} if muon.enabled else {}),
            }
            for (
                peak_lr,
                _,
                use_muon,
                blocks,
                weight_decay,
                start_decay,
                warmups,
            ), parameters in parameters_by_group.items()
        ]

    @override
    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """
        Build one AdamW over every policy with the per-step learning-rate schedule.

        NAdamW serves the concurrent mode when configured; either is element-wise, so the policies stay independent.
        """
        optimizer_config: OptimizerConfig = self.training_config.optimizer_config
        trainer_config = self.training_config.lightning_trainer_config
        self._gradient_all_reduce = resolve_gradient_all_reduce(
            self.training_config.symmetric_gradient_memory,
            self.training_config.bf16_gradient_all_reduce,
            self.trainer.num_nodes,
        )
        policy_groups = [self._param_groups(raw_policy, optimizer_config) for raw_policy in self._raw_policies()]
        group_sizes = ", ".join(
            f"{'Muon' if group.get('use_muon') else 'AdamW'} lr {group['lr']:g} decay {group['weight_decay']} on "
            f"{sum(p.numel() for groups in policy_groups for p in groups[index]['params'])}"
            for index, group in enumerate(policy_groups[0])
        )
        LOG.info(f"Param groups, by parameters: {group_sizes}, over {len(policy_groups)} policies")
        optimizer: Optimizer
        if optimizer_config.nadamw and self._concurrent:
            assert not optimizer_config.amsgrad, "nadamw has no amsgrad"
            assert trainer_config.gradient_clip_algorithm in (None, "norm"), trainer_config.gradient_clip_algorithm
            nccl_backend = _multi_rank_nccl_backend() if self._gradient_all_reduce.symmetric_memory else None
            if nccl_backend is not None:
                # torch.cuda.MemPool refuses expandable segments; they only matter for the caching allocator's own blocks.
                torch.cuda.memory._set_allocator_settings("expandable_segments:False")  # pyright: ignore[reportPrivateUsage]
                self._gradient_pool = torch.cuda.MemPool(nccl_backend.mem_allocator, symmetric=True)
            muon = optimizer_config.muon
            if muon.enabled:
                orthogonalization_group: dist.ProcessGroup | None = None
                ranks_per_node = self.trainer.num_devices
                if muon.shard_orthogonalization and _multi_rank_nccl_backend() is not None and ranks_per_node > 1:
                    # Lightning numbers the ranks node by node, so consecutive blocks are the nodes.
                    orthogonalization_group = cast(
                        "tuple[dist.ProcessGroup, list[dist.ProcessGroup]]",
                        dist.new_subgroups(group_size=ranks_per_node),  # pyright: ignore[reportUnknownMemberType]
                    )[0]
                    LOG.info(f"Muon splits the Newton-Schulz work over the {ranks_per_node} ranks of each node")
                self._nadamw = Muon(
                    policy_groups,
                    lr=optimizer_config.learning_rate,
                    momentum=muon.momentum,
                    nesterov=muon.nesterov,
                    ns_steps=muon.ns_steps,
                    lr_adjustment=muon.lr_adjustment,
                    betas=(0.9, optimizer_config.adam_beta2),
                    max_grad_norm=trainer_config.gradient_clip_val,
                    gradient_pool=self._gradient_pool,
                    ema_decays=optimizer_config.ema_decays,
                    adamw_nesterov=optimizer_config.adam_nesterov,
                    orthogonalization_group=orthogonalization_group,
                )
            else:
                self._nadamw = NAdamW(
                    policy_groups,
                    lr=optimizer_config.learning_rate,
                    betas=(0.9, optimizer_config.adam_beta2),
                    max_grad_norm=trainer_config.gradient_clip_val,
                    gradient_pool=self._gradient_pool,
                    ema_decays=optimizer_config.ema_decays,
                    nesterov=optimizer_config.adam_nesterov,
                )
            if nccl_backend is not None and self._gradient_pool is not None:
                nccl_backend.register_mem_pool(self._gradient_pool)
                LOG.info("Gradient buffers in NCCL symmetric memory")
                torch.cuda.memory._set_allocator_settings(os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))  # pyright: ignore[reportPrivateUsage]
            optimizer = self._nadamw
        else:
            assert not optimizer_config.adam_nesterov, (
                "adam_nesterov needs nadamw, which takes no gradient accumulation"
            )
            assert not optimizer_config.muon.enabled, "muon needs nadamw, which takes no gradient accumulation"
            if optimizer_config.nadamw:
                LOG.info("nadamw takes no gradient accumulation; using torch's AdamW")
            if optimizer_config.ema_decays:
                LOG.info("torch's AdamW keeps no weight averages; ema_decays only applies to nadamw")
            assert not any(group["start_decay"] for group in policy_groups[0]), (
                "a weight decay toward start needs nadamw, which takes no gradient accumulation"
            )
            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": [parameter for groups in policy_groups for parameter in groups[index]["params"]],
                        "weight_decay": group["weight_decay"],
                        "lr": group["lr"],
                        "warmups": group["warmups"],
                    }
                    for index, group in enumerate(policy_groups[0])
                ],
                lr=optimizer_config.learning_rate,
                betas=(0.9, optimizer_config.adam_beta2),
                amsgrad=optimizer_config.amsgrad,
                fused=optimizer_config.fused and torch.cuda.is_available(),
                foreach=optimizer_config.foreach,
            )
        total_steps = int(self.trainer.estimated_stepping_batches)
        assert self.trainer.max_epochs is not None, "Trainer must be built with max_epochs set"
        steps_per_epoch = max(1, total_steps // max(1, self.trainer.max_epochs))
        scheduler = LearningRateScheduler(
            optimizer,
            LearningRates(optimizer_config, self.training_config.lr_schedule_config, self.trainer.max_epochs),
            steps_per_epoch,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    @override
    def on_train_start(self) -> None:
        """
        Seed this rank's random draws, then keep a host copy of every policy's weights on rank 0, which the weight
        drift is measured from.
        """
        seed_rank(self.trainer.global_rank, self.trainer.world_size, self.current_epoch)
        if self.trainer.is_global_zero:
            self._start_parameters = [
                {name: parameter.detach().to("cpu", copy=True) for name, parameter in raw_policy.named_parameters()}
                for raw_policy in self._raw_policies()
            ]

    def _weight_drifts(self) -> dict[str, list[Tensor]]:
        """
        Measure how far every policy's modules moved since the start of this run, or of its last resume.

        Returns:
            per module, every seed's norm of the change in percent of the start norm; modules starting at zero left out
        """
        drifts_by_name: dict[str, list[Tensor]] = defaultdict(list)
        for raw_policy, start_parameters in zip(self._raw_policies(), self._start_parameters, strict=True):
            changes_by_module: dict[str, list[Tensor]] = defaultdict(list)
            starts_by_module: dict[str, list[Tensor]] = defaultdict(list)
            for name, parameter in raw_policy.named_parameters():
                module_name = ".".join(name.split(".")[:2])
                changes_by_module[module_name].append(parameter.detach().cpu() - start_parameters[name])
                starts_by_module[module_name].append(start_parameters[name])
            for module_name, changes in changes_by_module.items():
                start_norm = torch.nn.utils.get_total_norm(starts_by_module[module_name])
                if start_norm > 0:
                    drift_percent = 100.0 * torch.nn.utils.get_total_norm(changes) / start_norm
                    drifts_by_name[f"weight_drift_percent/{module_name}"].append(drift_percent)
        return drifts_by_name

    def _copy_pre_step_parameters(self) -> None:
        """
        On a log step, copy the trainable parameters before the step, which the update ratio is measured from: a
        recorded step updates them inside its replay in training_step, before on_before_optimizer_step, so the copy is
        taken at the batch's start.
        """
        if not self._is_scalar_log_step():
            return
        self._pre_step_parameters = []
        for raw_policy in self._raw_policies():
            parameters_by_module: dict[str, list[Tensor]] = defaultdict(list)
            for name, parameter in raw_policy.named_parameters():
                if parameter.requires_grad:
                    parameters_by_module[".".join(name.split(".")[:2])].append(parameter)
            self._pre_step_parameters.append(
                {
                    module_name: (parameters, [parameter.detach().clone() for parameter in parameters])
                    for module_name, parameters in parameters_by_module.items()
                },
            )

    @override
    def on_train_batch_end(self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int) -> None:
        """
        After a log step's optimizer step, log every module's update ratio: the norm of that step's change of its
        parameters over their norm, the learning rate the module effectively got. About 1e-4 to 1e-2 is healthy; near 0
        a module stalls (or the step was skipped), from 1e-1 up it is thrown around.
        """
        del outputs, batch, batch_idx
        if not self._pre_step_parameters:
            return
        ratios_by_name: dict[str, list[Tensor]] = defaultdict(list)
        for modules in self._pre_step_parameters:
            for module_name, (parameters, before) in modules.items():
                before_norm = torch.nn.utils.get_total_norm(before)
                change = torch.nn.utils.get_total_norm(
                    [parameter.detach() - copy for parameter, copy in zip(parameters, before, strict=True)],
                )
                # NaN for a module still at zero (a zero-initialized head before its first update), so every seed keeps
                # one value per module and the mean over the seeds skips it.
                ratios_by_name[f"update_ratio/{module_name}"].append(
                    change / before_norm if before_norm > 0 else torch.full_like(change, float("nan")),
                )
        self._pre_step_parameters = []
        self.log_dict(  # pyright: ignore[reportUnknownMemberType]
            self._across_seeds(ratios_by_name),
            on_step=True,
            on_epoch=False,
            rank_zero_only=True,
        )

    @override
    def on_train_epoch_end(self) -> None:
        """
        Log every policy's per-module parameter norms and, on rank 0, their drift since the start, then save and prune
        the checkpoint files on the kept epochs.
        """
        weight_norms_by_name: dict[str, list[Tensor]] = defaultdict(list)
        for raw_policy in self._raw_policies():
            parameters_by_module: dict[str, list[Tensor]] = defaultdict(list)
            for name, parameter in raw_policy.named_parameters():
                parameters_by_module[".".join(name.split(".")[:2])].append(parameter.detach())
            for module_name, parameters in parameters_by_module.items():
                weight_norms_by_name[f"weight_norm/{module_name}"].append(torch.nn.utils.get_total_norm(parameters))
        self.log_dict(  # pyright: ignore[reportUnknownMemberType]
            self._across_seeds(weight_norms_by_name),
            on_step=False,
            on_epoch=True,
            rank_zero_only=True,
        )
        if self._nadamw is not None:
            # AdamW's step size before the learning rate, per module; modules Muon trains have none.
            step_rms_by_name: dict[str, list[Tensor]] = defaultdict(list)
            for raw_policy in self._raw_policies():
                trainable_by_module: dict[str, list[Tensor]] = defaultdict(list)
                for name, parameter in raw_policy.named_parameters():
                    if parameter.requires_grad:
                        trainable_by_module[".".join(name.split(".")[:2])].append(parameter)
                for module_name, parameters in trainable_by_module.items():
                    step_rms = self._nadamw.normalized_step_rms(parameters)
                    if step_rms is not None:
                        step_rms_by_name[f"adam_step_rms/{module_name}"].append(step_rms)
            if step_rms_by_name:
                self.log_dict(  # pyright: ignore[reportUnknownMemberType]
                    self._across_seeds(step_rms_by_name),
                    on_step=False,
                    on_epoch=True,
                    rank_zero_only=True,
                )
        if self._start_parameters:
            self.log_dict(  # pyright: ignore[reportUnknownMemberType]
                self._across_seeds(self._weight_drifts()),
                on_step=False,
                on_epoch=True,
                rank_zero_only=True,
            )
        if not self.training_config.save_model_checkpoint:
            return
        assert self.trainer.max_epochs is not None, "Trainer must be built with max_epochs set"
        epoch = self.current_epoch
        keep_all = self.training_config.keep_all_checkpoints
        keep_epochs = (
            list(range(self.trainer.max_epochs)) if keep_all else self.training_config.epochs_to_keep_checkpoints_for
        )
        on_cadence = keep_all or (epoch + 1) % self.training_config.effective_checkpoint_every_n_epochs == 0
        if not (on_cadence or epoch in keep_epochs or epoch + 1 >= self.trainer.max_epochs):
            return
        output_dir = run_dir()
        # Every rank builds the model part like Trainer.save_checkpoint does; rank 0 adds the optimizer and trainer
        # state and writes it all straight as split files.
        checkpoint = cast(
            dict[str, Any],
            self.trainer._checkpoint_connector.dump_checkpoint(  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
                weights_only=not self.trainer.is_global_zero,
            ),
        )
        if not self.trainer.is_global_zero:
            return
        split_checkpoint(
            move_data_to_device(checkpoint, "cpu"),
            [next(iter(raw_policy.state_dict())) for raw_policy in self._raw_policies()],
            self._seeds,
            output_dir,
            epoch,
        )
        if self._nadamw is not None:
            for decay_index, decay in enumerate(self._nadamw.ema_decays):
                save_averaged_models(
                    output_dir,
                    epoch,
                    self._seeds,
                    decay,
                    [self._averaged_state_dict(raw_policy, decay_index) for raw_policy in self._raw_policies()],
                )
        LOG.info(f"Saved checkpoint files for epoch {epoch}.")
        prune_checkpoints(output_dir, epoch, keep_epochs, keep_training_state=keep_all)

    def _averaged_state_dict(self, raw_policy: AnyPolicy, decay_index: int) -> dict[str, Tensor]:
        """
        One policy's state dict with every parameter the optimizer holds replaced by one of its exponential moving
        averages; a parameter frozen during the training keeps the average, which closes in on its frozen value.

        Args:
            raw_policy: the uncompiled policy
            decay_index: which average, by the position of its decay in the optimizer's ema_decays

        Returns:
            the state dict on the CPU; buffers and the parameters frozen from the start are the policy's own
        """
        nadamw = self._nadamw
        assert nadamw is not None
        averages = {
            name: nadamw.averaged_parameter(parameter, decay_index)
            for name, parameter in raw_policy.named_parameters()
            if nadamw.holds(parameter)
        }
        state_dict: dict[str, Tensor] = {}
        for name, tensor in raw_policy.state_dict().items():
            average = averages.get(name)
            state_dict[name] = (cast(Tensor, tensor) if average is None else average).detach().cpu()
        return state_dict
