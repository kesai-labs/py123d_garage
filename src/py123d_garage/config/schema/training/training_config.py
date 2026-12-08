# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from py123d_garage.api.abstract_offline_data_source_config import OfflineTrainingDataSourceConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.training.photometric_augmentation_config import CameraAugmentationConfig
from py123d_garage.datatypes.numerics import NonNegativeInt, PositiveInt


@dataclass
class WandbConfig:
    """W&B logging, the trainer's only logger."""

    # Log to W&B; false trains without any logger.
    enabled: bool = True
    # W&B project the runs go to.
    project: str = "py123d_garage"
    # W&B user or team; null uses the account default.
    entity: str | None = None
    # W&B mode: online, offline or disabled.
    mode: str = "online"
    # Run name; null lets W&B pick one.
    name: str | None = None
    # Group name that bundles related runs in the W&B UI.
    group: str | None = None
    # Free labels to filter runs by.
    tags: list[str] = field(default_factory=list)
    # Upload checkpoints to W&B as artifacts.
    log_model: bool = False


@dataclass
class LrMultiplierConfig:
    """A learning-rate factor for the parameters under one name prefix."""

    # Parameter-name prefix, e.g. bev_encoder.vision_encoder; matches that name and every name below it.
    prefix: str
    # Factor on the learning rate through the whole schedule.
    multiplier: float


class WeightDecayTarget(str, Enum):
    """The values a weight decay pulls the parameters toward."""

    # Zero, the usual weight decay.
    zero = "zero"
    # The values the parameters have when the training starts, e.g. a pretrained encoder's.
    start = "start"


@dataclass
class WeightDecayConfig:
    """The weight decay of the parameters under one name prefix."""

    # Parameter-name prefix, e.g. bev_encoder.vision_encoder; matches that name and every name below it.
    prefix: str
    # Share of the distance to the target a parameter loses per step and unit of learning rate. Toward zero that
    # learning rate is the parameter's own, multipliers included, as for weight_decay; toward start it is
    # learning_rate times the schedule without the multipliers, so every layer of a layer-wise decay is pulled alike.
    strength: float
    # What the parameters are pulled toward. zero decays the weight matrices and kernels only, as weight_decay does;
    # start pulls every parameter under the prefix, biases and norms too. Parameters a policy re-initializes during the
    # training are pulled toward their new values from then on. start needs nadamw.
    toward: WeightDecayTarget = WeightDecayTarget.zero


class LrScheduleShape(str, Enum):
    """The learning rate's curve over the training, a factor in [0, 1] on every parameter's own rate."""

    # Every cycle of cycle_epochs holds at 1, then falls in a half cosine to min_factor over its decay_epochs.
    cosine = "cosine"
    # 1, times drop_factor from each epoch of drop_epochs on.
    drop = "drop"


@dataclass
class LrWarmupConfig:
    """A linear rise of the learning rate from 0 to its scheduled value; outside the rise it changes nothing."""

    # Epoch the rise starts at; fractions of an epoch are allowed.
    start_epoch: float
    # Epochs the rise takes.
    epochs: float
    # Parameter-name prefix the warmup applies to, matching that name and every name below it, on top of the warmups
    # without a prefix; null applies it to every parameter.
    prefix: str | None = None


@dataclass
class LrScheduleConfig:
    """
    How the learning rate moves over the training: one shape for every parameter, times the warmups.

    A parameter's rate at a step is its peak rate (optimizer_config) times the shape's factor times the factor of
    every warmup that applies to it. A field of another shape than the chosen one must keep its default.
    """

    # The curve over the training.
    shape: LrScheduleShape = LrScheduleShape.cosine
    # cosine: the epochs of each cycle, e.g. [3, 15, 2]; the training runs for their total unless max_epochs stops it
    # earlier. Null is one cycle over max_epochs.
    cycle_epochs: list[int] | None = None
    # cosine: per cycle, the epochs at its end the half cosine takes; the cycle holds at 1 before them. 0 holds the whole
    # cycle. Null decays every cycle from the end of the warmup that opens it.
    decay_epochs: list[float] | None = None
    # cosine: the factor every cycle ends at.
    min_factor: float = 0.0
    # drop: the epochs the rate falls at; several drops multiply.
    drop_epochs: list[float] = field(default_factory=list)
    # drop: the factor of one drop.
    drop_factor: float = 0.1
    # Linear warmups, each at any epoch, for every parameter or for one prefix; a cosine restart gets one only when
    # it is listed here.
    warmups: list[LrWarmupConfig] = field(default_factory=lambda: [LrWarmupConfig(start_epoch=0.0, epochs=1.0)])

    @classmethod
    def cosine_cycles(cls, cycle_epochs: list[int], warmup_fraction: float = 0.05) -> LrScheduleConfig:
        """
        Cosine cycles that each open with a warmup.

        Args:
            cycle_epochs: the epochs of each cycle.
            warmup_fraction: the part of every cycle its warmup takes.

        Returns:
            the schedule.
        """
        starts = [sum(cycle_epochs[:index]) for index in range(len(cycle_epochs))]
        return cls(
            cycle_epochs=cycle_epochs,
            warmups=[
                LrWarmupConfig(start_epoch=float(start), epochs=warmup_fraction * length)
                for start, length in zip(starts, cycle_epochs, strict=True)
            ],
        )

    @classmethod
    def warmup_stable_decay(cls, epochs: int, decay_epochs: float, warmup_epochs: float) -> LrScheduleConfig:
        """
        One cycle that rises linearly to the peak, holds there, and falls in a half cosine to 0 over its last epochs.

        Args:
            epochs: the cycle's length.
            decay_epochs: the epochs at the end the cosine takes.
            warmup_epochs: the epochs the linear rise at the start takes.

        Returns:
            the schedule.
        """
        return cls(
            cycle_epochs=[epochs],
            decay_epochs=[decay_epochs],
            warmups=[LrWarmupConfig(start_epoch=0.0, epochs=warmup_epochs)],
        )


class MuonLrAdjustment(str, Enum):
    """How a matrix's shape scales Muon's learning rate."""

    # 0.2 sqrt(max(rows, columns)), Moonlight's AdamW-like update size: AdamW's learning rate carries over.
    match_rms_adamw = "match_rms_adamw"
    # sqrt(max(1, rows / columns)), Keller Jordan's; wants a learning rate of about 0.02.
    original = "original"


@dataclass
class MuonConfig:
    """
    Muon for the decayed weight matrices, AdamW for everything else (see Muon).

    The learning rate, its multipliers and the weight decay are AdamW's, the rate times lr_multiplier: lr_adjustment
    match_rms_adamw sizes the orthogonalized updates like AdamW's.
    """

    # Train the decayed matrices with Muon; false, the default, keeps AdamW everywhere. Needs nadamw, without gradient
    # accumulation.
    enabled: bool = False
    # Parameter-name prefixes that stay on AdamW, matching that name and every name below it; every prefix must match a
    # parameter. By default every BEV policy's pretrained vision encoder, which was pretrained with AdamW.
    exclude: list[str] = field(default_factory=lambda: ["bev_encoder.vision_encoder"])
    # Matrices with fewer output rows stay on AdamW: the output heads (box, class, BEV semantic and planner outputs
    # have 1 to 12), where giving every output direction the same step size is wrong.
    min_rows: NonNegativeInt = 32
    # Matrices with fewer inputs stay on AdamW: the input embeddings of speed, state and actions (1 to 3), which act as
    # embedding tables, as Muon leaves those to AdamW.
    min_columns: NonNegativeInt = 32
    # Muon's momentum.
    momentum: float = 0.95
    # Orthogonalize the Nesterov look-ahead rather than the momentum itself.
    nesterov: bool = True
    # Newton-Schulz iterations per orthogonalization.
    ns_steps: PositiveInt = 5
    # How a matrix's shape scales its learning rate.
    lr_adjustment: MuonLrAdjustment = MuonLrAdjustment.match_rms_adamw
    # Factor on the learning rate of every matrix Muon trains, on top of lr_multipliers; it scales their weight decay
    # too, which is per unit of learning rate.
    lr_multiplier: float = 1.0
    # Split the Newton-Schulz work over the ranks of each node and all-gather the results within the node, rather than
    # every rank orthogonalizing every matrix; the same updates, nothing crosses nodes.
    shard_orthogonalization: bool = True


@dataclass
class OptimizerConfig:
    """AdamW and Muon settings: every parameter's peak learning rate and decay; lr_schedule_config moves the rate."""

    # Peak learning rate, which the schedule's factors scale down.
    learning_rate: float = 3.0e-4
    # Learning-rate factors by parameter-name prefix, e.g. [{prefix: bev_encoder.vision_encoder, multiplier: 0.1}]; a
    # parameter takes the factor of its longest matching prefix, 1 without one. Every prefix must match a parameter.
    lr_multipliers: list[LrMultiplierConfig] = field(default_factory=list)
    # AdamW weight decay of the weight matrices and kernels, toward zero.
    weight_decay: float = 0.01
    # Weight decays by parameter-name prefix, e.g. [{prefix: bev_encoder.vision_encoder, strength: 0.1, toward:
    # start}], in place of weight_decay; a parameter takes the entry of its longest matching prefix. Every prefix must
    # match a parameter.
    weight_decays: list[WeightDecayConfig] = field(default_factory=list)
    # AdamW beta2, how slowly the average of squared gradients forgets; lower values react faster.
    adam_beta2: float = 0.999
    # NAdamW, AlgoPerf's baseline: each update takes the first moment one step ahead, beta1 * m + (1 - beta1) * g;
    # false, the default, is plain AdamW. nadamw only (no gradient accumulation); torch's NAdam is a different
    # algorithm.
    adam_nesterov: bool = False
    # Muon for the decayed weight matrices outside muon.exclude; nadamw only (no gradient accumulation).
    muon: MuonConfig = field(default_factory=MuonConfig)
    # Decays per step of exponential moving averages of every seed's trained parameters, one average per decay, each
    # saved as model_ema<decay>_<seed>_<epoch>.pth next to the raw weights and re-synced where a policy re-initializes
    # parameters; an empty list keeps none. The default 0.9998 averages over about 5,000 steps,
    # under an epoch of the BEVFormer presets (about 6,000 steps at the global batch of 256). A single seed trains
    # with torch's AdamW, which keeps no average.
    ema_decays: list[float] = field(default_factory=lambda: [0.9998])
    # Use the AMSGrad variant of AdamW.
    amsgrad: bool = False
    # Use our own fast clip and AdamW kernel per seed; with gradient accumulation torch's AdamW runs instead.
    nadamw: bool = True
    # Run that kernel right after each seed's backward; false runs all seeds' updates at the end of the step.
    nadamw_in_graph: bool = True
    # Use torch's fused CUDA AdamW kernel; ignored on CPU.
    fused: bool = True
    # Use torch's foreach AdamW update; torch does not allow it together with fused.
    foreach: bool = False


@dataclass
class DataLoaderConfig:
    """DataLoader arguments; batch_size and num_workers are per device."""

    # Samples per step for each seed on each device.
    batch_size: int = 64
    # Worker processes that build the features on each device.
    num_workers: int = 8
    # Keep the workers alive between epochs so the GPU does not wait for them to restart.
    persistent_workers: bool = True
    # Page-locked host memory, needed for async copies to the GPU.
    pin_memory: bool = True
    # Drop the last short batch so shapes stay fixed for the compiled model.
    drop_last: bool = True
    # Batches each worker loads ahead, ~0.1 GB of shared memory each; null keeps the DataLoader's 2.
    prefetch_factor: int | None = 2
    # Hand batches over in sampler order; false takes them as workers finish, so reruns are not byte-identical.
    in_order: bool = False


@dataclass
class LightningTrainerConfig:
    """Arguments passed to lightning.Trainer as-is."""

    # Number of epochs to train. Null trains to the end of lr_schedule_config.cycle_epochs; a number below their total
    # stops the schedule early, as a smoke run does. Without cycles it must be set.
    max_epochs: int | None = None
    # Stop after this many steps if that comes before max_epochs; -1 means no step limit.
    max_steps: int = -1
    # Batches per epoch: a float is a fraction of the data, an int is a count.
    limit_train_batches: Any = 1.0
    # Batches summed into one optimizer step.
    accumulate_grad_batches: int = 1
    # Gradient clipping threshold; null turns clipping off. At 1.0 the BEVFormer midtrains (total norm 2.2-3.5) clip
    # every step (grad_norm/clip_scale 0.29-0.46 from step 1k to 30k), so each step is scaled by the total norm; a
    # threshold above the steady norm (5.0) clips spikes only.
    gradient_clip_val: float | None = 1.0
    # Clip by norm or by value; null means norm.
    gradient_clip_algorithm: str | None = "norm"
    # Device type: gpu or cpu.
    accelerator: str = "gpu"
    # Devices per node; "auto" takes every GPU on the node, so set it in single-GPU jobs.
    devices: Any = "auto"
    # Number of nodes; must match the SLURM allocation.
    num_nodes: int = 1
    # Lightning strategy; "auto" picks DDP on many devices and a single device otherwise.
    strategy: str = "auto"
    # Training precision; bf16-mixed runs the forward and loss in bf16.
    precision: str = "bf16-mixed"
    # Let cuDNN search for the fastest kernels; good when input shapes stay fixed.
    benchmark: bool = True
    # Steps between scalar logs; also how often debug metrics and gradient norms are computed.
    log_every_n_steps: int = 1000
    # Lightning profiler, simple or advanced; null turns it off.
    profiler: str | None = None


@dataclass
class TrainingConfig:
    """Settings of the train entry point; works for any policy."""

    # The policy to train: model, feature builders and losses.
    policy_config: PolicyConfig = field(default_factory=PolicyConfig)
    # Datasets to train on; more than one entry makes a mixture.
    offline_data_sources: list[OfflineTrainingDataSourceConfig] = field(default_factory=list)
    # Samples per epoch, reached by scaling every source's weight alike; None draws each source by its weight alone.
    samples_per_epoch: PositiveInt | None = None
    # Optimizer settings: every parameter's peak learning rate and decay.
    optimizer_config: OptimizerConfig = field(default_factory=OptimizerConfig)
    # How the learning rate moves over the training.
    lr_schedule_config: LrScheduleConfig = field(default_factory=LrScheduleConfig)
    # DataLoader settings.
    dataloader_config: DataLoaderConfig = field(
        default_factory=DataLoaderConfig,
    )
    # lightning.Trainer settings.
    lightning_trainer_config: LightningTrainerConfig = field(
        default_factory=LightningTrainerConfig,
    )
    # W&B logging settings.
    wandb_config: WandbConfig = field(default_factory=WandbConfig)
    # Camera image augmentation, used in training only.
    camera_augmentation: CameraAugmentationConfig = field(default_factory=CameraAugmentationConfig)

    # Policies trained side by side, one per seed; 3 epochs then make one pass over the data per seed.
    num_seeds: PositiveInt = 3
    # Loaded batch as a multiple of batch_size, split into one chunk per seed; null means num_seeds.
    loaded_batch_factor: float | None = None
    # Read the policy's tensors from each source's prebuilt cache store; the rest are built live.
    read_from_cache_store: bool = True
    # Check at startup that the cache stores hold every selected scene; a stage that follows a checked stage on the
    # same stores and a subset of its scenes can skip it.
    check_cache_coverage: bool = True
    # Worker processes for scene filtering and cache store checks at startup.
    startup_num_workers: int = 36
    # Local directory the cache store files are copied to on first read; null reads them in place.
    cache_mirror_root: str | None = None
    # Parallel copy threads per rank when filling the mirror; more threads copy faster.
    cache_mirror_copy_threads: PositiveInt = 16
    # Save per-scene tensors (ego status, labels, target points) under the mirror root so later epochs skip the logs.
    session_cache: bool = True
    # Low-priority processes per rank that fill the session cache after the dataset build; 0 leaves it to the loader.
    session_cache_fill_processes: NonNegativeInt = 9
    # SQLite page-cache pages per session-cache shard in every loader process; diskcache's 8192 cost 512 MB per worker.
    session_cache_sqlite_cache_pages: PositiveInt = 1024
    # Logs of each source's store a loader worker keeps open. An open log maps its file, which costs page tables in every
    # worker: with 16384 the 448 workers of a node reach 50 GB after 40 minutes and 86 GB after 90. A loaded batch's
    # logs are open at once, so the reader never goes below the loaded batch size.
    cache_max_open_logs: PositiveInt = 16_384
    # Ask the kernel to read a whole batch's stored records in parallel before decoding them; helps when the stores outgrow the page cache.
    cache_read_prefetch: bool = True
    # Give the training process two CPU cores of its own, apart from the loader workers; needs at least 4 cores.
    dedicated_main_core: bool = True
    # Exempt the objects alive after the dataset build and after the first batch from garbage collection, so the
    # collections of the training process and of its forked loader workers stay short instead of stalling every rank.
    freeze_heap: bool = True

    # Store images channels-last (NHWC), which is faster for bf16 convolutions.
    channels_last: bool = True
    # Copy the next batch to the GPU while the current step runs; needs pin_memory.
    copy_batch_on_side_stream: bool = True
    # With loader workers on a GPU, workers collate into slots of one page-locked buffer instead of handing over fresh
    # shared memory per tensor, which the single pin-memory thread maps, copies and frees; replaces pin_memory.
    pinned_batch_slots: bool = True
    # Let DDP keep gradients in its all-reduce buckets to save a copy; no effect on one device.
    gradient_as_bucket_view: bool = True
    # Size of DDP's all-reduce buckets in MB; no effect on one device.
    gradient_bucket_cap_mb: int = 25
    # Copy all gradients into the flat buffer in one batched copy instead of one per parameter.
    batched_gradient_copy: bool = True
    # With batched_gradient_copy, zero only the gradients the backward leaves out instead of the whole flat buffer.
    skip_gradient_zeroing: bool = True
    # With more than one rank, put the fp32 gradient buffers in NCCL symmetric memory, whose all-reduce kernels are
    # cheaper; null decides by itself: on for a single-node job whose GPUs all have NVLink multicast (NVSwitch).
    symmetric_gradient_memory: bool | None = None
    # With more than one rank, all-reduce a bf16 copy of each seed's gradient, half the bytes, and sum it back into the
    # fp32 buffer; null decides by itself: on where symmetric memory is not available (PCIe GPUs, several nodes).
    # Not together with symmetric_gradient_memory.
    bf16_gradient_all_reduce: bool | None = None
    # With more than one seed, start each seed's step once the seed before finished its forward, so the seeds finish
    # their backward one after another and each all-reduce runs under the later seeds' compute instead of queuing
    # after all of them; for GPUs whose all-reduce is slow next to the step (PCIe-only). The same math. Null decides by
    # itself: on with more than one rank and seed where the gradients are not all-reduced in NVLink symmetric memory
    # (PCIe GPUs, several nodes), off with serial_seeds.
    stagger_seeds: bool | None = None
    # Run the seeds one after another on one stream instead of concurrently, so the GPU holds one seed's activations
    # at a time; for a model that fills the GPU alone, where the concurrent seeds only multiply the memory. The same
    # math; not with stagger_seeds.
    serial_seeds: bool = False
    # Gradient accumulation inside the recorded step: every seed's batch runs as this many equal micro-batches whose
    # gradients are averaged before the all-reduce and the update, so only one micro-batch's activations are alive.
    # dataloader_config.batch_size stays the seed's batch per step and must be a multiple. The gradient of the whole
    # batch, except for layers and losses that normalize over the batch (BatchNorm, counts) and the dropout masks.
    seed_micro_batches: PositiveInt = 1
    # The torch.compile mode, such as default, reduce-overhead or max-autotune; null runs the model eagerly.
    # max-autotune benchmarks kernel choices while compiling: minutes longer to start, the fastest steps.
    compile_mode: str | None = "max-autotune"
    # torch._inductor.config attributes set before compiling, e.g. +inductor_config.combo_kernels=true.
    inductor_config: dict[str, Any] = field(default_factory=dict)
    # Compile the policies in a thread on a batch of the first source while the other sources build, instead of in
    # the first step. No effect without a compile_mode.
    compile_ahead: bool = True
    # Seconds the first step waits for the compile-ahead thread before the run ends.
    compile_ahead_timeout_s: float = 3600.0
    # Let the optional py123d_garage_extensions package replace the kernelizable torch functions with its faster
    # kernels where they pass its check on this GPU and the real batches; every function it skips, and every function
    # without the package, runs native torch. Never ends a run.
    use_extensions: bool = True
    # Kernelizable functions that run native torch even with the extensions on, by function name (e.g.
    # adaptive_norm, swiglu_feed_forward); empty keeps every kernel the extensions pick. The planner's two run native
    # by default.
    native_kernelizables: list[str] = field(default_factory=lambda: ["adaptive_norm", "swiglu_feed_forward"])
    # Rows of seed 0's batch the extensions check step runs on; None runs all of them. Native torch at the full batch
    # can run out of memory where the kernels fit, e.g. BEVFormer's deformable sampling at 1 m cells, and the check
    # then turns the kernel off.
    extensions_check_batch_size: PositiveInt | None = None
    # Seconds without a finished step before the rank aborts, so a hang ends the job.
    step_watchdog_timeout_s: float = 3600.0
    # Seconds the shutdown after training may take before the rank exits on its own.
    shutdown_timeout_s: float = 120.0
    # Seconds a rank waits for rank 0 to finish filtering a source's scenes.
    scene_filter_wait_timeout_s: float = 7200.0
    # Use TF32 tensor cores for the ops that stay in fp32.
    allow_tf32: bool = True
    # Prefer cuDNN's fused attention in scaled_dot_product_attention; its backward needs head dims <= 128.
    cudnn_attention: bool = False
    # Step at which every rank writes a Chrome trace of five steps into the run dir; null means no trace.
    trace_from_step: int | None = None

    # Steps between batch images logged to W&B.
    log_images_every_n_steps: int = 3000
    # Batches between progress bar updates; 0 hides the bar.
    progress_bar_refresh_rate: int = 20

    # Write model, optimizer and trainer state checkpoints during training.
    save_model_checkpoint: bool = True
    # Epochs between checkpoints, plus kept and last epochs; null means one pass per seed.
    checkpoint_every_n_epochs: PositiveInt | None = None
    # Restart persistent loader workers every this many epochs to cap their memory; 0 never restarts them. The 448
    # workers of an 8-GPU node grow by about 90 GB an epoch; a restart costs a few seconds.
    persistent_workers_recycle_epochs: int = 1
    # Epochs whose model files are written and kept, next to the latest.
    epochs_to_keep_checkpoints_for: list[int] = field(default_factory=list)
    # Write and keep every epoch's checkpoints; overrides checkpoint_every_n_epochs and epochs_to_keep_checkpoints_for.
    keep_all_checkpoints: bool = False
    # Continue from the newest checkpoint in the run dir.
    resume_from_last_checkpoint: bool = False
    # Starting weights: empty trains from scratch, one file is used for all seeds, or give one file per seed.
    initial_weights_files: list[str] = field(default_factory=list)
    # Require every weight to load; false allows new heads without pretrained weights.
    initial_weights_strict: bool = True

    @property
    def concurrent_seeds(self) -> bool:
        """
        Whether the seeds, also a single one, train through the recorded concurrent step (nadamw, the step's own
        all-reduce, manual optimization), which takes one optimizer step per batch and so no gradient accumulation.
        """
        return self.lightning_trainer_config.accumulate_grad_batches == 1

    @property
    def effective_loaded_batch_factor(self) -> float:
        """loaded_batch_factor, num_seeds when unset."""
        return float(self.num_seeds) if self.loaded_batch_factor is None else self.loaded_batch_factor

    @property
    def effective_max_epochs(self) -> int:
        """lightning_trainer_config.max_epochs, the total of lr_schedule_config.cycle_epochs when unset."""
        max_epochs = self.lightning_trainer_config.max_epochs
        if max_epochs is not None:
            return max_epochs
        if self.lr_schedule_config.cycle_epochs is None:
            raise ValueError("set lightning_trainer_config.max_epochs or lr_schedule_config.cycle_epochs")
        return sum(self.lr_schedule_config.cycle_epochs)

    @property
    def effective_checkpoint_every_n_epochs(self) -> int:
        """checkpoint_every_n_epochs, one write per full pass of every seed when unset."""
        if self.checkpoint_every_n_epochs is None:
            return int(self.effective_loaded_batch_factor)
        return self.checkpoint_every_n_epochs
