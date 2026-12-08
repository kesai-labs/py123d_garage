<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
  <img src="assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Overview](#overview)
- [Asynchronous data access](#asynchronous-data-access)
- [Compressed camera data](#compressed-camera-data)
- [Short schedules for experiments](#short-schedules-for-experiments)
- [GPU kernels](#gpu-kernels)
- [Caching system](#caching-system)
- [Multi-seed training](#multi-seed-training)
- [References](#references)

## Overview

Build the [cache](#caching-system) once, then train all three stages in one job:

```bash
scripts/cache/build.sh
scripts/training/train.sh
```

## Asynchronous data access

The pipeline supports asynchronous sensors: every sample is aligned to the time of its front camera image. Past camera frames and LiDAR sweeps are matched by timestamp, so every stream may run at its own rate.

<img src="assets/training_data_access.svg" alt="Box, LiDAR and ego are recorded at other times than the camera image; aligned, all sit at the camera time: every LiDAR sweep is moved to the ego pose at that time, the ego pose is interpolated to it and the boxes are placed in that ego frame" width="100%">

## Compressed camera data

Camera logs are stored as AV1 video with py123d's KE:DEC format [\[1\]](#references), about 7x smaller than JPEG. Video compression leaves noise in the images, and that noise looks different when the car stands still than when it moves. A policy can learn to read the car's speed from this noise instead of from the scene. To prevent this, we add random noise to every training image.

<img src="assets/training_compression.svg" alt="AV1 keeps the grain of a standing car and smooths it on a moving one, so the past frame's grain tells the speed one second ago; training gives every frame its own random softening, grain and JPEG quantization" width="100%">

## Short schedules for experiments

For faster iteration, we train at under a third of the epochs of the full release. In general, we observe the model to get better the longer the training goes on.

The posttraining is where the target points come in. Their distances, dropout and noise are sensitive and need many experiments, so the posttraining freezes the BEV encoder and the perception heads and holds the learning rate constant after a short warmup, with a short decay at the end. Every target point experiment starts from the same midtrained weights and finishes quickly. How best to use target points is still an open question for us, and the current recipe is unlikely to be the last.

<img src="assets/training_schedule.svg" alt="Epochs per stage: 3, 18 and 9 for experiments, 45, 45 and 15 for the FlexFuser-D1 release" width="100%">

## GPU kernels

To increase GPU utilization, the pipeline uses custom Triton/CUDA kernels wherever possible while avoiding their usual costs. The model stays plain torch, with no second implementation to keep in sync; a kernel replaces a torch function only after it matches it on a real batch, and a missing or failing kernel falls back to torch instead of ending the run.

<img src="assets/training_extensions.svg" alt="Every hot spot of the model is checked against its torch function on a real batch before training; the kernels that pass replace it, the rest run torch" width="100%">

To compile the kernels:

```bash
conda install -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8 cuda-driver-dev=12.8 libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-version=12.8 gcc_linux-64=13 gxx_linux-64=13 ninja
TORCH_CUDA_ARCH_LIST="9.0;12.0" CUDA_INC_PATH="$CONDA_PREFIX/targets/x86_64-linux/include" pip install --no-build-isolation ./extensions
```

## Caching system

The training system supports a cache with random access. The permanent cache is built once for all stages, and each log is copied to the job's local disk on its first read.

<img src="assets/training_cache.svg" alt="Permanent cache, local copy and session cache" width="100%">

## Multi-seed training

Three seeds train in one job, at little more than the cost of one. Each seed gets its own third of every batch, so it trains as it would alone.

<img src="assets/training_seed_bubbles.svg" alt="GPU timeline of one seed vs three seeds per training step" width="100%">

<img src="assets/training_seeds.svg" alt="Seeds and super-epochs" width="100%">

## References

1. Daniel Dauner, Long Nguyen, Valentin Charraut, Bastian Berle, Tianyu Li, Jiabao Wang, Changhui Jing, Maximilian Igl, Holger Caesar, Boris Ivanovic, Yiyi Liao, Andreas Geiger, Kashyap Chitta. [123D: Unifying Multi-Modal Autonomous Driving Data at Scale](https://arxiv.org/abs/2605.08084). arXiv:2605.08084, 2026.
