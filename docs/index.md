<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
  <img src="assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Overview](#overview)
- [Setup](#setup)
- [Further documentation](#further-documentation)

## Overview

Py123D Garage develops the foundation of our automated driving software: end-to-end driving policies, learned from real-world driving data. Every subsequent development stage builds on these checkpoints, which we release openly.

The repository covers every step of pre-training, from data to validation:

- **[Models](model/index.md).** Two policy families, TransFuser-K1 and FlexFuser-D1, on one shared platform. Perception and planning modules are common to both; only the BEV encoder differs.
- **[Data](data/index.md).** Real-world and simulated driving data from nuPlan, Physical AI AV, NuRec and CARLA, harmonized in the 123D format with a compact storage footprint. A single pipeline serves every dataset and every sensor configuration.
- **[Training](training.md).** Native support for asynchronous sensors. A random-access data cache is built once and reused across all training runs.
- **[Evaluation](evaluation/index.md).** Validation in AlpaSim, Odyssey, HUGSIM, NavSafe-∞, CARLA and open loop, with one checkpoint and one configuration.

Our design principles follow from one target, deployment on any standard passenger car:

- **Simple architecture.** All policies share one plain torch structure. Few components mean that the effect of each change is traceable and verifiable. The same structure keeps the checkpoints easy to posttrain, finetune and integrate downstream.
- **Minimal inputs.** At runtime the policy needs only its onboard sensors, the ego speed and, optionally, target points. It requires no HD map; maps and boxes serve as training labels only.
- **Low latency.** The policy must fit a fixed latency budget on embedded compute. Runtime is a design requirement from the start: every change is assessed on its cost on the target hardware as well as on its driving score.
- **Robustness.** Tolerance to localization errors and recovery from the policy's own mistakes are design requirements, built into training from the very first step rather than added afterwards.

## Setup

Clone the repository:

```bash
git clone git@github.com:kesai-labs/py123d_garage.git py123d_garage
cd py123d_garage
```

Create an environment:

```bash
conda create -n py123d_garage python=3.10 -y
conda activate py123d_garage
conda install -c conda-forge ffmpeg uv -y
```

Install dependencies:

```bash
uv pip install -e ".[train,carla,alpasim]" --group dev
```

Compile the GPU kernels:

```bash
conda install -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8 cuda-driver-dev=12.8 libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-version=12.8 gcc_linux-64=13 gxx_linux-64=13 ninja
TORCH_CUDA_ARCH_LIST="9.0;12.0" CUDA_INC_PATH="$CONDA_PREFIX/targets/x86_64-linux/include" pip install --no-build-isolation ./extensions
```

## Further documentation

- [Models](model/index.md)
- [Data](data/index.md)
- [Training](training.md)
- [Evaluation](evaluation/index.md)
- [Research logs](research_logs.md)
- [Citation](citation.md)
