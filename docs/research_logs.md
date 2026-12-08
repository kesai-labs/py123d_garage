<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
  <img src="assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [How to use this page](#how-to-use-this-page)
- [Release v0.3.0](#release-v030)
  - [Summary](#summary)
  - [Current limitations](#current-limitations)
  - [1 Encoder](#1-encoder)
    - [1.1 FlexFuser encoder](#11-flexfuser-encoder)
    - [1.2 Vision encoder](#12-vision-encoder)
    - [1.3 BEV grid resolution](#13-bev-grid-resolution)
    - [1.4 Feature pyramid](#14-feature-pyramid)
    - [1.5 Intermediate ViT blocks](#15-intermediate-vit-blocks)
    - [1.6 Normalization in the BEV downsampler](#16-normalization-in-the-bev-downsampler)
    - [1.7 Frozen ViT with LoRA](#17-frozen-vit-with-lora)
    - [1.8 Gated attention](#18-gated-attention)
    - [1.9 Box supervision on the image features](#19-box-supervision-on-the-image-features)
    - [1.10 Past frames without ego alignment](#110-past-frames-without-ego-alignment)
    - [1.11 Three cameras](#111-three-cameras)
    - [1.12 BEV queries without camera geometry](#112-bev-queries-without-camera-geometry)
  - [2 Training](#2-training)
    - [2.1 Muon optimizer](#21-muon-optimizer)
    - [2.2 Training length](#22-training-length)
    - [2.3 Compressed camera data](#23-compressed-camera-data)
    - [2.4 Learning rate of the vision encoder](#24-learning-rate-of-the-vision-encoder)
    - [2.5 Learning rate of Muon](#25-learning-rate-of-muon)
    - [2.6 Planner dropout and initialization](#26-planner-dropout-and-initialization)
  - [3 Target points and recovery](#3-target-points-and-recovery)
    - [3.1 Target point layout and dropout](#31-target-point-layout-and-dropout)
    - [3.2 Target point noise](#32-target-point-noise)
    - [3.3 Recovery training](#33-recovery-training)
    - [3.4 Longitudinal target point noise](#34-longitudinal-target-point-noise)
- [Release v0.2.0](#release-v020)
  - [Summary](#summary-1)
  - [Current limitations](#current-limitations-1)
  - [1 Camera input](#1-camera-input)
    - [1.1 Camera views](#11-camera-views)
    - [1.2 Past frames](#12-past-frames)
    - [1.3 Tele crop](#13-tele-crop)
    - [1.4 Photometric augmentation](#14-photometric-augmentation)
    - [1.5 Car hoods](#15-car-hoods)
  - [2 Speed input](#2-speed-input)
    - [2.1 Ego motion history](#21-ego-motion-history)
    - [2.2 Speed noise](#22-speed-noise)
    - [2.3 Speed dropout](#23-speed-dropout)
  - [3 Encoder](#3-encoder)
    - [3.1 Vision encoder](#31-vision-encoder)
    - [3.2 Register tokens](#32-register-tokens)
    - [3.3 Nearest up-sampling](#33-nearest-up-sampling)
    - [3.4 Learned BEV tokens](#34-learned-bev-tokens)
    - [3.5 Streaming backbone](#35-streaming-backbone)
  - [4 Motion planner](#4-motion-planner)
    - [4.1 Flow matching](#41-flow-matching)
    - [4.2 Flow loss](#42-flow-loss)
    - [4.3 Sampling noise](#43-sampling-noise)
    - [4.4 Planning horizon](#44-planning-horizon)
    - [4.5 QK-norm](#45-qk-norm)
    - [4.6 Action outputs](#46-action-outputs)
    - [4.7 Path output](#47-path-output)
    - [4.8 Critic head](#48-critic-head)
    - [4.9 Independent waypoints and actions](#49-independent-waypoints-and-actions)
  - [5 Route target points](#5-route-target-points)
    - [5.1 Training stage of the target point](#51-training-stage-of-the-target-point)
    - [5.2 Target point dropout](#52-target-point-dropout)
    - [5.3 Dropout with the path output](#53-dropout-with-the-path-output)
    - [5.4 Target point noise](#54-target-point-noise)
    - [5.5 Adaptive-norm conditioning](#55-adaptive-norm-conditioning)
    - [5.6 Fewer target points at test time](#56-fewer-target-points-at-test-time)
  - [6 Data and curation](#6-data-and-curation)
    - [6.1 Frame curation](#61-frame-curation)
    - [6.2 NAVSIM navtrain only](#62-navsim-navtrain-only)
    - [6.3 Training without nuPlan](#63-training-without-nuplan)
    - [6.4 Alpamayo distillation](#64-alpamayo-distillation)
  - [7 Training](#7-training)
    - [7.1 Frozen encoder in posttraining](#71-frozen-encoder-in-posttraining)
    - [7.2 Training length](#72-training-length)
    - [7.3 AMSGrad and post-LayerNorm planner](#73-amsgrad-and-post-layernorm-planner)
    - [7.4 Weight decay](#74-weight-decay)
    - [7.5 One training instead of three stages](#75-one-training-instead-of-three-stages)
  - [8 Inference and evaluation](#8-inference-and-evaluation)
    - [8.1 Replanning rate](#81-replanning-rate)
    - [8.2 Driving the action rollout](#82-driving-the-action-rollout)
- [References](#references)

## How to use this page

- Most ideas got one or two trainings with little tuning, as we favour simple ideas with a large expected gain. A dropped idea may still work with more effort.
- Data, schedule and evaluation changed between experiments, so compare rows within one table only.
- Unless stated otherwise, scores are the mean ± std over three seeds, and a difference within the seed spread counts as a tie.
- Some adopted changes score slightly lower but fit our deployment constraints or long-term direction better.

## Release v0.3.0

### Summary

This release changes the encoder, the vision backbone and the handling of target points, and makes experiments faster:

- **BEV encoder.** Introducing FlexFuser, an encoder that supports flexible BEV projection styles. FlexFuser-D1 replaces TransFuser-K1 as our stack's flagship.
- **Vision encoder.** A pretrained DINOv2 ViT replaces ResNet-34, in three sizes, S, B and L.
- **Target points.** Real target points carry localization and SD map errors. The posttraining adds noise to the target points and shows the policy perturbed ego poses to recover from, so it relies less on the points.
- **Faster trainings.** Muon optimizer [\[1\]](#references) and a short 27-epoch schedule let us test more ideas per week. The release models train longer.
- **Storage.** The camera logs are stored as AV1 video with py123d's KE:DEC format instead of JPEG images. See [compressed camera data](#23-compressed-camera-data).
- **Evaluation.** Evaluation runs faster, and benchmarks that render a different camera are patched to render the camera the policy was trained on.
- **NAVSIM removed.** NAVSIM is no longer part of the evaluation, since its scores did not correlate well enough with closed-loop performance in our experiments.

Overall, performance improves clearly over the last release, in particular in speed handling.

### Current limitations

- Scaling the model is still open. L uses the recipe of S and B and gains little over them, so larger models likely need their own training schedule and more experiments.
- The handling of target points is not completely solved.
- Scaling to multiple camera views and more sensor history is still missing.
- The training recipe of FlexFuser is less tested than that of TransFuser-K1: many of its settings were tuned on TransFuser-K1 and kept without their own ablation.
- No LiDAR integrated, yet.
- The mixture of Physical-AI-AV and nuPlan data is not tuned, and a different ratio likely does better.

### 1 Encoder

#### 1.1 FlexFuser encoder

**Description.** Moving from completely learned BEV projection to a camera model.

**Hypothesis.** A camera model gives the encoder the geometry of the scene, so it does not have to learn it from the labels. A finer BEV grid should also help the policy to stay on the road.

**Results.** Mean ± std over three seeds.

| BEV encoder | Stage        |   nuPlan ↑ |    NuRec ↑ |
| :---------- | :----------- | ---------: | ---------: |
| TransFuser  | Midtraining  | 89.3 ± 0.6 | 66.5 ± 1.3 |
| FlexFuser   | Midtraining  | 90.2 ± 1.3 | 72.5 ± 0.9 |
| TransFuser  | Posttraining | 90.4 ± 0.4 | 78.2 ± 1.9 |
| FlexFuser   | Posttraining | 91.6 ± 0.7 | 82.4 ± 0.7 |

After midtraining, FlexFuser drives 1.80 km per at-fault incident on NuRec, against 1.23 km for TransFuser.

**Verdict.** Adopted. FlexFuser-D1 is the model of this release.

#### 1.2 Vision encoder

**Description.** Fifteen pretrained image encoders in FlexFuser, at sizes S, B and L.

**Hypothesis.** An encoder that is pretrained on more data, or with depth supervision, gives better BEV features than ResNet-34.

**Results.** Midtraining at 30 epochs, mean ± std over three seeds.

| Encoder             |   nuPlan ↑ |    NuRec ↑ |
| :------------------ | ---------: | ---------: |
| ResNet-34           | 88.0 ± 0.1 | 71.4 ± 0.9 |
| ResNet-50           | 88.2 ± 0.3 | 71.5 ± 1.4 |
| ResNet-101          | 88.9 ± 0.8 | 70.4 ± 3.3 |
| DINOv2-S            | 88.4 ± 1.0 | 71.6 ± 2.2 |
| Depth Anything V2-S | 89.0 ± 1.7 | 71.6 ± 2.6 |
| MoGe-2-S            | 88.2 ± 0.7 | 72.9 ± 2.4 |
| DINOv3-S            | 88.2 ± 1.3 | 69.0 ± 1.4 |
| DINOv2-B            | 89.0 ± 0.4 | 73.1 ± 0.2 |
| Depth Anything V2-B | 88.5 ± 0.9 | 74.7 ± 3.2 |
| MoGe-2-B            | 88.9 ± 0.8 | 74.8 ± 1.7 |
| DINOv3-B            | 88.5 ± 0.2 | 73.6 ± 2.5 |
| C-RADIO-B           | 88.7 ± 0.8 | 71.3 ± 0.1 |
| V-JEPA 2.1-B        | 88.8 ± 0.5 | 72.4 ± 1.9 |
| DINOv2-L            | 89.6 ± 0.2 | 76.8 ± 0.7 |
| MoGe-2-L            | 89.2 ± 1.0 | 76.4 ± 2.4 |

Depth Anything V2-B and MoGe-2-B have the highest NuRec scores at size B; the weights of Depth Anything V2 allow non-commercial use only.

**Verdict.** At size S, no encoder beats DINOv2-S beyond the seed spread. NuRec rises with the size of the ViT encoders, but not with the size of the ResNets.

#### 1.3 BEV grid resolution

**Description.** The BEV grid has 1 m cells instead of 2 m. Full self-attention over both frames costs 16 times more at 1 m, so the temporal fusion uses deformable attention in both arms. ResNet-34, 45 epochs per stage.

**Hypothesis.** Finer cells keep small objects and lane borders that 2 m cells blur.

**Results.** Midtraining, mean ± std over three seeds. These evaluations predate a fix of the ground plane in the AlpaSim driver, so the scores are lower than elsewhere on this page and only comparable with each other.

| Grid | Temporal fusion |   nuPlan ↑ |    NuRec ↑ | Epoch time |
| :--- | :-------------- | ---------: | ---------: | ---------: |
| 2 m  | Self-attention  | 87.4 ± 3.0 | 62.8 ± 6.9 |     17 min |
| 2 m  | Deformable      | 85.1 ± 2.2 | 60.0 ± 8.7 |     16 min |
| 1 m  | Deformable      | 85.1 ± 1.3 | 63.1 ± 6.8 |     36 min |

A 1 m grid with self-attention trained at 5 times the step time and was stopped during pretraining.

**Verdict.** Not adopted. The 1 m grid gains nothing beyond the seed spread and costs 2.3 times the training time. The 2 m grid with self-attention stays.

#### 1.4 Feature pyramid

**Description.** The ViT gives one feature map, from its last block at stride 14. A simple feature pyramid as in ViTDet turns it into four levels at strides 3.5, 7, 14 and 28, as a ResNet gives them. DINOv2-S, 30 epochs.

**Hypothesis.** Deformable attention samples small and far objects better from finer levels.

**Results.** Midtraining, mean ± std over three seeds.

| ViT features    |   nuPlan ↑ |    NuRec ↑ |
| :-------------- | ---------: | ---------: |
| One level       | 89.0 ± 0.8 | 70.7 ± 2.0 |
| Feature pyramid | 88.4 ± 1.0 | 71.6 ± 2.2 |

**Verdict.** Kept. The scores tie within the seed spread, and the pyramid gives the deformable attention the same levels as a ResNet.

#### 1.5 Intermediate ViT blocks

**Description.** The feature pyramid reads the outputs of ViT blocks 2, 5, 8 and 11 instead of block 11 alone. A 1x1 convolution merges the four maps into one before the pyramid.

**Hypothesis.** Earlier blocks keep the fine detail of the image that the last block has abstracted away.

**Results.** FlexFuser with a ViT-S and Muon, 27 epochs, mean ± std over three seeds.

| ViT blocks  | Stage        |   nuPlan ↑ |    NuRec ↑ |
| :---------- | :----------- | ---------: | ---------: |
| 11          | Midtraining  | 90.2 ± 0.2 | 71.0 ± 1.2 |
| 2, 5, 8, 11 | Midtraining  | 90.5 ± 0.8 | 72.6 ± 1.8 |
| 11          | Posttraining | 90.8 ± 0.3 | 81.8 ± 1.2 |
| 2, 5, 8, 11 | Posttraining | 91.4 ± 0.5 | 82.7 ± 2.3 |

**Verdict.** Adopted. Four blocks have the higher mean everywhere, within the seed spread, for 2 % more training time.

#### 1.6 Normalization in the BEV downsampler

**Description.** The residual blocks that reduce the BEV grid to the planning grid use LayerNorm instead of BatchNorm. DINOv2-S, 30 epochs.

**Hypothesis.** LayerNorm does not depend on the batch, so training is the same on one node or several and in training and evaluation. Driving should not change.

**Results.** Midtraining, mean ± std over three seeds, on two clusters.

| Norm      | Run              |   nuPlan ↑ |    NuRec ↑ |
| :-------- | :--------------- | ---------: | ---------: |
| BatchNorm | Cluster A        | 88.4 ± 1.0 | 71.6 ± 2.2 |
| LayerNorm | Cluster A        | 88.6 ± 0.6 | 71.8 ± 2.0 |
| BatchNorm | Cluster B        | 88.5 ± 0.1 | 71.9 ± 0.7 |
| BatchNorm | Cluster B, again | 89.2 ± 0.4 | 70.6 ± 0.3 |
| LayerNorm | Cluster B        | 88.9 ± 0.8 | 70.0 ± 1.7 |

**Verdict.** Adopted for multi-node training. The scores tie on one cluster; on the other, NuRec is up to 2 points lower.

#### 1.7 Frozen ViT with LoRA

**Description.** The DINOv2-S weights stay frozen. Trainable rank-32 LoRA updates of the query and value projections in every block replace training the whole ViT at 0.1 times the learning rate.

**Hypothesis.** Keeping the pretrained weights untouched preserves their features better than letting them move slowly.

**Results.** Cancelled after 1.5 pretraining epochs, without a closed-loop result. At the same step, the BEV semantic mIoU was 0.244 with LoRA against 0.310 with the ViT at 0.1 times the learning rate, and it stayed flat from step 4000.

**Verdict.** Cancelled. A frozen ViT at our input resolution of 350 x 252 does not give dense road maps.

#### 1.8 Gated attention

**Description.** A sigmoid gate, computed from the queries, scales each attention output of the planner.

**Hypothesis.** The gate removes attention sinks and lets each head switch itself off when it has nothing to add.

**Results.** FlexFuser with DINOv2-S and the feature pyramid, midtraining at 30 epochs, mean ± std over three seeds.

| Planner attention |   nuPlan ↑ |    NuRec ↑ |
| :---------------- | ---------: | ---------: |
| Plain             | 88.4 ± 1.0 | 71.6 ± 2.2 |
| Gated             | 88.3 ± 1.4 | 72.1 ± 1.3 |

The same gate in the self-attention of the BEV encoder was not evaluated.

**Verdict.** Not adopted. The scores tie within the seed spread; more experiment is needed, for example with more cameras, where sinks over the larger BEV grid should matter more.

#### 1.9 Box supervision on the image features

**Description.** An auxiliary DETR decoder reads the last ViT block of the current and the past frame and predicts the boxes of the objects that the front camera sees, with Hungarian matching. It runs in training only, so the driving path does not change.

**Hypothesis.** Box labels directly on the image features teach the ViT to read the position and speed of lead vehicles, so the policy tailgates less.

**Results.** FlexFuser with DINOv2-S and the feature pyramid, midtraining at 30 epochs, mean ± std over three seeds.

| Box decoder |   nuPlan ↑ |    NuRec ↑ |
| :---------- | ---------: | ---------: |
| None        | 88.4 ± 1.0 | 71.6 ± 2.2 |
| DETR        | 89.2 ± 0.6 | 72.2 ± 1.0 |

The heading took about half of the box loss, although about 40 % of the nuPlan boxes have no meaningful heading.

**Verdict.** Not adopted. The decoder gains within the seed spread; more experiment is needed, starting with the rebalanced loss.

#### 1.10 Past frames without ego alignment

**Description.** The cameras of the past frame are posed as those of the current frame, as if the ego had stood still. The encoder then sees its own motion only in the images, as TransFuser does. ResNet-34.

**Hypothesis.** The exact camera poses of the past frame give the encoder exact odometry. The policy may read its acceleration from them, which could cause front collisions and frozen starts.

**Results.** Cancelled in midtraining, without a closed-loop result. The training losses were higher than with ego alignment.

**Verdict.** Cancelled.

#### 1.11 Three cameras

**Description.** The encoder reads the left and right front cameras next to the front camera. The three views are averaged in each BEV cell that several of them see. ResNet-34, 45 epochs per stage.

**Hypothesis.** The side cameras see the BEV cells next to the car that the front camera misses, such as cross traffic at intersections and the neighboring lanes.

**Results.** Mean ± std over three seeds. One camera is the posttraining with three target points and 0.5 m of noise, see [3.2](#32-target-point-noise).

| Cameras | Stage        |   nuPlan ↑ |    NuRec ↑ |
| ------: | :----------- | ---------: | ---------: |
|       1 | Midtraining  | 90.2 ± 1.3 | 72.5 ± 0.9 |
|       3 | Midtraining  | 86.2 ± 1.3 | 67.9 ± 2.0 |
|       1 | Posttraining | 90.9 ± 0.7 | 84.0 ± 0.0 |
|       3 | Posttraining | 90.3 ± 0.6 | 74.9 ± 4.5 |

With three cameras the policy under-drives: on NuRec after posttraining, 42 % of the scenes end with less than 80 % of the logged progress.

The planner trains worse from the first epoch of the midtraining. Its losses are level with one camera on Physical-AI-AV but 2 to 2.5 times higher on nuPlan and NuRec, and the norms of its time and path embeddings end about twice as large. Perception does not get worse.

Probes of the trained encoder:

- **Attention to empty cells.** With one camera, 24 % of the BEV cells see no image, yet they take 36 to 53 % of the self-attention of the cells ahead, like attention sinks. With three cameras only 1 % of the cells are empty, and they still take 7 to 15 %.
- **Views disagree.** The front and side samples of a shared cell differ, with cosine similarities of 0.15 to 0.5, so averaging them blurs the cell.

**Verdict.** Not adopted. Three cameras lose 9 points on NuRec. The fusion of the views needs more work before more cameras pay off.

#### 1.12 BEV queries without camera geometry

**Description.** A cross-view transformer (CVT) replaces the deformable sampling of FlexFuser. Learned BEV queries attend to all image tokens of every frame through decoder layers, without a camera model. DINOv2-S with one feature level, midtraining at 30 epochs.

**Hypothesis.** Global attention can learn the projection from the data and reads context that the sampling points of a camera model miss.

**Results.** Midtraining, mean ± std over three seeds.

| BEV encoder |   nuPlan ↑ |    NuRec ↑ |
| :---------- | ---------: | ---------: |
| FlexFuser   | 89.0 ± 0.8 | 70.7 ± 2.0 |
| CVT         | 88.9 ± 0.5 | 65.0 ± 1.2 |

**Verdict.** Not adopted. Without the camera model, NuRec drops by 5.7 points while nuPlan ties. The geometry helps the policy carry over to the rendered scenes of NuRec, as in [1.1](#11-flexfuser-encoder).

### 2 Training

#### 2.1 Muon optimizer

**Description.** Muon updates the weight matrices. AdamW keeps the biases, norms, embeddings, small heads and the pretrained vision encoder. See [Muon optimizer](training.md#muon-optimizer).

**Hypothesis.** Muon moves every direction of a weight matrix at a similar rate, so the network learns more per gradient step.

**Results.** FlexFuser with a ViT-S, 27 epochs, mean ± std over three seeds.

| Optimizer    | Stage        |   nuPlan ↑ |    NuRec ↑ |
| :----------- | :----------- | ---------: | ---------: |
| AdamW        | Midtraining  | 89.1 ± 0.7 | 66.1 ± 1.2 |
| Muon + AdamW | Midtraining  | 90.2 ± 0.2 | 71.0 ± 1.2 |
| AdamW        | Posttraining | 90.7 ± 0.9 | 79.2 ± 1.7 |
| Muon + AdamW | Posttraining | 90.8 ± 0.3 | 81.8 ± 1.2 |

After posttraining, at-fault collisions on NuRec fall from 39 to 51 scenes per seed to 19 to 31.

**Verdict.** Adopted.

#### 2.2 Training length

**Description.** The training runs 45 epochs (3 for pretraining, 27 for midtraining, 15 for posttraining) instead of 27 epochs (3, 15 and 9).

**Hypothesis.** The short schedule ranks ideas correctly, but the model is not converged.

**Results.** FlexFuser with a ViT-S and AdamW, mean ± std over three seeds.

| Epochs | Stage        |   nuPlan ↑ |    NuRec ↑ |
| -----: | :----------- | ---------: | ---------: |
|     27 | Midtraining  | 89.1 ± 0.7 | 66.1 ± 1.2 |
|     45 | Midtraining  | 89.3 ± 0.6 | 72.4 ± 2.4 |
|     27 | Posttraining | 90.7 ± 0.9 | 79.2 ± 1.7 |
|     45 | Posttraining | 90.9 ± 0.6 | 82.3 ± 1.0 |

**Verdict.** Experiments keep the short schedule, and the release trains longer. See [short schedules](training.md#short-schedules-for-experiments).

#### 2.3 Compressed camera data

**Description.** The camera logs are stored as AV1 video instead of JPEG images, about 7 times smaller. See [compressed camera data](training.md#compressed-camera-data).

**Hypothesis.** The codec changes the images only slightly, so driving stays the same.

**Results.** TransFuser, posttraining without augmentation, mean ± std over three seeds.

| Camera data |   nuPlan ↑ |    NuRec ↑ |
| :---------- | ---------: | ---------: |
| JPEG        | 90.4 ± 0.4 | 78.2 ± 1.9 |
| AV1         | 88.0 ± 0.4 | 78.3 ± 2.1 |

The AV1 policy loses on nuPlan where the car starts from standstill: progress in these scenes falls from 0.75 to 0.59. AV1 keeps 78 % of the sensor grain when the car stands and about 60 % when it moves. The grain of the past frame thus tells the speed of 1 s ago, and the planner learns to read it. Rendered frames have no grain. With grain added to the rendered frames at test time, the AV1 policy goes from 88.4 to 91.4 on nuPlan, which confirms the cause.

The fix is in training: random softening, grain and JPEG quantization on every frame. FlexFuser with a ViT-S, midtraining at 30 epochs:

| Camera data      | Augmentation |   nuPlan ↑ |    NuRec ↑ |
| :--------------- | :----------- | ---------: | ---------: |
| JPEG             | No           | 88.4 ± 0.9 | 74.3 ± 0.4 |
| JPEG, second run | No           | 88.8 ± 1.1 | 72.2 ± 1.9 |
| JPEG             | Yes          | 88.8 ± 0.8 | 73.7 ± 0.5 |
| AV1              | Yes          | 88.5 ± 0.1 | 71.9 ± 0.7 |
| AV1, second run  | Yes          | 89.2 ± 0.4 | 70.6 ± 0.3 |

**Verdict.** Adopted together with the augmentation. We accept some small performance loss for storage constraints.

#### 2.4 Learning rate of the vision encoder

**Description.** The pretrained ViT trains at a fraction of the learning rate of the rest of the model. Variants: 0.5 times instead of 0.1 times, a layer-wise decay of 0.8 (the last block at 0.1 times, each earlier block at 0.8 times the next), gradient clipping at 5 and drop path 0.1 in the ViT. DINOv2-S.

**Hypothesis.** The pretrained features are worth keeping, so the encoder should move slowly, and its early blocks slower than its late ones.

**Results.** Midtraining at 30 epochs, mean ± std over three seeds.

| ViT training           |   nuPlan ↑ |    NuRec ↑ |
| :--------------------- | ---------: | ---------: |
| 0.1x, one level        | 89.0 ± 0.8 | 70.7 ± 2.0 |
| 0.5x, one level        | 89.0 ± 0.6 | 71.5 ± 2.6 |
| 0.1x, feature pyramid  | 88.4 ± 1.0 | 71.6 ± 2.2 |
| Layer-wise decay 0.8   | 88.6 ± 0.7 | 71.9 ± 0.4 |
| Gradient clipping at 5 | 88.3 ± 0.7 | 72.2 ± 1.0 |
| Drop path 0.1          | 88.1 ± 0.6 | 72.0 ± 1.2 |

The layer-wise decay again with Muon and 27 epochs:

| ViT training         | Stage        |   nuPlan ↑ |    NuRec ↑ |
| :------------------- | :----------- | ---------: | ---------: |
| 0.1x                 | Midtraining  | 90.2 ± 0.2 | 71.0 ± 1.2 |
| Layer-wise decay 0.8 | Midtraining  | 88.9 ± 0.6 | 68.9 ± 5.1 |
| 0.1x                 | Posttraining | 90.8 ± 0.3 | 81.9 ± 1.2 |
| Layer-wise decay 0.8 | Posttraining | 90.4 ± 0.6 | 79.6 ± 4.5 |

With the decay, one seed falls to 63.0 on NuRec after midtraining and to 74.5 after posttraining.

**Verdict.** Not adopted. No variant beats 0.1 times beyond the seed spread, and the layer-wise decay is worse with Muon. A run at 0.25 times was not evaluated.

#### 2.5 Learning rate of Muon

**Description.** The weight matrices on Muon train at 3 or 10 times the base learning rate. AdamW keeps its learning rate.

**Hypothesis.** Muon's orthogonalized updates are smaller than AdamW's at the same learning rate, so Muon can take a higher one.

**Results.** Neither run finished: the 3x run did not train past its start, and the 10x run was stopped at epoch 17, before its evaluations.

**Verdict.** Open.

#### 2.6 Planner dropout and initialization

**Description.** The planner trains without dropout (0.1 before), its queries and the position embedding of the status token start from a normal distribution with std 0.02 instead of uniform between 0 and 1, both changes together, or the whole model trains without dropout.

**Hypothesis.** Dropout makes the planner train differently from how it plans. Its seeds differ in how long their plans are, which matches the gap between planning with dropout off and training with it on.

**Results.** FlexFuser with a ViT-S and Muon, 27 epochs, mean ± std over three seeds.

| Planner                    | Stage        |   nuPlan ↑ |    NuRec ↑ |
| :------------------------- | :----------- | ---------: | ---------: |
| Dropout 0.1, uniform start | Midtraining  | 90.5 ± 0.8 | 72.6 ± 1.8 |
| No dropout                 | Midtraining  | 89.0 ± 0.5 | 70.0 ± 2.7 |
| Start at std 0.02          | Midtraining  | 89.9 ± 0.4 | 71.6 ± 1.4 |
| Both                       | Midtraining  | 88.8 ± 0.5 | 71.5 ± 2.7 |
| No dropout in the model    | Midtraining  | 88.5 ± 0.8 | 71.7 ± 1.0 |
| Dropout 0.1, uniform start | Posttraining | 91.4 ± 0.5 | 82.7 ± 2.3 |
| No dropout                 | Posttraining | 90.3 ± 0.3 | 82.5 ± 0.9 |
| Start at std 0.02          | Posttraining | 90.9 ± 0.5 | 83.1 ± 1.5 |
| Both                       | Posttraining | 89.9 ± 0.3 | 81.4 ± 2.1 |
| No dropout in the model    | Posttraining | 90.3 ± 0.6 | 82.7 ± 2.1 |

**Verdict.** Not adopted. No variant beats dropout 0.1 with the uniform start, and removing dropout costs about 1 point on nuPlan.

### 3 Target points and recovery

#### 3.1 Target point layout and dropout

**Description.** FlexFuser is posttrained with three target points at 40, 60 and 80 m or with the 80 m point alone, and with 75 or 95 % of samples without any point.

**Hypothesis.** TransFuser needed 95 % of samples without any point, see [5.3 of release v0.2.0](#53-dropout-with-the-path-output). FlexFuser keeps the road better, so it may need less.

**Results.** Posttraining, mean over three seeds.

| Target points   | Samples without any point | nuPlan ↑ | NuRec ↑ |
| :-------------- | ------------------------: | -------: | ------: |
| 40, 60 and 80 m |                      75 % |     91.6 |    82.4 |
| 40, 60 and 80 m |                      95 % |     90.1 |    77.4 |
| 80 m            |                      75 % |     90.7 |    82.6 |
| 80 m            |                      95 % |     90.3 |    80.9 |

At 95 %, the policy follows the route less: exits from the lane corridor on NuRec rise from 2.2 to 9.5 % of the scenes with three points. The 80 m point alone has fewer at-fault collisions than three points, 4.9 against 7.9 % of the scenes.

**Verdict.** At some point we Adopted with the 80 m point alone and 75 % of samples without it. But for final release we switched back to 60m and 80m. But we probably will switch back to 80m only.

#### 3.2 Target point noise

**Description.** Uniform lateral noise of up to 0.5, 1, 2 or 4 m on the target points in posttraining.

**Hypothesis.** A noisy point is a worse steering target. On TransFuser the noise lost, see [5.4 of release v0.2.0](#54-target-point-noise).

**Results.** FlexFuser with three target points, posttraining, mean over three seeds.

| Noise | nuPlan ↑ | NuRec ↑ |
| :---- | -------: | ------: |
| None  |     91.6 |    82.4 |
| 0.5 m |     90.9 |    84.0 |
| 1 m   |     90.8 |    82.0 |
| 2 m   |     90.7 |    82.1 |
| 4 m   |     90.3 |    80.6 |

At-fault collisions on NuRec fall at every amplitude, from 7.9 to about 6 % of the scenes. Offroad and corridor exits grow with the amplitude.

**Verdict.** We initially adopted 0.5 m. But will switch to even higher noise in future.

#### 3.3 Recovery training

**Description.** In posttraining, half of the samples are seen from an ego that is shifted up to 0.5 m sideways and turned by a few degrees. No image is rendered: the BEV grid moves and is projected into the logged images. The plan labels steer back to the logged drive along a smooth path. See [recovery training](model/flexfuser.md#recovery-training).

**Hypothesis.** The logs only show the car on a good line. In closed loop, small errors add up and the policy sees states that the logs do not contain. Samples from shifted poses teach it to recover.

**Results.** Posttraining with the 80 m target point, mean over three seeds.

| Target point noise | Perturbation | NuRec ↑ |
| :----------------- | :----------- | ------: |
| None               | No           |    82.6 |
| None               | Yes          |    83.6 |
| 0.5 m              | No           |    80.8 |
| 0.5 m              | Yes          |    83.3 |
| 2 m                | No           |    80.2 |
| 2 m                | Yes          |    83.4 |

Without target points, the perturbation lifts NuRec from 72.5 to 77.6, and the distance per at-fault incident from 1.80 to 2.70 km. nuPlan loses about 1 point.

**Verdict.** Adopted.

#### 3.4 Longitudinal target point noise

**Description.** In posttraining, the 80 m target point slides along the route by up to 5, 10 or 20 m in either direction, on top of 2 m of lateral noise and the recovery training.

**Hypothesis.** In curves and at turns, a slide changes the direction of the point, so the policy learns to keep the road instead of steering at the point. On straights a slide changes nothing.

**Results.** Posttraining, mean ± std over three seeds.

| Slide |   nuPlan ↑ |    NuRec ↑ |
| :---- | ---------: | ---------: |
| None  | 89.2 ± 1.5 | 83.4 ± 2.1 |
| 5 m   | 89.9 ± 1.8 | 84.8 ± 1.4 |
| 10 m  | 90.0 ± 1.1 | 85.7 ± 1.1 |
| 20 m  | 89.6 ± 1.0 | 85.6 ± 1.6 |

At 10 m, NuRec is higher on every seed than without the slide, and the gain comes from fewer offroad scenes. At-fault collisions do not change. At 20 m, front collisions and corridor exits grow.

**Verdict.** Adopted at 10 m.

## Release v0.2.0

### Summary

This release introduces [TransFuser-K1](model/transfuser.md), a latent TransFuser for the front camera:

- **Camera input.** The front camera only, with one past frame from 1 s ago and the current speed. Ego motion history, speed noise and speed dropout are dropped.
- **Encoder.** ResNet-34 with register tokens. A streaming backbone is released as its own checkpoint.
- **Motion planner.** Flow matching with QK-norm, waypoints as the driven output, a path output and bounded actions as an auxiliary output.
- **Target points.** They enter in posttraining only, with three points and 95 % of samples without any point.
- **Training.** Three stages, with the encoder frozen in posttraining.

### Current limitations

- The policy still leans on the target points more than the scene warrants. Adding 1 m of target point noise in training can degrade driving rather than regularize it.
- Speed control, braking in particular, is weaker than Alpamayo's.

### 1 Camera input

#### 1.1 Camera views

**Description.** The policy reads one front camera (352 x 256) instead of three cameras (1024 x 256).

**Hypothesis.** The front view holds most of what the planner needs. One camera also makes every later camera experiment cheaper.

**Results.** Midtraining, mean ± std over three seeds.

| Cameras           | Past frame |   nuPlan ↑ |    NuRec ↑ |
| :---------------- | :--------- | ---------: | ---------: |
| Three             | None       | 84.1 ± 1.3 | 58.3 ± 1.3 |
| Front             | None       | 86.6 ± 0.3 | 54.7 ± 1.1 |
| Three + tele crop | 1 s ago    | 86.6 ± 0.6 | 59.7 ± 3.3 |
| Front + tele crop | 1 s ago    | 88.3 ± 0.4 | 61.7 ± 2.6 |

Without a past frame, the front camera gains on nuPlan and loses on NuRec, with 25 % shorter epochs. With a past frame, it leads on both tracks.

**Verdict.** Adopted. The release reads the front camera only.

#### 1.2 Past frames

**Description.** Past front-camera frames are stacked with the current frame into one image: one frame from 1 s ago, or two frames from 0.5 s and 1 s ago.

**Hypothesis.** One image does not show how fast other road users move. A past frame lets the encoder read their speed.

**Results.** Midtraining, mean ± std over three seeds.

| Front-camera frames           |   nuPlan ↑ |    NuRec ↑ |
| :---------------------------- | ---------: | ---------: |
| Current                       | 86.6 ± 0.3 | 54.7 ± 1.1 |
| Current + 1 s ago             | 88.4 ± 0.2 | 62.0 ± 0.8 |
| Current + 0.5 s ago + 1 s ago | 88.5 ± 0.3 | 59.0 ± 0.9 |

With the frame from 1 s ago, at-fault collisions on NuRec fall from 61 to 25 per seed. The second past frame loses on NuRec on every seed and adds scenes where the car never starts. After posttraining, two past frames reach 88.9 ± 0.6 on nuPlan against 89.1 ± 0.3 with one.

**Verdict.** Adopted with one past frame from 1 s ago. The second past frame is dropped.

#### 1.3 Tele crop

**Description.** A magnified crop of the front camera is added as a second image. It is not a real tele camera.

**Hypothesis.** More pixels on far vehicles let the policy react to them earlier.

**Results.** Midtraining, mean ± std over three seeds.

| Input                                 |   nuPlan ↑ |    NuRec ↑ |
| :------------------------------------ | ---------: | ---------: |
| Front camera                          | 86.6 ± 0.3 | 54.7 ± 1.1 |
| Front camera + tele crop              | 87.2 ± 0.4 | 48.0 ± 1.7 |
| Front camera + past frame             | 88.4 ± 0.2 | 62.0 ± 0.8 |
| Front camera + past frame + tele crop | 88.3 ± 0.4 | 61.7 ± 2.6 |

Alone, the crop makes the car drive faster: at-fault front collisions on NuRec rise from 61 to 85 per seed. With the past frame this effect is gone, but the crop adds nothing and costs 29 % more time per epoch.

**Verdict.** Dropped. The result says little about input resolution in general: the crop also magnifies the rendering artifacts of the simulator at a distance.

#### 1.4 Photometric augmentation

**Description.** Photometric augmentation of the camera images in training.

**Hypothesis.** Augmentation makes the policy robust to the appearance gap between logged images and images rendered by the simulator.

**Results.** Midtraining, mean ± std over three seeds.

| Front camera   |   nuPlan ↑ |    NuRec ↑ |
| :------------- | ---------: | ---------: |
| Plain          | 86.6 ± 0.3 | 54.7 ± 1.1 |
| + augmentation | 86.5 ± 0.8 | 52.0 ± 3.0 |

The comparison is not valid: the pretraining of the augmented run had a third of the steps.

**Verdict.** Open. No clean test yet.

#### 1.5 Car hoods

**Description.** The front camera rendered in AlpaSim shows a car hood that the training data does not contain. Two failed NuRec rollouts are replayed offline with the hood swapped for hoods from other logs.

**Hypothesis.** The unseen hood shifts the plans and causes the drift off the road in these rollouts.

**Results.** In the first rollout, the planned path moves by 0.1 to 0.3 m between hoods, and every hood keeps the same drift. In the second rollout, the plans stay within 0.5 m of each other until the car has left the road.

**Verdict.** Neutral. The hood is not the cause of these failures.

### 2 Speed input

#### 2.1 Ego motion history

**Description.** The planner reads a token with the past ego motion, 0.1 to 0.5 s long, instead of the current speed alone.

**Hypothesis.** The history tells the planner how the car accelerates and turns, so the plan continues the current motion smoothly.

**Results.** Mean ± std over three seeds.

| Ego input                        |    NuRec ↑ |
| :------------------------------- | ---------: |
| Current speed                    | 60.9 ± 1.8 |
| Current speed + 0.1 s of history | 53.5 ± 1.0 |
| Current speed + 0.2 s of history | 53.7 ± 2.3 |
| Current speed + 0.5 s of history | 43.6 ± 0.2 |

The loss grows with the length of the history. The added failures are lateral.

**Verdict.** Dropped. The planner reads the current speed only.

#### 2.2 Speed noise

**Description.** Multiplicative noise of 10 to 30 % on the speed input in training.

**Hypothesis.** The planner copies the current speed into the plan instead of reading the scene. Noise makes the copy less reliable.

**Results.** Mean ± std over three seeds.

| Speed noise |   nuPlan ↑ |    NuRec ↑ |
| :---------- | ---------: | ---------: |
| None        | 75.5 ± 0.1 | 58.4 ± 1.2 |
| 10 %        | 75.3 ± 0.7 | 37.3 ± 0.7 |
| 20 %        | 75.1 ± 2.0 | 30.1 ± 2.1 |
| 30 %        | 75.5 ± 1.3 | 30.5 ± 0.4 |

**Verdict.** Dropped. nuPlan does not move and NuRec loses more than 20 points.

#### 2.3 Speed dropout

**Description.** A learned token replaces the speed input in 25 to 100 % of the training samples. At 100 %, the policy also drives without a speed input.

**Hypothesis.** Dropout breaks the speed copy of 2.2. With two camera frames, the policy can read its own speed from the images, so front collisions should fall.

**Results.** Midtraining, mean ± std over three seeds.

| Speed dropout |   nuPlan ↑ |         NuRec ↑ |
| :------------ | ---------: | --------------: |
| 0 %           | 89.5 ± 0.7 |      63.4 ± 2.2 |
| 25 %          | 88.9 ± 1.1 |      63.1 ± 2.0 |
| 50 %          | 88.2 ± 1.0 |      65.6 ± 2.4 |
| 75 %          | 87.5 ± 0.4 |      63.4 ± 4.5 |
| 100 %         | 83.5 ± 0.5 | 40.1 (one seed) |

At-fault front collisions on NuRec stay at about 22 per seed at every rate. Scenes on nuPlan where the car never starts rise from 28 to 79 per seed. Without a speed input, the plans slow down after the takeover: the camera alone cannot hold the speed. An earlier test with the regression planner gave the same answer.

**Verdict.** Dropped.

### 3 Encoder

#### 3.1 Vision encoder

**Description.** Three encoders replace ResNet34: ConvNeXt-T with DINOv3 weights, ConvNeXt-T with ImageNet-12k weights, and RegNetY-3.2GF for the image and BEV branches, as in the original TransFuser.

**Hypothesis.** A stronger encoder with better pretrained weights improves perception, and better perception improves driving.

**Results.** Midtraining, mean ± std over three seeds.

| Encoder                  |   nuPlan ↑ |    NuRec ↑ |
| :----------------------- | ---------: | ---------: |
| ResNet34                 | 89.5 ± 0.7 | 63.4 ± 2.2 |
| ConvNeXt-T, DINOv3       | 88.0 ± 0.6 |          – |
| ConvNeXt-T, ImageNet-12k | 89.3 ± 0.4 | 61.9 ± 0.6 |
| RegNetY-3.2GF            |          – | 63.1 ± 1.7 |

ConvNeXt-T with ImageNet-12k weights has 10 to 24 % lower perception losses in pretraining, but ties in closed loop. RegNetY-3.2GF ties on NuRec with more at-fault collisions, and trains 53 % slower.

**Verdict.** Dropped. ResNet34 stays.

#### 3.2 Register tokens

**Description.** Eight learned register tokens join the image and BEV tokens in the fusion.

**Hypothesis.** Registers give the attention a place for global information, as in vision transformers.

**Results.** Midtraining, mean ± std over three seeds. The baseline ran twice.

| Fusion               |   nuPlan ↑ |    NuRec ↑ |
| :------------------- | ---------: | ---------: |
| Baseline, first run  | 84.6 ± 0.3 | 55.0 ± 2.7 |
| Baseline, second run | 85.2 ± 0.2 | 52.1 ± 3.2 |
| + 8 register tokens  | 85.3 ± 1.0 | 52.4 ± 1.4 |

**Verdict.** Adopted. A tie on both tracks at almost no extra cost.

#### 3.3 Nearest up-sampling

**Description.** Nearest-neighbour instead of bilinear up-sampling in the fusion.

**Hypothesis.** Nearest up-sampling is cheaper, and driving does not need the interpolation.

**Results.** Mean ± std over three seeds.

| Training data | Up-sampling |   nuPlan ↑ |    NuRec ↑ |
| :------------ | :---------- | ---------: | ---------: |
| nuPlan        | Bilinear    | 83.7 ± 1.1 |          – |
| nuPlan        | Nearest     | 83.8 ± 1.2 |          – |
| Mixed         | Bilinear    | 75.5 ± 0.1 | 58.4 ± 1.2 |
| Mixed         | Nearest     | 76.2 ± 1.1 | 57.9 ± 2.4 |

The scores tie. In the nuPlan training, at-fault collisions double, from 9 to 14 scenes per seed to 18 to 24. Posttraining is 24 % faster in the nuPlan training and 6 % faster in the mixed training.

**Verdict.** Dropped. Bilinear stays.

#### 3.4 Learned BEV tokens

**Description.** Learned BEV tokens replace the ResNet of the BEV branch.

**Hypothesis.** Without LiDAR, the BEV branch reads a fixed grid. Learned tokens can carry the same information without a second ResNet.

**Results.** Pretraining only. The perception losses are higher than with the BEV ResNet, by 2.3 % on the box velocity. There is no closed-loop test.

**Verdict.** Open.

#### 3.5 Streaming backbone

**Description.** The fusion output adds back into the BEV branch only. Each camera frame is then encoded once, and the past frame comes from a cache. See [streaming mode](model/transfuser.md#streaming-mode).

**Hypothesis.** The add-back into the image branch is not needed for driving. Without it, closed-loop training becomes cheaper.

**Results.** Midtraining, mean ± std over three seeds.

| Backbone  |   nuPlan ↑ |    NuRec ↑ |
| :-------- | ---------: | ---------: |
| Base      | 89.5 ± 0.7 | 63.4 ± 2.2 |
| Streaming | 90.0 ± 0.6 | 62.9 ± 0.8 |

After posttraining, the streaming backbone is slightly behind; see [ltf-streaming-joint64-68M v0.2.0](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-streaming-joint64-68M).

**Verdict.** Option. Released as its own checkpoint, not as the default.

### 4 Motion planner

#### 4.1 Flow matching

**Description.** A flow matching planner replaces the planner that regresses the trajectory in one step with an L1 loss.

**Hypothesis.** A regression planner averages over the possible futures. Flow matching can commit to one of them.

**Results.** Midtraining, mean ± std over three seeds.

| Planner       |   nuPlan ↑ |    NuRec ↑ |
| :------------ | ---------: | ---------: |
| L1 regression | 84.8 ± 0.5 | 52.9 ± 1.4 |
| Flow matching | 84.1 ± 1.3 | 58.3 ± 1.3 |

Regression drives more assertively and collides more.

**Verdict.** Adopted.

#### 4.2 Flow loss

**Description.** Three changes to the flow matching loss in one run: an L1 loss on the predicted clean trajectory instead of an MSE loss on the velocity, uniform noise levels instead of a Beta distribution, and the flow time as adaptive-norm conditioning in every planner layer.

**Hypothesis.** The first flow planner was less accurate in open loop than the regression planner, and longer training did not close the gap. A loss in metres on the clean trajectory weights the errors as the regression planner does.

**Results.** Midtraining, mean ± std over three seeds. All rows sample from zero noise.

| Flow loss                                                       |   nuPlan ↑ |    NuRec ↑ |
| :-------------------------------------------------------------- | ---------: | ---------: |
| MSE on the velocity                                             | 85.0 ± 0.9 | 47.7 ± 0.7 |
| MSE on the velocity, 10 times the loss weight                   |          – | 48.9 ± 1.1 |
| L1 on the clean trajectory, uniform noise levels, adaptive norm | 84.3 ± 0.4 | 53.8 ± 0.3 |

**Verdict.** Adopted.

#### 4.3 Sampling noise

**Description.** The start of the flow at inference: a noise vector with a fixed seed, Gaussian noise at half the temperature, the mean of 16 samples, or zero noise.

**Hypothesis.** Random noise makes consecutive plans disagree, and a fixed noise vector biases every plan in the same way. A start from zero noise removes both.

**Results.** Midtraining with the first flow planner, mean ± std over three seeds.

| Start of the flow                 |   nuPlan ↑ |    NuRec ↑ |
| :-------------------------------- | ---------: | ---------: |
| Fixed noise vector                | 87.2 ± 0.6 | 34.8 ± 1.5 |
| Noise at temperature 0.5, 2 seeds | 86.5 ± 0.3 | 40.2 ± 2.0 |
| Mean of 16 samples                | 86.8 ± 0.8 | 45.8 ± 0.3 |
| Zero noise                        | 85.0 ± 0.9 | 47.7 ± 0.7 |

The fixed noise vector asks every plan for 0.6 m/s more speed over 2 s. On NuRec, the car accelerates from 8.8 to 14.8 m/s within 20 s. On nuPlan, the same bias hides that the policy drives too slowly. More Euler steps and the Heun solver did not help.

**Verdict.** Adopted. The planner samples from zero noise.

#### 4.4 Planning horizon

**Description.** The planner predicts 6 s instead of 4 s.

**Hypothesis.** With a longer horizon, the planner prepares earlier for turns and stops.

**Results.** Midtraining, mean ± std over three seeds.

| Horizon |   nuPlan ↑ |    NuRec ↑ |
| :------ | ---------: | ---------: |
| 4 s     | 85.2 ± 0.2 | 52.1 ± 3.2 |
| 6 s     | 85.6 ± 1.0 | 53.8 ± 1.4 |

**Verdict.** Adopted. A small gain on both tracks.

#### 4.5 QK-norm

**Description.** The planner normalizes the queries and keys of its attention layers.

**Hypothesis.** Some posttraining seeds diverged. In each of them, the attention logits of one cross-attention layer grew without limit. QK-norm bounds the logits.

**Results.** Midtraining, mean ± std over three seeds.

| Planner attention |   nuPlan ↑ |    NuRec ↑ |
| :---------------- | ---------: | ---------: |
| Plain             | 85.2 ± 0.2 | 52.1 ± 3.2 |
| QK-norm           | 85.3 ± 0.2 | 52.7 ± 1.6 |

The scores tie. QK-norm stops the logit growth that made the posttraining seeds diverge.

**Verdict.** Adopted.

#### 4.6 Action outputs

**Description.** The planner predicts actions instead of waypoints, and a kinematic model rolls them out into a trajectory. Two forms: unicycle actions (acceleration and curvature, as in Alpamayo), and bounded acceleration and lateral acceleration with a pose loss on the rollout.

**Hypothesis.** Actions make every plan kinematically feasible.

**Results.** Midtraining, mean ± std over three seeds.

| Planner output                              |   nuPlan ↑ |    NuRec ↑ |
| :------------------------------------------ | ---------: | ---------: |
| Waypoints                                   | 84.1 ± 1.3 | 58.3 ± 1.3 |
| Unicycle actions                            | 84.1 ± 0.6 | 50.8 ± 2.0 |
| Unicycle actions + pose loss on the rollout |          – | 52.5 ± 0.8 |

The bounded actions ran later, on the front camera with a past frame:

| Planner output                             |   nuPlan ↑ |    NuRec ↑ |
| :----------------------------------------- | ---------: | ---------: |
| Waypoints                                  | 88.4 ± 0.2 | 62.0 ± 0.8 |
| Bounded actions + pose loss on the rollout | 90.4 ± 0.5 | 54.7 ± 1.0 |

Actions control the speed well and the steering badly: the rollout drifts sideways. A third unicycle variant, with the regression planner, tied.

**Verdict.** Dropped as the driven output. The bounded actions stay as an auxiliary output.

#### 4.7 Path output

**Description.** The planner also predicts the path, a line of points along the route at fixed distances. Two schedules: the path is added in posttraining together with the target points, or it is learned from midtraining on, without target points.

**Hypothesis.** The path separates where to drive from how fast to drive.

**Results.** Posttraining, mean ± std over three seeds.

| Path                     |   nuPlan ↑ |    NuRec ↑ |
| :----------------------- | ---------: | ---------: |
| None                     | 89.1 ± 0.3 | 75.4 ± 1.3 |
| Added in posttraining    |       80.7 |       73.1 |
| Learned from midtraining | 90.5 ± 0.3 | 76.3 ± 1.8 |

Added in posttraining, the path learns to cut sharp turns toward the target points.

**Verdict.** Adopted with the path learned from midtraining.

#### 4.8 Critic head

**Description.** An auxiliary head predicts collision and lane-exit labels for a fixed set of candidate trajectories.

**Hypothesis.** The auxiliary loss teaches the planner which trajectories are unsafe.

**Results.** Mean ± std over three seeds.

| Stage        | Critic |   nuPlan ↑ |    NuRec ↑ |
| :----------- | :----- | ---------: | ---------: |
| Midtraining  | No     | 89.6 ± 0.5 | 65.2 ± 1.3 |
| Midtraining  | Yes    | 90.2 ± 0.7 | 63.6 ± 4.1 |
| Posttraining | No     | 90.5 ± 0.3 | 76.3 ± 1.8 |
| Posttraining | Yes    | 90.6 ± 0.4 | 73.1 ± 1.8 |

After posttraining, the critic run leaves the lane corridor more often on NuRec.

**Verdict.** Dropped.

#### 4.9 Independent waypoints and actions

**Description.** Waypoints and actions do not attend to each other in the planner.

**Hypothesis.** Two outputs that cannot read each other cannot copy each other, so each one learns from the scene.

**Results.** Posttraining, mean ± std over three seeds.

| Planner attention      |   nuPlan ↑ |    NuRec ↑ |
| :--------------------- | ---------: | ---------: |
| Actions read waypoints | 90.5 ± 0.3 | 76.3 ± 1.8 |
| Independent            | 90.0 ± 0.3 | 73.3 ± 1.3 |

The independent planner leaves the lane corridor more often.

**Verdict.** Dropped.

### 5 Route target points

#### 5.1 Training stage of the target point

**Description.** The policy reads one target point 45 m ahead on the route. Either the planner trains with the point from its first step, or midtraining runs without the point and posttraining adds it.

**Hypothesis.** Steering at the target point is a shortcut. A planner that first learns to drive without the point follows the road.

**Results.** Mean ± std over three seeds. The third posttraining seed diverged, see [4.5](#45-qk-norm).

| Training                               |   nuPlan ↑ |    NuRec ↑ |
| :------------------------------------- | ---------: | ---------: |
| Target point from the first step       | 75.5 ± 0.1 | 58.4 ± 1.2 |
| Midtraining without the target point   | 84.6 ± 0.3 | 55.0 ± 2.7 |
| + posttraining with the point, 2 seeds | 77.3 ± 0.2 | 61.4 ± 0.9 |

With the point always present, the policy steers at it: rotate the point and the plan rotates too, through parked cars. Without the point, nuPlan gains 9 points. Once the point returns in posttraining, most of this gain is lost again, which leads to [5.2](#52-target-point-dropout).

**Verdict.** Adopted. Target points enter in posttraining only.

#### 5.2 Target point dropout

**Description.** In posttraining, a learned token replaces a target point with a fixed probability. Two layouts: one point at 45 m, or three points at 40, 60 and 80 m that are dropped independently.

**Hypothesis.** The share of samples without any target point sets how much the planner follows the road instead of the point. Several far points give the route with less to steer at.

**Results.** Posttraining with a frozen encoder, mean ± std over three seeds.

| Target points   | Dropout per point | Samples without any point |   nuPlan ↑ |    NuRec ↑ |
| :-------------- | ----------------: | ------------------------: | ---------: | ---------: |
| 45 m            |               0 % |                       0 % | 77.6 ± 0.8 | 71.3 ± 2.8 |
| 45 m            |              25 % |                      25 % | 79.7 ± 0.7 | 71.8 ± 1.1 |
| 45 m            |              50 % |                      50 % | 81.8 ± 1.1 | 72.6 ± 2.8 |
| 45 m            |              75 % |                      75 % | 87.1 ± 0.6 | 74.4 ± 2.4 |
| 40, 60 and 80 m |               0 % |                       0 % | 76.5 ± 0.6 | 74.5 ± 0.4 |
| 40, 60 and 80 m |              25 % |                       2 % | 78.4 ± 0.4 | 72.4 ± 1.1 |
| 40, 60 and 80 m |              50 % |                      13 % | 79.4 ± 0.5 | 73.9 ± 1.6 |
| 40, 60 and 80 m |              75 % |                      42 % | 83.1 ± 0.4 | 76.6 ± 1.2 |
| 40, 60 and 80 m |              91 % |                      75 % | 89.1 ± 0.3 | 75.4 ± 1.3 |

nuPlan rises with the share of samples without any point. With one point, offroad scenes fall from 175 to 68 per seed between 0 and 75 %. At the same share, three points are on or above the one-point curve.

**Verdict.** Adopted with three target points and a high dropout. The final rate is set in [5.3](#53-dropout-with-the-path-output).

#### 5.3 Dropout with the path output

**Description.** The dropout sweep of 5.2 is repeated with the [path output](#47-path-output), at 75, 85 and 95 % of samples without any point. One variant drops the near points more often than the far points.

**Hypothesis.** The path reads every target point, so the best rate can move. The near points are the easiest to steer at, so they should be dropped more often.

**Results.** Posttraining, mean ± std over three seeds.

| Dropout                       | Samples without any point |   nuPlan ↑ |    NuRec ↑ |
| :---------------------------- | ------------------------: | ---------: | ---------: |
| Uniform                       |                      75 % | 88.3 ± 1.7 | 68.3 ± 2.2 |
| Uniform                       |                      85 % | 90.8 ± 0.2 | 74.6 ± 1.6 |
| Uniform                       |                      95 % | 91.2 ± 0.7 | 74.6 ± 2.4 |
| Near points more often, mild  |                      75 % | 89.4 ± 1.1 | 70.4 ± 1.6 |
| Near points more often, steep |                      75 % | 89.1 ± 0.4 | 70.6 ± 3.6 |
| Near points more often, steep |                      95 % | 91.1 ± 0.7 | 74.7 ± 1.5 |

At 75 %, offroad scenes double on both tracks. 85 and 95 % tie. Dropping the near points more often ties the uniform dropout at the same share.

**Verdict.** Adopted with uniform dropout and 95 % of samples without any point. The distance-dependent dropout is dropped.

#### 5.4 Target point noise

**Description.** Lateral noise on the target points in training: 1 to 8 m on the recipe with one point and no dropout, 0.5 m on the release recipe.

**Hypothesis.** A noisy point is a worse steering target, so the planner follows the road.

**Results.** Posttraining, mean ± std over three seeds.

| Recipe                     | Noise         |   nuPlan ↑ |    NuRec ↑ |
| :------------------------- | :------------ | ---------: | ---------: |
| One point, no dropout      | None, 2 seeds | 77.3 ± 0.2 | 61.4 ± 0.9 |
| One point, no dropout      | 1 m           | 79.3 ± 2.0 | 59.3 ± 2.6 |
| One point, no dropout      | 2 m           | 83.9 ± 1.8 | 57.1 ± 1.5 |
| One point, no dropout      | 4 m           | 86.1 ± 0.1 | 55.3 ± 2.2 |
| One point, no dropout      | 6 m           | 86.1 ± 0.2 | 57.2 ± 0.6 |
| One point, no dropout      | 8 m           | 85.8 ± 0.3 | 56.3 ± 0.9 |
| Three points, 95 % dropout | None          | 91.2 ± 0.7 | 74.6 ± 2.4 |
| Three points, 95 % dropout | 0.5 m         | 90.7 ± 0.8 | 72.8 ± 2.8 |

**Verdict.** Dropped. Without dropout, noise trades NuRec for nuPlan. On the release recipe, it is slightly worse on both tracks.

#### 5.5 Adaptive-norm conditioning

**Description.** The target point conditions the planner through its adaptive norm layers instead of entering as a token.

**Hypothesis.** Adaptive norm is the usual way to condition a diffusion transformer on a global signal.

**Results.** Posttraining with one point at 75 % dropout, mean ± std over three seeds.

| Target point as |    NuRec ↑ |
| :-------------- | ---------: |
| Token           | 74.4 ± 2.4 |
| Adaptive norm   | 71.2 ± 1.2 |

Every adaptive-norm seed is below its token partner.

**Verdict.** Dropped.

#### 5.6 Fewer target points at test time

**Description.** A policy trained with three target points drives with only some of them. A missing point is replaced by the learned token, as in the training dropout.

**Hypothesis.** After dropout training, one model drives with any subset of the points, and the far points carry the route.

**Results.** Posttraining, mean ± std over three seeds.

| Target points at test time |   nuPlan ↑ |    NuRec ↑ |
| :------------------------- | ---------: | ---------: |
| 40, 60 and 80 m            | 90.5 ± 0.3 | 76.3 ± 1.8 |
| 60 and 80 m                | 90.1 ± 0.3 | 75.7 ± 1.8 |
| 80 m                       | 90.0 ± 0.3 | 74.5 ± 1.6 |
| 60 m                       | 89.4 ± 0.4 | 70.8 ± 2.0 |
| 40 m                       | 89.6 ± 0.5 | 71.1 ± 2.1 |
| None                       | 89.1 ± 0.3 | 62.8 ± 0.9 |

**Verdict.** No change. The 80 m point alone keeps most of the score. Without any point, nuPlan holds and NuRec loses 13.5 points.

### 6 Data and curation

#### 6.1 Frame curation

**Description.** Training draws easy frames less often than hard frames. Two definitions of a hard frame: a set of rules (sharp turn, standstill, close lead vehicle, large speed change), or the 20 % of frames where driving on at constant speed is most wrong after 2 s.

**Hypothesis.** In most frames, keeping the current speed is correct, so the planner learns to copy its speed. More weight on the frames where the copy is wrong breaks this shortcut.

**Results.** Midtraining, mean ± std over three seeds. The uncurated training ran three times.

| Hard frames           | Weight of easy frames |   nuPlan ↑ |    NuRec ↑ |
| :-------------------- | --------------------: | ---------: | ---------: |
| Uncurated, first run  |                     1 | 84.6 ± 0.3 | 55.0 ± 2.7 |
| Uncurated, second run |                     1 | 85.2 ± 0.2 | 52.1 ± 3.2 |
| Uncurated, third run  |                     1 | 85.9 ± 0.6 | 52.3 ± 1.4 |
| Rules                 |                  0.75 | 84.7 ± 0.7 | 52.6 ± 1.5 |
| Rules                 |                   0.5 | 85.2 ± 0.4 | 51.3 ± 1.6 |
| Rules                 |                   0.3 | 85.1 ± 0.4 | 52.8 ± 0.6 |
| Constant-speed error  |                  0.25 | 86.1 ± 0.2 | 52.2 ± 1.0 |
| Constant-speed error  |                   0.1 | 84.7 ± 1.0 | 50.4 ± 0.3 |
| Constant-speed error  |                 0.025 | 85.7 ± 0.8 | 47.8 ± 1.2 |

Every rule-based weight is inside the spread of the three uncurated runs. With the constant-speed criterion, NuRec falls with the weight: at-fault front collisions rise from 75 to 88 per seed, and the car drives up to 2.6 m/s faster than the log.

**Verdict.** Dropped.

#### 6.2 NAVSIM navtrain only

**Description.** The policy trains on the NAVSIM navtrain scenes only, instead of the full nuPlan training set.

**Hypothesis.** navtrain is a selection of the challenging nuPlan scenes, so it could teach the same driving with less data.

**Results.** nuPlan track, one seed.

| Training scenes | Local score ↑ | Leaderboard score ↑ |
| :-------------- | ------------: | ------------------: |
| nuPlan          |          79.6 |                87.0 |
| navtrain        |          87.3 |                74.0 |

The navtrain policy wins on the local scenes and loses 13 points on the leaderboard.

**Verdict.** Dropped.

#### 6.3 Training without nuPlan

**Description.** nuPlan is removed from the mixed training data.

**Hypothesis.** nuPlan differs from the Physical AI AV data in cameras and cities, so it may not help on NuRec.

**Results.** Mean ± std over three seeds.

| Training data  |    NuRec ↑ |
| :------------- | ---------: |
| With nuPlan    | 60.9 ± 1.8 |
| Without nuPlan | 60.2 ± 1.7 |

**Verdict.** Neutral. A tie.

#### 6.4 Alpamayo distillation

**Description.** Offline distillation: Alpamayo 1.5 labels the logged frames with its trajectories, and the policy trains on these labels.

**Hypothesis.** A stronger teacher gives better labels than the log alone.

**Results.** Not run. The estimated gain is 1 to 3 points on NuRec, inside the run-to-run noise. Offline labels sit on logged states, and the failures of the policy happen in closed-loop states that the logs do not contain.

**Verdict.** Dropped before training.

### 7 Training

#### 7.1 Frozen encoder in posttraining

**Description.** Posttraining freezes the encoder and trains the planner only.

**Hypothesis.** After pretraining and midtraining, the encoder has learned the scene. Only the planner must learn to use the target points.

**Results.** Posttraining with one target point and no dropout, mean ± std over three seeds.

| Encoder |   nuPlan ↑ |    NuRec ↑ |
| :------ | ---------: | ---------: |
| Trained | 78.4 ± 0.8 | 72.6 ± 0.6 |
| Frozen  | 77.6 ± 0.8 | 71.3 ± 2.8 |

Posttraining with a frozen encoder is 1.6 times faster.

**Verdict.** Adopted.

#### 7.2 Training length

**Description.** Midtraining and posttraining are evaluated at 21 of 45 epochs, at the end of an earlier learning rate cycle.

**Hypothesis.** Half of the training budget is enough.

**Results.** Mean ± std over three seeds.

| Stage        | Epochs |   nuPlan ↑ |
| :----------- | -----: | ---------: |
| Midtraining  |     45 | 88.4 ± 0.2 |
| Midtraining  |     21 | 86.6 ± 0.1 |
| Posttraining |     45 | 89.1 ± 0.3 |
| Posttraining |     21 | 89.3 ± 0.6 |

At half budget, midtraining leaves the road more often: 68 against 52 offroad scenes per seed. Posttraining ties.

**Verdict.** Dropped. Midtraining needs its 45 epochs, and posttraining keeps 45 to match the released checkpoints.

#### 7.3 AMSGrad and post-LayerNorm planner

**Description.** The first recipe trained with AMSGrad and a planner with post-LayerNorm.

**Hypothesis.** AMSGrad never lets the step size of a weight grow again, which should make training more stable.

**Results.** One gradient spike in the freshly initialized planner stays in AMSGrad's maximum for the rest of the training. In one run, two thirds of the planner weights ended with a 10 times lower step size, and the loss rose and never recovered. In other runs, single seeds diverged.

**Verdict.** Dropped. Training runs without AMSGrad, and the planner uses pre-LayerNorm.

#### 7.4 Weight decay

**Description.** A weight decay of 0.03 or 0.05 instead of 0.01.

**Hypothesis.** A stronger weight decay limits the weight growth seen in [4.5](#45-qk-norm).

**Results.** Posttraining, mean ± std over three seeds.

| Weight decay |   nuPlan ↑ |    NuRec ↑ |
| :----------- | ---------: | ---------: |
| 0.01         | 89.1 ± 0.3 | 75.4 ± 1.3 |
| 0.03         | 87.9 ± 0.4 | 76.0 ± 2.2 |

0.05 ran in midtraining together with other changes. It shrinks the speed encoder, and some seeds never drive faster than about 15 m/s.

**Verdict.** Dropped. 0.01 stays.

#### 7.5 One training instead of three stages

**Description.** One training replaces pretraining, midtraining and posttraining.

**Hypothesis.** One schedule can freeze the encoder and add the target points during the run, with the same result as three stages.

**Results.** Not finished.

**Verdict.** Open.

### 8 Inference and evaluation

#### 8.1 Replanning rate

**Description.** The policy replans at 1 to 10 Hz instead of 2 Hz.

**Hypothesis.** A higher rate reacts earlier to the scene.

**Results.** Mean ± std over three seeds.

| Planner                | Replanning rate |   nuPlan ↑ |    NuRec ↑ |
| :--------------------- | --------------: | ---------: | ---------: |
| Early regression       |            2 Hz |          – | 60.9 ± 1.8 |
| Early regression       |           10 Hz |          – | 57.4 ± 0.6 |
| Flow matching and path |            1 Hz | 90.4 ± 0.5 | 77.0 ± 2.5 |
| Flow matching and path |            2 Hz | 91.2 ± 0.4 | 75.5 ± 5.8 |
| Flow matching and path |            4 Hz |          – | 76.5 ± 1.7 |
| Flow matching and path |            5 Hz |          – | 75.8 ± 2.8 |
| Flow matching and path |           10 Hz |          – | 76.0 ± 3.6 |

With the early planner, 10 Hz gives 2.5 times more lateral collisions: consecutive plans disagree, and the car follows every change. With the later planner, all rates tie on NuRec. At 1 Hz, at-fault collisions on nuPlan rise from 4.3 to 9.7 per seed.

**Verdict.** 2 Hz stays.

#### 8.2 Driving the action rollout

**Description.** The controller follows the rollout of the predicted actions instead of the waypoints.

**Hypothesis.** The rollout starts from the measured speed, so the car starts from standstill more reliably.

**Results.** Midtraining, mean ± std over three seeds.

| Driven output  |   nuPlan ↑ |    NuRec ↑ |
| :------------- | ---------: | ---------: |
| Waypoints      | 89.5 ± 0.7 | 63.4 ± 2.2 |
| Action rollout | 90.0 ± 0.7 | 60.8 ± 2.3 |

NuRec score by the speed at the start of the scene:

| Start speed  | Waypoints ↑ | Action rollout ↑ |
| :----------- | ----------: | ---------------: |
| 2 to 8 m/s   |        65.6 |             69.8 |
| 8 to 15 m/s  |        69.6 |             62.3 |
| Above 15 m/s |        57.9 |             47.9 |

Below 8 m/s, the action rollout stalls less. Above 8 m/s, it drifts sideways.

**Verdict.** Open. The waypoints stay the driven output.

## References

1. Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, Jeremy Bernstein. [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/). 2024.
