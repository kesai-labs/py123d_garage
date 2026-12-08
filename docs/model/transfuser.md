<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Streaming mode](#streaming-mode)
- [Strengths](#strengths)
- [Limitations](#limitations)
- [References](#references)

TransFuser-K1 [\[1\]](#references) is a camera-only **Latent TransFuser** [\[2\]](#references) with a diffusion-transformer motion planner. TransFuser [\[3\]](#references) fuses a camera branch and a bird's-eye-view (BEV) branch with transformers at four resolutions; Latent TransFuser replaces the LiDAR input with a fixed grid. LiDAR **TransFuser** is supported as well.

<img src="../assets/transfuser_architecture.svg" alt="TransFuser-K1 encoder: two camera frames stacked into one image and a fixed BEV grid, instead of LiDAR, fused by self-attention at four stages that adds back into both branches, ending in 64 BEV tokens" width="100%">

The two camera frames are stacked vertically into one image.

The perception heads, the motion planner and the training stages are shared by all policies; see [Models](index.md).

## Streaming mode

<img src="../assets/transfuser_streaming.svg" alt="Base backbone, where attention adds back into both branches, vs streaming backbone, where it adds back into the BEV only" width="100%">

Streaming mode speeds up closed-loop training, where the policy runs at every simulation step. The base backbone re-encodes both frames at every step; the streaming backbone adds the fusion output back into the BEV only, so each new frame is encoded once and the past frame comes from a cache. Frames and views then meet only in the BEV. Swap the backbone with:

```bash
"policy_config.transfuser_config.bev_encoder_config.bev_encoder_target=py123d_garage.policy.transfuser.bev_encoder:StreamingBevEncoder"
```

It matches the base backbone in closed loop after midtraining and is slightly worse after posttraining; see [ltf-streaming-joint64-68M v0.2.0](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-streaming-joint64-68M).

## Strengths

- Simple and fast: no camera model, one stacked image and plain attention make it the cheaper encoder per step.
- Rich interaction: image tokens of both frames attend to each other at every stage.
- [Streaming mode](#streaming-mode) encodes each frame once for closed-loop training.

## Limitations

- No camera model: the geometry of every camera rig is learned from the labels, so a new rig needs training data of its own.
- Coarse: each BEV token covers 8 m.
- The base backbone re-encodes both frames at every step.

## References

1. Long Nguyen, Micha Fauth, Bernhard Jaeger, Daniel Dauner, Maximilian Igl, Andreas Geiger, Kashyap Chitta. [LEAD: Minimizing Learner-Expert Asymmetry in End-to-End Driving](https://arxiv.org/abs/2512.20563). CVPR, 2026.
1. Bernhard Jaeger, Kashyap Chitta, Andreas Geiger. [Hidden Biases of End-to-End Driving Models](https://arxiv.org/abs/2306.07957). ICCV, 2023.
1. Kashyap Chitta, Aditya Prakash, Bernhard Jaeger, Zehao Yu, Katrin Renz, Andreas Geiger. [TransFuser: Imitation with Transformer-Based Sensor Fusion for Autonomous Driving](https://arxiv.org/abs/2205.15997). PAMI, 2023.
