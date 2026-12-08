<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Overview](#overview)
- [Background](#background)
  - [Domain adaption](#domain-adaption)
  - [Target point bias](#target-point-bias)
- [Supported benchmarks](#supported-benchmarks)
- [References](#references)

## Overview

Following the examples of large language model development [\[1\]](#references), where the capability of the pre-trained policy sets the ceiling for every stage after it, we evaluate our models as broadly and as thoroughly as possible: on every benchmark we can run, closed and open loop, over three training seeds. We keep everything around the policy as minimal as we can, with no safety layer, fallback rules or post-processing, so that every score can reflects the policy's innate capability as accurate as possible.

## Background

With the rise of benchmarks built on reconstructed real-world logs, closed-loop scores of driving policies are climbing quickly. However, not every improvement reflects better driving. Two findings from prior work show how a policy can score higher while driving no better, or even worse.

#### Domain adaption

Closed-loop evaluation in a neural simulator is a zero-shot task: a policy trained on real camera images drives in rendered ones it has never seen. Training on the simulator's own renderings closes much of that gap, as Table 1 shows, but such gains measure adaptation to the rendering rather than better driving. We therefore exclude rerendered images from our training pipeline.

<div align="center">

| Paper                                       | Policy                  | Trained on renderings of                   | Score         | Before | After |
| :------------------------------------------ | :---------------------- | :----------------------------------------- | :------------ | -----: | ----: |
| Dauner et al. [\[2\]](#references), Table 1 | TransFuser-K1           | human drives of the training scenes, NuRec | AlpaSim score |   69.9 |  82.1 |
| -                                           | Our internal experiment | human drives of the training scenes, NuRec | AlpaSim score |   62.7 |  76.9 |

<p><b>Table 1.</b> Closed-loop score of two policies before and after training on renderings of the simulator they are evaluated in.</p>

</div>

#### Target point bias

As shown by Nguyen et al. [\[3\]](#references) (Tables 2 and 3), sufficient navigational conditioning is essential for good driving performance: without the necessary intent conditioning, a driving policy is penalized for the inherent ambiguous nature of driving. However, as demonstrated by Jaeger et al. [\[4\]](#references), careless conditioning on target points creates a shortcut: outside its training distribution, the policy extrapolates its waypoints toward the nearest target point instead of following the road (Figure 1). This hides small steering errors, but when the target point lies far away, the policy cuts the turn with a large steering error (Figure 2). Therefore we also evaluate every model in two modes, with and without target points. Unconditional evaluation without target points can be seen as a floor of the policy's driving ability: it measures how well the policy drives without any possible shortcuts to abuse.

<div align="center">
<img src="../assets/target_point_extrapolation.png" alt="Camera and bird's-eye view of three policies steered off their lane in CARLA" width="100%">
<p><b>Figure 1.</b> Extrapolation to the target point in CARLA, camera above and bird's-eye view below. Left: TransFuser conditioned on a navigation command. Middle: the same TransFuser conditioned on target points bends its waypoints toward the target point. Right: LAV, also conditioned on target points. Figure 2 of Jaeger et al. <a href="#references">[4]</a>.</p>
</div>

<div align="center">
<img src="../assets/target_point_turn_shortcut.png" alt="Camera and bird's-eye view of three policies before a turn at night in CARLA" width="100%">
<p><b>Figure 2.</b> Target point behind a turn. TCP (left) and TransFuser (middle) aim at the target point and cut the turn. With a transformer decoder in place of global average pooling, TransFuser follows the road (right). Figure 3 of Jaeger et al. <a href="#references">[4]</a>.</p>
</div>

## Supported benchmarks

Our target is the [AlpaSim](alpasim.md) simulator and, after it, real-world deployment. The other benchmarks remain for testing and development.

| Benchmark                 | Feedback    | Data source                                                                 |
| :------------------------ | :---------- | :-------------------------------------------------------------------------- |
| [AlpaSim](alpasim.md)     | closed loop | AlpaSim on NuRec (Physical-AI-AV) and MTGS (nuPlan)                         |
| [Odyssey](odyssey.md)     | closed loop | Odyssey on reconstructed nuPlan logs (3DGS)                                 |
| [HUGSIM](hugsim.md)       | closed loop | HUGSIM on reconstructed nuScenes, PandaSet, KITTI-360 and Waymo logs (3DGS) |
| [NavSafe-∞](navsafe.md)   | closed loop | NuRec on reconstructed nuPlan logs, 280 safety events                       |
| [Open loop](open_loop.md) | open loop   | any 123D dataset                                                            |
| [CARLA](carla.md)         | closed loop | CARLA simulator                                                             |

## References

1. OpenAI. [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/).
1. Daniel Dauner, Maximilian Igl, Peter Karkus, Kashyap Chitta, Lan Feng, Yuxiao Chen, Alexander Naumann, Jef Packer, Andreas Geiger, Boris Ivanovic, Marco Pavone. [Pisco Sour: Blending Distillation and Demonstrations for End-to-End Driving](https://arxiv.org/abs/2611.37909). arXiv:2611.37909, 2026.
1. Long Nguyen, Micha Fauth, Bernhard Jaeger, Daniel Dauner, Maximilian Igl, Andreas Geiger, Kashyap Chitta. [LEAD: Minimizing Learner-Expert Asymmetry in End-to-End Driving](https://arxiv.org/abs/2512.20563). CVPR, 2026.
1. Bernhard Jaeger, Kashyap Chitta, Andreas Geiger. [Hidden Biases of End-to-End Driving Models](https://openaccess.thecvf.com/content/ICCV2023/papers/Jaeger_Hidden_Biases_of_End-to-End_Driving_Models_ICCV_2023_paper.pdf). ICCV, 2023.
