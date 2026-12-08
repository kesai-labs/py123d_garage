<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Spatial projection and temporal fusion](#spatial-projection-and-temporal-fusion)
- [Recovery training](#recovery-training)
- [Strengths](#strengths)
- [Limitations](#limitations)
- [References](#references)

FlexFuser-D1 is a driving policy that combines the strengths of BEVFormer [\[1\]](#references) and TransFuser-K1. From BEVFormer it takes explicit camera modelling: each BEV cell is projected into the cameras through their poses and lenses, which we expect to give stronger BEV features, faster convergence and better data efficiency than learned projection. From TransFuser-K1 it takes two design choices: most of the compute goes into attention, which we expect to scale best, and the final BEV bottleneck stays coarse at 64 tokens, which helps planning stay robust, as also found by BevAD [\[2\]](#references).

<img src="../assets/bevformer_architecture.svg" alt="FlexFuser-D1 encoder: two camera frames with their poses and a ResNet-34 feature pyramid, BEV queries per frame, three fusion layers of deformable attention, self-attention over both grids and a feed-forward network, two residual stages down to 64 BEV tokens" width="100%">

## Spatial projection and temporal fusion

While TransFuser-K1 learns both spatial projection and temporal fusion with attention, we found that decomposing the two stages achieve general better performance. For driving tasks, we found that simple camera rigid transformation also achieves lower training losses compare to the original billinear sampling design of BEVFormer. Also, we found the resolution of the BEV grid to be optimal around 2m compare to 50cm of original BEVFormer.

<img src="../assets/bevformer_temporal.svg" alt="TransFuser-K1 stacks both frames into one image. BEVFormer warps the previous BEV by the ego motion. FlexFuser-D1 keeps one grid per frame in the current coordinates, with the past camera at its own pose, and fuses them with self-attention" width="100%">

## Recovery training

Following the idea of BevAD [\[2\]](#references), FlexFuser-D1 learns to recover from its own mistakes without rendering new images. In posttraining, some samples are seen from an ego that is moved slightly sideways and turned. The BEV grid moves with the ego and is projected into the logged images, and the plan labels steer back to the logged drive. Compared with BevAD's recovery training in CARLA, ours is less aggressive and more physics-aware: the ego is moved and turned less, and the way back is a smooth path that a car can actually drive and that keeps its distance to other cars.

This has two advantages:

- Recovery: the policy learns to steer back when it drifts off the logged drive, a state the logs never show.
- No reliance on exact target points: with up to 3 m of noise on the target points, the score on the Physical AI track does not drop.

<img src="../assets/flexfuser_perturbation.svg" alt="A moved ego and its BEV grid, shifted sideways and turned against the logged drive, with a recovery plan that merges back onto it while keeping its gap to another car" width="100%">

## Strengths

- Strong perception features when deployed camera rig is similar to what has been seen in training.
- Allow recovery training without any image rerendering.

## Limitations

- Good performance requires accurate sensor mounting, which can be very tedious to debug.
- Performance on unseen camera setup however drops much sharper than TransFuser-K1. See the 123D paper [\[3\]](#references).
- Slower training than TransFuser-K1. But requires fewer steps for convergence. For experimenting, we recommend to reduce the number of epochs by 1/4.
- No LiDAR support, yet.

## References

1. Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chonghao Sima, Tong Lu, Yu Qiao, Jifeng Dai. [BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers](https://arxiv.org/abs/2203.17270). ECCV, 2022.
1. David Holtz, Niklas Hanselmann, Simon Doll, Marius Cordts, Bernt Schiele. [What Matters for Scalable and Robust Learning in End-to-End Driving Planners?](https://arxiv.org/abs/2603.15185) CVPR Findings, 2026.
1. Daniel Dauner, Long Nguyen, Valentin Charraut, Bastian Berle, Tianyu Li, Jiabao Wang, Changhui Jing, Maximilian Igl, Holger Caesar, Boris Ivanovic, Yiyi Liao, Andreas Geiger, Kashyap Chitta. [123D: Unifying Multi-Modal Autonomous Driving Data at Scale](https://arxiv.org/abs/2605.08084). arXiv:2605.08084, 2026.
