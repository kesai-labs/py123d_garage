<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Structure](#structure)
- [Training stages](#training-stages)
- [Motion planner](#motion-planner)
  - [Attention masking](#attention-masking)
  - [Target point dropout](#target-point-dropout)

## Structure

All models share one structure and differ only in the BEV encoder: [TransFuser-K1](transfuser.md) or [FlexFuser-D1](flexfuser.md).

<img src="../assets/policy_structure.svg" alt="Cameras feed the BEV encoder, TransFuser-K1 or FlexFuser-D1, which projects the images into a BEV grid; its BEV tokens feed the shared perception heads, which predict the map and the boxes, and the shared motion planner, which also reads the ego speed and the target points" width="100%">

## Training stages

The stages delay the shortcuts of imitation learning, copying the ego speed and steering at the target points, until the scene representation is learned.

<img src="../assets/training_stages.svg" alt="Pretrain trains the BEV encoder on perception alone; midtrain adds the motion planner without target points; posttrain freezes the BEV encoder and trains the planner with target points that are mostly dropped" width="100%">

## Motion planner

The motion planner is a diffusion transformer trained with flow matching. It denoises waypoints, which are executed, and actions and a path, which serve as auxiliary losses.

<img src="../assets/planner_flow.svg" alt="Plan and scene tokens pass six transformer layers of self-attention, cross-attention and feed-forward conditioned on the flow time; the output velocity pushes every point, eight times, into waypoints, actions and path" width="100%">

Waypoints are learned as the deviation from keeping the speed, divided by the typical deviation at that speed and horizon, so a false start at standstill costs as much as an error at speed.

<img src="../assets/planner_normalization.svg" alt="Real plan minus the constant-speed plan gives the deviation; divided by the typical deviation at this speed and time it gives the normalized deviation; below, the typical deviation after 2 s for six speeds" width="100%">

### Attention masking

The path attends to the target points, and the waypoints and actions attend to the path, so the path sets the geometry and the waypoints and actions the speed along it. The masks improved driving on NuRec at an unchanged nuPlan score.

<img src="../assets/planner_masks.svg" alt="The path is read by the waypoints and the actions, the waypoints by the actions; the path may read the scene and the path, the waypoints also the waypoints, the actions everything" width="100%">

### Target point dropout

A dropped target point is replaced by a learned token, so one model drives with or without a route. Always-present points pull the plan off the road in turns; no points leave it without intent at forks. The longer the predicted path, the more dropout it needs:

| Checkpoint                                                                                                                                                                                                                     | Outputs                       | Samples without target points |
| :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------- | ----------------------------: |
| [ltf-base-waypoints-68M](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-base-waypoints-68M)                                                                                                                  | waypoints                     |                          75 % |
| [ltf-base-joint32-68M](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-base-joint32-68M)                                                                                                                      | waypoints, actions, 32 m path |                          75 % |
| [ltf-base-joint64-68M](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-base-joint64-68M), [ltf-streaming-joint64-68M](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-streaming-joint64-68M) | waypoints, actions, 64 m path |                          95 % |
