<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Setup](#setup)
- [Evaluation](#evaluation)
- [How the policy drives](#how-the-policy-drives)
- [Garage's patch fixes](#garages-patch-fixes)
- [Challenge submission](#challenge-submission)
- [Results](#results)
  - [Local evaluation](#local-evaluation)
  - [Challenge leaderboard](#challenge-leaderboard)
- [References](#references)

AlpaSim is NVIDIA's closed-loop simulator and the main benchmark of this repository.

- AlpaSim splits a simulation into services: sensor rendering, traffic, scoring and the driver.
- py123d_garage provides only the driver, a small server around a checkpoint.
- The AlpaSim wizard starts the other services in Docker, connects them to the driver and writes the scores.
- AlpaSim has its own Python environment. We install py123d_garage into it, not the other way round.

## Setup

You need Docker with the NVIDIA runtime, `uv`, and a Hugging Face token with access to [PhysicalAI-Autonomous-Vehicles-NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) for the scenes.

```bash
lib/alpasim/tools/setup_alpasim.sh
export HF_TOKEN=<token>
```

The setup script clones the `e2e_challenge` branch of [NVlabs/alpasim](https://github.com/NVlabs/alpasim/tree/e2e_challenge) at a pinned commit into `lib/alpasim/alpasim`, applies [our patches](#garages-patch-fixes), and installs py123d_garage into its environment. [AlpaSim's documentation](https://github.com/NVlabs/alpasim/tree/e2e_challenge/docs) explains the wizard.

## Evaluation

The challenge has two tracks. The Physical AI track drives NuRec scenes; the nuPlan track drives MTGS scenes.

```bash
scripts/evaluation/alpasim_pai.sh                                    # Physical AI track
ALPASIM_NUPLAN_ROOT=<mtgs root> scripts/evaluation/alpasim_nuplan.sh   # nuPlan track
```

The nuPlan track needs the MTGS assets of [OpenDriveLab/AlpasimChallenge2026_nuplan_track](https://huggingface.co/datasets/OpenDriveLab/AlpasimChallenge2026_nuplan_track), extracted under `ALPASIM_NUPLAN_ROOT`.

| Variable           | Default                                        | Meaning                                                                                                                                                                           |
| :----------------- | :--------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CHECKPOINT_FILE`  | seed 0 of the newest posttrain run             | The checkpoint to drive, with the camera rig of its training data.                                                                                                                |
| `SCENE_IDS`        | one scene                                      | The scenes to drive.                                                                                                                                                              |
| `CAMERAS`          | `nuplan_3cam`                                  | nuPlan track only. `nuplan_1cam` renders only the front camera, all the released policies read.                                                                                   |
| `PRESET`           | without the NuRec harmonizer, as the challenge | Physical AI track: `"deploy=local topology=1gpu +garage_renderer=nre_harmonized"` renders with the harmonizer, as the README's numbers and AlpaSim's Alpamayo 1 reference run do. |
| `DRIVER_OVERRIDES` | none                                           | Driver settings, see [How the policy drives](#how-the-policy-drives).                                                                                                             |
| `OUTPUT_DIR`       | a new directory with a timestamp               | Where the run writes.                                                                                                                                                             |

The scores are written to `aggregate/results-summary.json` in the output directory.

The Physical AI track uses AlpaSim's curated NuRec suites in [sim_suites_curated.csv](https://github.com/NVlabs/alpasim/blob/e121e59141dc391f6c295513d6dadc840a419149/data/scenes/sim_suites_curated.csv): `nurec_curated_train` with 1,761 scenes and `nurec_curated_val` with 441 scenes. The 441 validation scenes are the evaluation set; training never sees them (see [NuRec](../data/nurec.md)).

## How the policy drives

- **Route.** AlpaSim builds one route per scene from the recorded drive, independent of how the policy drives. Each step, it sends only the section from 40 m to 80 m ahead of the ego.
- **Target points.** The released policies read target points 40, 60 and 80 m ahead. They are trained with the points mostly dropped, so they also drive without a route.
- **Planning.** The driver plans every 0.5 s and serves the simulator's 10 Hz calls from the stored plan.

Driver settings, passed in `DRIVER_OVERRIDES`, for example `DRIVER_OVERRIDES="route_memory=true"`. The same variable works for the submission image.

| Setting                  | Meaning                                                                                                                                                          |
| :----------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `route_memory=true`      | Remembers the route of earlier steps, so the section closer than 40 m is known once the ego has driven past it.                                                  |
| `extrapolate_route=true` | Extends a route that ends before the farthest target point straight along its last heading.                                                                      |
| `ego_hood=<name>`        | Pastes the hood of a training vehicle onto the front camera: the AlpaSim rigs `hyperion_8` and `hyperion_8_1`, or the Physical AI vehicles `pai_00` to `pai_14`. |

## Garage's patch fixes

The setup script applies the patches in `lib/alpasim/tools/patches`. Each patch explains itself in its header.

Fixes to the simulation:

- `camera_timing.patch`: lets a camera start its frames later than the render start. The local Physical AI run then renders its camera every 0.5 s from 0.2 s on, so the policy plans at 1.7, 2.2 and 2.7 s on fresh frames, as on the challenge server, with a fifth of the frames.
- `renderer_rpc_retry.patch`: reruns a rollout whose renderer call fails, instead of scoring it 0. A renderer that is still loading scenes hit up to 21 of 441 rollouts per run.

Speed only:

- `mtgs_speedup.patch`: the nuPlan track's renderer renders only the cameras a request asks for, prepares the frames on the GPU and reuses its undistortion maps. The frames match the original up to a few pixel values.

Build and cluster:

- `casadi_pin.patch`: caps casadi below 3.8, which broke the controller's import.
- `image_build.patch`: builds the simulator's image on a cluster.
- `slurm_pyxis.patch`: fixes the wizard's Slurm mode for clusters without Docker.

## Challenge submission

Register at the [challenge space](https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026), then run the steps in order:

```bash
scripts/alpasim_submission/login_challenge.sh
scripts/alpasim_submission/build_docker_image.sh
scripts/alpasim_submission/smoke_test_image.sh
VERSION=v1 scripts/alpasim_submission/submit_image.sh
```

- The image holds seed 0 of the newest posttrain run by default. `CHECKPOINT_FILE` picks another checkpoint.
- `TRACK=nuplan` builds, tests and submits for the nuPlan track. The default is `pai`. Each track needs its own image, because the image holds the camera rig of its track.
- The challenge rejects a reused tag, so give each submission a new `VERSION`.

## Results

Our rows are the mean over three training seeds. TransFuser-K1 is the released checkpoint [ltf-base-joint32-68M v0.2.0](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-base-joint32-68M/posttrain). The README has the same tables.

### Local evaluation

The 441 validation scenes of the Physical AI track and the 1,485 navtest scenes of the nuPlan track.

- **Ours.** Without navigation input (×), the policy drives without any intent, which keeps it comparable with Alpamayo. With target points, it reads them 40, 60 and 80 m ahead on AlpaSim's route. Both replan at 2 Hz, without post-processing of the plan, and with the NuRec harmonizer on.
- **Alpamayo 1 and Alpamayo 1.5.** [Alpamayo 1](https://huggingface.co/nvidia/Alpamayo-R1-10B) and [Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B) in their native setting: 10 Hz, four cameras and no navigation input, over three sampled rollouts.
- **Alpamayo 2 Super and Qwen-Drive 1.0.** The Pisco Sour paper [\[1\]](#references), which runs the public releases on the 441 validation scenes. The paper does not state their navigation input, so ours is inferred: Qwen-Drive 1.0 takes a navigation command in its prompt, and AlpaSim's driver for Alpamayo 2 runs without a route.
- **FlashDrive + Pisco Sour and TransFuser-K1 + Pisco Sour.** The Pisco Sour paper [\[1\]](#references). Pisco Sour post-trains a student on AlpaSim's 1,761 NuRec training scenes, by on-policy distillation from a teacher trained with reinforcement learning in AlpaSim, mixed with re-rendered human drives. FlashDrive is a quantized Alpamayo 1.5 that drives without a route. TransFuser is a 68M TransFuser pre-trained with our recipe, reading target points 40, 60 and 80 m ahead.
- **SimScale baselines.** On nuPlan, the SimScale [\[2\]](#references) checkpoints of LTF, GTRS-Dense and DiffusionDrive read the driving command.
- **Argus and Argus+.** The Argus paper [\[3\]](#references). They read goals 40, 60 and 80 m ahead on AlpaSim's route, like ours with target points, but run with AlpaSim's linear MPC instead of the nonlinear one, one rollout per scene, and on the Physical AI track with the ego hood rendered onto the front camera, as on the challenge server. Their ± is over three alignment seeds; Argus+ reports no spread.

<table>
  <thead>
    <tr><th nowrap>AlpaSim Physical AI (val)</th><th nowrap>Navigation Input</th><th nowrap>Score ↑</th><th nowrap>km/incident ↑</th><th nowrap>Offroad ↓</th><th nowrap>Collision ↓</th><th nowrap>Corridor ↓</th><th nowrap>Progress ↑</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>Qwen-Drive 1.0</td><td nowrap>Command</td><td nowrap>22.1</td><td nowrap>0.19</td><td nowrap>22.2 %</td><td nowrap>15.9 %</td><td nowrap>21.3 %</td><td nowrap>39.0</td></tr>
    <tr><td align="left" nowrap>Alpamayo 2 Super</td><td nowrap>×</td><td nowrap>53.0</td><td nowrap>0.84</td><td nowrap>12.2 %</td><td nowrap>5.2 %</td><td nowrap>26.5 %</td><td nowrap>73.8</td></tr>
    <tr><td align="left" nowrap>Alpamayo 1.5</td><td nowrap>×</td><td nowrap>55.3 ± 0.7</td><td nowrap>0.94 ± 0.06</td><td nowrap>11.3 %</td><td nowrap>5.2 %</td><td nowrap>25.4 %</td><td nowrap>76.3</td></tr>
    <tr><td align="left" nowrap>Alpamayo 1</td><td nowrap>×</td><td nowrap>56.0 ± 1.0</td><td nowrap>0.96 ± 0.05</td><td nowrap>10.3 %</td><td nowrap>5.4 %</td><td nowrap>24.3 %</td><td nowrap>75.3</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>64.2 ± 0.4</td><td nowrap>1.28</td><td nowrap>6.3 %</td><td nowrap>7.3 %</td><td nowrap>15.2 %</td><td nowrap>79.3</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>78.4 ± 0.7</td><td nowrap>1.44</td><td nowrap>5.8 %</td><td nowrap>7.0 %</td><td nowrap>3.3 %</td><td nowrap>84.6</td></tr>
    <tr><td align="left" nowrap>FlashDrive + Pisco Sour</td><td nowrap>×</td><td nowrap>83.5</td><td nowrap><b>5.58</b></td><td nowrap>2.7 %</td><td nowrap><b>0.7 %</b></td><td nowrap>11.6 %</td><td nowrap>88.8</td></tr>
    <tr><td align="left" nowrap>Argus</td><td nowrap>Target points</td><td nowrap>84.2 ± 0.8</td><td nowrap>1.90</td><td nowrap>5.2 %</td><td nowrap>5.2 %</td><td nowrap>4.3 %</td><td nowrap>90.6</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>74.0 ± 2.1</td><td nowrap>1.98</td><td nowrap>5.0 %</td><td nowrap>4.4 %</td><td nowrap>14.4 %</td><td nowrap>85.0</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>86.5 ± 2.0</td><td nowrap>2.74</td><td nowrap>3.0 %</td><td nowrap>4.4 %</td><td nowrap>2.7 %</td><td nowrap>88.8</td></tr>
    <tr><td align="left" nowrap>TransFuser-K1 + Pisco Sour</td><td nowrap>Target points</td><td nowrap>86.9</td><td nowrap>3.11</td><td nowrap>2.7 %</td><td nowrap>3.2 %</td><td nowrap>3.2 %</td><td nowrap>87.7</td></tr>
    <tr><td align="left" nowrap>Argus+</td><td nowrap>Target points</td><td nowrap>87.3</td><td nowrap>2.84</td><td nowrap>4.1 %</td><td nowrap>2.9 %</td><td nowrap>4.3 %</td><td nowrap>91.9</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>76.6 ± 1.5</td><td nowrap>2.08</td><td nowrap>4.7 %</td><td nowrap>4.5 %</td><td nowrap>12.8 %</td><td nowrap>88.3</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>88.1 ± 0.9</td><td nowrap>2.86</td><td nowrap>3.3 %</td><td nowrap>3.9 %</td><td nowrap>2.5 %</td><td nowrap><b>92.1</b></td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>77.4 ± 1.8</td><td nowrap>2.34</td><td nowrap>3.3 %</td><td nowrap>4.8 %</td><td nowrap>11.9 %</td><td nowrap>86.7</td></tr>
    <tr><td nowrap>Target points</td><td nowrap><b>88.3 ± 3.0</b></td><td nowrap>2.88</td><td nowrap><b>2.3 %</b></td><td nowrap>4.8 %</td><td nowrap><b>1.7 %</b></td><td nowrap>90.4</td></tr>
  </tbody>
</table>

<table>
  <thead>
    <tr><th nowrap>AlpaSim nuPlan (val)</th><th nowrap>Navigation Input</th><th nowrap>Score ↑</th><th nowrap>km/incident ↑</th><th nowrap>Offroad ↓</th><th nowrap>Collision ↓</th><th nowrap>Corridor ↓</th><th nowrap>Progress ↑</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>SimScale DiffusionDrive</td><td nowrap>Command</td><td nowrap>83.4</td><td nowrap>0.25</td><td nowrap>7.7 %</td><td nowrap>0.7 %</td><td nowrap>4.9 %</td><td nowrap>81.2</td></tr>
    <tr><td align="left" nowrap>SimScale LTF</td><td nowrap>Command</td><td nowrap>86.3</td><td nowrap>0.32</td><td nowrap>5.7 %</td><td nowrap>1.4 %</td><td nowrap>3.4 %</td><td nowrap>82.6</td></tr>
    <tr><td align="left" nowrap>SimScale GTRS-Dense</td><td nowrap>Command</td><td nowrap>88.5</td><td nowrap>0.35</td><td nowrap>3.7 %</td><td nowrap>0.9 %</td><td nowrap>2.5 %</td><td nowrap>82.9</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>89.5 ± 0.5</td><td nowrap>0.65</td><td nowrap>3.5 %</td><td nowrap>0.8 %</td><td nowrap>1.9 %</td><td nowrap>84.1</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>90.0 ± 1.2</td><td nowrap>0.62</td><td nowrap>3.7 %</td><td nowrap>0.8 %</td><td nowrap>0.6 %</td><td nowrap>83.8</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>89.6 ± 0.3</td><td nowrap>0.63</td><td nowrap>3.8 %</td><td nowrap><b>0.4 %</b></td><td nowrap>1.0 %</td><td nowrap>79.3</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>90.3 ± 0.5</td><td nowrap>0.72</td><td nowrap>3.3 %</td><td nowrap>0.5 %</td><td nowrap>0.8 %</td><td nowrap>79.6</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>90.1 ± 0.5</td><td nowrap>0.70</td><td nowrap>3.3 %</td><td nowrap>0.8 %</td><td nowrap>1.6 %</td><td nowrap>86.2</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>90.3 ± 0.7</td><td nowrap>0.67</td><td nowrap>4.0 %</td><td nowrap>0.6 %</td><td nowrap><b>0.4 %</b></td><td nowrap>87.5</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>89.9 ± 0.3</td><td nowrap>0.65</td><td nowrap>3.7 %</td><td nowrap>0.8 %</td><td nowrap>1.7 %</td><td nowrap>87.8</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>90.4 ± 0.4</td><td nowrap>0.60</td><td nowrap>4.4 %</td><td nowrap>0.6 %</td><td nowrap><b>0.4 %</b></td><td nowrap>88.2</td></tr>
    <tr><td align="left" nowrap>Argus</td><td nowrap>Target points</td><td nowrap>95.9 ± 0.1</td><td nowrap>1.72</td><td nowrap>1.3 %</td><td nowrap>0.6 %</td><td nowrap>1.3 %</td><td nowrap>94.9</td></tr>
    <tr><td align="left" nowrap>Argus+</td><td nowrap>Target points</td><td nowrap><b>96.1</b></td><td nowrap><b>2.00</b></td><td nowrap><b>1.2 %</b></td><td nowrap><b>0.4 %</b></td><td nowrap>1.3 %</td><td nowrap><b>95.0</b></td></tr>
  </tbody>
</table>

Columns:

- **Score:** the AlpaSim score, 0 to 100. A scene scores 0 if it ends in an off-road event, an at-fault collision or an exit from the corridor around the recorded drive. Otherwise it scores its route progress, capped at 80 %.
- **km/incident:** kilometers driven per at-fault incident.
- **Offroad, Collision, Corridor:** the share of scenes that end in that failure.
- **Progress:** the mean progress along the logged drive, 0 to 100.
- **Navigation Input:** target points 40, 60 and 80 m ahead (Target points), the driving command (Command), or none (×).

AlpaSim is pinned to commit [e121e59](https://github.com/NVlabs/alpasim/commit/e121e59141dc391f6c295513d6dadc840a419149).

### Challenge leaderboard

The [AlpaSim E2E Challenge](https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026) leaderboard on the hidden test sets, as of November 2, 2026.

- The rows are the reference entries of the host and of OpenDriveLab, and our submissions.
- The last row of each table is the winner of that track of the 2026 challenge.
- The TransFuser-K1 entry is seed 2. It reads target points along the route the board serves, with `route_memory` and `extrapolate_route` on.
- On November 2, 2026, the Physical AI track had 161 entries from 47 teams, and the nuPlan track 153 entries from 49 teams.

<table>
  <thead>
    <tr><th nowrap>AlpaSim Physical AI (test)</th><th nowrap>Navigation Input</th><th nowrap>Score ↑</th><th nowrap>km/incident ↑</th><th nowrap>Dist. to GT ↓</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>Host: go straight with delay</td><td nowrap>×</td><td nowrap>17.5</td><td nowrap>0.14</td><td nowrap>2.16</td></tr>
    <tr><td align="left" nowrap>Host: Alpamayo 1</td><td nowrap>×</td><td nowrap>56.0</td><td nowrap>0.57</td><td nowrap>2.29</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>63.2</td><td nowrap>0.65</td><td nowrap><b>1.09</b></td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>70.8</td><td nowrap>0.89</td><td nowrap>–</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>73.9</td><td nowrap>0.86</td><td nowrap>–</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>74.2</td><td nowrap>0.84</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>Unofficial (2026 winner)</td><td nowrap>?</td><td nowrap><b>83.2</b></td><td nowrap><b>1.57</b></td><td nowrap>?</td></tr>
  </tbody>
</table>

<table>
  <thead>
    <tr><th nowrap>AlpaSim nuPlan (test)</th><th nowrap>Navigation Input</th><th nowrap>Score ↑</th><th nowrap>km/incident ↑</th><th nowrap>Dist. to GT ↓</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>OpenDriveLab: SimScale LTF</td><td nowrap>Command</td><td nowrap>74.1</td><td nowrap>0.27</td><td nowrap>2.27</td></tr>
    <tr><td align="left" nowrap>OpenDriveLab: SimScale GTRS-Dense</td><td nowrap>Command</td><td nowrap>76.2</td><td nowrap>0.41</td><td nowrap>2.17</td></tr>
    <tr><td align="left" nowrap>OpenDriveLab: SimScale DiffusionDrive</td><td nowrap>Command</td><td nowrap>77.8</td><td nowrap>0.27</td><td nowrap>2.16</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>91.0</td><td nowrap>0.86</td><td nowrap>–</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>92.2</td><td nowrap>0.68</td><td nowrap><b>0.63</b></td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>93.1</td><td nowrap>0.75</td><td nowrap>–</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>94.1</td><td nowrap>0.87</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>SymPhi (2026 winner)</td><td nowrap>?</td><td nowrap><b>97.5</b></td><td nowrap><b>3.55</b></td><td nowrap>?</td></tr>
  </tbody>
</table>

Columns:

- **Score:** the AlpaSim scene score, 0 to 100.
- **km/incident:** kilometers driven per at-fault incident.
- **Dist. to GT:** the mean distance to the recorded trajectory, in m.
- **Navigation Input:** target points along the served route (Target points), the driving command (Command), or none (×).

## References

1. Daniel Dauner, Maximilian Igl, Peter Karkus, Kashyap Chitta, Lan Feng, Yuxiao Chen, Alexander Naumann, Jef Packer, Andreas Geiger, Boris Ivanovic, Marco Pavone. [Pisco Sour: Blending Distillation and Demonstrations for End-to-End Driving](https://arxiv.org/abs/2611.37909). arXiv:2611.37909, 2026.
1. Haochen Tian, Tianyu Li, Haochen Liu, Jiazhi Yang, Yihang Qiu, Guang Li, Junli Wang, Yinfeng Gao, Zhang Zhang, Liang Wang, Hangjun Ye, Tieniu Tan, Long Chen, Hongyang Li. [SimScale: Learning to Drive via Real-World Simulation at Scale](https://arxiv.org/abs/2511.23369). CVPR, 2026.
1. Yuan Yin, Elias Ramzi, Tuan-Hung Vu, Marc Lafon, Yihong Xu, Éloi Zablocki, Alexandre Boulch, Andrei Bursuc, Matthieu Cord. [Argus: From Rasterized-Camera Self-Play to Real-Camera Driving](https://arxiv.org/abs/2611.37876). arXiv:2611.37876, 2026.
