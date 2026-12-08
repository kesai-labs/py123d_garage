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
- [Results](#results)
- [References](#references)

[NavSafe-∞](https://github.com/VAIL-UCLA/NavSafe-infty) [\[1\]](#references) is a closed-loop safety benchmark on reconstructed nuPlan logs ([leaderboard](https://navsafe-vail.github.io/#leaderboard)).

- 280 scenarios: 10 for each of 28 safety event types, in four categories: traffic crashes, crashes with vulnerable road users, traffic violations and traffic incidents.
- 66 scenarios insert actors such as animals, cyclists or debris.
- Each scenario is one 20 s reconstruction (NavSafe v0.2.0). Scores on the first dataset release (revision `v1-4x5s`) are not comparable.
- NavSafe steps the ego and the traffic in Python. NVIDIA's NuRec renderer draws the cameras.

## Setup

You need:

- NVIDIA GPUs and about 0.43 TB of disk for the scenarios.
- Access to the gated dataset: accept its terms on Hugging Face, then `hf auth login`.
- The NuRec renderer image `nvcr.io/nvidia/nre/nre-ga:26.04`: with Docker and an [NGC API key](https://org.ngc.nvidia.com/setup/api-key), or as an enroot `.sqsh` file on Slurm clusters with pyxis.

```bash
lib/navsafe/tools/setup_navsafe.sh
hf download c13752hz/NavSafe --repo-type dataset --local-dir <data dir> \
  --include "full_test/*" --include "asset/*" --include "gait_bank/*"
```

The setup script clones NavSafe at a pinned commit into `lib/navsafe/navsafe`, installs its locked environment, and installs our adapter into it.

## Evaluation

```bash
NAVSAFE_DATA_ROOT=<data dir> NGC_ENV_FILE=<file that sets NGC_API_KEY> scripts/evaluation/navsafe.sh
```

The script drives all 280 scenarios with NavSafe's protocol: semi-reactive traffic, LQR tracking, replanning at 2 Hz, and the episode ends at the first contact.

| Variable          | Default                            | Meaning                                                                                  |
| :---------------- | :--------------------------------- | :--------------------------------------------------------------------------------------- |
| `CHECKPOINT_FILE` | seed 0 of the newest posttrain run | The checkpoint to drive.                                                                 |
| `TARGET_POINTS`   | `0`                                | `1` gives the policy target points on the route of the scenario's nuPlan log.            |
| `GPUS`            | `0`                                | The GPUs to split the scenarios over, for example `0,1,2,3`. Each gets its own renderer. |
| `RUNS_PER_GPU`    | `1`                                | Renderers, each driving one episode at a time, per GPU.                                  |
| `RENDERER_SQSH`   | none                               | Without Docker: the renderer's `.sqsh` file, run once per lane through pyxis.            |
| `EVAL_SEED`       | `0`                                | The policy's seed.                                                                       |
| `OUTPUT_DIR`      | a new directory with a timestamp   | Reuse it to continue an interrupted run.                                                 |

The scores are written to `report.md` in the output directory.

## How the policy drives

- **Route.** NavSafe serves a left, straight or right command and the next point of the logged path, 4 to 5 m ahead. Our policies read neither. By default they drive without target points.
- **Target points.** With `TARGET_POINTS=1`, the policy reads target points on the route of the scenario's full nuPlan log, from the scenario's start to 150 m past its end. `lib/navsafe/tools/export_ego_routes.py` writes these routes from the nuPlan logs into `lib/navsafe/tools/ego_routes.npz`. A target point past the end of a route is left out.
- **Planning.** The policy plans every 0.5 s, and NavSafe tracks the plan 4 s ahead.
- **Camera.** NavSafe renders nuPlan's front camera 40 rows taller than nuPlan's. The adapter cuts it to nuPlan's 1920 x 1080 frame, and the policy reads it as nuPlan's front camera, now and 1 s ago.

## Garage's patch fixes

None. NavSafe runs unchanged at its pinned commit. We only install our adapter, `lib/navsafe/plugin`, into its environment.

Speed only:

- With `RENDERER_SQSH`, `scripts/evaluation/navsafe.sh` starts one renderer per lane for all its scenarios, instead of NavSafe's one Docker renderer per scenario.

## Results

Our rows are the mean over three training seeds. TransFuser-K1 is the released checkpoint [ltf-base-joint32-68M v0.2.0](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-base-joint32-68M/posttrain). It drives without navigation input and replans at 2 Hz. The README has the same table.

Sources of the baselines:

- **Leaderboard baselines:** the [NavSafe-∞ leaderboard](https://navsafe-vail.github.io/#leaderboard), mean over three evaluation seeds. They read NavSafe's driving command.
- **Argus and Argus+:** the Argus paper [\[2\]](#references), mean over three seeds. They read the driving command and the next waypoint. The paper reports only DS and SR.
- **CLoSe-WAM (4B) and CLoSe-WAM (16B):** the CLoSe-WAM paper [\[3\]](#references) on NavSafe v0.1.0, mean over three evaluation seeds. Cosmos 3 world-action models, trained on NAVSIM navtrain, post-trained in simulation reconstructed from the same logs, replanning every 0.5 s. The paper reports no spread.
- **GaussPilot:** the GaussPilot paper [\[4\]](#references), mean and sample standard deviation over three seeds. Trained on NAVSIM navtrain, it reads three front cameras and LiDAR and replans every 0.5 s.

<table>
  <thead>
    <tr><th nowrap>NavSafe-∞</th><th nowrap>Navigation Input</th><th nowrap>DS ↑</th><th nowrap>SR ↑</th><th nowrap>DE</th><th nowrap>Comfort ↑</th><th nowrap>TC ↑</th><th nowrap>VRUC ↑</th><th nowrap>TV ↑</th><th nowrap>TI ↑</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>DiffusionDrive</td><td nowrap>Command</td><td nowrap>44.8 ± 0.8</td><td nowrap>21.0 ± 0.6</td><td nowrap>165.1 ± 1.8</td><td nowrap>97.7 ± 0.6</td><td nowrap>21.3 ± 1.2</td><td nowrap>11.7 ± 1.4</td><td nowrap>23.6 ± 0.0</td><td nowrap>22.2 ± 1.9</td></tr>
    <tr><td align="left" nowrap>DiffusionDrive (BeyondDrive)</td><td nowrap>Command</td><td nowrap>46.6 ± 0.1</td><td nowrap>21.8 ± 0.9</td><td nowrap>172.8 ± 1.3</td><td nowrap>97.2 ± 0.2</td><td nowrap>22.7 ± 1.5</td><td nowrap>10.0 ± 0.0</td><td nowrap>25.2 ± 1.4</td><td nowrap>22.2 ± 1.9</td></tr>
    <tr><td align="left" nowrap>RAP</td><td nowrap>Command</td><td nowrap>47.7 ± 0.7</td><td nowrap>27.3 ± 0.4</td><td nowrap>220.8 ± 3.8</td><td nowrap>48.4 ± 0.6</td><td nowrap>32.3 ± 1.2</td><td nowrap>14.2 ± 6.3</td><td nowrap>28.8 ± 0.5</td><td nowrap>22.2 ± 3.9</td></tr>
    <tr><td align="left" nowrap>MTDrive-SFT</td><td nowrap>Command</td><td nowrap>48.8 ± 0.9</td><td nowrap>31.8 ± 1.4</td><td nowrap>173.8 ± 0.8</td><td nowrap>94.5 ± 1.3</td><td nowrap>30.3 ± 1.2</td><td nowrap>15.0 ± 6.6</td><td nowrap>35.8 ± 1.4</td><td nowrap>44.4 ± 1.9</td></tr>
    <tr><td align="left" nowrap>ReCogDrive-2B-IL</td><td nowrap>Command</td><td nowrap>49.0 ± 1.0</td><td nowrap>28.2 ± 1.4</td><td nowrap>166.9 ± 3.2</td><td nowrap>97.6 ± 0.1</td><td nowrap>30.0 ± 1.0</td><td nowrap>16.7 ± 3.8</td><td nowrap>31.2 ± 0.5</td><td nowrap>26.7 ± 3.3</td></tr>
    <tr><td align="left" nowrap>AutoVLA</td><td nowrap>Command</td><td nowrap>51.1 ± 0.8</td><td nowrap>29.5 ± 2.4</td><td nowrap>186.0 ± 0.6</td><td nowrap>65.4 ± 0.5</td><td nowrap>33.0 ± 2.7</td><td nowrap>15.0 ± 4.3</td><td nowrap>29.7 ± 2.9</td><td nowrap>36.7 ± 8.8</td></tr>
    <tr><td align="left" nowrap>DiffusionDrive (SimScale)</td><td nowrap>Command</td><td nowrap>52.2 ± 2.1</td><td nowrap>35.2 ± 2.4</td><td nowrap>189.7 ± 4.3</td><td nowrap>96.9 ± 0.3</td><td nowrap>38.3 ± 1.2</td><td nowrap>18.3 ± 7.2</td><td nowrap>36.7 ± 5.0</td><td nowrap>42.2 ± 3.9</td></tr>
    <tr><td align="left" nowrap>LTF (SimScale)</td><td nowrap>Command</td><td nowrap>52.7 ± 0.9</td><td nowrap>34.1 ± 0.2</td><td nowrap>192.1 ± 0.9</td><td nowrap>97.4 ± 0.5</td><td nowrap>35.0 ± 1.7</td><td nowrap>17.5 ± 2.5</td><td nowrap>38.5 ± 0.5</td><td nowrap>36.7 ± 0.0</td></tr>
    <tr><td align="left" nowrap>LTF</td><td nowrap>Command</td><td nowrap>53.0 ± 1.9</td><td nowrap>27.7 ± 1.8</td><td nowrap>163.7 ± 0.1</td><td nowrap>97.8 ± 0.2</td><td nowrap>31.7 ± 0.6</td><td nowrap>25.0 ± 7.5</td><td nowrap>28.5 ± 1.9</td><td nowrap>15.6 ± 1.9</td></tr>
    <tr><td align="left" nowrap>ReCogDrive-2B-RL</td><td nowrap>Command</td><td nowrap>53.6 ± 1.4</td><td nowrap>31.0 ± 2.1</td><td nowrap>174.0 ± 1.9</td><td nowrap>85.1 ± 0.5</td><td nowrap>35.3 ± 2.3</td><td nowrap>18.3 ± 6.3</td><td nowrap>32.4 ± 1.4</td><td nowrap>27.8 ± 5.1</td></tr>
    <tr><td align="left" nowrap>MTDrive-mtGRPO</td><td nowrap>Command</td><td nowrap>55.9 ± 0.5</td><td nowrap>40.6 ± 0.9</td><td nowrap>277.6 ± 3.2</td><td nowrap>93.9 ± 0.4</td><td nowrap>40.3 ± 2.9</td><td nowrap>16.7 ± 1.4</td><td nowrap>46.4 ± 0.9</td><td nowrap>52.2 ± 3.9</td></tr>
    <tr><td align="left" nowrap>SimWAM</td><td nowrap>Command</td><td nowrap>57.5 ± 2.7</td><td nowrap>37.5 ± 1.6</td><td nowrap>160.5 ± 1.6</td><td nowrap>97.2 ± 0.3</td><td nowrap>41.3 ± 0.6</td><td nowrap>26.7 ± 7.2</td><td nowrap>40.6 ± 0.5</td><td nowrap>27.8 ± 5.1</td></tr>
    <tr><td align="left" nowrap>DrivoR (SimScale)</td><td nowrap>Command</td><td nowrap>57.7 ± 1.3</td><td nowrap>42.5 ± 0.4</td><td nowrap>176.7 ± 0.9</td><td nowrap>85.9 ± 0.4</td><td nowrap>44.0 ± 1.0</td><td nowrap>17.5 ± 2.5</td><td nowrap>48.2 ± 2.4</td><td nowrap>50.0 ± 0.0</td></tr>
    <tr><td align="left" nowrap>GTRS-Dense-V2-99</td><td nowrap>Command</td><td nowrap>64.3 ± 0.8</td><td nowrap>49.5 ± 1.2</td><td nowrap>163.9 ± 0.9</td><td nowrap>95.9 ± 0.6</td><td nowrap>52.0 ± 1.7</td><td nowrap>40.0 ± 2.5</td><td nowrap>54.2 ± 0.5</td><td nowrap>36.7 ± 0.0</td></tr>
    <tr><td align="left" nowrap>DrivoR</td><td nowrap>Command</td><td nowrap>64.7 ± 1.6</td><td nowrap>50.7 ± 0.7</td><td nowrap>188.0 ± 1.1</td><td nowrap>87.9 ± 1.3</td><td nowrap>58.7 ± 2.5</td><td nowrap>31.7 ± 5.8</td><td nowrap>52.4 ± 2.6</td><td nowrap>43.3 ± 0.0</td></tr>
    <tr><td align="left" nowrap>SparseDriveV2</td><td nowrap>Command</td><td nowrap>65.3 ± 1.7</td><td nowrap>48.8 ± 3.0</td><td nowrap>168.0 ± 1.0</td><td nowrap>93.4 ± 0.4</td><td nowrap>54.0 ± 0.0</td><td nowrap>43.3 ± 8.0</td><td nowrap>48.2 ± 4.2</td><td nowrap>41.1 ± 3.9</td></tr>
    <tr><td align="left" nowrap>CLoSe-WAM (4B)</td><td nowrap>Command</td><td nowrap>71.0</td><td nowrap>55.6</td><td nowrap>188.8</td><td nowrap>90.7</td><td nowrap>59.3</td><td nowrap><b>51.7</b></td><td nowrap>58.5</td><td nowrap>37.8</td></tr>
    <tr><td align="left" nowrap>GaussPilot</td><td nowrap>Command</td><td nowrap>71.9 ± 1.2</td><td nowrap>57.7 ± 1.8</td><td nowrap>203.9 ± 5.3</td><td nowrap>93.5 ± 1.2</td><td nowrap>59.2 ± 3.2</td><td nowrap>50.8 ± 2.9</td><td nowrap>60.0 ± 2.7</td><td nowrap><b>53.3 ± 6.7</b></td></tr>
    <tr><td align="left" nowrap>GTRS-Dense-V2-99 (SimScale)</td><td nowrap>Command</td><td nowrap>73.5 ± 0.8</td><td nowrap>61.8 ± 1.6</td><td nowrap>141.5 ± 1.3</td><td nowrap>87.7 ± 1.7</td><td nowrap>69.3 ± 0.6</td><td nowrap>50.0 ± 2.5</td><td nowrap>64.2 ± 1.9</td><td nowrap>43.3 ± 3.3</td></tr>
    <tr><td align="left" nowrap>CLoSe-WAM (16B)</td><td nowrap>Command</td><td nowrap>75.8</td><td nowrap>60.7</td><td nowrap>190.2</td><td nowrap>94.3</td><td nowrap>65.7</td><td nowrap><b>51.7</b></td><td nowrap>64.2</td><td nowrap>43.3</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>74.4 ± 0.1</td><td nowrap>59.2 ± 1.4</td><td nowrap>186.3 ± 2.4</td><td nowrap>94.1 ± 0.6</td><td nowrap>63.7 ± 4.0</td><td nowrap>43.3 ± 3.8</td><td nowrap>65.5 ± 1.6</td><td nowrap>42.2 ± 5.1</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>76.0 ± 0.8</td><td nowrap>62.9 ± 2.7</td><td nowrap>184.8 ± 1.4</td><td nowrap>95.6 ± 0.4</td><td nowrap>69.7 ± 4.2</td><td nowrap>45.8 ± 3.8</td><td nowrap>67.9 ± 3.7</td><td nowrap>44.4 ± 1.9</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>75.3 ± 1.2</td><td nowrap>59.5 ± 1.8</td><td nowrap>189.4 ± 2.2</td><td nowrap>97.2 ± 1.0</td><td nowrap>66.0 ± 3.6</td><td nowrap>39.2 ± 1.4</td><td nowrap>65.2 ± 3.4</td><td nowrap>44.4 ± 1.9</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>77.1 ± 0.6</td><td nowrap>64.8 ± 0.3</td><td nowrap>189.1 ± 1.7</td><td nowrap>97.2 ± 0.6</td><td nowrap>72.9 ± 3.3</td><td nowrap>41.7 ± 1.4</td><td nowrap>70.7 ± 3.1</td><td nowrap>47.4 ± 3.6</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>77.2 ± 0.8</td><td nowrap>66.0 ± 2.6</td><td nowrap>192.7 ± 3.0</td><td nowrap>97.5 ± 0.2</td><td nowrap>72.7 ± 0.4</td><td nowrap>43.3 ± 1.4</td><td nowrap><b>73.5 ± 5.7</b></td><td nowrap>46.7 ± 6.7</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>78.3 ± 0.8</td><td nowrap>68.7 ± 1.6</td><td nowrap>191.4 ± 2.1</td><td nowrap><b>98.0 ± 0.3</b></td><td nowrap><b>80.7 ± 2.5</b></td><td nowrap>44.2 ± 3.8</td><td nowrap>72.7 ± 2.4</td><td nowrap>46.7 ± 6.7</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>77.4 ± 0.2</td><td nowrap>64.7 ± 2.7</td><td nowrap>192.8 ± 6.4</td><td nowrap>96.9 ± 0.4</td><td nowrap>70.3 ± 5.1</td><td nowrap>45.8 ± 5.8</td><td nowrap>72.0 ± 1.6</td><td nowrap>44.2 ± 7.4</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>78.4 ± 0.8</td><td nowrap>66.9 ± 1.8</td><td nowrap>193.0 ± 2.8</td><td nowrap>96.8 ± 0.7</td><td nowrap>74.3 ± 4.5</td><td nowrap><b>51.7 ± 7.2</b></td><td nowrap>72.6 ± 0.8</td><td nowrap>41.1 ± 5.1</td></tr>
    <tr><td align="left" nowrap>Argus</td><td nowrap>Command</td><td nowrap>78.7</td><td nowrap><b>72.9</b></td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>Argus+</td><td nowrap>Command</td><td nowrap><b>78.9</b></td><td nowrap><b>72.9</b></td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
  </tbody>
</table>

Columns:

- **DS:** the driving score, 0 to 100.
- **SR:** the success rate.
- **DE:** the driving efficiency, the ego's speed relative to the surrounding traffic, in percent.
- **Comfort:** compliance with the acceleration, jerk, yaw-rate and yaw-acceleration bounds.
- **TC, VRUC, TV, TI:** the success rate on traffic crashes, crashes with vulnerable road users, traffic violations and traffic incidents, each the mean over its event types.
- **±:** the sample standard deviation over the three seeds.
- **Navigation Input:** target points on the route of the scenario's nuPlan log (Target points), NavSafe's driving command (Command), or none (×).

NavSafe-∞ is pinned to commit [8f19c4e](https://github.com/VAIL-UCLA/NavSafe-infty/commit/8f19c4e04ebb021976a9a2d5f9c13c7fc1c9b322). The renderer draws the cameras only at the policy's 2 Hz.

## References

1. Yuxin Bao, Hongwei Ruan, Luobin Wang, Seth Z. Zhao, Ziyang Leng, Zihan Zhang, Yu Zeng, Rowan McAllister, Henrik Christensen, Bolei Zhou. [NavSafe-∞: Benchmarking Closed-Loop Driving Safety in Photorealistic Environments](https://arxiv.org/abs/2609.26618). arXiv:2609.26618, 2026.
1. Yuan Yin, Elias Ramzi, Tuan-Hung Vu, Marc Lafon, Yihong Xu, Éloi Zablocki, Alexandre Boulch, Andrei Bursuc, Matthieu Cord. [Argus: From Rasterized-Camera Self-Play to Real-Camera Driving](https://arxiv.org/abs/2611.37876). arXiv:2611.37876, 2026.
1. Fengcheng Yu, Dhruv Parikh, Thang Vu, Maulik Bhatt, Yu Zeng, Junjie Ye, Igor Vasiljevic, Rowan Thomas McAllister, Charles C Ochoa, Yue Wang, Vitor Campagnolo Guizilini. [CLoSe-WAM: Closed-Loop Self-Correction for World-Action Driving Models](https://arxiv.org/abs/2612.05381). arXiv:2612.05381, 2026.
1. Rui Song, Yuhan Zhou, Tianhui Cai, Yuxiao Chen, Maximilian Igl, George Wilfert, Yun Zhang, Wenhao Ding, Boris Ivanovic, Marco Pavone, Jiaqi Ma. [GaussPilot: Querying Gaussian Futures for End-to-End Autonomous Driving](https://arxiv.org/abs/2612.05215). arXiv:2612.05215, 2026.
