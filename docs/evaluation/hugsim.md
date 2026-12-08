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

[HUGSIM](https://github.com/hyzhou404/HUGSIM) [\[1\]](#references) is a closed-loop simulator on 82 scenes of nuScenes, PandaSet, KITTI-360 and Waymo, reconstructed with Gaussian splatting.

- The other traffic is reconstructed vehicles.
- The benchmark has 436 scenarios in four levels of difficulty.
- The main score is the HD-Score.
- We run it through [valeoai/HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage), a maintained fork with fixes to the simulator and its scorer.

## Setup

You need an NVIDIA GPU and the raw [nuScenes](https://www.nuscenes.org), whose HD maps 16 of the nuScenes scenarios read.

```bash
lib/hugsim/tools/setup_hugsim.sh
lib/hugsim/hugsim/.pixi/envs/default/bin/python lib/hugsim/hugsim/prepare_benchmark.py --root <data dir> --from-hf
```

The setup script clones HUGSIM_garage at a pinned commit into `lib/hugsim/hugsim`, applies [our patch](#garages-patch-fixes), and installs pixi, the CUDA 12.8 toolkit and the simulator's environment. `prepare_benchmark.py` downloads the vehicles, scenes and scenarios, about 41 GB.

## Evaluation

```bash
HUGSIM_DATA=<data dir> NUSCENES_RAW=<nuscenes dir> scripts/evaluation/hugsim.sh
```

| Variable          | Default                            | Meaning                                                                                                      |
| :---------------- | :--------------------------------- | :----------------------------------------------------------------------------------------------------------- |
| `CHECKPOINT_FILE` | seed 0 of the newest posttrain run | The checkpoint to drive.                                                                                     |
| `LIMIT`           | `1`                                | Scenarios per dataset. `0` drives all of them.                                                               |
| `SET`             | `official436`                      | `prechallenge345` drives the 345 scenarios of the pre-challenge release, which older papers report.          |
| `TARGET_POINTS`   | `0`                                | `1` gives the policy target points on the recorded drive. This is our own setting, not one of the benchmark. |
| `GPUS`            | `0`                                | The GPUs to spread the scenarios over, for example `0,1,2,3`.                                                |
| `RUNS_PER_GPU`    | `1`                                | Episodes per GPU.                                                                                            |
| `OUTPUT_DIR`      | a new directory with a timestamp   | Reuse it to continue an interrupted run.                                                                     |

The scores are printed at the end and written to `summary.json` in the output directory. Most published HUGSIM numbers predate HUGSIM_garage's fixes. To compare with them, pass `--before_fixes` to the script.

## How the policy drives

- **Route.** HUGSIM serves no route, only a left, straight or right command. Our policies read no command. By default they drive without target points, as most published baselines do.
- **Target points.** With `TARGET_POINTS=1`, the policy reads target points on the drive the scene was recorded on, the path that route completion is scored against. A target point past the end of that drive is left out.
- **Planning.** The policy plans every 0.5 s. Between plans, the simulator's 0.25 s steps follow the stored plan. HUGSIM scores the plan 4 s ahead.
- **Camera.** HUGSIM renders one camera rig on every dataset. The script adds nuPlan's front camera to it, at its mount on nuPlan's car (`lib/hugsim/tools/nuplan_camera.yaml`). The policy reads it as nuPlan's front camera, now and 1 s ago.

## Garage's patch fixes

Fixes to what the policy reads:

- `lib/hugsim/tools/nuplan_camera.yaml`: adds nuPlan's front camera to the camera rig of every dataset. HUGSIM renders it without a lens, so our agent warps the image to the lens the policy trained on.

Speed only:

- `lib/hugsim/tools/render_request.patch`: renders only the cameras the policy reads, only on the steps it reads them, at a smaller size, and waits less between episode starts on one GPU. Each setting is off by default; `scripts/evaluation/hugsim.sh` turns them on. `FULL_RENDER=1` turns the render settings off again.
- `scripts/evaluation/hugsim.sh` keeps one policy process per episode slot loaded across episodes. `AGENT_SERVERS=0` starts one per episode instead.

Build only:

- The setup script builds simple-knn with `-include cfloat`, because CUDA 12.8's headers no longer include it.

## Results

Our rows are the mean over three training seeds. TransFuser-K1 is the released checkpoint [ltf-base-joint32-68M v0.2.0](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-base-joint32-68M/posttrain). It drives without navigation input and replans at 2 Hz. The README has the same tables.

### Pre-challenge set

The 345 pre-challenge scenarios, with the protocol of the DrivoR paper (`SET=prechallenge345 --before_fixes`).

Sources of the baselines:

- **VAD, LTF, UniAD and DrivoR:** the DrivoR paper [\[2\]](#references), rerun with corrected HUGSIM code.
- **DrivoR-Scale, GigaPixel, DriveZero and DriveZero-Scale:** the DriveZero paper [\[3\]](#references).
- **GTRS-Dense and ZTRS:** version 2 of the ZTRS paper [\[4\]](#references).
- **TerraTransfer++:** the TerraTransfer++ paper [\[5\]](#references), which reports only the average HD-Score. It scores a braking stand-in plan instead of its own plan, and trains on frames rendered from the evaluation scenes.
- **Argus:** the Argus paper [\[6\]](#references), which reports no route completion here. It reads waypoints 40, 80 and 120 m ahead on the recorded drive.
- **TransFuser-K1 + Pisco Sour:** the Pisco Sour paper [\[7\]](#references). A TransFuser of our recipe, post-trained on AlpaSim's NuRec scenes and on 12,134 nuPlan training scenes rendered with MTGS. The paper reports only the average route completion and does not state the navigation input; we list none (×).

<table>
  <thead>
    <tr><th rowspan="2" nowrap>HUGSIM (pre-challenge 345)</th><th rowspan="2" nowrap>Navigation Input</th><th colspan="5" nowrap>HD-Score ↑</th><th colspan="5" nowrap>RC ↑</th></tr>
    <tr><th nowrap>Avg.</th><th nowrap>E</th><th nowrap>M</th><th nowrap>H</th><th nowrap>X</th><th nowrap>Avg.</th><th nowrap>E</th><th nowrap>M</th><th nowrap>H</th><th nowrap>X</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>VAD</td><td nowrap>Command</td><td nowrap>13.4</td><td nowrap>36.3</td><td nowrap>9.5</td><td nowrap>8.0</td><td nowrap>11.5</td><td nowrap>31.4</td><td nowrap>51.3</td><td nowrap>31.1</td><td nowrap>25.3</td><td nowrap>26.5</td></tr>
    <tr><td align="left" nowrap>LTF</td><td nowrap>×</td><td nowrap>23.7</td><td nowrap>58.9</td><td nowrap>18.0</td><td nowrap>9.8</td><td nowrap>25.9</td><td nowrap>38.9</td><td nowrap>67.8</td><td nowrap>35.1</td><td nowrap>26.2</td><td nowrap>40.5</td></tr>
    <tr><td align="left" nowrap>GTRS-Dense</td><td nowrap>Command</td><td nowrap>28.2</td><td nowrap>57.8</td><td nowrap>35.2</td><td nowrap>16.2</td><td nowrap>5.8</td><td nowrap>34.5</td><td nowrap>62.0</td><td nowrap>40.5</td><td nowrap>23.9</td><td nowrap>13.7</td></tr>
    <tr><td align="left" nowrap>UniAD</td><td nowrap>Command</td><td nowrap>32.7</td><td nowrap>64.9</td><td nowrap>45.8</td><td nowrap>20.6</td><td nowrap>6.6</td><td nowrap>45.9</td><td nowrap>78.4</td><td nowrap>60.5</td><td nowrap>33.6</td><td nowrap>17.8</td></tr>
    <tr><td align="left" nowrap>ZTRS</td><td nowrap>Command</td><td nowrap>32.9</td><td nowrap>66.9</td><td nowrap>37.9</td><td nowrap>21.1</td><td nowrap>9.8</td><td nowrap>42.0</td><td nowrap>74.8</td><td nowrap>46.1</td><td nowrap>31.6</td><td nowrap>20.0</td></tr>
    <tr><td align="left" nowrap>DrivoR</td><td nowrap>×</td><td nowrap>35.7</td><td nowrap>73.3</td><td nowrap>34.6</td><td nowrap>18.8</td><td nowrap>32.5</td><td nowrap>49.8</td><td nowrap>80.9</td><td nowrap>50.5</td><td nowrap>33.8</td><td nowrap><b>47.1</b></td></tr>
    <tr><td align="left" nowrap>DrivoR-Scale</td><td nowrap>×</td><td nowrap>38.1</td><td nowrap>64.8</td><td nowrap>50.3</td><td nowrap>16.8</td><td nowrap>25.8</td><td nowrap>46.4</td><td nowrap>70.4</td><td nowrap>54.4</td><td nowrap>28.2</td><td nowrap>39.2</td></tr>
    <tr><td align="left" nowrap>GigaPixel</td><td nowrap>Command</td><td nowrap>38.5</td><td nowrap>67.4</td><td nowrap>51.9</td><td nowrap>19.1</td><td nowrap>21.6</td><td nowrap>50.1</td><td nowrap>78.6</td><td nowrap>60.7</td><td nowrap>32.7</td><td nowrap>35.4</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>35.9 ± 2.8</td><td nowrap>70.5</td><td nowrap>53.8</td><td nowrap>18.6</td><td nowrap>6.5</td><td nowrap>43.7</td><td nowrap>75.9</td><td nowrap>60.5</td><td nowrap>27.4</td><td nowrap>16.4</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>38.8 ± 2.4</td><td nowrap>76.1</td><td nowrap>58.4</td><td nowrap>20.6</td><td nowrap>6.5</td><td nowrap>46.8</td><td nowrap>81.5</td><td nowrap>65.3</td><td nowrap>29.4</td><td nowrap>16.4</td></tr>
    <tr><td align="left" nowrap>DriveZero</td><td nowrap>Command</td><td nowrap>39.4</td><td nowrap>78.5</td><td nowrap>47.2</td><td nowrap>16.0</td><td nowrap>28.7</td><td nowrap>53.9</td><td nowrap>85.5</td><td nowrap>63.7</td><td nowrap>31.7</td><td nowrap>43.3</td></tr>
    <tr><td align="left" nowrap>TransFuser-K1 + Pisco Sour</td><td nowrap>×</td><td nowrap>40.4</td><td nowrap>77.1</td><td nowrap>46.7</td><td nowrap>28.6</td><td nowrap>21.8</td><td nowrap>53.4</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>40.0 ± 0.8</td><td nowrap>72.2</td><td nowrap>50.1</td><td nowrap>22.9</td><td nowrap>23.6</td><td nowrap>51.5</td><td nowrap>81.1</td><td nowrap>61.9</td><td nowrap>35.2</td><td nowrap>35.1</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>42.5 ± 2.0</td><td nowrap>79.6</td><td nowrap>53.1</td><td nowrap>24.0</td><td nowrap>24.1</td><td nowrap>54.6</td><td nowrap>89.0</td><td nowrap>65.7</td><td nowrap>36.9</td><td nowrap>36.0</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>41.6 ± 2.9</td><td nowrap>74.9</td><td nowrap>55.3</td><td nowrap>21.0</td><td nowrap>22.9</td><td nowrap>51.8</td><td nowrap>81.3</td><td nowrap>65.2</td><td nowrap>32.8</td><td nowrap>34.1</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>44.4 ± 2.7</td><td nowrap>80.7</td><td nowrap>58.4</td><td nowrap>23.1</td><td nowrap>24.2</td><td nowrap>55.5</td><td nowrap>88.0</td><td nowrap><b>69.5</b></td><td nowrap>35.7</td><td nowrap>35.9</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>41.3 ± 1.5</td><td nowrap>75.3</td><td nowrap>51.3</td><td nowrap>24.2</td><td nowrap>24.1</td><td nowrap>52.5</td><td nowrap>82.3</td><td nowrap>62.9</td><td nowrap>36.3</td><td nowrap>35.9</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>44.7 ± 1.1</td><td nowrap>81.6</td><td nowrap>56.3</td><td nowrap>25.0</td><td nowrap>26.0</td><td nowrap><b>56.4</b></td><td nowrap><b>89.3</b></td><td nowrap>68.7</td><td nowrap><b>37.5</b></td><td nowrap>38.4</td></tr>
    <tr><td align="left" nowrap>DriveZero-Scale</td><td nowrap>Command</td><td nowrap>46.6</td><td nowrap><b>81.9</b></td><td nowrap>60.5</td><td nowrap>24.7</td><td nowrap>27.6</td><td nowrap>54.5</td><td nowrap>87.5</td><td nowrap>64.9</td><td nowrap>34.6</td><td nowrap>39.8</td></tr>
    <tr><td align="left" nowrap>TerraTransfer++</td><td nowrap>Goal</td><td nowrap>51.8</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>Argus</td><td nowrap>Route</td><td nowrap><b>54.1</b></td><td nowrap>80.4</td><td nowrap><b>65.1</b></td><td nowrap><b>37.9</b></td><td nowrap><b>38.9</b></td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
  </tbody>
</table>

### Current set

The 436 scenarios of the current release, with HUGSIM_garage's fixes on (`LIMIT=0`).

Sources of the baselines:

- **VAD, VaVAM-B, LTF, GTRS-Aug, UniAD, DrivoR, GTRS-Dense, LTFv6, ZTRS, TOAD, Argus and Argus+:** the Argus paper [\[6\]](#references), which runs the released checkpoints in HUGSIM's default setting. It reports no route completion, and Argus+ only as the average. The two ECO rows are its own implementation of ECO. UniAD, VAD, VaVAM-B and LTFv6 read the driving command; the other baselines get the straight command at every step.
- **TerraTransfer++:** the TerraTransfer++ paper [\[5\]](#references), with the braking stand-in plan and the training frames described above.

<table>
  <thead>
    <tr><th rowspan="2" nowrap>HUGSIM (official 436)</th><th rowspan="2" nowrap>Navigation Input</th><th colspan="5" nowrap>HD-Score ↑</th><th colspan="5" nowrap>RC ↑</th></tr>
    <tr><th nowrap>Avg.</th><th nowrap>E</th><th nowrap>M</th><th nowrap>H</th><th nowrap>X</th><th nowrap>Avg.</th><th nowrap>E</th><th nowrap>M</th><th nowrap>H</th><th nowrap>X</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>VAD</td><td nowrap>Command</td><td nowrap>12.4</td><td nowrap>34.8</td><td nowrap>7.9</td><td nowrap>7.2</td><td nowrap>6.5</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>VaVAM-B</td><td nowrap>Command</td><td nowrap>13.4</td><td nowrap>26.8</td><td nowrap>16.0</td><td nowrap>7.5</td><td nowrap>4.4</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>LTF</td><td nowrap>×</td><td nowrap>20.9</td><td nowrap>55.0</td><td nowrap>15.9</td><td nowrap>9.6</td><td nowrap>12.8</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>VaVAM-B + ECO</td><td nowrap>Command</td><td nowrap>25.2</td><td nowrap>45.4</td><td nowrap>29.4</td><td nowrap>17.0</td><td nowrap>10.7</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>GTRS-Aug</td><td nowrap>×</td><td nowrap>28.9</td><td nowrap>74.8</td><td nowrap>24.8</td><td nowrap>12.6</td><td nowrap>14.7</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>UniAD</td><td nowrap>Command</td><td nowrap>29.8</td><td nowrap>59.2</td><td nowrap>36.5</td><td nowrap>18.9</td><td nowrap>6.7</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>DrivoR + ECO</td><td nowrap>×</td><td nowrap>32.9</td><td nowrap>77.0</td><td nowrap>32.7</td><td nowrap>14.4</td><td nowrap>16.1</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>DrivoR</td><td nowrap>×</td><td nowrap>33.5</td><td nowrap>76.1</td><td nowrap>33.3</td><td nowrap>16.2</td><td nowrap>16.7</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>GTRS-Dense</td><td nowrap>×</td><td nowrap>34.4</td><td nowrap>75.6</td><td nowrap>37.6</td><td nowrap>18.3</td><td nowrap>12.5</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>LTFv6</td><td nowrap>Command</td><td nowrap>34.9</td><td nowrap>74.4</td><td nowrap>44.9</td><td nowrap>16.9</td><td nowrap>5.8</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>ZTRS</td><td nowrap>×</td><td nowrap>34.9</td><td nowrap>77.4</td><td nowrap>35.0</td><td nowrap>21.4</td><td nowrap>14.3</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>TOAD</td><td nowrap>×</td><td nowrap>36.1</td><td nowrap>75.9</td><td nowrap>41.1</td><td nowrap>16.9</td><td nowrap>15.3</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>34.5 ± 3.2</td><td nowrap>66.6</td><td nowrap>46.3</td><td nowrap>19.6</td><td nowrap>5.5</td><td nowrap>40.8</td><td nowrap>72.2</td><td nowrap>52.7</td><td nowrap>26.4</td><td nowrap>11.9</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>37.2 ± 3.5</td><td nowrap>73.6</td><td nowrap>49.7</td><td nowrap>20.8</td><td nowrap>5.4</td><td nowrap>43.5</td><td nowrap>78.6</td><td nowrap>56.2</td><td nowrap>27.6</td><td nowrap>11.9</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>38.2 ± 0.6</td><td nowrap>76.0</td><td nowrap>46.5</td><td nowrap>20.4</td><td nowrap>12.9</td><td nowrap>47.7</td><td nowrap>83.4</td><td nowrap>56.4</td><td nowrap>30.7</td><td nowrap>22.4</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>40.6 ± 0.9</td><td nowrap>81.8</td><td nowrap>48.7</td><td nowrap>22.2</td><td nowrap>13.4</td><td nowrap>50.5</td><td nowrap>89.6</td><td nowrap>59.3</td><td nowrap>33.0</td><td nowrap>23.3</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>39.4 ± 1.9</td><td nowrap>78.9</td><td nowrap>48.3</td><td nowrap>21.9</td><td nowrap>11.7</td><td nowrap>49.4</td><td nowrap>85.0</td><td nowrap>59.3</td><td nowrap>32.7</td><td nowrap>22.1</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>42.6 ± 1.7</td><td nowrap>84.6</td><td nowrap>53.1</td><td nowrap>23.4</td><td nowrap>12.1</td><td nowrap>53.0</td><td nowrap><b>91.3</b></td><td nowrap>64.5</td><td nowrap>34.7</td><td nowrap>22.8</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>41.3 ± 2.8</td><td nowrap>78.7</td><td nowrap>52.3</td><td nowrap>22.3</td><td nowrap>13.3</td><td nowrap>49.9</td><td nowrap>84.3</td><td nowrap>61.2</td><td nowrap>32.3</td><td nowrap>22.6</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>43.3 ± 3.0</td><td nowrap>84.4</td><td nowrap>54.2</td><td nowrap>22.6</td><td nowrap>14.0</td><td nowrap>52.5</td><td nowrap>90.9</td><td nowrap>63.9</td><td nowrap>33.0</td><td nowrap><b>23.6</b></td></tr>
    <tr><td align="left" nowrap>Argus+</td><td nowrap>Route</td><td nowrap>52.2</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>TerraTransfer++</td><td nowrap>Goal</td><td nowrap>52.8</td><td nowrap>79.2</td><td nowrap><b>70.9</b></td><td nowrap><b>43.5</b></td><td nowrap>13.7</td><td nowrap><b>57.6</b></td><td nowrap>84.1</td><td nowrap><b>75.4</b></td><td nowrap><b>49.3</b></td><td nowrap>17.8</td></tr>
    <tr><td align="left" nowrap>Argus</td><td nowrap>Route</td><td nowrap><b>53.6</b></td><td nowrap><b>85.7</b></td><td nowrap>65.8</td><td nowrap>36.6</td><td nowrap><b>25.7</b></td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
  </tbody>
</table>

Columns:

- **HD-Score:** HUGSIM's score of the planned trajectories times route completion, 0 to 100.
- **RC:** route completion, 0 to 100.
- **E, M, H, X:** easy, medium, hard and extreme scenarios; **Avg.** is the mean over all scenarios.
- **Navigation Input:** target points 40, 60 and 80 m ahead (Target points), HUGSIM's driving command, a goal point, waypoints on the recorded drive (Route), or none (×).
- **±:** the standard deviation over our three seeds, for our average HD-Score only.

HUGSIM_garage is pinned to commit [c18814c](https://github.com/valeoai/HUGSIM_garage/commit/c18814c0ef2b1cfdeabe33506a5d345cfbb83cbc).

## References

1. Hongyu Zhou, Longzhong Lin, Jiabao Wang, Yichong Lu, Dongfeng Bai, Bingbing Liu, Yue Wang, Andreas Geiger, Yiyi Liao. [HUGSIM: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving](https://arxiv.org/abs/2412.01718). arXiv:2412.01718, 2024.
1. Ellington Kirby, Alexandre Boulch, Yihong Xu, Yuan Yin, Gilles Puy, Éloi Zablocki, Andrei Bursuc, Spyros Gidaris, Renaud Marlet, Florent Bartoccioni, Anh-Quan Cao, Nermin Samet, Tuan-Hung Vu, Matthieu Cord. [Driving on Registers](https://arxiv.org/abs/2601.05083). arXiv:2601.05083, 2026.
1. Hao He, Chengcheng Hu, Zirun Su, Heng Zhang, Haisong Liu, Jinke Li, Haochen Tian, Zhenwei Shen, Hongyang Li, Zhichao Li, Yunchen Yang, Bochao Huang, Siyu Zhang, Kuangye Chen, Xiongjie Zhang, Wentao Dai, Hengchen Dai, Siyuan Liu, Zehao Huang, Naiyan Wang. [DriveZero: End-to-End Driving Beyond Human Demonstrations](https://arxiv.org/abs/2609.06055). arXiv:2609.06055, 2026.
1. Zhenxin Li, Nadine Chang, Wenhao Yao, Xinglong Sun, Zi Wang, Maying Shen, Jingde Chen, Jingyu Song, Kailin Li, Zuxuan Wu, Shiyi Lan, Jose M. Alvarez. [Zero-Human Demonstration End-to-end Autonomous Driving with Trajectory Scorer](https://arxiv.org/abs/2510.24108). arXiv:2510.24108, 2025.
1. Zikang Xiong, Weixin Li, Zhouchonghao Wu, Akshay Rangesh, Saarth Bonde, Grantland Hall, Chen Tang, Yihan Hu, Wei Zhan. [TerraTransfer++: Demonstration-Free End-to-End Planner](https://arxiv.org/abs/2610.30319). arXiv:2610.30319, 2026.
1. Yuan Yin, Elias Ramzi, Tuan-Hung Vu, Marc Lafon, Yihong Xu, Éloi Zablocki, Alexandre Boulch, Andrei Bursuc, Matthieu Cord. [Argus: From Rasterized-Camera Self-Play to Real-Camera Driving](https://arxiv.org/abs/2611.37876). arXiv:2611.37876, 2026.
1. Daniel Dauner, Maximilian Igl, Peter Karkus, Kashyap Chitta, Lan Feng, Yuxiao Chen, Alexander Naumann, Jef Packer, Andreas Geiger, Boris Ivanovic, Marco Pavone. [Pisco Sour: Blending Distillation and Demonstrations for End-to-End Driving](https://arxiv.org/abs/2611.37909). arXiv:2611.37909, 2026.
