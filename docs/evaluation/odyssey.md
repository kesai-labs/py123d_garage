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

[Odyssey](https://github.com/SNU-ADR/Odyssey) [\[1\]](#references) is a closed-loop benchmark on 100 nuPlan logs of 100 s each, reconstructed with Gaussian splatting and cleaned up by NVIDIA's Fixer image restorer.

- Each scene runs twice: with the logged traffic and with reactive traffic.
- The main score is RouteDS.
- The scores are not comparable to the nuPlan track of AlpaSim.

## Setup

You need micromamba or conda, an NVIDIA GPU, the nuPlan maps v1.1, and a Hugging Face account that accepted the terms of [ADRLAB/odyssey-scenes](https://huggingface.co/datasets/ADRLAB/odyssey-scenes).

```bash
lib/odyssey/tools/setup_odyssey.sh
hf download ADRLAB/odyssey-scenes --repo-type dataset --local-dir <scenes dir>
```

The setup script clones Odyssey at a pinned commit into `lib/odyssey/odyssey`, applies [our patches](#garages-patch-fixes), and installs the simulator and the Fixer into `lib/odyssey/runtime`, about 25 GB. The scenes take another 217 GB.

## Evaluation

```bash
ODYSSEY_SCENES_ROOT=<scenes dir> NUPLAN_MAPS_ROOT=<nuplan maps dir> scripts/evaluation/odyssey.sh
```

| Variable          | Default                            | Meaning                                                      |
| :---------------- | :--------------------------------- | :----------------------------------------------------------- |
| `CHECKPOINT_FILE` | seed 0 of the newest posttrain run | The checkpoint to drive.                                     |
| `SCENES`          | `debug`, 3 scenes                  | `mini` drives 30 scenes, `all` all 100.                      |
| `TARGET_POINTS`   | `1`                                | `0` drives without target points, the × rows of the results. |
| `GPUS`            | `0`                                | The GPUs to spread the scenes over, for example `0,1,2,3`.   |
| `RUNS_PER_GPU`    | `1`                                | Simulations per GPU. Each needs 15 to 25 GB.                 |
| `OUTPUT_DIR`      | a new directory with a timestamp   | Reuse it to continue an interrupted run.                     |

The full benchmark takes about 50 GPU-hours. The results are printed at the end and written to `summary.csv` in the output directory.

## How the policy drives

- **Route.** Odyssey serves a route from a standard-definition (SD) map: a line along the road, not along a lane. The policy reads target points 40, 60 and 80 m ahead on that line.
- **Planning.** The policy plans every 0.5 s. Between plans, the simulator's 10 Hz steps follow the stored plan.
- **Cameras.** The policy reads the front camera now and 1 s ago, as `src/py123d_garage/evaluation/odyssey/configs/garage_transfuser.yaml` declares. A checkpoint that reads other cameras needs its own agent config.

## Garage's patch fixes

The setup script applies these patches from `lib/odyssey/tools` to Odyssey.

Fixes to what the policy reads:

- `render_lens.patch`: renders each camera with the lens of the scene's nuPlan camera. Odyssey always rendered an undistorted pinhole camera, which a policy trained on nuPlan never saw.
- `rear_axle_velocity.patch`: gives the policy the ego velocity at the rear axle, where Odyssey already gives the pose and the acceleration. Odyssey gave it at the center of the car.

Speed only:

- `render_request.patch`: renders only the cameras the policy reads, on the steps it reads them, at the size it needs.
- `eager_workers.patch`: starts the Fixer and the policy while the scene loads, not on their first use.
- `fixer_pool.patch`: keeps one Fixer loaded per simulation slot across all scenes.

`scripts/evaluation/odyssey.sh` also sets `OPENBLAS_CORETYPE=Haswell`. On Sapphire Rapids CPUs, the simulator's OpenBLAS computes wrong results, and the controller then commands accelerations of thousands of m/s².

## Results

Our rows are the mean over three training seeds. TransFuser-K1 is the released checkpoint [ltf-base-joint32-68M v0.2.0](https://huggingface.co/kesai-labs/FlexFuser/tree/main/v0.2.0/ltf-base-joint32-68M/posttrain). It reads target points on Odyssey's SD route and replans at 2 Hz. The README has the same table.

Sources of the baselines:

- **LTF, ReCogDrive, DiffusionDrive, DrivoR and SafeDrive:** the published results of the Odyssey repository, with and without SD-route guidance.
- **Argus and Argus+:** the Argus paper [\[2\]](#references), with goals along Odyssey's route. The paper reports only RouteDS.
- **TransFuser-K1 + Pisco Sour:** the Pisco Sour paper [\[3\]](#references). A TransFuser of our recipe, post-trained on AlpaSim's NuRec scenes and on 12,134 nuPlan training scenes rendered with MTGS, none of them in Odyssey. It reads target points along the route. The paper reports RouteDS, SDC and comfort.
- **NaviDrive:** the NaviDrive paper [\[4\]](#references), by the authors of Odyssey. Trained on navtrain and on navigation data with counterfactual routes, with SD-route guidance. The paper reports RouteDS, SDC, PLCA and PLCS.

<table>
  <thead>
    <tr><th rowspan="2" nowrap>Odyssey</th><th rowspan="2" nowrap>SD route</th><th colspan="6" nowrap>Non-reactive</th><th colspan="6" nowrap>Reactive</th></tr>
    <tr><th nowrap>RouteDS ↑</th><th nowrap>SDC ↑</th><th nowrap>PLCA ↑</th><th nowrap>PLCS ↑</th><th nowrap>Eff.</th><th nowrap>Comf. ↑</th><th nowrap>RouteDS ↑</th><th nowrap>SDC ↑</th><th nowrap>PLCA ↑</th><th nowrap>PLCS ↑</th><th nowrap>Eff.</th><th nowrap>Comf. ↑</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" rowspan="2" nowrap>LTF</td><td nowrap>×</td><td nowrap>16.2</td><td nowrap>51</td><td nowrap>66.0</td><td nowrap>50.3</td><td nowrap>63.9</td><td nowrap><b>100</b></td><td nowrap>16.3</td><td nowrap>54</td><td nowrap>63.5</td><td nowrap>49.1</td><td nowrap>76.1</td><td nowrap>99</td></tr>
    <tr><td nowrap>✓</td><td nowrap>20.1</td><td nowrap>95</td><td nowrap>57.1</td><td nowrap>56.1</td><td nowrap>68.2</td><td nowrap>96</td><td nowrap>23.0</td><td nowrap>93</td><td nowrap>53.6</td><td nowrap>52.6</td><td nowrap>78.0</td><td nowrap>93</td></tr>
    <tr><td align="left" rowspan="2" nowrap>ReCogDrive (VLA)</td><td nowrap>×</td><td nowrap>15.4</td><td nowrap>71</td><td nowrap>75.7</td><td nowrap>59.0</td><td nowrap>76.9</td><td nowrap><b>100</b></td><td nowrap>20.3</td><td nowrap>62</td><td nowrap>77.1</td><td nowrap>58.7</td><td nowrap>93.7</td><td nowrap>99</td></tr>
    <tr><td nowrap>✓</td><td nowrap>21.5</td><td nowrap>83</td><td nowrap>74.4</td><td nowrap>55.8</td><td nowrap>59.3</td><td nowrap>98</td><td nowrap>26.3</td><td nowrap>84</td><td nowrap>75.6</td><td nowrap>56.7</td><td nowrap>75.5</td><td nowrap>98</td></tr>
    <tr><td align="left" rowspan="2" nowrap>DiffusionDrive</td><td nowrap>×</td><td nowrap>25.6</td><td nowrap>59</td><td nowrap>78.8</td><td nowrap>63.7</td><td nowrap>61.4</td><td nowrap><b>100</b></td><td nowrap>24.2</td><td nowrap>59</td><td nowrap>77.0</td><td nowrap>63.1</td><td nowrap>75.7</td><td nowrap><b>100</b></td></tr>
    <tr><td nowrap>✓</td><td nowrap>35.9</td><td nowrap><b>100</b></td><td nowrap>82.0</td><td nowrap>80.5</td><td nowrap>63.4</td><td nowrap>99</td><td nowrap>41.0</td><td nowrap><b>100</b></td><td nowrap>81.2</td><td nowrap>80.2</td><td nowrap>71.5</td><td nowrap>99</td></tr>
    <tr><td align="left" rowspan="2" nowrap>DrivoR</td><td nowrap>×</td><td nowrap>20.6</td><td nowrap>50</td><td nowrap>75.5</td><td nowrap>62.8</td><td nowrap>104.7</td><td nowrap>44</td><td nowrap>25.5</td><td nowrap>53</td><td nowrap>76.6</td><td nowrap>62.8</td><td nowrap>133.4</td><td nowrap>47</td></tr>
    <tr><td nowrap>✓</td><td nowrap>36.5</td><td nowrap>90</td><td nowrap>72.8</td><td nowrap>66.0</td><td nowrap>84.5</td><td nowrap>60</td><td nowrap>41.4</td><td nowrap>89</td><td nowrap>71.8</td><td nowrap>66.0</td><td nowrap>107.4</td><td nowrap>64</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>40.8 ± 0.4</td><td nowrap>66</td><td nowrap>91.2</td><td nowrap>67.8</td><td nowrap>79.9</td><td nowrap>70</td><td nowrap>39.7 ± 1.6</td><td nowrap>63</td><td nowrap>91.2</td><td nowrap>67.3</td><td nowrap>96.7</td><td nowrap>81</td></tr>
    <tr><td nowrap>✓</td><td nowrap>43.3 ± 3.5</td><td nowrap>87</td><td nowrap>83.7</td><td nowrap>67.5</td><td nowrap>78.0</td><td nowrap>67</td><td nowrap>43.3 ± 3.6</td><td nowrap>86</td><td nowrap>84.3</td><td nowrap>67.8</td><td nowrap>87.4</td><td nowrap>71</td></tr>
    <tr><td align="left" rowspan="2" nowrap>SafeDrive</td><td nowrap>×</td><td nowrap>27.5</td><td nowrap>41</td><td nowrap>79.3</td><td nowrap>63.7</td><td nowrap>69.4</td><td nowrap>47</td><td nowrap>30.4</td><td nowrap>45</td><td nowrap>78.8</td><td nowrap>62.8</td><td nowrap>86.3</td><td nowrap>40</td></tr>
    <tr><td nowrap>✓</td><td nowrap>44.4</td><td nowrap>82</td><td nowrap>75.0</td><td nowrap>69.8</td><td nowrap>68.3</td><td nowrap>44</td><td nowrap>48.9</td><td nowrap>79</td><td nowrap>73.8</td><td nowrap>69.5</td><td nowrap>81.3</td><td nowrap>49</td></tr>
    <tr><td align="left" nowrap>Argus</td><td nowrap>✓</td><td nowrap>48.8</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>47.2</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>Argus+</td><td nowrap>✓</td><td nowrap>49.0</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>53.4</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>39.0 ± 2.1</td><td nowrap>57</td><td nowrap>88.1</td><td nowrap>71.9</td><td nowrap>93.0</td><td nowrap>93</td><td nowrap>42.1 ± 1.6</td><td nowrap>57</td><td nowrap>86.9</td><td nowrap>69.6</td><td nowrap>107.3</td><td nowrap>93</td></tr>
    <tr><td nowrap>✓</td><td nowrap>54.7 ± 0.8</td><td nowrap>83</td><td nowrap>84.7</td><td nowrap>80.1</td><td nowrap>92.6</td><td nowrap>94</td><td nowrap>59.3 ± 4.7</td><td nowrap>85</td><td nowrap>83.9</td><td nowrap>77.4</td><td nowrap>108.3</td><td nowrap>95</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>40.1 ± 1.2</td><td nowrap>57</td><td nowrap>89.6</td><td nowrap>74.3</td><td nowrap>92.4</td><td nowrap>94</td><td nowrap>43.0 ± 3.0</td><td nowrap>58</td><td nowrap>88.7</td><td nowrap>72.0</td><td nowrap>106.4</td><td nowrap>92</td></tr>
    <tr><td nowrap>✓</td><td nowrap>56.5 ± 4.3</td><td nowrap>86</td><td nowrap>84.9</td><td nowrap>79.9</td><td nowrap>92.1</td><td nowrap>94</td><td nowrap>59.0 ± 4.2</td><td nowrap>85</td><td nowrap>83.9</td><td nowrap>77.7</td><td nowrap>106.0</td><td nowrap>95</td></tr>
    <tr><td align="left" nowrap>TransFuser-K1 + Pisco Sour</td><td nowrap>✓</td><td nowrap>59.6</td><td nowrap>96</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>64</td><td nowrap>64.1</td><td nowrap>98</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>56</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>42.7 ± 2.5</td><td nowrap>56</td><td nowrap>88.6</td><td nowrap>72.5</td><td nowrap>94.3</td><td nowrap>92</td><td nowrap>44.2 ± 1.2</td><td nowrap>57</td><td nowrap>88.8</td><td nowrap>72.8</td><td nowrap>110.0</td><td nowrap>93</td></tr>
    <tr><td nowrap>✓</td><td nowrap>60.0 ± 2.5</td><td nowrap>86</td><td nowrap>86.6</td><td nowrap>80.7</td><td nowrap>94.3</td><td nowrap>94</td><td nowrap>61.0 ± 2.1</td><td nowrap>86</td><td nowrap>85.6</td><td nowrap>79.3</td><td nowrap>108.2</td><td nowrap>94</td></tr>
    <tr><td align="left" nowrap>NaviDrive</td><td nowrap>✓</td><td nowrap><b>74.4</b></td><td nowrap><b>100</b></td><td nowrap><b>94.7</b></td><td nowrap><b>93.0</b></td><td nowrap>–</td><td nowrap>–</td><td nowrap><b>78.1</b></td><td nowrap>99</td><td nowrap><b>93.6</b></td><td nowrap><b>93.0</b></td><td nowrap>–</td><td nowrap>–</td></tr>
  </tbody>
</table>

Columns:

- **RouteDS:** the route driving score, 0 to 100, Odyssey's main score.
- **SDC:** compliance with the SD route.
- **PLCA, PLCS:** pre-lane-change accuracy and score: whether the ego is in the right lane before a turn.
- **Eff.:** the median efficiency, where 100 is the speed of the surrounding traffic.
- **Comf.:** the share of episodes within every comfort limit.
- **SD route:** with (✓) or without (×) SD-route guidance.
- **±:** the standard deviation over our three seeds, for our RouteDS only.

Odyssey is pinned to commit [8c4a902](https://github.com/SNU-ADR/Odyssey/commit/8c4a902ebfe242feb624d00e756c6c1ccc95555e).

## References

1. Jungho Kim, Hongjae Shin, Seunghoon Yu, Heecheol Yoo, Myeongjun Kim, Jiyong Oh, Donghyuk Kwak, Seunghyeop Nam, Haesung Oh, Hyunju Kim, Hyungchan Cho, Jaehyun Park, Soo Won Seo, Jun Won Choi. [Odyssey: A Closed-Loop Benchmark for Long-Horizon Real-World Driving with Explicit Navigation Routes](https://arxiv.org/abs/2610.06469). arXiv:2610.06469, 2026.
1. Yuan Yin, Elias Ramzi, Tuan-Hung Vu, Marc Lafon, Yihong Xu, Éloi Zablocki, Alexandre Boulch, Andrei Bursuc, Matthieu Cord. [Argus: From Rasterized-Camera Self-Play to Real-Camera Driving](https://arxiv.org/abs/2611.37876). arXiv:2611.37876, 2026.
1. Daniel Dauner, Maximilian Igl, Peter Karkus, Kashyap Chitta, Lan Feng, Yuxiao Chen, Alexander Naumann, Jef Packer, Andreas Geiger, Boris Ivanovic, Marco Pavone. [Pisco Sour: Blending Distillation and Demonstrations for End-to-End Driving](https://arxiv.org/abs/2611.37909). arXiv:2611.37909, 2026.
1. Jungho Kim, Jiyong Oh, Seunghoon Yu, Heecheol Yoo, Jeongseok Moon, Geonho Bang, Sungoh Jeong, Soonmin Hwang, Jun Won Choi. [NaviDrive: Navigation Reasoning with Intent-Specific Experts for End-to-End Autonomous Driving](https://arxiv.org/abs/2612.07032). arXiv:2612.07032, 2026.
