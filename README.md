<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.png">
  <img src="docs/assets/logo_light.png" alt="Py123D Garage" width="630">
</picture>

[Startpoint](docs/index.md) | [Data](docs/data/index.md) | [Training](docs/training.md) | [Evaluation](docs/evaluation/index.md) | [Research logs](docs/research_logs.md) | [Checkpoints](https://huggingface.co/kesai-labs/FlexFuser) | [Blog](https://kesai.eu/blog/2026-11-02-py123d-garage/)

</div>

<p align="center">
<img src="https://github.com/user-attachments/assets/fabc48e4-4de1-4072-ad22-4069ff1a9868" width="100%">
</p>

## News

- 🔥 [2026 Dec. 09](https://github.com/kesai-labs/py123d_garage/releases#release-v0.3.0) Introducing [FlexFuser-D1](docs/model/flexfuser.md) and a more extensive [evaluation pipeline](docs/evaluation/index.md).
- 🔥 [2026 Oct. 19](https://github.com/kesai-labs/py123d_garage/releases#release-v0.2.0) Introducing [TransFuser-K1](docs/model/transfuser.md).
- 🔥 [2026 Sep. 08](https://github.com/kesai-labs/py123d_garage/releases#release-v0.1.0) Preliminary release.

## Contents

- [Overview](#overview)
- [Evaluation](#evaluation)
  - [AlpaSim 2026](#alpasim-2026)
  - [Odyssey](#odyssey)
  - [HUGSIM](#hugsim)
  - [NavSafe-∞](#navsafe-)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Overview

This repository serves as the initial pre-training stage of KE:SAI's open-source driving stack. It is also the starting point of the [Alpasim challenge 2026](https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026). Some highlights:

- **Simple architectures.** Prioritize efficiency, scalability and robustness.
- **Broad testing.** One checkpoint and one eval setting tested on several independent benchmarks.
- **Open science.** Code, data, checkpoints and full [research logs](docs/research_logs.md) are public.

We see this as a first step toward an open driving stack that anyone can study, reproduce and improve.

## Evaluation

<div align="center">
<img src="docs/assets/evaluation_without_target_points.svg" alt="The benchmark performance of TransFuser-K1 and FlexFuser-D1 50M, 120M and 340M on every benchmark, without target points" width="100%">
<p>Benchmark performance without navigation intent: the policy drives unconditionally.</p>
</div>

<div align="center">
<img src="docs/assets/evaluation_with_target_points.svg" alt="The benchmark performance of TransFuser-K1 and FlexFuser-D1 50M, 120M and 340M on every benchmark, with target points" width="100%">
<p>Benchmark performance with navigation intent: the policy consumes target points 60 m and 80 m ahead.</p>
</div>

<details>
<summary><b>Detailed results</b></summary>

### AlpaSim 2026

<div align="center">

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
<p>Physical AI track on the 441 public NuRec scenes.</p>

</div>

<br>

<div align="center">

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
<p>nuPlan track on the 1,485 public MTGS scenes.</p>

</div>

<br>

<div align="center">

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
<p>Private leaderboard of the <a href="https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026">AlpaSim E2E Challenge</a>, Physical AI track.</p>

</div>

<br>

<div align="center">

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
<p>Private leaderboard of the <a href="https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026">AlpaSim E2E Challenge</a>, nuPlan track.</p>

</div>

### Odyssey

<div align="center">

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
<p>100 reconstructed nuPlan drives, with logged and with reactive traffic. RouteDS: route driving score, SDC: SD-route compliance, PLCA/PLCS: pre-lane-change accuracy and score, Eff.: efficiency, Comf.: comfort.</p>

</div>

### HUGSIM

<div align="center">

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
<p>345 pre-challenge scenarios in four levels: easy (E), medium (M), hard (H) and extreme (X). RC: route completion.</p>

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
<p>436 scenarios of the current release in four levels: easy (E), medium (M), hard (H) and extreme (X). RC: route completion.</p>

</div>

### NavSafe-∞

<div align="center">

<table>
  <thead>
    <tr><th nowrap>NavSafe-∞</th><th nowrap>Navigation Input</th><th nowrap>DS ↑</th><th nowrap>SR ↑</th><th nowrap>DE</th><th nowrap>Comfort ↑</th><th nowrap>TC ↑</th><th nowrap>VRUC ↑</th><th nowrap>TV ↑</th><th nowrap>TI ↑</th></tr>
  </thead>
  <tbody>
    <tr><td align="left" nowrap>DiffusionDrive</td><td nowrap>Command</td><td nowrap>44.8 ± 0.8</td><td nowrap>21.0 ± 0.6</td><td nowrap>165.1 ± 1.8</td><td nowrap>97.7 ± 0.6</td><td nowrap>21.3 ± 1.2</td><td nowrap>11.7 ± 1.4</td><td nowrap>23.6 ± 0.0</td><td nowrap>22.2 ± 1.9</td></tr>
    <tr><td align="left" nowrap>RAP</td><td nowrap>Command</td><td nowrap>47.7 ± 0.7</td><td nowrap>27.3 ± 0.4</td><td nowrap>220.8 ± 3.8</td><td nowrap>48.4 ± 0.6</td><td nowrap>32.3 ± 1.2</td><td nowrap>14.2 ± 6.3</td><td nowrap>28.8 ± 0.5</td><td nowrap>22.2 ± 3.9</td></tr>
    <tr><td align="left" nowrap>AutoVLA</td><td nowrap>Command</td><td nowrap>51.1 ± 0.8</td><td nowrap>29.5 ± 2.4</td><td nowrap>186.0 ± 0.6</td><td nowrap>65.4 ± 0.5</td><td nowrap>33.0 ± 2.7</td><td nowrap>15.0 ± 4.3</td><td nowrap>29.7 ± 2.9</td><td nowrap>36.7 ± 8.8</td></tr>
    <tr><td align="left" nowrap>LTF</td><td nowrap>Command</td><td nowrap>53.0 ± 1.9</td><td nowrap>27.7 ± 1.8</td><td nowrap>163.7 ± 0.1</td><td nowrap>97.8 ± 0.2</td><td nowrap>31.7 ± 0.6</td><td nowrap>25.0 ± 7.5</td><td nowrap>28.5 ± 1.9</td><td nowrap>15.6 ± 1.9</td></tr>
    <tr><td align="left" nowrap>ReCogDrive-2B-RL</td><td nowrap>Command</td><td nowrap>53.6 ± 1.4</td><td nowrap>31.0 ± 2.1</td><td nowrap>174.0 ± 1.9</td><td nowrap>85.1 ± 0.5</td><td nowrap>35.3 ± 2.3</td><td nowrap>18.3 ± 6.3</td><td nowrap>32.4 ± 1.4</td><td nowrap>27.8 ± 5.1</td></tr>
    <tr><td align="left" nowrap>GTRS-Dense-V2-99</td><td nowrap>Command</td><td nowrap>64.3 ± 0.8</td><td nowrap>49.5 ± 1.2</td><td nowrap>163.9 ± 0.9</td><td nowrap>95.9 ± 0.6</td><td nowrap>52.0 ± 1.7</td><td nowrap>40.0 ± 2.5</td><td nowrap>54.2 ± 0.5</td><td nowrap>36.7 ± 0.0</td></tr>
    <tr><td align="left" nowrap>DrivoR</td><td nowrap>Command</td><td nowrap>64.7 ± 1.6</td><td nowrap>50.7 ± 0.7</td><td nowrap>188.0 ± 1.1</td><td nowrap>87.9 ± 1.3</td><td nowrap>58.7 ± 2.5</td><td nowrap>31.7 ± 5.8</td><td nowrap>52.4 ± 2.6</td><td nowrap>43.3 ± 0.0</td></tr>
    <tr><td align="left" nowrap>SparseDriveV2</td><td nowrap>Command</td><td nowrap>65.3 ± 1.7</td><td nowrap>48.8 ± 3.0</td><td nowrap>168.0 ± 1.0</td><td nowrap>93.4 ± 0.4</td><td nowrap>54.0 ± 0.0</td><td nowrap>43.3 ± 8.0</td><td nowrap>48.2 ± 4.2</td><td nowrap>41.1 ± 3.9</td></tr>
    <tr><td align="left" nowrap>GTRS-Dense-V2-99 (SimScale)</td><td nowrap>Command</td><td nowrap>73.5 ± 0.8</td><td nowrap>61.8 ± 1.6</td><td nowrap>141.5 ± 1.3</td><td nowrap>87.7 ± 1.7</td><td nowrap>69.3 ± 0.6</td><td nowrap>50.0 ± 2.5</td><td nowrap>64.2 ± 1.9</td><td nowrap>43.3 ± 3.3</td></tr>
    <tr><td align="left" nowrap>CLoSe-WAM (16B)</td><td nowrap>Command</td><td nowrap>75.8</td><td nowrap>60.7</td><td nowrap>190.2</td><td nowrap>94.3</td><td nowrap>65.7</td><td nowrap><b>51.7</b></td><td nowrap>64.2</td><td nowrap>43.3</td></tr>
    <tr><td align="left" rowspan="2" nowrap>TransFuser-K1 (Ours)</td><td nowrap>×</td><td nowrap>74.4 ± 0.1</td><td nowrap>59.2 ± 1.4</td><td nowrap>186.3 ± 2.4</td><td nowrap>94.1 ± 0.6</td><td nowrap>63.7 ± 4.0</td><td nowrap>43.3 ± 3.8</td><td nowrap>65.5 ± 1.6</td><td nowrap>42.2 ± 5.1</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>76.0 ± 0.8</td><td nowrap>62.9 ± 2.7</td><td nowrap>184.8 ± 1.4</td><td nowrap>95.6 ± 0.4</td><td nowrap>69.7 ± 4.2</td><td nowrap>45.8 ± 3.8</td><td nowrap>67.9 ± 3.7</td><td nowrap>44.4 ± 1.9</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-50M (Ours)</b></td><td nowrap>×</td><td nowrap>75.3 ± 1.2</td><td nowrap>59.5 ± 1.8</td><td nowrap>189.4 ± 2.2</td><td nowrap>97.2 ± 1.0</td><td nowrap>66.0 ± 3.6</td><td nowrap>39.2 ± 1.4</td><td nowrap>65.2 ± 3.4</td><td nowrap>44.4 ± 1.9</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>77.1 ± 0.6</td><td nowrap>64.8 ± 0.3</td><td nowrap>189.1 ± 1.7</td><td nowrap>97.2 ± 0.6</td><td nowrap>72.9 ± 3.3</td><td nowrap>41.7 ± 1.4</td><td nowrap>70.7 ± 3.1</td><td nowrap><b>47.4 ± 3.6</b></td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-340M (Ours)</b></td><td nowrap>×</td><td nowrap>77.2 ± 0.8</td><td nowrap>66.0 ± 2.6</td><td nowrap>192.7 ± 3.0</td><td nowrap>97.5 ± 0.2</td><td nowrap>72.7 ± 0.4</td><td nowrap>43.3 ± 1.4</td><td nowrap><b>73.5 ± 5.7</b></td><td nowrap>46.7 ± 6.7</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>78.3 ± 0.8</td><td nowrap>68.7 ± 1.6</td><td nowrap>191.4 ± 2.1</td><td nowrap><b>98.0 ± 0.3</b></td><td nowrap><b>80.7 ± 2.5</b></td><td nowrap>44.2 ± 3.8</td><td nowrap>72.7 ± 2.4</td><td nowrap>46.7 ± 6.7</td></tr>
    <tr><td align="left" rowspan="2" nowrap><b>FlexFuser-D1-120M (Ours)</b></td><td nowrap>×</td><td nowrap>77.4 ± 0.2</td><td nowrap>64.7 ± 2.7</td><td nowrap>192.8 ± 6.4</td><td nowrap>96.9 ± 0.4</td><td nowrap>70.3 ± 5.1</td><td nowrap>45.8 ± 5.8</td><td nowrap>72.0 ± 1.6</td><td nowrap>44.2 ± 7.4</td></tr>
    <tr><td nowrap>Target points</td><td nowrap>78.4 ± 0.8</td><td nowrap>66.9 ± 1.8</td><td nowrap>193.0 ± 2.8</td><td nowrap>96.8 ± 0.7</td><td nowrap>74.3 ± 4.5</td><td nowrap><b>51.7 ± 7.2</b></td><td nowrap>72.6 ± 0.8</td><td nowrap>41.1 ± 5.1</td></tr>
    <tr><td align="left" nowrap>Argus</td><td nowrap>Command</td><td nowrap>78.7</td><td nowrap><b>72.9</b></td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
    <tr><td align="left" nowrap>Argus+</td><td nowrap>Command</td><td nowrap><b>78.9</b></td><td nowrap><b>72.9</b></td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td><td nowrap>–</td></tr>
  </tbody>
</table>
<p>280 safety-critical scenarios. TC: traffic crashes, VRUC: crashes with vulnerable road users, TV: traffic violations, TI: traffic incidents.</p>

</div>

</details>

To test the generalization of FlexFuser-D1, we let it drive in CARLA with the camera rig of a real training car mounted on the ego vehicle. Without any training on CARLA data, it can do basic lane keeping, start and stop in forgiving traffic conditions.

https://github.com/user-attachments/assets/51f5ec0e-3b42-482e-98ad-276367053c65

<p align="center">Selected drives. Traffic is controlled by OpenGigaFlow. Played at 2x speed.</p>

## Citation

```bibtex
@article{Dauner2026ARXIV,
  title={123D: Unifying Multi-Modal Autonomous Driving Data at Scale},
  author={Dauner, Daniel and Nguyen, Long and Charraut, Valentin and Berle, Bastian and Li, Tianyu and Wang, Jiabao and Jing, Changhui and Igl, Maximilian and Caesar, Holger and Ivanovic, Boris and Liao, Yiyi and Geiger, Andreas and Chitta, Kashyap},
  journal={arXiv preprint arXiv:2605.08084},
  year={2026}
}
```

## Acknowledgements

This repository builds on [BevAD](https://github.com/dmholtz/bevad), [Alpamayo](https://github.com/NVlabs/alpamayo), [ResAD](https://arxiv.org/abs/2510.08562), [the 2025 BEHAVIOR Challenge winner](https://arxiv.org/abs/2512.06951), [Muon](https://kellerjordan.github.io/posts/muon/) and [more](docs/citation.md).
