<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
  <img src="assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Overview](#overview)
- [Training](#training)
- [Benchmarks](#benchmarks)
- [Datasets](#datasets)

## Overview

The garage builds on the 123D data layer, which converts every dataset we train and evaluate on into one format. If you use the garage, its training pipeline or our models, please cite 123D.

```bibtex
@article{Dauner2026ARXIV,
  title={123D: Unifying Multi-Modal Autonomous Driving Data at Scale},
  author={Dauner, Daniel and Nguyen, Long and Charraut, Valentin and Berle, Bastian and Li, Tianyu and Wang, Jiabao and Jing, Changhui and Igl, Maximilian and Caesar, Holger and Ivanovic, Boris and Liao, Yiyi and Geiger, Andreas and Chitta, Kashyap},
  journal={arXiv preprint arXiv:2605.08084},
  year={2026}
}
```

## Training

If you use TransFuser-K1, please cite:

```bibtex
@inproceedings{Nguyen2026CVPR,
  title={LEAD: Minimizing Learner-Expert Asymmetry in End-to-End Driving},
  author={Long Nguyen and Micha Fauth and Bernhard Jaeger and Daniel Dauner and Maximilian Igl and Andreas Geiger and Kashyap Chitta},
  booktitle={Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}

@inproceedings{Jaeger2023ICCV,
  title={Hidden Biases of End-to-End Driving Models},
  author={Jaeger, Bernhard and Chitta, Kashyap and Geiger, Andreas},
  booktitle={International Conference on Computer Vision (ICCV)},
  year={2023}
}

@article{Chitta2023PAMI,
  title={TransFuser: Imitation with Transformer-Based Sensor Fusion for Autonomous Driving},
  author={Chitta, Kashyap and Prakash, Aditya and Jaeger, Bernhard and Yu, Zehao and Renz, Katrin and Geiger, Andreas},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (PAMI)},
  year={2023}
}

@inproceedings{Prakash2021CVPR,
  title={Multi-Modal Fusion Transformer for End-to-End Autonomous Driving},
  author={Prakash, Aditya and Chitta, Kashyap and Geiger, Andreas},
  booktitle={Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2021}
}
```

As for FlexFuser-D1, we build on the camera geometry model from  [BEVFormer](https://github.com/fundamentalvision/bevformer) and coarse planning bottleneck insight of [BevAD](https://github.com/dmholtz/bevad). Please cite following papers if you use FlexFuser-D1:

```bibtex
@inproceedings{Holtz2026CVPRF,
  title={What Matters for Scalable and Robust Learning in End-to-End Driving Planners?},
  author={Holtz, David and Hanselmann, Niklas and Doll, Simon and Cordts, Marius and Schiele, Bernt},
  booktitle={Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
  pages={931--941},
  year={2026}
}

@inproceedings{Li2022ECCV,
  title={BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers},
  author={Li, Zhiqi and Wang, Wenhai and Li, Hongyang and Xie, Enze and Sima, Chonghao and Lu, Tong and Qiao, Yu and Dai, Jifeng},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2022}
}
```

The training pipeline also borrows the planning design of [Alpamayo](https://github.com/NVlabs/alpamayo), the inertial reference design of [ResAD](https://arxiv.org/abs/2510.08562), the flow matching design of [the 2025 BEHAVIOR Challenge winner](https://arxiv.org/abs/2512.06951) and relies heavily on the [Muon](https://kellerjordan.github.io/posts/muon/) optimizer. Please also cite these works:

```bibtex
@article{NVIDIA2025ARXIV,
  title={Alpamayo-R1: Bridging Reasoning and Action Prediction for Generalizable Autonomous Driving in the Long Tail},
  author={NVIDIA and Wang, Yan and Luo, Wenjie and Bai, Junjie and Cao, Yulong and Che, Tong and Chen, Ke and Chen, Yuxiao and Diamond, Jenna and Ding, Yifan and Ding, Wenhao and Feng, Liang and Heinrich, Greg and Huang, Jack and Karkus, Peter and Li, Boyi and Li, Pinyi and Lin, Tsung-Yi and Liu, Dongran and Liu, Ming-Yu and Liu, Langechuan and Liu, Zhijian and Lu, Jason and Mao, Yunxiang and Molchanov, Pavlo and Pavao, Lindsey and Peng, Zhenghao and Ranzinger, Mike and Schmerling, Ed and Shen, Shida and Shi, Yunfei and Tariq, Sarah and Tian, Ran and Wekel, Tilman and Weng, Xinshuo and Xiao, Tianjun and Yang, Eric and Yang, Xiaodong and You, Yurong and Zeng, Xiaohui and Zhang, Wenyuan and Ivanovic, Boris and Pavone, Marco},
  journal={arXiv preprint arXiv:2511.00088},
  year={2025}
}

@article{Zheng2025ARXIV,
  title={ResAD: Normalized Residual Trajectory Modeling for End-to-End Autonomous Driving},
  author={Zheng, Zhiyu and Chen, Shaoyu and Yin, Haoran and Zhang, Xinbang and Zou, Jialv and Wang, Xinggang and Zhang, Qian and Zhang, Lefei},
  journal={arXiv preprint arXiv:2510.08562},
  year={2025}
}

@article{Larchenko2025ARXIV,
  title={Task adaptation of Vision-Language-Action model: 1st Place Solution for the 2025 BEHAVIOR Challenge},
  author={Larchenko, Ilia and Zarin, Gleb and Karnatak, Akash},
  journal={arXiv preprint arXiv:2512.06951},
  year={2025}
}

@misc{Jordan2024MUON,
  title={Muon: An optimizer for hidden layers in neural networks},
  author={Jordan, Keller and Jin, Yuchen and Boza, Vlado and You, Jiacheng and Cesista, Franz and Newhouse, Laker and Bernstein, Jeremy},
  howpublished={\url{https://kellerjordan.github.io/posts/muon/}},
  year={2024}
}
```

## Benchmarks

The closed-loop evaluations build on [AlpaSim](https://github.com/NVlabs/alpasim), [CARLA](https://carla.org), [HUGSIM](https://github.com/hyzhou404/HUGSIM), [Odyssey](https://github.com/SNU-ADR/Odyssey) and [NavSafe-∞](https://github.com/VAIL-UCLA/NavSafe-infty); the AlpaSim nuPlan track renders its scenes with [World Engine](https://arxiv.org/abs/2606.19836), and HUGSIM runs through valeo.ai's fork [HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage). If you report their scores, please also cite:

```bibtex
@software{alpasim2025,
  title={AlpaSim: A Modular, Lightweight, and Data-Driven Research Simulator for Autonomous Driving},
  author={NVIDIA and Yulong Cao and Riccardo de Lutio and Sanja Fidler and Guillermo Garcia Cobo and Zan Gojcic and Maximilian Igl and Boris Ivanovic and Peter Karkus and Janick Martinez Esturo and Marco Pavone and Aaron Smith and Ellie Tanimura and Michal Tyszkiewicz and Michael Watson and Qi Wu and Le Zhang},
  url={https://github.com/NVlabs/alpasim},
  year={2025}
}

@misc{alpasim_challenge_2026,
  title={2026 {AlpaSim} End to End Driving Challenge},
  author={Watson, Michael and Chitta, Kashyap and Nguyen, Long and Wang, Caojun and Igl, Maximilian and Bursuc, Andrei and Rong, Frieda and Karkus, Peter and Da Col, Damiano and Tian, Haochen and Qiu, Yihang and Lew, William and Liao, Yiyi and Li, Hongyang and Ivanovic, Boris and Pavone, Marco},
  url={https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026},
  year={2026}
}

@inproceedings{Dosovitskiy17,
  title={{CARLA}: {An} Open Urban Driving Simulator},
  author={Alexey Dosovitskiy and German Ros and Felipe Codevilla and Antonio Lopez and Vladlen Koltun},
  booktitle={Proceedings of the 1st Annual Conference on Robot Learning},
  pages={1--16},
  year={2017}
}

@article{zhou2024hugsim,
  title={HUGSIM: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving},
  author={Zhou, Hongyu and Lin, Longzhong and Wang, Jiabao and Lu, Yichong and Bai, Dongfeng and Liu, Bingbing and Wang, Yue and Geiger, Andreas and Liao, Yiyi},
  journal={arXiv preprint arXiv:2412.01718},
  year={2024}
}

@article{kim2026odyssey,
  title={Odyssey: A Closed-Loop Benchmark for Long-Horizon Real-World Driving with Explicit Navigation Routes},
  author={Kim, Jungho and Shin, Hongjae and Yu, Seunghoon and Yoo, Heecheol and Kim, Myeongjun and Oh, Jiyong and Kwak, Donghyuk and Nam, Seunghyeop and Oh, Haesung and Kim, Hyunju and Cho, Hyungchan and Park, Jaehyun and Seo, Soo Won and Choi, Jun Won},
  journal={arXiv preprint arXiv:2610.06469},
  year={2026}
}

@article{bao2026navsafe,
  title={{NavSafe-$\infty$: Benchmarking Closed-Loop Driving Safety in Photorealistic Environments}},
  author={Bao, Yuxin and Ruan, Hongwei and Wang, Luobin and Zhao, Seth Z. and Leng, Ziyang and Zhang, Zihan and Zeng, Yu and McAllister, Rowan and Christensen, Henrik and Zhou, Bolei},
  journal={arXiv preprint arXiv:2609.26618},
  year={2026}
}

@misc{li2026worldengine,
  title={World Engine: Towards the Era of Post-Training for Autonomous Driving},
  author={Tianyu Li and Li Chen and Caojun Wang and Haochen Liu and Kashyap Chitta and Zhenjie Yang and Yuhang Lu and Naisheng Ye and Yihang Qiu and Yufei Wang and Luoxi Zou and Jiaxin Peng and Jin Pan and Zhaoyu Su and Andrei Bursuc and Shengbo Eben Li and Andreas Geiger and Peng Su and Hongyang Li},
  year={2026},
  eprint={2606.19836},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2606.19836},
}
```

## Datasets

The pretrained checkpoints are trained on [nuPlan](https://www.nuplan.org) and [Physical AI AV](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles), and the CARLA data is driven by an [OpenGigaflow](https://github.com/OpenGigaflow/OpenGigaflow) policy. If you use them, please also cite:

```bibtex
@misc{nvidia_physical_ai_av_2025,
  title={Physical AI Autonomous Vehicles Dataset},
  author={{NVIDIA Corporation}},
  publisher={Hugging Face},
  howpublished={\url{https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles}},
  year={2025}
}

@inproceedings{Karnchanachari2024ICRA,
  title={Towards learning-based planning: The nuPlan benchmark for real-world autonomous driving},
  author={Napat Karnchanachari and Dimitris Geromichalos and Kok Seang Tan and Nanxiang Li and Christopher Eriksen and Shakiba Yaghoubi and Noushin Mehdipour and Gianmarco Bernasconi and Whye Kit Fong and Yiluan Guo and Holger Caesar},
  booktitle={International Conference on Robotics and Automation (ICRA)},
  year={2024}
}

@misc{opengigaflow2026,
  title={OpenGigaflow},
  author={Charraut, Valentin and Jaeger, Bernhard and Bares, Victor and Doulazmi, Wa{\"e}l and Gupta, Aditya and Savorgnan, Riccardo and Wu, Yvonne and Mandavilli, Pragnay and Buhet, Thibault and Geiger, Andreas and Vinitsky, Eugene},
  year={2026},
  howpublished={\url{https://github.com/OpenGigaflow/OpenGigaflow}}
}
```
