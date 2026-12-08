<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

## Contents

- [Overview](#overview)
- [Collect](#collect)
- [Expected layout](#expected-layout)
- [References](#references)

<img src="../assets/data_carla_sample.jpg" alt="CARLA front-left, front and front-right cameras in fog, with a construction warning sign ahead" width="100%">

### Overview

CARLA data comes from self-play: an OpenGigaflow policy [\[1\]](#references) drives the ego and all traffic, steps the pedestrians and the traffic lights, and writes 123D logs directly. The ego state, 3D boxes and traffic lights are recorded at the 20 Hz tick, the cameras (AV1) and the lidar (KE:DEC) at the rates of the rig. A routes file needs no scenarios.

### Collect

Install CARLA once and start a headless server as for the [CARLA evaluation](../evaluation/carla.md), then collect one routes file:

```bash
python -m py123d_garage.data_generation.carla.collect \
    data_generation=py123d_garage.config.presets.data_generation.carla:nuplan \
    routes_file=<routes.xml> \
    expert_weights_file=<opengigaflow.safetensors>
```

A preset is an ego vehicle with the sensor rig of a real dataset:

| Preset                             | Ego vehicle      | Cameras               | Lidars                                     |
| :--------------------------------- | :--------------- | :-------------------- | :----------------------------------------- |
| `nuplan`                           | Lincoln MKZ      | 8 pinhole, 1920x1080  | 5 (40-channel top, front, back, two sides) |
| `physical_ai_av_hyperion_8_l469`   | Mercedes C coupe | 7 f-theta, 1920x1080  | 128-channel top                            |
| `physical_ai_av_hyperion_8_l487`   | Lincoln MKZ      | 7 f-theta, 1920x1080  | 128-channel top                            |
| `physical_ai_av_hyperion_8_l493`   | Lincoln MKZ      | 7 f-theta, 1920x1080  | 128-channel top                            |
| `physical_ai_av_hyperion_8_1_l521` | Nissan Patrol    | 7 f-theta, 1920x1080  | 128-channel top                            |
| `physical_ai_av_hyperion_8_1_l526` | Dodge Charger    | 7 f-theta, 1920x1080  | 128-channel top                            |
| `physical_ai_av_hyperion_8_1_l539` | Chevrolet Impala | 7 f-theta, 1920x1080  | 128-channel top                            |
| `kesai_vw_id7`                     | Kia Niro         | 10 f-theta, 3840x2160 | 128-channel top and four fixed 120° lidars |

The f-theta cameras render through CARLA 1.0's ray-traced lens camera and need CARLA 1.0. The Physical AI AV presets are one per vehicle of that dataset, named by platform and vehicle length in centimeters.

### Expected layout

```
$PY123D_GARAGE_DATA_ROOT/carla/123D/
├── logs/
│   └── <preset>/
│       └── <log>/
│           ├── box_detections_se3.arrow
│           ├── camera.<camera>.arrow
│           ├── ego_state_se3.arrow
│           ├── lidar.<lidar>.arrow
│           ├── sync.arrow
│           └── traffic_light_detections.arrow
└── maps/
    └── carla/
        ├── carla_town01.arrow
        └── ...
```

## References

1. Valentin Charraut, Bernhard Jaeger, Victor Bares, Waël Doulazmi, Aditya Gupta, Riccardo Savorgnan, Yvonne Wu, Pragnay Mandavilli, Thibault Buhet, Andreas Geiger, Eugene Vinitsky. [OpenGigaflow](https://github.com/OpenGigaflow/OpenGigaflow). 2026.
