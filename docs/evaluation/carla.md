<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

> \[!CAUTION\]
> This is not the official CARLA leaderboard. The policy reads sparse target points along the route instead of the leaderboard's dense GPS target points. Scores are not comparable to the policies in the CARLA research literature.

## Contents

- [Setup](#setup)
- [Evaluation](#evaluation)
- [How the policy drives](#how-the-policy-drives)
- [Garage's patch fixes](#garages-patch-fixes)
- [References](#references)

Policies for CARLA [\[1\]](#references) train on [self-play data](../data/carla.md).

## Setup

Install CARLA 1.0 once into `lib/carla/simulators/1.0/`, then start a headless server:

```bash
lib/carla/tools/setup_carla_1.0.sh
lib/carla/simulators/1.0/CarlaUnreal.sh -carla-rpc-port=2000 -nosound -RenderOffScreen &
```

The setup script also clones the leaderboard and its scenario runner at pinned commits into `lib/carla/benchmarks/1.0/standard/` and applies [our patches](#garages-patch-fixes). `lib/carla/tools/setup_carla_0.9.16.sh` installs CARLA 0.9.16 next to it; a rig with `carla_version="0.9.16"` drives there.

## Evaluation

Drive one leaderboard routes file:

```bash
python -m py123d_garage.evaluation.carla.evaluate \
    policy_config.evaluation_checkpoint_files=[<checkpoint.pth>] \
    routes_file=<routes.xml> \
    rig_preset=py123d_garage.config.presets.data_generation.carla:nuplan \
    dataset=nuplan
```

- `rig_preset`: the ego vehicle and its sensors, one of the [data generation presets](../data/carla.md#collect-yourself).
- `dataset`: which of its sensor sets the policy reads. It must be a dataset the policy trained on, with the sensors of that rig.
- `resume=true` continues an earlier run from the `results.json` in the output directory.

## How the policy drives

- **Pose.** The agent reads the ego pose from the simulator, not from GNSS and compass.
- **Control.** It tracks the policy's trajectory with model predictive control, on the measured pedal and steering gains of the ego vehicle (`src/py123d_garage/carla_help/vehicle_gains.py`).
- **Gains.** `lib/carla/tools/calibrate_pedal_gains.py` measures the gains of a vehicle. `lib/carla/tools/check_mpc_tracking.py` drives a test path with every vehicle and prints how well each tracks it.

## Garage's patch fixes

The setup script applies `leaderboard.patch` and `scenario_runner.patch` from `lib/carla/tools/patches/1.0/standard`. Each patch explains itself in its header.

Fixes:

- The stop sign check finds small stop trigger volumes: route waypoints every 1 cm instead of 50 cm, and trigger volumes at least 1 m wide.
- The evaluator exits when an exception escapes the agent, instead of hanging on leftover watchdog threads.
- The route parsers run on Python 3.9 and newer.

Support for CARLA 1.0:

- The classic towns load as their `_Opt` variants, the ego is the Lincoln MKZ, and removed blueprints map to their closest 1.0 model.

Settings we added:

- Sensors may set their own rate and blueprint attributes, such as the lens model, and cameras take their image size and field of view from the spec.
- `--ego-blueprint` selects the ego vehicle, and `--route-scenarios=0` drives a route without its scenarios.
- Agents may skip the challenge's sensor rules, for data collection with ground-truth cameras.

## References

1. Alexey Dosovitskiy, German Ros, Felipe Codevilla, Antonio Lopez, Vladlen Koltun. [CARLA: An Open Urban Driving Simulator](https://arxiv.org/abs/1711.03938). CoRL, 2017.
