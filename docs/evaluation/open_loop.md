<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/logo_dark.png">
  <img src="../assets/logo_light.png" alt="Py123d Garage" width="630">
</picture>

</div>

Open loop compares the planned trajectory with the logged one, as displacement errors. It needs only an offline dataset.

```bash
scripts/evaluation/open_loop.sh
```

- By default the script scores seed 0 of the newest posttrain run. Set `CHECKPOINT_FILE` for another checkpoint.
- It scores the nuPlan test split, one frame every 2 s.
- To split the work over several machines, pass `parallelization_config.num_shards` and `parallelization_config.shard_index`.
- `save_visualizations=true` writes the policy's view of every scored frame into the run directory.
