# Repository scripts

For environment setup, see the [main README](../README.md) and
[custom layout example](../examples/custom_layout.py).

| Folder | Purpose |
| --- | --- |
| `tools/` | Record rollouts, check wheel installation and contents, and export the review archive. |
| `algorithms/`, `common/` | Algorithm comparisons and shared training helpers. |
| `analysis/`, `evaluation/`, `experiments/` | Plotting, policy diagnostics, and development runs against the package environment. |

## Record a rollout

From the repository root:

```bash
python -m pip install ".[video]"
python scripts/tools/record_video.py --seed 42
```

The recording is written to `logs/videos/`. See the
[release guide](../docs/releasing.md) for build and installation checks.

Standalone benchmark runners, configurations, and saved runs are in
[`../experiments/`](../experiments/). Use the configuration and snapshot
associated with each run when reproducing its results.
