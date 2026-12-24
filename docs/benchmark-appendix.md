# Benchmark appendix

## Preliminary static check

We first disabled dirt growth, movement slip, and energy variability to check
whether a robot could clean the entire fixed map while managing its battery.
This supported validation of the modeling and training configuration before
running the dynamic benchmark. The archived PPO runs use ten independently
trained seeds on each small grid. We report one greedy evaluation per seed from
the final training model after its last update. All ten seeds are included.
These runs use an earlier configuration and are reported on their own.

| Grid | Final dirt (% of capacity) | Depletion events per episode | Cumulative reward (mean ± sample SD) |
| --- | ---: | ---: | ---: |
| 4 × 4 | 0.00 | 0.00 | -22.88 ± 2.91 |
| 7 × 7 | 0.00 | 0.00 | -25.72 ± 6.47 |

The final evaluation is recorded as `final_policy`. It corresponds to the last
row of `policy_eval.csv` in each archived run. Full-battery or greedy
results from separate benchmark diagnostics should be interpreted under
their own evaluation conditions.

[Archived 4 × 4 runs](../experiments/logs/final_runs/latest/static_4x4/) ·
[Archived 7 × 7 runs](../experiments/logs/final_runs/latest/static_7x7/)

## Static control across grid sizes

The larger control uses the five benchmark grids and reports every training
seed at the 40M checkpoint, the fixed budget endpoint. It uses that checkpoint
rather than selecting a model by validation reward or final dirt. The runner
writes the terminal artifact as `last_model.zip` or `last_model.pt`.
The released episode data identify their evaluated model as `checkpoint_40m`.
The archived records do not establish byte-for-byte identity between those
artifacts.

PPO, TRPO, A2C, and SAC sample actions from their frozen policies; DQN acts
greedily. For each learned policy, metrics are averaged over ten episodes per
training seed and then over ten training seeds. Each baseline contributes ten
episodes per grid. Final dirt is a percentage of cleanable grid capacity.
Depletions count battery-depletion events per episode. Cumulative reward is
the undiscounted sum of raw environment rewards and is comparable within the
same grid and scenario.

| Grid | Method | Final dirt (%) | Depletions per episode | Mean cumulative reward |
| --- | --- | ---: | ---: | ---: |
| 14 × 14 | PPO | 0.04 | 0.04 | -4,487 |
| 14 × 14 | TRPO | 0.09 | 0.02 | -3,737 |
| 14 × 14 | A2C | 0.29 | 0.20 | -6,101 |
| 14 × 14 | DQN | 16.00 | 9.34 | -19,275 |
| 14 × 14 | SAC | 15.15 | 0.28 | -16,732 |
| 14 × 14 | Sweep | 0.00 | 0.00 | -2,394 |
| 14 × 14 | Random | 24.18 | 33.30 | -32,029 |
| 20 × 20 | PPO | 0.22 | 0.08 | -11,431 |
| 20 × 20 | TRPO | 0.46 | 0.01 | -11,017 |
| 20 × 20 | A2C | 1.45 | 0.05 | -16,468 |
| 20 × 20 | DQN | 20.97 | 10.29 | -41,620 |
| 20 × 20 | SAC | 16.86 | 1.59 | -36,084 |
| 20 × 20 | Sweep | 0.00 | 0.00 | -4,857 |
| 20 × 20 | Random | 25.17 | 29.30 | -54,148 |
| 25 × 25 | PPO | 0.25 | 0.02 | -18,925 |
| 25 × 25 | TRPO | 0.32 | 0.07 | -16,592 |
| 25 × 25 | A2C | 1.24 | 0.00 | -25,160 |
| 25 × 25 | DQN | 23.81 | 3.55 | -65,477 |
| 25 × 25 | SAC | 15.73 | 0.80 | -56,270 |
| 25 × 25 | Sweep | 0.00 | 0.00 | -7,553 |
| 25 × 25 | Random | 25.06 | 28.80 | -82,553 |
| 40 × 40 | PPO | 0.41 | 0.00 | -35,841 |
| 40 × 40 | TRPO | 0.29 | 2.47 | -32,767 |
| 40 × 40 | A2C | 1.21 | 2.02 | -44,467 |
| 40 × 40 | DQN | 25.60 | 10.03 | -109,712 |
| 40 × 40 | SAC | 20.28 | 5.48 | -95,782 |
| 40 × 40 | Sweep | 0.00 | 0.00 | -18,974 |
| 40 × 40 | Random | 26.57 | 12.20 | -120,061 |
| 50 × 50 | PPO | 0.66 | 1.38 | -56,054 |
| 50 × 50 | TRPO | 2.66 | 4.79 | -63,766 |
| 50 × 50 | A2C | 8.80 | 0.00 | -99,920 |
| 50 × 50 | DQN | 24.64 | 10.05 | -156,715 |
| 50 × 50 | SAC | 18.81 | 7.53 | -136,989 |
| 50 × 50 | Sweep | 0.00 | 0.00 | -28,497 |
| 50 × 50 | Random | 25.73 | 13.10 | -176,013 |

[Static episode records](../experiments/logs/benchmark_results_v3/eval/eval_primary.csv) ·
[Baseline episode records](../experiments/baselines/baselines.csv) ·
[Comparison summary](../experiments/baselines/comparison.md) ·
[Static checkpoint figure](../paper/figs/benchmark_static_checkpoints.pdf)

## Dynamic reporting protocol

The paper focuses on dynamic cleaning. The available learned-policy summary
uses 20M checkpoints for PPO, TRPO, and SAC, and 40M for A2C and DQN.
The per-episode CSVs `eval_dyn_20m.csv` and `eval_dyn_a2c_dqn_sac.csv`
are needed to verify the aggregation. For the final endpoint comparison,
evaluate the terminal model for every seed at the declared budget and keep the
episode records, resolved run configurations, and checkpoint identifiers.
This keeps model selection independent of the measured outcomes.

## Dock offset and observation encoding

Let the robot be at row $i_t$, column $j_t$, and let the dock be at
$(i_D,j_D)$. Rows increase southward. East and north offsets are
$\Delta x_t=j_D-j_t$ and $\Delta y_t=i_t-i_D$. On an axis of length
$L>1$, the simulator quantizes the offset $\Delta$ as follows.

$$
\delta=\operatorname{sign}(\Delta)
        \left\lceil\Delta_{\max}|\Delta|/(L-1)\right\rceil.
$$

A zero offset or an axis of length one gives zero. The policy receives
the east and north offsets divided by $\Delta_{\max}$.

The 14 inputs are row, column, battery level, the nine local statuses
(self, N, E, S, W, NW, NE, SE, SW), and the two dock offsets. On the benchmark
grids, the position and battery features are $2(i_t-1)/(H-1)-1$,
$2(j_t-1)/(W-1)-1$, and $2b_t/B_{\max}-1$. For each local index $v$,
use 0 for a blocked cell, 1 for a dock, and $2+d_x$ for dirt $d_x$ in a
cleanable cell. The encoded value is $2v/(2+D_{\max})-1$. All inputs
lie in $[-1,1]$.
