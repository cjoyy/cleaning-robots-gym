# Fixed-policy action-selection ablation

The nine **last models** from the gamma/GAE experiment were replayed on the same fixed 14×14 map and 2,000-step horizon. No model weights, rewards, action costs, battery costs, observations, or environment rules changed. At each step, `epsilon` is the probability of drawing an action from the model's categorical distribution; otherwise the highest-probability action is chosen. Thus `epsilon=0` is the existing deterministic argmax protocol, and `epsilon=1` is PPO policy sampling. Each nonzero setting used ten fixed action RNG seeds (10000–10009) for each of three selected training seeds per model variant.

| Model gamma / GAE | Epsilon | Full clean / 30 | Full clean, no depletion / 30 | Mean dirt | Mean visited cells / 175 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.999 / 0.995 | 0 | 0 | 0 | 5.00 | 135.7 |
| 0.999 / 0.995 | 0.05 | 12 | 12 | 1.20 | 153.2 |
| 0.999 / 0.995 | 0.10 | 22 | 22 | 0.33 | 159.3 |
| 0.999 / 0.995 | 0.20 | 22 | 22 | 0.33 | 164.0 |
| 0.999 / 0.995 | 0.50 | 29 | 28 | 0.03 | 170.8 |
| 0.999 / 0.995 | 1.00 | 30 | 30 | 0.00 | 171.7 |
| 0.995 / 0.999 | 0 | 0 | 0 | 2.67 | 143.7 |
| 0.995 / 0.999 | 0.05 | 22 | 18 | 0.53 | 155.9 |
| 0.995 / 0.999 | 0.10 | 27 | 21 | 0.17 | 160.7 |
| 0.995 / 0.999 | 0.20 | 27 | 16 | 0.10 | 164.8 |
| 0.995 / 0.999 | 0.50 | 30 | 20 | 0.00 | 169.6 |
| 0.995 / 0.999 | 1.00 | 30 | 17 | 0.00 | 171.9 |
| 0.999 / 0.999 | 0 | 0 | 0 | 4.00 | 138.7 |
| 0.999 / 0.999 | 0.05 | 19 | 19 | 0.40 | 154.2 |
| 0.999 / 0.999 | 0.10 | 24 | 24 | 0.30 | 159.5 |
| 0.999 / 0.999 | 0.20 | 24 | 24 | 0.23 | 163.7 |
| 0.999 / 0.999 | 0.50 | 29 | 28 | 0.03 | 169.4 |
| 0.999 / 0.999 | 1.00 | 29 | 27 | 0.03 | 172.1 |

For `gamma=0.999, GAE=0.995`, the two most promising settings were checked with **new** action RNG seeds 20000–20019, giving another 60 episodes per setting (three trained models × 20 action seeds):

| Epsilon | Full clean / 60 | Full clean, no depletion / 60 |
| ---: | ---: | ---: |
| 0.50 | 59 | 59 |
| 1.00 | 60 | 56 |

Across both action-seed batches on those three models, epsilon 0.50 gave **88/90 full clean and 87/90 without depletion**; epsilon 1.00 gave **90/90 full clean and 86/90 without depletion**. The small depletion difference is not enough to establish a generally superior setting. The aggregate trend is clear: occasional non-argmax actions increase visited cells and break repeated deterministic routes. Fully sampling the policy best preserved zero dirt here, with a small depletion tradeoff in the validation batch.

These are diagnostic repeats on the **same training map**, using three training seeds selected because the baseline argmax failed. The ten `epsilon=0` repeats per model are identical deterministic rollouts, not independent trials. A stochastic evaluation should be labeled as such and reported alongside the unchanged last-model argmax result. None of these numbers establish robustness to new map layouts, random initial dirt maps, or other grid sizes. Selecting epsilon on this map and reporting it as a held-out result would be invalid.

Raw per-episode outcomes are in `action_selection_audit.json`; the independent action-seed batch is in `action_selection_validation.json`. The evaluator is `../../evaluate_stage1_14x14_discount_action_selection.py`.
