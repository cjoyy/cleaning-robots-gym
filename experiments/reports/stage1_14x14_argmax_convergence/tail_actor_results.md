# Actor/entropy tail stabilization: final 14×14 results

All three fixed-budget retraining runs completed at 40,001,536 transitions. The source hashes and manifests match the submitted code; `move_cost=0.005`, `stay_cost=0`, local observations, gamma 0.995, and GAE lambda 0.995 remained unchanged. During the final 25% of training, actor learning rate and entropy tapered to zero while critic learning rate followed the baseline schedule. This is a **combined stabilization package**; the experiment cannot attribute an effect separately to actor learning rate, entropy, or the separate optimizer parameter groups.

| Seed | Baseline last dirt / depletion | Tail last dirt / depletion | Runtime | Evaluations with 0 dirt and 0 depletion | Final suffix of successful evaluations |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 / 0 | **0 / 0** | 202.8 min | 8 | 5 |
| 6 | 2 / 0 | **2 / 1** | 227.0 min | 1 | 0 |
| 9 | 5 / 1 | **6 / 0** | 202.5 min | 6 | 0 |

The last-model deterministic argmax improved on seed 4 but failed to reach zero dirt on seeds 6 and 9. Seed 4 had a five-evaluation successful suffix, although its preceding ten evaluations also included dirt 1 and 2. Seeds 6 and 9 reached zero dirt at intermediate evaluations, then drifted again despite the tail taper. Entropy at the final update was exactly zero, and all models were evaluated at the full fixed budget without checkpoint selection.

Replay of each saved `last_model.zip` matched Kaggle dirt and depletion. Seed 4 finished cleaning at step 407 and selected `Stay` 715 times over the full episode. Seed 6 left two unvisited dirty cells and depleted once; seed 9 left six unvisited dirty cells with no depletion. Neither failed model selected `Stay`, and forbidding `Stay` during replay did not improve either result. The last ten evaluations of seed 6 left 1–6 dirt; seed 9 alternated between zero and 6 dirt, showing continuing route instability.

Ten sampled-action episodes per last model on the same fixed map all reached zero dirt (30/30), but only **15/30** did so without depletion: seed 4 **8/10**, seed 6 **0/10**, seed 9 **7/10**. This is a diagnostic on the training map and does not establish map generalization.

Conclusion: tapering actor learning rate and entropy at the end can preserve a successful argmax route for one selected seed, but it did **not** make argmax convergence robust across the three baseline failure seeds. A lower final entropy by itself is not evidence that the highest-probability route will cover the remaining dirty cells. Raw metrics and hashes are in `tail_actor_batch.json`; trajectories are in `tail_actor_trajectory_audit.json`; sampled results are in `tail_actor_stochastic_audit.json`.
