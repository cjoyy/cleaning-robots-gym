# Stage 1 14×14: gamma and GAE lambda

Nine retraining runs completed on the same fixed map and training seeds 4, 6, and 9 as the existing baseline. Each used 40,001,536 collected transitions, horizon 2,000, entropy 0.03→0.003, local observations, `move_cost=0.005`, and `stay_cost=0`. Only PPO gamma and/or GAE lambda changed. The selected seeds are baseline failures, so these numbers do not estimate performance over all training seeds or unseen maps.

| Gamma / GAE lambda | Seed 4 dirt / depletion | Seed 6 dirt / depletion | Seed 9 dirt / depletion | Mean final dirt | Total depletions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.995 / 0.995 (baseline) | 2 / 0 | 2 / 0 | 5 / 1 | 3.00 | 1 |
| 0.999 / 0.995 | 8 / 0 | 2 / 0 | 5 / 0 | 5.00 | 0 |
| 0.995 / 0.999 | 3 / 1 | 3 / 0 | 2 / 0 | 2.67 | 1 |
| 0.999 / 0.999 | 7 / 0 | 1 / 0 | 4 / 0 | 4.00 | 0 |

**Primary result:** none of the nine **last models** reached zero dirt. Raising gamma alone did not reduce final dirt on any selected seed and made seed 4 worse. Raising GAE lambda alone improved seed 9 but worsened seeds 4 and 6. Raising both improved seeds 6 and 9 relative to baseline while worsening seed 4. Thus a longer discount or GAE trace does not consistently resolve the missed-coverage problem.

The policy did reach zero dirt and zero depletion at an intermediate evaluation in eight of the nine runs. Gamma-only seed 4 never did; its best sampled evaluation left one dirt and had two depletions. Counts of intermediate zero-dirt/no-depletion evaluations, in seed order 4/6/9: gamma-only **0/5/3**, GAE-only **9/5/3**, both **6/1/5**. The subsequent last-model failures show late policy drift remains even when longer-horizon settings allow a successful route at some training step. Intermediate checkpoints remain diagnostic and were not selected as the reported model.

Training runtime in minutes, seed order 4/6/9: baseline **192.9/205.5/197.0**; gamma-only **175.9/185.1/171.6**; GAE-only **184.3/213.0/224.0**; both **222.3/137.3/218.3**. Runtime differences reflect runner variability and are not an algorithm speed claim.

The follow-up trajectory diagnosis is in `diagnosis.md`. All residual dirty cells were unvisited, eight of nine last models never chose `Stay`, and the no-`Stay` counterfactual did not improve final dirt. In 90 sampled episodes from the same nine last models, every episode reached zero dirt, although some depleted. This points to deterministic argmax route selection and coverage rather than a missing remaining-dirt penalty. Keep `move_cost` and `stay_cost` fixed in any follow-up.

Exact submission records, source hashes, metrics, and runtimes are in `batch.json`; downloaded evaluation curves, manifests, and results are under `../../logs/kaggle/stage1_14x14_discount_3seed/`.
