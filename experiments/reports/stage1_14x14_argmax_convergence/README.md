# Stage 1 14×14: stabilizing the last-model argmax policy

Two methods are tested separately on the diagnosed training seeds 4, 6, and 9. The fixed-map baseline has final dirt 2, 2, and 5 respectively (seed 9 has one depletion). The environment, local observation, `move_cost=0.005`, `stay_cost=0`, battery costs, and last-model argmax evaluation are unchanged. Neither method adds policy memory or an observation feature.

## A. Actor/entropy tail stabilization

Three new 40-million-transition PPO runs retrain from scratch with the baseline gamma, GAE, entropy start, learning rate start, and all PPO architecture settings. Through 75% of training the actor learning rate and entropy follow the baseline schedules. During the final 25%, actor learning rate and entropy are multiplied by a linear factor that reaches zero at the final update. The critic learning rate retains the baseline schedule. Actor and critic parameters use separate optimizer groups; both use the same optimizer class and initial hyperparameters. The last model at the full fixed budget is the primary result, not an intermediate checkpoint.

## B. Successful-route distillation after PPO

This is a **separate hybrid method**, not pure PPO. Each run starts from an existing baseline 14×14 **last model**. It samples 50 trajectories on the fixed training map, keeps those reaching zero dirt before any battery depletion, and chooses the shortest successful trajectory using a fixed rule. It then performs exactly 250 actor-only behavior-cloning updates at learning rate 3e-5, with fivefold example weight on moves into a currently visible dirty cell. The critic and environment are unchanged. The resulting final model after all 250 updates is reported; intermediate outcomes are diagnostics only. Because it trains from demonstrations chosen on the fixed map, performance there is not map generalization.

The precise run IDs, parent model hashes, and parameters are in `tail_actor_batch.json` and `distill_batch.json`. Source generators and training code are in `../../prepare_stage1_14x14_tail_actor.py`, `../../prepare_stage1_14x14_distill.py`, and `../../distill_stage1_14x14_last.py`. Final comparisons should include dirt, depletion, argmax trajectory coverage, and separately sampled-policy results on the same action seeds.

Both experiments are complete. See `tail_actor_results.md` and `distill_results.md` for the final-model outcomes and replay verification.
