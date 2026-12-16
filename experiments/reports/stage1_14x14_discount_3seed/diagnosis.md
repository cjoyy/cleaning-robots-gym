# Diagnosis perilaku Stage 1 14×14: gamma dan GAE

## Replay last model argmax

Replay menggunakan bobot `last_model.zip`, kode environment dan konfigurasi task yang sama seperti training, serta horizon 2.000. Dirt akhir dan depletion dari kesembilan replay cocok dengan `results.json` Kaggle. Semua 31 sel yang masih kotor di seluruh sembilan run **belum pernah dimasuki**. Dalam delapan run tidak ada satu pun aksi `Stay`; hanya gamma-only seed 9 memakai `Stay` (278 kali). Melarang `Stay` hanya saat replay tidak mengubah dirt akhir pada run mana pun. Jadi kegagalan baru ini terutama merupakan **pemilihan rute dan cakupan**, bukan jebakan `Stay`.

| Gamma / GAE | Seed | Dirt akhir | Sel kotor tidak dikunjungi | Sel kotor sempat terlihat di 3×3 | Sel yang dapat dibersihkan dan dikunjungi / 175 | Langkah pembersihan terakhir | `Stay` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.999 / 0.995 | 4 | 8 | 7 | 6 | 128 | 359 | 0 |
| 0.999 / 0.995 | 6 | 2 | 2 | 2 | 147 | 447 | 0 |
| 0.999 / 0.995 | 9 | 5 | 5 | 5 | 132 | 405 | 278 |
| 0.995 / 0.999 | 4 | 3 | 3 | 3 | 143 | 539 | 0 |
| 0.995 / 0.999 | 6 | 3 | 3 | 3 | 138 | 450 | 0 |
| 0.995 / 0.999 | 9 | 2 | 2 | 2 | 150 | 484 | 0 |
| 0.999 / 0.999 | 4 | 7 | 4 | 2 | 135 | 348 | 0 |
| 0.999 / 0.999 | 6 | 1 | 1 | 1 | 145 | 350 | 0 |
| 0.999 / 0.999 | 9 | 4 | 4 | 4 | 136 | 351 | 0 |

Here “visible” means the residual cell was within the policy's local 3×3 window at least once during the rollout; visibility does not imply the policy selected a path into it. Dirt units and dirty-cell counts differ because a cell can contain two units. In total, **28 of the 31 residual cells were visible at least once**. After the last cleaning action, only one residual cell was ever in the local window of any run. The remaining 1,461–1,652 steps were largely repeated routes through already visited areas, despite the persistent global remaining-dirt penalty. The penalty is a training reward, not a directional observation.

Concrete example: gamma-only seed 6 visited position **(9,5)** 40 times while cell **(9,4)** still had one unit of dirt. The dirt was cardinally adjacent and visible, but the argmax action was **East on all 40 visits**, moving away from it. At sampled visits, the policy assigned roughly 0.11–0.22 probability to West, enough for occasional stochastic exploration but never enough to beat East under argmax. This establishes a route-selection error even when local dirt is available to the actor.

In a branch counterfactual at the first such visit (step 444), forcing **one West move** from (9,5) to (9,4), then returning to the same last-model argmax policy for the rest of the episode, changed final dirt from **2 to 0** with **zero depletion**. This is a diagnostic intervention, not an achieved result by the unmodified policy. It demonstrates that at least this failure can hinge on a single action ranking rather than a missing ability to finish the rest of the route.

## Stochastic replay of the same last models

For each model, ten fixed action-sampling RNG seeds 10000–10009 were replayed on the same fixed map. All **90/90** sampled episodes from the nine ablation models reached zero dirt, versus **0/9** last-model argmax rollouts. Zero dirt **without depletion** was 29/30 for gamma-only, 24/30 for GAE-only, and 25/30 for both; the baseline last models gave 12/30 on the same ten sampling seeds. These are paired diagnostic rollouts on one map and three selected training seeds, not estimates of generalization to unseen maps. Sampling can break deterministic route cycles, but does not guarantee depletion-free operation.

## Interpretation and next test

Longer discounting did not make the preferred argmax route consistently cover the remaining cells. The models retain useful nonmaximal actions, but PPO optimizes expected return of a sampled policy while the primary metric uses deterministic argmax. Increasing gamma/GAE alone does not close that evaluation gap. The original local observation also cannot distinguish all-clean from remote-dirt states when the local 3×3, position and battery are identical; no global observation or memory was added here.

The **fixed-policy inference ablation** is now complete in `action_selection_results.md`. Mixing argmax with categorical policy sampling increased coverage and often broke deterministic route cycles. If deterministic argmax is a hard requirement, a later training method must explicitly stabilize or improve the argmax route; a higher gamma/GAE trace by itself has failed this test. Reward and action costs stayed fixed.

Raw trajectory summaries, residual coordinates, local visibility, and no-`Stay` counterfactuals are in `trajectory_audit.json`. Sampled results are in `stochastic_audit.json` and `baseline_stochastic_audit.json`. Replay code is `../../audit_stage1_14x14_discount_trajectory.py`.
