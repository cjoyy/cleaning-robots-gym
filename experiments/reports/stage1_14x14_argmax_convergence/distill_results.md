# Successful-route distillation: final models

All three runs completed with the same environment, reward and local observation as the baseline. Each started from the corresponding baseline **last model**, sampled 50 candidate trajectories on the fixed training map, and then performed exactly 250 actor-only behavior-cloning updates from the shortest zero-dirt/depletion-free sampled trajectory. Final evaluation remains deterministic argmax of the **last** updated model.

| Seed | Baseline dirt / depletion | Distilled final dirt / depletion | Distilled evaluations at updates 50, 100, 150, 200 | Chosen route length |
| ---: | ---: | ---: | --- | ---: |
| 4 | 2 / 0 | **4 / 0** | 0, 2, 0, 2 dirt | 397 |
| 6 | 2 / 0 | **2 / 1** | 2, 2, 2, 2 dirt; one depletion each | 486 |
| 9 | 5 / 1 | **7 / 1** | 5, 5, 5, 7 dirt | 447 |

The final model was worse than baseline on seed 4 and 9, and gained a depletion on seed 6. Seed 4 reached zero dirt at updates 50 and 150, then drifted again by the fixed final update 250. Those intermediate results were not selected.

To check whether the actor actually learned the demonstration, we reconstructed the chosen sampled routes from the saved parent models and compared action argmax on the **demonstration observations**. Actor matches improved only slightly: seed 4 **360/397 → 364/397**, seed 6 **394/486 → 397/486**, seed 9 **363/447 → 367/447**. The first distilled-actor disagreement with its chosen successful route occurred at step **51**, **73**, and **6**, respectively. Moves directly into an adjacent dirty cell matched more often, but errors at other decisions still sent the deterministic rollout onto a different route. This explains why a lower imitation loss did not imply successful argmax execution.

The results reject this particular single-route, fixed-250-update distillation recipe as a reliable fix. They do not establish that all imitation or action-ranking methods fail. The actor-tail stabilization PPO runs are a separate experiment and must be assessed on their own final models.
