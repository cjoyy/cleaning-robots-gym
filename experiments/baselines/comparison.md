# Baseline vs RL

Sisa dirt = % dari kapasitas seluruh grid pada step terakhir (makin kecil makin baik). Return = jumlah reward mentah satu episode (makin besar makin baik); hanya sebanding di dalam setting yang sama.

## Static 14x14

| Metode | Sisa dirt mean % | median % | Depletion/episode | Return |
|---|---|---|---|---|
| Heuristik sapu | 0.0 | 0.0 | 0.00 | -2,394 |
| TRPO 40M | 0.1 | 0.0 | 0.02 | -3,737 |
| PPO 40M | 0.0 | 0.0 | 0.04 | -4,487 |
| A2C 40M | 0.3 | 0.2 | 0.20 | -6,101 |
| SAC 40M | 15.2 | 15.6 | 0.28 | -16,732 |
| DQN 40M | 16.0 | 14.1 | 9.34 | -19,275 |
| Random | 24.2 | 24.3 | 33.30 | -32,029 |

## Static 20x20

| Metode | Sisa dirt mean % | median % | Depletion/episode | Return |
|---|---|---|---|---|
| Heuristik sapu | 0.0 | 0.0 | 0.00 | -4,857 |
| TRPO 40M | 0.5 | 0.3 | 0.01 | -11,017 |
| PPO 40M | 0.2 | 0.2 | 0.08 | -11,431 |
| A2C 40M | 1.5 | 0.9 | 0.05 | -16,468 |
| SAC 40M | 16.9 | 15.0 | 1.59 | -36,084 |
| DQN 40M | 21.0 | 19.2 | 10.29 | -41,620 |
| Random | 25.2 | 24.9 | 29.30 | -54,148 |

## Static 25x25

| Metode | Sisa dirt mean % | median % | Depletion/episode | Return |
|---|---|---|---|---|
| Heuristik sapu | 0.0 | 0.0 | 0.00 | -7,553 |
| TRPO 40M | 0.3 | 0.3 | 0.07 | -16,592 |
| PPO 40M | 0.3 | 0.2 | 0.02 | -18,925 |
| A2C 40M | 1.2 | 0.7 | 0.00 | -25,160 |
| SAC 40M | 15.7 | 15.8 | 0.80 | -56,270 |
| DQN 40M | 23.8 | 23.4 | 3.55 | -65,477 |
| Random | 25.1 | 25.4 | 28.80 | -82,553 |

## Static 40x40

| Metode | Sisa dirt mean % | median % | Depletion/episode | Return |
|---|---|---|---|---|
| Heuristik sapu | 0.0 | 0.0 | 0.00 | -18,974 |
| TRPO 40M | 0.3 | 0.3 | 2.47 | -32,767 |
| PPO 40M | 0.4 | 0.4 | 0.00 | -35,841 |
| A2C 40M | 1.2 | 1.0 | 2.02 | -44,467 |
| SAC 40M | 20.3 | 19.9 | 5.48 | -95,782 |
| DQN 40M | 25.6 | 25.7 | 10.03 | -109,712 |
| Random | 26.6 | 26.5 | 12.20 | -120,061 |

## Static 50x50

| Metode | Sisa dirt mean % | median % | Depletion/episode | Return |
|---|---|---|---|---|
| Heuristik sapu | 0.0 | 0.0 | 0.00 | -28,497 |
| PPO 40M | 0.7 | 0.4 | 1.38 | -56,054 |
| TRPO 40M | 2.7 | 1.1 | 4.79 | -63,766 |
| A2C 40M | 8.8 | 6.7 | 0.00 | -99,920 |
| SAC 40M | 18.8 | 18.8 | 7.53 | -136,989 |
| DQN 40M | 24.6 | 25.3 | 10.05 | -156,715 |
| Random | 25.7 | 25.4 | 13.10 | -176,013 |

## Dynamic 14x14

| Metode | Sisa dirt mean % | median % | rata-rata sepanjang episode % | Depletion/episode | Return |
|---|---|---|---|---|---|
| TRPO 20M | 2.4 | 2.3 | 5.8 | 0.01 | -7,228 |
| Heuristik sapu | 3.9 | 3.9 | 7.6 | 0.00 | -8,773 |
| A2C 40M | 4.5 | 2.6 | 8.2 | 0.18 | -9,209 |
| PPO 20M | 2.8 | 2.7 | 6.4 | 2.02 | -9,885 |
| SAC 20M | 17.0 | 17.1 | 19.1 | 0.00 | -16,511 |
| DQN 40M | 25.6 | 24.2 | 23.7 | 0.03 | -18,755 |
| Random | 40.7 | 41.2 | 35.2 | 33.80 | -58,954 |

## Dynamic 20x20

| Metode | Sisa dirt mean % | median % | rata-rata sepanjang episode % | Depletion/episode | Return |
|---|---|---|---|---|---|
| TRPO 20M | 2.5 | 2.4 | 6.1 | 0.06 | -14,591 |
| Heuristik sapu | 3.3 | 3.1 | 7.7 | 0.00 | -17,188 |
| PPO 20M | 3.0 | 3.0 | 6.6 | 2.32 | -17,960 |
| A2C 40M | 9.6 | 8.8 | 14.2 | 1.45 | -27,658 |
| SAC 20M | 20.9 | 21.3 | 22.3 | 0.30 | -36,517 |
| DQN 40M | 44.9 | 44.8 | 37.3 | 0.24 | -59,677 |
| Random | 40.6 | 40.8 | 36.2 | 27.70 | -78,801 |

## Dynamic 25x25

| Metode | Sisa dirt mean % | median % | rata-rata sepanjang episode % | Depletion/episode | Return |
|---|---|---|---|---|---|
| Heuristik sapu | 3.8 | 3.7 | 7.3 | 0.00 | -27,444 |
| PPO 20M | 3.1 | 3.1 | 6.5 | 2.45 | -27,955 |
| TRPO 20M | 7.1 | 2.5 | 9.5 | 0.82 | -30,356 |
| A2C 40M | 4.5 | 3.2 | 8.8 | 0.89 | -31,736 |
| SAC 20M | 21.0 | 22.2 | 22.8 | 2.89 | -62,881 |
| DQN 40M | 37.9 | 34.8 | 33.1 | 5.08 | -83,542 |
| Random | 40.8 | 40.5 | 36.4 | 31.60 | -115,017 |

## Dynamic 40x40

| Metode | Sisa dirt mean % | median % | rata-rata sepanjang episode % | Depletion/episode | Return |
|---|---|---|---|---|---|
| TRPO 20M | 3.2 | 3.2 | 9.0 | 1.09 | -45,869 |
| Heuristik sapu | 3.0 | 3.0 | 10.0 | 0.00 | -47,611 |
| PPO 20M | 3.8 | 3.8 | 9.9 | 1.13 | -49,719 |
| A2C 40M | 4.9 | 4.6 | 11.3 | 0.14 | -53,778 |
| SAC 20M | 22.1 | 22.7 | 24.8 | 4.95 | -100,255 |
| DQN 40M | 37.0 | 37.5 | 34.2 | 7.29 | -128,588 |
| Random | 37.6 | 37.9 | 35.3 | 14.40 | -140,806 |

## Dynamic 50x50

| Metode | Sisa dirt mean % | median % | rata-rata sepanjang episode % | Depletion/episode | Return |
|---|---|---|---|---|---|
| Heuristik sapu | 2.8 | 2.8 | 9.8 | 0.00 | -70,787 |
| TRPO 20M | 3.7 | 3.5 | 9.4 | 1.37 | -71,267 |
| A2C 40M | 5.4 | 5.4 | 11.4 | 0.87 | -82,809 |
| PPO 20M | 6.3 | 4.9 | 11.8 | 3.21 | -87,004 |
| SAC 20M | 23.2 | 23.0 | 25.2 | 6.99 | -151,985 |
| DQN 40M | 33.5 | 32.2 | 31.7 | 7.38 | -179,477 |
| Random | 36.3 | 36.4 | 34.2 | 13.60 | -200,338 |
