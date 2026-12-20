# Ringkasan benchmark baru (PPO, TRPO; 6 aksi, q=0,5, relokasi 300, baterai awal acak 0-100)

Kebersihan = 100 - sisa dirt (%) di langkah terakhir horizon, rata-rata 10 seed (std; min-maks).

## Kebersihan, argmax, baterai awal 100 (Kaggle)

| Grid | PPO | TRPO |
|---|---|---|
| 14x14 | 42.9% (±18.9; 25.2-95.7; n=10) | 82.8% (±30.9; 0.0-100.0; n=10) |
| 20x20 | 27.3% (±4.5; 22.1-38.1; n=10) | 66.8% (±29.4; 26.9-97.5; n=10) |
| 25x25 | 40.0% (±15.4; 14.9-66.8; n=10) | 57.2% (±32.5; 15.1-95.3; n=10) |
| 40x40 | 18.4% (±8.1; 1.3-30.9; n=10) | 52.9% (±30.7; 11.9-90.8; n=10) |
| 50x50 | 34.1% (±20.4; 10.3-64.9; n=10) | 35.1% (±24.1; 0.3-75.8; n=10) |

## Kebersihan, argmax, baterai awal acak (20 episode, Kaggle)

| Grid | PPO | TRPO |
|---|---|---|
| 14x14 | 29.1% (±24.0; 11.4-95.8; n=10) | 83.4% (±30.3; 0.0-99.4; n=10) |
| 20x20 | 5.9% (±2.0; 2.9-10.2; n=10) | 57.1% (±36.9; 8.4-97.4; n=10) |
| 25x25 | 40.5% (±16.9; 14.8-66.8; n=10) | 53.8% (±32.7; 3.2-93.0; n=10) |
| 40x40 | 15.4% (±9.4; 1.3-26.1; n=10) | 54.4% (±28.5; 9.3-88.1; n=10) |
| 50x50 | 35.9% (±17.3; 11.3-62.0; n=10) | 28.9% (±19.3; 0.3-67.9; n=10) |

## Kebersihan, sampling, baterai awal 100 (lokal, 3 episode)

| Grid | PPO | TRPO |
|---|---|---|
| 14x14 | 99.9% (±0.1; 99.6-100.0; n=10) | 99.8% (±0.3; 99.2-100.0; n=10) |
| 20x20 | 99.9% (±0.1; 99.7-100.0; n=10) | 98.2% (±1.7; 94.2-99.6; n=10) |
| 25x25 | 98.9% (±0.9; 96.6-99.9; n=10) | 99.0% (±0.9; 96.9-99.8; n=10) |
| 40x40 | 98.5% (±0.5; 98.0-99.4; n=10) | 98.1% (±1.7; 95.2-99.8; n=10) |
| 50x50 | 96.8% (±2.5; 92.0-99.6; n=10) | 98.0% (±2.4; 91.9-99.9; n=10) |

## Depletion, argmax, baterai awal 100 (total 10 seed / event baterai habis / jumlah seed dengan depletion)

| Grid | PPO total / event / seed>0 | TRPO total / event / seed>0 |
|---|---|---|
| 14x14 | 4 / 4.0 / 4 | 2 / 2.0 / 1 |
| 20x20 | 1 / 1.0 / 1 | 13 / 13.0 / 4 |
| 25x25 | 15 / 15.0 / 8 | 5415 / 16.0 / 3 |
| 40x40 | 3 / 3.0 / 3 | 55 / 55.0 / 9 |
| 50x50 | 44 / 44.0 / 4 | 54 / 54.0 / 10 |

## Depletion, argmax, baterai awal acak (rata-rata per episode, dijumlah 10 seed; Kaggle)

| Grid | PPO total / event / seed>0 | TRPO total / event / seed>0 |
|---|---|---|
| 14x14 | 1 / - / 4 | 3 / - / 3 |
| 20x20 | 1 / - / 4 | 9 / - / 3 |
| 25x25 | 15 / - / 8 | 5606 / - / 5 |
| 40x40 | 5 / - / 3 | 55 / - / 10 |
| 50x50 | 61 / - / 5 | 69 / - / 10 |

## Depletion, sampling, baterai awal 100 (rata-rata per episode, dijumlah 10 seed; lokal)

| Grid | PPO total / event / seed>0 | TRPO total / event / seed>0 |
|---|---|---|
| 14x14 | 1 / 0.7 / 2 | 0 / 0.0 / 0 |
| 20x20 | 1 / 1.3 / 4 | 0 / 0.0 / 0 |
| 25x25 | 1 / 1.0 / 2 | 3 / 3.3 / 2 |
| 40x40 | 12 / 12.0 / 2 | 6 / 6.3 / 7 |
| 50x50 | 63 / 62.7 / 5 | 55 / 55.3 / 9 |

Verifikasi: selisih argmax baterai 100 Kaggle vs lokal maksimum 0.000 poin persen pada 100 model.
## Per checkpoint, argmax, baterai awal 100

| Grid | Algoritma | kebersihan 10 juta | kebersihan 20 juta | kebersihan 30 juta | kebersihan 40 juta | depletion 10 juta | depletion 20 juta | depletion 30 juta | depletion 40 juta |
|---|---|---|---|---|---|---|---|---|---|
| 14x14 | PPO | 42.3% (n=10) | 48.3% (n=10) | 59.0% (n=10) | 42.9% (n=10) | 8 | 3 | 4 | 4 |
| 14x14 | TRPO | 42.3% (n=10) | 55.5% (n=10) | 75.7% (n=10) | 82.8% (n=10) | 3 | 0 | 0 | 2 |
| 20x20 | PPO | 42.0% (n=10) | 31.4% (n=10) | 35.3% (n=10) | 27.3% (n=10) | 3314 | 3278 | 4 | 1 |
| 20x20 | TRPO | 44.5% (n=10) | 68.3% (n=10) | 75.2% (n=10) | 66.8% (n=10) | 4 | 9 | 4 | 13 |
| 25x25 | PPO | 46.0% (n=10) | 36.7% (n=10) | 40.0% (n=10) | 40.0% (n=10) | 21 | 10 | 13 | 15 |
| 25x25 | TRPO | 28.7% (n=10) | 48.7% (n=10) | 44.7% (n=10) | 57.2% (n=10) | 11 | 7 | 9 | 5415 |
| 40x40 | PPO | 19.3% (n=10) | 25.2% (n=10) | 20.6% (n=10) | 18.4% (n=10) | 17 | 14 | 8 | 3 |
| 40x40 | TRPO | 43.7% (n=10) | 55.5% (n=10) | 44.5% (n=10) | 52.9% (n=10) | 83 | 78 | 56 | 55 |
| 50x50 | PPO | 34.4% (n=10) | 26.7% (n=10) | 28.1% (n=10) | 34.1% (n=10) | 57 | 56 | 49 | 44 |
| 50x50 | TRPO | 41.5% (n=10) | 46.3% (n=10) | 49.7% (n=10) | 35.1% (n=10) | 95 | 79 | 56 | 54 |
