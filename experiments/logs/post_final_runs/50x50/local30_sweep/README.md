# Sweep PPO static dan dynamic 50×50

Semua run memakai seed peta 2026, 15 obstacle, horizon 10.000 langkah, baterai
300, dan observasi lokal 14 fitur. Setiap seed dilatih dari awal. Static
memakai transisi deterministik. Dynamic memakai gerakan, energi, dan dirt
stokastik. Konfigurasi tepat setiap run ada di `manifest.json`.

| Fase | Budget per seed | Seed training | Static | Dynamic |
|---|---:|---|---|---|
| Screening | 5 juta | 0, 1 | [6 profil](static/screen/) | [6 profil](dynamic/screen/) |
| Confirm | 10 juta | 2–9 | [6 profil](static/confirm/) | [6 profil](dynamic/confirm/) |
| Pilot `local30` | 20 juta | 3, 4, 9 | [Pilot static](static/pilot20m/local30/) | [Pilot dynamic](dynamic/pilot20m/local30/) |

Enam profil sweep adalah `baseline`, `alpha10`, `alpha40`, `charge10`,
`gamma999`, dan `local30`. Nama folder mengikuti konfigurasi di manifest,
termasuk dua pasang ZIP dynamic yang nama unduhannya tertukar.

## Hasil model akhir

Angka adalah rata-rata antar-seed training. Static memakai satu rollout
argmax per model pada peta tetap. Dynamic memakai 20 rollout per model pada
screening dan 100 pada confirm serta pilot. Depletion dihitung per episode
10.000 langkah.

| Confirm 10 juta | Static · dirt akhir | Static · depletion | Dynamic · rata-rata dirt sepanjang episode | Dynamic · depletion |
|---|---:|---:|---:|---:|
| `baseline` | 2.402,50 | 0,13 | 31,69% | 0,84 |
| `alpha10` | 2.417,00 | 0,00 | 32,86% | 0,00 |
| `alpha40` | 2.374,75 | 0,38 | 31,55% | 0,90 |
| `charge10` | 2.312,38 | 0,75 | 28,82% | 5,02 |
| `gamma999` | 2.376,38 | 0,25 | 31,74% | 0,75 |
| `local30` | 1.392,63 | 21,63 | 21,29% | 32,54 |

Untuk perbandingan berpasangan pada seed 3, 4, dan 9, rata-rata dirt akhir
static `local30` berubah dari 1.547,67 pada 10 juta menjadi 1.709,00 pada 20
juta. Rata-rata dirt dynamic berubah dari 21,37% menjadi 21,60%, dengan
depletion 32,68 menjadi 31,36 per episode. Kedua budget memakai jadwal
learning rate dan entropi yang disesuaikan dengan panjang run.

## Membaca dan menjalankan ulang

Setiap folder profil berisi `task.json`, `train.py`, dan folder `seed_*`.
Folder seed memuat manifest, snapshot sumber, learning curve, policy eval,
dan hasil akhir. Static juga mencatat diagnostik critic. Dynamic menyimpan
`final_argmax_eval.csv` dengan baris per episode.

Luncurkan training melalui [notebook Kaggle](../../../../kaggle/stage50_numpy_sweep.ipynb).
Arsip unduhan asli `output.zip` berada di folder profil pada salinan lokal.
Buka `last_model.zip` dari dalam arsip itu dengan `experiments/viewer.py`
bersama manifest dan snapshot sumber. Arsip pilot juga memuat checkpoint
setiap kira-kira satu juta timestep.
