# Konfigurasi PPO per ukuran grid

**7×7 adalah acuan utama untuk perbandingan antaralgoritma.** 4×4 menyediakan
baseline tambahan dengan protokol final yang sama. Untuk grid lebih besar,
status tiap konfigurasi mengikuti bukti evaluasinya.

Joy mengonfirmasi bahwa konfigurasi lintas grid mengikuti baseline 7×7 latest,
dengan perubahan yang disebutkan pada masing-masing eksperimen. Untuk retrain
14×14, 20×20, dan 25×25, nilai dasar yang tidak disebut sebagai perubahan dapat
dipakai sebagai acuan kerja berdasarkan konfirmasi tersebut. Manifest asli tiap
run tetap diperlukan untuk memverifikasi konfigurasi persis dan membedakan
baseline dari ablasinya.

## Nilai reward function

Konfigurasi `remaining` yang terverifikasi menghitung reward global
`−alpha_global × dirt_setelah_update / (Dmax × jumlah_sel_cleanable)`.
Aksi `Clean` yang berhasil menambah `alpha_clean × dirt_removed / Dmax` dan
membayar biaya Clean. `Dmax=3`. Biaya dan penalti di bawah dikurangkan dari
reward mentah. Saat training, PPO mengalikan total reward dengan `0.01`.

| Parameter | Nilai dasar yang terverifikasi |
|---|---:|
| `alpha_global` / `alpha_clean` | `20 / 15` |
| `move_cost` / `clean_cost` / `charge_cost` / `stay_cost` | `0.005 / 0.1 / 0.05 / 0` |
| `blocked_move_penalty` | `0` |
| `waste_penalty` / `dock_clean_penalty` / `full_charge_penalty` | `2 / 2 / 2` |
| `away_charge_penalty` | `5` |
| `relocation_cost` | `60` |
| `remaining_exponent` / `global_completion_bonus` / `stagnation_beta`, pada runner static yang menyediakan parameter ini | `1 / 0 / 0` |

| Grid dan run | Reward yang tercatat | Sumber |
|---|---|---|
| 7×7 static / dynamic final | Semua nilai dasar di atas. | [Static](../final_runs/latest/static_7x7/seed_0/manifest.json) · [Dynamic](../final_runs/latest/dynamic_7x7/seed_0/manifest.json) |
| 14×14 static, retrain 8 juta | `alpha_global=20`, `move_cost=0.005`, `stay_cost=0`, skala `0.01`. Formula dan parameter reward lainnya belum diverifikasi untuk run ini. Konfigurasi lengkap batch 40 juta juga belum tersedia. | Laporan eksperimen, tabel baseline retrain lintas grid |
| 14×14 dynamic, pilot Colab 20 juta | Semua nilai dasar di atas. | [Task Colab](../../colab/s2-14x14-s3-eval1m-20m/task.json) |
| 20×20 static, retrain 16 juta | `alpha_global=20`, `move_cost=0.005`, `stay_cost=0`, skala `0.01`. Formula dan parameter reward lainnya belum diverifikasi untuk run ini. | Laporan eksperimen, tabel baseline retrain lintas grid |
| 25×25 static, retrain 26 juta | `alpha_global=20`, `move_cost=0.005`, `stay_cost=0`, skala `0.01`. Formula dan parameter reward lainnya belum diverifikasi untuk run ini. | Laporan eksperimen, tabel baseline retrain lintas grid |
| 40×40 static, transfer | Semua nilai dasar di atas. | [Manifest](../kaggle/nomemory4050_v1/s1-40-local14-vf0p5-s2/nomemory4050/40x40/s1-40-local14-vf0p5-s2/manifest.json) |
| 50×50 static, warm-start energi rendah | Nilai dasar dengan `alpha_global=40` dan `alpha_clean=15`. | [Task](../../kaggle/s1-50-a40-e005-r1024-seed3/task.json) |
| 50×50 dynamic, energi rendah | Semua nilai dasar di atas. | [Manifest](../kaggle/scale50_tuning/s2-50x50-discharge1p0-s0-10m/scale_discharge/50x50/s2-50x50-discharge1p0-s0-10m/manifest.json) |
| 50×50 `local30` static / dynamic | Nilai dasar dengan `alpha_global=20` dan `alpha_clean=30`. | [Task static](50x50/local30_sweep/static/confirm/local30/task.json) · [Task dynamic](50x50/local30_sweep/dynamic/confirm/local30/task.json) |

Untuk 20×20, 25×25, dan 40×40 dynamic, belum ada konfigurasi pembanding
yang terverifikasi di arsip ini. Sumber baris laporan adalah
`Experiment_Report_Static_and_Dynamic_Cleaning.odt`.

## Nilai hyperparameter PPO per run

Rollout pada tabel dihitung per environment. Semua baris di tabel memakai
8 environment, batch 256, `gamma=0.995` dan `gae_lambda=0.995`.
Target KL `0.01` dan max gradient norm `0.5` terverifikasi pada runner yang
ada di repo. Untuk retrain static 14×14, 20×20, dan 25×25, laporan belum
mencantumkan kedua nilai tersebut.

| Grid dan run | Timestep / horizon | Rollout / epoch / clip | Learning rate | Entropy coefficient |
|---|---|---|---|---|
| 7×7 static / dynamic final | `10 juta / 500` | `256 / 4 / 0.10` | `1e-4 → 1e-6` | `0.03 → 0.003` |
| 14×14 static, retrain energi rendah | `8 juta / 2.000` | `256 / 4 / 0.10` | `1e-4 → 1e-6` | `0.03 → 0.003` |
| 14×14 dynamic, pilot Colab | `20 juta / 2.000` | `256 / 4 / 0.10` | `1e-4 → 1e-6` | `0.03 → 0.003` |
| 20×20 static, retrain energi rendah | `16 juta / 4.000` | `256 / 4 / 0.10` | `1e-4 → 1e-6` | `0.03 → 0.003` |
| 25×25 static, retrain energi rendah | `26 juta / 6.500` | `256 / 4 / 0.10` | `1e-4 → 1e-6` | `0.03 → 0.003` |
| 40×40 static, transfer | `+2 juta / 10.000` | `256 / 1 / 0.05` | `3e-6 → 3e-7` | `0.01` tetap |
| 50×50 static, warm-start energi rendah | `+2 juta / 10.000` | `1024 / 1 / 0.05` | `3e-6 → 3e-7` | `0.005` tetap |
| 50×50 dynamic, energi rendah | `10 juta / 10.000` | `256 / 4 / 0.10` | `1e-4 → 1e-6` | `0.03 → 0.003` |
| 50×50 `local30` static / dynamic | `10 juta / 10.000` pada confirm | `256 / 4 / 0.10` | `1e-4 → 1e-6` | `0.03 → 0.003` |

Pilot transfer 40×40 menggunakan `vf_coef=0.5`. Kandidat warm-start static
50×50 energi rendah menggunakan `vf_coef=0.05`. Tanda `+` berarti budget
tambahan setelah memuat parent. Hasil 14×14 static 40 juta berasal dari batch
berbeda, sehingga baris retrain 8 juta hanya berlaku untuk batch tersebut.

## Status per grid

| Grid | Static | Dynamic |
|---|---|---|
| 3×3 | Sweep reward, observasi, dan biaya gerak. Belum ada konfigurasi final yang ditetapkan. [Arsip](3x3/README.md) | Belum ada baseline final di indeks ini. |
| 4×4 | **Final**, 3 juta timestep per seed, horizon 500. 10/10 seed mencapai 0 dirt dan 0 depletion. [Manifest](../final_runs/latest/static_4x4/seed_0/manifest.json) | **Final**, 5 juta per seed, horizon 500. 97,97% sel hampir bersih dan 0 depletion dalam 1.000 episode. [Manifest](../final_runs/latest/dynamic_4x4/seed_0/manifest.json) |
| 7×7 | **Final**, 10 juta per seed, horizon 500. 10/10 seed mencapai 0 dirt dan 0 depletion. [Manifest](../final_runs/latest/static_7x7/seed_0/manifest.json) | **Final**, 10 juta per seed, horizon 500. 95,86% sel hampir bersih dan 0 depletion dalam 1.000 episode. [Manifest](../final_runs/latest/dynamic_7x7/seed_0/manifest.json) |
| 14×14 | **Kandidat dari laporan.** Baseline 40 juta, horizon 2.000, sensor 3×3. 5/10 model terakhir mencapai 0/0. Varian energi rendah 8 juta menghasilkan 6/0, 1/0, 6/0. Manifest batch static belum ada di arsip ini. | **Kandidat dari laporan.** Batch dari awal mencatat dirt akhir 11,59, near-clean 88,46%, dan 3 depletion total dalam 1.000 episode. Arsip Colab memuat pilot kecepatan 20 juta untuk seed 3 dan 4. [Pilot Colab](14x14/README.md) |
| 20×20 | **Kandidat dari laporan.** Baseline 16 juta, horizon 4.000, sensor 3×3, energi rendah. Sisa rata-rata 18,6 dari 341 dirt, 0 depletion pada 10 seed. Sensor 4×4 mencapai 0/0 pada satu checkpoint 11 juta dan berakhir 8/0. Manifest belum ada di arsip ini. | Belum ada baseline final yang terverifikasi di arsip ini. |
| 25×25 | **Kandidat dari laporan.** Baseline energi rendah 26 juta, horizon 6.500. Tiga model terakhir menghasilkan 155/2, 17/2, dan 36/0. Manifest belum ada di arsip ini. | Belum ada baseline final yang terverifikasi di arsip ini. |
| 30×30 / 35×35 | **Pilot dari laporan.** 30×30 mencatat 679/0 pada satu run. Run 35×35 dihentikan. Belum ada konfigurasi final yang terverifikasi. | Belum ada baseline final yang terverifikasi di arsip ini. |
| 40×40 | **Pilot transfer.** Seed 2 melanjutkan parent 50×50 selama 2 juta timestep, horizon 10.000. Hasil 118/0. [Run](../kaggle/nomemory4050_v1/s1-40-local14-vf0p5-s2/nomemory4050/40x40/s1-40-local14-vf0p5-s2/) | Belum ada baseline final yang terverifikasi di arsip ini. |
| 50×50 | **Stress test.** Pada sweep baterai 300, `local30` unggul dalam kebersihan model akhir confirm 10 juta. Pada setup energi rendah, run warm-start terbaik menyisakan 15 dirt. [Arsip](50x50/README.md) | **Stress test.** `local30` unggul dalam kebersihan model akhir confirm 10 juta pada sweep baterai 300. Run energi rendah mencatat 13,94% rata-rata dirt pada satu seed training. [Arsip](50x50/README.md) |

Pasangan angka `dirt/depletion` memakai evaluasi `argmax` dengan horizon penuh.
Entri bertanda “dari laporan” bersumber dari `Experiment_Report_Static_and_Dynamic_Cleaning.odt`,
bagian “Kelanjutan eksperimen lintas grid”. Angka dari laporan tersebut dicatat
sebagai referensi hingga task, runner, dan manifest batch yang tepat tersedia.
Untuk dynamic 7×7, baris final mengikuti arsip `final_runs/latest`, yaitu 10 juta
timestep dan horizon 500. Catatan historis juga membahas batch 15 juta dan
horizon 2.000 dengan penalti aksi yang berbeda. Untuk retrain static energi
rendah, laporan mencatat energi Move/Clean/Stay `0.25/0.50/0.025` pada 14×14,
`0.1225/0.245/0.01225` pada 20×20, dan `0.0784/0.1568/0.00784` pada 25×25.
Angka tersebut khusus varian energi rendah.

## Hasil pembanding untuk enam grid

Tabel memakai evaluasi `argmax` model terakhir. Dirt static adalah sisa di
akhir episode. Untuk dynamic, `near-clean` adalah rata-rata fraksi sel dengan
dirt ≤ 0,15 sepanjang episode. Satuan depletion dicantumkan di setiap baris.

| Grid | Hasil static | Hasil dynamic |
|---|---|---|
| 7×7 | **10/10** seed mencapai 0 dirt dan 0 depletion. [Hasil](../final_runs/latest/static_7x7/) | **1,82** dirt akhir rata-rata, **95,86%** near-clean, **0** depletion dalam 1.000 episode (10 seed training). [Hasil](../final_runs/latest/dynamic_7x7/) |
| 14×14 | Baseline 40 juta timestep. **5/10** seed mencapai 0 dirt dan 0 depletion. Lima model lain menyisakan **1, 1, 2, 2, dan 5** dari 157 dirt awal. | Batch dari awal. **11,59** dirt akhir rata-rata, **88,46%** near-clean, **3** depletion total dalam 1.000 episode. |
| 20×20 | Sensor 3×3, 16 juta timestep. Rata-rata **18,6 dari 341** dirt tersisa, rentang **4–42** dan **0** depletion pada 10 seed. | Hasil belum tersedia. |
| 25×25 | 26 juta timestep. Seed yang selesai menghasilkan **155/2, 17/2, dan 36/0** dalam satuan dirt akhir/depletion, dari 534 dirt awal. | Hasil belum tersedia. |
| 40×40 | Pilot transfer dari parent 50×50. **118** dirt tersisa dan **0** depletion pada seed 2. [Hasil](../kaggle/nomemory4050_v1/s1-40-local14-vf0p5-s2/nomemory4050/40x40/s1-40-local14-vf0p5-s2/results.json) | Hasil belum tersedia. |
| 50×50 | `local30`, baterai 300, confirm 10 juta timestep. **1.392,63** dirt akhir dan **21,63** depletion rata-rata per episode pada 8 seed. [Hasil](50x50/local30_sweep/static/confirm/local30/) | `local30`, konfigurasi dynamic baterai 300, 10 juta timestep. **21,29%** rata-rata dirt ternormalisasi sepanjang episode, **63,21%** near-clean, dan **32,54** depletion per episode, dari 800 episode pada 8 seed training. [Hasil](50x50/local30_sweep/dynamic/confirm/local30/) |

Hasil 14×14, 20×20, dan 25×25 di tabel berasal dari laporan eksperimen.
Untuk 50×50, konfigurasi energi rendah punya hasil tersendiri. Static
warm-start mencapai **15 dirt** dan **0 depletion** pada seed terbaik, dengan
**112,2 dirt** rata-rata pada lima seed lanjutan. Dynamic energi rendah
mencapai **13,94%** rata-rata dirt ternormalisasi, **75,56%** near-clean, dan
**1** depletion per episode pada 20 episode dari satu seed training.
[Static energi rendah](../../README_STAGE1_CONSOLIDATED.md) ·
[Dynamic energi rendah](../kaggle/scale50_tuning/s2-50x50-discharge1p0-s0-10m/scale_discharge/50x50/s2-50x50-discharge1p0-s0-10m/)

## Hyperparameter PPO acuan 4×4 dan 7×7

Keempat kelompok final memakai nilai yang sama berikut ini. Budget per grid
dan stage tercantum pada tabel di atas.

| Parameter | Nilai |
|---|---|
| Inisialisasi | Dari awal, seed training `0–9` |
| Environment paralel / thread Torch | `8` / `1` |
| `n_steps` / total transisi per rollout | `256` per environment / `2.048` |
| `batch_size` / `n_epochs` | `256` / `4` |
| Learning rate | Linear `1e-4 → 1e-6` sepanjang budget |
| `ent_coef` | Linear `0.03 → 0.003` sepanjang budget |
| `gamma` / `gae_lambda` | `0.995` / `0.995` |
| `clip_range` / `target_kl` / `max_grad_norm` | `0.1` / `0.01` / `0.5` |
| Arsitektur | Actor `14–128–128–7`, critic `14–128–128–1`, Tanh, parameter terpisah, inisialisasi ortogonal |
| Skala reward training | `0.01` dikalikan ke reward lingkungan. Evaluasi mencatat reward mentah. |
| Evaluasi berkala / model yang dilaporkan | Setiap `50.000` transisi / model terakhir dengan `argmax` |

Sumber implementasi PPO: [snapshot static 7×7](../final_runs/latest/static_7x7/seed_0/source_snapshot.py)
dan [snapshot dynamic 7×7](../final_runs/latest/dynamic_7x7/seed_0/source_snapshot.py).

### Environment 4×4 dan 7×7

| Parameter | Static | Dynamic C1 |
|---|---|---|
| Peluang move berhasil jika tile tujuan valid | `1.0` | `0.9` |
| Energi Move / Clean / Stay | `1 / 2 / 0.1` | `U(0.9,1.1) / U(1.8,2.2) / U(0.08,0.12)` |
| Daya per Charge di dock | `5` | `U(4.5,5.5)` |
| Dirt baru | Tidak tumbuh | Peluang `0.01` per sel per langkah, increment `U(0,0.05)` × bobot kategori `[1, 0.6, 0.3, 0]` |

Keduanya memakai seed peta `2026`, dock `(1,1)`, baterai awal dan kapasitas
`100`, `Dmax=3`, dirt awal dengan probabilitas level `[0.45, 0.25, 0.20, 0.10]`,
dan `Clean` menghapus maksimal satu unit. Reward global memakai dirt tersisa
setelah update langkah dan `alpha_global=20`. Komponen cleaning memakai
`alpha_clean=15`. Biaya Move/Clean/Charge/Stay adalah `0.005/0.1/0.05/0`,
penalti blocked `0`, waste/dock-clean/full-charge `2` masing-masing,
away-charge `5`, dan relokasi `60`. Koordinat obstacle ada di snapshot.

## Konfigurasi pilot yang bisa dilacak

| Pilot | Parameter yang perlu dibedakan dari acuan PPO |
|---|---|
| 14×14 dynamic Colab | 20 juta timestep, horizon 2.000, seed 3/4. Hyperparameter PPO inti mengikuti tabel acuan. Energi Move `U(0.225,0.275)`, Clean `U(0.45,0.55)`, Stay `U(0.02,0.03)`, Charge `U(4.5,5.5)`. Spawn `0.01` per sel per langkah. Frekuensi evaluasi `1.000.000` untuk `eval1m` dan `200.000` untuk `spawn_vector`. Gunakan file pilot untuk mereproduksi run tersebut. [Task](../../colab/s2-14x14-s3-eval1m-20m/task.json) · [Args](../../colab/s2-14x14-s3-eval1m-20m/launch_args.json) |
| 40×40 static transfer | Parent 50×50, seed 2, 2 juta timestep tambahan, horizon 10.000. Rollout `256`, `1` epoch, clip `0.05`, `vf_coef=0.5`, LR `3e-6 → 3e-7`, entropi `0.01` tetap. `alpha_global=20`, `alpha_clean=15`. [Trainer](../../kaggle/s1-40-local14-vf0p5-s2/train.py) |
| 50×50 static energi rendah | Warm-start dari parent yang sama, 2 juta timestep tambahan, horizon 10.000. Rollout `1024`, `1` epoch, clip `0.05`, `vf_coef=0.05`, LR `3e-6 → 3e-7`, entropi `0.005` tetap. `alpha_global=40`, `alpha_clean=15`. Baterai `100`, energi Move/Clean/Stay `0.005/0.01/0.0005`. [Protokol](../../README_STAGE1_CONSOLIDATED.md) · [Trainer](../../kaggle/s1-50-a40-e005-r1024-seed3/train.py) |
| 50×50 dynamic energi rendah | Seed 0, 10 juta timestep, horizon 10.000. Hyperparameter PPO inti mengikuti tabel acuan. Baterai `100`, energi Move `U(0.009,0.011)`, Clean `U(0.018,0.022)`, Stay `U(0.0008,0.0012)`, `alpha_global=20`, `alpha_clean=15`. Evaluasi akhir 20 episode. [Manifest dan evaluasi](../kaggle/scale50_tuning/s2-50x50-discharge1p0-s0-10m/scale_discharge/50x50/s2-50x50-discharge1p0-s0-10m/) |
| 50×50 `local30` static dan dynamic | Dari awal, 10 juta timestep untuk seed `2–9` atau 20 juta untuk pilot seed `3,4,9`, horizon 10.000. Hyperparameter PPO inti mengikuti tabel acuan. Baterai `300`, 15 obstacle, `alpha_global=20`, `alpha_clean=30`, penalti relokasi `60`. Lihat `task.json` masing-masing stage untuk energi dan dirt. [Arsip dan hasil](50x50/local30_sweep/README.md) |

## Protokol perbandingan dengan algoritma lain

1. **Gunakan environment dari `source_snapshot.py` dan `config` dalam
   `manifest.json`.** Bekukan layout, dock, dirt awal, gerakan, energi,
   reward, dan horizon. Snapshot final menghasilkan observasi lokal 14 fitur
   dalam `[-1, 1]` dan indeks aksi `N, S, E, W, Clean, Charge, Stay`. Pertahankan
   juga urutan aksi dan aturan episode yang terpotong karena horizon.
2. **Samakan anggaran dan evaluasi.** Untuk 7×7, jalankan baseline static dan
   dynamic masing-masing dengan target 10 juta transisi per seed dan seed
   training `0–9`. Catat jumlah transisi aktual karena beberapa algoritma
   menuntaskan rollout terakhir. Gunakan policy greedy pada model terakhir.
   Static memakai satu rollout per model pada peta tetap. Dynamic memakai
   seed transisi `1000000–1000099` untuk setiap model.
3. **Tuning parameter optimizer sesuai algoritma.** Jadwal dan parameter di
   tabel merupakan baseline PPO. Tentukan learning rate, eksplorasi, replay
   buffer, atau parameter update yang relevan untuk tiap algoritma dengan
   anggaran tuning yang setara. Gunakan varian yang mendukung tujuh aksi
   diskret jika membandingkan SAC.
4. **Laporkan metrik environment.** Untuk static, laporkan dirt akhir,
   full-clean tanpa depletion, dan depletion. Untuk dynamic, laporkan
   rata-rata normalized dirt selama episode, fraksi sel hampir bersih
   (dirt `≤ 0.15`), dan depletion. Tambahkan hasil antar-seed, bukan hanya
   seed terbaik.
