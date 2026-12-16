# Benchmark Joy untuk lima algoritma

Unggah satu notebook dari [folder Kaggle](../kaggle/joy_benchmark/) dan pilih
`GRID`, `STAGE`, `SEEDS`, serta `RUN_TAG` di sel pengaturan. Gunakan CPU.
Untuk batch beberapa seed, isi `SEEDS` dengan seed yang muat dalam sesi.
`SMOKE_TEST=True` menjalankan 2.048 timestep dengan horizon 12. Run penuh
menetapkan `SMOKE_TEST=False`. Simpan output per seed dari `joy_benchmark/`.
Setiap seed membuat model baru, dengan observasi lokal 14 fitur dan tujuh
aksi diskret `N, S, E, W, Clean, Charge, Stay`.

| Grid | Static · timestep / horizon | Dynamic · timestep / horizon |
|---|---|---|
| 7×7 | 10 juta / 500 · snapshot latest | 10 juta / 500 · snapshot latest |
| 14×14 | 40 juta / 2.000 · baseline arsip Joy, energi rendah | 40 juta / 2.000 · Colab `eval1m` |
| 20×20 | 40 juta / 4.000 · baseline arsip Joy, energi rendah | 40 juta / 4.000 · konfigurasi baru |
| 25×25 | 40 juta / 6.500 · layout perluasan aturan 14×14 dan 20×20 | 40 juta / 6.500 · konfigurasi baru |
| 40×40 | 40 juta / 10.000 · resep baseline awal 50×50 dari nol | 40 juta / 10.000 · konfigurasi baru |
| 50×50 | 40 juta / 10.000 · baseline awal dari nol (`s1-50x50-discharge1p0-s0-10m`) | 40 juta / 10.000 · arsip `discharge1p0` |

Semua grid selain 7×7 memakai budget 40 juta timestep per seed; 7×7 tetap 10
juta. Bobot disimpan setiap 10 juta timestep sebagai `checkpoint_10m`,
`checkpoint_20m`, `checkpoint_30m`, dan `checkpoint_40m` (`.zip` untuk PPO,
TRPO, DQN, A2C dan `.pt` untuk SAC), selain `last_model`. Pada 7×7 hanya
`checkpoint_10m` yang ada dan sama dengan `last_model`. `checkpoints.json`
mencatat timestep aktual tiap file; PPO menuntaskan rollout terakhir, sehingga
nilainya sedikit di atas kelipatan 10 juta. Kurva dan metrik evaluasi berkala
tetap tersimpan di `policy_eval.csv`.

Nilai dasar reward Joy memakai penalti `remaining` dengan `alpha_global=20`,
`alpha_clean=15`, biaya Move/Clean/Charge/Stay `0.005/0.1/0.05/0`, dan biaya
blocked `0`. Penalti waste, dock-clean, dan full-charge masing-masing `2`,
away-charge `5`, serta relokasi `60`. Semua algoritma menerima reward dengan skala `0.01` saat training. Kurva
reward dan evaluasi memakai satuan reward mentah. Profil ini memakai kapasitas
baterai `100` dan seed peta `2026`.

- **Static 14×14, 20×20, 25×25.** Nilai dasar PPO dan reward mengikuti 7×7
  latest. Energi Move/Clean/Stay masing-masing `0.25/0.50/0.025`,
  `0.1225/0.245/0.01225`, dan `0.0784/0.1568/0.00784`. Run 14×14 dan 20×20
  mengikuti baseline arsip Joy (`s1-14x14-final7-ent003-np-s0-40m` dan
  `s1-20x20-final7-ent003-np-s0-40m`): 40 juta timestep, horizon 2.000 dan
  4.000. Layout memakai aturan *area-preserving* Joy: setiap obstacle 7×7
  menjadi blok pada grid besar. Dirt awal yang dihasilkan 157, 341, dan 534
  untuk 14×14, 20×20, dan 25×25, sama dengan angka di laporan. Run 25×25 tidak
  ada di arsip. Horizon 6.500 berasal dari tabel laporan, budget disamakan
  40 juta, dan layout memperluas aturan yang sama. Batch 14×14 static 40 juta di
  laporan lama dan retrain 8 juta adalah run berbeda.
- **Dynamic 20×20, 25×25, 40×40.** Layout 20×20 dan 25×25 memakai
  aturan blok yang sama dengan static. Layout 40×40 memakai lima obstacle 7×7
  latest. Move success `0.9`, dan batas energi Move/Clean/Stay
  7×7 dikali `(7/grid)^2`. Peluang spawn `0.01 × 43 / N_cleanable` mengikuti
  cara penskalaan pada dynamic 50×50. Charge tetap `U(4.5,5.5)`. Budget semua
  grid dynamic selain 7×7 adalah 40 juta.
  Spawn memakai sampling vektor dari runner Colab Joy. Peluang per sel sama
  dengan rumus di atas, dengan urutan pengambilan angka acak yang berbeda.
- **Static 40×40 dan 50×50.** Mengikuti baseline awal 50×50 dari nol
  (`s1-50x50-discharge1p0-s0-10m`): 40 juta timestep (baseline awal 10 juta), horizon 10.000, lima
  obstacle, energi Move/Clean/Stay `0.01/0.02/0.001`, `alpha_global=20`, dan
  hyperparameter PPO yang sama dengan 7×7 latest. Konfigurasi warm-start
  (1 epoch, clip 0.05, LR `3e-6 → 3e-7`, `alpha_global=40`) tidak dipakai karena
  Joy melaporkan warm-start tidak memperbaiki hasil. Arsip tidak memuat run
  40×40 dari nol, sehingga 40×40 memakai resep 50×50 dengan ukuran grid diganti.
  Baseline awal 50×50 menyisakan 1.723 dari 2.423 dirt.
- **Dynamic 14×14 dan 50×50.** Memakai konfigurasi dan logika spawn
  langsung dari runner Colab `eval1m` dan arsip `discharge1p0`. Profil
  14×14 memakai energi Move `U(0.225,0.275)` dan spawn `0.01`. Profil
  50×50 memakai energi Move `U(0.009,0.011)` dan spawn sekitar `0.000172414`.

PPO memakai 8 environment, rollout 256 per environment, batch 256,
4 epoch, clip 0.10, gamma dan GAE 0.995, target KL 0.01, max grad norm 0.5,
LR `1e-4 → 1e-6`, dan entropi `0.03 → 0.003` pada semua grid dan stage.

TRPO, DQN, A2C, dan SAC menggunakan konfigurasi awal yang dicatat di
[runner](runner.py) dan manifest masing-masing seed. Nilai ini belum melalui
tuning per algoritma. SAC memakai actor kategorikal, dua Q-network, target
Polyak, dan suhu entropi yang dipelajari. Ekspektasi target soft Bellman dan
loss actor dihitung atas semua aksi diskret. [Referensi SAC diskret](https://arxiv.org/abs/1910.07207)

Model terakhir diuji dengan `argmax`. Static memakai satu rollout per seed
training. Dynamic memakai 100 episode dari seed transisi `1000000–1000099`,
termasuk dynamic 50×50 (arsip aslinya hanya 20 episode). Simpan
`manifest.json`, `source_snapshot.py`, `learning_curve.csv`, `policy_eval.csv`,
`final_argmax_eval.csv`, `results.json`, dan model akhir untuk membandingkan
hasil. `last_model.pt` menyimpan actor, critic, target dan suhu SAC.

Notebook menyertakan sumber environment dan konfigurasi sehingga dapat
berjalan langsung di Kaggle. Setelah perubahan runner atau profil, regenerasi
dengan `python experiments/joy_benchmark/build_notebooks.py`. Tambahkan
`--check` untuk memverifikasi kelima file yang dihasilkan.
