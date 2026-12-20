# Benchmark Joy untuk lima algoritma

Unggah satu notebook dari [folder Kaggle](../kaggle/joy_benchmark/) dan pilih
`GRID`, `STAGE`, `SEEDS`, serta `RUN_TAG` di sel pengaturan. Gunakan CPU.
Untuk batch beberapa seed, isi `SEEDS` dengan seed yang muat dalam sesi.
`SMOKE_TEST=True` menjalankan 2.048 timestep dengan horizon 12. Run penuh
menetapkan `SMOKE_TEST=False`. Simpan output per seed dari `joy_benchmark/`.
Setiap seed membuat model baru, dengan observasi lokal 14 fitur. Static
14×14 sampai 50×50 memakai enam aksi diskret `N, S, E, W, Clean, Charge`;
7×7 dan semua profil dynamic tetap memakai tujuh aksi dengan `Stay`.

| Grid | Static · timestep / horizon | Dynamic · timestep / horizon |
|---|---|---|
| 7×7 | 10 juta / 500 · snapshot latest | 10 juta / 500 · snapshot latest |
| 14×14 | 40 juta / 2.000 · baseline arsip Joy, energi rendah | 40 juta / 2.000 · Colab `eval1m` |
| 20×20 | 40 juta / 4.000 · baseline arsip Joy, energi rendah | 40 juta / 4.000 · konfigurasi baru |
| 25×25 | 40 juta / 6.500 · konfigurasi baru | 40 juta / 6.500 · konfigurasi baru |
| 40×40 | 40 juta / 10.000 · resep baseline awal 50×50 dari nol, energi `0.03/0.06` | 40 juta / 10.000 · konfigurasi baru |
| 50×50 | 40 juta / 15.000 · baseline awal dari nol (`s1-50x50-discharge1p0-s0-10m`), energi `0.02/0.04` | 40 juta / 10.000 · arsip `discharge1p0` |

**Baterai awal (static 14×14 sampai 50×50).** Bawaan profil `100` (titik tunggal). Isi
`INITIAL_BATTERY = (0., 100.)` di sel pengaturan notebook untuk mengundi baterai awal seragam tiap
episode (paper: `b₀ ~ P_B`). Peta dirt tetap ditentukan `map_seed`; seed reset hanya mengundi baterai.
Dengan baterai acak, evaluasi memakai 5 episode validasi dan 20 episode final (baterai berbeda),
ditambah satu evaluasi baterai penuh di `final_argmax_full_battery_eval.csv` dan kunci
`final_argmax_full_battery` di `results.json`, agar sebanding dengan run baterai tetap.

Layout obstacle: 7×7 memakai layout arsip (5 obstacle, 10,2%). Grid 14×14
sampai 50×50, static maupun dynamic, memakai layout *tersebar* yang dibuat
`scattered_layout()` di `build_notebooks.py`: sel tunggal, tidak ada dua obstacle
yang bersebelahan, dibagi merata dengan seed 2026, sel dock `(1,1)` dan sekitarnya
kosong, dan semua sel bebas terjangkau dari dock. Jumlah obstacle 14, 28, 44, 112,
dan 175 untuk grid 14, 20, 25, 40, dan 50 (sekitar 7,0% sel). Ini menggantikan layout
blok *area-preserving* Joy (14/20/25) dan lima obstacle 7×7 yang dipakai ulang pada
40×40 dan 50×50. Akibatnya hasil lama pada grid 14 sampai 50 tidak sebanding dengan
run baru.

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

**Penyesuaian static 14×14 sampai 50×50.** Analisis rollout 102 model 40 juta
(grid 25, 40, 50, konfigurasi di atas) menunjukkan tiga masalah. Policy argmax
macet pada aksi yang tidak mengubah observasi, terutama `Stay` (57–81% episode
pada 25×25). Depletion di 40×40 dan 50×50 tidak lebih mahal daripada berjalan
pulang ke dock, karena relokasi sama dengan teleport gratis. Penalti sisa dirt
juga hampir hilang saat dirt tinggal sedikit. Karena itu profil static
14×14 sampai 50×50 memakai:

- enam aksi, tanpa `Stay`. Dirt static tidak bertambah, sehingga menunggu tidak
  pernah berguna. `Stay` adalah indeks terakhir, jadi indeks aksi lain tetap;
- `remaining_exponent=0.5`, sehingga komponen global menjadi
  `-alpha_global * (D / (Dmax * N_clean))^0.5`. Nilai `1` mengembalikan rumus
  paper. Run 50×50 Joy dengan nilai ini (`crossscale_followup_v2`,
  `s1-50x50-e001-sqrt-s0-10m`) menyisakan 180 dirt tanpa depletion;
- `relocation_cost=300`;
- aturan relokasi tidak lagi bergantung pada posisi robot: setiap aksi selain
  `Charge` yang membuat baterai menjadi 0 kena `relocation_cost`, juga di dock.
  Setelah depletion robot ada di dock dengan baterai 0, sehingga gerak keluar,
  gerak ke dinding, maupun `Clean` kena penalti lagi dan `Charge` menjadi satu-satunya
  aksi tanpa penalti. Di paper, indikator relokasi `b̄=0 ∧ ḡ≠g_D` menjadi `b̄=0`.
  Aturan ini diterapkan pada environment static 14×14 sampai 50×50 di kelima
  notebook; 7×7 dan profil dynamic belum memakainya.

Hasil benchmark 200 run sebelum penyesuaian ini memakai notebook dengan tujuh
aksi, `remaining_exponent=1`, dan `relocation_cost=60`.

- **Static 14×14, 20×20, 25×25.** Nilai dasar PPO dan reward mengikuti 7×7
  latest. Energi Move/Clean/Stay masing-masing `0.25/0.50/0.025`,
  `0.1225/0.245/0.01225`, dan `0.0784/0.1568/0.00784`. Run 14×14 dan 20×20
  mengikuti baseline arsip Joy (`s1-14x14-final7-ent003-np-s0-40m` dan
  `s1-20x20-final7-ent003-np-s0-40m`): 40 juta timestep, horizon 2.000 dan
  4.000, tetapi dengan layout tersebar (lihat di atas), jadi bukan lagi layout blok
  arsip. Dirt awal pada peta seed 2026 menjadi 163, 357, dan 558 untuk 14×14,
  20×20, dan 25×25 (angka laporan lama 157, 341, 534 memakai layout blok). Run 25×25
  tidak ada di arsip. Horizon 6.500 berasal dari tabel laporan dan budget disamakan
  40 juta. Batch 14×14 static 40 juta di laporan lama dan retrain 8 juta adalah run
  berbeda.
- **Dynamic 20×20, 25×25, 40×40.** Layout memakai layout tersebar yang sama dengan
  static pada grid yang sama. Move success `0.9`, dan batas energi Move/Clean/Stay
  7×7 dikali `(7/grid)^2`. Peluang spawn `0.01 × 43 / N_cleanable` mengikuti
  cara penskalaan pada dynamic 50×50. Charge tetap `U(4.5,5.5)`. Budget semua
  grid dynamic selain 7×7 adalah 40 juta.
  Spawn memakai sampling vektor dari runner Colab Joy. Peluang per sel sama
  dengan rumus di atas, dengan urutan pengambilan angka acak yang berbeda.
- **Static 40×40 dan 50×50.** Mengikuti baseline awal 50×50 dari nol
  (`s1-50x50-discharge1p0-s0-10m`): 40 juta timestep (baseline awal 10 juta),
  layout tersebar (112 obstacle di 40×40, 175 di 50×50), `alpha_global=20`, dan
  disesuaikan setelah analisis baterai: dengan energi arsip `0.01/0.02/0.001` dan horizon 10.000
  satu baterai penuh cukup untuk menyapu seluruh grid (0,59 baterai di 40×40, 0,92 di 50×50), sehingga
  `Charge` tidak pernah dipelajari dan muncul loop di dock. Profil sekarang memakai energi Move/Clean
  `0.03/0.06` dan horizon 10.000 (40×40), `0.02/0.04` dan horizon 15.000 (50×50). Satu sapuan
  minimal butuh ±1,8 baterai, setara 14×14 sampai 25×25 (1,7–1,8). Horizon 50×50 dinaikkan karena
  langkah minimal ±4.600 hampir separuh horizon lama dan perjalanan charging menambah langkah.
  Hyperparameter PPO sama dengan 7×7 latest. Konfigurasi warm-start
  (1 epoch, clip 0.05, LR `3e-6 → 3e-7`, `alpha_global=40`) tidak dipakai karena
  Joy melaporkan warm-start tidak memperbaiki hasil. Arsip tidak memuat run
  40×40 dari nol, sehingga 40×40 memakai resep 50×50 dengan ukuran grid diganti.
  Dirt awal pada layout tersebar: 1.487 (40×40) dan 2.260 (50×50). Baseline awal 50×50
  dengan lima obstacle menyisakan 1.723 dari 2.423 dirt dan tidak sebanding.
- **Dynamic 14×14 dan 50×50.** Memakai konfigurasi dan logika spawn
  langsung dari runner Colab `eval1m` dan arsip `discharge1p0`. Profil
  14×14 memakai energi Move `U(0.225,0.275)` dan spawn `0.01`. Profil
  50×50 memakai energi Move `U(0.009,0.011)` dan spawn `0.01 × 43 / N_cleanable`
  (sekitar `0.000185` pada layout tersebar; arsip memakai `0.000172414` untuk lima obstacle).
  Layout kedua profil ini diganti dengan layout tersebar, bukan lagi layout bawaan
  runner arsipnya.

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
