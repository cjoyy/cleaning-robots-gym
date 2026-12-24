# Benchmark Joy untuk lima algoritma

[Appendix benchmark](../../docs/benchmark-appendix.md) memuat hasil
kontrol static dan rincian encoding observasi.

Untuk run baru dengan layout atau dinamika kustom, gunakan
[notebook configurable](../kaggle/joy_benchmark/cleaning_robot.ipynb).
Bawaannya adalah PPO dynamic pada grid 14×14. Pengaturan mencakup obstacle,
dock, posisi awal, dirt awal dan hotspot, serta terminasi episode.
Untuk menggunakan preset yang sama dari Python:

```python
import gymnasium as gym
import cleaning_robots_gym

with gym.make("CleaningRobots-v1", scenario="static", grid_size=14) as env:
    observation, info = env.reset(seed=2026)
```

Ganti `scenario` menjadi `"dynamic"` untuk preset stokastik. Kedua preset paket
memakai baterai awal seragam dan mengembalikan reward mentah. Untuk training
dengan skala reward benchmark, kalikan reward dengan `0.01`.

Untuk memakai runner per algoritma, unggah notebook dari [folder Kaggle](../kaggle/joy_benchmark/) dan pilih
`GRID`, `STAGE`, `SEEDS`, serta `RUN_TAG` di sel pengaturan. Gunakan CPU.
Untuk batch beberapa seed, isi `SEEDS` dengan seed yang muat dalam sesi.
`SMOKE_TEST=True` menjalankan 2.048 timestep dengan horizon 12. Run penuh
menetapkan `SMOKE_TEST=False`. Simpan output per seed dari `joy_benchmark/`.
Setiap seed membuat model baru, dengan observasi lokal 14 fitur. Semua profil
memakai tujuh aksi diskret `N, S, E, W, Clean, Charge, Stay`.

| Grid | Static · timestep / horizon | Dynamic · timestep / horizon |
|---|---|---|
| 7×7 | 10 juta / 500 · layout arsip, aturan benchmark terbaru | 10 juta / 500 · static + transisi dynamic |
| 14×14 | 40 juta / 2.000 · baseline arsip Joy, energi rendah | 40 juta / 2.000 · static + transisi dynamic |
| 20×20 | 40 juta / 4.000 · baseline arsip Joy, energi rendah | 40 juta / 4.000 · static + transisi dynamic |
| 25×25 | 40 juta / 6.500 · konfigurasi baru | 40 juta / 6.500 · static + transisi dynamic |
| 40×40 | 40 juta / 10.000 · resep baseline awal 50×50 dari nol, energi `0.03/0.06` | 40 juta / 10.000 · static + transisi dynamic |
| 50×50 | 40 juta / 15.000 · baseline awal dari nol (`s1-50x50-discharge1p0-s0-10m`), energi `0.02/0.04` | 40 juta / 15.000 · static + transisi dynamic |

**Baterai awal notebook per algoritma (static 14×14 sampai 50×50).** Bawaan profil `100` (titik tunggal). Isi
`INITIAL_BATTERY = (0., 100.)` di sel pengaturan notebook untuk mengundi baterai awal seragam tiap
episode (paper: `b₀ ~ P_B`). Peta dirt tetap ditentukan `map_seed`; seed reset hanya mengundi baterai.
Static 7×7 dan semua profil dynamic memakai `(0., 100.)`. Dengan baterai acak, evaluasi static memakai 5 episode validasi dan 20 episode final (baterai berbeda),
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

**Jumlah update DQN dan SAC.** DQN memakai `train_freq=4`, `gradient_steps=1` dengan 8 environment (1 update
per 32 transisi) dan SAC 1 update per langkah vektor (1 update per 8 transisi), di bawah praktik lazim
(1/4 dan 1). Ini keterbatasan hasil DQN/SAC, static maupun dynamic.

**Berhenti lebih awal (pilot).** `STOP_AT` juga berlaku untuk PPO, TRPO, A2C, dan DQN: training berhenti di timestep itu,
sedangkan jadwal learning rate dan entropi tetap dihitung terhadap budget 40 juta.

**Melanjutkan PPO/TRPO.** `RESUME_DIR` menunjuk folder seed bagian pertama. Bobot dan state optimizer diambil
dari `last_model.zip`, jumlah timestep dari `results.json`, lalu training berjalan sampai 40 juta. Episode
dimulai baru dengan seed `seed + 1_000_003`, jadi hasilnya tidak identik bit per bit dengan run tanpa putus.

**SAC dalam dua bagian.** SAC butuh sekitar 8 jam per 20 juta timestep, jadi 40 juta tidak muat dalam satu
sesi Kaggle. Run SAC dibagi dua:

1. Bagian 1: `STOP_AT = 20_000_000`. Training berhenti di 20 juta, menyimpan `checkpoint_10m`,
   `checkpoint_20m`, `last_model.pt` dan `resume_state.pt`.
2. Bagian 2: `RESUME_DIR` menunjuk folder seed bagian 1 (yang berisi `resume_state.pt`). Training
   dilanjutkan dari 20 juta sampai 40 juta, lalu menyimpan `checkpoint_30m`, `checkpoint_40m` dan hasil
   akhir. Folder output bagian 2 sudah lengkap: log dan checkpoint bagian 1 disalin ke dalamnya.

`resume_state.pt` menyimpan jaringan, ketiga optimizer, `alpha`, seluruh replay buffer (100 ribu transisi)
dan state RNG, sehingga yang berubah hanya episode yang sedang berjalan: setelah dilanjutkan, environment
di-reset dan memakai seed baru (`seed + 1_000_003`). Baris `policy_eval.csv` pada timestep 20 juta muncul dua
kali (evaluasi checkpoint dan evaluasi akhir bagian 1). Resume hanya untuk satu seed per notebook.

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

- tujuh aksi, `Stay` tetap ada. Permintaan dosen: `Stay` dikembalikan setelah
  sempat dibuang pada run pertama versi ini (benchmark v2: enam aksi). `Stay`
  tidak bergerak, tidak membersihkan, tidak mengisi, `stay_cost=0`, dan
  menguras baterai `stay_energy` (10% energi Move);
- `remaining_exponent=0.5`, sehingga komponen global menjadi
  `-alpha_global * (D / (Dmax * N_clean))^0.5`. Nilai `1` mengembalikan rumus
  paper. Run 50×50 Joy dengan nilai ini (`crossscale_followup_v2`,
  `s1-50x50-e001-sqrt-s0-10m`) menyisakan 180 dirt tanpa depletion;
- `relocation_cost=300`;
- aturan relokasi tidak lagi bergantung pada posisi robot: setiap aksi selain
  `Charge` (gerak, gerak ke dinding, `Clean`, dan `Stay`) yang membuat baterai
  menjadi 0 memindahkan robot ke dock dan kena `relocation_cost`, juga di dock.
  Di paper, indikator relokasi `b̄=0 ∧ ḡ≠g_D` menjadi `b̄=0 ∧ a≠Charge`;
- `relocation_battery=5`: setelah relokasi baterai diisi 5% (sama dengan satu
  langkah `Charge`), tidak lagi 0. Robot dengan baterai 0 tidak bisa bertindak,
  sedangkan 100% akan membuat depletion menjadi jalan pintas (teleport ke dock dan
  isi penuh sekaligus) sehingga `Charge` tidak perlu dipelajari. Transisi paper:
  `g' = g_D`, `b' = b_reloc`, `r -= c_reloc`.
  Aturan ini berlaku untuk seluruh ukuran grid pada profil static dan dynamic.

Hasil benchmark 200 run sebelum penyesuaian ini memakai notebook dengan tujuh
aksi, `remaining_exponent=1`, dan `relocation_cost=60`. Run PPO/TRPO di
`logs/benchmark_results_v2/` memakai enam aksi dan relokasi ke baterai 0
(versi pertengahan), jadi juga tidak sebanding dengan notebook versi ini.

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

**Dynamic 7×7 sampai 50×50.** Mengambil profil static grid yang sama (peta `map_seed` 2026, horizon,
hyperparameter, seed, budget training, dari bobot acak) lalu menambah transisi stokastik
(`dynamic_transitions()` di `build_notebooks.py`):

- Slip: gerak yang valid gagal dengan peluang 0,2 (`movement_success_probability=0.8`); robot tetap di
  tempat, energi tetap terpakai. Tabel rencana di issue menyebut 0,1; 0,2 dipilih belakangan.
- Konsumsi Move/Clean/Stay = (energi static / 1,116) × m(b) × U(0,95; 1,05), m(b) naik linear dari 1,0
  (penuh) ke 1,25 (kosong).
- Pengisian CC-CV: +5 sampai 80%, lalu turun linear sampai +1,5 di 100%.
- Dirt baru: tiap sel bebas kena dengan peluang `0,18 / N_cleanable` per langkah; tambahan
  bobot × U(0, 1), maksimum 3; bobot 1 / 0,6 / 0,3 / 0 untuk dirt 0, <1,2, <2,4, ≥2,4.
- `relocation_cost=1000` (static 300), baterai setelah relokasi 5%, baterai awal U(0, 100).

Nilai return static dan dynamic tidak bisa dibandingkan langsung karena `c_reloc` berbeda.

PPO memakai 8 environment, rollout 256 per environment, batch 256,
4 epoch, clip 0.10, gamma dan GAE 0.995, target KL 0.01, max grad norm 0.5,
LR `1e-4 → 1e-6`, dan entropi `0.03 → 0.003` pada semua grid dan stage.

TRPO, DQN, A2C, dan SAC menggunakan konfigurasi awal yang dicatat di
[runner](runner.py) dan manifest masing-masing seed. Nilai ini belum melalui
tuning per algoritma. SAC memakai actor kategorikal, dua Q-network, target
Polyak, dan suhu entropi yang dipelajari. Ekspektasi target soft Bellman dan
loss actor dihitung atas semua aksi diskret. [Referensi SAC diskret](https://arxiv.org/abs/1910.07207)

Runner menguji model terakhir dengan `argmax`. Pada run penuh dengan
baterai acak, evaluator runner memakai 20 episode final. Simpan
`manifest.json`, `source_snapshot.py`, `learning_curve.csv`, `policy_eval.csv`,
`final_argmax_eval.csv`, `results.json`, dan model akhir untuk membandingkan
hasil. `last_model.pt` menyimpan actor, critic, target dan suhu SAC.

Tabel static paper memakai evaluasi checkpoint dari [arsip v3](../logs/benchmark_results_v3/eval/eval_primary.csv).
Protokolnya menggunakan sepuluh episode per training seed, dengan sampling
untuk PPO, TRPO, A2C, dan SAC serta argmax untuk DQN. Label `battery=random`
mencatat kondisi evaluasi. Untuk mengetahui batas baterai saat training,
lihat `manifest.json` masing-masing run.
[Ringkasan dynamic](../baselines/comparison.md) masih berupa pilot, dengan
checkpoint 20M untuk PPO, TRPO, dan SAC serta 40M untuk A2C dan DQN. Kedua CSV
dynamic learned-policy per episode belum tersedia. Agregat paper mencakup
grid 14×14 sampai 50×50.

Notebook menyertakan sumber environment dan konfigurasi sehingga dapat
berjalan langsung di Kaggle. Setelah perubahan runner atau profil, regenerasi
dengan `python experiments/joy_benchmark/build_notebooks.py`. Tambahkan
`--check` untuk memverifikasi kelima file yang dihasilkan.
Untuk notebook configurable, gunakan
`python experiments/joy_benchmark/build_single_notebook.py --check`.
