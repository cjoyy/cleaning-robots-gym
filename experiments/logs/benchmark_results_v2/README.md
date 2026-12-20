# Benchmark v2: PPO dan TRPO, static 14x14 sampai 50x50 (bobot model dan panduan evaluasi)

Berisi bobot hasil training Kaggle untuk **PPO dan TRPO**, grid **14, 20, 25, 40, 50**, **10 seed (0-9)** = **100 run**, tiap run
punya 4 checkpoint (10, 20, 30, 40 juta timestep). Training: 40 juta timestep, baterai awal diundi seragam 0-100 tiap episode.
Hasil lama (7 aksi, relokasi lama) ada di `../benchmark_results/` dan **tidak sebanding** dengan folder ini.

Konfigurasi static 14-50 (lihat `experiments/joy_benchmark/README.md`): 6 aksi (N, S, E, W, Clean, Charge; tanpa Stay), eksponen
reward global q = 0,5, `c_reloc` = 300, relokasi berlaku untuk **setiap aksi non-Charge yang berakhir di baterai 0** (di dock pun).
Energi dan horizon: 14: 2.000 langkah; 20: 4.000; 25: 6.500; 40: 10.000 (energi gerak/bersih 0,03/0,06); 50: 15.000 (0,02/0,04).

## Isi folder

| Path | Isi |
|---|---|
| `runs/<PPO atau TRPO>/<grid>x<grid>/seed_<n>/` | `checkpoint_10m/20m/30m/40m.zip`, `results.json` (evaluasi akhir dari Kaggle), `manifest.json`, `checkpoints.json`, `policy_eval.csv`, `final_argmax_eval.csv`, `learning_curve.csv` |
| `scripts/evaluate_checkpoints.py` | **Skrip evaluasi** (dipakai di bawah) |
| `figures/` | Gambar rujukan output (lihat bagian terakhir) |
| `tables/` | Tabel rujukan (hasil evaluasi penulis) |
| `contoh_output/` | Contoh format CSV keluaran skrip (2 model saja) |

## Cara menjalankan evaluasi

1. Clone repo, lalu dari **root repo** siapkan environment (CPU saja cukup):
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows; Linux/Mac: source .venv/bin/activate
   pip install numpy torch stable-baselines3==2.9.2 sb3-contrib==2.9.2 gymnasium
   ```
   Training memakai Python 3.13 (gymnasium 1.2.0, numpy 2.1.3, torch 2.11.0). Python 3.12 dan versi library yang lebih baru juga sudah dicoba dan hasilnya identik.
   Bobot PPO dimuat dengan `custom_objects` di dalam skrip, jadi tidak perlu diatur.
2. Uji cepat (sekitar 1 menit), harus mencetak `ppo,14,40m,argmax,...,39.57` seperti di `contoh_output/`:
   ```
   python experiments/logs/benchmark_results_v2/scripts/evaluate_checkpoints.py --algo ppo --grid 14 --seeds 0-1 --ckpt 40m --episodes 3 --workers 2 --out uji.csv
   ```
3. **Evaluasi utama (sampling) bobot 40 juta**, 20 episode per seed, ditambah argmax sebagai pembanding:
   ```
   python experiments/logs/benchmark_results_v2/scripts/evaluate_checkpoints.py --algo ppo trpo --grid 14 20 25 40 50 --seeds 0-9 --ckpt 40m --mode sample argmax --episodes 20 --workers 6 --out eval_40m.csv
   ```
4. **Checkpoint 10, 20, 30 juta** (sampling 5 episode per seed + argmax):
   ```
   python experiments/logs/benchmark_results_v2/scripts/evaluate_checkpoints.py --algo ppo trpo --grid 14 20 25 40 50 --seeds 0-9 --ckpt 10m 20m 30m --mode sample argmax --episodes 5 --workers 6 --out eval_10_20_30m.csv
   ```
   Perkiraan waktu di laptop 8 inti dengan `--workers 6`: perintah 3 sekitar 1 jam, perintah 4 sekitar 1,5 jam (grid 50x50 paling lama karena horizon 15.000 langkah). Kalau waktu terbatas, jalankan per grid dengan `--grid 14 20 25` dulu.

Catatan: evaluasi memakai peta tetap `map_seed` 2026 dan **baterai awal 100**. Argmax = aksi berpeluang tertinggi (1 episode, deterministik).
Sampling = aksi diundi dari distribusi kebijakan (cara PPO/TRPO dijalankan saat training); argmax sering macet di satu titik tanpa memori, jadi angka utama adalah sampling.

## Format output

Skrip menulis dua file:

1. `<out>.csv`: satu baris per episode. Kolom: `algo, grid, seed, ckpt, mode, episode, steps, initial_dirt, final_dirt, cleanliness_pct, remaining_pct, depletions, battery_out_events`.
   - **Kebersihan (`cleanliness_pct`) = 100 x (1 - sisa total level dirt / total level dirt awal)**, dihitung dari jumlah semua level dirt (1-3 per sel), bukan jumlah sel kotor, di langkah terakhir horizon.
   - `depletions` = jumlah langkah yang kena relokasi dan penalti `c_reloc` (termasuk loop di dock). `battery_out_events` = berapa kali baterai benar-benar habis (baterai sebelum langkah > 0 dan sesudahnya 0). Selisih keduanya menandakan loop di dock.
2. `<out>_ringkasan.csv`: satu baris per (algo, grid, ckpt, mode): rata-rata kebersihan lintas 10 seed (episode dirata-ratakan dulu per seed), std antar seed, min, maks, total depletion dan total battery-out dijumlah lintas seed (rata-rata per episode).

Yang diminta dikirim balik: kedua file CSV (`eval_40m*.csv`, `eval_10_20_30m*.csv`). Contoh format ada di `contoh_output/`.

## Angka rujukan (hasil evaluasi penulis, untuk mencocokkan)

Kebersihan sampling bobot 40 juta, rata-rata 10 seed (selengkapnya di `tables/tabel_sampling.md`):

| Grid | PPO | TRPO |
|---|---|---|
| 14x14 | 99,9% | 99,6% |
| 20x20 | 99,5% | 98,4% |
| 25x25 | 99,0% | 98,7% |
| 40x40 | 98,3% | 98,6% |
| 50x50 | 95,7% | 98,1% |

Argmax pembanding sangat berbeda (PPO 14x14 43%, TRPO 14x14 83%, selengkapnya di `tables/tabel_argmax_dan_pembanding.md`). Angka sampling bisa berbeda sedikit karena undian acak; argmax harus sama persis.

## Gambar rujukan

- Kebersihan sampling 40 juta: `figures/sampling_bar_kebersihan_40m.png`; per checkpoint: `figures/sampling_bar_kebersihan_per_checkpoint.png`
- Kebersihan argmax: `figures/argmax_bar_kebersihan_40m.png`, `figures/argmax_bar_kebersihan_per_checkpoint.png`
- Kondisi terakhir peta (seed terbaik dan terburuk tiap algoritma): `figures/sampling_kondisi_terakhir_<grid>x<grid>.png` dan `figures/argmax_kondisi_terakhir_<grid>x<grid>.png`
- Learning curve (rata-rata 10 seed, ±1 std): `figures/learning_curve_<grid>x<grid>.png` dan `figures/learning_curve_semua_grid.png`
