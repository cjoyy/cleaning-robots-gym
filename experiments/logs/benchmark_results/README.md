# Hasil benchmark PPO, TRPO, DQN, A2C (static, 6 ukuran grid)

Hasil evaluasi dari run Kaggle notebook `experiments/kaggle/joy_benchmark/*.ipynb`
(lihat `experiments/joy_benchmark/README.md`). SAC tidak termasuk.

- Cakupan: 4 algoritma x 6 grid (7, 14, 20, 25, 40, 50) x 10 seed (0-9) = 240 run, stage static.
- Budget: 7x7 10 juta timestep; grid lain 40 juta timestep dengan checkpoint 10/20/30/40 juta.
- Evaluasi: aksi argmax (deterministik), 1 episode pada peta `map_seed` 2026, model akhir untuk 7x7
  dan checkpoint 10/20/30/40 juta untuk grid lain.
- Horizon evaluasi: 1x (asli), 1/2x, dan 2x dari `max_steps` tiap grid.

| Grid | 7 | 14 | 20 | 25 | 40 | 50 |
|---|---|---|---|---|---|---|
| Horizon 1x (langkah) | 500 | 2.000 | 4.000 | 6.500 | 10.000 | 10.000 |

## Isi folder

| Folder | Isi |
|---|---|
| `tables/` | Tabel ringkasan (sisa dirt, berhasil, depletion) per grid, bobot, dan horizon. `tabel_half_asli_2x.*` adalah tabel utama. |
| `figures/` | Learning curve (rata-rata 10 seed, area +-1 std) dan bar chart sisa dirt per bobot x horizon. |
| `data/` | Hasil evaluasi per seed dan checkpoint (CSV) untuk tiap horizon. `eval_horizon_1x.csv` memuat horizon asli. |
| `runs/` | `manifest.json`, `results.json`, `policy_eval.csv`, `final_argmax_eval.csv`, `checkpoints.json` per run. `runs/index.csv` mendaftar semua run. |
| `scripts/` | Skrip yang dipakai (unduh, evaluasi, grafik). Path lokal diganti `<REPO>` dan `<SCRATCH>`, jadi sesuaikan sebelum dijalankan ulang. |

Bobot model ikut disimpan per run di `runs/<ALGO>/<grid>/seed_<n>__<sumber>/`: `checkpoint_10m.zip`, `checkpoint_20m.zip`,
`checkpoint_30m.zip`, `checkpoint_40m.zip`, dan `last_model.zip` (7x7: `checkpoint_10m.zip` dan `last_model.zip`). Total sekitar 415 MB.
Model PPO dimuat dengan `PPO.load(path, device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'clip_range': lambda _: 0.2})`
bila Python berbeda dari training (3.13). `learning_curve.csv` mentah per seed tidak disertakan karena ukuran; ada di output Kaggle tiap run. Kolom `sumber` (S01, S02, ...) adalah kode akun Kaggle
yang menjalankan seed tersebut; pemetaannya tidak disimpan di repo.

## Catatan data

- 245 run tersimpan di `runs/`: 240 kombinasi ditambah 5 salinan ganda PPO 25x25 seed 0-4 (sumber S04 dan S10 menjalankan seed yang sama). Tabel dan grafik memakai S04 saja, bukan S10.
- Empat run TRPO 7x7 dari satu akun (seed 5-8, tanpa `results.json`) dan duplikat 7x7 satu akun dibuang. Dua versi kosong PPO 20x20 diabaikan.
- Hash environment pada semua evaluasi cocok dengan `source_sha256` di manifest, dan hasil checkpoint 40M sama dengan `results.json` asli untuk semua run yang dicek.
- Evaluasi memakai Python 3.12 lokal (training memakai 3.13). Model PPO dimuat dengan `custom_objects` karena jadwal learning rate tidak bisa di-unpickle lintas versi.

## Temuan ringkas

- PPO dan TRPO terbaik di semua grid; PPO unggul di 40x40 dan 50x50, TRPO di 14x14 sampai 25x25. DQN paling lemah.
- Tidak ada seed yang membersihkan semua dirt di grid 25x25 ke atas; di 14x14 sampai 20x20 hanya sebagian seed (TRPO 14x14 30M: 9/10).
- Horizon 2x hanya menurunkan sisa dirt sedikit dan tidak menambah seed yang berhasil. Horizon 1/2x merugikan terutama grid 40x40 dan 50x50. Robot umumnya berhenti membersihkan jauh sebelum waktu habis (dugaan: observasi lokal 3x3 tanpa memori; belum diuji langsung).
- Checkpoint 40M tidak selalu terbaik (misalnya TRPO 14x14 memburuk dari 30M ke 40M).
