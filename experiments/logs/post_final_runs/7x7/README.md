# Eksperimen 7×7

- [Stage 1 static final](../../final_runs/latest/static_7x7/) · 10 seed, 10 juta timestep per seed.
- [Stage 2 C1 dynamic final](../../final_runs/latest/dynamic_7x7/) · 10 seed, 10 juta timestep per seed.

## Verifikasi Stage 1

Tiga run 10 juta timestep dari baseline `final_runs/latest`, seed 0; alpha
atau entropy diubah sesuai nama eksperimen. Semua menghasilkan 0 dirt dan 0
depletion pada evaluasi final 100 episode:

| Eksperimen | Alpha global | Entropy | Hasil |
|---|---:|---:|---|
| Alpha 40 | 40 | 0.003 | 0 dirt, 0 depletion |
| Entropy akhir 0.005 | 50 (baseline) | 0.005 | 0 dirt, 0 depletion |
| Gabungan | 40 | 0.005 | 0 dirt, 0 depletion |

Bukti lengkap (manifest, kurva, policy eval, hasil, snapshot kode dan model):
[`final7_single_parameter_ablation`](../../final7_single_parameter_ablation/).
Run gabungan adalah uji verifikasi; satu seed tidak cukup untuk menyimpulkan
robustness atau peningkatan dibanding baseline.

## Discharge Stage 2 (dynamic)

Eksperimen mengubah pengali konsumsi baterai saat baterai ≤20%: ×1.0, ×1.5,
×2.0, ×3.0. Tiap kondisi diuji seed 0 dan 1, 10 juta timestep per run.
Artefak per run ada di
[`kaggle/scale_discharge`](../../kaggle/scale_discharge/): setiap folder memuat
task, skrip training, log, manifest, evaluasi dan hasil.

| Pengali | Mean sisa dirt (seed 0/1) | Mean near-clean fraction | Depletion |
|---:|---:|---:|---:|
| ×1.0 | 1.91 / 1.84 | 0.956 | 0 / 0 |
| ×1.5 | 1.67 / 2.01 | 0.956 | 0 / 0 |
| ×2.0 | 1.90 / 1.72 | 0.956 | 0 / 0 |
| ×3.0 | 1.90 / 1.99 | 0.956 | 0 / 0 |

Angka berasal dari `final_policy` di `results.json`; masing-masing `final_argmax`
menilai 100 episode. Tidak ada pengali yang mencapai full-clean success pada
evaluasi Stage 2 ini. Ringkasan terpisah untuk discharge **static** pernah
dicatat (×1/×1.5/×2 full clean tanpa depletion pada seed 0; ×3 full clean
dengan satu depletion), tetapi artefak run static 7×7 tidak tersedia di arsip
ini. Jangan gabungkan dua protokol tersebut.
