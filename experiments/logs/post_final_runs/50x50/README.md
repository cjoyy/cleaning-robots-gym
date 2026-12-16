# Eksperimen 50×50

## Sweep PPO dengan perjalanan isi ulang

[Arsip sweep static dan dynamic](local30_sweep/README.md) mencakup 15 obstacle,
kapasitas baterai 300, dan horizon 10.000 langkah. Isinya 126 run dari screening
5 juta, confirm 10 juta, dan pilot `local30` 20 juta timestep.

## Stage 1 dengan biaya energi rendah

- **Robustness seed 0, 1, 3, 4, dan 5:** alpha global 40, entropy 0.005,
  rollout 1024, horizon 10.000, dan 2 juta timestep tambahan dari parent yang sama. Daftar job dan checksum sumber:
  [`stage1_robustness/batch.json`](../../../reports/stage1_robustness/batch.json).
- **Dock di tengah (25,25):** 2 juta timestep, horizon 10.000, alpha 40,
  entropy 0.005, rollout 1024. Hasil: 319 dirt tersisa dan 210 sel tidak
  pernah dikunjungi; pembanding dock sudut seed 2 menyisakan 15 dirt.
  Ini bukan ablation kausal bersih karena checkpoint induk dilatih untuk dock
  sudut dan observasi posisi dock berubah. Detail:
  [`stage1_center_dock/manifest.json`](../../../reports/stage1_center_dock/manifest.json).
- Laporan transfer dan interpretasi keterbatasan:
  [`7x7_best50_transfer/results_summary.md`](../../../reports/7x7_best50_transfer/results_summary.md).

- [Protokol gabungan dan hasil robustness](../../../README_STAGE1_CONSOLIDATED.md)

## Stage 2 dengan biaya energi rendah

- [Baseline dynamic 10 juta timestep](../../kaggle/scale50_tuning/s2-50x50-discharge1p0-s0-10m/)
- [Kontrol horizon, dirt, dan gerakan](../../kaggle/stage2_50_controls/)
