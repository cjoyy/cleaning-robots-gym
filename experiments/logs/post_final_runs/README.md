# Indeks eksperimen menurut ukuran grid

[Konfigurasi PPO dan protokol reproduksi antaralgoritma](BENCHMARK_CONFIGS.md)
mencatat status, hyperparameter, dan sumber per ukuran grid.

[Lima notebook benchmark Joy](../../kaggle/joy_benchmark/) dan
[audit konfigurasi runner](../../joy_benchmark/README.md) mencakup static dan
dynamic pada 7×7, 14×14, 20×20, 25×25, 40×40, dan 50×50.

| Grid | Eksperimen |
|---|---|
| [3×3](3x3/README.md) | Sweep reward dan biaya gerak |
| [4×4](4x4/README.md) | Hasil final static dan dynamic |
| [7×7](7x7/README.md) | Hasil final, verifikasi static, dan uji discharge dynamic |
| [14×14](14x14/README.md) | Pilot kecepatan Stage 2 di Colab |
| [40×40](40x40/README.md) | Transfer Stage 1 dari model 50×50 |
| [50×50](50x50/README.md) | Stress test PPO, sweep static dan dynamic, serta pilot 20 juta timestep |

[Protokol final 4×4 dan 7×7](../final_runs/README.md) mencatat konfigurasi acuan paper.
