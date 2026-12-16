# Stage 1 7×7: entropy akhir 0,001 pada tiga seed

Uji terkontrol terhadap `final_runs/latest/static_7x7` dengan seed training 0, 4, dan 9. Sumber environment dan konfigurasi task berasal dari baseline yang sama; perubahan pembelajaran hanya `final_ent_coef` dari 0,003 ke 0,001. Entropy awal tetap 0,03, horizon 500, budget 10 juta timestep, dan pemilihan hasil tetap **last model**. Run baru menyimpan checkpoint setiap 1 juta langkah, tanpa mengubah pembaruan PPO.

| Seed | Dirt akhir 0,003 → 0,001 | Depletion 0,003 → 0,001 | Reward akhir 0,003 → 0,001 | Evaluasi 0 dirt tanpa depletion (dari 201), 0,003 → 0,001 | Runtime baru |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 → 0 | 0 → 0 | −24,57 → −20,40 | 146 → 162 | 50,6 menit |
| 4 | 0 → 0 | 0 → 0 | −35,94 → −22,01 | 158 → 163 | 52,0 menit |
| 9 | 0 → 0 | 0 → 0 | −20,04 → −21,89 | 148 → 156 | 54,5 menit |

**Hasil:** entropy akhir 0,001 mempertahankan full clean tanpa depletion pada ketiga seed. Reward akhir membaik pada dua seed dan sedikit memburuk pada satu seed; jumlah evaluasi yang full clean meningkat pada ketiganya. Ini mendukung ketahanan pada sampel yang diuji, belum membuktikan robustness pada seluruh 10 seed atau peta lain. Sebagai perbandingan, uji 14×14 pada seed yang sama memberikan dirt akhir 0, 0, dan 1 dengan entropy 0,001, dibanding 0, 2, dan 5 dengan entropy 0,003.
