# Stage 1 14×14: entropy akhir 0,003 vs 0,001

Satu faktor diubah: `final_ent_coef` dari 0,003 menjadi 0,001. Kedua kelompok memakai sumber environment NumPy yang identik, peta tetap 2026, horizon 2.000, 40 juta timestep, evaluasi argmax tiap 1 juta langkah, dan masing-masing training seed yang sama. Entropy awal tetap 0,03 dengan decay linear sampai akhir training. Pemilihan model tetap **last update**, bukan checkpoint terbaik.

| Seed | Dirt akhir 0,003 | Dirt akhir 0,001 | Depletion 0,003 → 0,001 | Evaluasi 0 dirt tanpa depletion (dari 41), 0,003 → 0,001 | Runtime 0,001 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 → 0 | 7 → 4 | 206,3 menit |
| 4 | 2 | 0 | 0 → 0 | 4 → 10 | 218,8 menit |
| 9 | 5 | 1 | 1 → 0 | 1 → 7 | 191,3 menit |

Pada tiga seed ini, rata-rata dirt akhir turun dari 2,33 menjadi 0,33. Seed 4 menjadi full clean dan seed 9 membaik tetapi **belum** mencapai 0 dirt. Sampel tiga seed, yang sengaja mencakup dua kegagalan baseline, tidak cukup untuk mengklaim tingkat keberhasilan umum. Hasil mendukung hipotesis bahwa entropy akhir lebih kecil dapat membantu pemilihan argmax pada beberapa seed, tetapi bukan solusi lengkap untuk masalah cakupan rute.

Sebagai konteks skala, tiga run 20×20 dengan entropy akhir 0,003 dan 40 juta timestep selesai dengan dirt akhir 31, 12, dan 4 (seed 0–2; tanpa depletion). Tidak satu pun mencapai 0 dirt; hasil terbaik di tengah training masing-masing 1, 3, dan 4 dirt. Rincian ada di `../stage1_20x20_final7_numpy_3seed/batch.json`.
