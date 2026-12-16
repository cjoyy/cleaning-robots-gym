# Rangkuman eksperimen dari 7×7 latest sampai 20×20

Pemeriksaan terakhir pada 14 Desember 2026. Target Stage 1 adalah 0 dirt dan 0 depletion pada rollout argmax dari bobot terakhir. Untuk menilai kestabilan, periksa juga berapa evaluasi terakhir yang memenuhi kedua syarat. Pada Stage 2 dirt bisa muncul lagi, jadi catat rata-rata dirt akhir, proporsi sel hampir bersih sepanjang episode, serta depletion pada evaluasi argmax. Hasil di satu peta tetap mengukur konsistensi antarseed training pada peta itu.

## 1. Benchmark 4×4 dan 7×7 latest

| Batch | Hasil |
| --- | --- |
| 4×4 Stage 1 | 10/10 last model mencapai target. Seluruh seed juga sukses pada 10/10 evaluasi terakhir. |
| 7×7 Stage 1 | 10/10 last model mencapai target. Seluruh seed juga sukses pada 10/10 evaluasi terakhir. Budget 10 juta langkah per seed, horizon 500, entropy 0,03 → 0,003, LR 1e-4 → 1e-6. |
| 4×4 Stage 2 | 10 seed × 100 episode. Rata-rata 0,72 dirt akhir dan 97,97% sel hampir bersih, dengan 0 depletion dan 0 episode full clean. |
| 7×7 Stage 2 | 10 seed × 100 episode. Rata-rata 1,82 dirt akhir dan 95,86% sel hampir bersih, dengan 0 depletion dan 0 episode full clean. |

Pada 7×7 static seed 0, uji alpha 40, entropy akhir 0,005, dan kombinasinya sama-sama mencapai 0/0. Uji entropy akhir 0,001 dengan jadwal LR latest juga menghasilkan 0/0 pada tiga seed (0, 4, 9). Pilot yang berbeda, yaitu melanjutkan latest seed 0 selama 10 juta langkah dengan entropy konstan 0,001 dan LR konstan 3e-6, menghasilkan 0/0 pada sembilan evaluasi awal tetapi 0 dirt dan satu depletion pada model terakhir. Stress test 7×7 dynamic dengan konsumsi 2× saat baterai rendah menghasilkan sekitar 1,87 dan 1,76 dirt tanpa depletion untuk dua seed. Itu adalah skenario simulasi.

Sumber: [latest](../logs/final_runs/latest), [uji alpha dan entropy](../logs/final7_single_parameter_ablation), [entropy akhir 0,001](stage1_7x7_entropy001_3seed/results_comparison.md), [pilot entropy dan LR konstan](stage1_14x14_entropy001_validation/results_verified.json), [stress test baterai](../logs/kaggle/scale_discharge).

## 2. Memperbesar grid dengan energi per aksi yang disesuaikan

Model dilatih ulang. Horizon menjadi 2.000 pada 14×14 dan 4.000 pada 20×20. Energi Move/Clean/Stay menjadi 0,25/0,50/0,025 dan 0,1225/0,245/0,01225. Biaya reward Move tetap 0,005 dan Stay tetap nol.

| Ukuran dan uji | Hasil |
| --- | --- |
| 14×14 uji awal seed 0, 40 juta | Entropy akhir 0,003 mencapai 0/0. Entropy akhir 0,005 menghasilkan 4 dirt dan 1 depletion. |
| 14×14 baseline 10 seed, 40 juta | 5/10 last model mencapai 0/0. Lima sisanya meninggalkan 1, 1, 2, 2, 5 dari 157 dirt. Semua 10 seed pernah mencapai 0/0 saat training, tetapi 9/10 model akhir bebas depletion. |
| 14×14 entropy akhir 0,001, tiga seed dari awal | Seed 0, 4, 9 menghasilkan 0, 0, 1 dirt, semuanya tanpa depletion. |
| 20×20 baseline tiga seed, 40 juta | 31, 12, dan 4 dari 341 dirt tersisa. Semua tanpa depletion. |
| 20×20 lanjut 40 juta, seed 0 dan 2 | Entropy 0,003, LR 1e-6. Model akhir sama-sama menyisakan 17 dirt, dengan depletion 1 dan 0. Sampling dari bobot yang sama mencapai 0 dirt pada 10/10 episode diagnostik, dengan 8/10 tanpa depletion. |

Sumber: [uji awal 14×14](../logs/kaggle/stage1_14x14_final7), [baseline 14×14](stage1_14x14_final7_numpy_10seed/diagnosis.md), [entropy akhir 0,001](stage1_14x14_entropy001_3seed/results_comparison.md), [baseline 20×20](stage1_20x20_final7_numpy_3seed/batch.json), [lanjutan 20×20](stage1_20x20_extend_2seed/results_verified.json).

## 3. Diagnosis dan tuning 14×14 Stage 1

| Uji | Hasil dan arti |
| --- | --- |
| Gamma dan GAE lambda 0,995 → 0,999 pada seed 4, 6, 9 | 0/9 last model berhasil, walaupun 8/9 run pernah mencapai 0/0 di tengah training. Menaikkan keduanya memberi dirt akhir 7, 1, dan 4, dibanding baseline 2, 2, dan 5. |
| Replay argmax dan sampling | Sel residu sering belum dimasuki, bahkan saat dirt sempat terlihat. Delapan dari sembilan model uji gamma/GAE tidak memilih Stay sama sekali. Sampling dari bobot yang sama mencapai 0 dirt pada 90/90 episode pada peta tetap, dengan 78/90 tanpa depletion. |
| Penurunan LR actor dan entropy menjelang akhir | Seed 4 berhasil dari 2 dirt menjadi 0/0. Seed 6 berakhir 2/1 dan seed 9 berakhir 6/0. |
| Distillation, loss pada percabangan, dan contoh aksi pulang | Meniru satu rute utuh gagal pada tiga last model. Loss lokal dapat membetulkan pilihan aksi di contoh yang dilatih, tetapi juga dapat mengubah rute lain. Pada seed 6, latihan pulang beberapa kali berhasil menghilangkan depletion, sementara cakupan masih bisa mundur. |
| Lanjutan 80 juta langkah, LR 1e-5 atau 3e-6 | Satu dari empat last model mencapai 0/0, yaitu seed 6 pada 3e-6. Run itu hanya sukses pada 4/80 titik evaluasi. Pada audit checkpoint 70 juta, satu belokan ke timur di langkah 348 sudah cukup mengubah 4/0 menjadi 0/0 ketika dipaksa sekali. |
| Entropy konstan 0,003 vs 0,001, LR 3e-6, tiga seed × dua varian | Last model mencapai 0/0 pada 1/3 dan 2/3 seed. Pada entropy 0,001, seed 6 mencatat 0 dirt dengan satu depletion. |
| Pilot pulang khusus seed 6, entropy 0,001 dan LR 3e-6 | PPO biasa berakhir 0/0 setelah 131.072 langkah tambahan, tetapi hanya sukses pada satu dari empat evaluasi. Dua varian loss pulang berakhir 4/0. |
| Validasi yang sama untuk 10 seed, tambahan 10 juta langkah | PPO biasa, entropy 0,001, LR 3e-6. Last model 5/10 mencapai 0/0, sama dengan baseline. Hanya seed 0, 1, 8 yang mencapai target pada semua 10 evaluasi terakhir. |

Penalti dirt ada saat training, tetapi observasi lokal tidak memberi arah ke dirt di luar jendela sensor. Argmax dapat mengunci satu rute saat peringkat dua aksi bertukar, walaupun policy sampling masih bisa menemukan rute lain. Sebagian seed juga menyela perjalanan pulang untuk Clean saat energi tinggal cukup untuk mencapai dock. Pada 20×20, sinyal per satu unit dirt lebih kecil karena reward global dibagi jumlah sel yang bisa dibersihkan.

Sumber: [gamma/GAE dan replay](stage1_14x14_discount_3seed/results_comparison.md), [penstabilan](stage1_14x14_argmax_convergence/tail_actor_results.md), [distillation](stage1_14x14_argmax_convergence/distill_results.md), [latihan percabangan](stage1_14x14_argmax_convergence/seed9_branch_fit.json), [uji panjang](stage1_14x14_argmax_convergence/long80m_results.json), [pasangan entropy](stage1_14x14_argmax_convergence/entropy_pair_results.json), [uji pulang](stage1_14x14_argmax_convergence/seed6_low_battery_results.json), [validasi 10 seed](stage1_14x14_entropy001_validation/results_verified.json).

## 4. 14×14 Stage 2 dynamic sudah selesai

Kedua batch memakai 10 seed dan 20 juta langkah per seed, lalu 100 episode argmax per model. Warm start memindahkan bobot last model Stage 1 tiap seed ke lingkungan dinamis.

| Batch | Rata-rata dirt akhir | Rata-rata sel hampir bersih | Total depletion | Episode 0 dirt tanpa depletion |
| --- | ---: | ---: | ---: | ---: |
| PPO dari awal, jadwal entropy 0,03 → 0,003 dan LR 1e-4 → 1e-6 | 11,59 | 88,46% | 3 | 0/1.000 |
| Warm start dari Stage 1, entropy 0,001 dan LR 3e-6 konstan | 13,22 | 87,67% | 203 | 0/1.000 |

Dua seed warm start, yaitu 6 dan 9, mencatat 197 dari 203 depletion. Batch warm start memakai inisialisasi dan jadwal PPO yang berbeda, sehingga selisih hasil tidak dapat diatribusikan ke bobot awal saja.

Sumber: [Stage 2 dari awal](../logs/kaggle/stage2_14x14_10seed20m), [Stage 2 warm start](../logs/kaggle/stage2_14x14_warm).

## 5. Pilot ruangan lebih luas dengan ukuran sel tetap

Mulai dari awal dengan satu jadwal PPO, sekitar 4.000 episode per run, kapasitas 100, dan energi Move/Clean/Stay tetap 1/2/0,1. Budget 2, 8, dan 16 juta untuk 7×7, 14×14, dan 20×20. Uji penalti tambahan dirancang untuk mendekatkan penalti satu unit dirt terakhir di grid besar ke nilai 7×7.

| Grid | Reward awal, dirt/depletion | Tambahan penalti sisa dirt, dirt/depletion |
| --- | --- | --- |
| 7×7 | 0/0 | — |
| 14×14 | 130/1 | 126/0 |
| 20×20 | 341/0 | 341/0 |

14×14 terjebak memilih Charge saat baterai sudah penuh. 20×20 memilih Stay seepisode penuh dari dock. Menurunkan konsumsi energi pada budget yang sama memperbaiki keadaan: **14×14 berakhir 6/0** dan sempat 0/0, sedangkan **20×20 berakhir 14/0** dan sempat 6/0. Uji budget panjang dengan energi tetap masih berjalan di Kaggle. Pembacaan log terakhir menunjukkan 51 dirt pada sekitar 31/40 juta langkah di 14×14, dan 341 dirt pada sekitar 43/80 juta di 20×20. Angka ini masih hasil antara.

Sumber: [pilot skala ruangan](stage1_room_size_pilot/results_verified.json), [replay uji energi](stage1_room_size_ablation/energy_results_verified.json), [desain uji budget](stage1_room_size_ablation/batch.json).

**Pegangan sekarang:** 7×7 latest tetap benchmark utama. 14×14 static menunjukkan target dapat dicapai, dengan 5/10 last model sukses dan 3/10 stabil. Pada 20×20, robot bisa membersihkan banyak area ketika energi per aksi diturunkan, tetapi belum ada keberhasilan 0/0 yang konsisten pada argmax. Kesimpulan lintas ukuran perlu satu protokol training dan aturan skala energi, horizon, serta budget yang ditetapkan sebelum membandingkan beberapa seed.
