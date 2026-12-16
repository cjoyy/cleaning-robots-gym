# Diagnosis regresi Stage 1 14×14

## Ringkasan

Pada peta tetap (`map_seed=2026`), semua 10 seed training pernah menghasilkan evaluasi argmax **0 dirt dan 0 depletion** pada setidaknya satu titik. Hanya 5/10 *last model* yang mempertahankan hasil itu. Ini adalah regresi perilaku policy deterministik selama PPO tetap melanjutkan training, bukan perubahan aturan environment: replay dari berkas bobot model cocok dengan angka `policy_eval.csv` dan `results.json`.

| Seed gagal | Evaluasi 0 dirt pertama | Dirt last model | Depletion last | Sel residu dikunjungi? |
| --- | ---: | ---: | ---: | --- |
| 2 | 38M langkah | 1 | 0 | Tidak |
| 4 | 15M langkah | 2 | 0 | Tidak |
| 6 | 23M langkah | 2 | 0 | Tidak |
| 7 | 2M langkah | 1 | 0 | Tidak |
| 9 | 5M langkah | 5 | 1 | Tidak |

## Bukti lintasan dan counterfactual

- Seed 4, checkpoint 15M: 0 dirt, 0 depletion. Last model: 2 dirt; `Stay` 1.387 dari 2.000 langkah, terakhir membersihkan pada langkah 362. Saat tindakan `Stay` dilarang **hanya saat evaluasi**, last model mencapai 0 dirt tanpa depletion. Ini mendukung adanya jebakan `Stay` pada seed 4.
- Seed 6, last model: 2 dirt; `Stay` 1.283 langkah. Melarang `Stay` tidak mengubah dirt akhir (tetap 2). Kedua sel residu tidak dikunjungi. Jebakan `Stay` bukan satu-satunya penyebab.
- Seed 7, checkpoint 25M: 0 dirt. Last model: 1 dirt pada sel yang tidak dikunjungi; last model tidak memilih `Stay`. Ini menunjukkan lintasan cakupan yang berubah.
- Seed 9, checkpoint 5M: 0 dirt tanpa depletion. Last model: 5 dirt, 1 depletion, `Stay` 556 langkah. Melarang `Stay` tetap menyisakan 5 dirt; kelima sel residu tidak dikunjungi.
- Seed 2, last model: 1 dirt pada sel yang tidak dikunjungi, tanpa `Stay`.

Pada 20 rollout stokastik dari **last model yang sama** untuk setiap seed gagal, seluruh 100 rollout mencapai 0 dirt. Keberhasilan tanpa depletion: seed 2 **20/20**, seed 4 **19/20**, seed 6 **3/20**, seed 7 **20/20**, seed 9 **7/20**. Jadi policy yang dipelajari masih dapat membersihkan peta, tetapi pemilihan aksi argmax dapat terkunci pada lintasan yang tidak menemukan semua dirt. Rollout ini menggunakan sampling aksi dengan seed 10000–10019 dan peta tetap; ini diagnostik, bukan estimasi generalisasi ke peta baru.

## Interpretasi

Audit reward pada awal rangkaian `Stay` setelah pembersihan terakhir membuktikan penalti **tetap dihitung**. Seed 4 berada di sel (10,8) dengan 2 dirt tersisa: `Stay` memberi reward −0,07619 dan `Move` yang valid −0,08119 (penalti dirt sama, ditambah biaya gerak 0,005). Pada seed 6, nilainya juga −0,07619 vs −0,08119; pada seed 9 dengan 5 dirt tersisa, −0,19048 vs −0,19548. Reward training dikalikan 0,01 sebelum masuk PPO. Jadi tidak ada bukti bahwa penalti sisa dirt hilang ketika robot diam.

Masalah observasi dapat diuji langsung: pada ketiga titik tersebut, menghapus seluruh dirt yang berada di luar area lokal menghasilkan **vektor observasi yang identik**. Reward `Stay` berubah menjadi nol, tetapi policy menerima input yang sama dan memilih aksi yang sama. Reward adalah sinyal pembelajaran saat training, bukan sensor yang otomatis menjadi input policy saat evaluasi. Dalam keadaan tanpa dirt lokal, perbedaan reward langsung `Stay` vs `Move` juga sedikit menguntungkan `Stay` karena `stay_cost=0` dan `move_cost=0,005`.

Probabilitas aksi `Stay` pada tiga titik itu hanya 0,336 (seed 4), 0,232 (seed 6), dan 0,223 (seed 9), tetapi masing-masing merupakan probabilitas tertinggi. PPO melatih policy dengan sampling aksi sehingga robot biasanya bergerak lagi; evaluasi argmax memilih `Stay` berulang kali di state lokal yang hampir sama. Ini menjelaskan mengapa 100/100 rollout stokastik dari lima last model gagal tetap mencapai 0 dirt, sementara argmax melewatkan sel. Melarang `Stay` memperbaiki seed 4, tetapi tidak memperbaiki seed 6 dan 9, sehingga kekurangan cakupan rute tetap menjadi masalah terpisah.

PPO mengoptimalkan policy **stokastik**, sedangkan metrik utama yang dipakai adalah rollout **argmax deterministik**. Pada tiga contoh, rata-rata reward 100 episode training terakhir justru membaik setelah evaluasi argmax pertama mencapai 0 dirt: seed 4 dari sekitar −423 menjadi −150, seed 7 −224 menjadi −148, seed 9 −794 menjadi −199. Perubahan parameter selama training lanjutan dapat mengubah pilihan argmax di persimpangan rute dan menurunkan cakupan meskipun performa stokastik membaik. Nilai `approx_kl` yang tercatat pada interval evaluasi tidak menunjukkan lonjakan besar (maksimum di lima seed gagal sekitar 0,0028, di bawah `target_kl=0,01`); ini tidak membuktikan tidak ada lonjakan di antara interval.

Observasi policy hanya memuat posisi, baterai, lingkungan lokal 3×3, dan arah dock; tidak memuat jumlah atau lokasi dirt di luar jangkauan lokal, riwayat kunjungan, maupun progres waktu. Pada konfigurasi ini `stay_cost=0`, `stagnation_beta=0`, dan bonus full clean=0. Kombinasi itu membuat tindakan `Stay` mudah menjadi pola berulang ketika tidak ada dirt yang terlihat, sementara rute deterministik tanpa memori dapat melewatkan sel terpencil. Penalty sisa dirt tetap ada, tetapi tidak memberi arah ke sel yang belum dikunjungi.

## Implikasi eksperimen berikutnya

1. Pertahankan **last model argmax** sebagai metrik utama sesuai protokol; laporkan juga evaluasi stokastik last model dengan seed aksi tetap. Keduanya mengukur perilaku berbeda.
2. Evaluasi checkpoint yang sudah disimpan untuk menelusuri pergeseran rute. Interval 5M melewatkan titik 0 dirt seed 2 (38M) dan seed 6 (23M); bila training diulang, simpan tiap 1M atau setiap peningkatan evaluasi, sambil tetap menyimpan last model. Memilih checkpoint pada peta training yang sama bukan bukti generalisasi.
3. Untuk perbaikan policy, uji ablation terpisah: biaya `Stay` kecil untuk jebakan berhenti, lalu informasi cakupan yang tidak memakai memori (misalnya observasi peta dirt global jika sesuai asumsi sensor paper) untuk sel yang terus tidak dikunjungi. Uji satu perubahan per eksperimen dan gunakan beberapa seed.

Data: `policy_eval.csv`, `critic_diagnostics.csv`, `learning_curve.csv`, `results.json` dan model Kaggle tiap seed di `experiments/logs/kaggle/stage1_14x14_final7_numpy_10seed`. Replay dan counterfactual ada di `trajectory_audit.json`, `stochastic_audit.json`, dan `reward_aliasing_audit.json`; kode audit di `experiments/audit_stage1_14x14_policy_trajectory.py` serta `experiments/audit_stage1_14x14_reward_aliasing.py`.
