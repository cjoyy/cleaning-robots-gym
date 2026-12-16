# Final training logs

Folder ini memisahkan hasil final terbaru dari eksperimen lama agar model dengan konfigurasi berbeda tidak tercampur.

## Hasil yang dipakai (`latest/`)

`latest/` berisi hasil final terbaru untuk presentasi dan analisis:

- `latest/static_4x4/seed_0` sampai `seed_9`: Stage 1 static 4×4, 3 juta transitions.
- `latest/static_7x7/seed_0` sampai `seed_9`: Stage 1 static 7×7, 10 juta transitions.
- `latest/dynamic_4x4/seed_0` sampai `seed_9`: Stage 2 C1 dynamic 4×4, 5 juta transitions.
- `latest/dynamic_7x7/seed_0` sampai `seed_9`: Stage 2 C1 dynamic 7×7, 10 juta transitions.

Semua run terbaru menggunakan **last model**, horizon 500, reward scale 0,01, `Stay cost = 0`, dan `blocked-move penalty = 0`. Model tidak dipilih menggunakan best checkpoint.

Setiap folder seed menyimpan `manifest.json`, `results.json`, learning curve, hasil evaluasi, source snapshot, dan `last_model.zip` jika tersedia. Konfigurasi yang benar selalu mengikuti `manifest.json` pada folder seed tersebut.

## Kesesuaian dengan Section 4.4 paper

Keempat kelompok memakai seed training 0–9 dan layout tetap. Robot mulai di
dock dengan baterai penuh. Seed peta 2026 menetapkan dirt awal yang digunakan
kembali pada setiap reset. Stage 1 memakai dirt diskret dan transisi
deterministik. Stage 2 C1 memakai dirt kontinu, peluang gerakan berhasil 0,9,
energi stokastik, dan peluang peristiwa dirt 0,01 per sel per langkah. Pada
kedua stage, satu aksi `Clean` menghapus hingga satu unit dirt.

Semua aksi menerima penalti global
`-alpha_global * total_dirt_after / (dmax * cleanable_cells)` dengan
`alpha_global = 20`. Dirt dihitung setelah cleaning dan pertumbuhan dirt.
PPO memakai discounted return dengan `gamma = 0.995` dan `gae_lambda = 0.995`.
Learning curve dan hasil evaluasi menyimpan reward sebelum scaling.

Input policy terdiri dari 14 fitur lokal dalam `[-1, 1]` tanpa memory atau
action masking. Urutannya adalah baris, kolom, baterai, sembilan status lokal,
lalu dua offset dock (timur dan utara bertanda positif). Koordinat dinormalisasi
dari `1…L` ke `[-1, 1]`, dengan `L` panjang sumbu. Indeks aksi 0–6 di snapshot adalah
`N, S, E, W, Clean, Charge, Stay`. Paket `CleaningRobots-v0` punya urutan
`N, S, E, W, Stay, Clean, Charge`, encoding observasi sendiri, dan reward
global berbasis perubahan total dirt. Untuk memainkan ulang eksperimen,
gunakan environment dari snapshot dan konfigurasi di manifest.

Evaluasi final memakai aksi argmax pada layout training. Stage 1 deterministik,
sehingga cukup mengevaluasi satu rollout per model pada layout tersebut.
Setiap model Stage 2 dievaluasi pada 100 seed transisi (1.000.000–1.000.099)
dan detail episodenya tersimpan di `final_argmax_eval.csv`. Ukuran near-clean
adalah fraksi sel yang dapat dibersihkan dengan dirt ≤ 0,15, dirata-ratakan
selama rollout. Stage 1.5 merupakan uji pengembangan. Perbandingan lima
algoritma dan benchmark 50×50 masih rencana pada Section 4.4.

## Arsip lama (`legacy_with_stay_and_blocked_penalties/`)

Folder ini hanya disimpan sebagai riwayat eksperimen dan **bukan hasil final yang dipakai**. Run lama masih menggunakan reward shaping tambahan:

- static 4×4: `Stay cost = 0,1`, blocked-move penalty `0,5`, horizon 500;
- static 7×7: `Stay cost = 1`, blocked-move penalty `0,5`, horizon 2.000;
- dynamic 4×4: `Stay cost = 1`, blocked-move penalty `0,5`, horizon 500;
- dynamic 7×7: `Stay cost = 1`, blocked-move penalty `0,5`, horizon 2.000.

Arsip ini diberi nama eksplisit karena kedua penalty tersebut kemudian dihapus agar perilaku dipelajari dari global cleaning reward dan action cost yang sudah ada.

## Mengapa reward scale 0,01 membantu

Scaling mengalikan seluruh reward training dengan konstanta positif 0,01, sehingga secara teori tidak mengubah aksi mana yang optimal. Manfaatnya adalah membuat target value, advantage, dan gradient critic lebih kecil serta lebih stabil. Sebelum scaling, akumulasi global dirt penalty menghasilkan return berukuran besar sehingga critic sulit mengikuti dan update actor dapat berubah terlalu tajam. Setelah scaling, critic lebih mudah mengestimasi return dan policy lebih stabil. Nilai evaluasi lingkungan tetap dapat dibaca pada skala aslinya.

## Mengapa horizon 500 lebih baik

Horizon yang lebih pendek membatasi akumulasi reward dan kesalahan value dalam satu episode. Model mendapat lebih banyak episode yang lengkap pada budget transitions yang sama, sehingga pola membersihkan, kembali ke dock, dan melanjutkan eksplorasi diulang lebih sering. Horizon 2.000 memberi ruang terlalu panjang bagi loop aksi atau drift kecil untuk mendominasi return; horizon 500 menurunkan variance target tanpa mengubah reward maupun arsitektur model.

## Viewer compatibility

Model berasal dari Kaggle dan metadata versi tersimpan di masing-masing manifest. Jika viewer lokal gagal memuat model, samakan versi Python, NumPy, PyTorch, Gymnasium, dan Stable-Baselines3 dengan manifest/source snapshot run tersebut.

Contoh membuka checkpoint final dari root repo dengan mode evaluasi argmax:

```powershell
python experiments/viewer.py --model experiments/logs/final_runs/latest/dynamic_7x7/seed_0/last_model.zip --policy-mode argmax --seed 1000000
```
