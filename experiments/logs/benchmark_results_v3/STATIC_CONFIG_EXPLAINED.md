# Konfigurasi training static (14×14 – 50×50): ringkasan untuk tim

Sumber: `runs/<ALGO>/<g>x<g>/seed_<n>/manifest.json` dan `source_snapshot.py` (benchmark v3, 7 aksi termasuk Stay).

## 1. Cara fitur direpresentasi (observasi)

Agen menerima vektor **14 angka** per langkah (mode `local`), semuanya diskalakan ke sekitar −1…+1:

| Indeks | Fitur | Rumus skala | Nilai mentah |
|---|---|---|---|
| 0 | baris | `(r−1)·2/(rows−1) − 1` | bilangan bulat 1…rows |
| 1 | kolom | `(c−1)·2/(cols−1) − 1` | bilangan bulat 1…cols |
| 2 | baterai | `baterai·2/100 − 1` | desimal 0…100 (%) |
| 3–11 | status 9 sel (urutan: tengah, utara, timur, selatan, barat, barat laut, timur laut, tenggara, barat daya) | `2·status/(2+Dmax) − 1` | status: dinding/obstacle 0, dock 1, bersih 2, dirt1 3, dirt2 4, dirt3 5 |
| 12–13 | arah ke dock (x, y) | `sign(Δ)·ceil(3·|Δ|/(ukuran−1)) / 3` | 7 nilai per sumbu: −3…+3 |

Urutan 9 sel: tengah, utara, timur, selatan, barat, barat laut, timur laut, tenggara, barat daya.
Nilai status setelah skala (Dmax = 3): dinding/obstacle **−1**, dock **−0,6**, bersih **−0,2**, dirt 1 **0,2**, dirt 2 **0,6**, dirt 3 **1,0**.

### Contoh (14×14, peta map_seed 2026)
Robot di baris 6, kolom 5, baterai 37,2%. Sel tengah bersih; utara dirt 1; timur dirt 2; selatan dirt 1; barat bersih; barat laut obstacle; timur laut dirt 1; tenggara dirt 1; barat daya bersih. Dock di (1,1): Δx = 1−5 = −4, Δy = 6−1 = 5.

| Fitur | Perhitungan | Hasil |
|---|---|---|
| baris | (6−1)·2/13 − 1 | −0,231 |
| kolom | (5−1)·2/13 − 1 | −0,385 |
| baterai | 37,2·2/100 − 1 | −0,256 |
| tengah (bersih, status 2) | 2·2/5 − 1 | −0,2 |
| utara (dirt 1, status 3) | 2·3/5 − 1 | 0,2 |
| timur (dirt 2, status 4) | 2·4/5 − 1 | 0,6 |
| barat laut (obstacle, status 0) | 0/5·2 − 1 | −1,0 |
| dock x | −ceil(3·4/13)/3 = −1/3 | −0,333 |
| dock y | +ceil(3·5/13)/3 = 2/3 | 0,667 |

Vektor lengkap: `[-0.231, -0.385, -0.256, -0.2, 0.2, 0.6, 0.2, -0.2, -1.0, 0.2, 0.2, -0.2, -0.333, 0.667]`.

Catatan: baterai awal acak seragam 0–100 (kontinu); dirt diskrit 0–3; arah dock kasar (7 nilai); agen **tidak** melihat peta penuh atau total dirt.

## 2. Aksi (7)
Utara, Selatan, Timur, Barat, Clean, Charge, Stay. Satu Clean menurunkan dirt sel 1 level. Charge menambah baterai +5 **hanya jika robot di dock dan baterai belum penuh**; Charge di luar dock tidak menambah baterai dan kena penalti 5. Gerak ke obstacle/dinding gagal (robot diam) tetapi tetap memakai energi dan biaya gerak.
Baterai habis (aksi non-Charge berakhir di baterai 0) → robot dipindah ke dock dengan baterai 5% dan kena `relocation_cost`.

## 3. Reward (sama untuk semua grid)
- Global (tiap langkah): `−α_global · (dirt tersisa / (Dmax × jumlah sel bersih-able))^q` dengan α_global = 20, q = 0,5. Pembaginya adalah dirt **maksimum yang mungkin** (3 × jumlah sel), bukan dirt awal peta. (Ini baru diverifikasi dari `step()` di `source_snapshot.py`; di versi awal dokumen ini tertulis "dirt awal", itu keliru.)
- Membersihkan: `α_clean · dirt dihapus / Dmax` = 15/3 = **5 × level dihapus**.
- Biaya per langkah: gerak 0,005; Clean 0,1; Charge 0,05; Stay 0.
- Penalti: Clean di sel bersih 2 (`waste`), Clean di dock 2, Charge saat penuh 2, Charge jauh dari dock 5, **relokasi 300**.
- Reward dikalikan **0,01** saat training (return di evaluasi/grafik memakai nilai mentah, tanpa 0,01).

## 4. Yang BERBEDA antar grid

| Parameter | 14 | 20 | 25 | 40 | 50 |
|---|---|---|---|---|---|
| Sel bisa dibersihkan | 181 | 371 | 580 | 1487 | 2324 |
| Obstacle | 14 | 28 | 44 | 112 | 175 |
| Dirt awal (total level) | 163 | 357 | 558 | 1487 | 2260 |
| **Horizon `max_steps`** | 2000 | 4000 | 6500 | 10000 | 15000 |
| **Energi gerak** (% baterai) | 0,25 | 0,1225 | 0,0784 | 0,03 | 0,02 |
| **Energi Clean** | 0,5 | 0,245 | 0,1568 | 0,06 | 0,04 |
| **Energi Stay** | 0,025 | 0,01225 | 0,00784 | 0,003 | 0,002 |
| Gerakan dari baterai penuh (±) | 400 | 816 | 1275 | 3333 | 5000 |

Rasio energi tetap: Clean = 2 × gerak, Stay = 0,1 × gerak. Letak obstacle berbeda per grid (tersebar, tetap dari `OBSTACLES_BY_GRID`); peta dirt awal tetap (`map_seed` 2026), peluang level 0/1/2/3 = 0,45/0,25/0,20/0,10.

## 5. Yang SAMA untuk semua grid
- Reward & penalti (bagian 3), kapasitas baterai 100, Charge +5, baterai awal acak 0–100, relokasi ke 5% (juga di dock), gerak deterministik (`movement_success_probability` 1,0), dirt statis (tidak bertambah).
- Training: **40.000.000 langkah**, **8 env paralel**, evaluasi tiap 1M (32 episode validasi), checkpoint 10/20/30/40M, 10 seed (0–9), model terakhir dipakai tanpa seleksi checkpoint terbaik.
- Hyperparameter tiap algoritma **sama di semua grid** (tidak ada tuning per grid):

| Algoritma | Hyperparameter |
|---|---|
| PPO (SB3) | lr 1e-4 → 1e-6 (linear), n_steps 256, batch 256, epochs 4, clip 0,1, ent_coef 0,03 → 0,003, γ 0,995, λ 0,995, vf 0,5, max_grad_norm 0,5, target_kl 0,01 |
| TRPO (sb3_contrib) | n_steps 1024, batch 256, lr 1e-3, target_kl 0,01, n_critic_updates 10, cg_damping 0,1, γ 0,995, λ 0,995 |
| A2C (SB3) | n_steps 256, lr 3e-4, ent_coef 0,01, vf 0,5, RMSprop, γ 0,995, λ 0,995 |
| DQN (SB3) | lr 1e-4, buffer 100k, batch 128, ε 1,0 → 0,05 (10% awal), target update 1000, τ 0,005, train_freq 4, γ 0,995 |
| SAC (kode sendiri, diskrit) | lr 3e-4, buffer 100k, batch 256, τ 0,005, α awal 0,03, target entropy 0,7·ln 7, γ 0,995 |
| Semua | jaringan 2×128, aktivasi Tanh, CPU |

## 6. Evaluasi (lokal, setelah training)
Policy beku di checkpoint 10/20/30/40M; sampling untuk PPO/TRPO/A2C/SAC, argmax untuk DQN; 10 episode per model, baterai awal acak, 10 seed. Metrik: sisa dirt (% dari awal), depletion per episode, return mentah. Data: `eval/eval_primary.csv`.
