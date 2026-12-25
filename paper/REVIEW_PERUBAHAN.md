# Catatan review revisi naskah JAI

Pembanding catatan ini adalah commit `e62eb065`, versi Git sebelum revisi
besar di `52de3499`. Usulan ini mengembalikan redaksi lama sejauh
memungkinkan dan membatasi perubahan isi pada objektif dan bukti eksperimen.

| Bagian | Usulan perubahan | Alasan |
| --- | --- | --- |
| Judul | Kembali ke **Benchmarking Deep Reinforcement Learning for Cleaning Robots Using Highly Customized MDPs**. Judul di template cover letter lokal juga disamakan. | Judul sudah disepakati. Fokus tambahan bisa dijelaskan di abstrak dan pendahuluan. |
| Short title | Kembali ke **Cleaning Robots as an MDP**. | Sudah cukup singkat untuk running header dan menyebut topik serta pendekatannya. |
| Abstrak dan pendahuluan | Pembuka dan konteks riset mengikuti versi sebelum revisi besar. Bagian objektif menjelaskan bahwa framework dipakai bersama dan policy dilatih dari nol untuk setiap ukuran grid dan algoritma. | Menjelaskan makna skalabilitas yang benar-benar diuji. Robustness dinilai pada kondisi dynamic yang dikonfigurasi. |
| Related work, MDP, dan biografi | Redaksi related work dan biografi dikembalikan. Pada bagian MDP, rujukan derivasi dipindahkan ke appendix repo dan label aksi serta observasi pada diagram dikoreksi. | Menjaga pembahasan yang sudah direview dan membatasi perubahan pada rujukan serta ketepatan diagram. |
| Implementasi | Rujukan benchmark memakai `CleaningRobots-v1`. Pernyataan tentang pengundian baterai awal merujuk pada preset paket. | ID lama masih melayani environment awal. Batas baterai saat training tiap run berasal dari konfigurasi tersimpan. |
| Metode dan hasil | Evaluasi akhir dirumuskan memakai model terakhir setiap seed pada budget yang ditetapkan. Tabel dynamic tetap memuat sisa dirt, depletion, dan total reward dari ringkasan yang tersedia. | Ringkasan memakai checkpoint 20M dan 40M. Dua CSV per episode dan pencocokan dengan artefak run masih dibutuhkan sebelum menyebut hasilnya sebagai evaluasi model terakhir yang terverifikasi. |
| Kesimpulan | Pertahankan struktur dan batasan sebelumnya. Tambahkan satu kalimat tentang penggunaan framework yang sama untuk melatih policy secara terpisah. | Kesimpulan mengikuti cakupan eksperimen yang diuji. |
| Appendix dan end matter | Eksperimen pendahuluan, kontrol static, dan encoding observasi tetap di appendix repo. CRediT tetap mengikuti pembagian yang sudah diberikan tim. Redaksi acknowledgements dan deklarasi AI dikembalikan ke versi sebelum revisi besar. | Naskah utama tetap fokus pada dynamic, sedangkan pembaca tetap bisa menelusuri eksperimen pendukung. |

Untuk review, cek [abstrak dan judul](main.tex),
[metode evaluasi](sections/5_research_methods.tex), dan
[hasil dynamic](sections/6_results_analysis.tex) terlebih dulu.
Rincian kontrol static ada di [appendix repo](../docs/benchmark-appendix.md).
