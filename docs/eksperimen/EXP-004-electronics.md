# EXP-004: Global vs Dynamic Fusion pada Electronics

**Status:** selesai (T7 dijalankan sekali, 2026-11-26). Tabel di bawah dibuat dari
`results/electronics_85k/gmm_router_summary.json` dan file test per seed (aturan 6 `AGENTS.md`),
tidak diketik manual. Laporan PDF: `reports/electronics_85k/laporan_akhir_gmm_router.pdf`.

## Tujuan
Menguji ulang EXP-001 sampai EXP-003 pada kategori ketiga Amazon Reviews 2023 (Electronics), atas
permintaan tim.

## Setup
- Data: `configs/data/electronics_85k.yaml`, yaitu sampel acak seragam 84.949 dari 2.023.745 review
  bergambar (seed 42; provenance di `data/raw/amazon_review_2023_electronics_85k/sample_info.json`,
  SHA256 sumber = hash LFS HF, `ELECTRONICS_SHA256` di Makefile). Ada 84.276 sampel valid (673 gambar
  404). Split stratified 64/16/20, seed 42: train 53.936, val 13.484, test 16.856. Kelas test
  neg/pos 4.187/12.669.
- Protokol: `configs/experiments/gmm_router_electronics.yaml`, identik dengan
  `gmm_router_clothing.yaml` dan `gmm_router_full.yaml` kecuali `data_config`. Seed 42, 43, 44.
- Run test: seed 42 `b9c15c7efb1d`, seed 43 `bba630b45d77`, seed 44 `f314d4d96dab`.
- Sebelum T7, reviewer memeriksa checklist kebocoran §7 dan isolasi §4a (termasuk menghitung ulang
  run_id, hash file manifest, fit scaler/PCA hanya di train, fold OOF). Verdict: SIAP T7.

## Hasil (test, mean ± std antar 3 seed)
| Baris | Accuracy | F1 | ROC-AUC | Per seed (acc 42/43/44) |
|---|---|---|---|---|
| Global `mean` | 0.9524 ± 0.0002 | 0.9684 ± 0.0002 | 0.9854 ± 0.0003 | 0.9521 / 0.9524 / 0.9525 |
| Global `concat` | 0.9518 ± 0.0015 | 0.9679 ± 0.0011 | 0.9856 ± 0.0002 | 0.9518 / 0.9503 / 0.9533 |
| Global `cross_attn` | 0.9532 ± 0.0003 | 0.9688 ± 0.0003 | 0.9853 ± 0.0004 | 0.9528 / 0.9533 / 0.9534 |
| **Global terbaik (by val)** | 0.9528 ± 0.0009 | 0.9686 ± 0.0006 | 0.9855 ± 0.0004 | 0.9518 / 0.9533 / 0.9533 |
| **Dynamic (GMM+MLP)** | 0.9529 ± 0.0010 | 0.9687 ± 0.0007 | 0.9854 ± 0.0004 | 0.9518 / 0.9533 / 0.9538 |
| Router mayoritas | 0.9529 ± 0.0007 | 0.9688 ± 0.0005 | 0.9854 ± 0.0004 | 0.9521 / 0.9533 / 0.9534 |
| Router acak | 0.9524 ± 0.0009 | 0.9683 ± 0.0007 | 0.9851 ± 0.0008 | 0.9521 / 0.9516 / 0.9534 |
| Oracle (batas atas, pakai label test) | 0.9608 ± 0.0017 | – | – | 0.9613 / 0.9623 / 0.9589 |

Dynamic − Global terbaik (akurasi): +0.0002 ± 0.0003
(per seed +0.0000, +0.0000, +0.0005).

| Seed | Global terbaik (val) | b | c | p McNemar | Routing test (mean/concat/cross_attn) | Akurasi router |
|---|---|---|---|---|---|---|
| 42 | concat | 4 | 4 | 1.000 | 0/16528/328 | 0.1666 |
| 43 | cross_attn | 0 | 0 | 1.000 | 0/0/16856 | 0.6172 |
| 44 | concat | 23 | 14 | 0.188 | 265/4453/12138 | 0.4320 |

b = jumlah sampel yang benar di Dynamic tetapi salah di Global terbaik; c = kebalikannya.

## Kesimpulan
- **Hipotesis tidak didukung di Electronics.** Dynamic unggul +0,0002 rata-rata atas Global terbaik,
  tetapi McNemar tidak signifikan di ketiga seed. Di seed 43 router mengirim semua sampel ke
  `cross_attn`, sehingga Dynamic identik dengan Global terbaik (b = c = 0). Di seed 42 hampir semua
  sampel ke `concat` (b = c = 4).
- Dynamic setara dengan router mayoritas (0,9529 vs 0,9529). Selisih jumlah benar per seed
  (42/43/44): vs mayoritas −6/+0/+6, vs acak −5/+27/+7 sampel (dari file test per seed).
- Konsisten dengan val. Kontrol permutasi di val: p = 1,0 / 1,0 / 0,62 (20 permutasi). Di seed 42,
  semua 20 skor null sama dengan skor asli (0,956541). Permutasi akurasi router memberi p = 0,048
  di seed 43 dan 44, tetapi di seed 43 router hanya memilih satu metode konstan (`cross_attn`) dan
  di seed 44 akurasi router test (0,432) tidak melebihi konstanta terbaik (concat, 0,435), jadi ini
  bukan bukti sinyal per sampel.
- Pembanding "router mayoritas" memakai metode mayoritas di train OOF. Karena distribusi label
  train dan test berbeda, akurasi router-nya di test rendah (seed 42: 0,12), padahal konstanta
  `cross_attn` akan mendapat 0,727. Router tidak pernah lebih baik dari konstanta terbaik.
- Ketiga fusion global hampir setara (rentang rata-rata 0,0014, ≈ 23 sampel), dan metode terbaik
  di val berganti antar seed (concat/cross_attn/concat). Ruang perbaikan oracle sekitar +0,0081
  (≈ 136 sampel); Dynamic menutup sekitar 2%.
- Distribusi label router OOF (train) dan val sangat berbeda. Contoh seed 42: train OOF
  mean/concat/cross_attn = 20.086/18.311/15.539, val = 1.571/2.046/9.867. Akibatnya router
  mayoritas (metode mayoritas di train) hanya mendapat akurasi router 0,12 di test seed 42.
- Pola ini sama dengan Clothing (EXP-003): posterior GMM dari embedding tidak memprediksi metode
  fusion mana yang benar per sampel.

## Keterbatasan
- Split per review (sama dengan dataset lain): 14 sampel test (0,08%) punya pasangan user+produk yang
  juga ada di train.
- Model Full mencapai val loss terbaik di epoch 1–7 dari 300 (overfit cepat, Q3).
- Hasil hanya untuk satu sampel 85k dari kategori ini; hanya gambar pertama per review.
- Kontrol permutasi 20 permutasi (p minimum ≈ 0,048).
