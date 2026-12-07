# EXP-003: Global vs Dynamic Fusion pada Clothing_Shoes_and_Jewelry

**Status:** selesai (T7 dijalankan sekali, 2026-11-26). Tabel di bawah dibuat otomatis dari
`results/clothing_85k/gmm_router_summary.json` (aturan 6 `AGENTS.md`), tidak diketik manual.

## Tujuan
Menguji ulang EXP-001 dan EXP-002 pada kategori kedua Amazon Reviews 2023, atas permintaan tim.

## Setup
- Data: `configs/data/clothing_85k.yaml`, yaitu sampel acak seragam 84.949 dari 3.869.659 review
  bergambar (seed 42; provenance di `data/raw/amazon_review_2023_clothing_85k/sample_info.json`,
  SHA256 sumber = hash LFS HF). Ada 84.307 sampel valid (642 gambar 404). Split stratified 64/16/20,
  seed 42: train 53.956, val 13.489, test 16.862. Kelas test neg/pos 4.366/12.496.
- Protokol: `configs/experiments/gmm_router_clothing.yaml`, identik dengan `gmm_router_full.yaml`
  (Appliances) kecuali `data_config`. Seed 42, 43, 44.
- Run test: seed 42 `c69bb48ea498`, seed 43 `9a29bfbbbac1`, seed 44 `1d22452beba4`.
- Sebelum T7, reviewer memeriksa checklist kebocoran §7 dan isolasi §4a. Verdict: SIAP T7.

## Hasil (test, mean ± std antar 3 seed)
| Baris | Accuracy | F1 | ROC-AUC | Per seed (acc 42/43/44) |
|---|---|---|---|---|
| Global `mean` | 0.9515 ± 0.0014 | 0.9674 ± 0.0008 | 0.9874 ± 0.0003 | 0.9527 / 0.9500 / 0.9517 |
| Global `concat` | 0.9520 ± 0.0013 | 0.9677 ± 0.0007 | 0.9874 ± 0.0003 | 0.9534 / 0.9508 / 0.9517 |
| Global `cross_attn` | 0.9518 ± 0.0006 | 0.9675 ± 0.0006 | 0.9875 ± 0.0002 | 0.9523 / 0.9512 / 0.9518 |
| **Global terbaik (by val)** | 0.9517 ± 0.0006 | 0.9675 ± 0.0006 | 0.9876 ± 0.0002 | 0.9523 / 0.9512 / 0.9517 |
| **Dynamic (GMM+MLP)** | 0.9516 ± 0.0009 | 0.9673 ± 0.0008 | 0.9872 ± 0.0002 | 0.9526 / 0.9507 / 0.9514 |
| Router mayoritas | 0.9518 ± 0.0006 | 0.9675 ± 0.0006 | 0.9875 ± 0.0002 | 0.9523 / 0.9512 / 0.9518 |
| Router acak | 0.9519 ± 0.0012 | 0.9676 ± 0.0008 | 0.9873 ± 0.0002 | 0.9531 / 0.9506 / 0.9520 |
| Oracle (batas atas, pakai label test) | 0.9624 ± 0.0017 | – | – | 0.9627 / 0.9639 / 0.9605 |

Dynamic − Global terbaik (akurasi): -0.0002 ± 0.0004
(per seed +0.0002, -0.0005, -0.0003).

| Seed | Global terbaik (val) | b | c | p McNemar | Routing test (mean/concat/cross_attn) | Akurasi router |
|---|---|---|---|---|---|---|
| 42 | cross_attn | 71 | 67 | 0.799 | 0/8628/8234 | 0.3427 |
| 43 | cross_attn | 21 | 29 | 0.322 | 1544/0/15318 | 0.7197 |
| 44 | mean | 25 | 30 | 0.590 | 7567/5318/3977 | 0.4594 |

b = jumlah sampel yang benar di Dynamic tetapi salah di Global terbaik; c = kebalikannya.

## Kesimpulan
- **Hipotesis tidak didukung di Clothing.** Dynamic tidak lebih akurat daripada Global terbaik
  (selisih rata-rata negatif, McNemar tidak signifikan di ketiga seed). Rata-rata antar seed, Dynamic
  juga tidak lebih baik daripada router mayoritas atau router acak. Selisih jumlah benar per seed
  (42/43/44): vs mayoritas +4/−8/−7, vs acak −9/+2/−9 sampel (dari file test per seed).
- Ini konsisten dengan hasil val. Pada kontrol permutasi, p untuk akurasi Dynamic di val adalah
  0,14 / 1,0 / 0,095. Di seed 44, nilai observasinya tipis di atas persentil ke-95 null (0,95241 vs
  0,95234). Akurasi router di seed 43 p = 0,048. Dengan 20 permutasi, p minimum ≈ 0,048, jadi bukti
  ini lemah dan tidak konsisten antar seed. Di test, keunggulan tersebut tidak muncul.
- Ketiga fusion global hampir setara (selisih < 0,002). Ruang perbaikan oracle sekitar +0,011
  (≈ 179 sampel), tetapi posterior GMM dari embedding tidak menangkap sampel mana yang diuntungkan.
  Pilihan router juga sangat berbeda antar seed.

## Keterbatasan
- Split per review (sama dengan notebook dan Appliances): sekitar 0,1% duplikat user+produk/teks/gambar
  tersebar lintas split (temuan reviewer).
- Model Full mencapai val loss terbaik di epoch 1–6 dari 300 (overfit cepat, Q3).
- Hasil hanya untuk satu sampel 85k dari kategori ini.
