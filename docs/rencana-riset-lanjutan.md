# Rencana Riset Lanjutan: Kapan Dynamic Fusion Bisa Menang?

**Dibuat:** 2026-12-03. **Status:** rencana, ditulis sebelum melihat data kandidat baru (pra-registrasi
ringan, supaya kriteria tidak disesuaikan setelah melihat hasil).
**Dasar:** arahan Bu Ratih (8 poin analisis) dan permintaan Robby untuk mencoba dataset lain yang
lebih berpeluang, dengan pemilihan dataset diserahkan ke analisis ini.

## 1. Posisi saat ini
Di tiga dataset (Appliances, Clothing, Electronics), tugasnya sama: sentimen review (rating ≥ 4)
dari gambar review + judul + teks. Hasilnya konsisten: Dynamic ≈ Global terbaik ≈ router mayoritas,
McNemar tidak signifikan (EXP-002, EXP-003, EXP-004). Mengganti kategori dengan tugas yang sama
kemungkinan besar mengulang hasil yang sama, jadi itu bukan langkah yang informatif.

## 2. Hipotesis penyebab kegagalan (diuji di Fase A)
| Kode | Hipotesis | Cara uji |
|---|---|---|
| H1 | Teks mendominasi sentimen; gambar review hampir tidak membawa informasi label, sehingga ketiga fusion berperilaku seperti satu model teks | probe unimodal & ablation modalitas |
| H2 | Efek plafon: akurasi ~95%, sisa error sebagian besar noise label (mis. rating 3, teks positif tetapi rating rendah) | analisis error per rating, panjang teks |
| H3 | Label "fusion terbaik per sampel" berisik: ditentukan oleh selisih confidence kecil, tidak stabil antar seed | kesepakatan label antar seed, margin confidence |
| H4 | Label router tidak bisa diprediksi dari embedding (routability rendah) | classifier embedding → label router, dibanding mayoritas |
| H5 | Pergeseran distribusi label router OOF (train) vs model Full (val/test) | bandingkan distribusi & kesepakatan |

## 3. Kondisi yang dibutuhkan agar routing per sampel berguna
Turunan dari H1–H5. Dataset yang berpeluang harus memenuhi:
1. **Modalitas saling melengkapi:** setiap modalitas punya informasi label sendiri (akurasi probe
   unimodal jauh di atas mayoritas), dan modalitas terbaik berbeda antar sampel.
2. **Ada ruang perbaikan:** akurasi tidak di plafon; selisih oracle vs global terbaik besar.
3. **Fusion global berbeda nyata:** ketiga metode tidak setara (kalau setara, label router = noise).
4. **Label router bisa dipelajari:** routability (balanced accuracy prediktor label router dari
   input) di atas mayoritas pada data validasi.

## 4. Kandidat dataset (semua dari Amazon Reviews 2023, McAuley Lab)
Prioritas awal (hipotesis, akan diverifikasi dengan screening):
| ID | Tugas | Modalitas | Alasan berpeluang |
|---|---|---|---|
| K1 | Klasifikasi subkategori produk Toys_and_Games (`categories[1]`) | gambar produk, judul, deskripsi+fitur | gambar produk informatif untuk kategori; deskripsi sering kosong → kontribusi modalitas bervariasi antar sampel |
| K2 | Subkategori Home_and_Kitchen | sama | kategori visual beragam (furnitur, peralatan dapur, tekstil) |
| K3 | Subkategori Sports_and_Outdoors | sama | campuran produk visual dan teknis |
| K4 | Kategori Amazon_Fashion (bila label kategori tersedia cukup) | sama | domain sangat visual |
| K5 | Sentimen 3 kelas (neg/netral/pos) pada Clothing yang sudah ada | gambar review, judul, teks | kontrol: tugas sama, lebih sulit; menguji H2 tanpa unduhan baru |

## 5. Protokol screening (Fase B)
- Per kandidat: sampel pilot ~12.000 produk, **disjoint** dari sampel final (ID produk pilot
  dikeluarkan saat menyusun sampel final). Pilot hanya train/val; tidak ada test.
- Ukuran: probe unimodal, tiga fusion (training singkat), oracle gap, selisih antar fusion global,
  routability label router (dari OOF), indeks heterogenitas modalitas.
- Validasi alat screening: Clothing dan Electronics harus mendapat skor rendah (kalau tidak, alat
  screening tidak menjelaskan kegagalan dan harus diperbaiki dulu).
- Dataset final dipilih dengan aturan tertulis: memenuhi kondisi 1–4, lalu routability tertinggi.

## 6. Eksekusi final (Fase C)
Protokol T3–T7 identik (3 seed, seleksi di val, test sekali), ditambah baseline unimodal
dan analisis Fase A. Hasil boleh negatif; yang dilaporkan apa adanya.

## 7. Pemetaan arahan Bu Ratih
| No | Arahan | Dikerjakan di |
|---|---|---|
| 1 | Penyebab performa rendah | Fase A (H1–H5) |
| 2 | Distribusi, komposisi, fitur, hubungan antarfitur | Fase A: statistik data, panjang teks, kosong/duplikat, korelasi & CKA antar embedding |
| 3 | Modalitas | Fase A/C: probe unimodal, ablation pasangan, kontribusi per sampel |
| 4 | Banyak metrik | accuracy, balanced acc, macro-F1, MCC, ROC-AUC, PR-AUC, Brier, ECE |
| 5 | Ukuran embedding | reduksi dimensi (PCA 16–768) dan varian model (small/base/large) di subset |
| 6 | Komputasi | parameter, FLOPs, waktu training per tahap, memori GPU |
| 7 | Latensi | waktu inferensi per sampel: encoder, tiap fusion, router, pipeline Dynamic |
| 8 | Perspektif lain | kalibrasi, analisis error, stabilitas antar seed, biaya vs akurasi |

## 8. Aturan yang tetap berlaku
Test hanya dipakai sekali per dataset untuk hipotesis utama. Analisis tambahan pada model yang
sudah final (metrik lain, latensi) dihitung dari prediksi model yang sama tanpa seleksi ulang;
analisis yang memilih sesuatu (dimensi embedding, modalitas) memakai val.

## 9. Catatan pelaksanaan (log keputusan)
- **2026-12-03, K4 gugur:** `meta_Amazon_Fashion` tidak punya `categories` (kosong di semua baris
  yang diperiksa), jadi tidak ada label kategori.
- **2026-12-03, pilot v1 dibatalkan (temuan reviewer):** label memakai nama level saja
  (`categories[level]`), sehingga cabang berbeda tergabung (Sports: "Clothing" dari Fan Shop dan
  Exercise & Fitness) dan produk dengan root lain ikut masuk (Toys). Ambang `--min-count` dihitung
  di populasi sehingga kelas Home berisi 3 sampel. Direktori `data/raw/amazon_2023_meta_*_pilot`
  dan `..._home11_pilot` tidak dipakai untuk analisis.
- **Pilot v2 (dipakai):** label = path di bawah root yang diwajibkan, kelas ≥ 1% populasi
  (maks 20), 12.000 produk, seed 7. Level: Toys & Games L1 (18 kelas, cakupan 98%),
  Home & Kitchen L1 (11 kelas, 99%), Sports & Outdoors L2 (20 kelas teratas; L1 hanya 7 kelas
  kasar). Dataset final wajib `--exclude-csv` **semua** pilot dari file meta yang sama
  (v1 dan v2), agar produk pilot tidak masuk sampel final.
- **Latensi:** diukur dengan 1 thread BLAS/torch (`cpu_threads`), karena tanpa kendali thread
  angka Dynamic di CPU tergelembung ~4× oleh kontensi pool thread (temuan reviewer).
- **Kode:** `src/` tidak boleh berubah antara tahap dev dan T7 dataset final (run_id memuat
  fingerprint kode).
