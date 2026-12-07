# Keputusan Tim: GMM Router

> Jawaban atas pertanyaan terbuka di `docs/spec-gmm-router.md` §3. Dicatat di file terpisah agar spec yang
> sudah disetujui reviewer (SHA256 `64af459e…`, lihat `PLAN-REVIEW-LOG.md`) tidak berubah.

| # | Keputusan (2026-10-29) | Catatan |
|---|---|---|
| Q0 | Pengembangan dan run tahap dev (T1–T6) memakai **run zip** (`appliances_zip1000`). Run besar menjadi data utama setelah artefaknya didapat dari teman tim (config data kedua). | Embedding run besar belum ada di repo. |
| Q1 | `concat` dan `mean` di `baselines.py` **diganti** dengan versi notebook (projection cabang → fusion → post-projection). `cross_attn` ditambahkan. Nama registry tetap. | Tes kontrak tetap berlaku untuk ketiganya. |
| Q2 | Split **tetap** seed 42 untuk semua seed. Seed hanya mengubah inisialisasi model, fold OOF, GMM, dan router. | |
| Q3 | `EPOCHS = PATIENCE = 300` dipertahankan (setara notebook), checkpoint terbaik by loss seleksi. | Dicatat sebagai keterbatasan. |
| Q4 | Seleksi K/PCA/covariance/router berdasarkan **akurasi Dynamic di val**. Jika seri: K terkecil, lalu urutan grid. | |
| Q5 | 3 seed: 42, 43, 44. | |
| Q6 | Run besar diasumsikan memakai resep split yang sama sampai teman tim mengonfirmasi. | |
| Q0 (revisi) | Pengguna minta dataset penuh: **semua 84.949 review Appliances bergambar** dibangun ulang sendiri dari zip (`scripts/build_full_features.py`, config `appliances_full`). Hasil unduhan gambar bisa berbeda dari run besar teman tim, jadi angkanya tidak identik dengan run itu. | Pilihan pengguna (bukan menunggu artefak teman tim). |
| Lingkup build | Kode + tes + run nyata T1–T6 (train/val). **Test set baru dipakai (T7) setelah inspeksi kode lolos.** | Jawaban pengguna saat build. |
| Dataset kedua (2026-11-25) | Permintaan tim: tambah kategori **Clothing_Shoes_and_Jewelry** (Amazon Reviews 2023, file `raw/review_categories/Clothing_Shoes_and_Jewelry.jsonl` dari HuggingFace `McAuley-Lab/Amazon-Reviews-2023`). Kategori ini ~66 juta review (3.869.659 bergambar, `n_image_reviews` di `sample_info.json`), jadi diambil **sampel acak seragam 84.949 review bergambar** (= jumlah baris `appliances_full`), `numpy default_rng(42)`, tanpa pengembalian, urutan file. Config `clothing_85k`; protokol training/OOF/GMM/router/permutasi identik `appliances_full`. Dijalankan sampai T7. | Pilihan pengguna (ukuran sampel dan lingkup eksekusi). Provenance sampel: `data/raw/amazon_review_2023_clothing_85k/sample_info.json` (SHA256 sumber, jumlah review bergambar, seed). |
| Dataset ketiga (2026-11-26) | Permintaan pengguna: tambah kategori **Electronics** (file `raw/review_categories/Electronics.jsonl`, HF `McAuley-Lab/Amazon-Reviews-2023`, SHA256 LFS `bf11cf9c…`). Sampel acak seragam **84.949 review bergambar** (seed 42), aturan sampling sama dengan `clothing_85k`. Config `electronics_85k`; protokol identik `appliances_full`/`clothing_85k`. Dijalankan sampai T7. | Pilihan pengguna ("jalankan yang electronic dulu"); ukuran sampel disamakan agar sebanding dengan Clothing. Provenance: `data/raw/amazon_review_2023_electronics_85k/sample_info.json`. |
