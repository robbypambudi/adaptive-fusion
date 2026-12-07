"""Fase 1 (dataset penuh): review Amazon Reviews 2023 yang punya gambar → CSV + embedding.

Mengikuti notebook ``adaptive_fusion new.ipynb`` Bagian 2–5:
- baris = review dengan ``images`` tidak kosong (urutan file), label dari ``rating``;
  default SEMUA review bergambar; ``--sample-n`` mengambil sampel acak seragam (kategori besar);
- gambar = gambar pertama (``small_image_url``) → DINOv2-base CLS (768-d); gagal unduh → NaN;
- teks = ``title`` dan ``text`` di-encode terpisah dengan BGE-base-en-v1.5 (dinormalisasi).

Keluaran (tulis-sekali; keluaran yang sudah ada dipakai ulang, tidak ditimpa) di ``--out``:
``<prefix>.csv``, ``<prefix>_{image,title,text}_emb.npy``, ``images/`` (cache unduhan),
``download_log.json``, ``sample_info.json``. Unduhan bisa dilanjutkan.

    # Appliances (zip notebook, semua review bergambar)
    python scripts/build_full_features.py --zip datasets/amazon_review_2023-*.zip \
        --out data/raw/amazon_review_2023_full
    # Clothing_Shoes_and_Jewelry (JSONL HF/UCSD, sampel acak 84.949)
    python scripts/build_full_features.py \
        --jsonl datasets/amazon_2023_raw/Clothing_Shoes_and_Jewelry.jsonl \
        --category Clothing_Shoes_and_Jewelry --prefix clothing --sample-n 84949 \
        --out data/raw/amazon_review_2023_clothing_85k
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import time
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image

IMAGE_MODEL = "facebook/dinov2-base"
TEXT_MODEL = "BAAI/bge-base-en-v1.5"
COLUMNS = ["rating", "title", "text", "parent_asin", "user_id", "images", "review_time"]


def iter_review_lines(source: Path, category: str) -> Iterator[str]:
    """Baris JSONL review dari zip notebook (``*/<category>.jsonl``), ``.jsonl.gz``, ``.jsonl``."""
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            name = next((n for n in zf.namelist() if n.endswith(f"/{category}.jsonl")), None)
            if name is None:
                raise FileNotFoundError(f"{source} tidak berisi */{category}.jsonl")
            with zf.open(name) as raw:
                yield from io.TextIOWrapper(raw, encoding="utf-8")
    elif source.suffix == ".gz":
        with gzip.open(source, "rt", encoding="utf-8") as f:
            yield from f
    else:
        with open(source, encoding="utf-8") as f:
            yield from f


def iter_image_reviews(source: Path, category: str) -> Iterator[dict]:
    """Review dengan minimal satu gambar, urutan file.

    Prefilter string: kunci ``"images": []`` (tanpa escape) hanya bisa muncul sebagai kunci JSON,
    karena tanda kutip di dalam nilai string selalu di-escape. Baris lain tetap di-parse dan dicek
    ``images``-nya, jadi hasilnya sama dengan mem-parse semua baris.
    """
    for line in iter_review_lines(source, category):
        if '"images": []' in line:
            continue
        r = json.loads(line)
        if r.get("images"):
            yield r


def review_row(r: dict) -> dict:
    return {
        "rating": float(r["rating"]),
        "title": r.get("title") or "",
        "text": r.get("text") or "",
        "parent_asin": r.get("parent_asin"),
        "user_id": r.get("user_id"),
        "images": json.dumps(r["images"]),
        "review_time": pd.to_datetime(r["timestamp"], unit="ms"),
        "first_image": r["images"][0].get("small_image_url"),
    }


def sample_positions(n_total: int, sample_n: int, seed: int) -> np.ndarray:
    """Posisi (di antara review bergambar) yang diambil: acak tanpa pengembalian, urut file."""
    if not 0 < sample_n <= n_total:
        raise ValueError(f"sample_n={sample_n} harus di 1..{n_total}")
    return np.sort(np.random.default_rng(seed).choice(n_total, size=sample_n, replace=False))


def read_image_reviews(
    source: Path,
    category: str = "Appliances",
    sample_n: int | None = None,
    sample_seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Review bergambar (urutan file). ``sample_n`` → sampel acak seragam (dua lintasan file).

    Mengembalikan ``(subset, info)``; ``info`` dicatat ke ``sample_info.json`` untuk provenance.
    """
    info: dict = {"source": source.name, "category": category}
    if sample_n is None:
        rows = [review_row(r) for r in iter_image_reviews(source, category)]
        info.update(n_image_reviews=len(rows), sample_n=None)
        return pd.DataFrame(rows), info
    n_total = sum(1 for _ in iter_image_reviews(source, category))
    print(f"  {n_total} review bergambar di sumber; ambil {sample_n} (seed {sample_seed})")
    positions = sample_positions(n_total, sample_n, sample_seed)
    keep = set(positions.tolist())
    rows = []
    n_second = 0
    for k, r in enumerate(iter_image_reviews(source, category)):
        n_second += 1
        if k in keep:
            rows.append({**review_row(r), "source_image_pos": k})
    # File yang membesar/berubah di antara dua lintasan ditolak (bukan hanya file yang menyusut).
    if n_second != n_total or len(rows) != sample_n:
        raise RuntimeError(
            f"sumber berubah di antara dua lintasan: {n_second} != {n_total} review bergambar"
        )
    info.update(
        n_image_reviews=n_total,
        sample_n=sample_n,
        sample_seed=sample_seed,
        method="numpy default_rng(seed).choice(n_image_reviews, sample_n, replace=False), "
        "diurutkan (urutan file); source_image_pos = posisi di antara review bergambar",
    )
    return pd.DataFrame(rows), info


def read_reviews_csv(path: Path) -> pd.DataFrame:
    """Baca ulang ``appliances.csv`` (saat dilanjutkan) tanpa mengubah teks (REV-010).

    Default pandas mengubah teks seperti ``NA``/``N/A``/``None`` menjadi NaN dan bisa mem-parse
    angka; di sini ``title``/``text`` dibaca apa adanya sebagai string, sama seperti build baru.
    """
    return pd.read_csv(path, index_col=0, keep_default_na=False, dtype={"title": str, "text": str})


def text_inputs(subset: pd.DataFrame, col: str) -> list[str]:
    """Input encoder teks; dipakai sama persis oleh build baru dan build yang dilanjutkan."""
    return subset[col].astype(str).tolist()


def download_images(urls: list[str | None], image_dir: Path, workers: int) -> dict[str, int]:
    """Unduh paralel ke ``images/<baris>.jpg``; file yang sudah ada dilewati (bisa dilanjutkan)."""
    image_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))

    def fetch(i: int, url: str | None) -> tuple[int, str]:
        target = image_dir / f"{i}.jpg"
        if target.exists():
            return i, "cached"
        if not url:
            return i, "no_url"
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200 and resp.content:
                    tmp = target.with_suffix(".part")
                    tmp.write_bytes(resp.content)
                    tmp.rename(target)
                    return i, "ok"
                if resp.status_code in (403, 404, 410):
                    return i, f"http_{resp.status_code}"
            except requests.RequestException:
                pass
            time.sleep(1.5 * (attempt + 1))
        return i, "failed"

    status: dict[int, str] = {}
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, i, u) for i, u in enumerate(urls)]
        for k, fut in enumerate(as_completed(futures), 1):
            i, s = fut.result()
            status[i] = s
            if k % 5000 == 0:
                print(f"  unduh {k}/{len(urls)} ({time.time() - start:.0f}s)", flush=True)
    counts: dict[str, int] = {}
    for s in status.values():
        counts[s] = counts.get(s, 0) + 1
    return counts


@torch.no_grad()
def encode_images(n: int, image_dir: Path, device: torch.device, batch_size: int) -> np.ndarray:
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(IMAGE_MODEL)
    model = AutoModel.from_pretrained(IMAGE_MODEL).to(device).eval()
    out = np.full((n, 768), np.nan, dtype=np.float32)
    batch_idx: list[int] = []
    batch_img: list[Image.Image] = []

    def flush() -> None:
        if not batch_idx:
            return
        inputs = processor(images=batch_img, return_tensors="pt").to(device)
        cls = model(**inputs).last_hidden_state[:, 0, :].float().cpu().numpy()
        out[batch_idx] = cls
        batch_idx.clear()
        batch_img.clear()

    bad = 0
    for i in range(n):
        path = image_dir / f"{i}.jpg"
        if not path.exists():
            continue
        try:
            img = Image.open(path).convert("RGB")
        except Exception:  # gambar rusak → tetap NaN, seperti notebook
            bad += 1
            continue
        batch_idx.append(i)
        batch_img.append(img)
        if len(batch_idx) == batch_size:
            flush()
        if (i + 1) % 10000 == 0:
            print(f"  encode gambar {i + 1}/{n}", flush=True)
    flush()
    print(f"  gambar rusak/tidak terbaca: {bad}")
    return out


def encode_texts(texts: list[str], device: torch.device) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(TEXT_MODEL, device=str(device))
    texts = [t if isinstance(t, str) and t.strip() else "" for t in texts]
    return model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)


def sha256_path(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_atomic(path: Path, writer) -> None:
    """Tulis ke file sementara lalu rename: file keluaran selalu utuh atau tidak ada."""
    tmp = path.with_name(f".{path.name}.tmp")
    writer(tmp)
    tmp.rename(path)


def save_npy(path: Path, arr: np.ndarray) -> None:
    with open(path, "wb") as f:  # np.save ke handle: nama file sementara tidak diberi akhiran .npy
        np.save(f, arr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", type=Path, help="zip artefak notebook (berisi */<category>.jsonl)")
    src.add_argument("--jsonl", type=Path, help="file review <category>.jsonl atau .jsonl.gz")
    parser.add_argument("--category", default="Appliances")
    parser.add_argument("--prefix", default="appliances", help="awalan nama file keluaran")
    parser.add_argument("--sample-n", type=int, default=None, help="sampel acak review bergambar")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument(
        "--expected-sha256", default=None, help="SHA256 sumber (mis. LFS HF); dicek sebelum build"
    )
    parser.add_argument("--out", type=Path, default=Path("data/raw/amazon_review_2023_full"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--image-batch", type=int, default=128)
    args = parser.parse_args()
    source: Path = args.zip or args.jsonl
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prefix = args.prefix

    # Setiap tahap dilanjutkan dari keluaran yang sudah selesai (REV-007); keluaran yang sudah
    # ada dipakai ulang dan tidak pernah ditimpa. CSV ditulis terakhir (penanda tahap selesai).
    csv_path, url_path = out / f"{prefix}.csv", out / "first_image_urls.json"
    info_path = out / "sample_info.json"
    if csv_path.exists() and url_path.exists():
        subset = read_reviews_csv(csv_path)
        print(f"CSV sudah ada: {len(subset)} baris")
        if args.sample_n is not None and not info_path.exists():
            raise ValueError(f"--sample-n diberikan tetapi {info_path} tidak ada")
        if info_path.exists():
            info = json.loads(info_path.read_text())
            want = {"source": source.name, "category": args.category, "sample_n": args.sample_n}
            if args.sample_n is not None:
                want["sample_seed"] = args.sample_seed
            got = {k: info.get(k) for k in want}
            if got != want:
                raise ValueError(f"{info_path} = {got}, tidak cocok dengan argumen {want}")
    else:
        # Hash sebelum dan sesudah kedua lintasan: sumber yang berubah (mis. masih diunduh) ditolak.
        sha_before = sha256_path(source)
        if args.expected_sha256 and sha_before != args.expected_sha256:
            raise ValueError(f"SHA256 {source} = {sha_before} != --expected-sha256")
        subset, info = read_image_reviews(source, args.category, args.sample_n, args.sample_seed)
        if sha256_path(source) != sha_before:
            raise RuntimeError(f"{source} berubah selama build")
        info["source_sha256"] = sha_before
        info["source_bytes"] = source.stat().st_size
        cols = COLUMNS + (["source_image_pos"] if "source_image_pos" in subset else [])
        write_atomic(url_path, lambda p: subset["first_image"].to_json(p, orient="values"))
        write_atomic(info_path, lambda p: p.write_text(json.dumps(info, indent=1)))
        write_atomic(csv_path, lambda p: subset[cols].to_csv(p))
        print(f"{len(subset)} review dengan gambar -> {csv_path}")
    urls = json.loads(url_path.read_text())
    if len(urls) != len(subset):
        raise ValueError(f"first_image_urls.json tidak cocok dengan {csv_path.name}")

    log_path = out / "download_log.json"
    if log_path.exists():
        print(f"unduhan sudah selesai: {json.loads(log_path.read_text())}")
    else:
        print(f"unduh {len(urls)} gambar ({args.workers} thread)")
        counts = download_images(urls, out / "images", args.workers)
        print(f"  status unduhan: {counts}")
        write_atomic(log_path, lambda p: p.write_text(json.dumps(counts, indent=1)))

    image_path = out / f"{prefix}_image_emb.npy"
    if image_path.exists():
        image_emb = np.load(image_path)
        print(f"embedding gambar sudah ada: {image_emb.shape}")
    else:
        print(f"encode gambar ({IMAGE_MODEL}, {device})")
        image_emb = encode_images(len(urls), out / "images", device, args.image_batch)
        write_atomic(image_path, lambda p: save_npy(p, image_emb))
    for col in ("title", "text"):
        path = out / f"{prefix}_{col}_emb.npy"
        if path.exists():
            print(f"embedding {col} sudah ada")
            continue
        print(f"encode {col} ({TEXT_MODEL})")
        emb = encode_texts(text_inputs(subset, col), device)
        write_atomic(path, lambda p, e=emb: save_npy(p, e))

    valid = np.isfinite(image_emb).all(axis=1)
    labels = (subset["rating"].to_numpy() >= 4).astype(int)
    print(
        f"selesai: {valid.sum()} / {len(valid)} sampel valid; "
        f"kelas valid (neg/pos) = {np.bincount(labels[valid], minlength=2).tolist()}"
    )


if __name__ == "__main__":
    main()
