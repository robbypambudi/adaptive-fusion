"""Dataset klasifikasi kategori produk dari metadata Amazon Reviews 2023 (rencana riset lanjutan).

Satu sampel = satu produk. Modalitas: gambar produk utama (DINOv2-base), judul (BGE-base),
deskripsi + fitur produk (BGE-base). Label = ``categories[level]`` (subkategori), hanya kelas
dengan porsi populasi ≥ ``--min-share``, maksimal ``--max-classes`` kelas terbanyak.

Dua lintasan atas file meta: (1) kumpulkan kandidat (label per baris), (2) ambil baris terpilih.
Sampel final bisa mengecualikan produk pilot (``--exclude-csv``) supaya screening dan eksperimen
final tidak berbagi produk.

Keluaran di ``--out`` (sama dengan build review): ``<prefix>.csv`` (kolom ``label``,
``label_name``, ``title``, ``text``, ``parent_asin``, ``image_url``), embedding ``.npy``,
``sample_info.json``, ``download_log.json``, ``images/``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build_full_features import (
    IMAGE_MODEL,
    TEXT_MODEL,
    download_images,
    encode_images,
    encode_texts,
    save_npy,
    sha256_path,
    write_atomic,
)


def main_image_url(images: list[dict]) -> str | None:
    if not images:
        return None
    main = [im for im in images if im.get("variant") == "MAIN"] or images
    im = main[0]
    return im.get("large") or im.get("hi_res") or im.get("thumb")


def product_text(item: dict) -> str:
    parts = [*(item.get("description") or []), *(item.get("features") or [])]
    return " ".join(str(p).strip() for p in parts if str(p).strip())


def eligible_label(item: dict, root: str, level: int) -> str | None:
    """Label = path kategori ``categories[1..level]`` di bawah ``root`` (review: nama level saja
    menggabungkan cabang berbeda, mis. Sports > Fan Shop > Clothing vs ... > Fitness > Clothing)."""
    cats = [str(c) for c in (item.get("categories") or [])]
    if len(cats) <= level or cats[0] != root or not (item.get("title") or "").strip():
        return None
    if main_image_url(item.get("images") or []) is None:
        return None
    return " > ".join(cats[1 : level + 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--expected-sha256", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", required=True, help="categories[0] yang wajib, mis. 'Toys & Games'")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument(
        "--min-share",
        type=float,
        default=0.01,
        help="kelas dipakai bila porsinya di populasi ≥ nilai ini (sama untuk pilot & final)",
    )
    ap.add_argument("--max-classes", type=int, default=20)
    ap.add_argument("--sample-n", type=int, required=True)
    ap.add_argument("--sample-seed", type=int, required=True)
    ap.add_argument(
        "--exclude-csv", type=Path, nargs="*", default=[], help="CSV pilot: produknya dibuang"
    )
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--image-batch", type=int, default=128)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{args.prefix}.csv"
    info_path = out / "sample_info.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    want = {
        "source": args.meta.name,
        "root": args.root,
        "level": args.level,
        "min_share": args.min_share,
        "max_classes": args.max_classes,
        "sample_n": args.sample_n,
        "sample_seed": args.sample_seed,
        "exclude_csv": {str(p): sha256_path(p) for p in args.exclude_csv},
    }
    if csv_path.exists():
        subset = pd.read_csv(csv_path, index_col=0, keep_default_na=False)
        info = json.loads(info_path.read_text())
        got = {k: info.get(k) for k in want}
        if got != want:
            raise ValueError(f"{info_path} = {got}, tidak cocok dengan argumen {want}")
        print(f"CSV sudah ada: {len(subset)} baris")
    else:
        sha = sha256_path(args.meta)
        if sha != args.expected_sha256:
            raise ValueError(f"SHA256 {args.meta} = {sha} != --expected-sha256")
        exclude: set[str] = set()
        for path in args.exclude_csv:
            exclude |= set(pd.read_csv(path, index_col=0)["parent_asin"].astype(str))

        # Lintasan 1: label kandidat per baris
        line_label: list[str | None] = []
        n_lines = 0
        with open(args.meta) as f:
            for line in f:
                n_lines += 1
                item = json.loads(line)
                lab = eligible_label(item, args.root, args.level)
                if lab is not None and str(item.get("parent_asin")) in exclude:
                    lab = None
                line_label.append(lab)
                if n_lines % 500_000 == 0:
                    print(f"  lintasan 1: {n_lines:,} baris", flush=True)
        counts = Counter(lab for lab in line_label if lab is not None)
        n_elig = sum(counts.values())
        classes = [c for c, k in counts.most_common() if k / n_elig >= args.min_share]
        classes = classes[: args.max_classes]
        label_of = {c: i for i, c in enumerate(classes)}
        pool = np.array([i for i, lab in enumerate(line_label) if lab in label_of])
        if len(pool) < args.sample_n:
            raise ValueError(f"kandidat {len(pool)} < --sample-n {args.sample_n}")
        rng = np.random.default_rng(args.sample_seed)
        chosen = np.sort(rng.choice(pool, size=args.sample_n, replace=False))
        chosen_set = set(chosen.tolist())

        # Lintasan 2: ambil baris terpilih
        rows = []
        with open(args.meta) as f:
            for i, line in enumerate(f):
                if i not in chosen_set:
                    continue
                item = json.loads(line)
                lab = line_label[i]
                rows.append(
                    {
                        "label": label_of[lab],
                        "label_name": lab,
                        "title": item["title"].strip(),
                        "text": product_text(item),
                        "parent_asin": str(item.get("parent_asin")),
                        "main_category": item.get("main_category"),
                        "store": item.get("store") or "",
                        "average_rating": item.get("average_rating"),
                        "image_url": main_image_url(item.get("images") or []),
                        "source_line": i,
                    }
                )
        if sha256_path(args.meta) != sha:
            raise RuntimeError(f"{args.meta} berubah selama build")
        subset = pd.DataFrame(rows)
        info = {
            **want,
            "source_sha256": sha,
            "source_bytes": args.meta.stat().st_size,
            "n_lines": n_lines,
            "n_eligible_all_classes": n_elig,
            "n_eligible_in_classes": int(len(pool)),
            "class_counts_population": {c: counts[c] for c in classes},
            "n_classes_dropped": len(counts) - len(classes),
            "excluded_products": len(exclude),
            "class_names": classes,
            "image_model": IMAGE_MODEL,
            "text_model": TEXT_MODEL,
        }
        write_atomic(info_path, lambda p: p.write_text(json.dumps(info, indent=1)))
        write_atomic(csv_path, lambda p: subset.to_csv(p))
        print(f"{len(subset)} produk, {len(classes)} kelas -> {csv_path}")

    log_path = out / "download_log.json"
    if not log_path.exists():
        counts_dl = download_images(subset["image_url"].tolist(), out / "images", args.workers)
        print(f"  status unduhan: {counts_dl}")
        write_atomic(log_path, lambda p: p.write_text(json.dumps(counts_dl, indent=1)))
    image_path = out / f"{args.prefix}_image_emb.npy"
    if not image_path.exists():
        emb = encode_images(len(subset), out / "images", device, args.image_batch)
        write_atomic(image_path, lambda p: save_npy(p, emb))
    for col in ("title", "text"):
        path = out / f"{args.prefix}_{col}_emb.npy"
        if not path.exists():
            emb = encode_texts(subset[col].astype(str).tolist(), device)
            write_atomic(path, lambda p, e=emb: save_npy(p, e))
    image_emb = np.load(image_path)
    valid = np.isfinite(image_emb).all(axis=1)
    per_class = np.bincount(subset["label"].to_numpy()[valid], minlength=len(info["class_names"]))
    if per_class.min() < 20:
        raise ValueError(f"kelas terlalu kecil setelah membuang gambar gagal: {per_class.tolist()}")
    print(
        f"selesai: {valid.sum()} / {len(valid)} valid; kelas valid = "
        f"{np.bincount(subset['label'].to_numpy()[valid]).tolist()}"
    )


if __name__ == "__main__":
    main()
