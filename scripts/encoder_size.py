"""Arahan no. 5–7: pengaruh ukuran encoder (small/base/large) pada kualitas representasi & biaya.

Subset train/val dataset (test tidak disentuh). Untuk tiap varian: jumlah parameter, dimensi
embedding, throughput & latensi encode (GPU), memori puncak, lalu akurasi probe linear (val) per
modalitas dan gabungan. Probe sama dengan scripts/diagnosis.py (regresi logistik, L2 tetap).

    python scripts/encoder_size.py --config configs/experiments/gmm_router_electronics.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from adaptive_fusion.data.amazon import DataConfig
from adaptive_fusion.experiments.gmm_router import build_context
from adaptive_fusion.utils.seed import seed_everything
from diagnosis import logreg_fit_predict


def n_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def encode_images(name: str, paths: list[Path], device, batch: int) -> tuple[np.ndarray, dict]:
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    imgs = [Image.open(p).convert("RGB") for p in paths]
    torch.cuda.reset_peak_memory_stats()
    out = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(imgs), batch):
        x = proc(images=imgs[i : i + batch], return_tensors="pt").to(device)
        out.append(model(**x).last_hidden_state[:, 0, :].float().cpu().numpy())
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    # Latensi batch 1 (median 20), termasuk preprocessing
    lat = []
    for img in imgs[:20]:
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(**proc(images=[img], return_tensors="pt").to(device))
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - t)
    stats = {
        "params": n_params(model),
        "throughput_per_s": len(imgs) / total,
        "latency_b1_ms": float(np.median(lat) * 1e3),
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out), stats


@torch.no_grad()
def encode_texts(name: str, texts: list[str], device) -> tuple[np.ndarray, dict]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device=str(device))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    emb = model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    lat = []
    for t in texts[:20]:
        torch.cuda.synchronize()
        s = time.perf_counter()
        model.encode([t], normalize_embeddings=True, show_progress_bar=False)
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - s)
    stats = {
        "params": n_params(model),
        "throughput_per_s": len(texts) / total,
        "latency_b1_ms": float(np.median(lat) * 1e3),
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    del model
    torch.cuda.empty_cache()
    return np.asarray(emb, dtype=np.float32), stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--size-config", type=Path, default=Path("configs/analysis/encoder_size.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(args.size_config.read_text())
    seed_everything(cfg["seed"])
    ctx = build_context(args.config)
    data_cfg = DataConfig.from_yaml(ctx.base / ctx.cfg.data_config, ctx.base)
    csv = pd.read_csv(data_cfg.raw_dir / data_cfg.subset_csv, index_col=0, keep_default_na=False)
    rng = np.random.default_rng(cfg["seed"])
    tr = np.sort(rng.choice(ctx.split.train, cfg["n_train"], replace=False))
    va = np.sort(rng.choice(ctx.split.val, cfg["n_val"], replace=False))
    idx = np.concatenate([tr, va])
    rows = ctx.data.source_row[idx]
    paths = [data_cfg.raw_dir / "images" / f"{r}.jpg" for r in rows]
    y_tr, y_va = ctx.data.y[tr], ctx.data.y[va]
    device = torch.device("cuda")
    n_cls = ctx.data.n_classes
    out: dict = {"n_train": len(tr), "n_val": len(va), "variants": {}}

    def probe(x: np.ndarray) -> dict:
        prob = logreg_fit_predict(
            x[: len(tr)], y_tr, x[len(tr) :], n_cls, cfg["l2"], cfg["max_iter"], device
        )
        pred = prob.argmax(1)
        return {
            "accuracy": float(accuracy_score(y_va, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_va, pred)),
            "macro_f1": float(f1_score(y_va, pred, average="macro")),
        }

    feats: dict[str, dict[str, np.ndarray]] = {}
    for size in cfg["sizes"]:
        img_name, txt_name = cfg["image_models"][size], cfg["text_models"][size]
        print(f"[{size}] {img_name} + {txt_name}", flush=True)
        img, img_stats = encode_images(img_name, paths, device, cfg["image_batch"])
        title, title_stats = encode_texts(
            txt_name, csv["title"].astype(str).iloc[rows].tolist(), device
        )
        text, text_stats = encode_texts(
            txt_name, csv["text"].astype(str).iloc[rows].tolist(), device
        )
        feats[size] = {"image": img, "title": title, "text": text}
        v = {
            "image_model": img_name,
            "text_model": txt_name,
            "dims": {"image": img.shape[1], "text": text.shape[1]},
            "image_encoder": img_stats,
            "text_encoder_title": title_stats,
            "text_encoder_text": text_stats,
            "probe": {m: probe(feats[size][m]) for m in ("image", "title", "text")},
        }
        v["probe"]["image+title+text"] = probe(np.concatenate([img, title, text], 1))
        out["variants"][size] = v
        print(f"  {json.dumps(v['probe'])}", flush=True)
    # Kontrol: embedding base hasil encode ulang harus ≈ cache asli (preprocessing sama)
    if "base" in feats:
        cache = ctx.data.features["image"][idx]
        cos = (cache * feats["base"]["image"]).sum(1) / (
            np.linalg.norm(cache, axis=1) * np.linalg.norm(feats["base"]["image"], axis=1)
        )
        out["base_image_vs_cache_cosine_min"] = float(cos.min())
    out["_meta"] = {
        "config": cfg,
        "dataset_id": ctx.data.dataset_id,
        "gpu": torch.cuda.get_device_name(0),
    }
    path = ctx.base / "results" / ctx.data.dataset_id / "analysis" / "encoder_size.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
