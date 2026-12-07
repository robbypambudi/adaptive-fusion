"""Fase A: diagnosis mengapa Dynamic Fusion tidak menang (docs/rencana-riset-lanjutan.md).

Menjawab arahan Bu Ratih no. 1–8 untuk satu dataset yang T7-nya sudah selesai. Tidak ada seleksi
model di test: probe dan analisis router memakai train/val; metrik tambahan di test dihitung dari
prediksi model final yang sama (checkpoint Full + router terpilih), tanpa memilih ulang apa pun.

Pakai::

    python scripts/diagnosis.py --config configs/experiments/gmm_router_electronics.yaml \
        --parts data,embedding,probe,router,metrics,compute
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from adaptive_fusion.data.amazon import DataConfig
from adaptive_fusion.experiments.gmm_router import (
    _load_full_model,
    build_context,
    load_confidences,
    load_run,
)
from adaptive_fusion.router.gmm import GMMFeaturizer, stack_modalities
from adaptive_fusion.router.metrics import select_per_sample
from adaptive_fusion.router.mlp import RouterConfig, RouterMLP, predict_routes
from adaptive_fusion.train import predict_proba
from adaptive_fusion.utils.seed import seed_everything

ALL_PARTS = ("data", "embedding", "probe", "router", "metrics", "compute")


# ----------------------------------------------------------------------------- utilitas


def logreg_fit_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    n_classes: int,
    l2: float,
    max_iter: int,
    device: torch.device,
) -> np.ndarray:
    """Regresi logistik multinomial full-batch (LBFGS, GPU). Standarisasi dari train saja."""
    mu = x_tr.mean(0, keepdims=True)
    sd = x_tr.std(0, keepdims=True) + 1e-6
    xt = torch.as_tensor((x_tr - mu) / sd, dtype=torch.float32, device=device)
    xe = torch.as_tensor((x_ev - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    w = torch.zeros(xt.shape[1], n_classes, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(xt @ w + b, yt) + l2 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return torch.softmax(xe @ w + b, dim=1).cpu().numpy()


def ece(y: np.ndarray, prob: np.ndarray, n_bins: int) -> float:
    """Expected calibration error top-label; bin di [1/C, 1] (biner: [0,5; 1])."""
    conf = prob.max(1)
    correct = (prob.argmax(1) == y).astype(float)
    edges = np.linspace(1 / prob.shape[1], 1.0, n_bins + 1)
    total = 0.0
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        m = (conf >= lo) & (conf <= hi) if k == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def extended_metrics(y: np.ndarray, prob: np.ndarray, bins: int) -> dict:
    """Arahan no. 4: tidak hanya akurasi. ``prob`` = ``[n, C]``; prediksi = argmax."""
    n_cls = prob.shape[1]
    pred = prob.argmax(1)
    p_true = np.clip(prob[np.arange(len(y)), y], 1e-7, 1.0)
    onehot = np.eye(n_cls)[y]
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(n_cls))),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=range(n_cls))),
        "mcc": float(matthews_corrcoef(y, pred)),
        "nll": float(-np.mean(np.log(p_true))),
        "brier": float(np.mean(((prob - onehot) ** 2).sum(1))),
        "ece": ece(y, prob, bins),
    }
    if n_cls == 2:
        pp = prob[:, 1]
        out |= {
            "f1_pos": float(f1_score(y, pred)),
            "f1_neg": float(f1_score(1 - y, 1 - pred)),
            "roc_auc": float(roc_auc_score(y, pp)),
            "pr_auc_pos": float(average_precision_score(y, pp)),
            "pr_auc_neg": float(average_precision_score(1 - y, 1 - pp)),
            "brier_pos": float(brier_score_loss(y, pp)),
            "recall_neg": float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
        }
    else:
        top3 = np.argsort(-prob, axis=1)[:, :3]
        out |= {
            "roc_auc_ovr_macro": float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
            if len(np.unique(y)) == n_cls
            else None,
            "top3_accuracy": float((top3 == y[:, None]).any(1).mean()),
        }
    return out


def describe(x: np.ndarray) -> dict[str, float]:
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {
        "mean": float(x.mean()),
        **{f"p{p}": float(v) for p, v in zip((5, 25, 50, 75, 95), q, strict=True)},
    }


def linear_cka(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    hsic = np.linalg.norm(a.T @ b, "fro") ** 2
    return float(hsic / (np.linalg.norm(a.T @ a, "fro") * np.linalg.norm(b.T @ b, "fro")))


def word_len(s: pd.Series) -> np.ndarray:
    return s.fillna("").astype(str).str.split().str.len().to_numpy()


# ----------------------------------------------------------------------------- bagian analisis


def part_data(ctx, csv: pd.DataFrame) -> dict[str, Any]:
    """Arahan no. 1–2: distribusi, komposisi, karakteristik atribut (review atau produk)."""
    valid = csv.iloc[ctx.data.source_row].reset_index(drop=True)
    y = ctx.data.y
    n_cls = ctx.data.n_classes
    tl, xl = word_len(valid["title"]), word_len(valid["text"])
    names = (
        valid.groupby("label")["label_name"].first().reindex(range(n_cls)).tolist()
        if "label_name" in valid
        else [str(c) for c in range(n_cls)]
    )
    counts = np.bincount(y, minlength=n_cls)
    out: dict[str, Any] = {
        "n_csv": int(len(csv)),
        "n_valid": int(ctx.data.n),
        "n_classes": n_cls,
        "class_names": names,
        "class_counts": counts.tolist(),
        "majority_share": float(counts.max() / counts.sum()),
        "imbalance_ratio_max_min": float(counts.max() / max(counts.min(), 1)),
        "label_entropy_bits": float(
            -(counts / counts.sum() * np.log2(counts / counts.sum() + 1e-12)).sum()
        ),
        "split_sizes": {k: int(len(getattr(ctx.split, k))) for k in ("train", "val", "test")},
        "split_class_share": {
            k: (np.bincount(y[getattr(ctx.split, k)], minlength=n_cls) / len(getattr(ctx.split, k)))
            .round(4)
            .tolist()
            for k in ("train", "val", "test")
        },
        "title_words": describe(tl),
        "text_words": describe(xl),
        "text_words_median_by_label": {
            names[c]: float(np.median(xl[y == c])) for c in range(n_cls)
        },
        "empty_text_share": float((xl == 0).mean()),
        "short_text_share": {f"<= {k} kata": float((xl <= k).mean()) for k in (3, 10, 20)},
        "duplicate_text_share": float(valid["text"].fillna("").duplicated(keep=False).mean()),
        "duplicate_title_share": float(valid["title"].fillna("").duplicated(keep=False).mean()),
        "n_products": int(valid["parent_asin"].nunique()),
    }
    if "rating" in valid:
        out["rating_counts"] = {
            str(k): int(v) for k, v in valid["rating"].value_counts().sort_index().items()
        }
        out["text_words_by_rating"] = {
            str(r): float(np.median(xl[valid["rating"].to_numpy() == r]))
            for r in sorted(valid["rating"].unique())
        }
        out["rating3_share"] = float((valid["rating"] == 3).mean())
    if "user_id" in valid:
        out["n_users"] = int(valid["user_id"].nunique())
        out["reviews_per_product"] = describe(
            valid["parent_asin"].value_counts().to_numpy().astype(float)
        )
    if "store" in valid:
        out["n_stores"] = int(valid["store"].nunique())
    if "images" in valid:
        n_img = valid["images"].fillna("[]").str.count("small_image_url").to_numpy()
        out["images_per_review"] = describe(n_img.astype(float))
    return out


def part_embedding(ctx, cfg: dict, rng: np.random.Generator) -> dict[str, Any]:
    """Arahan no. 2 & 5: spektrum, dimensi efektif, dan keterkaitan antar modalitas (train)."""
    tr = ctx.split.train
    sub = rng.choice(tr, size=min(cfg["embedding"]["pca_subsample"], len(tr)), replace=False)
    out: dict[str, Any] = {"per_modality": {}, "cka": {}}
    for name, arr in sorted(ctx.data.features.items()):
        x = arr[sub].astype(np.float64)
        ev = PCA().fit(x - x.mean(0)).explained_variance_ratio_
        cum = np.cumsum(ev)
        out["per_modality"][name] = {
            "dim": int(arr.shape[1]),
            "norm": describe(np.linalg.norm(arr[sub], axis=1)),
            "pca_dims_for": {
                f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in (0.5, 0.8, 0.9, 0.95)
            },
            "participation_ratio": float(ev.sum() ** 2 / (ev**2).sum()),
        }
    csub = sub[: cfg["embedding"]["cka_subsample"]]
    names = sorted(ctx.data.features)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            out["cka"][f"{a}~{b}"] = linear_cka(
                ctx.data.features[a][csub].astype(np.float64),
                ctx.data.features[b][csub].astype(np.float64),
            )
    if {"title", "text"} <= set(names):
        t, x = ctx.data.features["title"][csub], ctx.data.features["text"][csub]
        cos = (t * x).sum(1) / (np.linalg.norm(t, axis=1) * np.linalg.norm(x, axis=1))
        out["title_text_cosine"] = describe(cos)
    return out


def part_probe(ctx, cfg: dict, device: torch.device) -> dict[str, Any]:
    """Arahan no. 3 & 5: probe linear per modalitas/kombinasi dan per ukuran embedding (val)."""
    p = cfg["probe"]
    tr, va = ctx.split.train, ctx.split.val
    y_tr, y_va = ctx.data.y[tr], ctx.data.y[va]
    feats = ctx.data.features

    n_cls = ctx.data.n_classes

    def run(x_tr, x_va) -> dict[str, Any]:
        t0 = time.perf_counter()
        prob = logreg_fit_predict(x_tr, y_tr, x_va, n_cls, p["l2"], p["max_iter"], device)
        fit_s = time.perf_counter() - t0
        pred = prob.argmax(1)
        auc = (
            roc_auc_score(y_va, prob[:, 1])
            if n_cls == 2
            else roc_auc_score(y_va, prob, multi_class="ovr", average="macro")
        )
        return {
            "accuracy": float(accuracy_score(y_va, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_va, pred)),
            "macro_f1": float(f1_score(y_va, pred, average="macro")),
            "roc_auc": float(auc),
            "fit_seconds": fit_s,
            "_correct": pred == y_va,
            "_prob": prob[np.arange(len(y_va)), y_va],  # P(kelas benar)
        }

    out: dict[str, Any] = {
        "majority_val_acc": float(np.bincount(y_va).max() / len(y_va)),
        "modality": {},
    }
    for mods in p["modality_sets"]:
        key = "+".join(mods)
        x_tr = np.concatenate([feats[m][tr] for m in mods], 1)
        x_va = np.concatenate([feats[m][va] for m in mods], 1)
        out["modality"][key] = run(x_tr, x_va)
        print(f"  probe {key}: {out['modality'][key]['accuracy']:.4f}", flush=True)

    # Heterogenitas modalitas per sampel: siapa yang benar sendirian?
    c = {
        m: out["modality"][m]["_correct"]
        for m in ("image", "title", "text")
        if m in out["modality"]
    }
    if len(c) == 3:
        only = {
            m: float((c[m] & ~np.logical_or.reduce([c[o] for o in c if o != m])).mean()) for m in c
        }
        out["per_sample"] = {
            "only_this_modality_correct": only,
            "all_unimodal_correct": float(np.logical_and.reduce(list(c.values())).mean()),
            "no_unimodal_correct": float((~np.logical_or.reduce(list(c.values()))).mean()),
            "unimodal_oracle_acc": float(np.logical_or.reduce(list(c.values())).mean()),
            "all_modalities_probe_acc": out["modality"]["image+title+text"]["accuracy"],
        }
        # Korelasi P(kelas benar) image vs text: apakah informasinya redundan?
        out["per_sample"]["corr_prob_image_text"] = float(
            np.corrcoef(out["modality"]["image"]["_prob"], out["modality"]["text"]["_prob"])[0, 1]
        )

    out["pca_dim"] = {}
    for mods in (["image"], ["title"], ["text"], ["image", "title", "text"]):
        key = "+".join(mods)
        out["pca_dim"][key] = {}
        for d in p["pca_dims"]:
            parts_tr, parts_va = [], []
            for m in mods:
                x_tr, x_va = feats[m][tr].astype(np.float64), feats[m][va].astype(np.float64)
                if d < x_tr.shape[1]:
                    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
                    pca = PCA(n_components=d, random_state=0).fit((x_tr - mu) / sd)
                    x_tr, x_va = pca.transform((x_tr - mu) / sd), pca.transform((x_va - mu) / sd)
                parts_tr.append(x_tr)
                parts_va.append(x_va)
            r = run(np.concatenate(parts_tr, 1), np.concatenate(parts_va, 1))
            out["pca_dim"][key][str(d)] = {k: v for k, v in r.items() if not k.startswith("_")} | {
                "n_features": int(d * len(mods)),
                "bytes_per_sample_fp32": int(4 * d * len(mods)),
            }
        print(
            f"  pca {key}: "
            + " ".join(f"{d}:{out['pca_dim'][key][str(d)]['accuracy']:.4f}" for d in p["pca_dims"]),
            flush=True,
        )

    for v in out["modality"].values():
        v.pop("_correct")
        v.pop("_prob")
    return out


def load_final(ctx, summary: dict) -> dict[int, dict[str, Any]]:
    """Run final per seed (dari ringkasan T7), terverifikasi hash-nya."""
    runs = {}
    for s in summary["seeds"]:
        test = load_run(ctx, "test", summary["run_ids"][str(s)])
        up = test["identity"]["upstream"]
        runs[s] = {
            "full": load_run(ctx, "full", up["full"]),
            "oof": load_run(ctx, "oof", up["oof"]),
            "select": load_run(ctx, "select", up["select"]),
        }
    return runs


def load_dev(ctx) -> dict[int, dict[str, Any]]:
    """Mode pilot (tanpa T7): run select terbaru per seed + upstream-nya, train/val saja.

    Run dicari dari manifest (bukan identitas dihitung ulang), supaya perubahan kode setelah run
    dimulai tidak membuat run tak ditemukan; setiap run tetap diverifikasi hash-nya (load_run).
    """
    root = ctx.base / ctx.cfg.paths["results"] / ctx.data.dataset_id
    runs = {}
    for s in ctx.cfg.seeds:
        cands = []
        for mf in root.glob("*/manifest.json"):
            ident = json.loads(mf.read_text())["identity"]
            if ident["stage"] == "select" and ident["seed"] == s:
                cands.append((mf.stat().st_mtime, ident))
        if not cands:
            raise SystemExit(f"tidak ada run select untuk seed {s} di {root}")
        ident = max(cands, key=lambda c: c[0])[1]
        runs[s] = {
            "full": load_run(ctx, "full", ident["upstream"]["full"]),
            "oof": load_run(ctx, "oof", ident["upstream"]["oof"]),
            "select": load_run(ctx, "select", ident["run_id"]),
        }
    return runs


def model_outputs(ctx, run: dict, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Probabilitas ketiga model Full + rute router terpilih untuk indeks ``idx``."""
    from adaptive_fusion.utils.artifacts import manifest_path

    methods = ctx.cfg.methods
    probs = np.stack(
        [
            predict_proba(
                _load_full_model(
                    ctx, manifest_path(run["full"], "files", f"checkpoint_{m}", ctx.base), m
                ),
                ctx.data.features,
                idx,
                ctx.device,
            )
            for m in methods
        ]
    )  # [n_methods, n, 2]
    sel = json.loads(manifest_path(run["select"], "files", "selection", ctx.base).read_text())
    with open(manifest_path(run["select"], "files", "featurizer", ctx.base), "rb") as f:
        featurizer: GMMFeaturizer = pickle.load(f)
    rc = RouterConfig(**sel["selected"]["router"])
    router = RouterMLP(featurizer.cfg.n_components, rc.hidden, len(methods), rc.dropout)
    router.load_state_dict(
        torch.load(manifest_path(run["select"], "files", "router", ctx.base), weights_only=True)
    )
    routes = predict_routes(router, featurizer.transform(stack_modalities(ctx.data.features, idx)))
    return {
        "probs": probs,
        "routes": routes,
        "selection": sel,
        "featurizer": featurizer,
        "router": router,
    }


def part_router(ctx, runs: dict, cfg: dict, device: torch.device) -> dict[str, Any]:
    """H3–H5: noise label router, routability, pergeseran OOF→val (semua di train/val)."""
    methods = ctx.cfg.methods
    va, tr = ctx.split.val, ctx.split.train
    y_va = ctx.data.y[va]
    out: dict[str, Any] = {"per_seed": {}}
    val_labels = {}
    for s, run in runs.items():
        arr = load_confidences(ctx, run["oof"])
        conf_val, conf_oof = arr["conf_val"], arr["conf_oof"]
        lab_val, lab_tr = arr["y_router_val"], arr["y_router_train"]
        val_labels[s] = lab_val
        correct = arr["pred_val"] == y_va  # [n_methods, n_val]
        n_ok = correct.sum(0)
        srt = np.sort(conf_val, axis=1)
        margin = srt[:, -1] - srt[:, -2]
        from adaptive_fusion.utils.artifacts import manifest_path

        sel = json.loads(manifest_path(run["select"], "files", "selection", ctx.base).read_text())
        r: dict[str, Any] = {
            "val_global_acc": dict(zip(methods, correct.mean(1).tolist(), strict=True)),
            "val_oracle_acc": float((n_ok > 0).mean()),
            "val_dynamic_acc_selected": float(sel["val"]["dynamic_acc"]),
            "val_permutation_p": float(sel["permutation"]["dynamic_acc"]["p_value"]),
            "val_all_correct": float((n_ok == len(methods)).mean()),
            "val_all_wrong": float((n_ok == 0).mean()),
            "val_decisive": float(((n_ok > 0) & (n_ok < len(methods))).mean()),
            "label_margin": describe(margin),
            "label_margin_below": {
                str(t): float((margin < t).mean()) for t in cfg["router"]["margin_thresholds"]
            },
            "label_dist_train_oof": np.bincount(lab_tr, minlength=len(methods)).tolist(),
            "label_dist_val": np.bincount(lab_val, minlength=len(methods)).tolist(),
        }
        p_tr = np.bincount(lab_tr, minlength=len(methods)) / len(lab_tr)
        p_va = np.bincount(lab_val, minlength=len(methods)) / len(lab_val)
        r["label_tv_distance_oof_vs_val"] = float(0.5 * np.abs(p_tr - p_va).sum())
        # Bias sistematis OOF vs Full: rata-rata confidence kelas benar per metode
        r["mean_true_conf_oof_train"] = dict(
            zip(methods, conf_oof.mean(0).round(4).tolist(), strict=True)
        )
        r["mean_true_conf_full_val"] = dict(
            zip(methods, conf_val.mean(0).round(4).tolist(), strict=True)
        )

        # Routability: prediktor label router dari embedding (latih di label OOF train, uji di val)
        x_tr = stack_modalities(ctx.data.features, tr)
        x_va = stack_modalities(ctx.data.features, va)
        prob = logreg_fit_predict(
            x_tr, lab_tr, x_va, len(methods), cfg["probe"]["l2"], cfg["probe"]["max_iter"], device
        )
        route = prob.argmax(1)
        maj = int(np.bincount(lab_tr, minlength=len(methods)).argmax())
        dec = (n_ok > 0) & (n_ok < len(methods))
        chosen_ok = correct[route, np.arange(len(va))]
        r["routability"] = {
            "label_acc": float((route == lab_val).mean()),
            "label_balanced_acc": float(balanced_accuracy_score(lab_val, route)),
            "majority_label_acc": float((lab_val == maj).mean()),
            "chance_balanced_acc": 1 / len(methods),
            "decisive_n": int(dec.sum()),
            "decisive_acc_logreg_router": float(chosen_ok[dec].mean()) if dec.any() else None,
            "decisive_acc_majority": float(correct[maj][dec].mean()) if dec.any() else None,
            "decisive_acc_best_single": float(correct[:, dec].mean(1).max()) if dec.any() else None,
            "val_acc_logreg_router": float(chosen_ok.mean()),
        }
        out["per_seed"][str(s)] = r
        print(
            f"  router seed {s}: decisive {r['val_decisive']:.4f}, "
            f"routability bal-acc {r['routability']['label_balanced_acc']:.3f}",
            flush=True,
        )

    seeds = sorted(val_labels)
    agree = {}
    for i, a in enumerate(seeds):
        for b in seeds[i + 1 :]:
            la, lb = val_labels[a], val_labels[b]
            pa = np.bincount(la, minlength=len(methods)) / len(la)
            pb = np.bincount(lb, minlength=len(methods)) / len(lb)
            agree[f"{a}~{b}"] = {
                "observed": float((la == lb).mean()),
                "chance": float((pa * pb).sum()),
            }
    out["label_agreement_across_seeds_val"] = agree
    return out


def part_metrics(ctx, runs: dict, summary: dict, cfg: dict, csv: pd.DataFrame) -> dict[str, Any]:
    """Arahan no. 4 & 8: metrik lengkap + analisis error.

    Metrik test dihitung dari model final (tanpa seleksi ulang); analisis error memakai val.
    """
    methods = ctx.cfg.methods
    te, va = ctx.split.test, ctx.split.val
    y_te, y_va = ctx.data.y[te], ctx.data.y[va]
    bins = cfg["metrics"]["ece_bins"]
    out: dict[str, Any] = {"test": {}, "val_error_analysis": {}}
    valid = csv.iloc[ctx.data.source_row].reset_index(drop=True)
    # Kelompok analisis error: rating (review) atau kelas (produk)
    group_key = "rating" if "rating" in valid else "label_name"
    group_va = valid[group_key].astype(str).to_numpy()[va]
    words_va = word_len(valid["text"].iloc[va])
    for s, run in runs.items():
        o = model_outputs(ctx, run, te)
        probs, routes = o["probs"], o["routes"]
        val_acc = o["selection"]["val"]["global_acc"]
        best_j = max(range(len(methods)), key=lambda j: (val_acc[methods[j]], -j))
        arr = load_confidences(ctx, run["oof"])
        maj = int(np.bincount(arr["y_router_train"], minlength=len(methods)).argmax())
        rows = {f"global_{m}": probs[j] for j, m in enumerate(methods)}
        rows["best_global_by_val"] = probs[best_j]
        rows["dynamic"] = select_per_sample(probs, routes)
        rows["majority_router"] = probs[maj]
        # Pasca-hoc (bukan hipotesis, tidak dipakai memilih apa pun): rata-rata probabilitas.
        rows["mean_of_probs_posthoc"] = probs.mean(0)
        res = {k: extended_metrics(y_te, q, bins) for k, q in rows.items()}
        # Kontrol konsistensi dengan file T7
        t7 = json.loads((ctx.base / summary["result_files"][str(s)]["path"]).read_text())["test"]
        for k, ref in [("dynamic", t7["dynamic"]), ("majority_router", t7["majority_router"])] + [
            (f"global_{m}", t7["global"][m]) for m in methods
        ]:
            assert abs(res[k]["accuracy"] - ref["accuracy"]) < 1e-12, f"{k} != T7"
        out["test"][str(s)] = res

        # Analisis error di val (model Global terbaik): per rating/kelas dan panjang teks
        pv = arr["pred_val"][best_j]
        err = pv != y_va
        groups = sorted(np.unique(group_va))
        out["val_error_analysis"][str(s)] = {
            "best_global": methods[best_j],
            "group_key": group_key,
            "error_rate_by_group": {g: float(err[group_va == g].mean()) for g in groups},
            "share_of_errors_by_group": {
                g: float((err & (group_va == g)).sum() / max(err.sum(), 1)) for g in groups
            },
            "error_rate_by_text_words": {
                f"{lo}-{hi}": float(err[(words_va >= lo) & (words_va <= hi)].mean())
                for lo, hi in ((0, 0), (1, 5), (6, 20), (21, 50), (51, 100000))
                if ((words_va >= lo) & (words_va <= hi)).any()
            },
        }
        print(
            f"  metrics seed {s}: dyn acc {res['dynamic']['accuracy']:.4f} "
            f"mcc {res['dynamic']['mcc']:.4f}",
            flush=True,
        )
    keys = next(iter(out["test"].values())).keys()
    out["test_mean"] = {
        k: {
            m: float(np.mean([out["test"][s][k][m] for s in out["test"]]))
            for m in next(iter(out["test"].values()))[k]
        }
        for k in keys
    }
    return out


def _time(fn, warmup: int, repeats: int, cuda: bool) -> float:
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(statistics.median(ts))


def part_compute(ctx, runs: dict, cfg: dict) -> dict[str, Any]:
    """Arahan no. 6 & 7: parameter, FLOPs, waktu per epoch, latensi inferensi."""
    from torch.utils.flop_counter import FlopCounterMode

    from adaptive_fusion.utils.artifacts import manifest_path

    lc = cfg["latency"]
    s0 = min(runs)
    run = runs[s0]
    methods = ctx.cfg.methods
    out: dict[str, Any] = {
        "seed": s0,
        "models": {},
        "router": {},
        "latency_ms": {},
        "train_epoch_seconds": {},
    }
    idx_pool = ctx.split.val
    o = model_outputs(ctx, run, idx_pool[:8])
    featurizer, router = o["featurizer"], o["router"]
    out["router"] = {
        "gmm": o["selection"]["selected"]["gmm"],
        "router_params": int(sum(p.numel() for p in router.parameters())),
        "pca_components": int(featurizer.pca_.n_components_),
        "gmm_params_approx": int(
            featurizer.gmm_.n_components * (2 * featurizer.pca_.n_components_ + 1)
        ),
    }
    for dev_name in lc["devices"]:
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(dev_name)
        cuda = dev.type == "cuda"
        models = {}
        for m in methods:
            path = manifest_path(run["full"], "files", f"checkpoint_{m}", ctx.base)
            mdl = _load_full_model(ctx, path, m).to(dev).eval()
            models[m] = mdl
            if dev_name == lc["devices"][0]:
                x1 = {
                    k: torch.as_tensor(v[idx_pool[:1]], device=dev)
                    for k, v in ctx.data.features.items()
                }
                with FlopCounterMode(display=False) as fc, torch.no_grad():
                    mdl(x1)
                out["models"][m] = {
                    "params": int(sum(p.numel() for p in mdl.parameters())),
                    "flops_per_sample": int(fc.get_total_flops()),
                }
        lat: dict[str, Any] = {}
        # Kendali thread (review): pool BLAS (numpy/sklearn) dan OpenMP (torch) yang bergantian
        # saling berebut CPU dan menggelembungkan latensi gabungan. Semua diukur dengan jumlah
        # thread yang sama & tetap, dicatat di keluaran.
        n_thr = int(lc["cpu_threads"])
        prev_thr = torch.get_num_threads()
        torch.set_num_threads(n_thr)
        out["cpu_threads"] = n_thr
        for bs in lc["batch_sizes"]:
            idx = idx_pool[:bs]
            xraw = {k: v[idx] for k, v in ctx.data.features.items()}
            xb = {k: torch.as_tensor(v, device=dev) for k, v in xraw.items()}
            xnp = stack_modalities(ctx.data.features, idx)
            row = {}
            with torch.no_grad(), threadpool_limits(limits=n_thr):
                for m, mdl in models.items():
                    row[f"fusion_{m}"] = (
                        _time(lambda mdl=mdl, xb=xb: mdl(xb), lc["warmup"], lc["repeats"], cuda)
                        * 1e3
                    )
                row["router_cpu_featurizer"] = (
                    _time(
                        lambda xnp=xnp: featurizer.transform(xnp),
                        lc["warmup"],
                        lc["repeats"],
                        False,
                    )
                    * 1e3
                )
                post = torch.as_tensor(featurizer.transform(xnp), dtype=torch.float32)
                router_cpu = router.cpu().eval()
                row["router_mlp_cpu"] = (
                    _time(lambda r=router_cpu, x=post: r(x), lc["warmup"], lc["repeats"], False)
                    * 1e3
                )

                def dynamic_all(
                    xnp=xnp, xraw=xraw, models=models, dev=dev, router_cpu=router_cpu
                ) -> None:
                    # Ujung-ke-ujung dari embedding (numpy): router lengkap + transfer + 3 model
                    post = torch.as_tensor(featurizer.transform(xnp), dtype=torch.float32)
                    routes = router_cpu(post).argmax(1)
                    x = {k: torch.as_tensor(v, device=dev) for k, v in xraw.items()}
                    logits = torch.stack([mdl(x) for mdl in models.values()])
                    logits[routes.to(dev), torch.arange(len(routes), device=dev)]

                def global_e2e(xraw=xraw, mdl=models[methods[1]], dev=dev) -> None:
                    mdl({k: torch.as_tensor(v, device=dev) for k, v in xraw.items()})

                row["dynamic_e2e_router_plus_all_three"] = (
                    _time(dynamic_all, lc["warmup"], lc["repeats"], cuda) * 1e3
                )
                row[f"global_e2e_{methods[1]}"] = (
                    _time(global_e2e, lc["warmup"], lc["repeats"], cuda) * 1e3
                )
                best = max(methods, key=lambda m: row[f"fusion_{m}"])
                row["dynamic_router_plus_one_model_upper"] = (
                    row["router_cpu_featurizer"] + row["router_mlp_cpu"] + row[f"fusion_{best}"]
                )
            lat[str(bs)] = row
        torch.set_num_threads(prev_thr)
        out["latency_ms"][dev_name] = lat
        print(
            f"  latency {dev_name}: "
            + json.dumps({b: {k: round(v, 3) for k, v in r.items()} for b, r in lat.items()}),
            flush=True,
        )

    # Waktu per epoch training (GPU bila ada), satu epoch penuh di train, per metode
    from adaptive_fusion.train import build_model

    dev = ctx.device
    tr = ctx.split.train
    feats = {k: torch.as_tensor(v[tr], device=dev) for k, v in ctx.data.features.items()}
    ytr = torch.as_tensor(ctx.data.y[tr], device=dev)
    bs = ctx.cfg.training.batch_size
    for m in methods:
        seed_everything(0)
        mdl = build_model(m, ctx.data.input_dims, ctx.cfg.training, ctx.data.n_classes).to(dev)
        opt = torch.optim.AdamW(
            mdl.parameters(), lr=ctx.cfg.training.lr, weight_decay=ctx.cfg.training.weight_decay
        )

        def epoch(mdl=mdl, opt=opt) -> None:
            mdl.train()
            for i in range(0, len(tr), bs):
                xb = {k: v[i : i + bs] for k, v in feats.items()}
                loss = torch.nn.functional.cross_entropy(mdl(xb), ytr[i : i + bs])
                opt.zero_grad()
                loss.backward()
                opt.step()

        out["train_epoch_seconds"][m] = _time(epoch, 1, 3, dev.type == "cuda")
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            epoch()
            out.setdefault("train_peak_gpu_mb", {})[m] = torch.cuda.max_memory_allocated() / 2**20
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--analysis-config", type=Path, default=Path("configs/analysis/diagnosis.yaml"))
    ap.add_argument("--parts", default=",".join(ALL_PARTS))
    args = ap.parse_args()
    parts = args.parts.split(",")
    cfg = yaml.safe_load(args.analysis_config.read_text())
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    ctx = build_context(args.config)
    ds = ctx.data.dataset_id
    out_dir = ctx.base / "results" / ds / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = ctx.base / "results" / ds / "gmm_router_summary.json"
    pilot = not summary_path.exists()
    if pilot and {"metrics", "compute"} & set(parts):
        raise SystemExit("metrics/compute butuh T7 (gmm_router_summary.json); pilot hanya dev")
    summary = {} if pilot else json.loads(summary_path.read_text())
    data_cfg = DataConfig.from_yaml(ctx.base / ctx.cfg.data_config, ctx.base)
    device = ctx.device
    runs: dict = {}
    if {"router", "metrics", "compute"} & set(parts):
        runs = load_dev(ctx) if pilot else load_final(ctx, summary)
    csv = pd.read_csv(data_cfg.raw_dir / data_cfg.subset_csv, index_col=0)

    for part in parts:
        print(f"[{ds}] {part}", flush=True)
        t0 = time.time()
        if part == "data":
            res = part_data(ctx, csv)
        elif part == "embedding":
            res = part_embedding(ctx, cfg, rng)
        elif part == "probe":
            res = part_probe(ctx, cfg, device)
        elif part == "router":
            res = part_router(ctx, runs, cfg, device)
        elif part == "metrics":
            res = part_metrics(ctx, runs, summary, cfg, csv)
        elif part == "compute":
            res = part_compute(ctx, runs, cfg)
        else:
            raise KeyError(part)
        res["_meta"] = {
            "dataset_id": ds,
            "source_fingerprint": ctx.data.source_fingerprint,
            "split_sha256": ctx.split_sha256,
            "run_ids": summary.get("run_ids")
            or {
                str(s): {k: v["identity"]["run_id"] for k, v in r.items()} for s, r in runs.items()
            },
            "pilot": pilot,
            "analysis_config": cfg,
            "seconds": time.time() - t0,
            "device": str(device),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        (out_dir / f"{part}.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"  -> {out_dir / f'{part}.json'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
