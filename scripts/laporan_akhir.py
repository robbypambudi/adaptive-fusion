"""Laporan akhir GMM router (dev + test T7) → PDF detail + gambar.

Semua angka dibaca dari ``results/`` (aturan 6 AGENTS.md): ringkasan T7
(``gmm_router_summary.json``), file test per seed (hash diverifikasi terhadap ringkasan), serta
run select/oof/full upstream (diverifikasi oleh ``laporan_sementara.load_results``).

    python scripts/laporan_akhir.py --config configs/experiments/gmm_router_<dataset>.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptive_fusion.experiments.gmm_router import build_context  # noqa: E402
from laporan_sementara import (  # noqa: E402
    COLORS,
    DATASET_CATEGORY,
    INK,
    METHODS,
    MUTED,
    fig_permutation,
    fig_router_labels,
    fig_val_accuracy,
    fit_xlim,
    load_results,
    style_axes,
)

# Baris tabel test: kunci di summary["table"] -> label laporan.
TEST_ROWS = [
    ("global_mean", "Global mean"),
    ("global_concat", "Global concat"),
    ("global_cross_attn", "Global cross_attn"),
    ("best_global_by_val", "Global terbaik (by val)"),
    ("dynamic", "Dynamic (GMM + MLP)"),
    ("majority_router", "Router mayoritas"),
    ("random_router", "Router acak"),
    ("oracle", "Oracle (pakai label test)"),
]
METRICS = ("accuracy", "f1", "precision", "recall", "roc_auc")


def register_fonts() -> tuple[str, str]:
    """DejaVu (ikut matplotlib) agar simbol ±, ≥, → tampil benar di PDF."""
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(ttf / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
    return "DejaVu", "DejaVu-Bold"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_test(ctx) -> tuple[dict, dict[int, dict]]:
    """Ringkasan T7 + file test per seed, dengan hash dan identitas diverifikasi."""
    summary_path = ctx.path("results", "gmm_router_summary.json")
    summary = json.loads(summary_path.read_text())
    if summary["dataset_id"] != ctx.data.dataset_id:
        raise ValueError(f"ringkasan untuk {summary['dataset_id']}, bukan {ctx.data.dataset_id}")
    tests = {}
    for seed in summary["seeds"]:
        info = summary["result_files"][str(seed)]
        path = ctx.base / info["path"]
        if sha256_file(path) != info["sha256"]:
            raise ValueError(f"hash {path} tidak cocok dengan ringkasan")
        t = json.loads(path.read_text())
        if t["seed"] != seed or t["run_id"] != summary["run_ids"][str(seed)]:
            raise ValueError(f"identitas {path} tidak cocok dengan ringkasan")
        if t["split_sha256"] != ctx.split_sha256:
            raise ValueError(f"{path}: split berbeda dari split saat ini")
        if t["source_fingerprint"] != ctx.data.source_fingerprint:
            raise ValueError(f"{path}: sumber data berbeda dari data saat ini")
        tests[seed] = t
    return summary, tests


# ---------------------------------------------------------------- gambar


def fig_dataset(ratings: dict[float, int], split_counts: dict[str, tuple[int, int]], path):
    """Kiri: distribusi rating sampel. Kanan: neg/pos per split (sampel valid)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=200)
    xs = sorted(ratings)
    vals = [ratings[x] for x in xs]
    bar_colors = [COLORS["concat"] if x < 4 else COLORS["mean"] for x in xs]
    a1.bar([f"{x:.0f}★" for x in xs], vals, color=bar_colors, width=0.62)
    for i, v in enumerate(vals):
        a1.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7, color=INK)
    a1.set_title("Rating sampel (oranye = negatif, biru = positif)", fontsize=8.5, loc="left")
    a1.set_yticks([])
    a1.spines[["top", "right", "left"]].set_visible(False)
    a1.tick_params(length=0, labelsize=8)
    names = list(split_counts)
    for i, name in enumerate(names):
        neg, pos = split_counts[name]
        tot = neg + pos
        y = len(names) - 1 - i
        a2.barh(y, neg / tot, color=COLORS["concat"], height=0.6, edgecolor="white")
        a2.barh(y, pos / tot, left=neg / tot, color=COLORS["mean"], height=0.6, edgecolor="white")
        a2.text(0.01, y, f"neg {neg:,}", va="center", fontsize=7, color="white")
        a2.text(0.99, y, f"pos {pos:,}", va="center", ha="right", fontsize=7, color="white")
    a2.set_yticks(range(len(names)))
    a2.set_yticklabels([f"{n} ({sum(split_counts[n]):,})" for n in reversed(names)], fontsize=8)
    a2.set_xlim(0, 1)
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.set_title("Komposisi kelas per split", fontsize=8.5, loc="left")
    style_axes(a2)
    a2.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_candidates(rows, n_val, path):
    """Sebaran akurasi val semua kandidat grid per seed vs Global terbaik di val."""
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
    values = []
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        accs = [c["val_dynamic_acc"] for c in r["select"]["candidates"]]
        values += accs
        rng = np.random.default_rng(0)
        ax.scatter(
            accs, y + rng.uniform(-0.18, 0.18, len(accs)), s=9, color=MUTED, alpha=0.45, zorder=2
        )
        best_g = max(r["select"]["val"]["global_acc"].values())
        values.append(best_g)
        ax.plot([best_g, best_g], [y - 0.32, y + 0.32], color=COLORS["mean"], lw=2, zorder=3)
        chosen = r["select"]["val"]["dynamic_acc"]
        ax.scatter(
            [chosen], [y], s=70, marker="D", color=COLORS["dynamic"], ec=INK, lw=0.8, zorder=4
        )
        n_above = sum(a > best_g for a in accs)
        ax.text(
            1.002,
            y,
            f"{n_above}/{len(accs)} > global",
            va="center",
            fontsize=7.5,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"seed {r['seed']}" for r in reversed(rows)], fontsize=9)
    fit_xlim(ax, values, n_val)
    ax.set_xlabel("Akurasi Dynamic di validasi per kandidat (abu-abu)", fontsize=8.5)
    ax.set_title(
        "Grid seleksi: kandidat (abu), terpilih (kuning), Global terbaik di val (garis biru)",
        fontsize=9,
        loc="left",
    )
    style_axes(ax)
    fig.tight_layout()
    fig.subplots_adjust(right=0.83)
    fig.savefig(path)
    plt.close(fig)


def fig_test_accuracy(summary, n_test, path):
    """Dot plot akurasi test per seed + rata-rata (oracle tidak digambar agar skala terbaca)."""
    rows = [r for r in TEST_ROWS if r[0] not in ("oracle",)]
    color_of = {
        "global_mean": COLORS["mean"],
        "global_concat": COLORS["concat"],
        "global_cross_attn": COLORS["cross_attn"],
        "dynamic": COLORS["dynamic"],
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    allv = []
    for i, (key, _label) in enumerate(rows):
        acc = summary["table"][key]["accuracy"]
        vals = acc["per_seed"]
        allv += vals
        y = len(rows) - 1 - i
        ax.scatter(
            vals,
            [y - 0.12, y, y + 0.12][: len(vals)],
            s=44,
            color=color_of.get(key, MUTED),
            ec="white",
            lw=1.1,
            zorder=3,
        )
        ax.plot([acc["mean"]] * 2, [y - 0.28, y + 0.28], color=INK, lw=2, zorder=4)
        ax.text(
            1.002,
            y,
            f"{acc['mean']:.4f}",
            va="center",
            fontsize=8,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lbl for _, lbl in reversed(rows)], fontsize=8.5)
    fit_xlim(ax, allv, n_test)
    ax.set_xlabel(f"Akurasi test (n = {n_test:,}; 1 sampel = {1 / n_test:.5f})", fontsize=8.5)
    ax.set_title("Akurasi test per seed (titik) dan rata-rata (garis)", fontsize=10, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_mcnemar(summary, path):
    """Pasangan diskordan per seed: b (hanya Dynamic benar) vs c (hanya Global terbaik benar)."""
    seeds = summary["seeds"]
    fig, ax = plt.subplots(figsize=(7.2, 2.3), dpi=200)
    mx = 0
    for i, s in enumerate(seeds):
        m = summary["mcnemar_vs_best_global"][str(s)]
        y = len(seeds) - 1 - i
        ax.barh(y, m["b"], color=COLORS["dynamic"], height=0.55)
        ax.barh(y, -m["c"], color=COLORS["mean"], height=0.55)
        ax.text(m["b"] + 1, y, str(m["b"]), va="center", fontsize=8)
        ax.text(-m["c"] - 1, y, str(m["c"]), va="center", ha="right", fontsize=8)
        ax.text(
            1.002,
            y,
            f"p = {m['p_value']:.3f}",
            va="center",
            fontsize=8,
            transform=ax.get_yaxis_transform(),
        )
        mx = max(mx, m["b"], m["c"])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-mx * 1.25, mx * 1.25)
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels(
        [
            f"seed {s} (vs {summary['mcnemar_vs_best_global'][str(s)]['best_global_by_val']})"
            for s in reversed(seeds)
        ],
        fontsize=8.5,
    )
    ax.set_xlabel(
        "← hanya Global terbaik benar (c)      jumlah sampel      hanya Dynamic benar (b) →",
        fontsize=8,
    )
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set_title("Sampel diskordan di test (uji McNemar)", fontsize=10, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.subplots_adjust(right=0.86)
    fig.savefig(path)
    plt.close(fig)


def fig_routing(tests, path):
    """Per seed: distribusi pilihan router di test vs distribusi label 'metode terbaik' di test."""
    bars, data = [], []
    for seed, t in tests.items():
        rc = t["test"]["routing_counts"]
        lc = t["test"]["router_label_counts"]
        for name, c in (("pilihan router", rc), ("label terbaik", lc)):
            tot = sum(c.values())
            bars.append(f"seed {seed} · {name}")
            data.append([c[m] / tot for m in METHODS])
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    for i, shares in enumerate(data):
        y = len(data) - 1 - i
        left = 0.0
        for j, m in enumerate(METHODS):
            ax.barh(
                y,
                shares[j],
                left=left,
                height=0.62,
                color=COLORS[m],
                edgecolor="white",
                linewidth=2,
                label=m if i == 0 else None,
            )
            if shares[j] >= 0.08:
                ax.text(
                    left + shares[j] / 2,
                    y,
                    f"{shares[j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white",
                )
            left += shares[j]
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels(list(reversed(bars)), fontsize=8)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(
        "Routing di test: pilihan router vs metode terbaik per sampel", fontsize=10, loc="left"
    )
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12))
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- PDF


def make_table(data, font, bold, col_widths=None, align_right_from=1, zebra=True):
    t = Table(data, repeatRows=1, colWidths=col_widths)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), font),
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]
    if zebra:
        for r in range(2, len(data), 2):
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f4f3ef")))
    t.setStyle(TableStyle(style))
    return t


def pm(d: dict, nd: int = 4) -> str:
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def build_pdf(ctx, rows, summary, tests, extra, figs, out_pdf):
    font, bold = register_fonts()
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "body", parent=styles["BodyText"], fontName=font, fontSize=9.5, leading=13.5
    )
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor="#555555")
    h1 = ParagraphStyle(
        "h1", parent=styles["Title"], fontName=bold, fontSize=17, leading=21, alignment=0
    )
    h2 = ParagraphStyle(
        "h2", parent=styles["Heading2"], fontName=bold, fontSize=12.5, spaceBefore=10
    )
    h3 = ParagraphStyle(
        "h3", parent=styles["Heading3"], fontName=bold, fontSize=10.5, spaceBefore=6
    )
    box = ParagraphStyle(
        "box",
        parent=body,
        backColor=colors.HexColor("#fff6dc"),
        borderColor=colors.HexColor("#eda100"),
        borderWidth=0.8,
        borderPadding=7,
        spaceBefore=4,
        spaceAfter=10,
    )

    def P(text, st=body):
        return Paragraph(text, st)

    def B(items):
        return [Paragraph(x, bullet, bulletText="•") for x in items]

    def fig(key, h_ratio, caption):
        return KeepTogether(
            [Image(str(figs[key]), width=17 * cm, height=17 * cm * h_ratio), P(caption, small)]
        )

    dataset_id = ctx.data.dataset_id
    category = DATASET_CATEGORY[dataset_id]
    seeds = summary["seeds"]
    tab = summary["table"]
    n_test = tests[seeds[0]]["test"]["dynamic"]["n"]
    n_train = len(ctx.split.train)
    n_val = rows[0]["select"]["val"]["n"]
    n_cand = len(rows[0]["select"]["candidates"])
    n_perm = rows[0]["select"]["permutation"]["dynamic_acc"]["n_permutations"]
    n_folds = rows[0]["n_folds"]
    diff = summary["dynamic_minus_best_global_accuracy"]
    mc = summary["mcnemar_vs_best_global"]
    p_vals = [mc[str(s)]["p_value"] for s in seeds]
    n_sig = sum(p < 0.05 for p in p_vals)
    oracle_gap = tab["oracle"]["accuracy"]["mean"] - tab["best_global_by_val"]["accuracy"]["mean"]
    dyn_vs_maj = [
        tests[s]["test"]["dynamic"]["n_correct"] - tests[s]["test"]["majority_router"]["n_correct"]
        for s in seeds
    ]
    dyn_vs_rand = [
        tests[s]["test"]["dynamic"]["n_correct"] - tests[s]["test"]["random_router"]["n_correct"]
        for s in seeds
    ]
    diff_samples = [round(x * n_test) for x in diff["per_seed"]]
    # Charter: Dynamic > Global terbaik (signifikan) DAN > router mayoritas.
    beats_majority = tab["dynamic"]["accuracy"]["mean"] > tab["majority_router"]["accuracy"]["mean"]
    supported = diff["mean"] > 0 and n_sig == len(seeds) and beats_majority
    verdict = "DIDUKUNG" if supported else "TIDAK DIDUKUNG"
    perm_p = [r["select"]["permutation"]["dynamic_acc"]["p_value"] for r in rows]
    cfg = ctx.cfg
    g_min = min(tab[f"global_{m}"]["accuracy"]["mean"] for m in METHODS)
    g_max = max(tab[f"global_{m}"]["accuracy"]["mean"] for m in METHODS)
    cfg_tr = cfg.training
    # Skrip ini khusus dataset hasil sampling (butuh sample_info.json, lihat load_extra).
    label = f"sampel acak {extra['sample']['sample_n']:,} review bergambar"
    pos_share = sum(c[1] for c in extra["split_counts"].values()) / ctx.data.n
    router_vs_maj = []
    for s in seeds:
        tr = tests[s]["test"]
        lc = tr["router_label_counts"]
        router_vs_maj.append((tr["router_acc"], lc[tr["majority_router"]["method"]] / n_test))
    n_below_maj = sum(a < m for a, m in router_vs_maj)

    # ---- Kalimat interpretasi: semuanya bersyarat pada angka (jangan teks tetap per dataset).
    n_seeds = len(seeds)
    gap_samples = round((g_max - g_min) * n_test)
    globals_close = (g_max - g_min) < 0.002
    mean_maj, mean_rand = float(np.mean(dyn_vs_maj)), float(np.mean(dyn_vs_rand))
    if mean_maj <= 0 and mean_rand <= 0:
        simple_txt = "Rata-rata antar seed, Dynamic tidak lebih baik daripada pembanding sederhana"
    elif mean_maj > 0 and mean_rand > 0:
        simple_txt = "Rata-rata antar seed, Dynamic lebih baik daripada pembanding sederhana"
    else:
        simple_txt = "Dibanding pembanding sederhana, hasil Dynamic bercampur"
    if diff["mean"] <= 0:
        oracle_txt = "Router tidak berhasil menangkap sampel mana yang diuntungkan."
    else:
        oracle_txt = (
            f"Dynamic menutup {diff['mean'] / oracle_gap:.0%} dari selisih tersebut (rata-rata)."
        )
    n_perm_sig = sum(p < 0.05 for p in perm_p)
    val_weak = n_perm_sig <= n_seeds // 2
    perm_txt = (
        f"Kontrol permutasi di validasi: p = {' / '.join(f'{p:.2f}' for p in perm_p)} "
        f"({n_perm} permutasi), signifikan (p &lt; 0,05) di {n_perm_sig} dari {n_seeds} seed"
    )
    if val_weak != supported:
        perm_txt += "; hasil test sejalan dengan sinyal validasi tersebut."
    else:
        perm_txt += "; hasil test tidak sejalan dengan sinyal validasi tersebut."
    cand_margin = []
    for r in rows:
        best_g = max(r["select"]["val"]["global_acc"].values())
        accs = [c["val_dynamic_acc"] for c in r["select"]["candidates"]]
        cand_margin.append(
            (
                sum(a > best_g for a in accs),
                round((r["select"]["val"]["dynamic_acc"] - best_g) * n_val),
            )
        )
    sel_cfgs = {
        json.dumps(
            {"gmm": r["select"]["selected"]["gmm"], "router": r["select"]["selected"]["router"]},
            sort_keys=True,
        )
        for r in rows
    }
    top_routed = [
        max(METHODS, key=lambda m, s=s: tests[s]["test"]["routing_counts"][m]) for s in seeds
    ]
    discussion = []
    if globals_close:
        discussion.append(
            "<b>Fusion global hampir setara.</b> Rentang akurasi ketiga metode di test hanya "
            f"{gap_samples} sampel, sehingga label 'metode terbaik per sampel' kemungkinan banyak "
            "ditentukan oleh selisih confidence kecil dan karenanya berisik (dugaan; tidak "
            "diukur langsung di laporan ini)."
        )
    else:
        discussion.append(
            f"<b>Fusion global sedikit berbeda.</b> Rentang akurasi rata-rata ketiga metode di "
            f"test {gap_samples} sampel (≥ 0,2%); signifikansi selisih antar metode global "
            "tidak diuji di laporan ini."
        )
    router_txt = (
        "Akurasi router di test "
        + " / ".join(f"{tests[s]['test']['router_acc']:.2f}" for s in seeds)
        + " vs "
        + " / ".join(f"{m:.2f}" for _, m in router_vs_maj)
        + f" jika selalu memilih metode mayoritas train; router lebih rendah di {n_below_maj} dari "
        f"{n_seeds} seed."
    )
    above = [s for s, (a, m) in zip(seeds, router_vs_maj, strict=True) if a > m]
    if above:
        router_txt += (
            " Di seed dengan akurasi router lebih tinggi ("
            + ", ".join(map(str, above))
            + "), selisih jumlah benar Dynamic vs router mayoritas: "
            + ", ".join(f"{dyn_vs_maj[seeds.index(s)]:+d}" for s in above)
            + " sampel."
        )
    if supported:
        discussion.append("<b>Router menangkap sinyal.</b> " + router_txt)
    elif diff["mean"] > 0 and mean_maj > 0 and n_below_maj == 0 and not val_weak:
        discussion.append(
            "<b>Sinyal routing lemah.</b> Dynamic unggul tipis rata-rata, tetapi tidak memenuhi "
            "kriteria (signifikan di semua seed dan lebih baik dari router mayoritas). "
            + router_txt
        )
    else:
        discussion.append(
            "<b>Posterior GMM kurang informatif untuk routing.</b> Dalam grid yang diuji, "
            "cluster dari embedding tidak memprediksi metode fusion mana yang benar. " + router_txt
        )
    if len(sel_cfgs) > 1 or len(set(top_routed)) > 1:
        txt = (
            f"<b>Variasi antar seed.</b> Konfigurasi terpilih berbeda ({len(sel_cfgs)} konfigurasi "
            f"untuk {n_seeds} seed, Tabel 2); metode yang paling sering dipilih router di test: "
            + " / ".join(top_routed)
            + " (Tabel 6)."
        )
        if val_weak:
            txt += " Bersama kontrol permutasi yang lemah, ini mengisyaratkan seleksi di val "
            txt += "sebagian mengikuti noise."
        discussion.append(txt)
    else:
        discussion.append(
            "<b>Stabil antar seed.</b> Konfigurasi terpilih dan metode dominan sama di semua seed."
        )
    if supported:
        discussion.append(
            f"<b>Oracle gap.</b> ≈ {round(oracle_gap * n_test)} sampel test dapat diperbaiki "
            f"dengan routing sempurna; Dynamic menutup {diff['mean'] / oracle_gap:.0%} darinya."
        )
    elif diff["mean"] > 0:
        discussion.append(
            f"<b>Oracle gap belum terjangkau.</b> ≈ {round(oracle_gap * n_test)} sampel test dapat "
            f"diperbaiki dengan routing sempurna; Dynamic menutup {diff['mean'] / oracle_gap:.0%} "
            "darinya secara rata-rata, tanpa signifikansi yang konsisten."
        )
    else:
        discussion.append(
            f"<b>Oracle gap belum terjangkau.</b> ≈ {round(oracle_gap * n_test)} sampel test dapat "
            "diperbaiki dengan routing sempurna, tetapi grid fitur router yang diuji (posterior "
            "GMM) tidak menemukan sinyal untuk mengenalinya."
        )
    ok_n = extra["download"].get("ok", 0) + extra["download"].get("cached", 0)
    fail = {k: v for k, v in extra["download"].items() if k not in ("ok", "cached") and v}
    if ok_n != ctx.data.n:
        raise ValueError(f"gambar berhasil ({ok_n}) != sampel valid ({ctx.data.n})")
    fail_txt = ", ".join(f"{k} {v:,}" for k, v in fail.items()) or "tidak ada"
    today = date.today().isoformat()

    story = [
        P("Laporan Akhir: GMM-Based Fusion Router", h1),
        P(
            f"Amazon Reviews 2023 · {category} · {label} · "
            f"seed {', '.join(map(str, seeds))} · dibuat {today}",
            small,
        ),
        Spacer(1, 6),
        P(
            f"<b>Kesimpulan utama: hipotesis {verdict}.</b> Di test ({n_test:,} sampel), Dynamic "
            f"Fusion mencapai akurasi {pm(tab['dynamic']['accuracy'])} vs Global terbaik "
            f"(dipilih di val) {pm(tab['best_global_by_val']['accuracy'])}. Selisih rata-rata "
            f"{diff['mean']:+.4f} ± {diff['std']:.4f} (per seed "
            + ", ".join(f"{x:+d}" for x in diff_samples)
            + f" sampel). Uji McNemar signifikan di {n_sig} dari {len(seeds)} seed (p = "
            + " / ".join(f"{p:.3f}" for p in p_vals)
            + ").",
            box,
        ),
        P("1. Ringkasan eksekutif", h2),
        *B(
            [
                "Pertanyaan: apakah memilih metode fusion <i>per sampel</i> lewat router "
                "(posterior GMM pada embedding → MLP) lebih akurat daripada satu metode fusion "
                "global terbaik?",
                f"Ketiga fusion global {'hampir setara' if globals_close else 'berbeda'} di test "
                f"(rata-rata akurasi {g_min:.4f}–{g_max:.4f}, selisih {gap_samples} sampel dari "
                f"{n_test:,}).",
                simple_txt
                + ": dibanding router mayoritas selisih benar per seed "
                + ", ".join(f"{x:+d}" for x in dyn_vs_maj)
                + f" sampel (rata-rata {np.mean(dyn_vs_maj):+.1f}); dibanding router acak "
                + ", ".join(f"{x:+d}" for x in dyn_vs_rand)
                + f" sampel (rata-rata {np.mean(dyn_vs_rand):+.1f}).",
                f"Ruang perbaikan teoretis ada: oracle (selalu memilih metode yang benar, memakai "
                f"label test) {pm(tab['oracle']['accuracy'])}, yaitu +{oracle_gap:.4f} "
                f"(≈ {round(oracle_gap * n_test)} sampel) di atas Global terbaik. " + oracle_txt,
                perm_txt,
            ]
        ),
        P("2. Data", h2),
        P(
            f"Sumber: HuggingFace <font face='Courier'>McAuley-Lab/Amazon-Reviews-2023</font>, "
            "file "
            f"<font face='Courier'>raw/review_categories/{extra['sample']['source']}</font> "
            f"({extra['sample']['source_bytes'] / 1e9:.1f} GB, SHA256 "
            f"{extra['sample']['source_sha256'][:16]}…, {extra['sha_note']}). Dari "
            f"{extra['sample']['n_image_reviews']:,} review yang memiliki gambar, diambil sampel "
            f"acak seragam tanpa pengembalian {extra['sample']['sample_n']:,} review (seed "
            f"{extra['sample']['sample_seed']}); jumlah ini disamakan dengan dataset Appliances "
            f"penuh. Gambar pertama tiap review diunduh: {ok_n:,} berhasil; gagal dan dibuang: "
            f"{fail_txt}. "
            f"Sampel valid akhir: {ctx.data.n:,}.",
        ),
        P(
            f"Label: positif jika rating ≥ {extra['label_min_rating']:.0f}, selain itu negatif. "
            f"Fitur: embedding gambar (DINOv2-base), judul dan teks review (BGE-base-en-v1.5). "
            f"Split stratified train/val/test = {n_train:,} / {len(ctx.split.val):,} / "
            f"{len(ctx.split.test):,} (seed split {extra['split_seed']}). Sampel valid "
            f"berasal dari "
            f"{extra['n_products']:,} produk dan {extra['n_users']:,} pengguna.",
        ),
        fig(
            "dataset",
            2.6 / 7.2,
            "Gambar 1. Kiri: distribusi rating pada sampel CSV (sebelum membuang gambar 404). "
            "Kanan: komposisi kelas per split pada sampel valid.",
        ),
        P("3. Protokol", h2),
        P(
            "Protokol sama persis dengan run Appliances (config eksperimen hanya berbeda pada "
            "<font face='Courier'>data_config</font>). Tahapan:",
        ),
        *B(
            [
                f"<b>T3 – Full models.</b> Tiga fusion (mean, concat, cross_attn) dilatih di train "
                f"({cfg_tr.epochs} epoch, patience {cfg_tr.patience}, lr {cfg_tr.lr}, batch "
                f"{cfg_tr.batch_size}, d_fusion {cfg_tr.d_fusion}); checkpoint dengan val loss "
                "terendah dipakai.",
                f"<b>T4 – Label router (OOF).</b> {n_folds}-fold di train; tiap fold memilih "
                f"checkpoint di inner-val ({cfg.oof['inner_val_size']:.0%}). Label = metode "
                "dengan P(kelas benar) tertinggi pada sampel yang tidak dilihat model fold.",
                "<b>T5 – Fitur router.</b> Standarisasi → PCA → GMM pada gabungan embedding, "
                "fit di train; fitur = posterior cluster.",
                f"<b>T6 – Seleksi di val.</b> Grid PCA {cfg.gmm['pca_dims']}, K "
                f"{cfg.gmm['n_components']}, kovarians {cfg.gmm['covariance_types']} (full hanya "
                f"PCA ≤ {cfg.gmm['full_max_pca_dim']}), MLP hidden {cfg.router['hidden']}, class "
                f"weight {cfg.router['class_weight']} = {n_cand} kandidat. Aturan: akurasi Dynamic "
                f"val tertinggi; seri → K terkecil. Kontrol permutasi: seleksi diulang {n_perm}× "
                "dengan label router diacak.",
                "<b>T7 – Test sekali.</b> Konfigurasi terpilih dievaluasi di test, bersama "
                "pembanding Global per metode, Global terbaik (dipilih di val), router mayoritas, "
                "router acak, dan oracle. Uji McNemar Dynamic vs Global terbaik per seed.",
            ]
        ),
        P("4. Hasil pengembangan (train/val)", h2),
        P("4.1 Model fusion global", h3),
    ]

    t = [["Seed", "Metode", "Epoch terbaik", "Val loss", "Val acc", "Val F1"]]
    for r in rows:
        for m in METHODS:
            f = r["full"][m]
            t.append(
                [
                    str(r["seed"]),
                    m,
                    f"{f['best_epoch']} / {f['epochs_run']}",
                    f"{f['best_val_loss']:.4f}",
                    f"{f['val']['accuracy']:.4f}",
                    f"{f['val']['f1']:.4f}",
                ]
            )
    best_epochs = [r["full"][m]["best_epoch"] for r in rows for m in METHODS]
    story += [
        P("Tabel 1. Model Full per seed dan metode (checkpoint dipilih di val).", small),
        make_table(t, font, bold, align_right_from=2),
        Spacer(1, 4),
        P(
            f"Val loss terbaik tercapai di epoch {min(best_epochs)}–{max(best_epochs)} dari "
            f"{cfg_tr.epochs}: model cepat overfit, sehingga sisa training tidak memengaruhi "
            "checkpoint yang dipakai.",
        ),
        P("4.2 Seleksi router", h3),
        fig(
            "val_accuracy",
            3.2 / 7.2,
            f"Gambar 2. Akurasi validasi. Konfigurasi Dynamic dipilih dari {n_cand} kandidat di "
            "validasi yang sama, sehingga skornya di sini cenderung bias optimis.",
        ),
    ]
    t = [
        [
            "Seed",
            "PCA, kov., K",
            "MLP (hidden / weight)",
            "Dynamic val",
            "Global terbaik val",
            "Akurasi router",
            "p permutasi",
        ]
    ]
    for r in rows:
        s, v = r["select"], r["select"]["val"]
        g, rt = s["selected"]["gmm"], s["selected"]["router"]
        best = max(METHODS, key=lambda m: v["global_acc"][m])
        t.append(
            [
                str(r["seed"]),
                f"{g['pca_dim']}, {g['covariance_type']}, {g['n_components']}",
                f"{rt['hidden']} / {rt['class_weight']}",
                f"{v['dynamic_acc']:.4f}",
                f"{best} {v['global_acc'][best]:.4f}",
                f"{v['router_acc']:.3f}",
                f"{s['permutation']['dynamic_acc']['p_value']:.3f}",
            ]
        )
    story += [
        Spacer(1, 6),
        KeepTogether(
            [
                P("Tabel 2. Konfigurasi terpilih dan skor validasi per seed.", small),
                make_table(t, font, bold, align_right_from=3),
            ]
        ),
        Spacer(1, 8),
        fig(
            "candidates",
            2.7 / 7.2,
            "Gambar 3. Seluruh kandidat grid per seed. Kandidat di atas Global terbaik di val: "
            + " / ".join(f"{k}/{n_cand}" for k, _ in cand_margin)
            + "; selisih kandidat terpilih vs Global terbaik "
            + " / ".join(f"{m:+d}" for _, m in cand_margin)
            + " sampel."
            + (
                " Karena terpilih dari banyak kandidat, keunggulan di val bias optimis; "
                "itulah fungsi kontrol permutasi."
                if any(m > 0 for _, m in cand_margin)
                else ""
            ),
        ),
        fig(
            "labels",
            3.0 / 7.2,
            "Gambar 4. Distribusi label router (metode terbaik per sampel) di train (OOF) dan val.",
        ),
        fig(
            "permutation",
            2.9 / 7.2,
            "Gambar 5. Kontrol permutasi: skor dengan label asli (kuning) vs label diacak "
            f"(abu-abu). Dengan {n_perm} permutasi, p terkecil yang mungkin "
            f"{1 / (n_perm + 1):.3f}.",
        ),
        P("5. Hasil test (T7, dijalankan sekali)", h2),
    ]

    t = [["Baris", "Accuracy", "F1", "Precision", "Recall", "ROC-AUC"]]
    for key, label in TEST_ROWS:
        row = tab[key]
        t.append([label] + [pm(row[m]) if m in row else "–" for m in METRICS])
    tt = make_table(t, font, bold, col_widths=[4.4 * cm] + [2.52 * cm] * 5)
    tt.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.1)]))
    idx = [k for k, _ in TEST_ROWS].index("dynamic") + 1
    tt.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, idx), (-1, idx), bold),
                ("FONTNAME", (0, idx - 1), (-1, idx - 1), bold),
            ]
        )
    )
    story += [
        P(f"Tabel 3. Metrik test, mean ± std antar {len(seeds)} seed (n = {n_test:,}).", small),
        tt,
        Spacer(1, 8),
        fig(
            "test_accuracy",
            3.4 / 7.2,
            "Gambar 6. Akurasi test. Oracle tidak digambar "
            f"({tab['oracle']['accuracy']['mean']:.4f}) agar selisih antar baris terbaca.",
        ),
    ]

    t = [["Baris"] + [f"seed {s}" for s in seeds]]
    for key, label in TEST_ROWS:
        t.append([label] + [f"{x:.4f}" for x in tab[key]["accuracy"]["per_seed"]])
    t.append(["Dynamic − Global terbaik (sampel)"] + [f"{x:+d}" for x in diff_samples])
    story += [
        Spacer(1, 4),
        KeepTogether(
            [
                P("Tabel 4. Akurasi test per seed.", small),
                make_table(t, font, bold, col_widths=[6.5 * cm] + [3.0 * cm] * len(seeds)),
            ]
        ),
        Spacer(1, 8),
    ]
    t = [
        [
            "Seed",
            "Global terbaik (val)",
            "b",
            "c",
            "p McNemar",
            "Prediksi berubah",
            "Routing berubah",
        ]
    ]
    for s in seeds:
        m = mc[str(s)]
        ch = tests[s]["test"]["changed_vs_best_global"]
        t.append(
            [
                str(s),
                m["best_global_by_val"],
                str(m["b"]),
                str(m["c"]),
                f"{m['p_value']:.3f}",
                f"{ch['predictions']:,}",
                f"{ch['routes']:,}",
            ]
        )
    story += [
        KeepTogether(
            [
                P("5.1 Uji signifikansi", h3),
                P(
                    "Tabel 5. McNemar Dynamic vs Global terbaik. b = hanya Dynamic benar, "
                    "c = hanya Global terbaik benar. 'Routing berubah' = jumlah sampel yang "
                    "dirutekan ke metode selain Global terbaik.",
                    small,
                ),
                make_table(t, font, bold, align_right_from=2),
            ]
        ),
        Spacer(1, 6),
        fig("mcnemar", 2.3 / 7.2, "Gambar 7. Sampel diskordan per seed."),
    ]
    t = [
        [
            "Seed",
            "Routing\n(mean / concat / cross_attn)",
            "Label terbaik\n(mean / concat / cross_attn)",
            "Akurasi\nrouter",
            "Router mayoritas\n(dari train)",
        ]
    ]
    for s in seeds:
        tr = tests[s]["test"]
        rc, lc = tr["routing_counts"], tr["router_label_counts"]
        t.append(
            [
                str(s),
                " / ".join(f"{rc[m]:,}" for m in METHODS),
                " / ".join(f"{lc[m]:,}" for m in METHODS),
                f"{tr['router_acc']:.3f}",
                f"{tr['majority_router']['method']} "
                f"({lc[tr['majority_router']['method']] / n_test:.3f})",
            ]
        )
    story += [
        KeepTogether(
            [
                P("5.2 Perilaku router di test", h3),
                P(
                    "Tabel 6. Pilihan router di test. Akurasi router = proporsi sampel yang "
                    "dirutekan ke metode terbaiknya; kolom terakhir = metode mayoritas "
                    "label train dan akurasi router di test jika selalu memilihnya.",
                    small,
                ),
                make_table(
                    t, font, bold, col_widths=[1.1 * cm, 4.6 * cm, 5.3 * cm, 2.4 * cm, 3.6 * cm]
                ),
            ]
        ),
        Spacer(1, 6),
        fig(
            "routing",
            3.0 / 7.2,
            "Gambar 8. Distribusi pilihan router di test per seed dibandingkan dengan distribusi "
            "label metode terbaik per sampel.",
        ),
        P("6. Pembahasan", h2),
        *B(
            [
                *discussion,
            ]
        ),
        P("7. Keterbatasan", h2),
        *B(
            [
                "Split dilakukan per review (sama dengan notebook dan Appliances), bukan per "
                f"pengguna/produk: {extra['test_pair_in_train']:,} sampel test "
                f"({extra['test_pair_in_train'] / len(ctx.split.test):.2%}) memiliki pasangan "
                "pengguna+produk yang juga muncul di train.",
                f"Model Full mencapai val loss terbaik di epoch {min(best_epochs)}–"
                f"{max(best_epochs)}; regularisasi atau training lebih singkat belum dieksplorasi.",
                f"Hanya satu sampel {extra['sample']['sample_n']:,} dari "
                f"{extra['sample']['n_image_reviews']:,} review bergambar; hanya gambar pertama "
                "per review yang dipakai.",
                f"Kontrol permutasi memakai {n_perm} permutasi (resolusi p ≈ "
                f"{1 / (n_perm + 1):.3f}).",
                f"Kelas tidak seimbang ({pos_share:.0%} positif); metrik utama tetap akurasi "
                "sesuai charter, F1/ROC-AUC dilaporkan sebagai pelengkap.",
            ]
        ),
        P("8. Reproduksi dan provenance", h2),
        P(
            f"Perintah: <font face='Courier'>make data-{extra['make_suffix']}</font> → "
            f"<font face='Courier'>make router-dev-{extra['make_suffix']}</font> → "
            f"<font face='Courier'>make router-test-{extra['make_suffix']}</font>. Laporan ini: "
            "<font face='Courier'>python scripts/laporan_akhir.py --config "
            f"{extra['exp_config']}</font>.",
        ),
    ]
    t = [["Seed", "Full (T3)", "OOF (T4)", "Select (T6)", "Test (T7)"]]
    for s in seeds:
        up = tests[s]["upstream"]
        t.append([str(s), up["full"], up["oof"], up["select"], tests[s]["run_id"]])
    t0 = tests[seeds[0]]
    story += [
        P("Tabel 7. Run id per tahap (immutable; hash config + kode + environment).", small),
        make_table(t, font, bold, align_right_from=99, zebra=True),
        Spacer(1, 6),
        P(
            f"Fingerprint sumber data {t0['source_fingerprint'][:12]} · split "
            f"{t0['split_sha256'][:12]} · kode {summary['code_fingerprint'][:12]} · torch "
            f"{t0['environment']['torch']} ({t0['environment']['device']}). Semua angka di "
            f"laporan ini dibaca dari results/{dataset_id}/gmm_router_summary.json, file test "
            "per seed (SHA256 diverifikasi terhadap ringkasan), dan run select/oof/full upstream "
            "(garis keturunan diverifikasi lewat manifest).",
            small,
        ),
    ]

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 7.5)
        canvas.setFillColor(colors.HexColor("#6b6a64"))
        canvas.drawString(2 * cm, 1.1 * cm, f"GMM router · {category} · {dataset_id}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"hal. {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"Laporan Akhir GMM Router ({dataset_id})",
        author="adaptive-fusion",
    )
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    import pandas as pd
    import yaml

    ctx = build_context(args.config)
    summary, tests = load_test(ctx)
    # Run select yang dipakai T7, bukan pencarian ulang dari identitas saat ini.
    rows = load_results(
        ctx, summary["seeds"], [tests[s]["upstream"]["select"] for s in summary["seeds"]]
    )
    for r in rows:
        t = tests[r["seed"]]
        ident = r["manifest"]["identity"]
        if ident["run_id"] != t["upstream"]["select"]:
            raise ValueError(f"seed {r['seed']}: run select tidak cocok dengan T7")
        for stage in ("full", "oof"):
            if ident["upstream"][stage] != t["upstream"][stage]:
                raise ValueError(f"seed {r['seed']}: upstream {stage} select != T7")
        if t["code_fingerprint"] != summary["code_fingerprint"]:
            raise ValueError(f"seed {r['seed']}: code_fingerprint T7 != ringkasan")

    data_cfg = yaml.safe_load((ctx.base / ctx.cfg.data_config).read_text())
    raw_dir = ctx.base / data_cfg["raw_dir"]
    csv = pd.read_csv(raw_dir / data_cfg["subset_csv"], index_col=0)
    y = ctx.data.y
    valid = csv.iloc[ctx.data.source_row]
    pairs = valid["user_id"].astype(str) + "|" + valid["parent_asin"].astype(str)
    train_pairs = set(pairs.iloc[ctx.split.train])
    test_pairs = pairs.iloc[ctx.split.test]
    sample_info = json.loads((raw_dir / "sample_info.json").read_text())
    # Hash yang diharapkan (hash LFS HF) tercatat di Makefile sebagai <PREFIX>_SHA256,
    # mis. CLOTHING_SHA256 untuk clothing_85k.
    make_suffix = ctx.data.dataset_id.split("_")[0]
    sha_var = f"{make_suffix.upper()}_SHA256"
    makefile = (ctx.base / "Makefile").read_text()
    expected = [
        ln.split("=", 1)[1].strip()
        for ln in makefile.splitlines()
        if ln.split("=", 1)[0].rstrip("?:+ \t") == sha_var
    ]
    if expected and expected[0] == sample_info["source_sha256"]:
        sha_note = f"sama dengan hash LFS HuggingFace ({sha_var} di Makefile)"
    else:
        sha_note = "belum dicocokkan dengan hash referensi"
    split_counts = {
        name: (int((y[idx] == 0).sum()), int((y[idx] == 1).sum()))
        for name, idx in (
            ("train", ctx.split.train),
            ("val", ctx.split.val),
            ("test", ctx.split.test),
        )
    }
    extra = {
        "sample": sample_info,
        "download": json.loads((raw_dir / "download_log.json").read_text()),
        "label_min_rating": data_cfg["label_min_rating"],
        "split_seed": data_cfg["split"]["seed"],
        "n_products": int(valid["parent_asin"].nunique()),
        "n_users": int(valid["user_id"].nunique()),
        "test_pair_in_train": int(test_pairs.isin(train_pairs).sum()),
        "sha_note": sha_note,
        "make_suffix": make_suffix,
        "exp_config": args.config.as_posix(),
        "split_counts": split_counts,
    }
    ratings = csv["rating"].value_counts().sort_index().to_dict()

    out_dir = args.out / ctx.data.dataset_id
    fig_dir = out_dir / "figures_akhir"
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_val = rows[0]["select"]["val"]["n"]
    n_test = tests[summary["seeds"][0]]["test"]["dynamic"]["n"]
    figs = {
        k: fig_dir / f"{k}.png"
        for k in (
            "dataset",
            "val_accuracy",
            "candidates",
            "labels",
            "permutation",
            "test_accuracy",
            "mcnemar",
            "routing",
        )
    }
    fig_dataset(ratings, split_counts, figs["dataset"])
    fig_val_accuracy(rows, n_val, figs["val_accuracy"])
    fig_candidates(rows, n_val, figs["candidates"])
    fig_router_labels(rows, figs["labels"])
    fig_permutation(rows, n_val, figs["permutation"])
    fig_test_accuracy(summary, n_test, figs["test_accuracy"])
    fig_mcnemar(summary, figs["mcnemar"])
    fig_routing(tests, figs["routing"])

    out_pdf = out_dir / "laporan_akhir_gmm_router.pdf"
    build_pdf(ctx, rows, summary, tests, extra, figs, out_pdf)
    print(f"PDF -> {out_pdf}")


if __name__ == "__main__":
    main()
