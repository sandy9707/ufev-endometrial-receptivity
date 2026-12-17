#!/usr/bin/env python3
"""Export publication-grade English figures (Figure 1-5 and Supplementary Figure S1)
for manuscript submission.

Reads directly from the reproducible analysis tables without altering any value,
aligns all figure terminology with the frozen manuscript, and writes 300 DPI TIFF (.tif),
vector PDF (.pdf), vector PostScript (.eps), and 300 DPI PNG (.png).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import os
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("UFEV_RAW_DIR", REPO_ROOT / "data" / "raw"))
CURATED_DIR = Path(os.environ.get("UFEV_CURATED_DIR", REPO_ROOT / "data" / "curated"))
OUT_DIR = Path(os.environ.get("UFEV_OUT_DIR", REPO_ROOT / "outputs"))
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "xtick.color": "#1f2937",
    "ytick.color": "#1f2937",
    "text.color": "#111827",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.7,
})

TEAL = "#14746f"
TERRA = "#b85630"
SLATE = "#3a5a78"
CRIMSON = "#b03a2e"
GOLD = "#c78d20"
GRAY = "#6b7280"


def save_multi(fig, stem: str):
    png_path = FIG_DIR / f"{stem}.png"
    tif_path = FIG_DIR / f"{stem}.tif"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    eps_path = FIG_DIR / f"{stem}.eps"

    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        tif_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(eps_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}: PNG ({png_path.stat().st_size:,} B), TIF ({tif_path.stat().st_size:,} B), PDF ({pdf_path.stat().st_size:,} B), EPS ({eps_path.stat().st_size:,} B)")


# ==============================================================================
# FIGURE 1: STUDY DESIGN AND THREE-TIER EVIDENCE HIERARCHY
# ==============================================================================
fig, ax = plt.subplots(figsize=(14.4, 8.1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 78)
ax.axis("off")


def draw_box(x, y, w, h, title, body, edge=SLATE, bg="#ffffff", title_color=None):
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.45,rounding_size=1.1",
        linewidth=1.5,
        edgecolor=edge,
        facecolor=bg,
    )
    ax.add_patch(rect)
    ax.text(
        x + 1.5,
        y + h - 1.5,
        title,
        fontsize=9.8,
        fontweight="bold",
        color=title_color or edge,
        va="top",
        ha="left",
    )
    ax.text(
        x + 1.5,
        y + h - 4.7,
        body,
        fontsize=8.15,
        color="#1f2937",
        va="top",
        ha="left",
        linespacing=1.40,
    )


draw_box(
    1.5,
    64.5,
    97.0,
    11.5,
    "Tier 1: Outcome-Free 37-Gene Receptivity Score Definition (Giacomini et al., 2021 Table SVII)",
    "38 candidate receptivity transcripts -> HGNC/alias/Ensembl harmonization across 5 raw count matrices -> 18,307 shared protein-coding genes\n"
    "37 shared transcripts (33 up-regulated, 4 down-regulated; DEPP1 absent in clinical matrices); within-sample percentile-rank score defined without clinical outcomes",
    edge="#1f3a52",
    bg="#f3f6f9",
)

draw_box(
    1.5,
    40.5,
    46.8,
    19.2,
    "Tier 2A: Healthy Donor Phase & Tissue-Vesicle Concordance",
    "• GSE158958 (in-source reproduction; UC + SMART-Seq v4):\n"
    "  11 paired LH+2/LH+7 fertile women (22 libraries; 16 NovaSeq, 6 NextSeq);\n"
    "  10 paired endometrial biopsies (total RNA) and UF-EV libraries\n"
    "• E-MTAB-15505 (independent validation; SEC + evGAG, TruSeq Exome):\n"
    "  17 QC-passing UF-EV donors (P=4, ES=3, MS=5, LS=5); 15 tissue/UF-EV pairs",
    edge=TEAL,
    bg="#f2f9f8",
)

draw_box(
    51.7,
    40.5,
    46.8,
    19.2,
    "Tier 2B: Clinical ART Cohorts Sampled at Preceding-Cycle LH+7",
    "• Clinical development set (GSE158958): 49 recruited -> 42 libraries\n"
    "  19 pregnant / 23 non-pregnant; NovaSeq 6000 (n=31) + NextSeq 500 (n=11)\n"
    "• Temporal extension set (GSE297368 new): 43 -> 42 (EUF105 excluded)\n"
    "  19 pregnant / 23 non-pregnant across 3 NovaSeq 6000 batches;\n"
    "  42 re-deposited development libraries verified identical (r=1.0000) & removed",
    edge=TERRA,
    bg="#fdf6f3",
)

draw_box(
    1.5,
    15.5,
    46.8,
    19.8,
    "Tier 3A: Single Confirmatory Test & 37-Gene Sub-Panel Search",
    "• Sole primary confirmatory test: frozen Firth logistic model on extension set\n"
    "  (primary $\\Delta\\mathrm{Brier}_{\\mathrm{global}}$ vs 0.4524 prior, within-batch weighted AUC,\n"
    "  post-hoc batch recalibration; 2,000 joint & conditional bootstrap resamples)\n"
    "• Exploratory sub-panels (3x5 outer / 4-fold inner nested CV): single-algorithm\n"
    "  & random search (265 rules) + 3-model consensus search (182 configs)",
    edge=SLATE,
    bg="#f5f7fa",
)

draw_box(
    51.7,
    15.5,
    46.8,
    19.8,
    "Tier 3B: Extended Feature Spaces & Preselection Bias Simulation",
    "• 37-gene log2(CPM+1), NovaSeq-only subset, and optimal-window sensitivity\n"
    "• Giacomini et al. (2021) Table SIV pregnancy list (155 DEGs; 8 at FDR<0.05)\n"
    "• Inductive whole-transcriptome L2 classifiers (14,288 genes & top-200 Welch |t|)\n"
    "  plus compositional skewness and batch-depth-prevalence covariation checks\n"
    "• Controlled simulation (84 libraries, LOO-CV & 5-fold CV) + 100 within-batch\n"
    "  outcome permutations: out-of-CV preselection vs strictly in-fold modeling",
    edge=CRIMSON,
    bg="#fdf4f4",
)

ax.text(
    1.5,
    11.0,
    "Clinical protocol: UF-EVs aspirated at urinary LH+7 one natural cycle before single euploid frozen blastocyst transfer at LH+7; endpoint = 4-5 week ultrasound clinical pregnancy.\n"
    "Public data boundary: Marzanati et al. (2025) reported 82 recipients / 37 pregnancies (3 exclusions; 48/82 [58.5%] PGT-M); public metadata flag EUF105 (84 verifiable libraries,\n"
    "38 pregnancies / 46 non-pregnancies; all C(42,2) = 861 two-sample exclusions tested); sample-level clinical covariates, PGT indication, and vesicle D90 are not publicly deposited.",
    fontsize=7.85,
    color="#4b5563",
    va="top",
    linespacing=1.42,
)

arrow_kw = dict(arrowstyle="-|>", color="#4b5563", lw=1.4, mutation_scale=13)
ax.annotate("", xy=(25, 60.3), xytext=(25, 63.9), arrowprops=arrow_kw)
ax.annotate("", xy=(75, 60.3), xytext=(75, 63.9), arrowprops=arrow_kw)
ax.plot([75, 75], [39.9, 37.8], color="#4b5563", lw=1.4)
ax.plot([25, 75], [37.8, 37.8], color="#4b5563", lw=1.4)
ax.annotate("", xy=(25, 35.9), xytext=(25, 37.8), arrowprops=arrow_kw)
ax.annotate("", xy=(75, 35.9), xytext=(75, 37.8), arrowprops=arrow_kw)

save_multi(fig, "Figure_1")


# ==============================================================================
# FIGURE 2: SECRETORY-PHASE RESPONSE & TISSUE-VESICLE CORRELATION
# ==============================================================================
samples_df = pd.read_csv(CURATED_DIR / "tables/samples.tsv", sep="\t")
pair_it = pd.read_csv(CURATED_DIR / "tables/paired_material_italy.tsv", sep="\t")
pair_es = pd.read_csv(CURATED_DIR / "tables/paired_material_estonia.tsv", sep="\t")

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
fert = (
    samples_df[(samples_df.source == "italy") & samples_df.phase.isin(["LH2", "LH7"])]
    .pivot(index="subject", columns="phase", values="score")
    .dropna()
)
for _, r in fert.iterrows():
    axes[0].plot([0, 1], [r.LH2, r.LH7], "-o", ms=4.5, lw=1.3, alpha=0.75, color=TEAL)
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["LH+2", "LH+7"])
axes[0].set_xlim(-0.25, 1.25)
axes[0].grid(axis="y", linestyle="--", alpha=0.6)
axes[0].set_ylabel("37-gene within-sample rank score")
axes[0].set_title(
    "A  GSE158958 Paired Women (n=11)\nMean shift +0.518 (exact P=0.00098)",
    fontsize=9.8,
    fontweight="bold",
)

strict = samples_df[
    (samples_df.source == "estonia") & (samples_df.material == "UF") & (samples_df.retained == 1)
]
phase_order = ["P", "ES", "MS", "LS"]
phase_labels = ["P\n(n=4)", "ES\n(n=3)", "MS\n(n=5)", "LS\n(n=5)"]
for i, ph in enumerate(phase_order):
    v = strict.loc[strict.phase == ph, "score"].to_numpy()
    xj = i + np.linspace(-0.12, 0.12, len(v))
    axes[1].scatter(
        xj,
        v,
        s=42,
        color=TERRA if ph in ("ES", "MS") else "#9ca3af",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    axes[1].plot([i - 0.24, i + 0.24], [np.mean(v)] * 2, color="#111111", lw=2.0, zorder=4)
axes[1].set_xticks(range(4))
axes[1].set_xticklabels(phase_labels, fontsize=8.8)
axes[1].grid(axis="y", linestyle="--", alpha=0.6)
axes[1].set_title(
    "B  E-MTAB-15505 Donors (n=17)\nMS vs ES +0.303 (exact P=0.0179)",
    fontsize=9.8,
    fontweight="bold",
)

axes[2].scatter(
    pair_it["tissue"],
    pair_it["UF"],
    s=45,
    color=TEAL,
    edgecolor="white",
    lw=0.6,
    label="GSE158958 (10 pairs, ρ=0.515)",
)
axes[2].scatter(
    pair_es["tissue"],
    pair_es["UF"],
    s=45,
    color=TERRA,
    edgecolor="white",
    lw=0.6,
    label="E-MTAB-15505 (15 pairs, ρ=0.954)",
)
axes[2].grid(True, linestyle="--", alpha=0.5)
axes[2].legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper left")
axes[2].set_xlabel("Synchronous endometrial tissue score")
axes[2].set_ylabel("Synchronous UF-EV score")
axes[2].set_title("C  Paired Tissue vs UF-EV Concordance", fontsize=9.8, fontweight="bold")

fig.tight_layout(w_pad=2.0)
save_multi(fig, "Figure_2")


# ==============================================================================
# FIGURE 3: CONFIRMATORY CALIBRATION & SUB-PANEL COMPARISON
# ==============================================================================
tp = pd.read_csv(CURATED_DIR / "tables/test_predictions.tsv", sep="\t")
df_u = pd.read_csv(TBL_DIR / "unified_panel_comparison.tsv", sep="\t")

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.9), gridspec_kw={"width_ratios": [1.05, 1.58, 1.2]})

p_fix = tp["p"].to_numpy()
y_fix = tp["y"].to_numpy()
axes[0].plot([0, 1], [0, 1], "--", color="#9ca3af", lw=1.1, label="Ideal")
x_nudges = [-0.045, 0.0, +0.045]
for t_i, ix in enumerate(np.array_split(np.argsort(p_fix), 3)):
    k = int(y_fix[ix].sum())
    n = len(ix)
    ci = stats.binomtest(k, n).proportion_ci()
    obs = k / n
    xm = float(p_fix[ix].mean())
    axes[0].errorbar(
        xm,
        obs,
        yerr=[[obs - ci.low], [ci.high - obs]],
        fmt="o",
        color=TEAL,
        ms=7,
        capsize=4,
        lw=1.6,
        zorder=4,
    )
    axes[0].text(
        xm + x_nudges[t_i],
        ci.high + 0.032,
        f"{k}/{n}",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color=TEAL,
        fontweight="bold",
    )
axes[0].set_xlim(0.15, 0.85)
axes[0].set_ylim(0.0, 0.92)
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].set_xlabel("Mean predicted probability (tertiles)")
axes[0].set_ylabel("Observed pregnancy proportion (95% CI)")
axes[0].set_title(
    "A  Frozen Score Calibration (n=42)\n($\\Delta\\mathrm{Brier}_{\\mathrm{global}}$ = -0.0016)",
    fontsize=9.6,
    fontweight="bold",
)

df_plot = df_u[df_u["k_genes"] > 0].copy().reset_index(drop=True)
labels_3b = [
    "Predefined 37-gene score (Primary)",
    "Single: LASSO + L2 (6 genes)",
    "Single: LASSO + XGBoost (7 genes)",
    "Single: TreeSHAP + XGBoost (6 genes)",
    "Single: Random subset + L2 (8 genes*)",
    "Consensus: Ridge logistic (9 genes)",
    "Consensus: Elastic net (9 genes)",
    "Consensus: RBF-SVM (7 genes*)",
    "Consensus: Top-9 shift + RF (9 genes)",
]
y_pos = np.arange(len(df_plot))[::-1]
colors_3b = [TEAL] + [SLATE] * 4 + [TERRA] * 4
axes[1].axvline(0.5, ls=":", color="#6b7280", lw=1.2)
for i, row in df_plot.iterrows():
    yp = y_pos[i]
    c = colors_3b[i]
    axes[1].errorbar(
        row["test_auc"],
        yp,
        xerr=[[row["test_auc"] - row["test_auc_lo"]], [row["test_auc_hi"] - row["test_auc"]]],
        fmt="o",
        color=c,
        ms=6.5,
        capsize=3.5,
        lw=1.6,
        zorder=3,
    )
    axes[1].text(
        row["test_auc_hi"] + 0.018,
        yp,
        f"{row['test_auc']:.3f}",
        va="center",
        ha="left",
        fontsize=8.3,
        color=c,
        fontweight="bold",
    )
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(labels_3b, fontsize=8.3)
axes[1].set_xlim(0.15, 0.86)
axes[1].grid(axis="x", linestyle="--", alpha=0.5)
axes[1].set_xlabel("Extension AUC (95% conditional CI)")
axes[1].set_title("B  Holdout Discrimination (9 Models)", fontsize=9.6, fontweight="bold")

axes[2].axvline(0.0, ls=":", color="#6b7280", lw=1.2)
for i, row in df_plot.iterrows():
    yp = y_pos[i]
    c = TEAL if row["delta_brier_vs_const"] < 0 else CRIMSON
    axes[2].errorbar(
        row["delta_brier_vs_const"],
        yp,
        xerr=[
            [row["delta_brier_vs_const"] - row["db_const_lo"]],
            [row["db_const_hi"] - row["delta_brier_vs_const"]],
        ],
        fmt="s",
        color=c,
        ms=5.5,
        capsize=3.0,
        lw=1.5,
        zorder=3,
    )
axes[2].set_yticks(y_pos)
axes[2].set_yticklabels([""] * len(df_plot))
axes[2].set_xlim(-0.07, 0.36)
axes[2].grid(axis="x", linestyle="--", alpha=0.5)
axes[2].set_xlabel("$\\Delta\\mathrm{Brier}_{\\mathrm{global}}$ vs development prior (<0 better)")
axes[2].set_title("C  Holdout Probability Error ($\\Delta\\mathrm{Brier}_{\\mathrm{global}}$)", fontsize=9.6, fontweight="bold")

fig.tight_layout(w_pad=1.5)
save_multi(fig, "Figure_3")


# ==============================================================================
# FIGURE 4: EXTENDED FEATURE-SPACE DIAGNOSTICS & BATCH COVARIATION
# ==============================================================================
tdf = pd.read_csv(TBL_DIR / "genome_wide_tstats_for_plot.tsv", sep="\t")
m1 = pd.read_csv(TBL_DIR / "sig37_scale_nonlinear_sensitivity.tsv", sep="\t")
m2 = pd.read_csv(TBL_DIR / "giacomini2021_tableS4_validation.tsv", sep="\t")
wt = pd.read_csv(TBL_DIR / "whole_transcriptome_leakfree.tsv", sep="\t")
wt_ind = pd.read_csv(TBL_DIR / "dev_to_test_inductive_with_cis.tsv", sep="\t")
bc = pd.read_csv(TBL_DIR / "cohort_shift_and_batch_confounding.tsv", sep="\t")
sk = pd.read_csv(TBL_DIR / "genome_wide_consistency_and_skew.tsv", sep="\t")

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7), gridspec_kw={"width_ratios": [1.05, 1.50, 1.12]})

non37 = tdf[~tdf["is_sig37"]]
yes37 = tdf[tdf["is_sig37"]]
rho_val = float(
    sk.loc[
        sk["scale"].str.contains("extension-batch centered") & sk["scale"].str.contains("log2"),
        "spearman_t_dev_vs_test",
    ].iloc[0]
)
axes[0].axhline(0, color="#9ca3af", lw=0.8, ls="--")
axes[0].axvline(0, color="#9ca3af", lw=0.8, ls="--")
axes[0].scatter(
    non37["t_dev_logCPM"],
    non37["t_test_bc_logCPM"],
    s=5,
    alpha=0.22,
    color="#64748b",
    rasterized=True,
    label="Other shared genes",
)
axes[0].scatter(
    yes37["t_dev_logCPM"],
    yes37["t_test_bc_logCPM"],
    s=24,
    alpha=0.9,
    color=CRIMSON,
    edgecolor="white",
    lw=0.4,
    label="37 receptivity genes",
)
axes[0].text(
    0.04,
    0.93,
    f"Spearman ρ = {rho_val:+.3f}",
    transform=axes[0].transAxes,
    fontsize=8.4,
    fontweight="bold",
    color="#111111",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d1d5db"),
)
axes[0].set_xlim(-4.5, 4.8)
axes[0].set_ylim(-4.8, 5.2)
axes[0].legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")
axes[0].set_xlabel("Development-set Welch t-statistic")
axes[0].set_ylabel("Batch-centered extension Welch t-statistic")
axes[0].set_title("A  Cross-Wave Gene Effect Concordance", fontsize=9.6, fontweight="bold")

rows_4b = []


def pick_row(df, mask, label, col_auc="test_auc", col_lo="test_auc_lo", col_hi="test_auc_hi", color=SLATE):
    r = df.loc[mask].iloc[0]
    rows_4b.append((label, float(r[col_auc]), float(r[col_lo]), float(r[col_hi]), color))


pick_row(m1, m1["analysis"].str.contains("development-set standardization"), "37-gene score (Inductive log2CPM)", color=SLATE)
pick_row(m1, m1["analysis"].str.contains("development median"), "37-gene optimal window (Dev median)", color=SLATE)
pick_row(
    m2,
    m2["signature"].str.contains("Table SIV full set") & (m2["scale"] == "log2(CPM+1)"),
    "Giacomini 2021 Table SIV 155 (logCPM)",
    color=TERRA,
)
pick_row(
    m2,
    m2["signature"].str.contains("Table SIV full set") & m2["scale"].str.contains("SampleRank"),
    "Giacomini 2021 Table SIV 155 (Rank)",
    color=TERRA,
)
pick_row(
    m2,
    m2["signature"].str.contains("FDR<0.05") & (m2["scale"] == "log2(CPM+1)"),
    "Giacomini 2021 FDR<0.05 (8 genes)",
    color=TERRA,
)
pick_row(
    wt_ind,
    (wt_ind["mode"] == "log2CPM_GlobalZ") & (wt_ind["k"] == 200),
    "Whole-tx Top-200 (Inductive logCPM)",
    "auc",
    "auc_lo",
    "auc_hi",
    color=GOLD,
)
pick_row(
    wt_ind,
    (wt_ind["mode"] == "DESeq2_TrainOnlyZ") & (wt_ind["k"] == 200),
    "Whole-tx Top-200 (Inductive DESeq2)",
    "auc",
    "auc_lo",
    "auc_hi",
    color=GOLD,
)
pick_row(
    wt_ind,
    (wt_ind["mode"] == "QNorm_TrainOnlyZ") & (wt_ind["k"] == 200),
    "Whole-tx Top-200 (Inductive Quantile)",
    "auc",
    "auc_lo",
    "auc_hi",
    color=TEAL,
)
pick_row(
    wt,
    (wt["evaluation"] == "Dev42→Test42")
    & wt["normalization"].str.contains("SampleRank")
    & wt["model"].str.contains("Top-200 Ridge"),
    "Whole-tx Top-200 (Within-sample rank)",
    "auc",
    "auc_lo_or_min",
    "auc_hi_or_max",
    color=TEAL,
)

yp4 = np.arange(len(rows_4b))[::-1]
axes[1].axvline(0.5, ls=":", color="#6b7280", lw=1.2)
for i, (lbl, a, lo, hi, col) in enumerate(rows_4b):
    yp = yp4[i]
    axes[1].errorbar(a, yp, xerr=[[a - lo], [hi - a]], fmt="o", color=col, ms=6.2, capsize=3.2, lw=1.6)
    axes[1].text(hi + 0.015, yp, f"{a:.3f}", va="center", ha="left", fontsize=8.2, color=col, fontweight="bold")
axes[1].set_yticks(yp4)
axes[1].set_yticklabels([r[0] for r in rows_4b], fontsize=8.15)
axes[1].set_xlim(0.22, 0.90)
axes[1].grid(axis="x", linestyle="--", alpha=0.5)
axes[1].set_xlabel("Extension AUC (95% conditional CI)")
axes[1].set_title("B  Extended Inductive Models & Gene Sets", fontsize=9.6, fontweight="bold")

bc3 = bc[bc["batch_0_is_all"] > 0].sort_values("batch_0_is_all")
x3 = np.arange(3)
axes[2].bar(
    x3 - 0.18,
    bc3["preg_rate"] * 100,
    width=0.33,
    color=TERRA,
    alpha=0.86,
    label="Pregnancy rate (%)",
)
for xi, r_row in zip(x3 - 0.18, bc3.itertuples()):
    axes[2].text(
        xi,
        r_row.preg_rate * 100 + 2.2,
        f"{int(r_row.events)}/{int(r_row.n)}\n({r_row.preg_rate * 100:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=TERRA,
        fontweight="bold",
    )
axes[2].set_ylim(0, 96)
axes[2].set_xlim(-0.55, 2.68)
axes[2].set_ylabel("Clinical pregnancy rate (%)", color=TERRA)
axes[2].set_xticks(x3)
axes[2].set_xticklabels([f"Batch {int(b)}" for b in bc3["batch_0_is_all"]])
axes[2].grid(axis="y", linestyle="--", alpha=0.45)

ax2 = axes[2].twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(x3 + 0.18, bc3["med_lib_M"], "-s", color=SLATE, ms=6.5, lw=2.0, label="Median depth (M)")
offsets_4c = [(+0.06, -1.6, "top"), (+0.08, -1.8, "top"), (+0.04, -1.9, "top")]
for (xi, val), (dx, dy, va_s) in zip(zip(x3 + 0.18, bc3["med_lib_M"]), offsets_4c):
    ax2.text(
        xi + dx,
        val + dy,
        f"{val:.1f}M",
        ha="center",
        va=va_s,
        fontsize=8.0,
        color=SLATE,
        fontweight="bold",
    )
ax2.set_ylim(0, 28)
ax2.set_ylabel("Median library depth (M reads)", color=SLATE)
h1, l1 = axes[2].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[2].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
axes[2].set_title("C  Extension Batch Depth & Outcome Drift", fontsize=9.6, fontweight="bold")

fig.tight_layout(w_pad=1.6)
save_multi(fig, "Figure_4")


# ==============================================================================
# FIGURE 5: OUT-OF-CV OUTCOME PRESELECTION VS STRICTLY IN-FOLD MODELING
# ==============================================================================
df_t5 = pd.read_csv(TBL_DIR / "preselection_simulation_with_paired_cis.tsv", sep="\t")
df_perm = pd.read_csv(TBL_DIR / "within_batch_100_perm_summary.tsv", sep="\t")

fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

cats_en = [
    ("Permuted (100x)\nDESeq2\n(Co-exp/Grey)", "perm", "DESeq2_InFoldBatchZ", "wgcna", "5-fold CV"),
    ("Permuted (100x)\nQuantile\n(Co-exp/Grey)", "perm", "QNorm_InFoldBatchZ", "wgcna", "5-fold CV"),
    ("Real 84 (LOO)\nDESeq2\n(Co-exp/Grey)", "real", "DESeq2_InFoldBatchZ", "wgcna", "LOO-CV"),
    ("Real 84 (LOO)\nQuantile\n(Co-exp/Grey)", "real", "QNorm_InFoldBatchZ", "wgcna", "LOO-CV"),
    ("Real 84 (LOO)\nlogCPM-GlobalZ\n(Co-exp/Grey)", "real", "log2CPM_GlobalZ", "wgcna", "LOO-CV"),
    ("Real 84 (LOO)\nlogCPM-BatchZ\n(Co-exp/Grey)", "real", "log2CPM_InFoldBatchZ", "wgcna", "LOO-CV"),
]


def get_t5_ci(kind, norm, feat, cv, mode, metric):
    if kind == "perm":
        r = df_perm[(df_perm["normalization"] == norm) & (df_perm["feature_method"] == feat)].iloc[0]
        if metric == "auc":
            return (
                (float(r["leaky_auc_med"]), float(r["leaky_auc_lo"]), float(r["leaky_auc_hi"]))
                if mode == "leaky"
                else (float(r["strict_auc_med"]), float(r["strict_auc_lo"]), float(r["strict_auc_hi"]))
            )
        return (
            (float(r["leaky_br_med"]), float(r["leaky_br_lo"]), float(r["leaky_br_hi"]))
            if mode == "leaky"
            else (float(r["strict_br_med"]), float(r["strict_br_lo"]), float(r["strict_br_hi"]))
        )
    r = df_t5[
        (df_t5["normalization"] == norm)
        & (df_t5["feature_method"] == feat)
        & (df_t5["cv_type"] == cv)
    ].iloc[0]
    if metric == "auc":
        return (
            (float(r["leaky_auc"]), float(r["leaky_auc_lo"]), float(r["leaky_auc_hi"]))
            if mode == "leaky"
            else (float(r["strict_infold_auc"]), float(r["strict_auc_lo"]), float(r["strict_auc_hi"]))
        )
    return (
        (float(r["leaky_brier"]), float(r["leaky_br_lo"]), float(r["leaky_br_hi"]))
        if mode == "leaky"
        else (float(r["strict_infold_brier"]), float(r["strict_br_lo"]), float(r["strict_br_hi"]))
    )


x5 = np.arange(len(cats_en))
w = 0.35
for panel_i, (metric, ylabel, title_en, ref_y, ylims) in enumerate(
    [
        (
            "auc",
            "Out-of-fold AUC (95% interval)",
            "A  Out-of-CV Preselection vs Strictly In-Fold: AUC",
            0.50,
            (0.15, 1.08),
        ),
        (
            "brier",
            "Out-of-fold Brier score (lower is better)",
            "B  Corresponding Out-of-Fold Brier Error",
            0.2477,
            (0.0, 0.49),
        ),
    ]
):
    ax = axes[panel_i]
    ax.axhline(ref_y, ls="--", color="#6b7280", lw=1.15, zorder=1)
    for i, (lbl, kind, norm, feat, cv) in enumerate(cats_en):
        leak_pt, leak_lo, leak_hi = get_t5_ci(kind, norm, feat, cv, "leaky", metric)
        strict_pt, strict_lo, strict_hi = get_t5_ci(kind, norm, feat, cv, "strict", metric)
        alpha_bar = 0.32 if kind == "perm" else 0.78
        for offset, (pt, lo, hi), col, tag in [
            (-w / 2, (leak_pt, leak_lo, leak_hi), CRIMSON, "Out-of-CV outcome preselection"),
            (+w / 2, (strict_pt, strict_lo, strict_hi), TEAL, "Strictly in-fold modeling"),
        ]:
            ax.bar(
                i + offset,
                pt,
                width=w * 0.84,
                color=col,
                alpha=alpha_bar,
                edgecolor=col,
                lw=1.2,
                label=tag if i == 2 else None,
            )
            ax.errorbar(
                i + offset,
                pt,
                yerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
                fmt="o",
                color="#111111",
                ms=4.2,
                capsize=3.2,
                lw=1.3,
                zorder=4,
            )
            ax.text(
                i + offset,
                hi + (0.016 if metric == "auc" else 0.008),
                f"{pt:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=col,
                fontweight="bold",
            )
    ax.set_xticks(x5)
    ax.set_xticklabels([c[0] for c in cats_en], fontsize=7.8)
    ax.set_ylim(*ylims)
    ax.set_xlim(-0.6, len(cats_en) - 0.35)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title_en, fontsize=9.6, fontweight="bold")
    if panel_i == 0:
        ax.text(
            -0.52,
            0.515,
            "Chance 0.50",
            fontsize=7.6,
            color="#4b5563",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        )
    else:
        ax.text(
            -0.52,
            0.256,
            "Prior Brier 0.2477",
            fontsize=7.6,
            color="#4b5563",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        )

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=True,
    facecolor="white",
    fontsize=9.2,
    bbox_to_anchor=(0.5, 1.03),
)
fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.0)
save_multi(fig, "Figure_5")


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: RANK DRIFT, TREESHAP & EXTERNAL PANEL SENSITIVITY
# ==============================================================================
sh37 = pd.read_csv(TBL_DIR / "sig37_cohort_rank_shift.tsv", sep="\t")
shap_df = pd.read_csv(CURATED_DIR / "panel_validation/tables/shap_values.tsv", sep="\t")
test_X = pd.read_csv(
    CURATED_DIR / "panel_validation/inputs/test_X.tsv", sep="\t", index_col="sample"
)
ha_df = pd.read_csv(TBL_DIR / "healthy_vs_art_external_check.tsv", sep="\t")

fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8), gridspec_kw={"width_ratios": [1.05, 1.25, 1.25]})

top15_sh = sh37.head(15).iloc[::-1]
cols_sh = [CRIMSON if p < 0.05 else "#9ca3af" for p in top15_sh["mwu_p"]]
axes[0].axvline(0, color="#555555", lw=0.9)
axes[0].barh(np.arange(len(top15_sh)), top15_sh["diff_test_minus_dev"], color=cols_sh, alpha=0.85, height=0.68)
axes[0].set_yticks(np.arange(len(top15_sh)))
axes[0].set_yticklabels(top15_sh["gene"], fontsize=8.3, fontstyle="italic")
axes[0].grid(axis="x", linestyle="--", alpha=0.5)
axes[0].set_xlabel("Extension minus development mean percentile rank")
axes[0].set_title("A  37-Gene Cross-Wave Rank Shift (Top 15)", fontsize=9.5, fontweight="bold")

sub_sh = shap_df[shap_df["family"] == "shap_xgb"].copy()
order_g = sub_sh.groupby("gene")["SHAP_log_odds"].apply(lambda s: s.abs().mean()).sort_values(ascending=True)
genes_ord = list(order_g.index)
axes[1].axvline(0, color="#6b7280", lw=1.0, ls="--")
for gi, gname in enumerate(genes_ord):
    gs = sub_sh[sub_sh["gene"] == gname]
    vals_x = test_X.loc[gs["sample"], gname].to_numpy()
    vmin, vmax = vals_x.min(), vals_x.max()
    norm_v = (vals_x - vmin) / (vmax - vmin + 1e-12)
    yj = gi + np.linspace(-0.18, 0.18, len(gs))
    sc = axes[1].scatter(
        gs["SHAP_log_odds"], yj, c=norm_v, cmap="viridis", s=22, alpha=0.88, edgecolor="none"
    )
axes[1].set_yticks(range(len(genes_ord)))
axes[1].set_yticklabels([f"{g} ({order_g[g]:.3f})" for g in genes_ord], fontsize=8.3)
axes[1].grid(axis="x", linestyle="--", alpha=0.5)
axes[1].set_xlabel("TreeSHAP attribution (log-odds)")
axes[1].set_title("B  Six-Gene XGBoost TreeSHAP Values", fontsize=9.5, fontweight="bold")
cbar = fig.colorbar(sc, ax=axes[1], shrink=0.72, pad=0.02)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["Low", "High"])
cbar.set_label("Within-gene rank", fontsize=8)

ha_dev = ha_df[ha_df["comparison"].str.contains("ART development 42")].copy()
pick_ha = [
    ha_dev[ha_dev["signature"].str.startswith("Original 37-gene")].iloc[0],
    ha_dev[ha_dev["signature"].str.contains("MS-ES Top30") & ha_dev["signature"].str.contains("excluding original 38")].iloc[0],
    ha_dev[ha_dev["signature"].str.contains("MS-ES Top50") & ha_dev["signature"].str.contains("excluding original 38")].iloc[0],
]
ha_lbls = [
    "Original 37 genes\n(GSE158958-derived)",
    "E-MTAB-15505 MS-ES\nTop 30 (excl. 38)",
    "E-MTAB-15505 MS-ES\nTop 50 (excl. 38)",
]
y_ha = np.arange(len(pick_ha))[::-1]
diffs_ha = [float(r["diff_healthy_minus_art"]) for r in pick_ha]
p_ha = [float(r["mwu_p"]) for r in pick_ha]
cols_ha = [TERRA] + [TEAL] * 2
axes[2].axvline(0, color="#555555", lw=0.9, ls="--")
axes[2].barh(y_ha, diffs_ha, color=cols_ha, alpha=0.85, height=0.46)
for yp, dv, pv in zip(y_ha, diffs_ha, p_ha):
    offs = 0.008 if dv >= 0 else -0.008
    ha_align = "left" if dv >= 0 else "right"
    p_str = f"{pv:.5f}" if pv < 0.01 else f"{pv:.3f}"
    axes[2].text(
        dv + offs,
        yp,
        f"{dv:+.3f}\n(P={p_str})",
        va="center",
        ha=ha_align,
        fontsize=8.0,
        fontweight="bold",
    )
axes[2].set_yticks(y_ha)
axes[2].set_yticklabels(ha_lbls, fontsize=8.2)
axes[2].set_xlim(-0.04, max(diffs_ha) + 0.115)
axes[2].grid(axis="x", linestyle="--", alpha=0.5)
axes[2].set_xlabel("GSE158958 healthy LH+7 minus ART dev. LH+7")
axes[2].set_title("C  Healthy vs ART Gap by Panel Origin", fontsize=9.5, fontweight="bold")

fig.tight_layout(w_pad=1.7)
save_multi(fig, "Supplementary_Figure_S1")
print(f"All 6 figures exported successfully to {FIG_DIR}")
