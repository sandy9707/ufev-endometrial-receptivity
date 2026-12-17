#!/usr/bin/env python3
"""Exact reproduction of all frozen Table 4 point estimates + complete Brier 95% CIs
and unified global-null Delta-Brier (vs p0=19/42 -> 0.247732) on the single canonical
2,000 three-batch-stratified bootstrap index matrix (seed=20261130) shared by Tables 3A/3B/4."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import os
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("UFEV_RAW_DIR", REPO_ROOT / "data" / "raw"))
CURATED_DIR = Path(os.environ.get("UFEV_CURATED_DIR", REPO_ROOT / "data" / "curated"))
OUT_DIR = Path(os.environ.get("UFEV_OUT_DIR", REPO_ROOT / "outputs"))
TBL = OUT_DIR / "tables"
RAW = RAW_DIR
SEED = 20261130

def fast_auc(y, s):
    y = np.asarray(y, dtype=int); s = np.asarray(s, dtype=float)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    if np.all(s == s[0]): return 0.5
    r = stats.rankdata(s, method="average")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

def wb_auc(y, s, b):
    num, den = 0.0, 0.0
    for bv in [1, 2, 3]:
        ix = (b == bv); yb, sb = y[ix], s[ix]
        w = int(yb.sum()) * int((1 - yb).sum())
        if w > 0:
            num += w * fast_auc(yb, sb); den += w
    return num / den if den > 0 else np.nan

p1 = pd.read_csv(CURATED_DIR / "panel_validation/tables/test_patient_predictions.tsv", sep="\t").set_index("sample")
y_u = p1["y"].to_numpy(int)
b_u = p1["batch"].to_numpy(int)
p0_global = 19.0 / 42.0
g0_brier = float(np.mean((p0_global - y_u) ** 2))

rng_u = np.random.default_rng(SEED)
parts_u = [np.flatnonzero(b_u == bv) for bv in [1, 2, 3]]
boot_idx = [np.concatenate([rng_u.choice(pt, len(pt), replace=True) for pt in parts_u]) for _ in range(2000)]

def eval_shared(probs):
    probs = np.asarray(probs, dtype=float)
    auc_pt = fast_auc(y_u, probs)
    wb_pt = wb_auc(y_u, probs, b_u)
    br_pt = float(np.mean((probs - y_u) ** 2))
    db_pt = br_pt - g0_brier
    ba, bb, bdb = [], [], []
    for ix in boot_idx:
        yi, pi = y_u[ix], probs[ix]
        if 0 < yi.sum() < len(yi):
            ba.append(fast_auc(yi, pi))
        bi = float(np.mean((pi - yi) ** 2))
        bb.append(bi)
        bdb.append(bi - float(np.mean((p0_global - yi) ** 2)))
    return {
        "auc": auc_pt, "auc_lo": float(np.quantile(ba, 0.025)), "auc_hi": float(np.quantile(ba, 0.975)),
        "wb_auc": wb_pt,
        "brier": br_pt, "brier_lo": float(np.quantile(bb, 0.025)), "brier_hi": float(np.quantile(bb, 0.975)),
        "db_global": db_pt, "db_lo": float(np.quantile(bdb, 0.025)), "db_hi": float(np.quantile(bdb, 0.975)),
    }

def fit_univ_c1_probs(xo, yo, xn):
    mu, sd = xo.mean(), xo.std(ddof=1)
    zo = ((xo - mu) / sd)[:, None]
    zn = ((xn - mu) / sd)[:, None]
    return LogisticRegression(C=1.0, max_iter=2000).fit(zo, yo).predict_proba(zn)[:, 1]

clin = pd.read_csv(CURATED_DIR / "tables/clinical.tsv", sep="\t")
dev_meta = clin[clin.cohort == "derivation"].copy()
test_meta = clin[clin.cohort == "test"].set_index("sample").loc[p1.index].reset_index()
soft158 = (CURATED_DIR / "metadata/GSE158958_samples.soft").read_text()
gsm_inst = {}
for blk in soft158.split("^SAMPLE = ")[1:]:
    ls = blk.splitlines(); g = ls[0].strip()
    for l in ls:
        if l.startswith("!Sample_instrument_model = "):
            gsm_inst[g] = l.split(" = ", 1)[1].strip()
dev_meta["inst"] = dev_meta["sample"].map(gsm_inst)
is_nova_dev = (dev_meta["inst"] == "Illumina NovaSeq 6000").to_numpy()
y_old = dev_meta["y"].to_numpy(int)

c_old = pd.read_csv(RAW / "GSE297368_AllCounts_GSE158958.txt.gz", sep="\t", index_col=0)[dev_meta["sample"]]
c_new = pd.read_csv(RAW / "GSE297368_Counts.txt.gz", sep="\t", index_col=0)[p1.index]
common = c_old.index.intersection(c_new.index)
c_old = c_old.loc[common]; c_new = c_new.loc[common]
cpm_old = c_old.div(c_old.sum(axis=0), axis=1) * 1e6
cpm_new = c_new.div(c_new.sum(axis=0), axis=1) * 1e6
l_old_all = np.log2(cpm_old + 1.0); l_new_all = np.log2(cpm_new + 1.0)

sig = pd.read_csv(CURATED_DIR / "tables/signature_mapping.tsv", sep="\t")
keep37 = sig[sig.measurable].copy()
g37 = list(keep37["current_symbol"])
up37 = list(keep37.loc[keep37.direction == "+", "current_symbol"])
dn37 = list(keep37.loc[keep37.direction == "-", "current_symbol"])

dev_X_rank = pd.read_csv(CURATED_DIR / "panel_validation/inputs/derivation_X.tsv", sep="\t", index_col="sample").loc[dev_meta["sample"]]
test_X_rank = pd.read_csv(CURATED_DIR / "panel_validation/inputs/test_X.tsv", sep="\t", index_col="sample").loc[p1.index]

t4_specs = []
# 1. 37-gene fixed score log2(CPM+1)
t4_specs.append(("37-gene fixed-direction score", "Inductive log2(CPM+1), development-set mean/SD scaling",
                 fit_univ_c1_probs((l_old_all.loc[up37].mean(axis=0) - l_old_all.loc[dn37].mean(axis=0)).to_numpy(), y_old,
                                   (l_new_all.loc[up37].mean(axis=0) - l_new_all.loc[dn37].mean(axis=0)).to_numpy())))
# 2. 37-gene NovaSeq n=31->42
X37r_o = dev_X_rank[g37].to_numpy(); X37r_n = test_X_rank[g37].to_numpy()
sc_nv = StandardScaler().fit(X37r_o[is_nova_dev])
p_nv = LogisticRegression(C=0.1, max_iter=2000).fit(sc_nv.transform(X37r_o[is_nova_dev]), y_old[is_nova_dev]).predict_proba(sc_nv.transform(X37r_n))[:, 1]
t4_specs.append(("37-gene NovaSeq 6000 development subset (n=31->42) L2 (C=0.1)", "Within-sample rank, development-subset mean/SD scaling", p_nv))
ref_nv = y_old[is_nova_dev].mean()
b_nv_sub = [float(np.mean((p_nv[ix] - y_u[ix])**2) - np.mean((ref_nv - y_u[ix])**2)) for ix in boot_idx]

# 3. 37-gene U-shaped deviation from Dev median
sc_dev = dev_meta["score"].to_numpy(); sc_test = test_meta["score"].to_numpy()
dev_med = float(np.median(sc_dev))
t4_specs.append(("37-gene optimal window (-|S_i - development median|)", "Within-sample rank, L2 logistic",
                 fit_univ_c1_probs(-np.abs(sc_dev - dev_med), y_old, -np.abs(sc_test - dev_med))))

# 4-7. Giacomini 2021 Table SIV (155 mapped + 8 FDR<0.05)
df_s4 = pd.read_csv(TBL / "giacomini2021_tableS4_parsed.tsv", sep="\t")
g_s4_map = df_s4[df_s4.in_clinical_matrices]
u155 = list(g_s4_map.loc[g_s4_map.direction == "+", "gene"]); d155 = list(g_s4_map.loc[g_s4_map.direction == "-", "gene"])
g_fdr8 = g_s4_map[g_s4_map.published_padj < 0.05]
u8 = list(g_fdr8.loc[g_fdr8.direction == "+", "gene"]); d8 = list(g_fdr8.loc[g_fdr8.direction == "-", "gene"])
rk_old_54k = c_old.rank(axis=0, pct=True, method="average")
rk_new_54k = c_new.rank(axis=0, pct=True, method="average")

t4_specs.append(("Giacomini et al. (2021) Table SIV 155 DEGs", "Inductive log2(CPM+1), development-set mean/SD scaling",
                 fit_univ_c1_probs((l_old_all.loc[u155].mean(axis=0) - l_old_all.loc[d155].mean(axis=0)).to_numpy(), y_old,
                                   (l_new_all.loc[u155].mean(axis=0) - l_new_all.loc[d155].mean(axis=0)).to_numpy())))
t4_specs.append(("Giacomini et al. (2021) Table SIV 155 DEGs", "Within-sample rank, development-set mean/SD scaling",
                 fit_univ_c1_probs((rk_old_54k.loc[u155].mean(axis=0) - rk_old_54k.loc[d155].mean(axis=0)).to_numpy(), y_old,
                                   (rk_new_54k.loc[u155].mean(axis=0) - rk_new_54k.loc[d155].mean(axis=0)).to_numpy())))
t4_specs.append(("Giacomini et al. (2021) Table SIV FDR<0.05 8 genes", "Inductive log2(CPM+1), development-set mean/SD scaling",
                 fit_univ_c1_probs((l_old_all.loc[u8].mean(axis=0) - l_old_all.loc[d8].mean(axis=0)).to_numpy(), y_old,
                                   (l_new_all.loc[u8].mean(axis=0) - l_new_all.loc[d8].mean(axis=0)).to_numpy())))
t4_specs.append(("Giacomini et al. (2021) Table SIV FDR<0.05 8 genes", "Within-sample rank, development-set mean/SD scaling",
                 fit_univ_c1_probs((rk_old_54k.loc[u8].mean(axis=0) - rk_old_54k.loc[d8].mean(axis=0)).to_numpy(), y_old,
                                   (rk_new_54k.loc[u8].mean(axis=0) - rk_new_54k.loc[d8].mean(axis=0)).to_numpy())))

# 8-13. Exact Pure Inductive Whole-Transcriptome from script 06 (lines 775-816)
M84 = pd.concat([c_old, c_new], axis=1).to_numpy(float).T  # (84, G)
CPM84 = M84 / M84.sum(axis=1, keepdims=True) * 1e6
LOGCPM84 = np.log2(CPM84 + 1.0)
dev_idx = np.arange(42); test_idx = np.arange(42, 84)
min_cnt = int(np.ceil(0.45 * 42))
g_keep = (CPM84[dev_idx] >= 1.0).sum(axis=0) >= min_cnt

ind_all_rows, ind_200_rows = [], []
for ind_mode, lbl_s in [
    ("log2CPM_GlobalZ", "Inductive log2(CPM+1), development-set mean/SD scaling"),
    ("DESeq2_TrainOnlyZ", "Inductive development-set DESeq2 + development-set scaling"),
    ("QNorm_TrainOnlyZ", "Inductive development-set quantile + development-set scaling"),
]:
    if ind_mode == "log2CPM_GlobalZ":
        Xtr_raw = LOGCPM84[dev_idx][:, g_keep]; Xte_raw = LOGCPM84[test_idx][:, g_keep]
    elif ind_mode == "DESeq2_TrainOnlyZ":
        Ctr = M84[dev_idx][:, g_keep]; Cte = M84[test_idx][:, g_keep]
        ref_ok = (Ctr > 0).mean(axis=0) >= 0.70
        log_ref = np.nanmean(np.where(Ctr[:, ref_ok] > 0, np.log(np.maximum(Ctr[:, ref_ok], 1.0)), np.nan), axis=0)
        sf_tr = np.array([np.exp(np.median(np.log(Ctr[i, ref_ok][Ctr[i, ref_ok] > 0]) - log_ref[Ctr[i, ref_ok] > 0])) for i in range(42)])
        sf_te = np.array([np.exp(np.median(np.log(Cte[i, ref_ok][Cte[i, ref_ok] > 0]) - log_ref[Cte[i, ref_ok] > 0])) for i in range(42)])
        Xtr_raw = np.log2(Ctr / np.maximum(sf_tr[:, None], 1e-6) + 1.0)
        Xte_raw = np.log2(Cte / np.maximum(sf_te[:, None], 1e-6) + 1.0)
    else:
        Rtr = LOGCPM84[dev_idx][:, g_keep]; Rte = LOGCPM84[test_idx][:, g_keep]
        tq = np.sort(Rtr, axis=1).mean(axis=0)
        def app_q(Mat):
            out = np.zeros_like(Mat); Gn = Mat.shape[1]
            for i in range(Mat.shape[0]):
                rk = stats.rankdata(Mat[i], method="average") - 1.0
                lo_i = np.floor(rk).astype(int); hi_i = np.minimum(lo_i + 1, Gn - 1); fr = rk - lo_i
                out[i] = (1.0 - fr) * tq[lo_i] + fr * tq[hi_i]
            return out
        Xtr_raw, Xte_raw = app_q(Rtr), app_q(Rte)
    mu = Xtr_raw.mean(axis=0, keepdims=True); sd = np.maximum(Xtr_raw.std(axis=0, keepdims=True), 1e-8)
    Ztr, Zte = (Xtr_raw - mu) / sd, (Xte_raw - mu) / sd
    X1, X0 = Ztr[y_old == 1], Ztr[y_old == 0]
    se = np.sqrt(np.maximum(X1.var(axis=0, ddof=1)/len(X1) + X0.var(axis=0, ddof=1)/len(X0), 1e-16))
    abs_t = np.abs((X1.mean(axis=0) - X0.mean(axis=0)) / se)
    p_all = LogisticRegression(C=0.01, solver="lbfgs", max_iter=500).fit(Ztr, y_old).predict_proba(Zte)[:, 1]
    ind_all_rows.append(("All 14,288 genes L2 (C=0.01)", lbl_s, p_all))
    top200 = np.argsort(abs_t)[::-1][:200]
    p_200 = LogisticRegression(C=0.05, solver="lbfgs", max_iter=500).fit(Ztr[:, top200], y_old).predict_proba(Zte[:, top200])[:, 1]
    ind_200_rows.append(("Top 200 genes L2 (C=0.05)", lbl_s, p_200))

t4_specs.extend(ind_all_rows)
t4_specs.extend(ind_200_rows)

# 14-16. SampleRank Top-200 and Transductive BatchZ controls from script 02 (lines 417-455)
lc_o = LOGCPM84[dev_idx][:, g_keep]; lc_n = LOGCPM84[test_idx][:, g_keep]
sr_o = np.apply_along_axis(stats.rankdata, 1, lc_o) / lc_o.shape[1]
sr_n = np.apply_along_axis(stats.rankdata, 1, lc_n) / lc_n.shape[1]
def vec_p02(M, y):
    m1 = M[y == 1]; m0 = M[y == 0]; n1, n0 = len(m1), len(m0)
    v1 = m1.var(0, ddof=1); v0 = m0.var(0, ddof=1)
    se = np.sqrt(v1 / n1 + v0 / n0 + 1e-12)
    t = (m1.mean(0) - m0.mean(0)) / se
    df = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1) + 1e-12)
    return 2.0 * stats.t.sf(np.abs(t), df)

M0_sr = StandardScaler().fit_transform(sr_o); M1_sr = StandardScaler().fit(sr_o).transform(sr_n)
idx_sr = np.argsort(vec_p02(M0_sr, y_old))[:200]
p_sr = LogisticRegression(C=0.05, max_iter=2000).fit(M0_sr[:, idx_sr], y_old).predict_proba(M1_sr[:, idx_sr])[:, 1]
t4_specs.append(("Top 200 genes L2 (C=0.05)", "Within-sample rank, development-set mean/SD scaling", p_sr))

def deseq_own02(cdf):
    arr = cdf.to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(arr > 0, np.log(arr), np.nan)
    geo = np.nanmean(lg, axis=1, keepdims=True)
    sf = np.exp(np.nanmedian(lg - geo, axis=0))
    return np.log2(arr / sf[None, :] + 1.0).T

def batch_z02(M_te, b_arr):
    out = M_te.copy()
    for bv in [1, 2, 3]:
        ix = (b_arr == bv)
        out[ix] = StandardScaler().fit_transform(out[ix])
    return out

dev_genes_names = cpm_old.index[g_keep]
dn_o02 = StandardScaler().fit_transform(deseq_own02(c_old.loc[dev_genes_names]))
dn_n02 = batch_z02(deseq_own02(c_new.loc[dev_genes_names]), b_u)
idx_dn = np.argsort(vec_p02(dn_o02, y_old))[:200]
p_dn = LogisticRegression(C=0.05, max_iter=2000).fit(dn_o02[:, idx_dn], y_old).predict_proba(dn_n02[:, idx_dn])[:, 1]
t4_specs.append(("Top 200 genes L2 (C=0.05)", "Cross-fold DESeq2 + within-batch scaling", p_dn))

def qnorm02(X):
    order = np.argsort(X, axis=1); mp = np.sort(X, axis=1).mean(axis=0); out = np.empty_like(X)
    for i in range(len(X)): out[i, order[i]] = mp
    return out

qn_o02 = StandardScaler().fit_transform(qnorm02(lc_o))
qn_n02 = batch_z02(qnorm02(lc_n), b_u)
idx_qn = np.argsort(vec_p02(qn_o02, y_old))[:200]
p_qn = LogisticRegression(C=0.05, max_iter=2000).fit(qn_o02[:, idx_qn], y_old).predict_proba(qn_n02[:, idx_qn])[:, 1]
t4_specs.append(("Top 200 genes L2 (C=0.05)", "Cross-fold quantile + within-batch scaling", p_qn))

t4_rows = []
for mnm, sc_lbl, pr in t4_specs:
    ev = eval_shared(pr)
    t4_rows.append({"model": mnm, "scale_mode": sc_lbl, **ev})
df_t4 = pd.DataFrame(t4_rows)
df_t4.to_csv(TBL / "harmonized_extended_diagnostics.tsv", sep="\t", index=False)
print(df_t4.to_string(index=False))
print(f"NovaSeq n=31->42 vs NovaSeq subset prior (0.2488): {float(np.mean((p_nv-y_u)**2) - np.mean((ref_nv-y_u)**2)):+.4f} ({np.quantile(b_nv_sub,0.025):+.4f} to {np.quantile(b_nv_sub,0.975):+.4f})")
