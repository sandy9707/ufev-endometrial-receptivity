"""Module 1-4: Extended 37-gene sensitivity, Giacomini 2021 Table SIV cross-year validation,
whole-transcriptome leak-free modeling, Marzanati-style pre-CV leakage audit (real + 100 white-noise
Monte Carlo runs), and Estonia-derived external Winner's-Curse check for Healthy vs ART LH+7.
"""
import os, re, sys, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import pypdf

warnings.filterwarnings("ignore")

SEED = 20261130
import os
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("UFEV_RAW_DIR", REPO_ROOT / "data" / "raw"))
CURATED_DIR = Path(os.environ.get("UFEV_CURATED_DIR", REPO_ROOT / "data" / "curated"))
OUT_DIR = Path(os.environ.get("UFEV_OUT_DIR", REPO_ROOT / "outputs"))
if len(sys.argv) > 1:
    RAW_DIR = Path(sys.argv[1])
if len(sys.argv) > 2:
    OUT_DIR = Path(sys.argv[2])
TBL_DIR = OUT_DIR / "tables"
TBL_DIR.mkdir(parents=True, exist_ok=True)


def save(df, name):
    df.to_csv(TBL_DIR / f"{name}.tsv", sep="\t", index=False)


def wb_auc(y, s, b):
    num, den = 0.0, 0.0
    for bv in sorted(set(b)):
        ix = (b == bv)
        n1, n0 = int(y[ix].sum()), int((1 - y[ix]).sum())
        if n1 > 0 and n0 > 0:
            num += roc_auc_score(y[ix], s[ix]) * n1 * n0
            den += n1 * n0
    return num / den if den > 0 else np.nan


def fast_auc(y, s):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def batch_stratified_boot_ci(y, p, b, ref_p, seed=SEED, B=2000):
    rng = np.random.default_rng(seed)
    parts = [np.flatnonzero(b == bv) for bv in sorted(set(b))]
    aucs, dbs = np.empty(B), np.empty(B)
    for i in range(B):
        ix = np.concatenate([rng.choice(pt, len(pt), replace=True) for pt in parts])
        yi, pi = y[ix], p[ix]
        aucs[i] = fast_auc(yi, pi)
        dbs[i] = np.mean((pi - yi) ** 2) - np.mean((ref_p - yi) ** 2)
    aucs = aucs[np.isfinite(aucs)]
    return (
        float(np.quantile(aucs, 0.025)),
        float(np.quantile(aucs, 0.975)),
        float(np.quantile(dbs, 0.025)),
        float(np.quantile(dbs, 0.975)),
    )


def vec_ttest(X, y):
    g1, g0 = X[y == 1], X[y == 0]
    m1, m0 = g1.mean(0), g0.mean(0)
    s1, s0 = g1.var(0, ddof=1), g0.var(0, ddof=1)
    n1, n0 = len(g1), len(g0)
    se = np.sqrt(s1 / n1 + s0 / n0 + 1e-12)
    t = (m1 - m0) / se
    # Welch-Satterthwaite df
    num = (s1 / n1 + s0 / n0) ** 2
    den = (s1 / n1) ** 2 / max(n1 - 1, 1) + (s0 / n0) ** 2 / max(n0 - 1, 1) + 1e-12
    df = np.clip(num / den, 1.0, n1 + n0 - 2)
    p = 2.0 * stats.t.sf(np.abs(t), df=df)
    return m1 - m0, t, p


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok) == 0:
        return q
    order = ok[np.argsort(p[ok])]
    q[order] = np.minimum(1.0, np.minimum.accumulate((p[order] * len(ok) / np.arange(1, len(ok) + 1))[::-1])[::-1])
    return q


def deseq_median_ratio_log2(counts_df):
    arr = counts_df.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_arr = np.where(arr > 0, np.log(arr), np.nan)
    geo = np.nanmean(log_arr, axis=1, keepdims=True)
    sf = np.exp(np.nanmedian(log_arr - geo, axis=0))
    return np.log2(arr / sf[None, :] + 1.0).T, sf


def quantile_norm_rows(X):
    order = np.argsort(X, axis=1)
    mean_prof = np.sort(X, axis=1).mean(axis=0)
    out = np.empty_like(X)
    for i in range(X.shape[0]):
        out[i, order[i]] = mean_prof
    return out


def fast_pca_fit_transform_pair(M_tr, M_va, n_comp=4):
    """Exact PCA via N x N Gram eigendecomposition (fast when N << K)."""
    mu = M_tr.mean(0, keepdims=True)
    Xtr = M_tr - mu
    Xva = M_va - mu
    N, K = Xtr.shape
    nc = min(n_comp, N - 1, K)
    if nc <= 0:
        return np.zeros((N, 1)), np.zeros((len(Xva), 1))
    if N <= K:
        G = Xtr @ Xtr.T
        eigvals, U = np.linalg.eigh(G)
        idx = np.argsort(eigvals)[::-1][:nc]
        s = np.sqrt(np.maximum(eigvals[idx], 1e-12))
        U_k = U[:, idx]
        Z_tr = U_k * s[None, :]
        # V_k = Xtr.T @ U_k / s; Z_va = Xva @ V_k = (Xva @ Xtr.T) @ U_k / s
        Z_va = (Xva @ Xtr.T) @ U_k / s[None, :]
    else:
        U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
        Z_tr = U[:, :nc] * s[:nc][None, :]
        Z_va = Xva @ Vt[:nc].T
    # Standardize PCs by training sd
    sd = Z_tr.std(0, keepdims=True) + 1e-8
    return Z_tr / sd, Z_va / sd


def wgcna_like_4me_fit_transform(M_tr, M_va):
    """Mimic Marzanati 2025 WGCNA structure: cluster correlated genes into 3 signed modules
    + 1 unassigned 'grey' low-connectivity module, return 4 module eigengenes (PC1 of each)."""
    mu = M_tr.mean(0, keepdims=True)
    sd = M_tr.std(0, keepdims=True) + 1e-8
    Xtr = (M_tr - mu) / sd
    Xva = (M_va - mu) / sd
    K = Xtr.shape[1]
    if K < 8:
        return fast_pca_fit_transform_pair(Xtr, Xva, n_comp=min(4, K))
    # Compute gene-gene correlation matrix (K x K, K ~ 600-1300)
    C = (Xtr.T @ Xtr) / max(len(Xtr) - 1, 1)
    C = np.clip(C, -1.0, 1.0)
    np.fill_diagonal(C, 0.0)
    # Connectivity = mean |r|^2; bottom 50% connectivity assigned to "grey" unassigned module
    conn = (C ** 2).mean(axis=1)
    thr = np.median(conn)
    grey_idx = np.where(conn <= thr)[0]
    core_idx = np.where(conn > thr)[0]
    groups = []
    if len(core_idx) >= 6:
        C_core = C[np.ix_(core_idx, core_idx)]
        np.fill_diagonal(C_core, 1.0)
        dist = np.clip(1.0 - np.abs(C_core), 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method="average")
        labels = fcluster(Z, t=3, criterion="maxclust")
        for lab in sorted(set(labels)):
            groups.append(core_idx[labels == lab])
    else:
        groups.append(core_idx)
    if len(grey_idx) >= 1:
        groups.append(grey_idx)
    tr_cols, va_cols = [], []
    for gidx in groups:
        if len(gidx) == 0:
            continue
        zt, zv = fast_pca_fit_transform_pair(Xtr[:, gidx], Xva[:, gidx], n_comp=1)
        tr_cols.append(zt[:, 0])
        va_cols.append(zv[:, 0])
    return np.column_stack(tr_cols), np.column_stack(va_cols)


def fit_univariate_frozen(xo, yo, xn, yn, b_new, cohort_z=False):
    mu, sd = xo.mean(), xo.std(ddof=1)
    zo = ((xo - mu) / sd)[:, None]
    if cohort_z:
        zn = ((xn - xn.mean()) / xn.std(ddof=1))[:, None]
    else:
        zn = ((xn - mu) / sd)[:, None]
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(zo, yo)
    p_hat = clf.predict_proba(zn)[:, 1]
    ref_p = yo.mean()
    auc_v = roc_auc_score(yn, p_hat)
    wba_v = wb_auc(yn, p_hat, b_new)
    br = brier_score_loss(yn, p_hat)
    db = br - brier_score_loss(yn, np.full_like(p_hat, ref_p))
    alo, ahi, dlo, dhi = batch_stratified_boot_ci(yn, p_hat, b_new, ref_p, seed=SEED)
    return auc_v, alo, ahi, wba_v, br, db, dlo, dhi


print("Loading raw matrices and metadata...")
c_old_raw = pd.read_csv(RAW_DIR / "GSE297368_AllCounts_GSE158958.txt.gz", sep="\t", index_col=0)
c_new_raw = pd.read_csv(RAW_DIR / "GSE297368_Counts.txt.gz", sep="\t", index_col=0)
c_exp2_raw = pd.read_csv(RAW_DIR / "GSE158958_counts_exp2.txt.gz", sep="\t", index_col=0)
c_ext_raw = pd.read_csv(RAW_DIR / "rsem.merged.gene_counts_deconvo.tsv", sep="\t", index_col=0).drop(columns=["transcript_id(s)"])
hgnc = pd.read_csv(RAW_DIR / "hgnc_complete_set.txt", sep="\t", keep_default_na=False)
hgnc = hgnc.loc[hgnc.status == "Approved"]

clin = pd.read_csv(CURATED_DIR / "tables/clinical.tsv", sep="\t")
sig = pd.read_csv(CURATED_DIR / "tables/signature_mapping.tsv", sep="\t")
elig = pd.read_csv(CURATED_DIR / "tables/clinical_eligibility.tsv", sep="\t")
samples_df = pd.read_csv(CURATED_DIR / "tables/samples.tsv", sep="\t")
dev_X_rank = pd.read_csv(CURATED_DIR / "panel_validation/inputs/derivation_X.tsv", sep="\t", index_col="sample")
test_X_rank = pd.read_csv(CURATED_DIR / "panel_validation/inputs/test_X.tsv", sep="\t", index_col="sample")

# Parse instrument from GSE158958_samples.soft
soft_txt = (CURATED_DIR / "metadata/GSE158958_samples.soft").read_text()
gsm_inst = {}
for blk in soft_txt.split("^SAMPLE = ")[1:]:
    ls = blk.splitlines()
    g = ls[0].strip()
    for l in ls:
        if l.startswith("!Sample_instrument_model = "):
            gsm_inst[g] = l.split(" = ", 1)[1].strip()

dev_meta = clin[clin.cohort == "derivation"].set_index("sample")
test_meta = clin[clin.cohort == "test"].set_index("sample")
common = c_old_raw.index.intersection(c_new_raw.index)
c_old = c_old_raw.loc[common, dev_meta.index]
c_new = c_new_raw.loc[common, test_meta.index]
y_old = dev_meta["y"].to_numpy(int)
y_new = test_meta["y"].to_numpy(int)
b_new = test_meta["batch"].astype(int).to_numpy()
ref_p = y_old.mean()
b0_test = float(np.mean((ref_p - y_new) ** 2))
is_nova_dev = np.array([gsm_inst[g] == "Illumina NovaSeq 6000" for g in dev_meta.index])

cpm_old = c_old.div(c_old.sum(axis=0), axis=1) * 1e6
cpm_new = c_new.div(c_new.sum(axis=0), axis=1) * 1e6
l_old_all = np.log2(cpm_old + 1.0)
l_new_all = np.log2(cpm_new + 1.0)

# ==============================================================================
# MODULE 1: 37-GENE SCALE, PLATFORM, NON-MONOTONIC SENSITIVITY & MOESM3 CHECK
# ==============================================================================
print("Running Module 1: 37-gene scale/platform/non-monotonic sensitivity...")
keep37 = sig[sig.measurable].copy()
g37 = list(keep37["current_symbol"])
up37 = list(keep37.loc[keep37.direction == "+", "current_symbol"])
dn37 = list(keep37.loc[keep37.direction == "-", "current_symbol"])
assert all(g in cpm_old.index for g in g37)

m1_rows = []
# 1a. Fixed score on log2(CPM+1)
s37_lc_o = (l_old_all.loc[up37].mean(axis=0) - l_old_all.loc[dn37].mean(axis=0)).to_numpy()
s37_lc_n = (l_new_all.loc[up37].mean(axis=0) - l_new_all.loc[dn37].mean(axis=0)).to_numpy()
res = fit_univariate_frozen(s37_lc_o, y_old, s37_lc_n, y_new, b_new, cohort_z=False)
m1_rows.append(["37-gene fixed-direction score (log2(CPM+1), development-set standardization)", roc_auc_score(y_old, s37_lc_o), *res])

res_cz = fit_univariate_frozen(s37_lc_o, y_old, s37_lc_n, y_new, b_new, cohort_z=True)
m1_rows.append(["37-gene fixed-direction score (log2(CPM+1), unsupervised cohort Z-score)", roc_auc_score(y_old, s37_lc_o), *res_cz])

# 1b. 37-gene Ridge on log2(CPM+1): DevScaler, CohortZ, BatchZ
X37_o = l_old_all.loc[g37].T.to_numpy()
X37_n = l_new_all.loc[g37].T.to_numpy()
X37_nbz = X37_n.copy()
for bv in [1, 2, 3]:
    ix = (b_new == bv)
    X37_nbz[ix] = StandardScaler().fit_transform(X37_nbz[ix])

for label, trX, teX in [
    ("37-gene Ridge(C=0.1) (log2(CPM+1), DevScaler)", StandardScaler().fit_transform(X37_o), StandardScaler().fit(X37_o).transform(X37_n)),
    ("37-gene Ridge(C=0.1) (log2(CPM+1), unsupervised CohortZ)", StandardScaler().fit_transform(X37_o), StandardScaler().fit_transform(X37_n)),
    ("37-gene Ridge(C=0.1) (log2(CPM+1), unsupervised BatchZ)", StandardScaler().fit_transform(X37_o), X37_nbz),
]:
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(trX, y_old)
    p_te = clf.predict_proba(teX)[:, 1]
    br = brier_score_loss(y_new, p_te)
    alo, ahi, dlo, dhi = batch_stratified_boot_ci(y_new, p_te, b_new, ref_p, seed=SEED)
    m1_rows.append([label, roc_auc_score(y_old, clf.predict_proba(trX)[:, 1]), roc_auc_score(y_new, p_te), alo, ahi, wb_auc(y_new, p_te, b_new), br, br - b0_test, dlo, dhi])

# 1c. Homogeneous NovaSeq-only dev (n=31) -> test (n=42)
X37r_o = dev_X_rank.loc[dev_meta.index, g37].to_numpy()
X37r_n = test_X_rank.loc[test_meta.index, g37].to_numpy()
for Cval in [0.01, 0.1, 1.0]:
    sc = StandardScaler().fit(X37r_o[is_nova_dev])
    clf = LogisticRegression(C=Cval, max_iter=2000).fit(sc.transform(X37r_o[is_nova_dev]), y_old[is_nova_dev])
    p_te = clf.predict_proba(sc.transform(X37r_n))[:, 1]
    br = brier_score_loss(y_new, p_te)
    ref_nv = y_old[is_nova_dev].mean()
    alo, ahi, dlo, dhi = batch_stratified_boot_ci(y_new, p_te, b_new, ref_nv, seed=SEED)
    m1_rows.append([f"Same-platform NovaSeq development (n=31)->extension (n=42): 37-gene rank Ridge(C={Cval})", roc_auc_score(y_old[is_nova_dev], clf.predict_proba(sc.transform(X37r_o[is_nova_dev]))[:, 1]),
                    roc_auc_score(y_new, p_te), alo, ahi, wb_auc(y_new, p_te, b_new), br, br - float(np.mean((ref_nv - y_new)**2)), dlo, dhi])

# 1d. Non-monotonic U-shaped ("optimal window") models using frozen Rank score
sc_dev = dev_meta["score"].to_numpy()
sc_test = test_meta["score"].to_numpy()
hlh7_mean = float(samples_df.loc[(samples_df.source == "italy") & (samples_df.phase == "LH7"), "score"].mean())
dev_med = float(np.median(sc_dev))
for label, center in [
    ("Non-monotonic optimal window (-|score - development median|)", dev_med),
    ("Non-monotonic optimal window (-|score - healthy LH+7 mean|)", hlh7_mean),
]:
    uo = -np.abs(sc_dev - center)
    un = -np.abs(sc_test - center)
    res_u = fit_univariate_frozen(uo, y_old, un, y_new, b_new, cohort_z=False)
    m1_rows.append([label, roc_auc_score(y_old, uo), *res_u])

df_m1 = pd.DataFrame(m1_rows, columns=["analysis", "dev_auc", "test_auc", "test_auc_lo", "test_auc_hi", "within_batch_auc", "test_brier", "delta_brier", "delta_brier_lo", "delta_brier_hi"])
save(df_m1, "sig37_scale_nonlinear_sensitivity")

# Pooled 84 single-gene check + Marzanati MOESM3 cross-check
all_37_rank = pd.concat([dev_X_rank.loc[dev_meta.index, g37], test_X_rank.loc[test_meta.index, g37]])
all_y84 = np.concatenate([y_old, y_new])
dge_m = pd.read_excel(CURATED_DIR / "supplements/41598_2025_19633_MOESM3_ESM.xlsx")
dge_m_idx = dge_m.set_index("GeneID")
sg37_rows = []
for g in g37:
    v = all_37_rank[g].to_numpy()
    p_mwu = stats.mannwhitneyu(v[all_y84 == 1], v[all_y84 == 0]).pvalue
    auc84 = roc_auc_score(all_y84, v)
    m_p = float(dge_m_idx.loc[g, "pvalue"]) if g in dge_m_idx.index else np.nan
    m_padj = float(dge_m_idx.loc[g, "padj"]) if g in dge_m_idx.index else np.nan
    m_lfc = float(dge_m_idx.loc[g, "log2FoldChange"]) if g in dge_m_idx.index else np.nan
    sg37_rows.append([g, auc84, p_mwu, m_lfc, m_p, m_padj])
df_sg37 = pd.DataFrame(sg37_rows, columns=["gene", "pooled84_rank_auc", "pooled84_mwu_p", "marzanati_log2FC", "marzanati_pvalue", "marzanati_padj"])
df_sg37["pooled84_BH_FDR"] = bh_fdr(df_sg37["pooled84_mwu_p"])
save(df_sg37.sort_values("pooled84_mwu_p"), "sig37_pooled84_and_marzanati_check")

# ==============================================================================
# MODULE 2: GIACOMINI 2021 TABLE SIV (161 PREGNANCY DEGs) ZERO-LEAKAGE CHECK
# ==============================================================================
print("Running Module 2: Giacomini 2021 Table SIV cross-year validation...")
s4_pdf = CURATED_DIR / "supplements/deab123_supplementary_table_s4.pdf"
r_s4 = pypdf.PdfReader(str(s4_pdf))
txt_s4 = "\n".join(page.extract_text() for page in r_s4.pages)
pat_s4 = re.compile(r"^([A-Za-z0-9._-]+)\s+(?:/C0\s*|-|−)?(\d+\.\d+)\s+(\d+\.\d+E[+-]\d+)\s+(\d+\.\d+E[+-]\d+)")
s4_rows = []
for line in txt_s4.splitlines():
    s = line.strip()
    m = pat_s4.match(s)
    if m:
        tok1 = s.split()[1]
        neg = ("/C0" in tok1 or tok1.startswith("-") or tok1.startswith("−"))
        lfc = -float(m.group(2)) if neg else float(m.group(2))
        gene = m.group(1)
        s4_rows.append([gene, lfc, "+" if lfc > 0 else "-", float(m.group(3)), float(m.group(4)), gene in common])
df_s4 = pd.DataFrame(s4_rows, columns=["gene", "published_log2FC", "direction", "published_pvalue", "published_padj", "in_clinical_matrices"])
assert len(df_s4) == 161 and (df_s4.direction == "+").sum() == 97 and (df_s4.direction == "-").sum() == 64
save(df_s4, "giacomini2021_tableS4_parsed")

# Compute rank matrices across all 54,381 common rows
rk_old_54k = c_old.rank(axis=0, pct=True, method="average")
rk_new_54k = c_new.rank(axis=0, pct=True, method="average")

# BatchZ log2(CPM+1) for test
l_new_bz_df = l_new_all.T.copy()
for bv in [1, 2, 3]:
    ix = (b_new == bv)
    l_new_bz_df.iloc[ix] = StandardScaler().fit_transform(l_new_bz_df.iloc[ix])
l_old_z_df = pd.DataFrame(StandardScaler().fit_transform(l_old_all.T), index=l_old_all.columns, columns=l_old_all.index)

g_s4_map = df_s4[df_s4.in_clinical_matrices]
g_s4_up = list(g_s4_map.loc[g_s4_map.direction == "+", "gene"])
g_s4_dn = list(g_s4_map.loc[g_s4_map.direction == "-", "gene"])
g_fdr8 = g_s4_map[g_s4_map.published_padj < 0.05]
g_fdr8_up = list(g_fdr8.loc[g_fdr8.direction == "+", "gene"])
g_fdr8_dn = list(g_fdr8.loc[g_fdr8.direction == "-", "gene"])

m2_rows = []
for set_name, ulist, dlist in [
    (f"Giacomini 2021 Table SIV full set ({len(g_s4_up)} up / {len(g_s4_dn)} down, {len(g_s4_map)}/161 mapped)", g_s4_up, g_s4_dn),
    (f"Giacomini 2021 Table SIV FDR<0.05 subset ({len(g_fdr8_up)} up / {len(g_fdr8_dn)} down, {len(g_fdr8)}/8)", g_fdr8_up, g_fdr8_dn),
]:
    for scale_name, so, sn, cz_flag in [
        ("log2(CPM+1)", (l_old_all.loc[ulist].mean(axis=0) - l_old_all.loc[dlist].mean(axis=0)).to_numpy(),
         (l_new_all.loc[ulist].mean(axis=0) - l_new_all.loc[dlist].mean(axis=0)).to_numpy(), False),
        ("SampleRank (all 54,381 transcripts)", (rk_old_54k.loc[ulist].mean(axis=0) - rk_old_54k.loc[dlist].mean(axis=0)).to_numpy(),
         (rk_new_54k.loc[ulist].mean(axis=0) - rk_new_54k.loc[dlist].mean(axis=0)).to_numpy(), False),
        ("Unsupervised BatchZ log2(CPM+1)", (l_old_z_df[ulist].mean(axis=1) - l_old_z_df[dlist].mean(axis=1)).to_numpy(),
         (l_new_bz_df[ulist].mean(axis=1) - l_new_bz_df[dlist].mean(axis=1)).to_numpy(), False),
    ]:
        res_s4 = fit_univariate_frozen(so, y_old, sn, y_new, b_new, cohort_z=cz_flag)
        p_mwu_te = stats.mannwhitneyu(sn[y_new == 1], sn[y_new == 0]).pvalue
        m2_rows.append([set_name, scale_name, len(ulist), len(dlist), roc_auc_score(y_old, so), *res_s4, p_mwu_te])

df_m2 = pd.DataFrame(m2_rows, columns=["signature", "scale", "n_up", "n_down", "dev_auc", "test_auc", "test_auc_lo", "test_auc_hi", "within_batch_auc", "test_brier", "delta_brier", "delta_brier_lo", "delta_brier_hi", "test_mwu_p"])
save(df_m2, "giacomini2021_tableS4_validation")

# Per-gene transparent diagnostic for the 8 FDR<0.05 genes (no post-hoc selection)
fdr8_diag = []
for row in g_fdr8.itertuples():
    g = row.gene
    d = 1.0 if row.direction == "+" else -1.0
    vo = l_old_all.loc[g].to_numpy() * d
    vn = l_new_all.loc[g].to_numpy() * d
    res_g = fit_univariate_frozen(vo, y_old, vn, y_new, b_new, cohort_z=False)
    a_next = roc_auc_score(y_old[~is_nova_dev], vo[~is_nova_dev])
    a_nova = roc_auc_score(y_old[is_nova_dev], vo[is_nova_dev])
    baucs = [roc_auc_score(y_new[b_new == bv], vn[b_new == bv]) for bv in [1, 2, 3]]
    fdr8_diag.append([g, row.direction, row.published_log2FC, row.published_padj, roc_auc_score(y_old, vo), a_next, a_nova, *res_g[:4], *baucs, res_g[5], res_g[6], res_g[7]])
save(pd.DataFrame(fdr8_diag, columns=["gene", "dir", "pub_lfc", "pub_padj", "dev_auc", "dev_nextseq_auc", "dev_novaseq_auc", "test_auc", "test_auc_lo", "test_auc_hi", "wb_auc", "b1_auc", "b2_auc", "b3_auc", "delta_brier", "db_lo", "db_hi"]), "giacomini2021_fdr8_diagnostic")

# ==============================================================================
# MODULE 3: WHOLE-TRANSCRIPTOME LEAK-FREE MODELING & GLOBAL COMPOSITION DIAG
# ==============================================================================
print("Running Module 3: Whole-transcriptome leak-free Dev->Test and 5x5 CV...")
# Filter strictly on Dev (>=1 CPM in >=19 of 42 dev samples, i.e., >=45%)
exp_dev_mask = (cpm_old >= 1.0).sum(axis=1) >= 19
dev_genes = cpm_old.index[exp_dev_mask]
print(f"  Dev-only expressed genes (>=1 CPM in >=19/42): {len(dev_genes)}")

# Prepare 4 scales for Dev->Test (strictly using dev_genes)
lc_o = np.log2(cpm_old.loc[dev_genes] + 1.0).T.to_numpy()
lc_n = np.log2(cpm_new.loc[dev_genes] + 1.0).T.to_numpy()
dn_o, sf_o = deseq_median_ratio_log2(c_old.loc[dev_genes])
dn_n, sf_n = deseq_median_ratio_log2(c_new.loc[dev_genes])
qn_o = quantile_norm_rows(lc_o)
qn_n = quantile_norm_rows(lc_n)
sr_o = np.apply_along_axis(stats.rankdata, 1, lc_o) / lc_o.shape[1]
sr_n = np.apply_along_axis(stats.rankdata, 1, lc_n) / lc_n.shape[1]

def batch_z_test(M_te, b_arr):
    out = M_te.copy()
    for bv in sorted(set(b_arr)):
        ix = (b_arr == bv)
        out[ix] = StandardScaler().fit_transform(out[ix])
    return out

wt_rows = []
modes = [
    ("log2(CPM+1) | DevScaler", StandardScaler().fit_transform(lc_o), StandardScaler().fit(lc_o).transform(lc_n)),
    ("log2(CPM+1) | Unsupervised CohortZ", StandardScaler().fit_transform(lc_o), StandardScaler().fit_transform(lc_n)),
    ("log2(CPM+1) | Unsupervised BatchZ", StandardScaler().fit_transform(lc_o), batch_z_test(lc_n, b_new)),
    ("DESeq2 median-of-ratios | Unsupervised BatchZ", StandardScaler().fit_transform(dn_o), batch_z_test(dn_n, b_new)),
    ("Quantile normalization | Unsupervised BatchZ", StandardScaler().fit_transform(qn_o), batch_z_test(qn_n, b_new)),
    ("Within-sample percentile rank (SampleRank) | DevScaler", StandardScaler().fit_transform(sr_o), StandardScaler().fit(sr_o).transform(sr_n)),
]

for mname, M0, M1 in modes:
    _, t0, p0 = vec_ttest(M0, y_old)
    # All-gene Ridge C=0.01
    clf_all = LogisticRegression(C=0.01, max_iter=2000).fit(M0, y_old)
    p_all = clf_all.predict_proba(M1)[:, 1]
    br = brier_score_loss(y_new, p_all)
    alo, ahi, dlo, dhi = batch_stratified_boot_ci(y_new, p_all, b_new, ref_p, seed=SEED)
    wt_rows.append(["Dev42→Test42", mname, f"All expressed genes Ridge(C=0.01, G={M0.shape[1]})", roc_auc_score(y_new, p_all), alo, ahi, wb_auc(y_new, p_all, b_new), br, br - b0_test, dlo, dhi])
    for K in [50, 200, 500, 1000]:
        idx = np.argsort(p0)[:K]
        clf = LogisticRegression(C=0.05, max_iter=2000).fit(M0[:, idx], y_old)
        p_k = clf.predict_proba(M1[:, idx])[:, 1]
        br = brier_score_loss(y_new, p_k)
        alo, ahi, dlo, dhi = batch_stratified_boot_ci(y_new, p_k, b_new, ref_p, seed=SEED)
        wt_rows.append(["Dev42→Test42", mname, f"Development-selected Top-{K} Ridge(C=0.05)", roc_auc_score(y_new, p_k), alo, ahi, wb_auc(y_new, p_k, b_new), br, br - b0_test, dlo, dhi])
        # Signed PC1 eigengene (univariate frozen model)
        z0, z1 = fast_pca_fit_transform_pair(M0[:, idx], M1[:, idx], n_comp=1)
        s0_pc, s1_pc = z0[:, 0], z1[:, 0]
        if roc_auc_score(y_old, s0_pc) < 0.5:
            s0_pc, s1_pc = -s0_pc, -s1_pc
        res_pc = fit_univariate_frozen(s0_pc, y_old, s1_pc, y_new, b_new, cohort_z=False)
        wt_rows.append(["Dev42→Test42", mname, f"Development-selected Top-{K} PC1 eigengene", *res_pc])

# Pooled 84 strict leak-free 5x5-fold CV (gene filtering + scaling + top-K strictly inside each training fold!)
cpm_all_54k = pd.concat([cpm_old, cpm_new], axis=1)
c_all_54k = pd.concat([c_old, c_new], axis=1)
batch4 = np.array([0] * 42 + list(b_new))  # 0=dev, 1,2,3=test batches
y_all = np.concatenate([y_old, y_new])

k_list_cv = [50, 200, 500, 1000, -1]
for cv_scale in ["BatchZ log2(CPM+1)", "BatchZ QNorm", "SampleRank"]:
    rep_aucs = {k: [] for k in k_list_cv}
    rep_briers = {k: [] for k in k_list_cv}
    rep_dbs = {k: [] for k in k_list_cv}
    for rep in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        oof_p = {k: np.zeros(len(y_all)) for k in k_list_cv}
        oof_ref = np.zeros(len(y_all))
        for tr, va in skf.split(np.zeros((len(y_all), 1)), y_all):
            thr_n = int(np.ceil(0.45 * len(tr)))
            g_mask = (cpm_all_54k.iloc[:, tr] >= 1.0).sum(axis=1).to_numpy() >= thr_n
            M_lc = np.log2(cpm_all_54k.iloc[g_mask].to_numpy().T + 1.0)
            if cv_scale == "BatchZ log2(CPM+1)":
                M_proc = np.zeros_like(M_lc)
                for bv in [0, 1, 2, 3]:
                    ix_tr = tr[batch4[tr] == bv]
                    ix_all = np.where(batch4 == bv)[0]
                    mu_b = M_lc[ix_tr].mean(0, keepdims=True)
                    sd_b = M_lc[ix_tr].std(0, keepdims=True) + 1e-8
                    M_proc[ix_all] = (M_lc[ix_all] - mu_b) / sd_b
            elif cv_scale == "BatchZ QNorm":
                sorted_tr = np.sort(M_lc[tr], axis=1).mean(axis=0)
                M_q = np.empty_like(M_lc)
                for i_row in range(len(M_lc)):
                    M_q[i_row, np.argsort(M_lc[i_row])] = sorted_tr
                M_proc = np.zeros_like(M_q)
                for bv in [0, 1, 2, 3]:
                    ix_tr = tr[batch4[tr] == bv]
                    ix_all = np.where(batch4 == bv)[0]
                    mu_b = M_q[ix_tr].mean(0, keepdims=True)
                    sd_b = M_q[ix_tr].std(0, keepdims=True) + 1e-8
                    M_proc[ix_all] = (M_q[ix_all] - mu_b) / sd_b
            else:
                M_sr = np.apply_along_axis(stats.rankdata, 1, M_lc) / M_lc.shape[1]
                sc_sr = StandardScaler().fit(M_sr[tr])
                M_proc = sc_sr.transform(M_sr)
            _, _, p_tr = vec_ttest(M_proc[tr], y_all[tr])
            ord_p = np.argsort(p_tr)
            oof_ref[va] = y_all[tr].mean()
            for K in k_list_cv:
                idx_g = np.arange(M_proc.shape[1]) if K == -1 else ord_p[:K]
                clf = LogisticRegression(C=0.01, max_iter=1000).fit(M_proc[tr][:, idx_g], y_all[tr])
                oof_p[K][va] = clf.predict_proba(M_proc[va][:, idx_g])[:, 1]
        for K in k_list_cv:
            rep_aucs[K].append(fast_auc(y_all, oof_p[K]))
            br = float(np.mean((oof_p[K] - y_all) ** 2))
            rep_briers[K].append(br)
            rep_dbs[K].append(br - float(np.mean((oof_ref - y_all) ** 2)))
    for K in k_list_cv:
        k_lbl = "All expressed genes" if K == -1 else f"In-fold Top-{K}"
        wt_rows.append(["Pooled 84 libraries strict 5x5-fold CV", cv_scale, f"{k_lbl} Ridge(C=0.01)", float(np.mean(rep_aucs[K])), float(np.min(rep_aucs[K])), float(np.max(rep_aucs[K])), np.nan, float(np.mean(rep_briers[K])), float(np.mean(rep_dbs[K])), float(np.min(rep_dbs[K])), float(np.max(rep_dbs[K]))])

df_wt = pd.DataFrame(wt_rows, columns=["evaluation", "normalization", "model", "auc", "auc_lo_or_min", "auc_hi_or_max", "within_batch_auc", "brier", "delta_brier", "db_lo_or_min", "db_hi_or_max"])
save(df_wt, "whole_transcriptome_leakfree")

# Global composition & directional skew diagnostic (using Marzanati-like 13,621 common expressed set for exact comparability)
exp_all84_mask = (cpm_all_54k >= 1.0).sum(axis=1) >= 37
g_exp84 = cpm_all_54k.index[exp_all84_mask]
X0_84 = np.log2(cpm_old.loc[g_exp84] + 1.0).T.to_numpy()
X1_84 = np.log2(cpm_new.loc[g_exp84] + 1.0).T.to_numpy()
X1_84_bz = batch_z_test(X1_84, b_new)
Q0_84 = quantile_norm_rows(X0_84)
Q1_84_bz = batch_z_test(quantile_norm_rows(X1_84), b_new)
D0_84, _ = deseq_median_ratio_log2(c_old.loc[g_exp84])
D1_84, _ = deseq_median_ratio_log2(c_new.loc[g_exp84])
D1_84_bz = batch_z_test(D1_84, b_new)

skew_rows = []
for sc_lbl, A0, A1 in [
    ("log2(CPM+1) uncentered", X0_84, X1_84),
    ("log2(CPM+1) extension-batch centered", X0_84, X1_84_bz),
    ("DESeq2 median-of-ratios (extension-batch centered)", D0_84, D1_84_bz),
    ("Quantile normalization (extension-batch centered)", Q0_84, Q1_84_bz),
]:
    lfc0, t0, p0 = vec_ttest(A0, y_old)
    lfc1, t1, p1 = vec_ttest(A1, y_new)
    rho_t = float(stats.spearmanr(t0, t1).statistic)
    rho_lfc = float(stats.spearmanr(lfc0, lfc1).statistic)
    both = (p0 < 0.05) & (p1 < 0.05)
    both_same = both & (np.sign(t0) == np.sign(t1))
    skew_rows.append([
        sc_lbl, len(g_exp84), rho_t, rho_lfc,
        int((p0 < 0.05).sum()), float((t0[p0 < 0.05] > 0).mean()) if (p0 < 0.05).any() else np.nan,
        int((p1 < 0.05).sum()), float((t1[p1 < 0.05] > 0).mean()) if (p1 < 0.05).any() else np.nan,
        int(both.sum()), int(both_same.sum()), int(both.sum() - both_same.sum())
    ])
save(pd.DataFrame(skew_rows, columns=["scale", "n_genes", "spearman_t_dev_vs_test", "spearman_lfc_dev_vs_test", "dev_p05_n", "dev_p05_frac_up", "test_p05_n", "test_p05_frac_up", "both_p05_n", "both_same_sign", "both_opp_sign"]), "genome_wide_consistency_and_skew")

# Save per-gene t-stats for Figure 4A scatter
_, t0_lc, p0_lc = vec_ttest(X0_84, y_old)
_, t1_lc, p1_lc = vec_ttest(X1_84_bz, y_new)
_, t0_qn, _ = vec_ttest(Q0_84, y_old)
_, t1_qn, _ = vec_ttest(Q1_84_bz, y_new)
save(pd.DataFrame({"gene": g_exp84, "t_dev_logCPM": t0_lc, "t_test_bc_logCPM": t1_lc, "t_dev_qnorm": t0_qn, "t_test_bc_qnorm": t1_qn, "is_sig37": g_exp84.isin(g37)}), "genome_wide_tstats_for_plot")

# Global composition metrics table
def calc_global_metrics(cdf, cpm_df):
    tot = cdf.sum(axis=0)
    p = cdf.div(tot, axis=1)
    det = (cdf > 0).sum(axis=0)
    det1 = (cpm_df >= 1.0).sum(axis=0)
    top100 = p.apply(lambda col: col.nlargest(100).sum(), axis=0)
    ent = p.apply(lambda col: -np.sum(col[col > 0] * np.log2(col[col > 0])), axis=0)
    mt = p.loc[cdf.index.str.startswith("MT-")].sum(axis=0)
    ribo = p.loc[cdf.index.str.match(r"^RP[SL]\d")].sum(axis=0)
    return pd.DataFrame({"lib_size": tot, "detected_genes": det, "det_cpm1": det1, "ribo_frac": ribo, "mt_frac": mt, "top100_frac": top100, "entropy": ent})

gm_o = calc_global_metrics(c_old, cpm_old)
gm_n = calc_global_metrics(c_new, cpm_new)
gc_rows = []
for col in gm_o.columns:
    xo, xn = gm_o[col].to_numpy(float), gm_n[col].to_numpy(float)
    a0 = roc_auc_score(y_old, xo)
    p0 = stats.mannwhitneyu(xo[y_old == 1], xo[y_old == 0]).pvalue
    a1 = roc_auc_score(y_new, xn)
    p1 = stats.mannwhitneyu(xn[y_new == 1], xn[y_new == 0]).pvalue
    # Univariate frozen logistic model
    res_raw = fit_univariate_frozen(xo, y_old, xn, y_new, b_new, cohort_z=False)
    res_cz = fit_univariate_frozen(xo, y_old, xn, y_new, b_new, cohort_z=True)
    # Note: fit_univariate_frozen may flip sign if dev slope < 0, so report raw direction AUCs + frozen ΔBrier
    gc_rows.append([col, a0, p0, a1, p1, wb_auc(y_new, xn, b_new), res_raw[5], res_raw[6], res_raw[7], res_cz[5], res_cz[6], res_cz[7]])
save(pd.DataFrame(gc_rows, columns=["metric", "dev_auc", "dev_mwu_p", "test_auc", "test_mwu_p", "test_wb_auc", "frozen_raw_delta_brier", "raw_db_lo", "raw_db_hi", "frozen_cohz_delta_brier", "cohz_db_lo", "cohz_db_hi"]), "global_composition_diagnostic")

# ==============================================================================
# MODULE 4: PRE-CV SCREENING LEAKAGE AUDIT (REAL DATA + 100 NOISE MONTE CARLO)
# ==============================================================================
print("Running Module 4: Pre-CV leakage audit (Real 84 + 100 Gaussian white-noise runs)...")

def eval_cv_pipeline(X_mat, y_vec, mode="leaky", feat_type="pca4", cv_type="loo", seed=SEED):
    N = len(y_vec)
    oof_p = np.zeros(N)
    oof_ref = np.zeros(N)
    if mode == "leaky":
        _, _, p_all = vec_ttest(X_mat, y_vec)
        sel = np.where(p_all < 0.05)[0]
        if len(sel) < 4:
            sel = np.argsort(p_all)[:max(4, len(sel))]
        if feat_type == "pca4":
            Z_all, _ = fast_pca_fit_transform_pair(X_mat[:, sel], X_mat[:1, sel], n_comp=4)
        else:
            Z_all, _ = wgcna_like_4me_fit_transform(X_mat[:, sel], X_mat[:1, sel])
        if cv_type == "loo":
            for i in range(N):
                tr = np.arange(N) != i
                clf = LogisticRegression(C=1.0, max_iter=1000).fit(Z_all[tr], y_vec[tr])
                oof_p[i] = clf.predict_proba(Z_all[i:i + 1])[0, 1]
                oof_ref[i] = y_vec[tr].mean()
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for tr, va in skf.split(Z_all, y_vec):
                clf = LogisticRegression(C=1.0, max_iter=1000).fit(Z_all[tr], y_vec[tr])
                oof_p[va] = clf.predict_proba(Z_all[va])[:, 1]
                oof_ref[va] = y_vec[tr].mean()
        n_sel = len(sel)
    else:
        n_sels = []
        if cv_type == "loo":
            splits = [(np.arange(N) != i, np.array([i])) for i in range(N)]
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            splits = list(skf.split(np.zeros((N, 1)), y_vec))
        for tr, va in splits:
            _, _, p_tr = vec_ttest(X_mat[tr], y_vec[tr])
            sel = np.where(p_tr < 0.05)[0]
            if len(sel) < 4:
                sel = np.argsort(p_tr)[:4]
            n_sels.append(len(sel))
            if feat_type == "pca4":
                Z_tr, Z_va = fast_pca_fit_transform_pair(X_mat[tr][:, sel], X_mat[va][:, sel], n_comp=4)
            else:
                Z_tr, Z_va = wgcna_like_4me_fit_transform(X_mat[tr][:, sel], X_mat[va][:, sel])
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(Z_tr, y_vec[tr])
            oof_p[va] = clf.predict_proba(Z_va)[:, 1]
            oof_ref[va] = y_vec[tr].mean()
        n_sel = float(np.mean(n_sels))
    auc_v = float(roc_auc_score(y_vec, oof_p))
    acc_v = float(((oof_p >= 0.5).astype(int) == y_vec).mean())
    br_v = float(brier_score_loss(y_vec, oof_p))
    db_v = float(br_v - np.mean((oof_ref - y_vec) ** 2))
    return n_sel, auc_v, acc_v, br_v, db_v


# Real 84 matrices (BatchZ across 4 batches: dev + 3 test batches)
X_real_lc = np.vstack([StandardScaler().fit_transform(X0_84), X1_84_bz])
X_real_dn = np.vstack([StandardScaler().fit_transform(D0_84), D1_84_bz])
X_real_qn = np.vstack([StandardScaler().fit_transform(Q0_84), Q1_84_bz])

leak_summary = []
for ds_name, Xm in [
    ("Real 84 | BatchZ log2(CPM+1)", X_real_lc),
    ("Real 84 | BatchZ DESeq2 median-of-ratios", X_real_dn),
    ("Real 84 | BatchZ Quantile normalization", X_real_qn),
]:
    for feat_type, flbl in [("pca4", "Top-4 principal components (PC1-4)"), ("wgcna4", "Co-expression 3 clusters + grey module")]:
        for cv_type in ["loo", "5fold"]:
            for mode, mlbl in [("leaky", "Out-of-CV preselection"), ("leakfree", "Strictly in-fold selection")]:
                ns, a, acc, br, db = eval_cv_pipeline(Xm, y_all, mode=mode, feat_type=feat_type, cv_type=cv_type, seed=SEED)
                leak_summary.append([ds_name, flbl, cv_type, mlbl, 1, ns, a, a, a, a, a, acc, br, db])

# 100 Monte Carlo white-noise null runs (84 x 13,621 i.i.d. N(0,1))
N_MC = 100
rng_mc = np.random.default_rng(SEED)
noise_runs = []
print(f"  Running {N_MC} Monte Carlo white-noise null simulations (84 x {len(g_exp84)})...")
for r_i in range(N_MC):
    Xn = rng_mc.standard_normal((len(y_all), len(g_exp84)))
    for cv_type in ["loo", "5fold"]:
        for mode in ["leaky", "leakfree"]:
            # pca4 for all 100 runs (fast via 83x83 Gram!), and also wgcna4 for first 30 runs (5fold + loo leaky) to cross-check
            ns, a, acc, br, db = eval_cv_pipeline(Xn, y_all, mode=mode, feat_type="pca4", cv_type=cv_type, seed=SEED + r_i)
            noise_runs.append([r_i, "Top-4 principal components (PC1-4)", cv_type, mode, ns, a, acc, br, db])
    # Also run wgcna4 on 30 noise datasets for leaky LOO + leakfree 5fold to confirm identical inflation
    if r_i < 30:
        for mode, cv_type in [("leaky", "loo"), ("leaky", "5fold"), ("leakfree", "5fold")]:
            ns, a, acc, br, db = eval_cv_pipeline(Xn, y_all, mode=mode, feat_type="wgcna4", cv_type=cv_type, seed=SEED + r_i)
            noise_runs.append([r_i, "Co-expression 3 clusters + grey module", cv_type, mode, ns, a, acc, br, db])

df_noise = pd.DataFrame(noise_runs, columns=["run", "feature_method", "cv_type", "mode", "n_selected", "auc", "accuracy", "brier", "delta_brier"])
save(df_noise, "leakage_audit_noise_runs")

for (flbl, cv_type, mode), g in df_noise.groupby(["feature_method", "cv_type", "mode"]):
    mlbl = "Out-of-CV preselection" if mode == "leaky" else "Strictly in-fold selection"
    leak_summary.append([
        f"Standard-normal null matrix (84x{len(g_exp84)})", flbl, cv_type, mlbl, len(g),
        float(g.n_selected.mean()), float(g.auc.median()), float(g.auc.quantile(0.25)), float(g.auc.quantile(0.75)),
        float(g.auc.quantile(0.025)), float(g.auc.quantile(0.975)),
        float(g.accuracy.median()), float(g.brier.median()), float(g.delta_brier.median())
    ])

df_leak = pd.DataFrame(leak_summary, columns=["dataset", "feature_method", "cv_type", "mode", "n_runs", "mean_n_genes", "auc_median", "auc_q25", "auc_q75", "auc_p025", "auc_p975", "accuracy_median", "brier_median", "delta_brier_median"])
save(df_leak, "leakage_audit_simulation")

# ==============================================================================
# MODULE 5: EXTERNAL ESTONIA-DERIVED WINNER'S-CURSE CHECK (HEALTHY vs ART LH+7)
# ==============================================================================
print("Running Module 5: External Estonia-derived Winner's-Curse check (Healthy LH+7 vs ART LH+7)...")
# Map HGNC identically to preflight.py across c_exp2, c_new, and c_ext
current_map = dict(zip(hgnc.symbol, hgnc.hgnc_id))
prev_map = defaultdict(set)
ens_map = defaultdict(set)
for row in hgnc.itertuples():
    for old_s in str(row.prev_symbol).split("|"):
        if old_s:
            prev_map[old_s].add(row.hgnc_id)
    if row.ensembl_gene_id:
        ens_map[row.ensembl_gene_id].add(row.hgnc_id)
coding_ids = set(hgnc.loc[hgnc.locus_group == "protein-coding gene", "hgnc_id"])

def map_to_hgnc(df_counts, is_ens=False):
    ids = []
    for nm in df_counts.index:
        s = str(nm)
        if not is_ens and s in current_map:
            hid = current_map[s]
        else:
            cands = ens_map.get(s.split(".")[0], set()) if is_ens else prev_map.get(s, set())
            hid = next(iter(cands)) if len(cands) == 1 else ""
        ids.append(hid)
    idx = pd.Index(ids)
    uniq = (~idx.duplicated(keep=False)) & idx.isin(coding_ids)
    return df_counts.loc[uniq].set_axis(idx[uniq])

m_exp2 = map_to_hgnc(c_exp2_raw, is_ens=False)
m_new = map_to_hgnc(c_new_raw, is_ens=False)
m_ext = map_to_hgnc(c_ext_raw, is_ens=True)
univ_df = pd.read_csv(CURATED_DIR / "tables/universe.tsv", sep="\t")
univ = list(univ_df["hgnc_id"])

rk_exp2 = m_exp2.loc[univ].rank(axis=0, pct=True, method="average")
rk_new = m_new.loc[univ].rank(axis=0, pct=True, method="average")
rk_ext = m_ext.loc[univ].rank(axis=0, pct=True, method="average")

# Estonia conservative QC UF samples
ext_meta = pd.read_csv(CURATED_DIR / "metadata/EMTAB_author_script_QC_mapping.tsv", sep="\t")
ext_uf = ext_meta[(ext_meta.material == "UF-EV") & (ext_meta.author_script_retained == True) & (ext_meta.individual != "S07")]
ms_cols = list(ext_uf.loc[ext_uf.phase == "MS", "sample"])
es_cols = list(ext_uf.loc[ext_uf.phase == "ES", "sample"])
pes_cols = list(ext_uf.loc[ext_uf.phase.isin(["P", "ES"]), "sample"])

# Italy Healthy LH+7 and ART LH+7 samples (with instrument)
pair_df = pd.read_csv(CURATED_DIR / "metadata/verified_pair_mapping.tsv", sep="\t")
pair_df["instrument"] = pair_df["GSM"].map(gsm_inst)
hlh7_df = samples_df[(samples_df.source == "italy") & (samples_df.phase == "LH7")].merge(pair_df[["sample", "instrument"]], on="sample")
reused_map = pd.read_csv(CURATED_DIR / "metadata/reused42_outcome_mapping.tsv", sep="\t")
reused_map["instrument"] = reused_map["GSM_candidates"].map(gsm_inst)

sig38_ids = set(sig["hgnc_id"].dropna())
sig37_up = list(sig.loc[sig.measurable & (sig.direction == "+"), "hgnc_id"])
sig37_dn = list(sig.loc[sig.measurable & (sig.direction == "-"), "hgnc_id"])

# Define candidate gene sets: original 37 + Estonia external (MS-ES & MS-(P+ES), K=30/50, full & non-overlapping)
gene_sets = [("Original 37-gene panel (GSE158958 healthy LH+7/LH+2)", sig37_up, sig37_dn)]
for contrast_nm, pre_cols in [("External E-MTAB-15505 MS-ES", es_cols), ("External E-MTAB-15505 MS-(P+ES)", pes_cols)]:
    diff_ext = rk_ext[ms_cols].mean(axis=1) - rk_ext[pre_cols].mean(axis=1)
    for K in [30, 50]:
        up_full = list(diff_ext.nlargest(K).index)
        dn_full = list(diff_ext.nsmallest(K).index)
        gene_sets.append((f"{contrast_nm} Top{K}up/{K}dn (full set)", up_full, dn_full))
        diff_no38 = diff_ext.loc[~diff_ext.index.isin(sig38_ids)]
        up_no = list(diff_no38.nlargest(K).index)
        dn_no = list(diff_no38.nsmallest(K).index)
        gene_sets.append((f"{contrast_nm} Top{K}up/{K}dn (excluding original 38 genes)", up_no, dn_no))

h_art_rows = []
hlh2_df = samples_df[(samples_df.source == "italy") & (samples_df.phase == "LH2")].merge(pair_df[["sample", "instrument"]], on="sample")
for gs_name, u_ids, d_ids in gene_sets:
    sc_e2 = rk_exp2.loc[u_ids].mean(axis=0) - rk_exp2.loc[d_ids].mean(axis=0)
    sc_nw = rk_new.loc[u_ids].mean(axis=0) - rk_new.loc[d_ids].mean(axis=0)
    # First sanity check: does this external signature distinguish Italy Healthy LH+7 vs LH+2?
    v_h2 = sc_e2.loc[hlh2_df["sample"]].to_numpy()
    v_h7 = sc_e2.loc[hlh7_df["sample"]].to_numpy()
    p_phase = stats.mannwhitneyu(v_h7, v_h2).pvalue
    # Overall Healthy LH+7 vs ART Dev (n=42) & ART Test (n=42)
    v_art_dev = sc_e2.loc[reused_map["library"]].to_numpy()
    v_art_test = sc_nw.loc[test_meta.index].to_numpy()
    h_art_rows.append([gs_name, "All libraries (GSE158958 healthy LH+7 vs ART development 42)", len(v_h7), len(v_art_dev), float(v_h7.mean()), float(v_art_dev.mean()), float(v_h7.mean() - v_art_dev.mean()), float(stats.mannwhitneyu(v_h7, v_art_dev).pvalue), float(v_h7.mean() - v_h2.mean()), float(p_phase)])
    h_art_rows.append([gs_name, "All libraries (GSE158958 healthy LH+7 vs ART extension 42)", len(v_h7), len(v_art_test), float(v_h7.mean()), float(v_art_test.mean()), float(v_h7.mean() - v_art_test.mean()), float(stats.mannwhitneyu(v_h7, v_art_test).pvalue), float(v_h7.mean() - v_h2.mean()), float(p_phase)])
    # Stratified by sequencing platform in GSE158958_counts_exp2
    for inst in ["NextSeq 500", "Illumina NovaSeq 6000"]:
        hs = hlh7_df.loc[hlh7_df.instrument == inst, "sample"]
        as_ = reused_map.loc[reused_map.instrument == inst, "library"]
        vh = sc_e2.loc[hs].to_numpy()
        va = sc_e2.loc[as_].to_numpy()
        h_art_rows.append([gs_name, f"Platform stratum {inst} (healthy LH+7 vs ART development)", len(vh), len(va), float(vh.mean()), float(va.mean()), float(vh.mean() - va.mean()), float(stats.mannwhitneyu(vh, va).pvalue), float(v_h7.mean() - v_h2.mean()), float(p_phase)])

df_ha = pd.DataFrame(h_art_rows, columns=["signature", "comparison", "n_healthy", "n_art", "healthy_mean", "art_mean", "diff_healthy_minus_art", "mwu_p", "italy_LH7_minus_LH2", "italy_phase_mwu_p"])
save(df_ha, "healthy_vs_art_external_check")
print("ALL MODULES 1-5 COMPLETED SUCCESSFULLY!")
