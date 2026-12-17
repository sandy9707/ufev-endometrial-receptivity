"""Uniform 100-permutation empirical null benchmark on the real 84-sample UF-EV count matrix
(exact same SEED=20261130 and exact same 5-fold assignment as 04_bootstrap_intervals_and_recalibration.py)
across all 4 model configurations: (DESeq2_InFoldBatchZ, QNorm_InFoldBatchZ) x (wgcna, pca4).
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
SEED = 20261130
import os
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("UFEV_RAW_DIR", REPO_ROOT / "data" / "raw"))
CURATED_DIR = Path(os.environ.get("UFEV_CURATED_DIR", REPO_ROOT / "data" / "curated"))
OUT_DIR = Path(os.environ.get("UFEV_OUT_DIR", REPO_ROOT / "outputs"))
TBL_DIR = OUT_DIR / "tables"

def fast_auc(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))

clin = pd.read_csv(CURATED_DIR / "tables/clinical.tsv", sep="\t")
p1 = pd.read_csv(CURATED_DIR / "panel_validation/tables/test_patient_predictions.tsv", sep="\t").set_index("sample")
soft158 = (CURATED_DIR / "metadata/GSE158958_samples.soft").read_text()
gsm_inst = {}
for blk in soft158.split("^SAMPLE = ")[1:]:
    ls = blk.splitlines()
    g = ls[0].strip()
    for l in ls:
        if l.startswith("!Sample_instrument_model = "):
            gsm_inst[g] = l.split(" = ", 1)[1].strip()

dev_clin = clin[clin["cohort"] == "derivation"].copy()
test_clin = clin[clin["cohort"] == "test"].copy()
dev_clin["inst"] = dev_clin["sample"].map(gsm_inst)
dev_samples, test_samples = list(dev_clin["sample"]), list(test_clin["sample"])
y_all84 = np.concatenate([dev_clin["y"].to_numpy(int), p1.loc[test_samples, "y"].to_numpy(int)])
b_test = np.array([f"batch {int(v)}" for v in test_clin.set_index("sample").loc[test_samples, "batch"]])
sub84 = np.concatenate([np.where(dev_clin["inst"] == "NextSeq 500", "Dev_NextSeq500", "Dev_NovaSeq6000"),
                        np.array([f"Test_{b.replace(' ', '')}" for b in b_test])])

c_dup = pd.read_csv(RAW_DIR / "GSE297368_AllCounts_GSE158958.txt.gz", sep="\t", index_col=0)
c_new = pd.read_csv(RAW_DIR / "GSE297368_Counts.txt.gz", sep="\t", index_col=0)
common_genes = list(c_dup.index.intersection(c_new.index))
M_all84_raw = np.vstack([c_dup.loc[common_genes, dev_samples].to_numpy(float).T,
                         c_new.loc[common_genes, test_samples].to_numpy(float).T])
nonzero_any = (M_all84_raw > 0).sum(axis=0) >= 10
M84 = M_all84_raw[:, nonzero_any]
CPM84 = M84 / np.maximum(M_all84_raw.sum(axis=1, keepdims=True), 1.0) * 1e6
LOGCPM84 = np.log2(CPM84 + 1.0)

def strict_fold_normalize(tr_idx, te_idx, norm_mode):
    min_cnt = int(np.ceil(0.45 * len(tr_idx)))
    g_keep = (CPM84[tr_idx] >= 1.0).sum(axis=0) >= min_cnt
    if norm_mode == "DESeq2_InFoldBatchZ":
        C_tr, C_te = M84[tr_idx][:, g_keep], M84[te_idx][:, g_keep]
        ref_ok = (C_tr > 0).mean(axis=0) >= 0.70
        log_ref = np.nanmean(np.where(C_tr[:, ref_ok] > 0, np.log(np.maximum(C_tr[:, ref_ok], 1.0)), np.nan), axis=0)
        sf_tr = np.array([np.exp(np.median(np.log(C_tr[i, ref_ok][C_tr[i, ref_ok] > 0]) - log_ref[C_tr[i, ref_ok] > 0])) for i in range(len(tr_idx))])
        sf_te = np.array([np.exp(np.median(np.log(C_te[i, ref_ok][C_te[i, ref_ok] > 0]) - log_ref[C_te[i, ref_ok] > 0])) for i in range(len(te_idx))])
        X_tr = np.log2(C_tr / np.maximum(sf_tr[:, None], 1e-6) + 1.0)
        X_te = np.log2(C_te / np.maximum(sf_te[:, None], 1e-6) + 1.0)
    else:
        R_tr, R_te = LOGCPM84[tr_idx][:, g_keep], LOGCPM84[te_idx][:, g_keep]
        target_q = np.sort(R_tr, axis=1).mean(axis=0)
        def apply_q(Mat):
            out = np.zeros_like(Mat)
            Gn = Mat.shape[1]
            for i in range(Mat.shape[0]):
                rk = stats.rankdata(Mat[i], method="average") - 1.0
                lo_i = np.floor(rk).astype(int)
                hi_i = np.minimum(lo_i + 1, Gn - 1)
                fr = rk - lo_i
                out[i] = (1.0 - fr) * target_q[lo_i] + fr * target_q[hi_i]
            return out
        X_tr, X_te = apply_q(R_tr), apply_q(R_te)
    b_tr, b_te = sub84[tr_idx], sub84[te_idx]
    g_mu, g_sd = X_tr.mean(axis=0, keepdims=True), np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
    Z_tr, b_stats = np.zeros_like(X_tr), {}
    for bv in set(b_tr):
        m = (b_tr == bv)
        mu_b, sd_b = X_tr[m].mean(axis=0, keepdims=True), np.maximum(X_tr[m].std(axis=0, keepdims=True), 1e-8)
        b_stats[bv] = (mu_b, sd_b)
        Z_tr[m] = (X_tr[m] - mu_b) / sd_b
    Z_te = np.zeros_like(X_te)
    for k_i, bv in enumerate(b_te):
        mu_b, sd_b = b_stats.get(bv, (g_mu, g_sd))
        Z_te[k_i] = (X_te[k_i:k_i+1] - mu_b) / sd_b
    return Z_tr, Z_te

def welch_p_mask(X, y):
    X1, X0 = X[y == 1], X[y == 0]
    v1, v0 = X1.var(axis=0, ddof=1) / len(X1), X0.var(axis=0, ddof=1) / len(X0)
    t_stat = (X1.mean(axis=0) - X0.mean(axis=0)) / np.sqrt(np.maximum(v1 + v0, 1e-16))
    df = np.maximum((v1 + v0) ** 2 / np.maximum(v1 ** 2 / (len(X1) - 1) + v0 ** 2 / (len(X0) - 1), 1e-16), 1.0)
    sel = (2.0 * stats.t.sf(np.abs(t_stat), df)) < 0.05
    if sel.sum() < 6:
        sel = np.zeros(X.shape[1], dtype=bool)
        sel[np.argsort(np.abs(t_stat))[::-1][:10]] = True
    return sel

def extract_4_features(X_tr_sel, X_te_sel, method="wgcna"):
    mu, sd = X_tr_sel.mean(axis=0, keepdims=True), np.maximum(X_tr_sel.std(axis=0, keepdims=True), 1e-8)
    Ztr, Zte = (X_tr_sel - mu) / sd, (X_te_sel - mu) / sd
    if method == "pca4":
        vals, vecs = np.linalg.eigh(Ztr @ Ztr.T)
        idx = np.argsort(vals)[::-1][:4]
        V = Ztr.T @ (vecs[:, idx] / np.sqrt(np.maximum(vals[idx], 1e-12)))
        F_tr, F_te = Ztr @ V, Zte @ V
    else:
        p = Ztr.shape[1]
        C = (Ztr.T @ Ztr) / max(Ztr.shape[0] - 1, 1)
        np.fill_diagonal(C, 1.0)
        conn = (np.abs(C).sum(axis=1) - 1.0) / max(p - 1, 1)
        grey_mask = conn <= np.quantile(conn, 0.35)
        clust_idx = np.where(~grey_mask)[0]
        feats_tr, feats_te = [], []
        if len(clust_idx) >= 6:
            dist = np.clip(1.0 - C[np.ix_(clust_idx, clust_idx)], 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            labs = fcluster(linkage(squareform(dist, checks=False), method="average"), t=3, criterion="maxclust")
            for cid in [1, 2, 3]:
                sub_g = clust_idx[labs == cid]
                if len(sub_g) == 0:
                    feats_tr.append(np.zeros(Ztr.shape[0])); feats_te.append(np.zeros(Zte.shape[0]))
                else:
                    Sub_tr = Ztr[:, sub_g]
                    vals, vecs = np.linalg.eigh(Sub_tr @ Sub_tr.T)
                    v1 = Sub_tr.T @ vecs[:, -1] / np.sqrt(max(vals[-1], 1e-12))
                    feats_tr.append(Sub_tr @ v1); feats_te.append(Zte[:, sub_g] @ v1)
        else:
            for _ in range(3):
                feats_tr.append(Ztr.mean(axis=1)); feats_te.append(Zte.mean(axis=1))
        grey_idx = np.where(grey_mask)[0]
        Sub_tr = Ztr[:, grey_idx]
        vals, vecs = np.linalg.eigh(Sub_tr @ Sub_tr.T)
        v1 = Sub_tr.T @ vecs[:, -1] / np.sqrt(max(vals[-1], 1e-12))
        feats_tr.append(Sub_tr @ v1); feats_te.append(Zte[:, grey_idx] @ v1)
        F_tr, F_te = np.column_stack(feats_tr), np.column_stack(feats_te)
    f_mu, f_sd = F_tr.mean(axis=0, keepdims=True), np.maximum(F_tr.std(axis=0, keepdims=True), 1e-8)
    return (F_tr - f_mu) / f_sd, (F_te - f_mu) / f_sd

# Exact same 5-fold assignment as 04_bootstrap_intervals_and_recalibration.py
rng_cv = np.random.default_rng(SEED)
pos_i, neg_i = rng_cv.permutation(np.where(y_all84 == 1)[0]), rng_cv.permutation(np.where(y_all84 == 0)[0])
fold_id = np.zeros(84, dtype=int)
for k in range(5):
    fold_id[pos_i[k::5]] = k
    fold_id[neg_i[k::5]] = k

all_idx = np.arange(84)
fcache = {nm: {k: (np.where(fold_id != k)[0], np.where(fold_id == k)[0],
                   *strict_fold_normalize(np.where(fold_id != k)[0], np.where(fold_id == k)[0], nm))
               for k in range(5)}
          for nm in ["DESeq2_InFoldBatchZ", "QNorm_InFoldBatchZ"]}
X_full_map = {nm: strict_fold_normalize(all_idx, all_idx[:1], nm)[0] for nm in ["DESeq2_InFoldBatchZ", "QNorm_InFoldBatchZ"]}

rng_perm = np.random.default_rng(SEED)
rows = []
for r_i in range(100):
    y_perm = y_all84.copy()
    for sv in sorted(set(sub84)):
        ix = np.where(sub84 == sv)[0]
        y_perm[ix] = rng_perm.permutation(y_perm[ix])
    for nm in ["DESeq2_InFoldBatchZ", "QNorm_InFoldBatchZ"]:
        X_f = X_full_map[nm]
        sel_f = welch_p_mask(X_f, y_perm)
        for fm in ["wgcna", "pca4"]:
            F_f, _ = extract_4_features(X_f[:, sel_f], X_f[:1, sel_f], method=fm)
            pl, ps = np.zeros(84), np.zeros(84)
            for k in range(5):
                tr, te, Z_tr, Z_te = fcache[nm][k]
                pl[te] = LogisticRegression(C=1.0, solver="lbfgs").fit(F_f[tr], y_perm[tr]).predict_proba(F_f[te])[:, 1]
                sel_tr = welch_p_mask(Z_tr, y_perm[tr])
                F_tr, F_te = extract_4_features(Z_tr[:, sel_tr], Z_te[:, sel_tr], method=fm)
                ps[te] = LogisticRegression(C=1.0, solver="lbfgs").fit(F_tr, y_perm[tr]).predict_proba(F_te)[:, 1]
            al, as_ = fast_auc(y_perm, pl), fast_auc(y_perm, ps)
            bl, bs_ = float(np.mean((pl - y_perm)**2)), float(np.mean((ps - y_perm)**2))
            rows.append({
                "run": r_i, "normalization": nm, "feature_method": fm, "n_selected": int(sel_f.sum()),
                "leaky_auc": al, "leaky_brier": bl, "strict_auc": as_, "strict_brier": bs_,
                "diff_sl_auc": as_ - al, "diff_sl_brier": bs_ - bl,
            })

df = pd.DataFrame(rows)
df.to_csv(TBL_DIR / "within_batch_100_perm_runs.tsv", sep="\t", index=False)
summ = []
for (nm, fm), g in df.groupby(["normalization", "feature_method"], sort=False):
    summ.append({
        "normalization": nm, "feature_method": fm, "n_runs": len(g),
        "leaky_auc_med": g.leaky_auc.median(), "leaky_auc_lo": g.leaky_auc.quantile(0.025), "leaky_auc_hi": g.leaky_auc.quantile(0.975),
        "leaky_br_med": g.leaky_brier.median(), "leaky_br_lo": g.leaky_brier.quantile(0.025), "leaky_br_hi": g.leaky_brier.quantile(0.975),
        "strict_auc_med": g.strict_auc.median(), "strict_auc_lo": g.strict_auc.quantile(0.025), "strict_auc_hi": g.strict_auc.quantile(0.975),
        "strict_br_med": g.strict_brier.median(), "strict_br_lo": g.strict_brier.quantile(0.025), "strict_br_hi": g.strict_brier.quantile(0.975),
        "diff_auc_med": g.diff_sl_auc.median(), "diff_auc_lo": g.diff_sl_auc.quantile(0.025), "diff_auc_hi": g.diff_sl_auc.quantile(0.975),
        "diff_br_med": g.diff_sl_brier.median(), "diff_br_lo": g.diff_sl_brier.quantile(0.025), "diff_br_hi": g.diff_sl_brier.quantile(0.975),
    })
s_df = pd.DataFrame(summ)
s_df.to_csv(TBL_DIR / "within_batch_100_perm_summary.tsv", sep="\t", index=False)
print("=== Uniform 100 Real-Matrix Permutations Summary ===")
print(s_df.to_string(index=False))
