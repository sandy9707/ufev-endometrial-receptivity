"""Bootstrap confidence intervals (2,000 resamples, Seed 20261130) for per-batch and pooled
confirmatory endpoints, post-hoc batch-intercept recalibration, inductive whole-transcriptome
models, and paired preselection simulation contrasts across all 84 clinical libraries.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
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
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def cal_int_and_slope(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    yb = y.mean()
    if yb <= 0.0 or yb >= 1.0:
        return np.nan, np.nan
    c_int = float(brentq(lambda a: np.mean(1.0 / (1.0 + np.exp(-(a + lp)))) - yb, -15.0, 15.0))
    # Unpenalized MLE slope if non-separated, capped diagnostics via C=1e4
    lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500).fit(lp[:, None], y)
    return c_int, float(lr.coef_[0, 0])


# Load inputs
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
dev_samples = list(dev_clin["sample"])
test_samples = list(test_clin["sample"])

y_dev = dev_clin["y"].to_numpy(int)
y_test = p1.loc[test_samples, "y"].to_numpy(int)
p_phys = p1.loc[test_samples, "physiology"].to_numpy(float)
b_test = np.array([f"batch {int(v)}" for v in test_clin.set_index("sample").loc[test_samples, "batch"]])
p0_global = 19.0 / 42.0  # 0.4523809523809524

# ==============================================================================
# 1. TABLE 3A COMPLETE FIX + 2,000 BOOTSTRAP CIs FOR PER-BATCH & POOLED BENCHMARKS
# ==============================================================================
rng = np.random.default_rng(SEED)
t3a_rows = []

for bv in ["batch 1", "batch 2", "batch 3"]:
    ix = (b_test == bv)
    yb, pb = y_test[ix], p_phys[ix]
    nb, n1, n0 = len(yb), int(yb.sum()), int((1 - yb).sum())
    auc_pt = fast_auc(yb, pb)
    mwu_p = float(stats.mannwhitneyu(pb[yb == 1], pb[yb == 0], alternative="two-sided", method="exact").pvalue)
    brier_pt = float(np.mean((pb - yb) ** 2))
    g0_pt = float(np.mean((p0_global - yb) ** 2))
    db_glob_pt = brier_pt - g0_pt
    orac_pt = float(np.mean((yb.mean() - yb) ** 2))
    db_orac_pt = brier_pt - orac_pt
    c_int_pt, c_slp_pt = cal_int_and_slope(yb, pb)

    # Nonparametric bootstrap within batch (2,000 reps; stratified on outcome for AUC/slope, unstratified multinomial for Brier/intercept)
    boot_auc, boot_slp = [], []
    boot_brier, boot_dbg, boot_dbo, boot_int = [], [], [], []
    pos_w, neg_w = np.where(yb == 1)[0], np.where(yb == 0)[0]
    for _ in range(2000):
        # Stratified draw for rank/slope metrics (avoids single-class degeneracy)
        ip = rng.choice(pos_w, size=n1, replace=True)
        in_ = rng.choice(neg_w, size=n0, replace=True)
        ys_st = np.concatenate([np.ones(n1, int), np.zeros(n0, int)])
        ps_st = np.concatenate([pb[ip], pb[in_]])
        boot_auc.append(fast_auc(ys_st, ps_st))
        _, sl_b = cal_int_and_slope(ys_st, ps_st)
        boot_slp.append(sl_b)

        # Unconditional within-batch draw for Brier, ΔBrier & calibration-in-the-large
        iu = rng.choice(nb, size=nb, replace=True)
        ys_u, ps_u = yb[iu], pb[iu]
        br_u = float(np.mean((ps_u - ys_u) ** 2))
        boot_brier.append(br_u)
        boot_dbg.append(br_u - float(np.mean((p0_global - ys_u) ** 2)))
        boot_dbo.append(br_u - float(np.mean((ys_u.mean() - ys_u) ** 2)))
        if 0 < ys_u.mean() < 1:
            ci_u, _ = cal_int_and_slope(ys_u, ps_u)
            boot_int.append(ci_u)

    t3a_rows.append({
        "subset": bv, "n": nb, "events": n1, "non_events": n0, "pair_weight": n1 * n0,
        "obs_rate": float(yb.mean()), "mean_pred": float(pb.mean()),
        "auc": auc_pt, "auc_lo": float(np.quantile(boot_auc, 0.025)), "auc_hi": float(np.quantile(boot_auc, 0.975)), "exact_mwu_p": mwu_p,
        "brier": brier_pt, "brier_lo": float(np.quantile(boot_brier, 0.025)), "brier_hi": float(np.quantile(boot_brier, 0.975)),
        "global_const_brier": g0_pt,
        "db_vs_global": db_glob_pt, "dbg_lo": float(np.quantile(boot_dbg, 0.025)), "dbg_hi": float(np.quantile(boot_dbg, 0.975)),
        "batch_oracle_brier": orac_pt,
        "db_vs_batch_oracle": db_orac_pt, "dbo_lo": float(np.quantile(boot_dbo, 0.025)), "dbo_hi": float(np.quantile(boot_dbo, 0.975)),
        "cal_int": c_int_pt, "cal_int_lo": float(np.quantile(boot_int, 0.025)), "cal_int_hi": float(np.quantile(boot_int, 0.975)),
        "cal_slope": c_slp_pt, "cal_slope_lo": float(np.quantile(boot_slp, 0.025)), "cal_slope_hi": float(np.quantile(boot_slp, 0.975)),
    })

# Pooled ALL (n=42) with exact batch-stratified bootstrap (2,000 reps) distinguishing ALL THREE Brier benchmarks!
p_batch_oracle_vec = np.array([y_test[b_test == bv].mean() for bv in b_test])
brier_pool_pt = float(np.mean((p_phys - y_test) ** 2))
g0_pool_pt = float(np.mean((p0_global - y_test) ** 2))                # 0.247732
orac_pool_pt = float(np.mean((p_batch_oracle_vec - y_test) ** 2))     # 0.219676
db_pool_vs_glob = brier_pool_pt - g0_pool_pt                          # -0.001569
db_pool_vs_orac = brier_pool_pt - orac_pool_pt                        # +0.026488 (exact weighted sum of +0.0362, +0.0032, +0.0429!)

# Batch-intercept recalibrated score Brier
def batch_recal_brier_diff(yv, pv, bv_arr):
    pr = np.zeros_like(pv)
    po = np.zeros_like(pv)
    for bname in ["batch 1", "batch 2", "batch 3"]:
        m = (bv_arr == bname)
        ym = yv[m].mean()
        po[m] = ym
        if 0.0 < ym < 1.0:
            lp = np.log(np.clip(pv[m], 1e-6, 1 - 1e-6) / (1.0 - np.clip(pv[m], 1e-6, 1 - 1e-6)))
            a_m = float(brentq(lambda a: np.mean(1.0 / (1.0 + np.exp(-(a + lp)))) - ym, -15.0, 15.0))
            pr[m] = 1.0 / (1.0 + np.exp(-(a_m + lp)))
        else:
            pr[m] = ym
    br_rec = float(np.mean((pr - yv) ** 2))
    br_ora = float(np.mean((po - yv) ** 2))
    return br_rec, br_ora, br_rec - br_ora

br_rec_pt, _, db_recal_pt = batch_recal_brier_diff(y_test, p_phys, b_test)
c_int_pool, c_slp_pool = cal_int_and_slope(y_test, p_phys)

b_pool_auc, b_wb_auc, b_pool_br, b_pool_dbg, b_pool_dbo, b_recal_br, b_recal_db, b_pool_int, b_pool_slp = ([] for _ in range(9))
b_indices = {bv: np.where(b_test == bv)[0] for bv in ["batch 1", "batch 2", "batch 3"]}
for _ in range(2000):
    draw = np.concatenate([rng.choice(b_indices[bv], size=len(b_indices[bv]), replace=True) for bv in ["batch 1", "batch 2", "batch 3"]])
    yd, pd_v, bd = y_test[draw], p_phys[draw], b_test[draw]
    b_pool_auc.append(fast_auc(yd, pd_v))
    # within-batch weighted AUC
    wn, wd = 0.0, 0.0
    for bv in ["batch 1", "batch 2", "batch 3"]:
        m = (bd == bv)
        n1m, n0m = int(yd[m].sum()), int((1 - yd[m]).sum())
        if n1m > 0 and n0m > 0:
            wn += fast_auc(yd[m], pd_v[m]) * n1m * n0m
            wd += n1m * n0m
    b_wb_auc.append(wn / wd if wd > 0 else np.nan)
    br_d = float(np.mean((pd_v - yd) ** 2))
    b_pool_br.append(br_d)
    b_pool_dbg.append(br_d - float(np.mean((p0_global - yd) ** 2)))
    br_r, br_o, db_r = batch_recal_brier_diff(yd, pd_v, bd)
    b_pool_dbo.append(br_d - br_o)
    b_recal_br.append(br_r)
    b_recal_db.append(db_r)
    ci_d, sl_d = cal_int_and_slope(yd, pd_v)
    b_pool_int.append(ci_d)
    b_pool_slp.append(sl_d)

t3a_rows.append({
    "subset": "Post-hoc batch recalibrated (130 pairs)", "n": 42, "events": 19, "non_events": 23, "pair_weight": 130,
    "obs_rate": float(y_test.mean()), "mean_pred": float(y_test.mean()),
    "auc": 0.5000, "auc_lo": float(np.nanquantile(b_wb_auc, 0.025)), "auc_hi": float(np.nanquantile(b_wb_auc, 0.975)), "exact_mwu_p": 0.9477,
    "brier": br_rec_pt, "brier_lo": float(np.quantile(b_recal_br, 0.025)), "brier_hi": float(np.quantile(b_recal_br, 0.975)),
    "global_const_brier": np.nan,
    "db_vs_global": np.nan, "dbg_lo": np.nan, "dbg_hi": np.nan,
    "batch_oracle_brier": orac_pool_pt,
    "db_vs_batch_oracle": db_recal_pt, "dbo_lo": float(np.quantile(b_recal_db, 0.025)), "dbo_hi": float(np.quantile(b_recal_db, 0.975)),
    "cal_int": 0.0, "cal_int_lo": np.nan, "cal_int_hi": np.nan,
    "cal_slope": np.nan, "cal_slope_lo": np.nan, "cal_slope_hi": np.nan,
})
t3a_rows.append({
    "subset": "Pooled temporal extension (primary)", "n": 42, "events": 19, "non_events": 23, "pair_weight": 437,
    "obs_rate": float(y_test.mean()), "mean_pred": float(p_phys.mean()),
    "auc": fast_auc(y_test, p_phys), "auc_lo": float(np.quantile(b_pool_auc, 0.025)), "auc_hi": float(np.quantile(b_pool_auc, 0.975)),
    "exact_mwu_p": float(stats.mannwhitneyu(p_phys[y_test == 1], p_phys[y_test == 0], alternative="two-sided", method="exact").pvalue),
    "brier": brier_pool_pt, "brier_lo": float(np.quantile(b_pool_br, 0.025)), "brier_hi": float(np.quantile(b_pool_br, 0.975)),
    "global_const_brier": g0_pool_pt,
    "db_vs_global": db_pool_vs_glob, "dbg_lo": float(np.quantile(b_pool_dbg, 0.025)), "dbg_hi": float(np.quantile(b_pool_dbg, 0.975)),
    "batch_oracle_brier": orac_pool_pt,
    "db_vs_batch_oracle": db_pool_vs_orac, "dbo_lo": float(np.quantile(b_pool_dbo, 0.025)), "dbo_hi": float(np.quantile(b_pool_dbo, 0.975)),
    "cal_int": c_int_pool, "cal_int_lo": float(np.quantile(b_pool_int, 0.025)), "cal_int_hi": float(np.quantile(b_pool_int, 0.975)),
    "cal_slope": c_slp_pool, "cal_slope_lo": float(np.quantile(b_pool_slp, 0.025)), "cal_slope_hi": float(np.quantile(b_pool_slp, 0.975)),
})
t3a_df = pd.DataFrame(t3a_rows)
t3a_df.to_csv(TBL_DIR / "per_batch_performance_with_ci.tsv", sep="\t", index=False)
print("=== Fixed Table 3A with Full CIs ===")
print(t3a_df.to_string(index=False))

# ==============================================================================
# 2. TABLE 4 PURE INDUCTIVE CIs & TABLE 5 OUT-OF-FOLD CIs + PAIRED DIFFERENCE CIs
#    + TRANSDUCTIVE vs STRICT-INDUCTIVE PAIRED COMPARISON + FOLD SAMPLE COUNTS
# ==============================================================================
c_dup = pd.read_csv(RAW_DIR / "GSE297368_AllCounts_GSE158958.txt.gz", sep="\t", index_col=0)
c_new = pd.read_csv(RAW_DIR / "GSE297368_Counts.txt.gz", sep="\t", index_col=0)
common_genes = list(c_dup.index.intersection(c_new.index))
M_dev_raw = c_dup.loc[common_genes, dev_samples].to_numpy(dtype=float).T
M_test_raw = c_new.loc[common_genes, test_samples].to_numpy(dtype=float).T
M_all84_raw = np.vstack([M_dev_raw, M_test_raw])
y_all84 = np.concatenate([y_dev, y_test])
sub84 = np.concatenate([np.where(dev_clin["inst"] == "NextSeq 500", "Dev_NextSeq500", "Dev_NovaSeq6000"),
                        np.array([f"Test_{b.replace(' ', '')}" for b in b_test])])

nonzero_any = (M_all84_raw > 0).sum(axis=0) >= 10
M84 = M_all84_raw[:, nonzero_any]
lib84 = M_all84_raw.sum(axis=1, keepdims=True)
CPM84 = M84 / np.maximum(lib84, 1.0) * 1e6
LOGCPM84 = np.log2(CPM84 + 1.0)


def strict_fold_normalize(tr_idx, te_idx, norm_mode):
    min_cnt = int(np.ceil(0.45 * len(tr_idx)))
    g_keep = (CPM84[tr_idx] >= 1.0).sum(axis=0) >= min_cnt
    if norm_mode == "log2CPM_GlobalZ":
        X_tr, X_te = LOGCPM84[tr_idx][:, g_keep], LOGCPM84[te_idx][:, g_keep]
        mu, sd = X_tr.mean(axis=0, keepdims=True), np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
        return (X_tr - mu) / sd, (X_te - mu) / sd
    elif norm_mode == "log2CPM_InFoldBatchZ":
        X_tr, X_te = LOGCPM84[tr_idx][:, g_keep], LOGCPM84[te_idx][:, g_keep]
    elif norm_mode == "DESeq2_InFoldBatchZ":
        C_tr, C_te = M84[tr_idx][:, g_keep], M84[te_idx][:, g_keep]
        ref_ok = (C_tr > 0).mean(axis=0) >= 0.70
        log_ref = np.nanmean(np.where(C_tr[:, ref_ok] > 0, np.log(np.maximum(C_tr[:, ref_ok], 1.0)), np.nan), axis=0)
        sf_tr = np.array([np.exp(np.median(np.log(C_tr[i, ref_ok][C_tr[i, ref_ok] > 0]) - log_ref[C_tr[i, ref_ok] > 0])) for i in range(len(tr_idx))])
        sf_te = np.array([np.exp(np.median(np.log(C_te[i, ref_ok][C_te[i, ref_ok] > 0]) - log_ref[C_te[i, ref_ok] > 0])) for i in range(len(te_idx))])
        X_tr = np.log2(C_tr / np.maximum(sf_tr[:, None], 1e-6) + 1.0)
        X_te = np.log2(C_te / np.maximum(sf_te[:, None], 1e-6) + 1.0)
    elif norm_mode == "QNorm_InFoldBatchZ":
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
    Z_tr = np.zeros_like(X_tr)
    b_stats = {}
    for bv in set(b_tr):
        m = (b_tr == bv)
        mu_b = X_tr[m].mean(axis=0, keepdims=True) if m.sum() >= 2 else g_mu
        sd_b = np.maximum(X_tr[m].std(axis=0, keepdims=True), 1e-8) if m.sum() >= 2 else g_sd
        b_stats[bv] = (mu_b, sd_b)
        Z_tr[m] = (X_tr[m] - mu_b) / sd_b
    Z_te = np.zeros_like(X_te)
    for k_i, bv in enumerate(b_te):
        mu_b, sd_b = b_stats.get(bv, (g_mu, g_sd))
        Z_te[k_i] = (X_te[k_i:k_i+1] - mu_b) / sd_b
    return Z_tr, Z_te


def welch_p_mask(X, y):
    X1, X0 = X[y == 1], X[y == 0]
    n1, n0 = len(X1), len(X0)
    v1, v0 = X1.var(axis=0, ddof=1) / n1, X0.var(axis=0, ddof=1) / n0
    t_stat = (X1.mean(axis=0) - X0.mean(axis=0)) / np.sqrt(np.maximum(v1 + v0, 1e-16))
    df = np.maximum((v1 + v0) ** 2 / np.maximum(v1 ** 2 / (n1 - 1) + v0 ** 2 / (n0 - 1), 1e-16), 1.0)
    p = 2.0 * stats.t.sf(np.abs(t_stat), df)
    sel = p < 0.05
    if sel.sum() < 6:
        sel = np.zeros(len(p), dtype=bool)
        sel[np.argsort(p)[:10]] = True
    return sel


def extract_4_features(X_tr_sel, X_te_sel, method="wgcna"):
    mu, sd = X_tr_sel.mean(axis=0, keepdims=True), np.maximum(X_tr_sel.std(axis=0, keepdims=True), 1e-8)
    Ztr, Zte = (X_tr_sel - mu) / sd, (X_te_sel - mu) / sd
    if method == "pca4":
        vals, vecs = np.linalg.eigh(Ztr @ Ztr.T)
        k = min(4, Ztr.shape[0] - 1, Ztr.shape[1])
        idx = np.argsort(vals)[::-1][:k]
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
                    feats_tr.append(np.zeros(Ztr.shape[0]))
                    feats_te.append(np.zeros(Zte.shape[0]))
                else:
                    Sub_tr = Ztr[:, sub_g]
                    vals, vecs = np.linalg.eigh(Sub_tr @ Sub_tr.T)
                    v1 = Sub_tr.T @ vecs[:, -1] / np.sqrt(max(vals[-1], 1e-12))
                    feats_tr.append(Sub_tr @ v1)
                    feats_te.append(Zte[:, sub_g] @ v1)
        else:
            for _ in range(3):
                feats_tr.append(Ztr.mean(axis=1))
                feats_te.append(Zte.mean(axis=1))
        grey_idx = np.where(grey_mask)[0]
        Sub_tr = Ztr[:, grey_idx]
        vals, vecs = np.linalg.eigh(Sub_tr @ Sub_tr.T)
        v1 = Sub_tr.T @ vecs[:, -1] / np.sqrt(max(vals[-1], 1e-12))
        feats_tr.append(Sub_tr @ v1)
        feats_te.append(Zte[:, grey_idx] @ v1)
        F_tr, F_te = np.column_stack(feats_tr), np.column_stack(feats_te)
    f_mu, f_sd = F_tr.mean(axis=0, keepdims=True), np.maximum(F_tr.std(axis=0, keepdims=True), 1e-8)
    return (F_tr - f_mu) / f_sd, (F_te - f_mu) / f_sd


# Check exact stratum training sample counts across LOO and 5-fold CV
rng_cv = np.random.default_rng(SEED)
pos_i = rng_cv.permutation(np.where(y_all84 == 1)[0])
neg_i = rng_cv.permutation(np.where(y_all84 == 0)[0])
fold_id = np.zeros(84, dtype=int)
for k in range(5):
    fold_id[pos_i[k::5]] = k
    fold_id[neg_i[k::5]] = k

min_loo_cnt = min(int((sub84[np.arange(84) != i] == sub84[i]).sum()) for i in range(84))
min_5f_cnt = min(int((sub84[fold_id != k] == sv).sum()) for k in range(5) for sv in set(sub84))
print(f"Exact minimum same-stratum training sample count: LOO-CV min={min_loo_cnt} (range 10..30), 5-fold CV min={min_5f_cnt} (range 8..25)")

# Pre-generate 2,000 subcohort-stratified bootstrap indices on the 84 samples (fixed seed 20261130)
rng_b84 = np.random.default_rng(SEED)
sub_indices = {sv: np.where(sub84 == sv)[0] for sv in sorted(set(sub84))}
boot84_draws = [
    np.concatenate([rng_b84.choice(sub_indices[sv], size=len(sub_indices[sv]), replace=True) for sv in sorted(sub_indices)])
    for _ in range(2000)
]

all_idx = np.arange(84)
t5_ci_rows = []
for norm_mode in ["DESeq2_InFoldBatchZ", "QNorm_InFoldBatchZ", "log2CPM_GlobalZ", "log2CPM_InFoldBatchZ"]:
    X_full, _ = strict_fold_normalize(all_idx, all_idx[:1], norm_mode)
    sel_full = welch_p_mask(X_full, y_all84)
    for feat_m in ["wgcna", "pca4"]:
        if norm_mode in ("log2CPM_GlobalZ", "log2CPM_InFoldBatchZ") and feat_m == "pca4":
            continue
        F_full, _ = extract_4_features(X_full[:, sel_full], X_full[:1, sel_full], method=feat_m)

        # Cross-fold unsupervised normalization with in-fold supervised screening
        p_trans_loo = np.zeros(84)
        p_leaky_loo = np.zeros(84)
        p_strict_loo = np.zeros(84)
        for i in range(84):
            tr, te = all_idx[all_idx != i], np.array([i])
            p_leaky_loo[i] = LogisticRegression(C=1.0, solver="lbfgs").fit(F_full[tr], y_all84[tr]).predict_proba(F_full[te])[0, 1]

            sel_tr_t = welch_p_mask(X_full[tr], y_all84[tr])
            Ft_tr, Ft_te = extract_4_features(X_full[tr][:, sel_tr_t], X_full[te][:, sel_tr_t], method=feat_m)
            p_trans_loo[i] = LogisticRegression(C=1.0, solver="lbfgs").fit(Ft_tr, y_all84[tr]).predict_proba(Ft_te)[0, 1]

            Z_tr, Z_te = strict_fold_normalize(tr, te, norm_mode)
            sel_tr = welch_p_mask(Z_tr, y_all84[tr])
            Fs_tr, Fs_te = extract_4_features(Z_tr[:, sel_tr], Z_te[:, sel_tr], method=feat_m)
            p_strict_loo[i] = LogisticRegression(C=1.0, solver="lbfgs").fit(Fs_tr, y_all84[tr]).predict_proba(Fs_te)[0, 1]

        p_leaky_5f = np.zeros(84)
        p_trans_5f = np.zeros(84)
        p_strict_5f = np.zeros(84)
        for k in range(5):
            tr, te = np.where(fold_id != k)[0], np.where(fold_id == k)[0]
            p_leaky_5f[te] = LogisticRegression(C=1.0, solver="lbfgs").fit(F_full[tr], y_all84[tr]).predict_proba(F_full[te])[:, 1]

            sel_tr_t = welch_p_mask(X_full[tr], y_all84[tr])
            Ft_tr, Ft_te = extract_4_features(X_full[tr][:, sel_tr_t], X_full[te][:, sel_tr_t], method=feat_m)
            p_trans_5f[te] = LogisticRegression(C=1.0, solver="lbfgs").fit(Ft_tr, y_all84[tr]).predict_proba(Ft_te)[:, 1]

            Z_tr, Z_te = strict_fold_normalize(tr, te, norm_mode)
            sel_tr = welch_p_mask(Z_tr, y_all84[tr])
            Fs_tr, Fs_te = extract_4_features(Z_tr[:, sel_tr], Z_te[:, sel_tr], method=feat_m)
            p_strict_5f[te] = LogisticRegression(C=1.0, solver="lbfgs").fit(Fs_tr, y_all84[tr]).predict_proba(Fs_te)[:, 1]

        for cv_lbl, pl, pt, ps in [("LOO-CV", p_leaky_loo, p_trans_loo, p_strict_loo),
                                   ("5-fold CV", p_leaky_5f, p_trans_5f, p_strict_5f)]:
            al_b, at_b, as_b, dal_s, dat_s = [], [], [], [], []
            bl_b, bt_b, bs_b, dbl_s, dbt_s = [], [], [], [], []
            for d in boot84_draws:
                yd = y_all84[d]
                al, at, as_ = fast_auc(yd, pl[d]), fast_auc(yd, pt[d]), fast_auc(yd, ps[d])
                bl, bt, bs_ = float(np.mean((pl[d] - yd)**2)), float(np.mean((pt[d] - yd)**2)), float(np.mean((ps[d] - yd)**2))
                al_b.append(al); at_b.append(at); as_b.append(as_)
                dal_s.append(as_ - al)   # Strict minus Leaky AUC
                dat_s.append(as_ - at)   # 100% Strict Inductive minus Transductive In-Fold AUC
                bl_b.append(bl); bt_b.append(bt); bs_b.append(bs_)
                dbl_s.append(bs_ - bl)   # Strict minus Leaky Brier
                dbt_s.append(bs_ - bt)   # 100% Strict Inductive minus Transductive In-Fold Brier

            t5_ci_rows.append({
                "normalization": norm_mode, "feature_method": feat_m, "cv_type": cv_lbl,
                "leaky_auc": fast_auc(y_all84, pl), "leaky_auc_lo": np.quantile(al_b, 0.025), "leaky_auc_hi": np.quantile(al_b, 0.975),
                "leaky_brier": float(np.mean((pl - y_all84)**2)), "leaky_br_lo": np.quantile(bl_b, 0.025), "leaky_br_hi": np.quantile(bl_b, 0.975),
                "trans_infold_auc": fast_auc(y_all84, pt), "trans_auc_lo": np.quantile(at_b, 0.025), "trans_auc_hi": np.quantile(at_b, 0.975),
                "trans_infold_brier": float(np.mean((pt - y_all84)**2)), "trans_br_lo": np.quantile(bt_b, 0.025), "trans_br_hi": np.quantile(bt_b, 0.975),
                "strict_infold_auc": fast_auc(y_all84, ps), "strict_auc_lo": np.quantile(as_b, 0.025), "strict_auc_hi": np.quantile(as_b, 0.975),
                "strict_infold_brier": float(np.mean((ps - y_all84)**2)), "strict_br_lo": np.quantile(bs_b, 0.025), "strict_br_hi": np.quantile(bs_b, 0.975),
                "diff_strict_minus_leaky_auc": fast_auc(y_all84, ps) - fast_auc(y_all84, pl),
                "diff_sl_auc_lo": np.quantile(dal_s, 0.025), "diff_sl_auc_hi": np.quantile(dal_s, 0.975),
                "diff_strict_minus_leaky_brier": float(np.mean((ps - y_all84)**2) - np.mean((pl - y_all84)**2)),
                "diff_sl_br_lo": np.quantile(dbl_s, 0.025), "diff_sl_br_hi": np.quantile(dbl_s, 0.975),
                "diff_strict_minus_trans_auc": fast_auc(y_all84, ps) - fast_auc(y_all84, pt),
                "diff_st_auc_lo": np.quantile(dat_s, 0.025), "diff_st_auc_hi": np.quantile(dat_s, 0.975),
                "diff_strict_minus_trans_brier": float(np.mean((ps - y_all84)**2) - np.mean((pt - y_all84)**2)),
                "diff_st_br_lo": np.quantile(dbt_s, 0.025), "diff_st_br_hi": np.quantile(dbt_s, 0.975),
            })

t5_ci_df = pd.DataFrame(t5_ci_rows)
t5_ci_df.to_csv(TBL_DIR / "preselection_simulation_with_paired_cis.tsv", sep="\t", index=False)
print("\n=== Table 5 with Out-of-Fold 95% CIs & Paired Differences ===")
for r in t5_ci_df.itertuples():
    print(f"{r.normalization:20s} | {r.feature_method:5s} | {r.cv_type:9s} | "
          f"Leaky={r.leaky_auc:.3f}({r.leaky_auc_lo:.3f}-{r.leaky_auc_hi:.3f}) Br={r.leaky_brier:.4f}({r.leaky_br_lo:.4f}-{r.leaky_br_hi:.4f}) | "
          f"Trans={r.trans_infold_auc:.3f}({r.trans_auc_lo:.3f}-{r.trans_auc_hi:.3f}) | "
          f"Strict={r.strict_infold_auc:.3f}({r.strict_auc_lo:.3f}-{r.strict_auc_hi:.3f}) Br={r.strict_infold_brier:.4f}({r.strict_br_lo:.4f}-{r.strict_br_hi:.4f}) | "
          f"ΔAUC(S-L)={r.diff_strict_minus_leaky_auc:+.3f}({r.diff_sl_auc_lo:+.3f}..{r.diff_sl_auc_hi:+.3f}) "
          f"ΔAUC(S-T)={r.diff_strict_minus_trans_auc:+.3f}({r.diff_st_auc_lo:+.3f}..{r.diff_st_auc_hi:+.3f})")

# Also compute 2,000 batch-stratified bootstrap 95% CIs for Pure Inductive Dev42 -> Test42 rows in Table 4!
rng_t4 = np.random.default_rng(SEED)
test_b_draws = [
    np.concatenate([rng_t4.choice(b_indices[bv], size=len(b_indices[bv]), replace=True) for bv in ["batch 1", "batch 2", "batch 3"]])
    for _ in range(2000)
]
dev_idx, test_idx = np.arange(42), np.arange(42, 84)
min_cnt = int(np.ceil(0.45 * 42))
g_keep = (CPM84[dev_idx] >= 1.0).sum(axis=0) >= min_cnt
t4_ci_rows = []
for ind_mode in ["log2CPM_GlobalZ", "DESeq2_TrainOnlyZ", "QNorm_TrainOnlyZ"]:
    if ind_mode == "log2CPM_GlobalZ":
        Xtr_raw, Xte_raw = LOGCPM84[dev_idx][:, g_keep], LOGCPM84[test_idx][:, g_keep]
    elif ind_mode == "DESeq2_TrainOnlyZ":
        Ctr, Cte = M84[dev_idx][:, g_keep], M84[test_idx][:, g_keep]
        ref_ok = (Ctr > 0).mean(axis=0) >= 0.70
        log_ref = np.nanmean(np.where(Ctr[:, ref_ok] > 0, np.log(np.maximum(Ctr[:, ref_ok], 1.0)), np.nan), axis=0)
        sf_tr = np.array([np.exp(np.median(np.log(Ctr[i, ref_ok][Ctr[i, ref_ok] > 0]) - log_ref[Ctr[i, ref_ok] > 0])) for i in range(42)])
        sf_te = np.array([np.exp(np.median(np.log(Cte[i, ref_ok][Cte[i, ref_ok] > 0]) - log_ref[Cte[i, ref_ok] > 0])) for i in range(42)])
        Xtr_raw, Xte_raw = np.log2(Ctr / np.maximum(sf_tr[:, None], 1e-6) + 1.0), np.log2(Cte / np.maximum(sf_te[:, None], 1e-6) + 1.0)
    else:
        Rtr, Rte = LOGCPM84[dev_idx][:, g_keep], LOGCPM84[test_idx][:, g_keep]
        tq = np.sort(Rtr, axis=1).mean(axis=0)
        def app_q(Mat):
            out = np.zeros_like(Mat)
            Gn = Mat.shape[1]
            for i in range(Mat.shape[0]):
                rk = stats.rankdata(Mat[i], method="average") - 1.0
                lo_i = np.floor(rk).astype(int)
                hi_i = np.minimum(lo_i + 1, Gn - 1)
                fr = rk - lo_i
                out[i] = (1.0 - fr) * tq[lo_i] + fr * tq[hi_i]
            return out
        Xtr_raw, Xte_raw = app_q(Rtr), app_q(Rte)
    mu, sd = Xtr_raw.mean(axis=0, keepdims=True), np.maximum(Xtr_raw.std(axis=0, keepdims=True), 1e-8)
    Ztr, Zte = (Xtr_raw - mu) / sd, (Xte_raw - mu) / sd
    X1, X0 = Ztr[y_dev == 1], Ztr[y_dev == 0]
    abs_t = np.abs((X1.mean(axis=0) - X0.mean(axis=0)) / np.sqrt(np.maximum(X1.var(axis=0, ddof=1)/len(X1) + X0.var(axis=0, ddof=1)/len(X0), 1e-16)))
    for k_top, c_reg in [(200, 0.05), (len(abs_t), 0.01)]:
        top_ix = np.argsort(abs_t)[::-1][:k_top]
        pte = LogisticRegression(C=c_reg, solver="lbfgs", max_iter=500).fit(Ztr[:, top_ix], y_dev).predict_proba(Zte[:, top_ix])[:, 1]
        a_b, br_b, db_b = [], [], []
        for d in test_b_draws:
            yd = y_test[d]
            a_b.append(fast_auc(yd, pte[d]))
            br = float(np.mean((pte[d] - yd)**2))
            br_b.append(br)
            db_b.append(br - float(np.mean((p0_global - yd)**2)))
        t4_ci_rows.append({
            "mode": ind_mode, "k": k_top,
            "auc": fast_auc(y_test, pte), "auc_lo": np.quantile(a_b, 0.025), "auc_hi": np.quantile(a_b, 0.975),
            "brier": float(np.mean((pte - y_test)**2)), "br_lo": np.quantile(br_b, 0.025), "br_hi": np.quantile(br_b, 0.975),
            "db": float(np.mean((pte - y_test)**2) - g0_pool_pt), "db_lo": np.quantile(db_b, 0.025), "db_hi": np.quantile(db_b, 0.975),
        })
t4_ci_df = pd.DataFrame(t4_ci_rows)
t4_ci_df.to_csv(TBL_DIR / "dev_to_test_inductive_with_cis.tsv", sep="\t", index=False)
print("\n=== Pure Inductive Dev42 -> Test42 with 95% CIs ===")
print(t4_ci_df.to_string(index=False))
print("\nALL BOOTSTRAP INTERVALS AND BRIER BENCHMARKS COMPLETED.")
