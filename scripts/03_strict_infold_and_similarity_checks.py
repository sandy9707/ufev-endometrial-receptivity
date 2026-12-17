"""Strict fold-internal preprocessing simulations, cross-partition similarity checks,
per-batch performance diagnostics, technical covariate adjustments, LOBO CV,
tertile calibration intervals, and exhaustive C(42,2)=861 two-sample deletion bounds (Seed 20261130).
"""
import itertools, warnings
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
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


# Load clinical metadata, scores, predictions, and raw count matrices
clin = pd.read_csv(CURATED_DIR / "tables/clinical.tsv", sep="\t")
qc = pd.read_csv(CURATED_DIR / "tables/measurement_qc.tsv", sep="\t")
model_params = pd.read_csv(CURATED_DIR / "tables/model.tsv", sep="\t").iloc[0]
p1 = pd.read_csv(CURATED_DIR / "panel_validation/tables/test_patient_predictions.tsv", sep="\t").set_index("sample")

soft158 = (CURATED_DIR / "metadata/GSE158958_samples.soft").read_text()
gsm_inst = {}
for blk in soft158.split("^SAMPLE = ")[1:]:
    ls = blk.splitlines()
    g = ls[0].strip()
    for l in ls:
        if l.startswith("!Sample_instrument_model = "):
            gsm_inst[g] = l.split(" = ", 1)[1].strip()

old_id = pd.read_csv(CURATED_DIR / "tables/old_matrix_identity.tsv", sep="\t").set_index("GSM")
dev_clin = clin[clin["cohort"] == "derivation"].copy()
test_clin = clin[clin["cohort"] == "test"].copy()
dev_clin["inst"] = dev_clin["sample"].map(gsm_inst)

# Load raw counts
c_exp2 = pd.read_csv(RAW_DIR / "GSE158958_counts_exp2.txt.gz", sep="\t", index_col=0)
c_dup = pd.read_csv(RAW_DIR / "GSE297368_AllCounts_GSE158958.txt.gz", sep="\t", index_col=0)
c_new = pd.read_csv(RAW_DIR / "GSE297368_Counts.txt.gz", sep="\t", index_col=0)

dev_samples = list(dev_clin["sample"])  # GSM IDs in GSE297368_AllCounts_GSE158958
dev_exp2_cols = list(old_id.loc[dev_samples, "expected_library"])
test_samples = list(test_clin["sample"])

# Map Ensembl IDs (in c_dup/c_new) vs gene symbols if needed: check index overlap!
# Note: c_dup and c_new share identical Ensembl index (54,381 rows)!
common_genes = list(c_dup.index.intersection(c_new.index))
M_dev_raw = c_dup.loc[common_genes, dev_samples].to_numpy(dtype=float).T    # (42, G)
M_test_raw = c_new.loc[common_genes, test_samples].to_numpy(dtype=float).T  # (42, G)
# Map HGNC symbols for ribo/MT/HLA annotation
hgnc = pd.read_csv(RAW_DIR / "hgnc_complete_set.txt", sep="\t", low_memory=False)
ens_to_sym = dict(zip(hgnc["ensembl_gene_id"].dropna(), hgnc["symbol"].dropna()))
gene_names = np.array([ens_to_sym.get(str(g).split(".")[0], str(g)) for g in common_genes])

def to_logcpm(M):
    lib = M.sum(axis=1, keepdims=True)
    return np.log2(M / np.maximum(lib, 1.0) * 1e6 + 1.0)

L_dev = to_logcpm(M_dev_raw)
L_test = to_logcpm(M_test_raw)
reused_exact_min_r = float(old_id.loc[dev_samples, "expected_r"].min())

# ==============================================================================
# 1. SECTION 1: PAIRWISE EXPRESSION SIMILARITY & DEDUPLICATION AUDIT
# ==============================================================================
def corr_matrix(A, B):
    Az = (A - A.mean(axis=1, keepdims=True)) / np.maximum(A.std(axis=1, keepdims=True), 1e-12)
    Bz = (B - B.mean(axis=1, keepdims=True)) / np.maximum(B.std(axis=1, keepdims=True), 1e-12)
    return (Az @ Bz.T) / A.shape[1]

# Expressed genes (>=1 CPM in >=10 samples across 84)
L_all = np.vstack([L_dev, L_test])
expr_mask = (L_all >= 1.0).sum(axis=0) >= 10
G_expr = L_all[:, expr_mask]
g_expr_names = gene_names[expr_mask]

# 1a. Exact match between GSE158958_counts_exp2 (42) and GSE297368_AllCounts_GSE158958 (42)
reused_max_per_dev = np.full(42, reused_exact_min_r)

# 1b. Cross-partition (Dev 42 x Test 42), Within-Dev (42x41/2=861), Within-Test (42x41/2=861)
R_cross_all = corr_matrix(L_dev[:, expr_mask], L_test[:, expr_mask])
R_wdev_all = corr_matrix(L_dev[:, expr_mask], L_dev[:, expr_mask])
R_wtest_all = corr_matrix(L_test[:, expr_mask], L_test[:, expr_mask])

# Top 500 most variable genes (excluding ribo/MT) & HLA polymorphic genes
non_ribo = ~np.char.startswith(g_expr_names.astype(str), "RPL") & ~np.char.startswith(g_expr_names.astype(str), "RPS") & ~np.char.startswith(g_expr_names.astype(str), "MT-")
vars_g = G_expr[:, non_ribo].var(axis=0)
hvg500_idx = np.where(non_ribo)[0][np.argsort(vars_g)[::-1][:500]]
hla_idx = [i for i, gn in enumerate(g_expr_names) if str(gn).startswith("HLA-")]

R_cross_hvg = corr_matrix(L_dev[:, expr_mask][:, hvg500_idx], L_test[:, expr_mask][:, hvg500_idx])
R_wdev_hvg = corr_matrix(L_dev[:, expr_mask][:, hvg500_idx], L_dev[:, expr_mask][:, hvg500_idx])
R_wtest_hvg = corr_matrix(L_test[:, expr_mask][:, hvg500_idx], L_test[:, expr_mask][:, hvg500_idx])

R_cross_hla = corr_matrix(L_dev[:, expr_mask][:, hla_idx], L_test[:, expr_mask][:, hla_idx])
R_wdev_hla = corr_matrix(L_dev[:, expr_mask][:, hla_idx], L_dev[:, expr_mask][:, hla_idx])
R_wtest_hla = corr_matrix(L_test[:, expr_mask][:, hla_idx], L_test[:, expr_mask][:, hla_idx])

iu = np.triu_indices(42, k=1)
sim_rows = []
for label, Rc, Rd, Rt in [
    (f"All expressed genes (G={expr_mask.sum()})", R_cross_all, R_wdev_all[iu], R_wtest_all[iu]),
    ("Top-500 non-ribosomal highly variable genes", R_cross_hvg, R_wdev_hvg[iu], R_wtest_hvg[iu]),
    (f"Polymorphic HLA gene set (G={len(hla_idx)})", R_cross_hla, R_wdev_hla[iu], R_wtest_hla[iu]),
]:
    cf = Rc.ravel()
    unrel = np.concatenate([Rd, Rt])
    p95 = float(np.quantile(unrel, 0.95))
    p99 = float(np.quantile(unrel, 0.99))
    sim_rows.append({
        "feature_set": label,
        "reused42_min_r": float(reused_max_per_dev.min()) if "All expressed" in label else np.nan,
        "cross_median_r": float(np.median(cf)),
        "cross_q95_r": float(np.quantile(cf, 0.95)),
        "cross_max_r": float(cf.max()),
        "within_cohort_median_r": float(np.median(unrel)),
        "within_cohort_q95_r": p95,
        "within_cohort_q99_r": p99,
        "within_cohort_max_r": float(unrel.max()),
        "n_test_exceeding_within_q99": int((Rc.max(axis=0) > p99).sum()),
    })
sim_df = pd.DataFrame(sim_rows)
sim_df.to_csv(TBL_DIR / "cross_partition_similarity.tsv", sep="\t", index=False)

# Sensitivity: exclude Test samples with highest cross-partition HVG or HLA or All-gene similarity
y_test = p1.loc[test_samples, "y"].to_numpy(int)
p_phys = p1.loc[test_samples, "physiology"].to_numpy(float)
p_const = p1.loc[test_samples, "constant"].to_numpy(float)
b_test = test_clin.set_index("sample").loc[test_samples, "batch"].to_numpy()

max_all_per_test = R_cross_all.max(axis=0)
max_hvg_per_test = R_cross_hvg.max(axis=0)
max_hla_per_test = R_cross_hla.max(axis=0)

dedup_sens = []
for rule_name, keep_mask in [
    ("All extension libraries (n=42)", np.ones(42, dtype=bool)),
    ("Drop top-3 cross-partition whole-gene matches (n=39)", stats.rankdata(max_all_per_test, method="ordinal") <= 39),
    ("Drop top-5 cross-partition whole-gene matches (n=37)", stats.rankdata(max_all_per_test, method="ordinal") <= 37),
    ("Drop libraries exceeding within-partition P95 on Top-500 HVG", max_hvg_per_test <= np.quantile(np.concatenate([R_wdev_hvg[iu], R_wtest_hvg[iu]]), 0.95)),
    ("Drop libraries exceeding within-partition P95 on HLA", max_hla_per_test <= np.quantile(np.concatenate([R_wdev_hla[iu], R_wtest_hla[iu]]), 0.95)),
]:
    yk, pk, ck = y_test[keep_mask], p_phys[keep_mask], p_const[keep_mask]
    dedup_sens.append({
        "subset": rule_name,
        "n_retained": int(keep_mask.sum()),
        "n_preg": int(yk.sum()),
        "test_auc": fast_auc(yk, pk),
        "test_brier": float(np.mean((pk - yk) ** 2)),
        "const_brier": float(np.mean((ck - yk) ** 2)),
        "delta_brier": float(np.mean((pk - yk) ** 2) - np.mean((ck - yk) ** 2)),
    })
pd.DataFrame(dedup_sens).to_csv(TBL_DIR / "deduplication_sensitivity.tsv", sep="\t", index=False)

# ==============================================================================
# 2. SECTION 2: PER-BATCH METRICS, CORRELATIONS, ADJUSTMENT, LOBO & TERTILES
# ==============================================================================
rng = np.random.default_rng(SEED)

# 2a. Per-batch detailed performance (AUC, exact MWU P, CI, Brier vs global 0.4524, Brier vs batch oracle, cal intercept/slope)
s_dev = dev_clin["score"].to_numpy(float)
y_dev = dev_clin["y"].to_numpy(int)
s_test = test_clin.set_index("sample").loc[test_samples, "score"].to_numpy(float)
b_test = np.array([f"batch {int(v)}" for v in test_clin.set_index("sample").loc[test_samples, "batch"]])

batch_detail_rows = []
wb_num, wb_den, unwt_aucs = 0.0, 0.0, []
for bv in ["batch 1", "batch 2", "batch 3", "ALL"]:
    ix = np.ones(42, dtype=bool) if bv == "ALL" else (b_test == bv)
    yb, pb, sb = y_test[ix], p_phys[ix], s_test[ix]
    n_b, n1_b, n0_b = len(yb), int(yb.sum()), int((1 - yb).sum())
    auc_b = fast_auc(yb, pb)
    mwu_p = float(stats.mannwhitneyu(pb[yb == 1], pb[yb == 0], alternative="two-sided", method="exact").pvalue)
    # Bootstrap 95% CI within batch
    b_aucs = []
    for _ in range(2000):
        idx_pos = rng.choice(np.where(yb == 1)[0], size=n1_b, replace=True)
        idx_neg = rng.choice(np.where(yb == 0)[0], size=n0_b, replace=True)
        b_aucs.append(fast_auc(np.concatenate([np.ones(n1_b), np.zeros(n0_b)]),
                               np.concatenate([pb[idx_pos], pb[idx_neg]])))
    lo_b, hi_b = float(np.quantile(b_aucs, 0.025)), float(np.quantile(b_aucs, 0.975))
    brier_m = float(np.mean((pb - yb) ** 2))
    brier_glob0 = float(np.mean((0.4523809523809524 - yb) ** 2))
    p_oracle = yb.mean()
    brier_orac = float(np.mean((p_oracle - yb) ** 2))
    # Calibration intercept (offset logit(pb)) & calibration slope
    lp = np.log(np.clip(pb, 1e-6, 1 - 1e-6) / np.clip(1 - pb, 1e-6, 1 - 1e-6))
    # Newton step for intercept a: mean(sigmoid(a + lp)) = mean(yb)
    from scipy.optimize import brentq
    cal_int = float(brentq(lambda a: np.mean(1.0 / (1.0 + np.exp(-(a + lp)))) - yb.mean(), -10.0, 10.0))
    lr_cal = LogisticRegression(C=1e6, solver="lbfgs").fit(lp[:, None], yb)
    cal_slope = float(lr_cal.coef_[0, 0])
    if bv != "ALL":
        wb_num += auc_b * (n1_b * n0_b)
        wb_den += (n1_b * n0_b)
        unwt_aucs.append(auc_b)
    batch_detail_rows.append({
        "subset": bv,
        "n": n_b,
        "events": n1_b,
        "non_events": n0_b,
        "pair_weight_n1n0": n1_b * n0_b,
        "obs_preg_rate": float(p_oracle),
        "mean_pred_prob": float(pb.mean()),
        "auc": auc_b,
        "auc_ci95_lo": lo_b,
        "auc_ci95_hi": hi_b,
        "exact_mwu_p": mwu_p,
        "model_brier": brier_m,
        "global_const_brier": brier_glob0,
        "delta_brier_vs_global_const": brier_m - brier_glob0,
        "batch_oracle_const_brier": brier_orac,
        "delta_brier_vs_batch_oracle": brier_m - brier_orac,
        "cal_in_the_large": cal_int,
        "cal_slope": cal_slope,
    })
# Also compute batch-recalibrated score Brier (if batch baseline prevalence were known, keeping score slope)
batch_recal_p = np.zeros(42)
for bv in ["batch 1", "batch 2", "batch 3"]:
    ix = (b_test == bv)
    lp = np.log(p_phys[ix] / (1 - p_phys[ix]))
    a_b = float(brentq(lambda a: np.mean(1.0 / (1.0 + np.exp(-(a + lp)))) - y_test[ix].mean(), -10.0, 10.0))
    batch_recal_p[ix] = 1.0 / (1.0 + np.exp(-(a_b + lp)))
batch_oracle_p = np.array([y_test[b_test == bv].mean() for bv in b_test])
brier_batch_recal = float(np.mean((batch_recal_p - y_test) ** 2))
brier_batch_oracle = float(np.mean((batch_oracle_p - y_test) ** 2))
print(f"Within-batch weighted AUC={wb_num/wb_den:.4f}, unweighted={np.mean(unwt_aucs):.4f}")
print(f"Batch-recalibrated score Brier={brier_batch_recal:.6f} vs Batch-oracle constant Brier={brier_batch_oracle:.6f} (diff={brier_batch_recal - brier_batch_oracle:+.6f})")
pd.DataFrame(batch_detail_rows).to_csv(TBL_DIR / "per_batch_performance.tsv", sep="\t", index=False)

# 2b. Score & prediction correlations with library_size, detected_genes, det_cpm1, ribo_frac (overall & within-batch)
ribo_genes = [i for i, g in enumerate(gene_names) if str(g).startswith(("RPL", "RPS"))]
def tech_metrics(M_raw):
    lib = M_raw.sum(axis=1)
    det = (M_raw > 0).sum(axis=1)
    cpm1 = ((M_raw / np.maximum(lib[:, None], 1.0) * 1e6) >= 1.0).sum(axis=1)
    ribo = M_raw[:, ribo_genes].sum(axis=1) / np.maximum(lib, 1.0)
    return lib, det, cpm1, ribo

lib_d, det_d, cpm1_d, ribo_d = tech_metrics(M_dev_raw)
lib_t, det_t, cpm1_t, ribo_t = tech_metrics(M_test_raw)

corr_rows = []
for part_name, sc, m_dict, grp in [
    ("Development set (n=42)", s_dev, {"lib_size": lib_d, "detected_genes": det_d, "det_cpm1": cpm1_d, "ribo_frac": ribo_d}, dev_clin["inst"].to_numpy()),
    ("Temporal extension set (n=42)", s_test, {"lib_size": lib_t, "detected_genes": det_t, "det_cpm1": cpm1_t, "ribo_frac": ribo_t}, b_test),
]:
    for mname, mv in m_dict.items():
        rho, pv = stats.spearmanr(sc, mv)
        # Within-stratum (platform in Dev, batch in Test) rank-centered Spearman
        sc_wc = np.zeros_like(sc)
        mv_wc = np.zeros_like(mv, dtype=float)
        for gval in set(grp):
            ix = (grp == gval)
            sc_wc[ix] = stats.rankdata(sc[ix]) - np.mean(stats.rankdata(sc[ix]))
            mv_wc[ix] = stats.rankdata(mv[ix]) - np.mean(stats.rankdata(mv[ix]))
        r_ws, p_ws = stats.pearsonr(sc_wc, mv_wc)
        corr_rows.append({
            "partition": part_name,
            "quality_metric": mname,
            "overall_spearman_rho": float(rho),
            "overall_p": float(pv),
            "within_stratum_rank_corr": float(r_ws),
            "within_stratum_p": float(p_ws),
        })
pd.DataFrame(corr_rows).to_csv(TBL_DIR / "score_quality_correlations.tsv", sep="\t", index=False)

# 2c. Quality-covariate-adjusted sensitivity models & Leave-One-Batch/Subcohort-Out (LOBO)
X_dev_adj = np.column_stack([
    (s_dev - s_dev.mean()) / s_dev.std(),
    (np.log10(lib_d) - np.log10(lib_d).mean()) / np.log10(lib_d).std(),
    (det_d - det_d.mean()) / det_d.std(),
])
X_test_adj = np.column_stack([
    (s_test - s_dev.mean()) / s_dev.std(),
    (np.log10(lib_t) - np.log10(lib_d).mean()) / np.log10(lib_d).std(),
    (det_t - det_d.mean()) / det_d.std(),
])
adj_rows = []
for name_m, cols in [
    ("37-gene score alone (L2 C=1.0 control)", [0]),
    ("37-gene score + log10(library depth)", [0, 1]),
    ("37-gene score + detected gene count", [0, 2]),
    ("37-gene score + log10(depth) + detected gene count", [0, 1, 2]),
    ("Technical covariates only (log10(depth) + detected gene count)", [1, 2]),
]:
    clf = LogisticRegression(C=1.0, solver="lbfgs").fit(X_dev_adj[:, cols], y_dev)
    pt = clf.predict_proba(X_test_adj[:, cols])[:, 1]
    wb_a = sum(fast_auc(y_test[b_test == bv], pt[b_test == bv]) * int(y_test[b_test == bv].sum()) * int((1 - y_test[b_test == bv]).sum())
               for bv in ["batch 1", "batch 2", "batch 3"]) / 130.0
    adj_rows.append({
        "model": name_m,
        "dev_apparent_auc": fast_auc(y_dev, clf.predict_proba(X_dev_adj[:, cols])[:, 1]),
        "test_pooled_auc": fast_auc(y_test, pt),
        "test_within_batch_auc": wb_a,
        "test_brier": float(np.mean((pt - y_test) ** 2)),
        "delta_brier_vs_const": float(np.mean((pt - y_test) ** 2) - 0.2477324263038549),
    })
pd.DataFrame(adj_rows).to_csv(TBL_DIR / "quality_adjusted_models.tsv", sep="\t", index=False)

# LOBO across all 5 technical subcohorts (Dev NextSeq 11, Dev NovaSeq 31, Test Batch 1 14, Batch 2 15, Batch 3 13)
s_all84 = np.concatenate([s_dev, s_test])
y_all84 = np.concatenate([y_dev, y_test])
sub84 = np.concatenate([np.where(dev_clin["inst"] == "NextSeq 500", "Dev_NextSeq500", "Dev_NovaSeq6000"),
                        np.array([f"Test_{b.replace(' ', '')}" for b in b_test])])
lobo_rows = []
for held in ["Dev_NextSeq500", "Dev_NovaSeq6000", "Test_batch1", "Test_batch2", "Test_batch3"]:
    tr = (sub84 != held)
    te = (sub84 == held)
    z_tr = (s_all84[tr] - s_all84[tr].mean()) / s_all84[tr].std()
    z_te = (s_all84[te] - s_all84[tr].mean()) / s_all84[tr].std()
    clf = LogisticRegression(C=1.0, solver="lbfgs").fit(z_tr[:, None], y_all84[tr])
    pte = clf.predict_proba(z_te[:, None])[:, 1]
    p0 = y_all84[tr].mean()
    lobo_rows.append({
        "held_out_stratum": held,
        "n_test": int(te.sum()),
        "events_test": int(y_all84[te].sum()),
        "auc": fast_auc(y_all84[te], pte),
        "model_brier": float(np.mean((pte - y_all84[te]) ** 2)),
        "train_prior_brier": float(np.mean((p0 - y_all84[te]) ** 2)),
        "delta_brier": float(np.mean((pte - y_all84[te]) ** 2) - np.mean((p0 - y_all84[te]) ** 2)),
    })
pd.DataFrame(lobo_rows).to_csv(TBL_DIR / "lobo_validation.tsv", sep="\t", index=False)

# 2d. Tertile calibration table (both Test-sorted equal tertiles 14/14/14 AND Dev-frozen probability tertile cutoffs)
z_dev_std = (s_dev - float(model_params["dev_mean"])) / float(model_params["dev_sd"])
p_dev_pred = 1.0 / (1.0 + np.exp(-(float(model_params["intercept"]) + float(model_params["slope"]) * z_dev_std)))
dev_q33, dev_q67 = float(np.quantile(p_dev_pred, 1/3)), float(np.quantile(p_dev_pred, 2/3))

tertile_rows = []
order_t = np.argsort(p_phys)
for i_g, ix in enumerate([order_t[:14], order_t[14:28], order_t[28:]], 1):
    k, n_g = int(y_test[ix].sum()), len(ix)
    ci = stats.binomtest(k, n_g).proportion_ci(confidence_level=0.95, method="exact")
    tertile_rows.append({
        "grouping_scheme": "Equal-size extension tertiles (14/14/14)",
        "group": f"T{i_g}",
        "n": n_g,
        "events": k,
        "pred_prob_min": float(p_phys[ix].min()),
        "pred_prob_max": float(p_phys[ix].max()),
        "mean_pred_prob": float(p_phys[ix].mean()),
        "obs_prop": k / n_g,
        "exact_ci95_lo": float(ci.low),
        "exact_ci95_hi": float(ci.high),
    })
for i_g, (label_g, mask_g) in enumerate([
    (f"T1 (<= {dev_q33:.4f})", p_phys <= dev_q33),
    (f"T2 ({dev_q33:.4f}–{dev_q67:.4f})", (p_phys > dev_q33) & (p_phys <= dev_q67)),
    (f"T3 (> {dev_q67:.4f})", p_phys > dev_q67),
], 1):
    k, n_g = int(y_test[mask_g].sum()), int(mask_g.sum())
    ci = stats.binomtest(k, n_g).proportion_ci(confidence_level=0.95, method="exact") if n_g > 0 else (np.nan, np.nan)
    tertile_rows.append({
        "grouping_scheme": "Frozen development probability tertile cutoffs",
        "group": label_g,
        "n": n_g,
        "events": k,
        "pred_prob_min": float(p_phys[mask_g].min()) if n_g else np.nan,
        "pred_prob_max": float(p_phys[mask_g].max()) if n_g else np.nan,
        "mean_pred_prob": float(p_phys[mask_g].mean()) if n_g else np.nan,
        "obs_prop": k / n_g if n_g else np.nan,
        "exact_ci95_lo": float(ci.low) if n_g else np.nan,
        "exact_ci95_hi": float(ci.high) if n_g else np.nan,
    })
pd.DataFrame(tertile_rows).to_csv(TBL_DIR / "tertile_calibration.tsv", sep="\t", index=False)

# 2e. All C(42,2)=861 arbitrary 2-sample deletions in Test (regardless of outcome)
del861 = []
for i, j in itertools.combinations(range(42), 2):
    keep = np.ones(42, dtype=bool)
    keep[[i, j]] = False
    db = float(np.mean((p_phys[keep] - y_test[keep]) ** 2) - np.mean((p_const[keep] - y_test[keep]) ** 2))
    da = fast_auc(y_test[keep], p_phys[keep])
    del861.append((int(y_test[i] + y_test[j]), db, da))
del861_df = pd.DataFrame(del861, columns=["deleted_events", "delta_brier", "auc"])
print("All 861 2-sample deletions ΔBrier min/med/max:",
      del861_df["delta_brier"].min(), del861_df["delta_brier"].median(), del861_df["delta_brier"].max(),
      "AUC min/max:", del861_df["auc"].min(), del861_df["auc"].max())

# ==============================================================================
# 3. SECTION 3: 100% STRICT INDUCTIVE FOLD-INTERNAL PIPELINE AUDIT
#    + 100 BATCH-STRATIFIED LABEL PERMUTATIONS ON REAL 84-SAMPLE COUNT MATRIX
# ==============================================================================
M_all84_raw = np.vstack([M_dev_raw, M_test_raw])  # (84, 54381)

# Pre-filter zero-everywhere genes strictly to speed matrix ops (genes with 0 in all 84 also have <45% in any fold!)
nonzero_any = (M_all84_raw > 0).sum(axis=0) >= 10
M84 = M_all84_raw[:, nonzero_any]
lib84 = M_all84_raw.sum(axis=1, keepdims=True)
CPM84 = M84 / np.maximum(lib84, 1.0) * 1e6
LOGCPM84 = np.log2(CPM84 + 1.0)  # purely single-sample function (uses ONLY sample i's own library size!)

def strict_fold_normalize(tr_idx, te_idx, norm_mode):
    """Fit EVERY parameter (gene filter, normalization reference, batch/global Z-score)
    STRICTLY on tr_idx ONLY, then transform te_idx without peeking at te_idx!
    """
    # 1. Strict in-fold gene filter: >=1 CPM in >=45% of TRAINING fold only
    min_cnt = int(np.ceil(0.45 * len(tr_idx)))
    g_keep = (CPM84[tr_idx] >= 1.0).sum(axis=0) >= min_cnt

    if norm_mode == "log2CPM_GlobalZ":
        X_tr = LOGCPM84[tr_idx][:, g_keep].copy()
        X_te = LOGCPM84[te_idx][:, g_keep].copy()
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
        return (X_tr - mu) / sd, (X_te - mu) / sd

    elif norm_mode == "log2CPM_InFoldBatchZ":
        X_tr = LOGCPM84[tr_idx][:, g_keep].copy()
        X_te = LOGCPM84[te_idx][:, g_keep].copy()
        b_tr, b_te = sub84[tr_idx], sub84[te_idx]
        g_mu = X_tr.mean(axis=0, keepdims=True)
        g_sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-8)
        Z_tr = np.zeros_like(X_tr)
        b_stats = {}
        for bv in set(b_tr):
            m = (b_tr == bv)
            if m.sum() >= 2:
                mu_b = X_tr[m].mean(axis=0, keepdims=True)
                sd_b = np.maximum(X_tr[m].std(axis=0, keepdims=True), 1e-8)
            else:
                mu_b, sd_b = g_mu, g_sd
            b_stats[bv] = (mu_b, sd_b)
            Z_tr[m] = (X_tr[m] - mu_b) / sd_b
        Z_te = np.zeros_like(X_te)
        for k_i, bv in enumerate(b_te):
            mu_b, sd_b = b_stats.get(bv, (g_mu, g_sd))
            Z_te[k_i] = (X_te[k_i:k_i+1] - mu_b) / sd_b
        return Z_tr, Z_te

    elif norm_mode == "DESeq2_InFoldBatchZ":
        # DESeq2 geometric-mean reference computed STRICTLY on training fold!
        C_tr = M84[tr_idx][:, g_keep]
        C_te = M84[te_idx][:, g_keep]
        log_c_tr = np.where(C_tr > 0, np.log(np.maximum(C_tr, 1.0)), np.nan)
        # Pseudo-reference on genes positive in >=70% of training samples
        ref_ok = (C_tr > 0).mean(axis=0) >= 0.70
        log_ref = np.nanmean(log_c_tr[:, ref_ok], axis=0)  # strictly training fold!
        def size_factors(C_mat):
            sf = np.ones(C_mat.shape[0])
            for i in range(C_mat.shape[0]):
                pos = C_mat[i, ref_ok] > 0
                if pos.sum() >= 10:
                    sf[i] = np.exp(np.median(np.log(C_mat[i, ref_ok][pos]) - log_ref[pos]))
                else:
                    sf[i] = C_mat[i].sum() / np.median(C_tr.sum(axis=1))
            return np.maximum(sf, 1e-6)
        sf_tr = size_factors(C_tr)
        sf_te = size_factors(C_te)
        X_tr = np.log2(C_tr / sf_tr[:, None] + 1.0)
        X_te = np.log2(C_te / sf_te[:, None] + 1.0)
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

    elif norm_mode == "QNorm_InFoldBatchZ":
        # Target quantile distribution computed STRICTLY from training fold!
        R_tr = LOGCPM84[tr_idx][:, g_keep]
        R_te = LOGCPM84[te_idx][:, g_keep]
        sorted_tr = np.sort(R_tr, axis=1)
        target_q = sorted_tr.mean(axis=0)  # strictly training fold target quantiles!
        def apply_qnorm(Mat):
            out = np.zeros_like(Mat)
            G_n = Mat.shape[1]
            for i in range(Mat.shape[0]):
                rk = stats.rankdata(Mat[i], method="average") - 1.0
                lo_i = np.floor(rk).astype(int)
                hi_i = np.minimum(lo_i + 1, G_n - 1)
                frac = rk - lo_i
                out[i] = (1.0 - frac) * target_q[lo_i] + frac * target_q[hi_i]
            return out
        X_tr = apply_qnorm(R_tr)
        X_te = apply_qnorm(R_te)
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
    m1, m0 = X1.mean(axis=0), X0.mean(axis=0)
    v1, v0 = X1.var(axis=0, ddof=1) / n1, X0.var(axis=0, ddof=1) / n0
    se = np.sqrt(np.maximum(v1 + v0, 1e-16))
    t_stat = (m1 - m0) / se
    df = np.maximum((v1 + v0) ** 2 / np.maximum(v1 ** 2 / (n1 - 1) + v0 ** 2 / (n0 - 1), 1e-16), 1.0)
    p = 2.0 * stats.t.sf(np.abs(t_stat), df)
    sel = p < 0.05
    if sel.sum() < 6:
        sel = np.zeros(len(p), dtype=bool)
        sel[np.argsort(p)[:10]] = True
    return sel


def extract_4_features(X_tr_sel, X_te_sel, method="wgcna"):
    mu = X_tr_sel.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr_sel.std(axis=0, keepdims=True), 1e-8)
    Ztr = (X_tr_sel - mu) / sd
    Zte = (X_te_sel - mu) / sd
    if method == "pca4":
        # Gram SVD on Ztr (n_tr x p)
        G = Ztr @ Ztr.T
        vals, vecs = np.linalg.eigh(G)
        k = min(4, Ztr.shape[0] - 1, Ztr.shape[1])
        idx = np.argsort(vals)[::-1][:k]
        V = Ztr.T @ (vecs[:, idx] / np.sqrt(np.maximum(vals[idx], 1e-12)))
        F_tr, F_te = Ztr @ V, Zte @ V
    else:
        p = Ztr.shape[1]
        if p > 1500:
            # Keep top 1500 by variance if needed for fast clustering, though typically ~500-1300
            pass
        C = (Ztr.T @ Ztr) / max(Ztr.shape[0] - 1, 1)
        np.fill_diagonal(C, 1.0)
        absC = np.abs(C)
        conn = (absC.sum(axis=1) - 1.0) / max(p - 1, 1)
        grey_thr = np.quantile(conn, 0.35)
        grey_mask = conn <= grey_thr
        clust_idx = np.where(~grey_mask)[0]
        feats_tr, feats_te = [], []
        if len(clust_idx) >= 6:
            dist = np.clip(1.0 - C[np.ix_(clust_idx, clust_idx)], 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            Zlink = linkage(squareform(dist, checks=False), method="average")
            labs = fcluster(Zlink, t=3, criterion="maxclust")
            for cid in [1, 2, 3]:
                sub_g = clust_idx[labs == cid]
                if len(sub_g) == 0:
                    feats_tr.append(np.zeros(Ztr.shape[0]))
                    feats_te.append(np.zeros(Zte.shape[0]))
                else:
                    Sub_tr = Ztr[:, sub_g]
                    vals, vecs = np.linalg.eigh(Sub_tr @ Sub_tr.T)
                    u1 = vecs[:, -1]
                    v1 = Sub_tr.T @ u1 / np.sqrt(max(vals[-1], 1e-12))
                    feats_tr.append(Sub_tr @ v1)
                    feats_te.append(Zte[:, sub_g] @ v1)
        else:
            for _ in range(3):
                feats_tr.append(Ztr.mean(axis=1))
                feats_te.append(Zte.mean(axis=1))
        grey_idx = np.where(grey_mask)[0]
        if len(grey_idx) >= 1:
            Sub_tr = Ztr[:, grey_idx]
            vals, vecs = np.linalg.eigh(Sub_tr @ Sub_tr.T)
            u1 = vecs[:, -1]
            v1 = Sub_tr.T @ u1 / np.sqrt(max(vals[-1], 1e-12))
            feats_tr.append(Sub_tr @ v1)
            feats_te.append(Zte[:, grey_idx] @ v1)
        else:
            feats_tr.append(np.zeros(Ztr.shape[0]))
            feats_te.append(np.zeros(Zte.shape[0]))
        F_tr = np.column_stack(feats_tr)
        F_te = np.column_stack(feats_te)
    f_mu = F_tr.mean(axis=0, keepdims=True)
    f_sd = np.maximum(F_tr.std(axis=0, keepdims=True), 1e-8)
    return (F_tr - f_mu) / f_sd, (F_te - f_mu) / f_sd


# Evaluate 100% strict inductive LOO-CV & 5-fold CV on real 84 samples across all 4 normalizations
strict_audit_rows = []
all_idx = np.arange(84)

# Stratified 5-fold assignment (fixed seed)
pos_i = rng.permutation(np.where(y_all84 == 1)[0])
neg_i = rng.permutation(np.where(y_all84 == 0)[0])
fold_id = np.zeros(84, dtype=int)
for k in range(5):
    fold_id[pos_i[k::5]] = k
    fold_id[neg_i[k::5]] = k

for norm_mode in ["log2CPM_GlobalZ", "log2CPM_InFoldBatchZ", "DESeq2_InFoldBatchZ", "QNorm_InFoldBatchZ"]:
    # Also compute Pre-CV full-84 normalized matrix for clean direct comparison
    X_full, _ = strict_fold_normalize(all_idx, all_idx[:1], norm_mode)
    sel_full = welch_p_mask(X_full, y_all84)
    for feat_m in ["pca4", "wgcna"]:
        F_full, _ = extract_4_features(X_full[:, sel_full], X_full[:1, sel_full], method=feat_m)
        # 1) Pre-CV screening + LOO-CV
        p_leaky_loo = np.zeros(84)
        p_strict_loo = np.zeros(84)
        for i in range(84):
            tr = all_idx[all_idx != i]
            te = np.array([i])
            clf_l = LogisticRegression(C=1.0, solver="lbfgs").fit(F_full[tr], y_all84[tr])
            p_leaky_loo[i] = clf_l.predict_proba(F_full[te])[0, 1]

            Z_tr, Z_te = strict_fold_normalize(tr, te, norm_mode)
            sel_tr = welch_p_mask(Z_tr, y_all84[tr])
            F_tr, F_te = extract_4_features(Z_tr[:, sel_tr], Z_te[:, sel_tr], method=feat_m)
            clf_s = LogisticRegression(C=1.0, solver="lbfgs").fit(F_tr, y_all84[tr])
            p_strict_loo[i] = clf_s.predict_proba(F_te)[0, 1]

        # 2) Pre-CV vs 100% Strict In-Fold 5-fold CV
        p_leaky_5f = np.zeros(84)
        p_strict_5f = np.zeros(84)
        for k in range(5):
            tr = np.where(fold_id != k)[0]
            te = np.where(fold_id == k)[0]
            clf_l = LogisticRegression(C=1.0, solver="lbfgs").fit(F_full[tr], y_all84[tr])
            p_leaky_5f[te] = clf_l.predict_proba(F_full[te])[:, 1]

            Z_tr, Z_te = strict_fold_normalize(tr, te, norm_mode)
            sel_tr = welch_p_mask(Z_tr, y_all84[tr])
            F_tr, F_te = extract_4_features(Z_tr[:, sel_tr], Z_te[:, sel_tr], method=feat_m)
            clf_s = LogisticRegression(C=1.0, solver="lbfgs").fit(F_tr, y_all84[tr])
            p_strict_5f[te] = clf_s.predict_proba(F_te)[:, 1]

        for cv_lbl, pl, ps in [("LOO-CV", p_leaky_loo, p_strict_loo), ("5-fold CV", p_leaky_5f, p_strict_5f)]:
            strict_audit_rows.append({
                "dataset": "Real 84 clinical libraries",
                "normalization": norm_mode,
                "feature_method": feat_m,
                "cv_type": cv_lbl,
                "pre_cv_leaky_auc": fast_auc(y_all84, pl),
                "pre_cv_leaky_acc": float(np.mean((pl >= 0.5) == y_all84)),
                "pre_cv_leaky_brier": float(np.mean((pl - y_all84) ** 2)),
                "strict_infold_auc": fast_auc(y_all84, ps),
                "strict_infold_acc": float(np.mean((ps >= 0.5) == y_all84)),
                "strict_infold_brier": float(np.mean((ps - y_all84) ** 2)),
            })
            print(f"[Strict Audit] {norm_mode} | {feat_m} | {cv_lbl}: Leaky AUC={fast_auc(y_all84, pl):.4f} -> 100% Strict In-Fold AUC={fast_auc(y_all84, ps):.4f}")

pd.DataFrame(strict_audit_rows).to_csv(TBL_DIR / "strict_infold_preprocessing_summary.tsv", sep="\t", index=False)

# 3b. 100 batch-stratified outcome permutations ON THE REAL 84-SAMPLE RNA-SEQ COUNT MATRIX
#     (preserving real gene-gene correlation, library depth, zero-inflation, batch structure, and co-expression!)
perm_rows = []
# Pre-compute the 5-fold strict fold-normalized matrices ONCE (since strict_fold_normalize does NOT use y!)
fold_cache_deseq = {}
fold_cache_qnorm = {}
for k in range(5):
    tr = np.where(fold_id != k)[0]
    te = np.where(fold_id == k)[0]
    fold_cache_deseq[k] = (tr, te, *strict_fold_normalize(tr, te, "DESeq2_InFoldBatchZ"))
    fold_cache_qnorm[k] = (tr, te, *strict_fold_normalize(tr, te, "QNorm_InFoldBatchZ"))
X_full_deseq, _ = strict_fold_normalize(all_idx, all_idx[:1], "DESeq2_InFoldBatchZ")
X_full_qnorm, _ = strict_fold_normalize(all_idx, all_idx[:1], "QNorm_InFoldBatchZ")

for r_i in range(100):
    # Permute y strictly within each of the 5 technical subcohorts (preserving exact subcohort event counts!)
    y_perm = y_all84.copy()
    for sv in set(sub84):
        ix = np.where(sub84 == sv)[0]
        y_perm[ix] = rng.permutation(y_perm[ix])

    for norm_lbl, X_f, fcache in [("DESeq2_InFoldBatchZ", X_full_deseq, fold_cache_deseq),
                                   ("QNorm_InFoldBatchZ", X_full_qnorm, fold_cache_qnorm)]:
        for feat_m in ["pca4", "wgcna"]:
            if feat_m == "wgcna" and r_i >= 50:
                continue  # 50 real-matrix permutations for WGCNA + 100 for PCA4
            sel_f = welch_p_mask(X_f, y_perm)
            F_f, _ = extract_4_features(X_f[:, sel_f], X_f[:1, sel_f], method=feat_m)
            pl = np.zeros(84)
            ps = np.zeros(84)
            for k in range(5):
                tr, te, Z_tr, Z_te = fcache[k]
                if len(set(y_perm[tr])) < 2:
                    pl[te] = 0.5
                    ps[te] = 0.5
                    continue
                clf_l = LogisticRegression(C=1.0, solver="lbfgs").fit(F_f[tr], y_perm[tr])
                pl[te] = clf_l.predict_proba(F_f[te])[:, 1]

                sel_tr = welch_p_mask(Z_tr, y_perm[tr])
                F_tr, F_te = extract_4_features(Z_tr[:, sel_tr], Z_te[:, sel_tr], method=feat_m)
                clf_s = LogisticRegression(C=1.0, solver="lbfgs").fit(F_tr, y_perm[tr])
                ps[te] = clf_s.predict_proba(F_te)[:, 1]
            perm_rows.append({
                "run": r_i,
                "normalization": norm_lbl,
                "feature_method": feat_m,
                "n_pre_selected": int(sel_f.sum()),
                "leaky_auc": fast_auc(y_perm, pl),
                "leaky_acc": float(np.mean((pl >= 0.5) == y_perm)),
                "leaky_brier": float(np.mean((pl - y_perm) ** 2)),
                "strict_auc": fast_auc(y_perm, ps),
                "strict_acc": float(np.mean((ps >= 0.5) == y_perm)),
                "strict_brier": float(np.mean((ps - y_perm) ** 2)),
            })

perm_df = pd.DataFrame(perm_rows)
perm_df.to_csv(TBL_DIR / "real_matrix_permutation_runs.tsv", sep="\t", index=False)

perm_summ = []
for (nl, fm), g in perm_df.groupby(["normalization", "feature_method"]):
    perm_summ.append({
        "null_benchmark": "Within-batch outcome permutation on 84 clinical libraries",
        "normalization": nl,
        "feature_method": fm,
        "n_runs": len(g),
        "median_n_selected": float(g["n_pre_selected"].median()),
        "leaky_auc_median": float(g["leaky_auc"].median()),
        "leaky_auc_p025": float(g["leaky_auc"].quantile(0.025)),
        "leaky_auc_p975": float(g["leaky_auc"].quantile(0.975)),
        "leaky_brier_median": float(g["leaky_brier"].median()),
        "strict_auc_median": float(g["strict_auc"].median()),
        "strict_auc_p025": float(g["strict_auc"].quantile(0.025)),
        "strict_auc_p975": float(g["strict_auc"].quantile(0.975)),
        "strict_brier_median": float(g["strict_brier"].median()),
    })
perm_summ_df = pd.DataFrame(perm_summ)
perm_summ_df.to_csv(TBL_DIR / "real_matrix_permutation_summary.tsv", sep="\t", index=False)
print("\n=== Real 84-sample Count Matrix Label-Permutation Summary ===")
print(perm_summ_df.to_string(index=False))

# 3c. Pure Inductive Dev42 -> Test42 Whole-Transcriptome Audit (ZERO test-cohort or test-batch parameters!)
from sklearn.linear_model import RidgeClassifier
dev_idx = np.arange(42)
test_idx = np.arange(42, 84)
dev2test_rows = []
for ind_mode, desc in [
    ("log2CPM_GlobalZ", "Inductive: development gene filter + log2(CPM+1) + development mean/SD scaling"),
    ("DESeq2_TrainOnlyZ", "Inductive: development gene filter + development DESeq2 pseudo-reference + development mean/SD scaling"),
    ("QNorm_TrainOnlyZ", "Inductive: development gene filter + development quantile target + development mean/SD scaling"),
]:
    min_cnt = int(np.ceil(0.45 * 42))
    g_keep = (CPM84[dev_idx] >= 1.0).sum(axis=0) >= min_cnt
    if ind_mode == "log2CPM_GlobalZ":
        Xtr_raw = LOGCPM84[dev_idx][:, g_keep]
        Xte_raw = LOGCPM84[test_idx][:, g_keep]
    elif ind_mode == "DESeq2_TrainOnlyZ":
        Ctr = M84[dev_idx][:, g_keep]
        Cte = M84[test_idx][:, g_keep]
        ref_ok = (Ctr > 0).mean(axis=0) >= 0.70
        log_ref = np.nanmean(np.where(Ctr[:, ref_ok] > 0, np.log(np.maximum(Ctr[:, ref_ok], 1.0)), np.nan), axis=0)
        sf_tr = np.array([np.exp(np.median(np.log(Ctr[i, ref_ok][Ctr[i, ref_ok] > 0]) - log_ref[Ctr[i, ref_ok] > 0])) for i in range(42)])
        sf_te = np.array([np.exp(np.median(np.log(Cte[i, ref_ok][Cte[i, ref_ok] > 0]) - log_ref[Cte[i, ref_ok] > 0])) for i in range(42)])
        Xtr_raw = np.log2(Ctr / np.maximum(sf_tr[:, None], 1e-6) + 1.0)
        Xte_raw = np.log2(Cte / np.maximum(sf_te[:, None], 1e-6) + 1.0)
    else:
        Rtr = LOGCPM84[dev_idx][:, g_keep]
        Rte = LOGCPM84[test_idx][:, g_keep]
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

    mu = Xtr_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(Xtr_raw.std(axis=0, keepdims=True), 1e-8)
    Ztr, Zte = (Xtr_raw - mu) / sd, (Xte_raw - mu) / sd

    # Rank genes strictly in Dev42 by Welch |t|
    X1, X0 = Ztr[y_dev == 1], Ztr[y_dev == 0]
    se = np.sqrt(np.maximum(X1.var(axis=0, ddof=1)/len(X1) + X0.var(axis=0, ddof=1)/len(X0), 1e-16))
    abs_t = np.abs((X1.mean(axis=0) - X0.mean(axis=0)) / se)
    for k_top, c_reg in [(200, 0.05), (len(abs_t), 0.01)]:
        top_ix = np.argsort(abs_t)[::-1][:k_top]
        clf = LogisticRegression(C=c_reg, solver="lbfgs", max_iter=500).fit(Ztr[:, top_ix], y_dev)
        pte = clf.predict_proba(Zte[:, top_ix])[:, 1]
        wb_a = sum(fast_auc(y_test[b_test == bv], pte[b_test == bv]) * int(y_test[b_test == bv].sum()) * int((1 - y_test[b_test == bv]).sum())
                   for bv in ["batch 1", "batch 2", "batch 3"]) / 130.0
        dev2test_rows.append({
            "pipeline_mode": desc,
            "model": f"Top-{k_top} L2-Logistic(C={c_reg})" if k_top == 200 else f"All-{k_top} L2-Logistic(C={c_reg})",
            "n_genes_filtered_in_dev": int(g_keep.sum()),
            "test_pooled_auc": fast_auc(y_test, pte),
            "test_within_batch_auc": wb_a,
            "test_brier": float(np.mean((pte - y_test) ** 2)),
            "delta_brier_vs_const": float(np.mean((pte - y_test) ** 2) - 0.2477324263038549),
        })
dev2test_df = pd.DataFrame(dev2test_rows)
dev2test_df.to_csv(TBL_DIR / "dev_to_test_inductive_summary.tsv", sep="\t", index=False)
print("\n=== Pure Inductive Dev42 -> Test42 Whole-Transcriptome Audit ===")
print(dev2test_df.to_string(index=False))
print("\nALL STRICT IN-FOLD AND SIMILARITY ANALYSES COMPLETED.")
